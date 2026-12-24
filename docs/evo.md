# Evolutionary annealing (`OPLM.evo`)

Continuous-time evolutionary annealing turns a pretrained `OplmForMaskedLM` checkpoint into a
dual-mode evolutionary generator and variant-effect predictor (`OPLM.evo`), preserving
bit-exact `OplmForMaskedLM` behavior whenever `evo_time=None`.

Related pages:

- [config.md](config.md): every `model.evo_*`, `evo.*`, `data.anchor_train`, and Tier-1 eval field.
- [training.md](training.md): launching, schedules, `train.init_from`, checkpointing and resume.
- [evaluation.md](evaluation.md): Tier-1 in-training eval tasks (`evo_bridge`, `proteingym_indels`, `proteingym`, `structure`).
- [mup-lr.md](mup-lr.md): μP + Muon parameterization and LR transfer.

## Recipe

`OPLM.evo` extends `OplmForMaskedLM` (`src/oplm/model/evo_modules.py`,
`src/oplm/model/modeling_oplm.py`) when `model.evo_enabled=true`:

- **Zero-initialized conditioning (`EvoConditioner` + `EvoBlockModulator` + `evo_lock_embed`):**
  encodes per-token log remaining time `t_rem`, optional Mode 1a `(sub_budget, indel_budget)`
  targets with learned null embeddings for autonomous Mode 1b dropout, and per-position
  `locked_mask` embeddings over unchanged residues. Each `OplmBlock` applies residual-preserving
  FiLM `(1 + scale) * norm + shift` initialized at `scale = 0, shift = 0`, and skips the
  conditioning path completely when `evo_time=None`.
- **Factorized CTMC rate heads (`EvoCTMCHead`):** predicts instantaneous per-site substitution
  rates `lambda_sub` (reusing `lm_head` logits masked to canonical amino acids excluding the
  current residue), deletion rates `lambda_del`, and slot insertion rates and amino-acid
  distributions `(lambda_ins, q_ins)` across `<bos>` and residue slots.
- **Weights-only warm start (`train.init_from`):** `load_initial_model`
  (`src/oplm/training/initialization.py`) loads any base `OplmForMaskedLM` checkpoint into
  `model.evo_enabled=true` with zero-initialized FiLM/lock modules, `evo_head.ins_*` copied
  from `lm_head`, and rate-head biases calibrated via `softplus^-1` to
  `model.evo_prior_sub_rate` and `model.evo_prior_indel_rate`.

`EvoTask` (`src/oplm/evo/training.py`) consumes Layer 2 evolutionary pair Parquet shards
(`{short,medium,deep}` mixed via `data.train` weights) using on-the-fly CIGAR bridge
sampling (`src/oplm/evo/bridge.py`) and the exact time-scaled CTMC Bregman divergence
(`src/oplm/evo/loss.py`). When `evo.anchor_mode` is `mlm` or `distill`,
`EvoMixedDataLoader` interleaves `t=None` anchor batches from `data.anchor_train` while
ensuring every optimizer step executes Evo on its synchronized final micro-batch so DDP
keeps `find_unused_parameters=False`. Whenever `evo.diag_every > 0` under DDP or single-GPU,
`Trainer` attaches `EvoDiagnosticsCallback` (`src/oplm/evo/diagnostics.py`), logging
per-group gradient norms, FiLM modulation/weight RMS, and pretrained `backbone`/`lm_head`
relative weight drift under `evo_diag/*` with zero collectives and no forward hooks on the
compiled training graph.

Ready-to-run `alava` 170M annealing configs live under `configs/evo/` (their YAML fields are
the source of truth; see [config.md](config.md#evo-fields-evo) for field definitions):

- [`configs/evo/170m_stage1_base.yaml`](../configs/evo/170m_stage1_base.yaml): Stage 1 base
  template (`wsd_linear`, `trrosetta` `{short,medium,deep}` mix).
- [`configs/evo/170m_b1_pure_evo.yaml`](../configs/evo/170m_b1_pure_evo.yaml): Stage 1 arm
  `B1` (100% pure Evo, `evo.anchor_mode: none`).
- [`configs/evo/170m_b2_mlm_anchor.yaml`](../configs/evo/170m_b2_mlm_anchor.yaml): Stage 1 arm
  `B2` (90% Evo + 10% `t=None` UniRef50 MLM anchor), also used for the `A1`–`A3`
  checkpoint-origin comparison via `train.init_from`.
- [`configs/evo/170m_b3_distill_anchor.yaml`](../configs/evo/170m_b3_distill_anchor.yaml):
  Stage 1 arm `B3` (80% Evo + 20% `t=None` 1D+2D distillation anchor, reading teacher shards
  and `distill:` settings from that file).
- [`configs/evo/170m_c2_wsd_power.yaml`](../configs/evo/170m_c2_wsd_power.yaml): Stage 1 arm
  `C2` (3-phase `wsd_power` schedule).
- [`configs/evo/170m_c3_batch_ramp.yaml`](../configs/evo/170m_c3_batch_ramp.yaml): Stage 1 arm
  `C3` (3-phase `wsd_linear` with `train.batch_schedule` ramping across decay).
- [`configs/evo/170m_gate2_mix.yaml`](../configs/evo/170m_gate2_mix.yaml): Stage 2 Gate 2
  multi-source mix (`trrosetta`, `openproteinset`, and `uniref50_pilot` across
  `{short,medium,deep}`).
- [`configs/evo/170m_full_uniref50.yaml`](../configs/evo/170m_full_uniref50.yaml): production
  full-UniRef50 annealing config (`uniref50_full/{short,medium,deep}`, 20% 1D+2D distillation
  anchor, `wsd_power`, `evo.diag_every: 100`, and the full Tier-1 eval suite including CTMC
  substitution/clinical VEP and rollout probes).

Token-mode sizing follows `train.tokens_per_step = train.batch_tokens * world_size *
gradient_accumulation_steps`, where `train.batch_tokens` is an integer multiple of
`model.max_position_embeddings`. For fixed-batch configs, the token budget is
`train.max_steps * train.tokens_per_step` (with `train.warmup_steps + train.stable_steps <
train.max_steps`).

## Commands

### Stage 1 and Stage 2 training (`alava`)

Run Stage 1 `A1`–`A3` checkpoint-origin trials from the `hf/` export of each candidate
checkpoint, then launch `B1`–`B3`, `C2`–`C3`, and Stage 2 Gate 2. Because the Stage 1–2
YAMLs set `train.wandb_run_name` and `train.output_dir` (and `train.auto_resume=true`),
pass explicit `train.wandb_run_name=...` and `train.output_dir=...` overrides when reusing
a YAML across runs so `--name` is not ignored and runs do not collide or auto-resume each
other:

```bash
# Stage 1 A1-A3 (override train.init_from, wandb_run_name, and output_dir per origin)
accelerate launch -m oplm.train --config configs/evo/170m_b2_mlm_anchor.yaml \
  train.init_from=/path/to/alava-170m-a1/hf \
  train.wandb_run_name=170m-a1-mlm-anchor \
  train.output_dir=/mnt/data/briney/oplm-runs/evo/170m-a1-mlm-anchor

# Stage 1 B1 / B3 / C2 / C3 / Stage 2 Gate 2 (override output_dir / wandb_run_name if running variants)
accelerate launch -m oplm.train --config configs/evo/170m_b1_pure_evo.yaml \
  train.init_from=/path/to/winning-ckpt/hf
accelerate launch -m oplm.train --config configs/evo/170m_b3_distill_anchor.yaml \
  train.init_from=/path/to/winning-ckpt/hf
accelerate launch -m oplm.train --config configs/evo/170m_c2_wsd_power.yaml \
  train.init_from=/path/to/winning-ckpt/hf
accelerate launch -m oplm.train --config configs/evo/170m_c3_batch_ramp.yaml \
  train.init_from=/path/to/winning-ckpt/hf
accelerate launch -m oplm.train --config configs/evo/170m_gate2_mix.yaml \
  train.init_from=/path/to/winning-ckpt/hf
# Production full-UniRef50 170M annealing (~100B tokens; set max_steps=12000 for ~50B)
accelerate launch -m oplm.train --config configs/evo/170m_full_uniref50.yaml \
  train.init_from=/path/to/winning-ckpt/hf
```

For single-GPU smoke runs, `oplm train --config ...` uses the same config resolution and
overrides (see [training.md, *Launching*](training.md#launching)).

### Tier-1 and Tier-2 evaluation

In-training Tier-1 evals run automatically from `data.eval` (see
[evaluation.md, *Tasks and metrics*](evaluation.md#tasks-and-metrics)). Run the same tasks
offline on a saved checkpoint with `oplm eval`, and plan or aggregate Tier-2 cluster
benchmarks (`tools/evo_eval/cluster_eval.py`) via `flyloft`:

```bash
# Tier-1 offline eval (EMA weights or standard export)
oplm eval /path/to/run/checkpoint-7200 --config configs/evo/170m_b2_mlm_anchor.yaml

# Tier-2 dry-run flyloft submission plan and summary aggregation
python -m tools.evo_eval.cluster_eval plan \
  --checkpoint /path/to/run/checkpoint-7200/hf_ema \
  --out-dir /mnt/data/briney/oplm-eval/tier2/run-name
# Optional coevolution/DCA, phylogenetic, manifold, oracle, and external VEP stages
python -m tools.evo_eval.cluster_eval plan \
  --checkpoint /path/to/run/checkpoint-7200/hf_ema \
  --out-dir /mnt/data/briney/oplm-eval/tier2/run-name \
  --compute-coevolution \
  --structures-dir /path/to/structures \
  --phylogeny-branches-path /path/to/branch_transitions \
  --phylogeny-trees-path /path/to/tree_recovery_families \
  --manifold-targets-json /path/to/manifold_targets.json \
  --hmmer-db /path/to/Pfam-A.hmm \
  --hmmer-image /path/or/tag/hmmer \
  --clean-cmd-template "clean-infer --fasta-dir {fasta_dir} --out {out_csv}" \
  --clean-image /path/or/tag/clean \
  --vep-benchmark indelome=/path/to/indelome.csv \
  --vep-benchmark domainome=/path/to/domainome.csv \
  --vep-benchmark tsuboyama=/path/to/tsuboyama.csv
python -m tools.evo_eval.cluster_eval aggregate \
  --out-dir /mnt/data/briney/oplm-eval/tier2/run-name

# Standalone simulated-MSA coevolution (MI+APC and mfDCA+APC) -> coevolution_summary.json
python -m tools.evo_eval.coevolution \
  --sim-dir /path/to/sim_msas \
  --real-dir /path/to/real_msas \
  --structures-dir /path/to/structures \
  --out-dir /path/to/coevolution_out

# Standalone phylogenetic branch substitution & tree recovery evals
python -m tools.evo_eval.phylogeny branches \
  --checkpoint /path/to/run/checkpoint-7200/hf_ema \
  --transitions-path /path/to/branch_transitions \
  --scoring ctmc \
  --out-dir /path/to/phylogeny_out
python -m tools.evo_eval.phylogeny trees \
  --checkpoint /path/to/run/checkpoint-7200/hf_ema \
  --trees-path /path/to/tree_recovery_families \
  --methods ctmc_divergence,embedding_evo_cosine,embedding_mlm_cosine,hamming_jc \
  --t-probe 0.3 \
  --out-dir /path/to/phylogeny_out

# Standalone identity-controlled manifold sweep (30%-95%) and oracle output parser
# (FoldX stays parser-only via --fold-metrics; no default CLEAN image is hardcoded)
python -m tools.evo_eval.manifold sweep \
  --checkpoint /path/to/run/checkpoint-7200/hf_ema \
  --targets-json /path/to/manifold_targets.json \
  --out-dir /path/to/manifold_out
python -m tools.evo_eval.manifold parse-oracles \
  --manifest /path/to/manifold_out/manifold_manifest.json \
  --hmmer-tblout /path/to/manifold_out/hmmer.tblout \
  --clean-csv /path/to/manifold_out/clean_predictions.csv \
  --fold-metrics /path/to/fold_metrics.json \
  --out-json /path/to/manifold_out/oracle_metrics.json

# Standalone external VEP, epistasis, and indel benchmarks (Indelome, Domainome, Tsuboyama)
python -m tools.evo_eval.vep_benchmarks \
  --checkpoint /path/to/run/checkpoint-7200/hf_ema \
  --benchmark tsuboyama \
  --data-path /path/to/tsuboyama.csv \
  --scorers ctmc,ctmc_len_norm,wt_marginals \
  --out-dir /path/to/vep_benchmarks/tsuboyama
```

### Continuous-time sampling and CTMC VEP

```python
import torch
from oplm import OplmForMaskedLM, OplmTokenizerFast
from oplm.evo.sampler import EvolveConfig, evolve_sequence
from oplm.evo.vep import score_variants_ctmc

model = OplmForMaskedLM.from_pretrained("/path/to/run/checkpoint-7200/hf_ema").eval()
tokenizer = OplmTokenizerFast()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Autonomous Mode 1b evolution over evolutionary time T = 0.5
res = evolve_sequence(
    model,
    tokenizer,
    "MKTAYIAKQRQISFVKSHFSRQ",
    EvolveConfig(target_t=0.5),
    device=device,
)

# Controllable Mode 1a: sub-only engineering with locked active-site positions (0-based)
res_sub = evolve_sequence(
    model,
    tokenizer,
    "MKTAYIAKQRQISFVKSHFSRQ",
    EvolveConfig(target_t=0.5, sub_budget=0.15, indel_budget=0.0),
    locked_positions=[4, 5, 6],
    device=device,
)

# Zero-shot bidirectional CTMC VEP across substitutions and indels
scores = score_variants_ctmc(
    "MKTAYIAKQRQISFVKSHFSRQ",
    ["MKAAYIAKQRQISFVKSHFSRQ", "MKTAYIAKQRQISFVK"],
    model,
    tokenizer,
    device,
)
```

## What to check

- **In-training CTMC and dynamics diagnostics (`evo/*` and `evo_diag/*`):** per-operation
  calibration (`evo/rate_cal_{sub,del,ins}`) and per-distance-bin calibration
  (`evo/rate_cal_{short,medium,deep}`) converging toward `1.0`; healthy non-collapsed AA
  distribution entropies (`evo/sub_aa_entropy`, `evo/ins_aa_entropy`); balanced
  `evo_diag/grad_norm_{backbone,evo_head,film}` and `evo_diag/grad_norm_ratio_evo_to_backbone`;
  smoothly growing `evo_diag/film_{scale,shift}_rms_{early,mid,late}` and
  `evo_diag/film_proj_weight_rms`; and bounded `evo_diag/backbone_rel_drift` and
  `evo_diag/lm_head_rel_drift`.
- **Tier-1 `evo_bridge` metrics** ([evaluation.md, *evo_bridge*](evaluation.md#evo_bridge)):
  decreasing `loss`, `loss_{short,medium,deep}`, and `loss_mode1{a,b}`; `ins_del_ratio`,
  `rate_calibration_ratio`, `rate_cal_{sub,del,ins}`, and `rate_cal_{short,medium,deep}`
  near `1.0`; low `mode1a_budget_mae` and small `ck_consistency_jsd` / `ck_rate_error`;
  healthy rollout probes (`rollout_len_ratio_t03`/`t06` near `1.0`, decreasing
  `rollout_seq_id_t03` → `t06`, realistic `rollout_blosum62_t03`, low `rollout_aa_jsd_t03`,
  low `rollout_mode1a_id_mae`, and `rollout_lock_preserved` at `1.0`); and, when `trees_dir`
  is configured, decreasing `mini_tree_jsd` with positive `mini_tree_site_rate_spearman`.
- **Tier-1 VEP and base-model guardrails:** improving `proteingym_indels` Spearman/AUROC
  (both DMS and clinical) alongside flat or improving `proteingym` (`spearman`,
  `spearman_single`, `spearman_multi` under `wt_marginals` / `masked_marginals` / `ctmc`),
  `proteingym_clinical`, and `structure` `precision_at_L` (`pdb40`, `cameo`) to confirm base
  representations do not regress.
- **Tier-2 cluster suite (`tools/evo_eval/`):** site conservation JSD and `esmfold2-fast` /
  `boltz-2` foldability on the 553 held-out PEINT TrRosetta trees (and 80 novel-Pfam OOD
  families), Historian indel-length fidelity, and zero lock violations (`0.0%`) on the
  engineering Pareto stress test. When opt-in coevolution is enabled (`--compute-coevolution`
  on `trees.py` or standalone `tools/evo_eval/coevolution.py`), check `neff_sim` vs.
  `neff_real`, `mi_vs_real_spearman`, `dca_vs_real_spearman`, `dca_p_at_L` / `dca_p_at_L_2` /
  `dca_p_at_L_5`, and `dca_contact_recovery_ratio` (with `dca_skipped_long` when alignment width
  exceeds `--dca-max-len`, and `contact_truth_mismatch` on sequence/structure length mismatch).
  For phylogenetic benchmarks (`tools/evo_eval/phylogeny.py`), check Pinion-style branch
  substitution ranking (`site_mutation_auroc`, `next_sub_auroc`, `next_sub_mrr`,
  `top_10_recall`, `top_50_recall`, `aa_given_site_top1_acc`, `aa_given_site_nll`, and
  `expected_vs_observed_rate_ratio` for `--scoring ctmc`, plus skip counts for indels,
  identical pairs, or overly long sequences) and PHYLA-style tree recovery
  (`patristic_spearman`, `patristic_pearson`, `normalized_rf`, and `split_recovery` across
  `ctmc_divergence`, `embedding_evo_cosine`, `embedding_mlm_cosine`, and `hamming_jc`;
  `cluster_eval aggregate` merges optional `phylogeny/{branches,trees}_summary.json` into
  `tier2_summary.json` under `phylogeny`, or `null` when absent). For the identity-controlled
  manifold sweep (`tools/evo_eval/manifold.py`), check per-`(mode, target_id_pct)`
  `mean_achieved_identity`, `std_achieved_identity`, `identity_mae`, `mean_blosum62`,
  `aa_composition_jsd`, `length_ratio_mean`, `length_ratio_std`, `intra_library_diversity`,
  and `lock_violation_rate` (`0.0` for locked `mode1a_sub_only` and joint-budget
  `mode1a_sub_and_indel`, where `--indel-fraction` defaults to `0.15`;
  `null` for autonomous `mode1b_calibrated`). From `manifold parse-oracles`, check
  `hmmer_hit_rate`, `hmmer_bitscore_ratio_{hits,all}`, `clean_ec4_top1_retention`,
  `clean_ec3_top1_retention`, `clean_ec4_any_retention`, `mean_plddt`, `mean_tm_score`,
  `mean_ddg`, and `foldability_rate` alongside `denominator_source` (`manifest` vs.
  observed counts). For external VEP benchmarks (`tools/evo_eval/vep_benchmarks.py` on
  `indelome`, `domainome`, `tsuboyama`), compare `ctmc`, `ctmc_len_norm`, `wt_marginals`,
  and `masked_marginals` on macro `spearman`, `pearson`, `top_k_precision`, `auroc`,
  `by_variant_type` (including `all_indels`), `by_category`, and double-mutant `epistasis`
  (`n_epistasis_pairs`, `epistasis_spearman`, `epistasis_pearson`, `epistasis_sign_auroc`),
  plus `n_unscorable_indels` and `n_skipped_too_long`. `cluster_eval aggregate` merges
  optional `manifold/manifold_summary.json`, `manifold/oracle_metrics.json`, and
  `vep_benchmarks/<name>/vep_summary.json` under `manifold`, `manifold_oracles`, and
  `vep_benchmarks` (or `null` when absent).

## How to change it

- **Checkpoint origin (`A1`–`A3`):** override `train.init_from=<checkpoint>/hf` on
  `configs/evo/170m_b2_mlm_anchor.yaml`; for `B3` or `170m_full_uniref50.yaml`, optionally
  pass `evo.distill_aux_init_from=<a3-ckpt>/distill_aux.pt` to warm-start `AuxContactManager`.
- **In-training diagnostics and Tier-1 probes:** adjust `evo.diag_every` (`0` disables
  `EvoDiagnosticsCallback`), set `rollout_num_sequences: 0` on `evo_bridge` to skip rollout
  probes, or set `trees_dir` (+ `tree_max_families` / `tree_max_leaves`) to enable opt-in
  mini-tree evaluation.
- **Anchor mix and weighting:** set `evo.anchor_mode`, `evo.anchor_fraction`,
  `evo.anchor_loss_weight`, `data.anchor_train`, and (for `distill`) `distill.*`.
- **Schedule and batch ramp:** switch `train.scheduler` (`wsd_linear`, `wsd_power`,
  `warmup_cosine`) and `train.batch_schedule` milestones (each `tokens_per_step` must remain
  an exact multiple of `train.batch_tokens * world_size`).
- **Pair sources and divergence balance:** add/reweight `{short,medium,deep}` entries under
  `data.train` without re-sharding.
- **Bridge sampling and rate priors:** adjust `evo.p_flip`, `evo.p_drop_budget`,
  `evo.p_indel_only_budget`, `evo.p_sub_only_budget`, `evo.p_lock`, `evo.t_min`, `evo.eps_u`, and
  `evo.evo_head_lr_mult`, or `model.evo_*` defaults before training.

## Why and what was ruled out

- **Per-layer zero-init FiLM vs. prefix tokens or DiT zero-gating:** prefix tokens bleed into
  N-terminal residues through `Canon` depthwise convolutions and shift RoPE positions;
  zero-gating residual outputs (`gate_out = 0`) destroys a pretrained backbone at step 0.
  Residual-preserving `(1 + scale) * norm + shift` initialized at zero starts as an exact
  identity and bypasses at `evo_time=None`.
- **Time-scaled CTMC Bregman loss vs. unweighted `1 / t_rem`:** multiplying the Bregman
  divergence by `t_rem` keeps the exact instantaneous-rate minimizer while eliminating
  `1 / t_rem` gradient spikes on short-branch pairs (`t_rem -> t_min`).
- **Paired Evo + anchor micro-batches vs. `find_unused_parameters=True`:** running Evo on the
  final synchronized micro-batch of every optimizer step keeps DDP's
  `find_unused_parameters=False` fast path intact and avoids `torch.compile` graph breaks.
- **Interior locked-motif slot rule and adaptive `dt` `tau`-leaping:** locking insertion
  slots only inside contiguous locked pairs (`locked[i] & locked[i + 1]`) during training
  and default inference keeps motif-flanking slots in-distribution, while adaptive `dt`
  prevents truncation bias on multi-residue insertions.
- **`train.init_from` vs. `train.branch_from`:** evolutionary annealing introduces newly
  initialized `evo_*` parameters and changes both objective and dataset mix, so a clean
  weights-only start with warmup (`train.init_from`) is used instead of reusing pretraining
  optimizer moments.
