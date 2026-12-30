# Evolutionary annealing (`OPLM.evo`)

Continuous-time evolutionary annealing turns a pretrained `OplmForMaskedLM` checkpoint into a
dual-mode evolutionary generator and variant-effect predictor (`OPLM.evo`), preserving
bit-exact `OplmForMaskedLM` behavior whenever `evo_time=None`.

Related pages:

- [config.md](config.md): every `model.evo_*`, `evo.*`, `data.anchor_train`, and Tier-1 eval field.
- [training.md](training.md): launching, token-mode sizing, schedules, `train.init_from`, checkpointing and resume.
- [evaluation.md](evaluation.md): Tier-1 eval tasks (`evo_bridge`, `proteingym_indels`, `proteingym`, `structure`) and `oplm eval`.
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
(`PAIR_SCHEMA` built by `tools/evo_data/`: `schemas.py`, `msa_worker.py`, `pair_extractor.py`,
`holdouts.py`, `verify.py`) mixed across `{short,medium,deep}` via `data.train`, using on-the-fly
CIGAR bridge sampling (`src/oplm/evo/bridge.py`) and the time-scaled CTMC Bregman divergence
(`src/oplm/evo/loss.py`). When `evo.anchor_mode` is `mlm` or `distill`, `EvoMixedDataLoader`
interleaves `t=None` anchor batches from `data.anchor_train` while running Evo on the final
synchronized micro-batch of every optimizer step so DDP keeps `find_unused_parameters=False`.
Whenever `evo.diag_every > 0` (default `100` in `EvoRunConfig`) under DDP or single-GPU,
`Trainer` attaches `EvoDiagnosticsCallback` (`src/oplm/evo/diagnostics.py`), logging per-group
gradient norms, FiLM modulation/weight RMS, and pretrained `backbone`/`lm_head` relative weight
drift under `evo_diag/*` with zero collectives and no forward hooks on the compiled graph.

The production 170M annealing recipe lives in
[`configs/evo/170m_full_uniref50.yaml`](../configs/evo/170m_full_uniref50.yaml)
(`uniref50_full/{short,medium,deep}`, 20% 1D+2D distillation anchor, `wsd_power`, full Tier-1 eval
suite including CTMC VEP and rollout probes). Smaller Stage 1–2 ablation configs
(`170m_stage1_base.yaml`, `170m_b1_pure_evo.yaml`, `170m_b2_mlm_anchor.yaml`,
`170m_b3_distill_anchor.yaml`, `170m_c2_wsd_power.yaml`, `170m_c3_batch_ramp.yaml`,
`170m_gate2_mix.yaml`) live beside it under `configs/evo/`; edit dataset paths, `train.output_dir`,
and `train.wandb_run_name` for your cluster.

## Commands

### Training

Because the `configs/evo/*.yaml` files set `train.wandb_run_name`, `train.output_dir`, and
`train.auto_resume=true`, pass explicit overrides when reusing a YAML across runs so runs do not
collide or auto-resume each other:

```bash
# Production full-UniRef50 170M annealing (~100B tokens)
accelerate launch -m oplm.train --config configs/evo/170m_full_uniref50.yaml \
  train.init_from=<pretrained-ckpt>/hf \
  train.wandb_run_name=oplm-evo-170m-100b \
  train.output_dir=<run-dir>/oplm-evo-170m-100b

# ~50B-token horizon (scale warmup_steps and stable_steps alongside max_steps to keep the decay phase)
accelerate launch -m oplm.train --config configs/evo/170m_full_uniref50.yaml \
  train.init_from=<pretrained-ckpt>/hf \
  train.max_steps=12000 train.warmup_steps=600 train.stable_steps=9000 \
  train.wandb_run_name=oplm-evo-170m-50b \
  train.output_dir=<run-dir>/oplm-evo-170m-50b
```

For single-GPU smoke runs, `oplm train --config ...` uses the same config resolution and
overrides (see [training.md, *Launching*](training.md#launching)).

### Tier-1 and Tier-2 evaluation

In-training Tier-1 evals run automatically from `data.eval` (see
[evaluation.md, *Tasks and metrics*](evaluation.md#tasks-and-metrics)). Run Tier-1 offline with
`oplm eval` (passing `<ckpt>/hf_ema --config <ckpt>/config.yaml` to score EMA weights), and run or
orchestrate Tier-2 benchmarks under `tools/evo_eval/`:

```bash
# Tier-1 offline eval on EMA weights
oplm eval <run-dir>/checkpoint-7200/hf_ema --config <run-dir>/checkpoint-7200/config.yaml

# Tier-2 flyloft submission plan and summary aggregation
python -m tools.evo_eval.cluster_eval plan \
  --checkpoint <run-dir>/checkpoint-7200/hf_ema \
  --out-dir <eval-dir>/tier2/run-name \
  --compute-coevolution --structures-dir <structures-dir> \
  --phylogeny-branches-path <branch-transitions> \
  --phylogeny-trees-path <tree-recovery-families> \
  --manifold-targets-json <manifold-targets.json> \
  --hmmer-db <Pfam-A.hmm> --hmmer-image <hmmer-image> \
  --clean-cmd-template "clean-infer --fasta-dir {fasta_dir} --out {out_csv}" \
  --clean-image <clean-image> \
  --vep-benchmark indelome=<indelome.csv> \
  --vep-benchmark domainome=<domainome.csv> \
  --vep-benchmark tsuboyama=<tsuboyama.csv>
python -m tools.evo_eval.cluster_eval aggregate --out-dir <eval-dir>/tier2/run-name

# Standalone Tier-2 benchmarks (see --help on each module for full flags)
python -m tools.evo_eval.trees --checkpoint <ckpt>/hf_ema --out-dir <eval-dir>/trees
python -m tools.evo_eval.engineering --checkpoint <ckpt>/hf_ema --out-dir <eval-dir>/engineering
python -m tools.evo_eval.coevolution --sim-dir <sim-msas> --real-dir <real-msas> \
  --structures-dir <structures-dir> --out-dir <eval-dir>/coevolution
python -m tools.evo_eval.phylogeny branches --checkpoint <ckpt>/hf_ema \
  --transitions-path <branch-transitions> --scoring ctmc --out-dir <eval-dir>/phylogeny
python -m tools.evo_eval.phylogeny trees --checkpoint <ckpt>/hf_ema \
  --trees-path <tree-recovery-families> \
  --methods ctmc_divergence,embedding_evo_cosine,embedding_mlm_cosine,hamming_jc \
  --t-probe 0.3 --out-dir <eval-dir>/phylogeny
python -m tools.evo_eval.manifold sweep --checkpoint <ckpt>/hf_ema \
  --targets-json <manifold-targets.json> --out-dir <eval-dir>/manifold
python -m tools.evo_eval.manifold parse-oracles \
  --manifest <eval-dir>/manifold/manifold_manifest.json \
  --hmmer-tblout <eval-dir>/manifold/hmmer.tblout \
  --clean-csv <eval-dir>/manifold/clean_predictions.csv \
  --fold-metrics <fold-metrics.json> --out-json <eval-dir>/manifold/oracle_metrics.json
python -m tools.evo_eval.vep_benchmarks --checkpoint <ckpt>/hf_ema \
  --benchmark tsuboyama --data-path <tsuboyama.csv> \
  --scorers ctmc,ctmc_len_norm,wt_marginals --out-dir <eval-dir>/vep/tsuboyama
```

### Continuous-time sampling and CTMC VEP

`oplm.evo.sampler` provides `evolve_sequence` and batched `evolve_batch`; `oplm.evo.vep` provides
`score_variants_ctmc` (pass `length_normalize=True` when comparing indels and substitutions
together so insertion alphabet-entropy offsets cancel; `t_vep` sets the probe time):

```python
import torch
from oplm import OplmForMaskedLM, OplmTokenizerFast
from oplm.evo.sampler import EvolveConfig, evolve_sequence
from oplm.evo.vep import score_variants_ctmc

model = OplmForMaskedLM.from_pretrained("<run-dir>/checkpoint-7200/hf_ema").eval()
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
    length_normalize=True,
)
```

## What to check

- **In-training CTMC, anchor, and dynamics metrics (`evo/*`, `anchor/*`, `evo_diag/*`):**
  decreasing `evo/loss`, `evo/loss_{sub,del,ins}`, and `evo/loss_{short,medium,deep}`;
  `evo/ins_del_ratio`, `evo/rate_calibration_ratio`, `evo/rate_cal_{sub,del,ins}`, and
  `evo/rate_cal_{short,medium,deep}` converging toward `1.0`; non-collapsed
  `evo/sub_aa_entropy` / `evo/ins_aa_entropy`; `evo/bregman_shifted` low; `anchor/*` stable when
  `evo.anchor_mode != "none"`; balanced `evo_diag/grad_norm_{backbone,evo_head,film}`,
  `evo_diag/grad_norm_ratio_evo_to_backbone`, smoothly growing
  `evo_diag/film_{scale,shift}_rms_{early,mid,late}` / `evo_diag/film_proj_weight_rms`, and
  bounded `evo_diag/{backbone,lm_head}_rel_drift`.
- **Tier-1 evals:** monitor `evo_bridge` metrics ([evaluation.md, *evo_bridge*](evaluation.md#evo_bridge))
  alongside `proteingym_indels`, `proteingym`, `proteingym_clinical`, and `structure` (`pdb40`,
  `cameo`) to verify indel/evolutionary gains without base-representation regression.
- **Tier-2 cluster suite (`tools/evo_eval/`, merged into `tier2_summary.json` by `cluster_eval aggregate`):**

| Benchmark module | Key summary JSON metrics to check |
| --- | --- |
| `trees` | Held-out PEINT TrRosetta & OOD Pfam site conservation JSD, foldability (`esmfold2-fast` / `boltz-2`), Historian indel-length fidelity. |
| `engineering` | Pareto stress test identity/budget tracking and `0.0%` locked-site violations. |
| `coevolution` | `mean_neff_sim` vs `mean_neff_real`, `mean_mi_vs_real_spearman`, `mean_dca_vs_real_spearman`, `mean_dca_p_at_L` / `_L_2` / `_L_5`, `mean_dca_contact_recovery_ratio` (check `n_dca_skipped_long`, `n_contact_truth_mismatch`). |
| `phylogeny` | `branches`: `site_mutation_auroc`, `next_sub_auroc`, `next_sub_mrr`, `top_{10,50}_recall`, `aa_given_site_{top1_acc,nll}`, `expected_vs_observed_rate_ratio`. `trees`: `patristic_{spearman,pearson}`, `normalized_rf`, `split_recovery`. |
| `manifold` + `parse-oracles` | Per-`(mode, target_id_pct)` `mean_achieved_identity`, `identity_mae`, `mean_blosum62`, `aa_composition_jsd`, `length_ratio_{mean,std}`, `intra_library_diversity`, `lock_violation_rate` (`0.0` for Mode 1a). Oracles: `hmmer_hit_rate`, `hmmer_bitscore_ratio_{hits,all}`, `clean_ec{3,4}_top1_retention`, `clean_ec4_any_retention`, `mean_{plddt,tm_score,ddg}`, `foldability_rate`, `denominator_source`. |
| `vep_benchmarks` | Macro `spearman`, `pearson`, `top_k_precision`, `auroc`, `by_variant_type` (incl. `all_indels`), `by_category`, double-mutant `epistasis` (`n_epistasis_pairs`, `epistasis_{spearman,pearson,sign_auroc}`), plus `n_unscorable_indels` and `n_skipped_too_long`. |

## How to change it

- **Checkpoint origin & aux warm start:** override `train.init_from=<ckpt>/hf`; for distillation
  anchors (`evo.anchor_mode: distill`), optionally set
  `evo.distill_aux_init_from=<ckpt>/distill_aux.pt` to warm-start `AuxContactManager`.
- **Diagnostics and Tier-1 probes:** set `evo.diag_every: 0` to disable `EvoDiagnosticsCallback`,
  `rollout_num_sequences: 0` on `evo_bridge` to skip rollouts, or `trees_dir` (+ `tree_max_families`
  / `tree_max_leaves`) to enable mini-tree probes.
- **Anchor mix and weighting:** set `evo.anchor_mode`, `evo.anchor_fraction`,
  `evo.anchor_loss_weight`, `data.anchor_train`, and (for `distill`) `distill.*`.
- **Schedule and batch ramp:** switch `train.scheduler` (`wsd_linear`, `wsd_power`,
  `warmup_cosine`) and `train.batch_schedule` milestones (each `tokens_per_step` must remain an
  exact multiple of `train.batch_tokens * world_size`).
- **Pair sources and bridge priors:** reweight `{short,medium,deep}` under `data.train`, or tune
  `evo.p_flip`, `evo.p_drop_budget`, `evo.p_indel_only_budget`, `evo.p_sub_only_budget`,
  `evo.p_lock`, `evo.t_min`, `evo.eps_u`, `evo.evo_head_lr_mult`, and `model.evo_*`.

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
