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
keeps `find_unused_parameters=False`.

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
python -m tools.evo_eval.cluster_eval aggregate \
  --out-dir /mnt/data/briney/oplm-eval/tier2/run-name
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

- **Tier-1 `evo_bridge` metrics** ([evaluation.md, *evo_bridge*](evaluation.md#evo_bridge)):
  decreasing `loss` and `loss_{short,medium,deep}`, `ins_del_ratio` near `1.0`,
  `rate_calibration_ratio` near `1.0`, low `mode1a_budget_mae`, and small
  `ck_consistency_jsd` / `ck_rate_error`.
- **Tier-1 VEP and base-model guardrails:** improving `proteingym_indels` Spearman/AUROC
  alongside flat or improving `proteingym` (`wt_marginals` / `masked_marginals` / `ctmc`)
  and `structure` `precision_at_L` (`pdb40`, `cameo`) to confirm base representations do not
  regress.
- **Tier-2 cluster suite (`tools/evo_eval/`):** site conservation JSD and `esmfold2-fast` /
  `boltz-2` foldability on the 553 held-out PEINT TrRosetta trees (and 80 novel-Pfam OOD
  families), Historian indel-length fidelity, and zero lock violations (`0.0%`) on the
  engineering Pareto stress test.

## How to change it

- **Checkpoint origin (`A1`–`A3`):** override `train.init_from=<checkpoint>/hf` on
  `configs/evo/170m_b2_mlm_anchor.yaml`; for `B3`, optionally pass
  `evo.distill_aux_init_from=<a3-ckpt>/distill_aux.pt` to warm-start `AuxContactManager`.
- **Anchor mix and weighting:** set `evo.anchor_mode`, `evo.anchor_fraction`,
  `evo.anchor_loss_weight`, `data.anchor_train`, and (for `distill`) `distill.*`.
- **Schedule and batch ramp:** switch `train.scheduler` (`wsd_linear`, `wsd_power`,
  `warmup_cosine`) and `train.batch_schedule` milestones (each `tokens_per_step` must remain
  an exact multiple of `train.batch_tokens * world_size`).
- **Pair sources and divergence balance:** add/reweight `{short,medium,deep}` entries under
  `data.train` without re-sharding.
- **Bridge sampling and rate priors:** adjust `evo.p_flip`, `evo.p_drop_budget`,
  `evo.p_indel_only_budget`, `evo.p_lock`, `evo.t_min`, `evo.eps_u`, and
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
