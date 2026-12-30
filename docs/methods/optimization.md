# Optimization

How the optimizer and schedule work: [../training.md](../training.md), *Optimizer and schedule*.
How the learning rate was tuned: [../mup-lr.md](../mup-lr.md). Defaults are in
`src/oplm/configs/train/base.yaml`; the AdamW comparison recipe is
`src/oplm/configs/train/esm-c.yaml`.

> **Pending:** the production training config (horizon and learning rate) is not committed yet (waiting on #70).

| Choice | Where the value lives | Evidence |
|---|---|---|
| Muon for matrices, AdamW for the rest | `train.optimizer` in `src/oplm/configs/train/base.yaml` | [oplm-vs-esmc-recipe](evidence/oplm-vs-esmc-recipe/README.md) (confounded with architecture; isolated ablation is #117) |
| Muon step is batched and distributed across DDP ranks | `oplm.training.optim.Muon` (pipelined `all_gather_into_tensor` with `all_reduce` fallback; used unless `train.parallelism=hsdp`) | [distributed-muon](evidence/distributed-muon/README.md) |
| Rank-synchronized Python cyclic GC | `train.gc_collect_every` in `src/oplm/configs/train/base.yaml` | [synchronized-gc](evidence/synchronized-gc/README.md) |
| DDP gradient bucket cap | `train.ddp_bucket_cap_mb` in `src/oplm/configs/train/base.yaml` | `to backfill` (PR #166) |
| Base learning rate | `train.lr` in `src/oplm/configs/train/base.yaml` | [base-lr-funnel](evidence/base-lr-funnel/README.md) |
| Learning rate vs training length | `train.lr` in `configs/scaling.yaml` | [lr-vs-training-length](evidence/lr-vs-training-length/README.md) |
| AdamW-side LR multiplier | `train.adamw_lr_mult` in `src/oplm/configs/train/base.yaml` | [adamw-lr-multiplier](evidence/adamw-lr-multiplier/README.md) (runs predate the current recipe; matched rerun is #118) |
| AdamW epsilon | `train.adam_eps` in `src/oplm/configs/train/base.yaml` | Literature / scaling choice (Everett et al. 2024; CompleteP, Dey et al. 2025): avoids the ε-floor on small AdamW-routed gradients (Canon `conv_b_{q,k}`, QK-norms, `conv_d`) as width, depth, and batch size scale up; stays well above FP32 subnormal underflow. Not independently ablated |
| Depth LR correction | `train.mup_depth_lr_exponent` in `src/oplm/configs/train/base.yaml` | Derived from `1/√L` residual scaling ([../mup-lr.md](../mup-lr.md), *Depth correction*). Checked at init scale across `L = 16 → 80` (`e=0.5` vs `e=0.0`) in [mup-coordinate-check](evidence/mup-coordinate-check/README.md) and by the 800M cells in [base-lr-funnel](evidence/base-lr-funnel/README.md); no full training run has it off |
| Matrix and embedding weight decay | `train.weight_decay`, `train.embedding_weight_decay` in `src/oplm/configs/train/base.yaml` | Standard decoupled decay; not independently ablated |
| Decay toward init for gains, gates and biases | `train.weight_decay_to_init` in `src/oplm/configs/train/base.yaml` | [weight-decay-to-init](evidence/weight-decay-to-init/README.md) |
| Warmup, stable, linear decay schedule | `train.scheduler` in `configs/scaling.yaml` (`train/base.yaml` defaults to `warmup_linear`) | [decay-shape](evidence/decay-shape/README.md) |
| Tokens per optimizer step | `train.tokens_per_step` in `configs/scaling.yaml` | Not varied in any run. The learning rate was tuned at this value ([base-lr-funnel](evidence/base-lr-funnel/README.md)) and does not carry to another |
| Stable and decay phase lengths | `train.stable_steps`, `train.max_steps` in `configs/scaling.yaml` (`train/base.yaml` defaults `stable_steps` to `0`) | [training-length-and-overfitting](evidence/training-length-and-overfitting/README.md) (the lengths themselves are pending #70) |
| Evolutionary CTMC annealing objective (`OPLM.evo`) | `evo.*` in `configs/evo/170m_full_uniref50.yaml` | `to backfill` ([../evo.md](../evo.md)) |
