# Training

How to launch, monitor, checkpoint, resume, and branch OPLM training runs (`src/oplm/training/`).
The production recipe lives in [`configs/scaling.yaml`](../configs/scaling.yaml) (token mode, WSD
schedule, packed sequences, auto-resume) with packaged defaults in
`src/oplm/configs/{model,train,data}/base.yaml`.

Related pages:

- [config.md](config.md): every `model.*`, `train.*`, `data.*`, `distill.*`, `fold.*`, and `evo.*` field.
- [slurm.md](slurm.md): multi-node Slurm job rendering, arrays, and requeue mechanics.
- [data.md](data.md): datasets, Parquet formats, `TokenBatcher`, and masking.
- [evaluation.md](evaluation.md): in-training eval tasks, scheduling, and offline `oplm eval`.
- [mup-lr.md](mup-lr.md): μP + Muon LR transfer and sweep funnel.
- [fold.md](fold.md) and [evo.md](evo.md): `FoldTask` (`OPLMFold`) and `EvoTask` (`OPLM.evo`) recipes.

> By default, `Trainer` constructs a fresh model for the selected [`TrainTask`](#training-tasks-traintask)
> (`OplmForMaskedLM` for MLM / distillation / Evo, `OplmForFolding` for Fold). Use
> `train.resume_from` / `train.auto_resume` to continue an interrupted run of the same config,
> `train.branch_from` to fork a decay or new schedule off full optimizer state, or `train.init_from`
> for a weights-only warm start into a new stage (looping, `OPLM.evo`, or `OPLMFold`).

## Install

```bash
pip install -e ".[train]"      # core + accelerate, wandb, datasets, biopython, deepspeed, pandas, matplotlib
pip install -e ".[train,s3]"   # add s3fs when using s3:// train.remote_checkpoint_uri
```

## Quick start and launching

Config sources merge as **packaged `base.yaml` → `--preset` → `--config` → positional `KEY=VALUE`
overrides** ([config.md, *Merge order*](config.md#merge-order)). Inspect any resolved architecture
with `oplm info --config <file>`.

### Launching

All three entry points share `--config`, `--preset`, `--name` (sets both `train.wandb_run_name`
and `train.output_dir=./<name>` unless explicitly set), and positional `KEY=VALUE` overrides:

```bash
# Single process (1 GPU or CPU)
oplm train --preset 50M data.train=/data/train.parquet train.max_steps=10_000 train.wandb_enabled=false
python -m oplm.train --config configs/scaling.yaml --preset 170M

# Multi-GPU / multi-node (DDP or HSDP)
accelerate launch -m oplm.train --config configs/scaling.yaml --preset 170M
```

For multi-node Slurm runs, use `oplm slurm generate` ([slurm.md](slurm.md)). DeepSpeed is disabled
by default (env vars cleared at startup); opt in with `OPLM_ENABLE_DEEPSPEED=1`.

## What a training step does

`Trainer` (`src/oplm/training/trainer.py`) is a custom Accelerate loop running
`while self.global_step < self.total_steps`:

1. Pulls micro-batches from the task's `DeviceDataLoader` (`batch_size × world_size × accum` in
   sequence mode, or fixed `train.tokens_per_step` in token mode).
2. Runs `task.step(model, batch)` inside `accelerator.accumulate(...)` under
   `train.mixed_precision` (`bf16` default, `fp16`, or `no`).
3. At the accumulation boundary: clips gradients (`train.max_grad_norm`), steps each optimizer,
   all-reduces step flags and `tokens_seen` across ranks (`_reduce_step_flags`), then steps each LR
   scheduler once (so token-indexed `wsd_power` sees rank-identical token counts).
4. Runs `task.after_optimizer_step(...)`, EMA update (`train.ema_decay`), logging, due evals,
   synchronized GC, and checkpointing once per optimizer step.

**Activation checkpointing:** Set `model.gradient_checkpointing=true` with
`model.gradient_checkpointing_mode=full` (recompute whole block) or `selective` (SAC: keep matmul,
SDPA, Flex, and `varlen` outputs). Under multi-GPU `train.compile=true` + `selective`, `Trainer`
automatically sets `torch._dynamo.config.optimize_ddp = False` so `DDPOptimizer` does not split
and collapse SAC into full recompute.

## Optimizer and schedule

**Optimizers (`train.optimizer`, `src/oplm/training/optim.py`):**

- **`muon` (default):** Hybrid — eligible 2-D hidden weights use Muon, while embeddings, norms,
  biases, 3-D Canon kernels, `lm_head.*`, `evo_head.*`, rank-1 2-D weights (`min(shape) <= 1`),
  identity-initialized recurrence weights (`_init_identity`), sigmoid gates (`_is_sigmoid_gate`),
  AdaLN (`_is_adaln`), and tagged output heads (`_is_output_head`) stay on auxiliary AdamW (scaled
  by `train.adamw_lr_mult`, plus `evo.evo_head_lr_mult` for `evo_*`).
  - Under `train.parallelism=ddp`, `oplm.training.optim.Muon` stacks same-shape matrices,
    distributes ownership via a running `owner_cursor` across shape buckets, pipelines one async
    collective in flight across consecutive shapes, and uses `all_gather_into_tensor` whenever
    `world * per_rank <= 2 * n_mats` (falling back to zero-padded `all_reduce(SUM)` otherwise).
    `train.muon_per_head=true` (DDP only) orthogonalizes attention Q/K/V (and fold Q/K) per head
    with unclamped `√(head_dim / d_in)` μP scaling.
  - Under `train.parallelism=hsdp`, `Trainer` uses stock `torch.optim.Muon` (rejects
    `muon_per_head=true`).
- **`adamw`:** Single AdamW over module/tag-partitioned decay and no-decay groups.
- **Embedding & vector decay (both ON in `src/oplm/configs/train/base.yaml`):**
  `train.embedding_weight_decay` (`0.01`) pulls embeddings toward `0`, and
  `train.weight_decay_to_init` (`0.1`) pulls norm gains toward `1`, residual gates toward
  `model.residual_gate_init`, and biases toward `0` (value-residual lambdas, L2 QK scales, and
  loop gates never decay). Because toggling either between `0` and `> 0` changes the AdamW
  param-group count, resumes and branches must keep the checkpoint's on/off state.
- **ESM-C comparison recipe:** `src/oplm/configs/train/esm-c.yaml` pins the AdamW-only ESM-C
  architecture with its tuned 24k-step μP `lr` and `mup_output_mult` (see
  [mup-lr.md, *ESM-C funnel*](mup-lr.md#esm-c-funnel) for the `OmegaConf.merge` command).

**Schedulers (`train.scheduler`):** `warmup_linear` (default in `train/base.yaml`),
`warmup_cosine`, `wsd_linear` (default in `configs/scaling.yaml`), `wsd_cosine`, `wsd_sqrt`, or
`wsd_power`. Three phases:

1. **Warmup:** linear `0 → 1` over `train.warmup_steps`.
2. **Stable / pre-decay (WSD only):** `train.stable_steps` steps (`1.0` for `wsd_{linear,cosine,sqrt}`;
   `(1 + elapsed / scale)^(-wsd_power_alpha)` for `wsd_power`, token-indexed by
   `train.wsd_power_tokens` when set).
3. **Decay:** linear, cosine, or `1 - sqrt(progress)` over `max_steps - warmup_steps - stable_steps`
   down to `min_lr / lr`. Keep `warmup_steps + stable_steps < max_steps`.

**FLOP accounting (`src/oplm/training/flops.py`):** Estimates `~3×` forward FLOPs per token using
effective looped depth `D`, `3` FFN projections for SwiGLU/GEGLU (`2` for `relu2`), revisit
injection FLOPs (`concat_proj`/`decayed`), and the MLM head once (omitting attention scores, norms,
and embeddings; `FoldTask` returns `None`).

## Performance: `torch.compile`, packing, and token mode

### `torch.compile`

Set `train.compile=true` for production GPU runs. `Trainer` wraps the model in DDP/HSDP **first**
and compiles **after** wrapping (`OptimizedModule(_orig_mod=DDP(model))` in `trainer.py`).

- **`train.compile_dynamic`:** `true` (default, one dynamic graph), `false` (static graph per
  concrete shape — ideal for fixed-shape token mode or `data.pad_to_multiple_of`), or `null`
  (auto). Whenever `compile_dynamic is not True`, `Trainer` raises `_dynamo.config.cache_size_limit`
  for the expected bucket count.
- **`train.compile_mode`:** `default` or `max-autotune-no-cudagraphs` (recommended on Blackwell;
  safe with gradient accumulation, token mode, `varlen`, and DDP). **Do not** use CUDA-graph modes
  (`reduce-overhead`, `max-autotune`) with `gradient_accumulation_steps > 1` (micro-step buffers
  overwrite across accumulation steps).
- **`train.ddp_bucket_cap_mb` (`256` in `train/base.yaml`):** Sets DDP all-reduce bucket size with
  `gradient_as_bucket_view=True, broadcast_buffers=False`, reducing `DDPOptimizer` subgraph splits
  on large DDP runs.
- Unpacked variable-length runs can set `data.pad_to_multiple_of` (dividing
  `model.max_position_embeddings`; e.g. `16` for tensor-core alignment or `128` for static buckets)
  — see [config.md](config.md#data-fields-data).

```bash
accelerate launch -m oplm.train --config configs/scaling.yaml --preset 170M \
  train.compile=true train.compile_dynamic=false
```

### Sequence packing

`data.pack_sequences: true` (training only; incompatible with `model.mask_dropout`) packs masked
sequences back-to-back with block-diagonal attention and boundary-isolated Canon convolutions so
logits and gradients match padded rows while removing pad waste. Choose the kernel via
`model.packed_attention` (`flex` or `varlen` for O(sequence²) scaling; `sdpa` for dense fallback;
see [architecture.md, *Attention*](architecture.md#attention)). Eval batches are never packed.

### Token-budget batching (`train.tokens_per_step`, `train.batch_tokens`)

Production runs use token mode (`configs/scaling.yaml`), fixing global capacity per optimizer step
(`train.tokens_per_step`) and per-GPU micro-batch capacity (`train.batch_tokens = rows ×
model.max_position_embeddings`), deriving `gradient_accumulation_steps = tokens_per_step /
(batch_tokens × world_size)`. Requires `data.pack_sequences: true` and `train.max_steps`:

- `TokenBatcher` + `RowFiller` fill `rows` in-order (`first_fit`), producing static `(rows, width)`
  micro-batches (~97–99% fill at width 2048, logged as `train/batch_fill`) with zero shape
  recompiles under `compile_dynamic=false`.
- `train.batch_schedule` (`[{tokens: N, tokens_per_step: M}, ...]`) ramps accumulation at
  cumulative rank-synced `tokens_seen` milestones without changing micro-batch shapes, logging
  `train/tokens_per_step`.
- Each GPU rolls epochs independently (`train/epoch` is the global fractional epoch). Worker-cycle
  save alignment (`_SaveDeferral`, which defers periodic/drain saves in sequence mode until all
  workers complete a cycle) is disabled in token mode. `oplm stream-replay` supports sequence mode
  only.

## Evaluation during training

Configure datasets under `data.eval` (`every: {steps: N}` or `{tokens: N}`, defaulting to
`train.eval_every`). When `train.ema_decay` is active (`n_averaged > 0`), in-loop eval scores
synced `ema.module` weights. All 12 registered eval task types, scheduling semantics, and offline
`oplm eval` live in [evaluation.md](evaluation.md) (per-task keys in
[config.md, *Eval datasets*](config.md#eval-datasets)).

## Checkpointing and resume

Every `train.save_every` optimizer steps (and at `train.save_every_minutes` / `save_final`),
`Trainer` writes a committed directory under `train.output_dir` and updates `latest`:

| Artifact | Contents |
| --- | --- |
| `trainer_state.json` | `global_step`, `epoch`, `samples_seen`, `tokens_seen`, data cursor + `data_fingerprint`, `wandb_run_id`, permanent-save timestamps. |
| `config.yaml` | Full resolved run config (`model`, `train`, `data`, and active `fold`/`distill`/`evo`; no `slurm:`). |
| `hf/` | Standard HuggingFace export (`config.json`, `model.safetensors`, tokenizer) for inference and `train.init_from`. |
| `ema.pt`, `hf_ema/` | EMA tracker and HuggingFace export (when `train.ema_decay` is set; omits frozen LM in Fold). |
| `distill_aux.pt` | 2D contact distillation head + AdamW state (when `distill.contact_weight > 0`). |
| `.metadata` + DCP shards | Parallelism-agnostic model, optimizer (Muon + AdamW), and scheduler state (`torch.distributed.checkpoint`). |
| `rng_state_<rank>.pt`, `scaler.pt` | Per-rank Python/NumPy/torch RNG state, plus fp16 `GradScaler` state when `mixed_precision=fp16`. |
| `KEEP` | Marker file placed inside permanent checkpoints (`keep_every_n_steps` / `keep_every_n_hours`), exempting them from `save_total_limit` rotation. |

Resume an interrupted run with `train.resume_from=<ckpt>` (explicit; overrides `auto_resume`) or
`train.auto_resume=true` (scans `output_dir` for the newest committed checkpoint, pre-validating
candidate files and falling back to the second-newest committed checkpoint if the newest is
corrupt). Raise `train.max_steps` if the original budget was already reached.

## Published checkpoints

Published stable-phase checkpoints are full checkpoint directories containing every artifact above
so readers can branch custom decays off them ([reproduce.md](reproduce.md#starting-from-a-published-checkpoint)).
Each checkpoint names the dataset tag its data cursor refers to
([data.md, *Download the exact training set*](data.md#download-the-exact-training-set)).

> **Pending:** the checkpoint list (step, phase, Hub repo, dataset tag) and cadence (waiting on #62).

## Branching a decay off a checkpoint

`train.resume_from` refuses changed LR/schedule/loop settings (`lr`, `min_lr`, `scheduler`,
`warmup_steps`, `stable_steps`, `wsd_power_alpha`, `wsd_power_tokens`, shrunk `max_steps`, or loop
fields). `train.branch_from` restores weights, optimizer moments, step counters, and (when
`data_fingerprint` matches) the data cursor, while adopting **this** config's LR, `adamw_lr_mult`,
weight decay, and schedule.

For a checkpoint at step `N`, warmup `W = train.warmup_steps`, and desired decay length `D`:

```text
stable_steps = N - W
max_steps    = N + D
```

### Worked example

Hypothetical 50k decay off a step-2.5M checkpoint (`W = 2,000` → `stable_steps = 2,498,000`,
`max_steps = 2,550,000`), starting from the checkpoint's own `config.yaml` + your `slurm:` block:

```bash
{ cat <run>/checkpoint-2500000/config.yaml; awk '/^[^ #]/{p=/^slurm:/} p' configs/scaling.yaml; } > decay-50k.yaml
oplm slurm generate --config decay-50k.yaml --preset 170M --out jobs/decay-50k \
  --name decay-50k train.branch_from=<run>/checkpoint-2500000 train.output_dir=<fresh> \
  train.stable_steps=2498000 train.max_steps=2550000
```

Rules:

- Point `branch_from` at the checkpoint **directory** (not `hf/`), into a fresh `output_dir`.
  Mutually exclusive with `resume_from` and `init_from`; on requeue, a committed checkpoint in
  `output_dir` via `auto_resume` takes precedence so a branched job resumes itself.
- `data_fingerprint` compares `data.train` by shard content and fractions (path-independent): local
  path edits keep the cursor; switching to a different mix (e.g. the decay anneal mix) restarts the
  stream at row 0 with a warning.

## Resuming on different hardware

- **Token mode (production):** Data-exact across **any** world size and worker count (only
  `train.seed` must match). Unconsumed per-stream rows become a `Reshard` event re-striped across
  the new streams (per source pass for mixes when `worker_sources` is present). If the parent
  checkpoint's `config.yaml` baked `gradient_accumulation_steps > 1`, pass
  `train.gradient_accumulation_steps=1` (and a fitting `train.batch_tokens`) when changing GPU
  count so `resolve_token_accumulation` re-derives accumulation.
- **Sequence mode:** Requires matching world size, worker count, per-rank batch size, and seed;
  pass `train.resume_data_position=false` to restart the current epoch from row 0 on different
  hardware.
- **Per-rank RNG sidecars:** Smaller world sizes ignore extra `rng_state_<r>.pt` files; larger
  world sizes reseed new ranks with `train.seed + rank` (with a warning). Set
  `OPLM_ALLOW_MISSING_RNG=1` only if sidecars below the saved count are missing.

## Fault tolerance

All `train.*` fault-tolerance knobs are listed in [config.md, *Train fields*](config.md#train-fields-train);
Slurm requeue/signal wrapper mechanics live in
[slurm.md, *Requeue semantics*](slurm.md#requeue-semantics-drain-budget-and-the-no-progress-guard).

- **Async checkpointing:** Periodic saves run asynchronously via DCP; atomic rename onto
  `checkpoint-<step>/`, `latest` update, and rotation wait until every rank finishes writing.
  Crashes mid-write leave invisible `.tmp` staging directories cleaned up on next start. Drain and
  final saves wait for any in-flight async save first.
- **Drain (`oplm.training.signals.DrainSignal`):** Triggers on `SIGUSR1`, `SIGTERM`, or 600 s
  before `SLURM_JOB_END_TIME`. Finishes the current optimizer step, saves a committed checkpoint,
  writes `.drained` in `output_dir`, and exits `85`. In sequence mode, `_SaveDeferral` aligns saves
  to worker cycles (skipping eval while a drain deferral is pending).
- **W&B continuity:** Persists `wandb_run_id` in `trainer_state.json` and `output_dir/wandb_run_id`
  and resumes the same W&B run. After a crash behind logged steps, `Trainer` rewinds W&B history
  via `resume_from="<id>?_step=<step + 1>"` when the W&B entity enables rewinding (logging a
  warning otherwise).
- **Preflight & non-finite abort:** Startup runs a tiny matmul + all-rank health exchange so sick
  nodes fail fast; any NaN/inf loss aborts all ranks cleanly for rollback on requeue; loss spikes
  `> 3×` EMA log a warning without aborting.
- **HSDP (`train.parallelism=hsdp`) limitations:** Refuses **six** combinations up front:
  `data.eval` (evaluate HSDP checkpoints offline with `oplm eval`), `mixed_precision=fp16`,
  `stability_diagnostics` with `stability_probe_every > 0`, `ema_decay != null`,
  `weight_diag_every > 0`, and `muon_per_head=true` under `optimizer=muon`. Gradient accumulation
  under HSDP also reduce-scatters every micro-batch (`FSDPModule` has no `no_sync`).

### Remote checkpoint mirror

Setting `train.remote_checkpoint_uri` (`s3://`, `gs://`, `file://`; requires `oplm[s3]` for S3)
uploads every committed checkpoint on a background thread via `oplm.training.remote.RemoteStore`
over a dedicated GLOO group. Each node leader uploads its node's DCP shards; rank 0 uploads shared
artifacts (`.metadata`, `trainer_state.json`, `config.yaml`, `hf/`, `ema.pt`/`hf_ema/`,
`distill_aux.pt`) and commits `manifest.json` only after all node leaders confirm the same step.
Only one upload is in flight (newest supersedes queued); failed/divergent rounds leave uncommitted
manifest-less dirs (clean up periodically on long-lived buckets) without blocking training. Drain
waits within `SLURM_JOB_END_TIME - now - 60s` (clamped `[0, 600s]`, or `180s` locally). On
`auto_resume`, rank 0 downloads a newer remote checkpoint into `output_dir` before broadcast (so
multi-node recovery requires a shared filesystem for `output_dir`).

## Logging and monitoring

W&B logs flattened `model/*`, `train/*`, `data/*`, `distill/*`, and `evo/*` config keys at startup.
Every `train.log_every` optimizer steps, `Trainer` logs:

- **Core & window metrics:** `train/loss`, `train/loss_mean`, `train/lr` (and `train/lr_adamw`
  under Muon), `train/epoch`, `train/samples`, `train/tokens`, `train/tokens_per_step` (token
  mode), `train/flops`, `train/mean_seq_len`, `train/batch_fill`, `train/data_wait_s`, and
  `train/grad_norm` / `train/grad_norm_max` / `train/clip_frac` (when `max_grad_norm > 0`).
- **Throughput (after `train.throughput_warmup_steps`, excluding eval/save steps):**
  `train/tokens_per_sec`, `train/step_time_s`, `train/achieved_tflops` (when FLOPs defined), and
  `train/mfu` (when `train.peak_tflops` is set).
- **Straggler & host-memory (`perf/*`, always on):** `perf/gc_max_s`, `perf/gc_gen2_max_s`,
  `perf/gc_gen2_collected`, `perf/data_wait_max_s`, `perf/phase_skew_max_s`,
  `perf/sync_skew_max_s`, `perf/rss_{rank0,min,max}_gb`, `perf/cuda_alloc_retries`, and
  `perf/cuda_host_allocated_max_gb` (plus `perf/gc_sync_s` when synchronized GC fires).
- **Synchronized cyclic GC (`train.gc_collect_every`, `500` default):** Disables automatic main-
  process GC and PyTorch Dynamo's unsynchronized `run_gc_after_compile` hook while active (workers
  keep automatic GC via `enable_worker_gc`) and runs synchronized `gc.collect(1)` every `N` steps
  plus `gc.collect(2)` at eval/checkpoint boundaries and every `10 * N` steps behind a barrier
  ([methods/evidence/synchronized-gc/README.md](methods/evidence/synchronized-gc/README.md)). Both
  `Trainer` startup and `enable_worker_gc` also lift soft `RLIMIT_NOFILE` toward `262,144` (capped
  by the kernel hard limit) so container defaults (`1024`) do not starve multi-node NCCL or
  DataLoader IPC.
- **Opt-in diagnostics:** `train.weight_diag_every` logs `diag/weight_step`,
  `diag/weight_rms/<group>`, and `diag/update_ratio/<group>` (backfill offline via
  `oplm weight-rms <ckpt>...`); `train.stability_diagnostics` attaches
  `StabilityDiagnosticsCallback` (`diag/grad_norm`, `diag/residual_rms/*`, `diag/logit_rms`);
  `evo.diag_every` attaches `EvoDiagnosticsCallback` (`evo_diag/*`).
- **Canon self-check:** On CUDA with `canon_enabled=true`, runs one fp32 Triton-vs-reference parity
  check on the first micro-batch's leading rows before step 1 (`CanonKernelMismatch` aborts).
- **Profiling (`train.profile_start`, `train.profile_steps`):** Writes all-reduce bandwidth,
  synchronized phase medians (`summary_rank<r>.json`), and `torch.profiler` traces
  (`trace_rank0.json`, `top_ops_cpu.txt`, `top_ops_gpu.txt`) to `<output_dir>/profile/`.

## Training tasks (`TrainTask`)

`Trainer(cfg)` auto-selects one of four `TrainTask` implementations (`src/oplm/training/task.py`)
in strict priority order when no explicit `task` argument is passed:

1. **`EvoTask` (`cfg.evo is not None`, checked before `cfg.distill` so Evo + distillation anchor runs select `EvoTask`):**
   CTMC evolutionary annealing over Layer 2 pair shards + optional `t=None` MLM/distillation
   anchor batches ([evo.md](evo.md)).
2. **`DistillMLMTask` (`cfg.distill is not None`):** Per-residue 1D teacher-logit KL (`alpha`,
   `temperature`, `loss_type`, logging `train/loss_ce`, `train/loss_kl`, `train/distill_frac`) and
   optional discarded auxiliary 2D contact head (`AuxContactManager`, `attention` or `pair` head,
   persisted in `distill_aux.pt`, logging `train/loss_contact`, `train/contact_frac`,
   `train/contact_pos_rate`, `train/contact_head_*`). All `distill.*` knobs live in
   [config.md, *Distillation fields (`distill.*`)*](config.md#distillation-fields-distill).
3. **`FoldTask` (`cfg.fold is not None`):** `OplmForFolding` structure-head training on
   `STRUCTURE_SCHEMA` v2 shards ([fold.md, *Losses and training*](fold.md#losses-and-training)).
4. **`MLMTask` (default):** Standard dynamic-masking MLM over `OplmForMaskedLM`.

## Training a separate looped stage

Use `train.init_from` to launch a weights-only new stage (fresh optimizers, LR schedule, data
position, counters, and W&B run) from a local HF export or `<ckpt>` (`hf/`, or `<ckpt>/hf_ema`
for EMA weights) into a distinct `train.output_dir`. This supports both looped stages and
`OPLM.evo` annealing ([evo.md](evo.md)):

```bash
oplm train --config parent.yaml \
  train.init_from=outputs/parent/checkpoint-1000000/hf \
  train.output_dir=outputs/looped \
  train.max_steps=500000 model.num_loops=2 model.loop_strategy=stack
```

- When warm-starting an unlooped checkpoint into Step-2 stacked loop extensions
  (`model.loop_input_injection`, `model.loop_gate`, `model.loop_untie_norms`,
  `model.loop_step_conditioning`; see [config.md, *Shared-layer looping*](config.md#shared-layer-looping)
  and [architecture.md](architecture.md#shared-layer-looping)), only newly enabled extension keys
  may be absent from the source checkpoint (`loop_untie_norms=true` copies pass-0 norms to revisit
  passes; `loop_gate_init=0.0` starts revisits as an exact identity).
- A resolved `resume_from` or `auto_resume` checkpoint always takes precedence over `init_from`
  and validates physical depth and all loop fields before loading state.

## Programmatic API and troubleshooting

```python
from oplm.config import load_config
from oplm.training import Trainer, TrainerCallback

class PrintLoss(TrainerCallback):
    def on_log(self, trainer, metrics, step):
        if "train/loss" in metrics:
            print(f"step {step}: loss={metrics['train/loss']:.4f}")

cfg = load_config(["--config", "configs/scaling.yaml", "train.max_steps=1000"])
Trainer(cfg, callbacks=[PrintLoss()]).train()
```

- **OOM / fp16 instability:** Lower `train.batch_tokens` / `train.batch_size`, enable
  `model.gradient_checkpointing=true`, and use `bf16` on Ampere/Hopper/Blackwell GPUs.
- **Data starvation:** Raise `data.num_workers` and `data.prefetch_factor` (monitor
  `perf/data_wait_max_s`).
- **Tiny model + Muon error:** If a toy model has no eligible 2-D hidden weights, use
  `train.optimizer=adamw`.
- **Triton cache permissions:** `Trainer` defaults `TRITON_CACHE_DIR` under `~/.cache/oplm`;
  override via environment variable if needed.

## See also

- [reproduce.md](reproduce.md), [slurm.md](slurm.md), [mup-lr.md](mup-lr.md), [config.md](config.md), [testing.md](testing.md).
