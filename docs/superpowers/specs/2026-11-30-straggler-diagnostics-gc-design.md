# All-rank straggler diagnostics and synchronized GC — design

Issue: #161. Date: 2026-11-30.

## Intent and why

On 16–32 node `oplm` pretraining runs (`miniprod-400M-stable` on 128 GPUs, `miniprod-800M-stable`
and `miniprod-1B-stable` on 256 GPUs), periodic Gaussian-shaped slow waves (`+250–1,100 ms/step`
across 40–100 consecutive steps; period `~458` steps on `800M`, `~249` steps on `1B`) start
synchronized after launch or restart and decohere over days. As ranks drift out of phase, `p90`
step time falls while `p10` and median climb by ~35–40% (`800M`: `0.338s → 0.536s`; `1B`:
`0.588s → 0.988s`), wasting ~100 B200 GPUs of throughput on a 256-GPU run.

Forensics on `#161` ruled out the Parquet dataloader/DFS and network fabric: clean troughs hold
`0.338s`/`0.588s` across many shard boundaries, concurrent jobs do not cross-correlate in wall
clock (`r = 0.059`), high-resolution telemetry shows node-0 GPUs dropping to idle power during
waves (pure NCCL wait on straggler ranks), and periods lock to step count rather than wall clock.
All three runs (`400M`, `800M`, `1B`) ran with `gradient_checkpointing: false`, leaving
`DDPOptimizer` active at PyTorch's 25 MB fp32 bucket cap (`~155` subgraphs/buckets per step on
`800M` vs `~285` on `1B` — a `1.84×` ratio matching `458 / 249 = 1.84×`, with `+1.0` net tracked
GC container per DDP bucket per step). Meanwhile:

1. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` eliminated a second `270`-step beating wave
   on `1B` and halved `800M` peak height, showing CUDA caching-allocator retries can also produce
   periodic waves.
2. `1B` node-0 `system.memory_percent` crept from `7.1% → 17.0%` over 4 days while `800M` stayed
   at `11.5%–12.2%` on an identical data pipeline.

Today `Trainer` leaves CPython cyclic GC unmanaged and logs `train/data_wait_s` from rank 0 only,
giving zero visibility into ranks `1..N-1`. We want one small PR that (1) adds low-overhead,
always-on all-rank straggler and memory attribution so the first ~1,000 steps on 32 nodes
definitively identify the root cause, and (2) adds an opt-in rank-synchronized GC mode
(`train.gc_collect_every`) so the same 32-node allocation can immediately A/B the fix across
`>=2,000` steps.

## Goals

1. Always-on straggler and memory diagnostics emitted every `train.log_every` optimizer steps under
   `perf/*`, covering all ranks with negligible overhead (`<5 μs/step` amortized, zero added
   `torch.cuda.synchronize()` calls) plus a single `logger.info` outlier line when a window stalls.
2. Opt-in rank-synchronized cyclic GC (`train.gc_collect_every`, default `null` / unmanaged) that
   disables automatic cyclic GC in the training process while keeping automatic GC enabled in
   `DataLoader` worker subprocesses across initial spawn and epoch rollovers.
3. Single-PR delivery so one 32-node reservation can run both the `~1,000`-step unmodified baseline
   attribution and the `>=2,000`-step `train.gc_collect_every` verification run from `#161`.

## Non-goals

- Changing the default of `train.gc_collect_every` from `null` before the 32-node A/B run confirms
  root cause and flat step times (flipping `base.yaml` + recording `docs/methods/` follows once the
  cluster verification succeeds).
- Adding `train.ddp_bucket_cap_mb` or changing `DDPOptimizer` settings in this PR (clean troughs
  already hit `0.338s`/`0.588s` at 25 MB buckets; easy follow-up if diagnostics implicate subgraph
  bucket count).
- Per-step W&B logging or per-phase `torch.cuda.synchronize()` timing (already covered by opt-in
  `StepProfiler` via `train.profile_start`).

## Anti-goals

- **Perturbing the phenomenon we are measuring.** Calling `torch.cuda.memory_stats()` every step
  allocates a ~200-key Python dict per step and accelerates GC; adding `cuda.synchronize()` hides
  CPU/GPU overlap and inflates step time.
- **Disabling GC inside forked `DataLoader` workers.** Calling `gc.disable()` in the main process
  before `iter(dataloader)` (at train start or epoch rollover) causes forked workers to inherit
  disabled GC with nothing ever calling `gc.collect()` in them, risking silent worker OOMs.
- **Leaking process-global `gc` state across runs.** In-process callers (`pytest`, sweeps) that
  construct multiple `Trainer` instances must have `gc.callbacks` removed and `gc` re-enabled on
  exit, including on exceptions.
- **Desynchronized collectives.** Any collective added for diagnostics or GC synchronization must
  execute unconditionally on every rank on the exact same optimizer step.

## Constraints

- `_reduce_step_flags` (`src/oplm/training/trainer.py`) uses a `SUM` reduce; `MAX`/`MIN` metrics
  cannot piggyback on it and instead run once per `train.log_every` steps inside `_log_step`
  (which already executes on every rank at `global_step % log_every == 0` after drain/non-finite
  exits are resolved).
- `dcp.async_save` uses its own dedicated `_checkpoint_process_group`, so issuing diagnostics
  `all_reduce`s on the default process group from the main thread cannot race background saves.
- Must work identically across `parallelism="ddp"` and `"hsdp"`, token mode and sequence mode,
  `gradient_accumulation_steps >= 1`, single-process (`num_processes == 1`, CPU or 1 GPU, with no
  `torch.distributed` collectives), and all `TrainTask` implementations (`MLMTask`,
  `DistillMLMTask`, `FoldTask`).
- `ty check src/`, `ruff check src/`, `ruff format --check src/`, and `tests/test_docs.py` must
  stay clean.

## Approaches considered

1. **Focused `straggler.py` helper + opt-in `train.gc_collect_every` (chosen).**
   A self-contained `src/oplm/training/straggler.py` module providing `StragglerMonitor` and
   `GcController`, wired into `Trainer.train()` / `Trainer._log_step()`, plus `gc.enable()` in the
   sequence and fold `DataLoader` `worker_init_fn`s. Smallest complete diff, one new config knob,
   and clean separation from `Trainer`'s body.
2. **Approach 1 + opt-in `train.ddp_bucket_cap_mb` (deferred).**
   Also wires `DistributedDataParallelKwargs(bucket_cap_mb=...)` into `Accelerator` so
   `DDPOptimizer` creates ~10× fewer subgraphs/all-reduces on `1B`. Deferred because clean troughs
   already meet the `0.338s`/`0.588s` target at 25 MB buckets; trivial to add later if needed.
3. **`TrainerCallback` implementation (ruled out).**
   `TrainerCallback` hooks (`on_log`, `on_eval_end`, etc.) only fire on the main process and cannot
   time in-step phases (`data_wait`, `forward`, `backward`, `optimizer`, `sync`).

## Design

### 1. Configuration (`src/oplm/config.py`, `src/oplm/configs/train/base.yaml`)

Add one field to `TrainConfig` (and matching default in `src/oplm/configs/train/base.yaml`):

```yaml
  # Disable automatic Python cyclic GC in the training process and run rank-synchronized
  # gc.collect(1) every N optimizer steps (plus full gc.collect() at eval/checkpoint
  # boundaries and every 10*N steps). null leaves automatic GC untouched.
  gc_collect_every: null
```

- Type: `int | None = None`.
- Validation in `TrainConfig.__post_init__`: when not `None`, reject `bool` (`isinstance(v, bool)`)
  or non-`int` or `<= 0` with `ValueError("gc_collect_every must be an int > 0 when set, ...")`.

### 2. All-rank straggler & memory monitor (`src/oplm/training/straggler.py`)

`StragglerMonitor` is always active in `Trainer.train()`.

**Per-step tracking (local only, zero collectives, zero CUDA syncs):**
- Installs a `gc.callbacks` function on `enter()` and removes it on `close()`. While a training
  optimizer step is open (`in_step == True`), `"start"` records `time.perf_counter()` and `"stop"`
  adds elapsed wall time to the current optimizer step's `step_gc_s` (all generations) and, when
  `info["generation"] == 2`, `step_gc_gen2_s`. Collections run deliberately outside an open step
  (eval, checkpoint, or `GcController`) do not pollute `step_gc_s`.
- Wraps the six step phases from `profiling.PHASES` (`data_wait`, `forward`, `backward`, `clip`,
  `optimizer`, `sync`) in `Trainer.train()` with unsynced CPU `perf_counter()` timers accumulated
  across all micro-batches of the current optimizer step, partitioned for attribution into:
  - `WORK_PHASES = ("data_wait", "forward", "backward", "optimizer")` — phases where a CPU, GC,
    allocator, or Muon straggler records the **largest** (`argmax`) duration.
  - `SYNC_PHASES = ("clip", "sync")` — host-sync / collective-wait barriers (`float(_last_grad_norm)`,
    `loss.item()`, `_reduce_step_flags`) where unstalled *victim* ranks wait on upstream stragglers
    (`argmax` is a victim, while a pure-GPU straggler that arrived last records `argmin`).
- At `end_step()` (called right after `_reduce_step_flags` completes): updates per-window local
  maxima (`window_gc_max_s`, `window_gc_gen2_max_s`, and `window_phase_max_s[phase]` for each of
  the 6 phases) and resets per-step accumulators.

**Window summary at `log_every` (`summarize_and_reset()`):**
- Reads once per window (O(1) / low frequency):
  - `gc.get_stats()[2]["collected"]` delta since last window → `gen2_collected_delta`.
  - On CUDA (`device.type == "cuda"` and `torch.cuda.is_available()`):
    - `torch.cuda.memory_stats(device).get("num_alloc_retries", 0)` delta → `alloc_retries_delta`.
    - `torch.cuda.host_memory_stats().get("allocated_bytes.current", 0)` (active + cached pinned
      host pool owned from CUDA by `CachingHostAllocator`; guarded with
      `hasattr(torch.cuda, "host_memory_stats")`) → `cuda_host_allocated_bytes`.
  - Main-process resident memory (`VmRSS`) from `/proc/self/statm` (`resident_pages * page_size`,
    falling back to `resource.getrusage` on non-Linux) → `rss_bytes`.
- **Cross-rank reduction (`num_processes > 1` and `dist.is_initialized()`):**
  - Packs local maxima into a single 1-D `torch.int64` tensor on `accelerator.device` using
    `(clamped_value << 16) | (rank & 0xFFFF)` (supports up to 65,535 ranks; microsecond durations
    can reach `2^47 - 1` μs ≈ 4.4 years without int64 sign overflow; byte counts are stored in KiB
    so values up to `128 PiB` fit cleanly):
    - `gc_max_us`, `gc_gen2_max_us`, `gen2_collected_delta`, `alloc_retries_delta`,
      `rss_kib`, `cuda_host_allocated_kib`, plus the 6 `window_phase_max_us[phase]` entries
      (12 `int64` elements = 96 bytes).
    - Runs **one** `dist.all_reduce(max_buf, op=dist.ReduceOp.MAX)`, yielding both the global max
      and the exact `argmax` rank ID for every slot.
  - Packs `rss_kib` plus the 6 `window_phase_max_us[phase]` entries using the same
    `(clamped_value << 16) | (rank & 0xFFFF)` layout into a 7-element `torch.int64` tensor
    (56 bytes) and runs **one** `dist.all_reduce(min_buf, op=dist.ReduceOp.MIN)`, yielding both
    the global min and `argmin` rank ID for every slot.
    - For each phase `p`, `phase_skew_s[p] = max_rank(window_phase_max[p]) - min_rank(window_phase_max[p])`.
      Comparing `window_phase_max` across ranks cancels out legitimate step-to-step batch-size
      variation while isolating cross-rank straggler excess whenever at least one rank was
      unstalled during the `log_every` window.
  - On `num_processes == 1`: skips collectives; max and min equal local values (`skew = 0.0`,
    `argmax_rank = argmin_rank = 0`).
- **Emitted W&B metrics (returned dict merged into `_log_step`'s `metrics`):**
  - `perf/gc_max_s`: worst single-step Python GC pause on any rank in the window.
  - `perf/gc_gen2_max_s`: worst single-step Gen-2 Python GC pause on any rank in the window.
  - `perf/gc_gen2_collected`: max Gen-2 collected-object count across ranks over the window.
  - `perf/cuda_alloc_retries`: max `num_alloc_retries` delta across ranks over the window (CUDA only).
  - `perf/data_wait_max_s`: worst single-step `data_wait` on any rank in the window.
  - `perf/phase_skew_max_s`: `max_p phase_skew_s[p]` across `WORK_PHASES` (`data_wait`, `forward`,
    `backward`, `optimizer`; `0.0` on single process). Excludes victim-wait barriers (`clip`, `sync`)
    so `argmax` identifies the stalling phase and rank rather than waiting peers.
  - `perf/sync_skew_max_s`: `max_p phase_skew_s[p]` across `SYNC_PHASES` (`clip`, `sync`; `0.0` on
    single process), surfacing pure GPU/NIC kernel stragglers that do not stall CPU launch.
  - `perf/rss_rank0_gb`: rank-0 main-process RSS in GiB (`bytes / 2**30`).
  - `perf/rss_max_gb`: max main-process RSS across all ranks in GiB.
  - `perf/rss_min_gb`: min main-process RSS across all ranks in GiB.
  - `perf/cuda_host_allocated_max_gb`: max CUDA pinned-host pool bytes (`allocated_bytes.current`)
    across ranks in GiB (CUDA only).
- **Outlier log line (main process only, past `throughput_warmup_steps`):**
  When `gc_max_s >= 0.05` or `alloc_retries_max > 0` or `phase_skew_max_s >= 0.10` or
  `sync_skew_max_s >= 0.10`, logs a single `logger.info` line with step, worst GC pause + `argmax`
  rank, alloc retries + `argmax` rank, dominant `WORK_PHASES` skew + `argmax` rank, and (when
  `sync_skew_max_s >= 0.10`) dominant `SYNC_PHASES` skew + `argmin` rank (the last rank to arrive
  at the barrier).

### 3. Synchronized GC controller & worker safety (`straggler.py`, `loaders.py`, `fold/training.py`)

- **Worker init (`_enable_worker_gc(worker_id: int) -> None`):**
  Module-level picklable function calling `gc.enable()`, passed as `worker_init_fn` whenever
  `num_workers > 0` in:
  - `src/oplm/data/sequence/loaders.py` (`_build_dataloader` — covers both training and lazy
    sequence-eval dataloaders).
  - `src/oplm/fold/training.py` (`FoldTask.build_dataloader`).
- **`GcController(every: int | None)`:**
  - When `every is None`: complete no-op (`enter()`, `maybe_collect(...)`, `close()` do nothing).
  - `enter()` (called in `Trainer.train()` after `data_iter = iter(self.dataloader)`): records
    `self._was_enabled = gc.isenabled()`, runs `gc.collect()`, and calls `gc.disable()`.
  - `maybe_collect(global_step: int, *, full: bool = False) -> float | None`:
    - Runs **outside** both `StragglerMonitor`'s `in_step` window and `Trainer`'s
      `_step_timer_start` throughput window (right before `self._step_timer_start = time.perf_counter()`
      at the bottom of the optimizer step).
    - Triggers full `gc.collect(2)` when `full=True` (an eval task ran on this step or a checkpoint
      save triggered on this step — both conditions are rank-identical) **or**
      `global_step % (10 * every) == 0` (bounds Gen-2 memory even on runs with eval and periodic
      saves disabled).
    - Otherwise triggers `gc.collect(1)` when `global_step % every == 0`.
    - Returns elapsed collection seconds on this rank (or `None` when nothing ran); `Trainer`
      records the latest sync-GC pause so the next `_log_step` emits `perf/gc_sync_s` (rank-0 wall
      time of the synchronized collection) when `gc_collect_every` is enabled.
  - `close()` (called in `Trainer.train()`'s `finally` block): restores `gc.enable()` if
    `self._was_enabled` was `True`.

### 4. `Trainer` integration (`src/oplm/training/trainer.py`)

- Instantiate `StragglerMonitor(self.accelerator)` and `GcController(cfg.gc_collect_every)` at the
  top of `Trainer.train()`.
- Enter `StragglerMonitor` and (after `data_iter = iter(self.dataloader)`) `GcController`; close
  both in `finally:` before `self.accelerator.end_training()`.
- Open the monitor step alongside `step_open = True`, wrap the 6 phases (`data_wait`, `forward`,
  `backward`, `clip`, `optimizer`, `sync`) alongside `StepProfiler`'s `phase(...)`, and close the
  monitor step right after `_reduce_step_flags` finishes.
- In `_log_step`, merge `self._straggler_monitor.summarize_and_reset(...)` into `metrics` (keeping
  `train/data_wait_s` and `train/step_time_s` unchanged).
- At the end of the optimizer step (after eval and checkpoint trigger, before restarting
  `self._step_timer_start`), call
  `gc_ctl.maybe_collect(self.global_step, full=bool(eval_metrics) or last_step_did_save)`.

### 5. Cluster verification plan (Alava, 32 nodes, post-merge)

In one 32-node `miniprod-1B` (or `800M`) allocation with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`:
1. **Arm 1 — Baseline attribution (`~1,000` steps, `train.gc_collect_every=null`):** spans ~4 full
   cycles of `1B`'s 249-step wave; inspect `perf/gc_gen2_max_s`, `perf/gc_gen2_collected`,
   `perf/cuda_alloc_retries`, `perf/data_wait_max_s`, `perf/phase_skew_max_s`,
   `perf/sync_skew_max_s`, `perf/rss_*_gb`, `perf/cuda_host_allocated_max_gb`, and outlier rank
   logs.
2. **Arm 2 — Candidate fix (`>=2,000` steps, `train.gc_collect_every=500`):** verify `perf/gc_max_s`
   drops to ~0 during steps and `train/step_time_s` holds flat `~0.59s` (`1B`) / `~0.34s` (`800M`)
   with no periodic Gaussian waves or floor creep.

## Testing and documentation

- **Fast tests (`tests/training/test_straggler.py`, `tests/training/test_config.py`):**
  - `TrainConfig` validation for `gc_collect_every` (`None`, positive ints, `0`, negative, `bool`),
    plus `base.yaml` key coverage (existing `test_config.py` check).
  - `StragglerMonitor`: `gc.callbacks` registration/cleanup, Gen-0 vs Gen-2 pause attribution,
    ignoring out-of-step `gc.collect()`, bit-packing/unpacking `(value << 16) | rank` across boundary
    ranks (`0`, `255`, `65535`) and large durations without overflow, `WORK_PHASES` (`argmax`
    straggler) vs `SYNC_PHASES` (`argmin` straggler, not victim `rank=N-1`) attribution via
    mocked/multi-rank reduction, and end-to-end `perf/*` keys emitted by a short CPU
    `Trainer.train()`.
  - `GcController` + DataLoader workers: `gc.isenabled()` disabled during `train()` and restored on
    normal return and exception; `maybe_collect` Gen-1 vs Gen-2 schedule (`every`, `10 * every`,
    `full=True`); spawned/forked `DataLoader(num_workers=1)` worker observes `gc.isenabled() is True`
    even when the parent process called `gc.disable()`.
- **Docs (`docs/training.md`, `docs/config.md`):**
  - Document `perf/*` straggler/memory metrics under *Logging and monitoring* in `docs/training.md`.
  - Document `train.gc_collect_every` in `docs/training.md` and `docs/config.md` (*Train fields*).

## Builder's proposals (check while reading)

- Put the new always-on metrics under `perf/*` (collapsible W&B panel separate from `train/loss` and
  `train/lr`, still indexed by `train/global_step`) while leaving existing `train/data_wait_s` and
  `train/step_time_s` untouched.
- Reuse `profiling.PHASES` (`data_wait`, `forward`, `backward`, `clip`, `optimizer`, `sync`),
  splitting skew attribution into `WORK_PHASES` (`perf/phase_skew_max_s`, `argmax` = straggler) vs
  `SYNC_PHASES` (`perf/sync_skew_max_s` over `clip`/`sync`, where victim ranks wait and a pure-GPU
  straggler is `argmin`) so victim barrier waits never mask the true straggler phase/rank.
- Read `torch.cuda.host_memory_stats()["allocated_bytes.current"]` (`perf/cuda_host_allocated_max_gb`)
  for PyTorch's `CachingHostAllocator` active + cached pinned pool.
- Trigger full `gc.collect(2)` at `10 * gc_collect_every` in addition to eval/checkpoint steps so
  runs with eval and periodic saves disabled still bound Gen-2 cyclic memory.
- Keep `rss_min_gb`, `rss_max_gb`, and `rss_rank0_gb` in `perf/*` so rank-0-only vs all-node host
  RAM growth is visible directly in W&B without SSHing into nodes.

## Left to the builder

Exact helper method/class signatures inside `src/oplm/training/straggler.py`, outlier log message
formatting, and reuse of existing tiny-model test fixtures in `tests/training/`.
