# All-Rank Straggler Diagnostics & Synchronized GC Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add always-on, low-overhead all-rank straggler/memory diagnostics (`perf/*`) and opt-in rank-synchronized cyclic GC (`train.gc_collect_every`) so a single 32-node run can attribute and eliminate periodic step-time waves and multi-day floor creep (#161).

**Architecture:** A new `src/oplm/training/straggler.py` module provides `StragglerMonitor` (in-step `gc.callbacks` + unsynced 6-phase `perf_counter()` timers reduced once per `log_every` window via bit-packed `int64` `MAX`/`MIN` collectives) and `GcController` (`gc.disable()` in the main process + periodic out-of-step `gc.collect(1)` / `gc.collect(2)`), while DataLoader `worker_init_fn`s explicitly re-enable GC in forked workers. `Trainer` chains `StragglerMonitor.phase` onto its existing 6 phase blocks, merges `perf/*` metrics in `_log_step`, and restores process-global `gc` state in `finally`.

**Tech Stack:** Python 3.11+ (`gc`, `resource`, `/proc/self/statm`), PyTorch (`torch.distributed`, `torch.cuda.memory_stats`, `torch.cuda.host_memory_stats`), Accelerate, pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-straggler-diagnostics-gc-design.md`

## Global Constraints

- From `main` synced with `origin/main` (create a fresh worktree off `origin/main`; do not disturb untracked files in the root checkout).
- Zero `torch.cuda.synchronize()` calls added to unprofiled steps; `torch.cuda.memory_stats()` / `host_memory_stats()` / `gc.get_stats()` read only once per `train.log_every` window, never every step.
- Every collective (`dist.all_reduce` `MAX` and `MIN`) runs unconditionally on every rank inside `_log_step` only when `accelerator.num_processes > 1` and `dist.is_initialized()`.
- `gc.callbacks` hook and `gc.isenabled()` state are always restored on `Trainer.train()` exit (normal return, drain `SystemExit`, or exception).
- `DataLoader` workers (`num_workers > 0`) always run `gc.enable()` via a picklable module-level `worker_init_fn` in both sequence and fold dataloaders.
- `.venv/bin/python -m pytest -m "not slow" -q`, `ruff check src/`, `ruff format --check src/`, `ty check src/`, and `tests/test_docs.py` must be clean.

## Review Focus

- **Out-of-step `gc.collect()` polluting `perf/gc_max_s`:** Collections outside `begin_step()`..`end_step()` (eval, checkpoint, `GcController`) must leave `perf/gc_max_s == 0.0`, while an in-step collection records `> 0.0`.
- **Barrier-wait (`clip`/`sync`) masking the true straggler rank:** When rank 1 stalls in `backward` and peers wait in `clip`, `perf/phase_skew_max_s` attributes `backward` + `argmax` rank `1` (not victim `clip` + rank `N-1`); when *only* `clip`/`sync` skews (pure GPU straggler arriving last), `perf/sync_skew_max_s` attributes `argmin` rank `1`.
- **Parent `gc.disable()` leaking to workers or surviving an exception:** Raising mid-training (e.g. non-finite loss) restores `gc.isenabled() is True` and removes the callback from `gc.callbacks`; a `DataLoader(num_workers=1)` worker spawned while parent `gc` is disabled still sees `gc.isenabled() is True`.
- **CPU-only / missing `host_memory_stats` / negative counter deltas:** On CPU (`device.type != "cuda"`), `perf/cuda_alloc_retries` and `perf/cuda_host_allocated_max_gb` are omitted; negative deltas clamp to `0` so `(value << 16) | rank` never underflows into negative `int64`.
- **`bool` config value & `gradient_accumulation_steps > 1`:** `TrainConfig(gc_collect_every=True)` raises `ValueError`; across multiple micro-batches in one optimizer step, `StragglerMonitor` sums micro-batch phase and GC durations over the whole optimizer step before taking the window max.

---

### Task 1: Config knob, `GcController`, and DataLoader worker GC guard

**Files:**
- Modify: `src/oplm/config.py` (`TrainConfig` field + `__post_init__` validation)
- Modify: `src/oplm/configs/train/base.yaml` (add `gc_collect_every: null`)
- Create: `src/oplm/training/straggler.py` (`enable_worker_gc`, `GcController`)
- Modify: `src/oplm/data/sequence/loaders.py:250-263` (`_build_dataloader`)
- Modify: `src/oplm/fold/training.py:220-229` (`FoldTask.build_dataloader`)
- Modify: `tests/training/conftest.py:84-190` (`tiny_train_cfg` `gc_collect_every` kwarg)
- Test: `tests/training/test_config.py`, `tests/training/test_straggler.py`

**Interfaces:**
- Produces:
  - `TrainConfig.gc_collect_every: int | None = None`
  - `oplm.training.straggler.enable_worker_gc(worker_id: int) -> None`
  - `oplm.training.straggler.GcController(every: int | None)` with `enter() -> None`, `maybe_collect(global_step: int, *, full: bool = False) -> float | None`, `close() -> None`

- [ ] **Step 1: Write failing tests** in `tests/training/test_config.py` and `tests/training/test_straggler.py`:
  - In `test_config.py`: `test_gc_collect_every_validation` checking `load_config([])` has `cfg.train.gc_collect_every is None`, `TrainConfig(gc_collect_every=500)` succeeds, and `0`, `-10`, `True`, `False`, `1.5` (via OmegaConf/direct) raise `ValueError`.
  - In `test_straggler.py`:
    - `test_gc_controller_noop_when_none`: `GcController(None)` leaves `gc.isenabled()` untouched and `maybe_collect(1, full=True)` returns `None`.
    - `test_gc_controller_schedule_and_restore` (monkeypatching `gc.collect` to record `generation` args): `enter()` runs full `gc.collect()` and disables `gc`; with `every=5`, `maybe_collect` returns `None` at steps `1..4`, calls `gc.collect(1)` at `5` and `45`, calls `gc.collect(2)` at `50` (`10 * every`) and at `7` when `full=True`; `close()` restores `gc.isenabled() is True` (and stays disabled if `gc` was already disabled before `enter()`).
    - `test_dataloader_worker_enables_gc_when_parent_disabled`: disable `gc` in `try/finally`, iterate a 1-worker `DataLoader` built with `worker_init_fn=enable_worker_gc` over an `IterableDataset` yielding `gc.isenabled()`, assert the worker yielded `True` while parent remained `False`.
    - `test_sequence_and_fold_loaders_wire_worker_init_fn`: verify both `_build_dataloader` (`loaders.py`) and `FoldTask.build_dataloader` (`fold/training.py`, or its shared helper) set `loader.worker_init_fn is enable_worker_gc` when `num_workers > 0` and `None` when `0`.
- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/python -m pytest tests/training/test_config.py -k gc_collect_every tests/training/test_straggler.py -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'oplm.training.straggler'` / missing `gc_collect_every`).
- [ ] **Step 3: Implement config, `GcController`, and `worker_init_fn` wiring**
  - Add `gc_collect_every: int | None = None` to `TrainConfig`, `base.yaml`, and `tiny_train_cfg`; reject `isinstance(self.gc_collect_every, bool) or not isinstance(self.gc_collect_every, int) or self.gc_collect_every <= 0` when not `None`.
  - Implement `enable_worker_gc` and `GcController` in `src/oplm/training/straggler.py`.
  - Pass `worker_init_fn=enable_worker_gc if num_workers > 0 else None` in `_build_dataloader` (`loaders.py`) and `FoldTask.build_dataloader` (`fold/training.py`).
- [ ] **Step 4: Run tests and static checks**
  Run: `.venv/bin/python -m pytest tests/training/test_config.py tests/training/test_straggler.py -q && ruff check src/ && ty check src/`
  Expected: PASS and 0 diagnostics.
- [ ] **Step 5: Commit**
  `git commit -m "feat(training): add gc_collect_every config, GcController, and worker GC guard"`

---

### Task 2: `StragglerMonitor` (in-step tracking, bit-packed reductions, skew & memory stats)

**Files:**
- Modify: `src/oplm/training/straggler.py`
- Test: `tests/training/test_straggler.py`

**Interfaces:**
- Consumes: `oplm.training.profiling.PHASES` (`("data_wait", "forward", "backward", "clip", "optimizer", "sync")`)
- Produces:
  - `WORK_PHASES = ("data_wait", "forward", "backward", "optimizer")`
  - `SYNC_PHASES = ("clip", "sync")`
  - `_pack_rank_value(value: int, rank: int) -> int`, `_unpack_rank_value(packed: int) -> tuple[int, int]`
  - `StragglerMonitor(accelerator: Accelerator)` with:
    - `enter() -> None`, `close() -> None`
    - `begin_step() -> None`, `end_step() -> None`
    - `phase(name: str) -> Iterator[None]`
    - `summarize_and_reset(*, step: int, log_outliers: bool) -> dict[str, float]`

- [ ] **Step 1: Write failing tests** in `tests/training/test_straggler.py`:
  - `test_pack_unpack_rank_value_boundaries`: round-trips `(0, 0)`, `(0, 255)`, `(123_456_789, 65535)`, `(10**12, 143)` cleanly; negative `value` clamps to `0`; `MAX` over packed ints breaks ties toward higher rank and `MIN` toward lower rank while strictly ordering by `value` first.
  - `test_gc_callbacks_scoped_to_open_step`: with `StragglerMonitor` entered on a single-process stub accelerator (`num_processes=1, process_index=0, is_main_process=True, device=torch.device("cpu")`), calling `gc.collect()` *outside* `begin_step()`..`end_step()` leaves `perf/gc_max_s == 0.0`, whereas calling `gc.collect(0)` vs `gc.collect(2)` *inside* an open step sets `perf/gc_max_s > 0.0` (and `perf/gc_gen2_max_s == 0.0` for Gen-0, `> 0.0` for Gen-2); `close()` removes the callback from `gc.callbacks` (idempotent on double `close()`).
  - `test_microbatch_accumulation_within_step`: two `phase("forward")` calls inside one `begin_step()`..`end_step()` sum together before updating the window max, while a second shorter step keeps the first step's max.
  - `test_work_vs_sync_skew_and_straggler_rank_attribution` (monkeypatching the monitor's `_reduce_max` / `_reduce_min` over simulated 4-rank tensors):
    - Case A (CPU/GC stall on rank 1): rank 1 has `backward=250ms, clip=5ms`; ranks `0, 2, 3` have `backward=50ms, clip=205ms`. Assert `perf/phase_skew_max_s == pytest.approx(0.20, abs=1e-3)`, `perf/sync_skew_max_s == pytest.approx(0.20, abs=1e-3)`, and the outlier log (`caplog` with `log_outliers=True`) reports `backward` rank `1` (never victim `clip` rank `3`).
    - Case B (pure GPU stall on rank 2): `WORK_PHASES` identical across ranks (`50ms`), rank 2 has `clip=5ms`, ranks `0, 1, 3` have `clip=205ms`. Assert `perf/phase_skew_max_s == 0.0`, `perf/sync_skew_max_s == pytest.approx(0.20, abs=1e-3)`, and the outlier log reports `clip` `argmin` rank `2`.
  - `test_cpu_omits_cuda_keys_and_mocked_cuda_reads_allocated_bytes`: on CPU device, `perf/cuda_alloc_retries` and `perf/cuda_host_allocated_max_gb` are absent while `perf/rss_{rank0,min,max}_gb` are `> 0`; with a mocked CUDA stats provider returning `memory_stats -> {"num_alloc_retries": 3}` and `host_memory_stats -> {"allocated_bytes.current": 2 * 2**30}`, assert `perf/cuda_alloc_retries == 3.0` and `perf/cuda_host_allocated_max_gb == pytest.approx(2.0)` (and a subsequent lower `num_alloc_retries` clamps delta to `0.0`).
- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/python -m pytest tests/training/test_straggler.py -v`
  Expected: FAIL (`ImportError` on `StragglerMonitor`).
- [ ] **Step 3: Implement `StragglerMonitor` in `src/oplm/training/straggler.py`**
  - Follow Spec §2: 12-slot `int64` `MAX` buffer and 7-slot `int64` `MIN` buffer using `_pack_rank_value`, reduced via `dist.all_reduce` when `accelerator.num_processes > 1` and `dist.is_available()` and `dist.is_initialized()`.
  - Read `/proc/self/statm` (`int(fields[1]) * os.sysconf("SC_PAGE_SIZE")`, `resource.getrusage` fallback), `gc.get_stats()[2]["collected"]` delta, and (when `device.type == "cuda"` and `torch.cuda.is_available()`) `torch.cuda.memory_stats(device).get("num_alloc_retries", 0)` delta + `torch.cuda.host_memory_stats().get("allocated_bytes.current", 0)` (guarded by `hasattr`).
  - Emit the outlier `logger.info` on `accelerator.is_main_process` when `log_outliers=True` and `gc_max_s >= 0.05 or alloc_retries_max > 0 or phase_skew_max_s >= 0.10 or sync_skew_max_s >= 0.10`.
- [ ] **Step 4: Run tests and static checks**
  Run: `.venv/bin/python -m pytest tests/training/test_straggler.py -q && ruff check src/ && ty check src/`
  Expected: PASS and 0 diagnostics.
- [ ] **Step 5: Commit**
  `git commit -m "feat(training): add StragglerMonitor with bit-packed rank attribution"`

---

### Task 3: `Trainer` integration and 2-rank Gloo collective test

**Files:**
- Modify: `src/oplm/training/trainer.py:930-1310, 1510-1590`
- Create: `tests/training/_straggler_worker.py`
- Test: `tests/training/test_straggler.py`

**Interfaces:**
- Consumes: `StragglerMonitor`, `GcController` from `oplm.training.straggler`.
- Produces: `Trainer.train()` emitting `perf/*` on every `_log_step` (plus `perf/gc_sync_s` on the next `_log_step` after a `GcController` collection), restoring `gc` state and callbacks on exit.

- [ ] **Step 1: Write failing tests** in `tests/training/test_straggler.py` (and worker `tests/training/_straggler_worker.py`):
  - `test_trainer_emits_perf_metrics_and_sync_gc(tmp_path, sample_parquet)` (using `tiny_train_cfg` + `FullRecordingCallback`, `max_steps=4, log_every=2, gc_collect_every=2, throughput_warmup_steps=0`): asserts `train_logs` at steps `2` and `4` carry `perf/gc_max_s`, `perf/gc_gen2_max_s`, `perf/gc_gen2_collected`, `perf/data_wait_max_s`, `perf/phase_skew_max_s`, `perf/sync_skew_max_s`, `perf/rss_rank0_gb`, `perf/rss_min_gb`, `perf/rss_max_gb`; step `4` carries `perf/gc_sync_s >= 0.0` (from step 2's out-of-step collection); after `train()` returns, `gc.isenabled() is True` and no `StragglerMonitor` callback remains in `gc.callbacks`.
  - `test_trainer_restores_gc_on_nonfinite_abort(tmp_path, sample_parquet)`: run `Trainer` with `gc_collect_every=2` and force a `NaN` parameter so `Trainer.train()` raises `RuntimeError("non-finite training loss...")`; assert `gc.isenabled() is True` and `gc.callbacks` is clean afterwards.
  - `test_two_rank_straggler_reduce` (fast 2-rank Gloo `torch.multiprocessing.spawn` or `subprocess` running `_straggler_worker.py`, following `_preflight_worker.py`): rank 1 sleeps `60ms` inside `phase("forward")` and triggers `gc.collect(2)` inside step 1 while rank 0 does not; both call `summarize_and_reset(step=1, log_outliers=True)`; assert both ranks return identical `perf/*` dicts with `perf/phase_skew_max_s >= 0.04`, `perf/gc_gen2_max_s > 0.0`, `perf/rss_max_gb >= perf/rss_min_gb > 0.0`.
- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/python -m pytest tests/training/test_straggler.py -k "trainer or two_rank" -v`
  Expected: FAIL (`perf/gc_max_s` missing from `train_logs`).
- [ ] **Step 3: Wire `StragglerMonitor` and `GcController` into `Trainer` (`src/oplm/training/trainer.py`)**
  - Initialize `self._straggler_monitor: StragglerMonitor | None = None` and `self._window_gc_sync_max_s: float | None = None` on `Trainer`.
  - In `Trainer.train()`: create `straggler = StragglerMonitor(self.accelerator)` and `gc_ctl = GcController(cfg.gc_collect_every)`. Compose `phase` so `straggler.phase(name)` always runs (and chains `profiler.phase(name)` when `profiler is not None`). Call `straggler.enter()`, create `data_iter = iter(self.dataloader)`, then inside `try:` call `gc_ctl.enter()`.
  - Call `straggler.begin_step()` when `not step_open` (right next to `profiler.begin_step`), and `straggler.end_step()` right after `_reduce_step_flags` finishes.
  - In `_log_step`: merge `self._straggler_monitor.summarize_and_reset(step=self.global_step, log_outliers=self.global_step > self.cfg.train.throughput_warmup_steps)`; if `self._window_gc_sync_max_s is not None`, set `metrics["perf/gc_sync_s"] = self._window_gc_sync_max_s` and reset it to `None`.
  - Initialize `eval_metrics: dict[str, float] = {}` before `if not drain_pending:`; after checkpoint handling and before `self._step_timer_start = time.perf_counter()`, call `sync_dt = gc_ctl.maybe_collect(self.global_step, full=bool(eval_metrics) or last_step_did_save)` and update `self._window_gc_sync_max_s` (`max` with `sync_dt` when not `None`).
  - In `finally:`: call `gc_ctl.close()`, `straggler.close()`, and clear `self._straggler_monitor = None`.
- [ ] **Step 4: Run tests and static checks**
  Run: `.venv/bin/python -m pytest tests/training/test_straggler.py -q && ruff check src/ && ty check src/`
  Expected: PASS and 0 diagnostics.
- [ ] **Step 5: Commit**
  `git commit -m "feat(training): wire StragglerMonitor and GcController into Trainer"`

---

### Task 4: Documentation and full verification suite

**Files:**
- Modify: `docs/training.md` (*Logging and monitoring* and *Fault tolerance* / *Knobs (`train.*`)*)
- Modify: `docs/config.md` (*Train fields (`train.*`)*)
- Test: `tests/test_docs.py`

**Interfaces:**
- Consumes: `train.gc_collect_every` and `perf/*` metric names from Tasks 1–3.
- Produces: Updated docs passing `tests/test_docs.py`.

- [ ] **Step 1: Update `docs/training.md` and `docs/config.md`**
  - In `docs/training.md` (*Logging and monitoring*): document the always-on `perf/*` straggler and host-memory metrics (`perf/gc_max_s`, `perf/gc_gen2_max_s`, `perf/gc_gen2_collected`, `perf/cuda_alloc_retries`, `perf/data_wait_max_s`, `perf/phase_skew_max_s`, `perf/sync_skew_max_s`, `perf/rss_{rank0,min,max}_gb`, `perf/cuda_host_allocated_max_gb`, and `perf/gc_sync_s` when `train.gc_collect_every` is set) plus `train.gc_collect_every`.
  - In `docs/config.md` (*Train fields (`train.*`)*): add the `train.gc_collect_every` row (`int | null`, default `null`, linking to `[training.md, *Logging and monitoring*](training.md#logging-and-monitoring)`).
- [ ] **Step 2: Run docs guard, fast test suite, linter, formatter, and type checker**
  Run: `.venv/bin/python -m pytest tests/test_docs.py -q && .venv/bin/python -m pytest -m "not slow" -q && ruff check src/ tests/training/test_straggler.py && ruff format --check src/ tests/training/test_straggler.py && ty check src/`
  Expected: All pass with 0 errors.
- [ ] **Step 3: Commit**
  `git commit -m "docs(training): document perf/* straggler metrics and train.gc_collect_every"`
