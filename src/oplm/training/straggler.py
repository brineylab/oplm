"""All-rank straggler diagnostics and rank-synchronized Python cyclic GC (#161)."""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import resource
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from oplm.training.profiling import PHASES

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from accelerate import Accelerator

__all__ = [
    "SYNC_PHASES",
    "WORK_PHASES",
    "GcController",
    "StragglerMonitor",
    "enable_worker_gc",
    "raise_nofile_limit",
]

logger = logging.getLogger(__name__)

WORK_PHASES: tuple[str, ...] = ("data_wait", "forward", "backward", "optimizer")
SYNC_PHASES: tuple[str, ...] = ("clip", "sync")

_RANK_BITS = 16
_RANK_MASK = (1 << _RANK_BITS) - 1
_MAX_PACKABLE_VALUE = ((1 << 63) - 1) >> _RANK_BITS

_GC_OUTLIER_THRESHOLD_S = 0.05
_SKEW_OUTLIER_THRESHOLD_S = 0.10
_STATM_PATH = Path("/proc/self/statm")


def _pack_rank_value(value: int, rank: int) -> int:
    """Pack `(non_negative_value << 16) | (rank & 0xFFFF)` into a signed int64."""
    clamped = min(max(0, int(value)), _MAX_PACKABLE_VALUE)
    return (clamped << _RANK_BITS) | (int(rank) & _RANK_MASK)


def _unpack_rank_value(packed: int) -> tuple[int, int]:
    """Unpack `(value, rank)` from an int64 produced by :func:`_pack_rank_value`."""
    raw = int(packed)
    return raw >> _RANK_BITS, raw & _RANK_MASK


def _read_rss_bytes() -> int:
    """Return this process's resident set size (`VmRSS`) in bytes."""
    try:
        fields = _STATM_PATH.read_text().split()
        return int(fields[1]) * int(os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError, IndexError):
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return rss if sys.platform == "darwin" else rss * 1024


def raise_nofile_limit(target: int = 262_144) -> tuple[int, int]:
    """Raise soft ``RLIMIT_NOFILE`` toward ``target`` (capped by the kernel hard limit)."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):
        return (0, 0)
    desired = target if hard == resource.RLIM_INFINITY else min(hard, target)
    if soft < desired:
        with contextlib.suppress(OSError, ValueError):
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
            soft = desired
    return (soft, hard)


def enable_worker_gc(worker_id: int) -> None:
    """Ensure automatic Python cyclic GC is enabled and ``RLIMIT_NOFILE`` is lifted in workers.

    When the main training process disables automatic GC (`GcController`), forked workers
    spawned at `iter(dataloader)` (startup, epoch rollovers, or lazy eval loaders) would
    otherwise inherit `gc.isenabled() == False` with nothing calling `gc.collect()` in them.
    """
    del worker_id
    raise_nofile_limit()
    gc.enable()


class GcController:
    """Opt-in rank-synchronized Python cyclic GC for the main training process.

    Disables automatic cyclic GC and PyTorch Dynamo's unsynchronized ``run_gc_after_compile``
    hook while active so single-rank lazy compiles cannot stall peer DDP ranks behind a
    ``gc.collect(1)`` scan.

    Args:
        every: Optimizer-step cadence for `gc.collect(1)`, or `None` to leave CPython's
            automatic cyclic GC untouched. Full `gc.collect(2)` runs whenever `full=True`
            (eval/checkpoint step) or every `10 * every` optimizer steps.
    """

    def __init__(self, every: int | None) -> None:
        self.every = every
        self._was_enabled: bool | None = None
        self._prev_dynamo_gc: bool | None = None

    def enter(self) -> None:
        """Run one clean collection and disable automatic cyclic GC when configured."""
        if self.every is None:
            return
        self._was_enabled = gc.isenabled()
        from torch import _dynamo

        if hasattr(_dynamo.config, "run_gc_after_compile"):
            self._prev_dynamo_gc = bool(_dynamo.config.run_gc_after_compile)
            _dynamo.config.run_gc_after_compile = False
        gc.collect()
        gc.disable()

    def maybe_collect(self, global_step: int, *, full: bool = False) -> float | None:
        """Run synchronized Gen-1 or Gen-2 collection if due; return elapsed seconds or `None`."""
        if self.every is None:
            return None
        if full or global_step % (10 * self.every) == 0:
            generation = 2
        elif global_step % self.every == 0:
            generation = 1
        else:
            return None
        t0 = time.perf_counter()
        gc.collect(generation)
        return time.perf_counter() - t0

    def close(self) -> None:
        """Restore the pre-`enter()` automatic GC state idempotently."""
        if self._prev_dynamo_gc is not None:
            from torch import _dynamo

            prev_dynamo_gc, self._prev_dynamo_gc = self._prev_dynamo_gc, None
            _dynamo.config.run_gc_after_compile = prev_dynamo_gc
        if self._was_enabled is None:
            return
        was_enabled, self._was_enabled = self._was_enabled, None
        if was_enabled:
            gc.enable()


class StragglerMonitor:
    """Low-overhead all-rank straggler and host-memory attribution over `log_every` windows.

    Tracks per-step Python GC pauses (`gc.callbacks`) and unsynced CPU phase durations locally
    with zero CUDA synchronizations, then reduces window maxima/minima across ranks once per
    `log_every` window via bit-packed `int64` `MAX` and `MIN` collectives.
    """

    def __init__(self, accelerator: Accelerator) -> None:
        self.accelerator = accelerator
        self._in_step = False
        self._gc_t0: float | None = None
        self._step_gc_s = 0.0
        self._step_gc_gen2_s = 0.0
        self._step_phase_s: dict[str, float] = dict.fromkeys(PHASES, 0.0)
        self._window_gc_max_s = 0.0
        self._window_gc_gen2_max_s = 0.0
        self._window_phase_max_s: dict[str, float] = dict.fromkeys(PHASES, 0.0)
        self._prev_gen2_collected = 0
        self._prev_alloc_retries = 0

    def _cuda_active(self) -> bool:
        return self.accelerator.device.type == "cuda" and torch.cuda.is_available()

    def _read_cuda_alloc_retries(self) -> int:
        stats = torch.cuda.memory_stats(self.accelerator.device)
        return int(stats.get("num_alloc_retries", 0))

    @staticmethod
    def _read_cuda_host_allocated_bytes() -> int:
        if not hasattr(torch.cuda, "host_memory_stats"):
            return 0
        try:
            stats = torch.cuda.host_memory_stats()
        except RuntimeError:
            return 0
        return int(stats.get("allocated_bytes.current", 0))

    @staticmethod
    def _read_gen2_collected() -> int:
        stats = gc.get_stats()
        return int(stats[2].get("collected", 0)) if len(stats) > 2 else 0

    def _gc_callback(self, phase: str, info: Mapping[str, int]) -> None:
        if phase == "start":
            if self._in_step:
                self._gc_t0 = time.perf_counter()
            return
        if phase == "stop" and self._gc_t0 is not None:
            dt = max(0.0, time.perf_counter() - self._gc_t0)
            self._gc_t0 = None
            if self._in_step:
                self._step_gc_s += dt
                if info.get("generation") == 2:
                    self._step_gc_gen2_s += dt

    def enter(self) -> None:
        """Install `gc.callbacks` hook and snapshot baseline counters."""
        if self._gc_callback not in gc.callbacks:
            gc.callbacks.append(self._gc_callback)
        self._prev_gen2_collected = self._read_gen2_collected()
        if self._cuda_active():
            self._prev_alloc_retries = self._read_cuda_alloc_retries()
        self._reset_window()

    def close(self) -> None:
        """Remove `gc.callbacks` hook idempotently."""
        self._in_step = False
        self._gc_t0 = None
        while self._gc_callback in gc.callbacks:
            gc.callbacks.remove(self._gc_callback)

    def begin_step(self) -> None:
        """Open a new optimizer step for GC and unsynced phase accumulation."""
        self._step_gc_s = 0.0
        self._step_gc_gen2_s = 0.0
        for name in PHASES:
            self._step_phase_s[name] = 0.0
        self._gc_t0 = None
        self._in_step = True

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Time `name` on CPU (`perf_counter`, no CUDA sync) into the current optimizer step."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._step_phase_s[name] += time.perf_counter() - t0

    def end_step(self) -> None:
        """Close the optimizer step and fold its totals into the current log window's maxima."""
        self._in_step = False
        self._gc_t0 = None
        if self._step_gc_s > self._window_gc_max_s:
            self._window_gc_max_s = self._step_gc_s
        if self._step_gc_gen2_s > self._window_gc_gen2_max_s:
            self._window_gc_gen2_max_s = self._step_gc_gen2_s
        for name in PHASES:
            val = self._step_phase_s[name]
            if val > self._window_phase_max_s[name]:
                self._window_phase_max_s[name] = val

    def _reset_window(self) -> None:
        self._window_gc_max_s = 0.0
        self._window_gc_gen2_max_s = 0.0
        for name in PHASES:
            self._window_phase_max_s[name] = 0.0

    def _make_tensor(self, values: list[int]) -> torch.Tensor:
        return torch.tensor(values, device=self.accelerator.device, dtype=torch.int64)

    def _build_max_buffer(
        self,
        *,
        gen2_collected_delta: int = 0,
        alloc_retries_delta: int = 0,
        rss_kib: int | None = None,
        cuda_host_kib: int = 0,
    ) -> torch.Tensor:
        rank = int(self.accelerator.process_index)
        local_rss_kib = (_read_rss_bytes() // 1024) if rss_kib is None else rss_kib
        slots = [
            _pack_rank_value(round(self._window_gc_max_s * 1e6), rank),
            _pack_rank_value(round(self._window_gc_gen2_max_s * 1e6), rank),
            _pack_rank_value(gen2_collected_delta, rank),
            _pack_rank_value(alloc_retries_delta, rank),
            _pack_rank_value(local_rss_kib, rank),
            _pack_rank_value(local_rss_kib if rank == 0 else 0, 0),
            _pack_rank_value(cuda_host_kib, rank),
            *(_pack_rank_value(round(self._window_phase_max_s[p] * 1e6), rank) for p in PHASES),
        ]
        return self._make_tensor(slots)

    def _build_min_buffer(self, *, rss_kib: int | None = None) -> torch.Tensor:
        rank = int(self.accelerator.process_index)
        local_rss_kib = (_read_rss_bytes() // 1024) if rss_kib is None else rss_kib
        slots = [
            _pack_rank_value(local_rss_kib, rank),
            *(_pack_rank_value(round(self._window_phase_max_s[p] * 1e6), rank) for p in PHASES),
        ]
        return self._make_tensor(slots)

    def _reduce_max(self, buf: torch.Tensor) -> torch.Tensor:
        if self.accelerator.num_processes > 1 and dist.is_available() and dist.is_initialized():
            out = buf.clone()
            dist.all_reduce(out, op=dist.ReduceOp.MAX)
            return out
        return buf

    def _reduce_min(self, buf: torch.Tensor) -> torch.Tensor:
        if self.accelerator.num_processes > 1 and dist.is_available() and dist.is_initialized():
            out = buf.clone()
            dist.all_reduce(out, op=dist.ReduceOp.MIN)
            return out
        return buf

    def summarize_and_reset(self, *, step: int, log_outliers: bool) -> dict[str, float]:
        """Reduce window straggler/memory metrics across ranks and reset window accumulators."""
        gen2_now = self._read_gen2_collected()
        gen2_delta = max(0, gen2_now - self._prev_gen2_collected)
        self._prev_gen2_collected = gen2_now

        cuda_active = self._cuda_active()
        retries_delta = 0
        cuda_host_kib = 0
        if cuda_active:
            retries_now = self._read_cuda_alloc_retries()
            retries_delta = max(0, retries_now - self._prev_alloc_retries)
            self._prev_alloc_retries = retries_now
            cuda_host_kib = self._read_cuda_host_allocated_bytes() // 1024

        rss_kib = _read_rss_bytes() // 1024
        max_vals = self._reduce_max(
            self._build_max_buffer(
                gen2_collected_delta=gen2_delta,
                alloc_retries_delta=retries_delta,
                rss_kib=rss_kib,
                cuda_host_kib=cuda_host_kib,
            )
        ).tolist()
        min_vals = self._reduce_min(self._build_min_buffer(rss_kib=rss_kib)).tolist()
        self._reset_window()

        gc_max_us, gc_rank = _unpack_rank_value(max_vals[0])
        gc_gen2_max_us, _ = _unpack_rank_value(max_vals[1])
        gen2_collected_max, _ = _unpack_rank_value(max_vals[2])
        alloc_retries_max, retries_rank = _unpack_rank_value(max_vals[3])
        rss_max_kib, _ = _unpack_rank_value(max_vals[4])
        rss_rank0_kib, _ = _unpack_rank_value(max_vals[5])
        cuda_host_max_kib, _ = _unpack_rank_value(max_vals[6])
        rss_min_kib, _ = _unpack_rank_value(min_vals[0])

        phase_max_us: dict[str, tuple[int, int]] = {}
        phase_min_us: dict[str, tuple[int, int]] = {}
        phase_skew_s: dict[str, float] = {}
        for idx, name in enumerate(PHASES):
            max_u, max_r = _unpack_rank_value(max_vals[7 + idx])
            min_u, min_r = _unpack_rank_value(min_vals[1 + idx])
            phase_max_us[name] = (max_u, max_r)
            phase_min_us[name] = (min_u, min_r)
            phase_skew_s[name] = max(0, max_u - min_u) / 1e6

        work_dom_phase = max(WORK_PHASES, key=lambda p: phase_skew_s[p])
        sync_dom_phase = max(SYNC_PHASES, key=lambda p: phase_skew_s[p])
        phase_skew_max_s = phase_skew_s[work_dom_phase]
        sync_skew_max_s = phase_skew_s[sync_dom_phase]

        gc_max_s = gc_max_us / 1e6
        gc_gen2_max_s = gc_gen2_max_us / 1e6
        kib_to_gib = 1.0 / (1024.0 * 1024.0)

        metrics: dict[str, float] = {
            "perf/gc_max_s": gc_max_s,
            "perf/gc_gen2_max_s": gc_gen2_max_s,
            "perf/gc_gen2_collected": float(gen2_collected_max),
            "perf/data_wait_max_s": phase_max_us["data_wait"][0] / 1e6,
            "perf/phase_skew_max_s": phase_skew_max_s,
            "perf/sync_skew_max_s": sync_skew_max_s,
            "perf/rss_rank0_gb": rss_rank0_kib * kib_to_gib,
            "perf/rss_max_gb": rss_max_kib * kib_to_gib,
            "perf/rss_min_gb": rss_min_kib * kib_to_gib,
        }
        if cuda_active:
            metrics["perf/cuda_alloc_retries"] = float(alloc_retries_max)
            metrics["perf/cuda_host_allocated_max_gb"] = cuda_host_max_kib * kib_to_gib

        if (
            log_outliers
            and self.accelerator.is_main_process
            and (
                gc_max_s >= _GC_OUTLIER_THRESHOLD_S
                or alloc_retries_max > 0
                or phase_skew_max_s >= _SKEW_OUTLIER_THRESHOLD_S
                or sync_skew_max_s >= _SKEW_OUTLIER_THRESHOLD_S
            )
        ):
            parts = [f"step={step}"]
            if gc_max_s > 0.0:
                parts.append(f"gc={gc_max_s:.3f}s(gen2={gc_gen2_max_s:.3f}s,rank={gc_rank})")
            else:
                parts.append("gc=0.000s")
            if cuda_active and alloc_retries_max > 0:
                parts.append(f"alloc_retries={alloc_retries_max}(rank={retries_rank})")
            if phase_skew_max_s > 0.0:
                work_rank = phase_max_us[work_dom_phase][1]
                parts.append(
                    f"work_skew={work_dom_phase}:{phase_skew_max_s:.3f}s(rank={work_rank})"
                )
            if sync_skew_max_s >= _SKEW_OUTLIER_THRESHOLD_S:
                sync_argmin_rank = phase_min_us[sync_dom_phase][1]
                parts.append(
                    f"sync_skew={sync_dom_phase}:{sync_skew_max_s:.3f}s"
                    f"(argmin_rank={sync_argmin_rank})"
                )
            logger.info("straggler outlier: %s", " ".join(parts))

        return metrics
