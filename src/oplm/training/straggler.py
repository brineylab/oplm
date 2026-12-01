"""All-rank straggler diagnostics and rank-synchronized Python cyclic GC (#161)."""

from __future__ import annotations

import gc
import time

__all__ = ["GcController", "enable_worker_gc"]


def enable_worker_gc(worker_id: int) -> None:
    """Ensure automatic Python cyclic GC is enabled inside DataLoader worker subprocesses.

    When the main training process disables automatic GC (`GcController`), forked workers
    spawned at `iter(dataloader)` (startup, epoch rollovers, or lazy eval loaders) would
    otherwise inherit `gc.isenabled() == False` with nothing calling `gc.collect()` in them.
    """
    del worker_id
    gc.enable()


class GcController:
    """Opt-in rank-synchronized Python cyclic GC for the main training process.

    Args:
        every: Optimizer-step cadence for `gc.collect(1)`, or `None` to leave CPython's
            automatic cyclic GC untouched. Full `gc.collect(2)` runs whenever `full=True`
            (eval/checkpoint step) or every `10 * every` optimizer steps.
    """

    def __init__(self, every: int | None) -> None:
        self.every = every
        self._was_enabled: bool | None = None

    def enter(self) -> None:
        """Run one clean collection and disable automatic cyclic GC when configured."""
        if self.every is None:
            return
        self._was_enabled = gc.isenabled()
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
        if self._was_enabled is None:
            return
        was_enabled, self._was_enabled = self._was_enabled, None
        if was_enabled:
            gc.enable()
