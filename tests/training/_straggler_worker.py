"""2-rank Gloo worker for `test_two_rank_straggler_reduce` (#161)."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from oplm.training.straggler import StragglerMonitor


def run_straggler_worker(rank: int, store_path: str, out_dir: str) -> None:
    """Run one 2-rank Gloo window where rank 1 stalls in `forward` and runs Gen-2 GC."""
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
    )
    try:
        acc = SimpleNamespace(
            num_processes=2,
            process_index=rank,
            is_main_process=(rank == 0),
            device=torch.device("cpu"),
        )
        mon = StragglerMonitor(acc)  # type: ignore[arg-type]
        mon.enter()
        try:
            mon.begin_step()
            with mon.phase("forward"):
                if rank == 1:
                    time.sleep(0.060)
                    cycle: list[object] = []
                    cycle.append(cycle)
                    del cycle
                    gc.collect(2)
            mon.end_step()
            metrics = mon.summarize_and_reset(step=1, log_outliers=True)
        finally:
            mon.close()
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(metrics))
    finally:
        dist.destroy_process_group()
