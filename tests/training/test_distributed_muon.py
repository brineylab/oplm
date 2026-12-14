"""Distributed Muon: two DDP-style ranks must reproduce the single-process update."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.training._distributed_muon_worker import run_steps


@pytest.mark.slow
@pytest.mark.parametrize("world_size", [2, 4])
def test_multi_ranks_match_one_process(tmp_path: Path, world_size: int) -> None:
    """Distributed ranks (both all_gather and hybrid all_reduce) stay bit-equal to one process."""
    worker = Path(__file__).with_name("_distributed_muon_worker.py")
    out_dir = tmp_path / f"world_{world_size}"
    out_dir.mkdir()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={world_size}",
            "--rdzv_backend=c10d",
            "--rdzv_endpoint=localhost:0",
            str(worker),
            str(out_dir),
        ],
        check=True,
        timeout=300,
    )
    expected = run_steps()
    for rank in range(world_size):
        got = torch.load(out_dir / f"rank{rank}.pt")
        for a, b in zip(got, expected, strict=True):
            assert torch.equal(a, b)
