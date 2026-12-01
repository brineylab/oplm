"""Unit and integration tests for all-rank straggler diagnostics and synchronized GC (#161)."""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

from torch.utils.data import DataLoader, IterableDataset

from oplm.data.sequence.loaders import build_train_dataloader
from oplm.fold.training import FoldTask
from oplm.training.straggler import GcController, enable_worker_gc
from tests.fold.conftest import _preprocess_fixtures
from tests.fold.helpers import tiny_fold_run_cfg
from tests.training.conftest import tiny_train_cfg

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    import pytest


class _WorkerGcProbeDataset(IterableDataset[bool]):
    """Yields ``gc.isenabled()`` from inside the DataLoader worker process."""

    def __iter__(self) -> Iterator[bool]:
        yield gc.isenabled()


def test_gc_controller_noop_when_none() -> None:
    was_enabled = gc.isenabled()
    ctl = GcController(None)
    ctl.enter()
    try:
        assert gc.isenabled() is was_enabled
        assert ctl.maybe_collect(1, full=True) is None
        assert ctl.maybe_collect(10, full=False) is None
    finally:
        ctl.close()
    assert gc.isenabled() is was_enabled


def test_gc_controller_schedule_and_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(gc, "collect", lambda generation=2: (calls.append(generation), 0)[1])

    gc.enable()
    try:
        ctl = GcController(5)
        ctl.enter()
        assert calls == [2]
        assert gc.isenabled() is False

        calls.clear()
        for step in (1, 2, 3, 4):
            assert ctl.maybe_collect(step) is None
        assert calls == []

        dt_5 = ctl.maybe_collect(5)
        assert dt_5 is not None and dt_5 >= 0.0
        dt_45 = ctl.maybe_collect(45)
        assert dt_45 is not None and dt_45 >= 0.0
        assert calls == [1, 1]

        calls.clear()
        dt_50 = ctl.maybe_collect(50)
        assert dt_50 is not None and dt_50 >= 0.0
        dt_7_full = ctl.maybe_collect(7, full=True)
        assert dt_7_full is not None and dt_7_full >= 0.0
        assert calls == [2, 2]

        ctl.close()
        assert gc.isenabled() is True

        # If GC was already disabled before enter(), close() preserves disabled state.
        gc.disable()
        ctl_already_off = GcController(5)
        ctl_already_off.enter()
        ctl_already_off.close()
        assert gc.isenabled() is False
    finally:
        gc.enable()


def test_dataloader_worker_enables_gc_when_parent_disabled() -> None:
    loader = DataLoader(
        _WorkerGcProbeDataset(),
        batch_size=None,
        num_workers=1,
        worker_init_fn=enable_worker_gc,
    )
    gc.disable()
    try:
        worker_enabled = list(loader)
        assert gc.isenabled() is False
    finally:
        gc.enable()
    assert worker_enabled == [True]


def test_sequence_and_fold_loaders_wire_worker_init_fn(
    tmp_path: Path, training_parquet: Path
) -> None:
    seq_cfg_w2 = tiny_train_cfg(tmp_path / "seq_w2", training_parquet, num_workers=2)
    seq_cfg_w0 = tiny_train_cfg(tmp_path / "seq_w0", training_parquet, num_workers=0)
    assert build_train_dataloader(seq_cfg_w2).worker_init_fn is enable_worker_gc
    assert build_train_dataloader(seq_cfg_w0).worker_init_fn is None

    fold_ds = _preprocess_fixtures(tmp_path / "fold", cutoff="2021-09-30")
    fold_cfg = tiny_fold_run_cfg(tmp_path / "fold_out", fold_ds, tmp_path / "unused_lm")
    fold_cfg.data.num_workers = 2
    assert FoldTask().build_dataloader(fold_cfg).worker_init_fn is enable_worker_gc
    fold_cfg.data.num_workers = 0
    assert FoldTask().build_dataloader(fold_cfg).worker_init_fn is None
