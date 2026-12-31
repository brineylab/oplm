"""Unit and integration tests for all-rank straggler diagnostics and synchronized GC (#161)."""

from __future__ import annotations

import gc
import json
import logging
import resource
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, IterableDataset

from oplm.data.sequence.loaders import build_train_dataloader
from oplm.fold.training import FoldTask
from oplm.training.straggler import (
    SYNC_PHASES,
    WORK_PHASES,
    GcController,
    StragglerMonitor,
    _pack_rank_value,
    _unpack_rank_value,
    enable_worker_gc,
    raise_nofile_limit,
)
from oplm.training.trainer import Trainer
from tests.fold.data.conftest import STRUCTURES_PARQUET
from tests.fold.helpers import tiny_fold_run_cfg
from tests.training._straggler_worker import run_straggler_worker
from tests.training.conftest import (
    FullRecordingCallback,
    configure_accelerator_device,
    tiny_train_cfg,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


class _WorkerGcProbeDataset(IterableDataset[bool]):
    """Yields ``gc.isenabled()`` from inside the DataLoader worker process."""

    def __iter__(self) -> Iterator[bool]:
        yield gc.isenabled()


class _WorkerNofileProbeDataset(IterableDataset[int]):
    """Yields the worker process's soft ``RLIMIT_NOFILE``."""

    def __iter__(self) -> Iterator[int]:
        yield int(resource.getrlimit(resource.RLIMIT_NOFILE)[0])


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


def test_gc_controller_disables_and_restores_dynamo_gc_after_compile() -> None:
    from torch import _dynamo

    orig_dynamo_gc = bool(_dynamo.config.run_gc_after_compile)
    orig_gc_enabled = gc.isenabled()
    try:
        _dynamo.config.run_gc_after_compile = True

        noop = GcController(None)
        noop.enter()
        assert _dynamo.config.run_gc_after_compile is True
        noop.close()
        assert _dynamo.config.run_gc_after_compile is True

        ctl = GcController(500)
        ctl.enter()
        assert _dynamo.config.run_gc_after_compile is False
        ctl.close()
        assert _dynamo.config.run_gc_after_compile is True
        # Second close() is idempotent.
        ctl.close()
        assert _dynamo.config.run_gc_after_compile is True
    finally:
        _dynamo.config.run_gc_after_compile = orig_dynamo_gc
        if orig_gc_enabled:
            gc.enable()
        else:
            gc.disable()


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

    fold_cfg = tiny_fold_run_cfg(tmp_path / "fold_out", STRUCTURES_PARQUET, tmp_path / "unused_lm")
    fold_cfg.data.num_workers = 2
    assert FoldTask().build_dataloader(fold_cfg).worker_init_fn is enable_worker_gc
    fold_cfg.data.num_workers = 0
    assert FoldTask().build_dataloader(fold_cfg).worker_init_fn is None


def _stub_accelerator(
    *,
    num_processes: int = 1,
    process_index: int = 0,
    device: str = "cpu",
) -> SimpleNamespace:
    return SimpleNamespace(
        num_processes=num_processes,
        process_index=process_index,
        is_main_process=(process_index == 0),
        device=torch.device(device),
    )


def test_pack_unpack_rank_value_boundaries() -> None:
    assert WORK_PHASES == ("data_wait", "forward", "backward", "optimizer")
    assert SYNC_PHASES == ("clip", "sync")
    for val, rank in ((0, 0), (0, 255), (123_456_789, 65535), (10**12, 143)):
        packed = _pack_rank_value(val, rank)
        assert packed >= 0
        assert _unpack_rank_value(packed) == (val, rank)

    # Negative deltas clamp to 0 and never underflow into negative int64.
    assert _unpack_rank_value(_pack_rank_value(-50, 7)) == (0, 7)

    # Tie-breaking and strict value ordering under int64 MAX / MIN.
    p_low_r3 = _pack_rank_value(100, 3)
    p_tie_r1 = _pack_rank_value(200, 1)
    p_tie_r3 = _pack_rank_value(200, 3)
    assert _unpack_rank_value(max(p_low_r3, p_tie_r1, p_tie_r3)) == (200, 3)
    assert _unpack_rank_value(min(p_tie_r1, p_tie_r3)) == (200, 1)


def test_gc_callbacks_scoped_to_open_step() -> None:
    acc = _stub_accelerator()
    mon = StragglerMonitor(acc)  # type: ignore[arg-type]
    callbacks_before = list(gc.callbacks)
    mon.enter()
    try:
        # Out-of-step collection must NOT charge perf/gc_max_s.
        gc.collect(2)
        mon.begin_step()
        mon.end_step()
        summary_idle = mon.summarize_and_reset(step=1, log_outliers=False)
        assert summary_idle["perf/gc_max_s"] == 0.0
        assert summary_idle["perf/gc_gen2_max_s"] == 0.0

        # Gen-0 in-step collection charges gc_max_s, not gc_gen2_max_s.
        mon.begin_step()
        gc.collect(0)
        mon.end_step()
        summary_gen0 = mon.summarize_and_reset(step=2, log_outliers=False)
        assert summary_gen0["perf/gc_max_s"] > 0.0
        assert summary_gen0["perf/gc_gen2_max_s"] == 0.0

        # Gen-2 in-step collection charges both, and collected count reflects cycle cleanup.
        mon.begin_step()
        cycle: list[object] = []
        cycle.append(cycle)
        del cycle
        gc.collect(2)
        mon.end_step()
        summary_gen2 = mon.summarize_and_reset(step=3, log_outliers=False)
        assert summary_gen2["perf/gc_max_s"] > 0.0
        assert summary_gen2["perf/gc_gen2_max_s"] > 0.0
        assert summary_gen2["perf/gc_gen2_collected"] >= 1.0
    finally:
        mon.close()
        mon.close()  # idempotent double close
    assert list(gc.callbacks) == callbacks_before


def test_microbatch_accumulation_within_step(monkeypatch: pytest.MonkeyPatch) -> None:
    import oplm.training.straggler as straggler_mod

    clock = 100.0

    def _fake_perf_counter() -> float:
        return clock

    monkeypatch.setattr(straggler_mod.time, "perf_counter", _fake_perf_counter)
    mon = StragglerMonitor(_stub_accelerator())  # type: ignore[arg-type]
    mon.enter()
    try:
        # Step 1: two micro-batches of 30ms + 40ms = 70ms total in forward.
        mon.begin_step()
        with mon.phase("forward"):
            clock += 0.030
        with mon.phase("forward"):
            clock += 0.040
        mon.end_step()

        # Step 2: shorter 20ms forward; window max must stay 70ms.
        mon.begin_step()
        with mon.phase("forward"):
            clock += 0.020
        with mon.phase("data_wait"):
            clock += 0.015
        mon.end_step()

        assert mon._window_phase_max_s["forward"] == pytest.approx(0.070, abs=1e-6)
        summary = mon.summarize_and_reset(step=2, log_outliers=False)
        assert summary["perf/data_wait_max_s"] == pytest.approx(0.015, abs=1e-6)
        assert mon._window_phase_max_s["forward"] == 0.0
    finally:
        mon.close()


def _run_simulated_world(
    phase_ms_by_rank: list[dict[str, float]],
    caplog: pytest.LogCaptureFixture,
) -> list[dict[str, float]]:
    """Drive N `StragglerMonitor` instances through one window with exact MAX/MIN reduction."""
    world = len(phase_ms_by_rank)
    monitors = [
        StragglerMonitor(_stub_accelerator(num_processes=world, process_index=r))  # type: ignore[arg-type]
        for r in range(world)
    ]
    for r, mon in enumerate(monitors):
        mon.enter()
        mon.begin_step()
        for phase, ms in phase_ms_by_rank[r].items():
            mon._step_phase_s[phase] += ms / 1000.0
        mon.end_step()

    max_inputs = [m._build_max_buffer() for m in monitors]
    min_inputs = [m._build_min_buffer() for m in monitors]
    reduced_max = torch.stack(max_inputs).max(dim=0).values
    reduced_min = torch.stack(min_inputs).min(dim=0).values

    for mon in monitors:
        mon._reduce_max = lambda _buf, out=reduced_max: out.clone()  # type: ignore[method-assign]
        mon._reduce_min = lambda _buf, out=reduced_min: out.clone()  # type: ignore[method-assign]

    try:
        with caplog.at_level(logging.INFO, logger="oplm.training.straggler"):
            return [m.summarize_and_reset(step=100, log_outliers=True) for m in monitors]
    finally:
        for mon in monitors:
            mon.close()


def test_work_vs_sync_skew_and_straggler_rank_attribution(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Case A: Rank 1 stalls 200ms in backward (250ms vs 50ms); victims 0, 2, 3 wait 205ms in clip.
    case_a = [
        {"backward": 50.0, "clip": 205.0},
        {"backward": 250.0, "clip": 5.0},
        {"backward": 50.0, "clip": 205.0},
        {"backward": 50.0, "clip": 205.0},
    ]
    summaries_a = _run_simulated_world(case_a, caplog)
    assert summaries_a[0] == summaries_a[1] == summaries_a[2] == summaries_a[3]
    assert summaries_a[0]["perf/phase_skew_max_s"] == pytest.approx(0.200, abs=1e-3)
    assert summaries_a[0]["perf/sync_skew_max_s"] == pytest.approx(0.200, abs=1e-3)
    assert len(caplog.records) == 1  # main process only
    msg_a = caplog.records[0].message
    assert "work_skew=backward:0.200s(rank=1)" in msg_a
    assert "rank=3" not in msg_a  # never misattribute to highest-index victim

    caplog.clear()

    # Case B: Pure GPU slowdown on rank 2 — WORK_PHASES flat at 50ms, rank 2 arrives last at clip.
    case_b = [
        {"forward": 50.0, "backward": 50.0, "clip": 205.0},
        {"forward": 50.0, "backward": 50.0, "clip": 205.0},
        {"forward": 50.0, "backward": 50.0, "clip": 5.0},
        {"forward": 50.0, "backward": 50.0, "clip": 205.0},
    ]
    summaries_b = _run_simulated_world(case_b, caplog)
    assert summaries_b[0]["perf/phase_skew_max_s"] == 0.0
    assert summaries_b[0]["perf/sync_skew_max_s"] == pytest.approx(0.200, abs=1e-3)
    assert len(caplog.records) == 1
    msg_b = caplog.records[0].message
    assert "sync_skew=clip:0.200s(argmin_rank=2)" in msg_b


def test_cpu_omits_cuda_keys_and_mocked_cuda_reads_allocated_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu_mon = StragglerMonitor(_stub_accelerator(device="cpu"))  # type: ignore[arg-type]
    cpu_mon.enter()
    try:
        cpu_mon.begin_step()
        cpu_mon.end_step()
        cpu_metrics = cpu_mon.summarize_and_reset(step=1, log_outliers=False)
    finally:
        cpu_mon.close()

    assert "perf/cuda_alloc_retries" not in cpu_metrics
    assert "perf/cuda_host_allocated_max_gb" not in cpu_metrics
    assert cpu_metrics["perf/rss_rank0_gb"] > 0.0
    assert cpu_metrics["perf/rss_min_gb"] == pytest.approx(cpu_metrics["perf/rss_max_gb"])

    # Mock CUDA active: enter() snapshots baseline retries=10; window 1 sees 13 (delta=3),
    # window 2 sees 12 (reset/lower -> clamped to 0).
    retries_state = {"n": 10}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda _dev=None: {"num_alloc_retries": retries_state["n"]},
    )
    monkeypatch.setattr(
        torch.cuda,
        "host_memory_stats",
        lambda: {"allocated_bytes.current": 2 * (2**30)},
    )

    cuda_acc = SimpleNamespace(
        num_processes=1,
        process_index=0,
        is_main_process=True,
        device=SimpleNamespace(type="cuda"),
    )
    cuda_mon = StragglerMonitor(cuda_acc)  # type: ignore[arg-type]
    cuda_mon._make_tensor = lambda vals: torch.tensor(vals, dtype=torch.int64)  # type: ignore[method-assign]
    cuda_mon.enter()
    try:
        retries_state["n"] = 13
        cuda_mon.begin_step()
        cuda_mon.end_step()
        m1 = cuda_mon.summarize_and_reset(step=1, log_outliers=False)
        assert m1["perf/cuda_alloc_retries"] == 3.0
        assert m1["perf/cuda_host_allocated_max_gb"] == pytest.approx(2.0, rel=1e-4)

        retries_state["n"] = 12
        cuda_mon.begin_step()
        cuda_mon.end_step()
        m2 = cuda_mon.summarize_and_reset(step=2, log_outliers=False)
        assert m2["perf/cuda_alloc_retries"] == 0.0
    finally:
        cuda_mon.close()


def test_trainer_emits_perf_metrics_and_sync_gc(
    tmp_path: Path, training_parquet: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_accelerator_device("cpu", monkeypatch)
    callbacks_before = list(gc.callbacks)
    cfg = tiny_train_cfg(
        tmp_path / "run",
        training_parquet,
        max_steps=4,
        log_every=2,
        gc_collect_every=2,
        throughput_warmup_steps=0,
        save_final=False,
    )
    rec = FullRecordingCallback()
    trainer = Trainer(cfg, callbacks=[rec])
    orig_wait = trainer.accelerator.wait_for_everyone
    wait_steps: list[int] = []

    def _record_wait() -> None:
        wait_steps.append(trainer.global_step)
        orig_wait()

    monkeypatch.setattr(trainer.accelerator, "wait_for_everyone", _record_wait)
    trainer.train()

    assert wait_steps == [2, 4]
    assert gc.isenabled() is True
    assert list(gc.callbacks) == callbacks_before

    assert rec.train_log_steps == [2, 4]
    expected_keys = {
        "perf/gc_max_s",
        "perf/gc_gen2_max_s",
        "perf/gc_gen2_collected",
        "perf/data_wait_max_s",
        "perf/phase_skew_max_s",
        "perf/sync_skew_max_s",
        "perf/rss_rank0_gb",
        "perf/rss_min_gb",
        "perf/rss_max_gb",
    }
    _, m_step2 = rec.train_logs[0]
    _, m_step4 = rec.train_logs[1]
    assert expected_keys <= set(m_step2)
    assert expected_keys <= set(m_step4)
    assert "perf/gc_sync_s" not in m_step2  # sync GC runs at end of step 2, after step 2's log
    assert m_step4["perf/gc_sync_s"] >= 0.0
    assert m_step4["perf/gc_max_s"] == 0.0  # automatic GC was disabled during steps


def test_trainer_restores_gc_on_nonfinite_abort(
    tmp_path: Path, training_parquet: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_accelerator_device("cpu", monkeypatch)
    callbacks_before = list(gc.callbacks)
    cfg = tiny_train_cfg(
        tmp_path / "nan_run",
        training_parquet,
        max_steps=4,
        log_every=1,
        gc_collect_every=2,
        save_final=False,
    )
    trainer = Trainer(cfg)
    in_step_gc_enabled: list[bool] = []
    trainer._unwrapped_model.register_forward_pre_hook(
        lambda *_args: in_step_gc_enabled.append(gc.isenabled())
    )
    with torch.no_grad():
        next(trainer.model.parameters()).fill_(float("nan"))

    with pytest.raises(RuntimeError, match="non-finite training loss"):
        trainer.train()

    assert in_step_gc_enabled == [False]
    assert gc.isenabled() is True
    assert list(gc.callbacks) == callbacks_before


def test_two_rank_straggler_reduce(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    store_path = str(tmp_path / "gloo_store")
    mp.spawn(run_straggler_worker, args=(store_path, str(out_dir)), nprocs=2, join=True)

    r0 = json.loads((out_dir / "rank0.json").read_text())
    r1 = json.loads((out_dir / "rank1.json").read_text())
    assert r0 == r1
    assert r0["perf/phase_skew_max_s"] >= 0.04
    assert r0["perf/gc_gen2_max_s"] > 0.0
    assert r0["perf/gc_gen2_collected"] >= 1.0
    assert r0["perf/rss_max_gb"] >= r0["perf/rss_min_gb"] > 0.0


def test_raise_nofile_limit_behavior_and_worker_init(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int]] = []

    def _fake_setrlimit(_kind: int, limits: tuple[int, int]) -> None:
        calls.append(limits)

    # Raises soft to target when target <= hard.
    monkeypatch.setattr(resource, "getrlimit", lambda _k: (1024, 1_048_576))
    monkeypatch.setattr(resource, "setrlimit", _fake_setrlimit)
    assert raise_nofile_limit(65_536) == (65_536, 1_048_576)
    assert calls == [(65_536, 1_048_576)]

    # Clamps to hard when target > hard.
    calls.clear()
    monkeypatch.setattr(resource, "getrlimit", lambda _k: (1024, 4096))
    assert raise_nofile_limit(262_144) == (4096, 4096)
    assert calls == [(4096, 4096)]

    # Uses target directly when hard == RLIM_INFINITY.
    calls.clear()
    monkeypatch.setattr(resource, "getrlimit", lambda _k: (1024, resource.RLIM_INFINITY))
    assert raise_nofile_limit(65_536) == (65_536, resource.RLIM_INFINITY)
    assert calls == [(65_536, resource.RLIM_INFINITY)]

    # Does not lower soft when soft >= target.
    calls.clear()
    monkeypatch.setattr(resource, "getrlimit", lambda _k: (131_072, 1_048_576))
    assert raise_nofile_limit(65_536) == (131_072, 1_048_576)
    assert calls == []

    # Suppresses OSError gracefully without raising.
    def _fail_setrlimit(_kind: int, _limits: tuple[int, int]) -> None:
        raise OSError("not permitted")

    monkeypatch.setattr(resource, "getrlimit", lambda _k: (1024, 65_536))
    monkeypatch.setattr(resource, "setrlimit", _fail_setrlimit)
    assert raise_nofile_limit(65_536) == (1024, 65_536)

    # Real DataLoader worker lifts a lowered soft limit without altering parent.
    monkeypatch.undo()
    orig_soft, orig_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if orig_hard == resource.RLIM_INFINITY or orig_hard > 1024:
        low_soft = min(orig_soft, 512)
        resource.setrlimit(resource.RLIMIT_NOFILE, (low_soft, orig_hard))
        try:
            loader = DataLoader(
                _WorkerNofileProbeDataset(),
                batch_size=None,
                num_workers=1,
                worker_init_fn=enable_worker_gc,
            )
            worker_soft = list(loader)
            assert len(worker_soft) == 1
            assert worker_soft[0] > low_soft
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, (orig_soft, orig_hard))
