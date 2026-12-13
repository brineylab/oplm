"""Unit tests for Trainer compile wiring and Dynamo recompile-budget logic.

These tests monkeypatch ``torch.compile`` to capture call kwargs without
triggering a real compilation (which would be slow on CPU). They follow the
same pattern as ``test_compile_ddp_optimizer.py``: build a real
``Trainer.__init__`` on CPU with a tiny config, inspect side-effects.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.training.conftest import configure_accelerator_device, tiny_train_cfg


def test_train_end_callback_is_not_emitted_on_nonmain_process() -> None:
    from oplm.training.trainer import Trainer

    trainer = Trainer.__new__(Trainer)
    trainer.accelerator = SimpleNamespace(is_main_process=False)
    calls: list[Trainer] = []

    class Callback:
        def on_train_end(self, callback_trainer: Trainer) -> None:
            calls.append(callback_trainer)

    trainer.callbacks = [Callback()]
    trainer._emit_train_end()
    assert calls == []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _CompileCapture:
    """Accumulates every ``torch.compile(model, ...)`` call for later inspection."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, model, **kwargs):
        self.calls.append(kwargs)
        return model  # pass through the unwrapped model (no real compilation)


class _ListHandler(logging.Handler):
    """Collect log records emitted to a given logger."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


# ---------------------------------------------------------------------------
# compile_dynamic wiring: kwarg reaches torch.compile + cache_size_limit raised
# ---------------------------------------------------------------------------


def test_compile_dynamic_false_passed_to_torch_compile(
    tmp_path: Path,
    training_parquet: Path,
    reset_dynamo: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """compile_dynamic=False must be forwarded as ``dynamic=False`` to torch.compile
    AND Dynamo cache_size_limit must be raised when pad_to_multiple_of is set.

    The test monkeypatches ``torch.compile`` so no actual compilation occurs and
    the Trainer can be built on CPU. The captured kwargs are then inspected.
    """
    from torch import _dynamo

    from oplm.training import trainer as trainer_module
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    capture = _CompileCapture()
    monkeypatch.setattr(trainer_module.torch, "compile", capture)

    # pad_to_multiple_of=32 so the bucket-raise branch executes (not the warning branch)
    cfg = tiny_train_cfg(
        tmp_path,
        training_parquet,
        max_steps=1,
        compile=True,
        compile_dynamic=False,
        max_position_embeddings=64,
        pad_to_multiple_of=32,
    )

    original_limit = _dynamo.config.cache_size_limit
    Trainer(cfg)

    # The compile call must have forwarded dynamic=False
    assert len(capture.calls) == 1, f"Expected 1 torch.compile call, got {len(capture.calls)}"
    assert capture.calls[0]["dynamic"] is False, (
        f"Expected dynamic=False, got dynamic={capture.calls[0]['dynamic']!r}"
    )

    # The Dynamo cache_size_limit must have been raised above its original value.
    # With max_position_embeddings=64 and pad_to_multiple_of=32: buckets=2, limit=max(orig,10)
    assert _dynamo.config.cache_size_limit > original_limit, (
        f"cache_size_limit was not raised: "
        f"original={original_limit}, current={_dynamo.config.cache_size_limit}"
    )


def test_compile_dynamic_true_passes_through(
    tmp_path: Path,
    training_parquet: Path,
    reset_dynamo: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """compile_dynamic=True (default) must be forwarded as ``dynamic=True`` to torch.compile.

    The recompile-budget branch must NOT fire when compile_dynamic is True.
    """
    from torch import _dynamo

    from oplm.training import trainer as trainer_module
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    capture = _CompileCapture()
    monkeypatch.setattr(trainer_module.torch, "compile", capture)

    original_limit = _dynamo.config.cache_size_limit
    cfg = tiny_train_cfg(
        tmp_path,
        training_parquet,
        max_steps=1,
        compile=True,
        compile_dynamic=True,
    )
    Trainer(cfg)

    assert len(capture.calls) == 1
    assert capture.calls[0]["dynamic"] is True
    # cache_size_limit must be untouched when compile_dynamic=True
    assert _dynamo.config.cache_size_limit == original_limit, (
        "cache_size_limit was unexpectedly modified for compile_dynamic=True"
    )


# ---------------------------------------------------------------------------
# Throughput accumulator unit tests
# ---------------------------------------------------------------------------


def test_throughput_logging(
    tmp_path: Path,
    training_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Throughput metrics are emitted correctly when window data is present.

    Drive the throughput accumulators directly: set the window fields, capture
    _log_metrics via monkeypatch, call _log_step, and assert the emitted metrics.

    Checks:
    - train/tokens_per_sec, train/step_time_s, train/achieved_tflops are present
      and numerically correct.
    - train/mfu appears only when peak_tflops is set.
    - Window resets to zero after logging.
    """
    from oplm.training import trainer as trainer_module
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    # Monkeypatch torch.compile to avoid real compilation
    monkeypatch.setattr(trainer_module.torch, "compile", lambda model, **kw: model)

    # Build trainer without peak_tflops set
    cfg_no_peak = tiny_train_cfg(
        tmp_path / "no_peak",
        training_parquet,
        max_steps=1,
        compile=False,
    )
    trainer = Trainer(cfg_no_peak)

    # Seed window with known values
    window_tokens = 1000
    window_seconds = 0.5
    window_steps = 2
    trainer._tput_window_tokens = window_tokens
    trainer._tput_window_seconds = window_seconds
    trainer._tput_window_steps = window_steps

    # Capture _log_metrics calls
    captured: list[dict[str, float]] = []

    def _capture_log_metrics(metrics: dict[str, float]) -> None:
        captured.append(dict(metrics))

    monkeypatch.setattr(trainer, "_log_metrics", _capture_log_metrics)

    # Call _log_step (loss value is irrelevant for this test)
    trainer._log_step(0.5)

    assert len(captured) == 1
    m = captured[0]

    # Numerically correct
    expected_tps = window_tokens / window_seconds  # 2000.0
    expected_step_time = window_seconds / window_steps  # 0.25
    expected_tflops = trainer.flops_per_token * window_tokens / window_seconds / 1e12

    assert "train/tokens_per_sec" in m, "train/tokens_per_sec missing"
    assert "train/step_time_s" in m, "train/step_time_s missing"
    assert "train/achieved_tflops" in m, "train/achieved_tflops missing"
    assert abs(m["train/tokens_per_sec"] - expected_tps) < 1e-6, (
        f"tokens_per_sec: got {m['train/tokens_per_sec']}, expected {expected_tps}"
    )
    assert abs(m["train/step_time_s"] - expected_step_time) < 1e-9, (
        f"step_time_s: got {m['train/step_time_s']}, expected {expected_step_time}"
    )
    assert abs(m["train/achieved_tflops"] - expected_tflops) < 1e-12, (
        f"achieved_tflops: got {m['train/achieved_tflops']}, expected {expected_tflops}"
    )

    # train/mfu must NOT appear when peak_tflops is not set
    assert "train/mfu" not in m, f"train/mfu should be absent when peak_tflops=None, got {m}"

    # Window must reset
    assert trainer._tput_window_tokens == 0
    assert trainer._tput_window_seconds == 0.0
    assert trainer._tput_window_steps == 0


def test_throughput_mfu_emitted_when_peak_tflops_set(
    tmp_path: Path,
    training_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """train/mfu is emitted when peak_tflops is set and is numerically correct."""
    from oplm.training import trainer as trainer_module
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    monkeypatch.setattr(trainer_module.torch, "compile", lambda model, **kw: model)

    peak = 312.0  # arbitrary TFLOPs (e.g. A100 BF16 peak)
    cfg_with_peak = tiny_train_cfg(
        tmp_path / "with_peak",
        training_parquet,
        max_steps=1,
        compile=False,
    )
    # Set peak_tflops directly on the config (conftest exposes it via tiny_train_cfg but compile=False skips the compile block)
    cfg_with_peak.train.peak_tflops = peak

    trainer = Trainer(cfg_with_peak)

    window_tokens = 2000
    window_seconds = 1.0
    trainer._tput_window_tokens = window_tokens
    trainer._tput_window_seconds = window_seconds
    trainer._tput_window_steps = 4

    captured: list[dict[str, float]] = []
    monkeypatch.setattr(trainer, "_log_metrics", lambda m: captured.append(dict(m)))

    trainer._log_step(0.5)

    assert len(captured) == 1
    m = captured[0]

    assert "train/mfu" in m, "train/mfu must be present when peak_tflops is set"
    expected_achieved = trainer.flops_per_token * window_tokens / window_seconds / 1e12
    expected_mfu = expected_achieved / peak
    assert abs(m["train/mfu"] - expected_mfu) < 1e-12, (
        f"mfu: got {m['train/mfu']}, expected {expected_mfu}"
    )


def test_throughput_empty_window_emits_no_tput_keys(
    tmp_path: Path,
    training_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No throughput keys appear when the window is empty (warmup exclusion)."""
    from oplm.training import trainer as trainer_module
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    monkeypatch.setattr(trainer_module.torch, "compile", lambda model, **kw: model)

    cfg = tiny_train_cfg(
        tmp_path / "empty_window",
        training_parquet,
        max_steps=1,
        compile=False,
    )
    trainer = Trainer(cfg)

    # Window is at defaults (all zeros) — no throughput metrics should appear
    captured: list[dict[str, float]] = []
    monkeypatch.setattr(trainer, "_log_metrics", lambda m: captured.append(dict(m)))

    trainer._log_step(0.5)

    assert len(captured) == 1
    m = captured[0]
    for key in ("train/tokens_per_sec", "train/step_time_s", "train/achieved_tflops", "train/mfu"):
        assert key not in m, f"{key} should be absent when window is empty, got {m}"


def test_compile_dynamic_false_no_pad_emits_warning(
    tmp_path: Path,
    training_parquet: Path,
    reset_dynamo: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """compile_dynamic=False + pad_to_multiple_of=None must emit a logger.warning.

    Without padding bucketing, non-dynamic compile sees every unique sequence
    length as a new shape, thrashing Dynamo recompiles.
    """
    from oplm.training import trainer as trainer_module
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    capture = _CompileCapture()
    monkeypatch.setattr(trainer_module.torch, "compile", capture)

    cfg = tiny_train_cfg(
        tmp_path,
        training_parquet,
        max_steps=1,
        compile=True,
        compile_dynamic=False,
        pad_to_multiple_of=None,
    )

    handler = _ListHandler()
    handler.setLevel(logging.WARNING)
    trainer_module.logger.addHandler(handler)
    try:
        Trainer(cfg)
    finally:
        trainer_module.logger.removeHandler(handler)

    warning_msgs = [r.getMessage() for r in handler.records if r.levelno == logging.WARNING]
    assert any("thrash" in m or "unbounded" in m for m in warning_msgs), (
        "Expected a warning about unbounded shapes / recompile thrashing; "
        f"got warning messages: {warning_msgs!r}"
    )


# ---------------------------------------------------------------------------
# Process-group timeout wiring (Task 1.8)
# ---------------------------------------------------------------------------


def test_accelerator_pg_timeout_uses_dist_timeout_minutes(
    tmp_path: Path,
    training_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`train.dist_timeout_minutes` must reach the Accelerator as an InitProcessGroupKwargs."""
    from datetime import timedelta

    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    cfg = tiny_train_cfg(tmp_path, training_parquet, max_steps=1)
    cfg.train.dist_timeout_minutes = 7
    trainer = Trainer(cfg)

    assert trainer.accelerator.init_handler is not None
    assert trainer.accelerator.init_handler.timeout == timedelta(minutes=7)


def test_accelerator_pg_timeout_uses_config_default(
    tmp_path: Path,
    training_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default dist_timeout_minutes=15 must reach the Accelerator too."""
    from datetime import timedelta

    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    cfg = tiny_train_cfg(tmp_path, training_parquet, max_steps=1)
    assert cfg.train.dist_timeout_minutes == 15
    trainer = Trainer(cfg)

    assert trainer.accelerator.init_handler.timeout == timedelta(minutes=15)


def test_accelerator_ddp_bucket_cap_mb_wiring(
    tmp_path: Path,
    training_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DDP attaches gradient_as_bucket_view, broadcast_buffers=False, and optional bucket cap."""
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    default_cfg = tiny_train_cfg(tmp_path / "default", training_parquet, max_steps=1)
    default_cfg.train.ddp_bucket_cap_mb = None
    default_trainer = Trainer(default_cfg)
    assert default_trainer.accelerator.ddp_handler is not None
    assert default_trainer.accelerator.ddp_handler.to_kwargs() == {
        "broadcast_buffers": False,
        "gradient_as_bucket_view": True,
    }

    custom_cfg = tiny_train_cfg(tmp_path / "custom", training_parquet, max_steps=1)
    custom_cfg.train.ddp_bucket_cap_mb = 256
    custom_trainer = Trainer(custom_cfg)
    assert custom_trainer.accelerator.ddp_handler is not None
    assert custom_trainer.accelerator.ddp_handler.bucket_cap_mb == 256
    assert custom_trainer.accelerator.ddp_handler.to_kwargs() == {
        "broadcast_buffers": False,
        "bucket_cap_mb": 256,
        "gradient_as_bucket_view": True,
    }


# ---------------------------------------------------------------------------
# Preflight check wiring (Task 1.8)
# ---------------------------------------------------------------------------


def test_preflight_runs_before_output_dir_is_touched(
    tmp_path: Path,
    training_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing preflight aborts Trainer.__init__ before anything touches output_dir.

    Patches `oplm.training.preflight.run_preflight` (the module Trainer.__init__ imports
    it from) to raise, and asserts the failure surfaces before the stale-checkpoint-cleanup
    /output_dir.mkdir block that follows Accelerator construction.
    """
    from oplm.training import preflight as preflight_module
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    calls: list[object] = []

    def _boom(accelerator: object) -> None:
        calls.append(accelerator)
        raise RuntimeError("preflight check failed on host fakehost: boom")

    monkeypatch.setattr(preflight_module, "run_preflight", _boom)

    run_dir = tmp_path / "run"
    cfg = tiny_train_cfg(run_dir, training_parquet, max_steps=1)

    with pytest.raises(RuntimeError, match="preflight check failed"):
        Trainer(cfg)

    assert len(calls) == 1
    assert not run_dir.exists(), "output_dir must not be created before preflight passes"


# ---------------------------------------------------------------------------
# Loss-spike warn-only detector (Task 1.8)
# ---------------------------------------------------------------------------


def test_log_step_suppresses_loss_spike_warning_during_warmup(
    tmp_path: Path,
    training_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No loss-spike warning fires within the first 50 logged steps, however extreme."""
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    cfg = tiny_train_cfg(tmp_path, training_parquet, max_steps=1, compile=False)
    trainer = Trainer(cfg)
    monkeypatch.setattr(trainer, "_log_metrics", lambda m: None)

    with caplog.at_level(logging.WARNING, logger="oplm.training.trainer"):
        for _ in range(49):
            trainer._log_step(1.0)
        trainer._log_step(100.0)  # a 100x spike, but still within the warmup window

    assert not any("loss spike" in r.getMessage() for r in caplog.records)


def test_log_step_warns_on_loss_spike_after_warmup(
    tmp_path: Path,
    training_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A loss > 3x the EMA warns (does not raise) once past the 50-logged-step warmup."""
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    cfg = tiny_train_cfg(tmp_path, training_parquet, max_steps=1, compile=False)
    trainer = Trainer(cfg)
    monkeypatch.setattr(trainer, "_log_metrics", lambda m: None)

    with caplog.at_level(logging.WARNING, logger="oplm.training.trainer"):
        for _ in range(50):
            trainer._log_step(1.0)
        trainer._log_step(10.0)  # 51st logged step; EMA is ~1.0, so 10 > 3x it

    assert any("loss spike" in r.getMessage() for r in caplog.records)


def test_log_step_does_not_warn_below_spike_threshold(
    tmp_path: Path,
    training_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A mild loss increase (below 3x EMA) past warmup does not warn."""
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    cfg = tiny_train_cfg(tmp_path, training_parquet, max_steps=1, compile=False)
    trainer = Trainer(cfg)
    monkeypatch.setattr(trainer, "_log_metrics", lambda m: None)

    with caplog.at_level(logging.WARNING, logger="oplm.training.trainer"):
        for _ in range(50):
            trainer._log_step(1.0)
        trainer._log_step(2.0)  # well under 3x the ~1.0 EMA

    assert not any("loss spike" in r.getMessage() for r in caplog.records)


# --- _SaveDeferral (Task 3.3 controller addition: worker-cycle save alignment) ----------


def _run_deferral(
    triggers: dict[int, bool],
    *,
    num_workers: int,
    batches_by_step: dict[int, int],
    last_step: int,
) -> list[int]:
    """Drive a fresh ``_SaveDeferral`` over steps ``1..last_step``; return steps it fires on."""
    from oplm.training.trainer import _SaveDeferral

    deferral = _SaveDeferral()
    fired = []
    for step in range(1, last_step + 1):
        if deferral.decide(
            triggered=triggers.get(step, False),
            batches_in_epoch=batches_by_step[step],
            num_workers=num_workers,
            global_step=step,
        ):
            fired.append(step)
    return fired


def test_save_deferral_fires_immediately_when_aligned() -> None:
    """An already-aligned trigger (batches_in_epoch % num_workers == 0) fires the same step."""
    fired = _run_deferral({2: True}, num_workers=2, batches_by_step={1: 1, 2: 2, 3: 3}, last_step=3)
    assert fired == [2]


def test_save_deferral_waits_for_the_next_aligned_step() -> None:
    """A misaligned trigger defers until the first later step where alignment holds."""
    # Trigger at step 1 (batches_in_epoch=1, odd); alignment arrives at step 2 (batches=2).
    fired = _run_deferral({1: True}, num_workers=2, batches_by_step={1: 1, 2: 2, 3: 3}, last_step=3)
    assert fired == [2]


def test_save_deferral_num_workers_le_1_never_defers() -> None:
    """``num_workers<=1`` is always "aligned" -- no deferral, identical to pre-3.3 behavior."""
    fired = _run_deferral(
        {1: True, 3: True}, num_workers=1, batches_by_step={1: 7, 2: 8, 3: 9}, last_step=3
    )
    assert fired == [1, 3]


def test_save_deferral_budget_expires_and_forces_a_save() -> None:
    """A pathological grad-accum/num_workers combo that never aligns forces a save anyway.

    ``num_workers=2`` with a step-to-step batch delta of 2 (grad_accum=2) never changes
    ``batches_in_epoch``'s parity once it starts odd, so alignment is unreachable -- the
    budget (``num_workers - 1 == 1`` extra step) must expire and force the save on the
    very next step instead of deferring forever.
    """
    fired = _run_deferral(
        {1: True},
        num_workers=2,
        batches_by_step={1: 1, 2: 3, 3: 5, 4: 7},
        last_step=4,
    )
    # Deferred at step 1 (odd, budget not yet expired); forced at step 2 (still odd, but
    # the 1-extra-step budget for num_workers=2 has expired).
    assert fired == [2]


def test_save_deferral_only_defers_while_a_trigger_is_pending() -> None:
    """With nothing triggered and nothing pending, ``decide`` never fires."""
    fired = _run_deferral({}, num_workers=2, batches_by_step={1: 1, 2: 2, 3: 4}, last_step=3)
    assert fired == []


def test_save_deferral_resets_after_firing_so_a_later_trigger_gets_its_own_budget() -> None:
    """After firing, a later trigger starts its own fresh deferral window."""
    # Step 1 triggers, misaligned (odd) -> defers to step 2 (aligned, fires).
    # Step 3 triggers again, misaligned (odd) -> defers to step 4 (aligned, fires).
    fired = _run_deferral(
        {1: True, 3: True},
        num_workers=2,
        batches_by_step={1: 1, 2: 2, 3: 3, 4: 4},
        last_step=4,
    )
    assert fired == [2, 4]


@pytest.mark.parametrize("strategy", ["stack", "interleave"])
def test_loop_startup_reports_physical_effective_depth_and_unique_parameters(
    tmp_path: Path,
    training_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    strategy: str,
) -> None:
    from oplm.model import OplmForMaskedLM
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)
    cfg = tiny_train_cfg(
        tmp_path,
        training_parquet,
        num_hidden_layers=3,
        num_loops=2,
        loop_start=1,
        loop_strategy=strategy,
    )
    cfg.model.tie_word_embeddings = True
    unique = sum(p.numel() for p in OplmForMaskedLM(cfg.model).parameters())
    with caplog.at_level(logging.INFO, logger="oplm.training.trainer"):
        Trainer(cfg)
    assert "physical_depth=3" in caplog.text
    assert "effective_depth=5" in caplog.text
    assert f"unique_parameters={unique}" in caplog.text
    assert f"strategy={strategy}" in caplog.text
    assert "range=[1, 3)" in caplog.text


def test_grad_norm_and_microbatch_loss_do_not_sync_mid_step(
    tmp_path: Path,
    training_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """grad_norm stays on-device until _log_step and micro-batch losses stay on-device
    until the optimizer step boundary (no mid-step host-device syncs)."""
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)
    cfg = tiny_train_cfg(
        tmp_path,
        training_parquet,
        max_steps=2,
        log_every=2,
        gradient_accumulation_steps=2,
        max_grad_norm=1.0,
    )
    trainer = Trainer(cfg)

    events: list[str] = []
    real_clip = trainer.accelerator.clip_grad_norm_

    class _TrackedNorm(torch.Tensor):
        """Tensor subclass that records any scalar host read via .item() or float()."""

        def item(self) -> float:
            events.append("grad_norm_sync")
            return super().item()

        def __float__(self) -> float:
            events.append("grad_norm_sync")
            return super().__float__()

    norm_values = iter([0.5, 2.0])

    def _spy_clip(parameters, max_norm, norm_type=2):
        real_clip(parameters, max_norm, norm_type=norm_type)
        events.append("clip")
        return torch.tensor(next(norm_values), dtype=torch.float32).as_subclass(_TrackedNorm)

    monkeypatch.setattr(trainer.accelerator, "clip_grad_norm_", _spy_clip)

    real_step = trainer.optimizer.step

    def _spy_step(*args, **kwargs):
        events.append("optimizer_step")
        return real_step(*args, **kwargs)

    monkeypatch.setattr(trainer.optimizer, "step", _spy_step)

    captured_logs: list[dict[str, float]] = []
    real_log_metrics = trainer._log_metrics

    def _spy_log_metrics(metrics: dict[str, float]) -> None:
        events.append("log_metrics")
        captured_logs.append(dict(metrics))
        real_log_metrics(metrics)

    monkeypatch.setattr(trainer, "_log_metrics", _spy_log_metrics)

    trainer.train()

    # Neither clip() call may sync grad_norm before its paired optimizer_step,
    # and step 1 (non-logging step) must not sync grad_norm at all.
    assert "grad_norm_sync" not in events[: events.index("optimizer_step")]
    first_clip_idx = events.index("clip")
    second_clip_idx = events.index("clip", first_clip_idx + 1)
    assert "grad_norm_sync" not in events[first_clip_idx:second_clip_idx]

    # Window stats logged at step 2 must still be exact: mean(0.5, 2.0)=1.25, max=2.0, clip_frac=0.5
    assert len(captured_logs) == 1
    assert captured_logs[0]["train/grad_norm"] == pytest.approx(1.25)
    assert captured_logs[0]["train/grad_norm_max"] == pytest.approx(2.0)
    assert captured_logs[0]["train/clip_frac"] == pytest.approx(0.5)
