"""G1 — logging cadence & train-metric contract (docs/testing.md, End-to-end scenario gallery).

Drives a real ~12-step :class:`~oplm.training.trainer.Trainer` run with
``log_every=3`` across the ``(device, precision)`` matrix and asserts the
observable logging contract: train metrics are emitted exactly on the cadence,
every payload carries the full ``train/*`` key set with finite values, the
sample/token counters advance by their hand-computed amounts, and the FLOP
accounting is internally consistent with ``estimate_flops_per_token``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest

from oplm.training.flops import estimate_flops_per_token
from tests.training.conftest import (
    DEVICE_PRECISION_PARAMS,
    FullRecordingCallback,
    configure_accelerator_device,
    tiny_train_cfg,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.slow

_TRAIN_KEYS = (
    "train/loss",
    "train/lr",
    "train/epoch",
    "train/samples",
    "train/tokens",
    "train/flops",
)
_MAX_STEPS = 12
_LOG_EVERY = 3
_BATCH_SIZE = 4


@pytest.mark.parametrize(("device", "precision"), DEVICE_PRECISION_PARAMS)
def test_logging_cadence_and_metric_contract(
    device: str,
    precision: str,
    training_parquet: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Train logs land on multiples of ``log_every`` with a complete, finite payload."""
    from oplm.training.trainer import Trainer

    configure_accelerator_device(device, monkeypatch)
    cfg = tiny_train_cfg(
        tmp_path,
        training_parquet,
        max_steps=_MAX_STEPS,
        batch_size=_BATCH_SIZE,
        log_every=_LOG_EVERY,
        mixed_precision=precision,
    )
    callback = FullRecordingCallback()
    Trainer(cfg, callbacks=[callback]).train()

    # Lifecycle brackets fire exactly once each.
    assert callback.train_start_count == 1
    assert callback.train_end_count == 1

    # Train metrics are emitted exactly on multiples of log_every (12 steps / 3).
    assert callback.train_log_steps == [3, 6, 9, 12]

    flops_per_token = estimate_flops_per_token(cfg.model)
    prev_tokens = 0
    prev_samples = 0
    for step, metrics in callback.train_logs:
        # Every train payload carries the full key set, all finite.
        for key in _TRAIN_KEYS:
            assert key in metrics, f"missing {key} at step {step}"
            assert math.isfinite(metrics[key]), f"{key} not finite at step {step}"

        # samples is deterministic: one full batch per opt step (single epoch, no
        # accumulation), counted once per micro-batch.
        assert metrics["train/samples"] == _BATCH_SIZE * step

        # Counters are monotonically non-decreasing.
        assert metrics["train/tokens"] >= prev_tokens
        assert metrics["train/samples"] >= prev_samples
        prev_tokens = metrics["train/tokens"]
        prev_samples = metrics["train/samples"]

        # Real data means real (positive) token counts, and FLOPs are exactly the
        # per-token estimate times the cumulative token count.
        assert metrics["train/tokens"] > 0
        assert metrics["train/flops"] == flops_per_token * metrics["train/tokens"]


def test_off_cadence_eval_logs_carry_xaxis_clocks(
    training_parquet: Path,
    tmp_path: Path,
) -> None:
    """Eval logs landing off ``log_every`` still emit ``train/flops`` and ``train/tokens``."""
    from oplm.training.trainer import Trainer

    # log_every=10 never fires during a 5-step run, while an eval at step 3 fires off-cadence.
    cfg = tiny_train_cfg(
        tmp_path,
        training_parquet,
        max_steps=5,
        batch_size=4,
        log_every=10,
        eval={
            "hd": {
                "path": str(training_parquet),
                "type": "sequence",
                "every": {"steps": 3},
            }
        },
    )
    callback = FullRecordingCallback()
    logged_to_accelerator: list[tuple[int | None, dict[str, float]]] = []
    trainer = Trainer(cfg, callbacks=[callback])
    orig_log = trainer.accelerator.log

    def _capture_log(values: dict[str, float], step: int | None = None, **kwargs: object) -> None:
        logged_to_accelerator.append((step, dict(values)))
        orig_log(values, step=step, **kwargs)

    trainer.accelerator.log = _capture_log  # type: ignore[method-assign]
    trainer.train()

    assert callback.train_logs == []
    assert callback.eval_steps == [3, 5]
    # Pure eval payloads reach on_eval_end without train/* keys.
    for _, ev in callback.evals:
        assert "train/flops" not in ev
        assert "eval/hd/loss" in ev

    # Every row sent to accelerator.log (and W&B) carries both eval/* AND the x-axis clocks.
    assert [step for step, _ in logged_to_accelerator] == [3, 5]
    flops_per_token = estimate_flops_per_token(cfg.model)
    for expected_step, (step, payload) in zip((3, 5), logged_to_accelerator, strict=True):
        assert step == expected_step
        assert "eval/hd/loss" in payload
        assert payload["train/global_step"] == expected_step
        assert payload["train/samples"] == 4 * expected_step
        assert payload["train/tokens"] > 0
        assert payload["train/epoch"] > 0
        assert payload["train/flops"] == flops_per_token * payload["train/tokens"]
