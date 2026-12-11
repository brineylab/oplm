"""Tests for horizon-free power-law WSD LR schedule (``train.scheduler=wsd_power``)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from oplm.config import TrainConfig, load_config, serialize_config
from oplm.training.checkpoint import validate_schedule_compat
from oplm.training.optim import PowerScheduleState, get_schedule_fn
from tests.training.conftest import FullRecordingCallback, tiny_train_cfg

if TYPE_CHECKING:
    from pathlib import Path


# --- Unit tests: config validation, curve math, horizon & batch invariance -----


def test_wsd_power_config_validation_and_roundtrip(tmp_path: Path) -> None:
    tc = TrainConfig(scheduler="wsd_power", wsd_power_alpha=0.51, wsd_power_tokens=100_000)
    assert tc.scheduler == "wsd_power"
    assert tc.wsd_power_alpha == 0.51
    assert tc.wsd_power_tokens == 100_000

    for bad_alpha in (0.0, -0.5, math.nan, math.inf):
        with pytest.raises(ValueError, match="wsd_power_alpha"):
            TrainConfig(wsd_power_alpha=bad_alpha)

    for bad_tokens in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="wsd_power_tokens"):
            TrainConfig(wsd_power_tokens=bad_tokens)  # type: ignore[arg-type]

    cfg = load_config(
        [
            "train.scheduler=wsd_power",
            "train.wsd_power_alpha=0.6",
            "train.wsd_power_tokens=2000000",
        ]
    )
    assert cfg.train.scheduler == "wsd_power"
    assert cfg.train.wsd_power_alpha == 0.6
    assert cfg.train.wsd_power_tokens == 2_000_000

    dumped = tmp_path / "run.yaml"
    dumped.write_text(serialize_config(cfg))
    reloaded = load_config(["--config", str(dumped)])
    assert reloaded.train.scheduler == "wsd_power"
    assert reloaded.train.wsd_power_alpha == 0.6
    assert reloaded.train.wsd_power_tokens == 2_000_000


def test_wsd_power_step_indexed_curve_continuity_and_horizon_invariance() -> None:
    fn_short = get_schedule_fn(
        "wsd_power",
        warmup_steps=10,
        total_steps=60,
        min_ratio=0.1,
        stable_steps=30,
        wsd_power_alpha=0.5,
    )
    fn_long = get_schedule_fn(
        "wsd_power",
        warmup_steps=10,
        total_steps=200,
        min_ratio=0.1,
        stable_steps=150,
        wsd_power_alpha=0.5,
    )

    # Warmup: linear 0 -> 1.
    assert fn_short(0) == pytest.approx(0.0)
    assert fn_short(5) == pytest.approx(0.5)
    # Smooth peak at warmup_steps = 10.
    assert fn_short(10) == pytest.approx(1.0)
    # Power-law pre-decay: (1 + (step - 10) / 10)^(-0.5) = (step / 10)^(-0.5).
    for step in (10, 15, 20, 30, 39):
        expected = (step / 10.0) ** (-0.5)
        assert fn_short(step) == pytest.approx(expected)
        # Horizon-free: identical during pre-decay regardless of total_steps.
        assert fn_long(step) == pytest.approx(expected)

    # Smooth continuity at decay boundary (step = 40): decay starts at (40/10)^(-0.5) = 0.5.
    start_mult = (40.0 / 10.0) ** (-0.5)
    assert start_mult == pytest.approx(0.5)
    assert fn_short(40) == pytest.approx(start_mult)
    # Linear midpoint (step = 50) and floor (step = 60).
    assert fn_short(50) == pytest.approx(0.1 + 0.5 * (start_mult - 0.1))
    assert fn_short(60) == pytest.approx(0.1)
    assert fn_short(70) == pytest.approx(0.1)


def test_wsd_power_step_indexed_clamps_to_min_ratio() -> None:
    fn = get_schedule_fn(
        "wsd_power",
        warmup_steps=2,
        total_steps=120,
        min_ratio=0.5,
        stable_steps=100,
        wsd_power_alpha=1.0,
    )
    # At step 4, (4/2)^(-1) = 0.5; past that it floors at min_ratio=0.5.
    assert fn(4) == pytest.approx(0.5)
    assert fn(50) == pytest.approx(0.5)
    assert fn(102) == pytest.approx(0.5)
    assert fn(120) == pytest.approx(0.5)


def test_wsd_power_token_indexed_batch_invariance_and_smooth_boundaries() -> None:
    # Two runs with different batch sizes (100 tok/step vs 200 tok/step) reach the same
    # post-warmup token count D_elapsed = 600 at different step numbers and get the exact
    # same LR multiplier.
    state_small = PowerScheduleState()
    fn_small = get_schedule_fn(
        "wsd_power",
        warmup_steps=2,
        total_steps=20,
        min_ratio=0.0,
        stable_steps=10,
        wsd_power_alpha=0.5,
        wsd_power_tokens=200,
        power_state=state_small,
    )
    state_large = PowerScheduleState()
    fn_large = get_schedule_fn(
        "wsd_power",
        warmup_steps=2,
        total_steps=20,
        min_ratio=0.0,
        stable_steps=10,
        wsd_power_alpha=0.5,
        wsd_power_tokens=200,
        power_state=state_large,
    )

    # Warmup (2 steps): small accumulates 200 tokens, large accumulates 400 tokens.
    assert fn_small(0) == 0.0
    state_small.tokens_seen = 100
    assert fn_small(1) == pytest.approx(0.5)
    state_small.tokens_seen = 200
    assert fn_small(2) == pytest.approx(1.0)  # latches warmup_end_tokens = 200
    assert state_small.warmup_end_tokens == 200

    assert fn_large(0) == 0.0
    state_large.tokens_seen = 200
    assert fn_large(1) == pytest.approx(0.5)
    state_large.tokens_seen = 400
    assert fn_large(2) == pytest.approx(1.0)  # latches warmup_end_tokens = 400
    assert state_large.warmup_end_tokens == 400

    # After 600 post-warmup tokens: small is at step 8 (800 tok), large is at step 5 (1000 tok).
    state_small.tokens_seen = 800
    state_large.tokens_seen = 1000
    expected = (1.0 + 600.0 / 200.0) ** (-0.5)  # 4^(-0.5) = 0.5
    assert fn_small(8) == pytest.approx(expected)
    assert fn_large(5) == pytest.approx(expected)

    # Enter linear decay at step 12 (tokens=1200 -> elapsed=1000 -> (1 + 5)^(-0.5)).
    state_small.tokens_seen = 1200
    expected_decay_start = (1.0 + 1000.0 / 200.0) ** (-0.5)
    assert fn_small(12) == pytest.approx(expected_decay_start)
    assert state_small.decay_start_mult == pytest.approx(expected_decay_start)
    # Subsequent decay steps ignore further token growth and ramp linearly to 0 over 8 steps.
    state_small.tokens_seen = 1600
    assert fn_small(16) == pytest.approx(0.5 * expected_decay_start)
    state_small.tokens_seen = 2000
    assert fn_small(20) == pytest.approx(0.0)


def test_validate_schedule_compat_catches_wsd_power_drift(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoint-10"
    ckpt.mkdir()
    saved_cfg = load_config(
        [
            "train.scheduler=wsd_power",
            "train.wsd_power_alpha=0.5",
            "train.wsd_power_tokens=100000",
            "train.max_steps=100",
        ]
    )
    (ckpt / "config.yaml").write_text(serialize_config(saved_cfg))

    # Exact match passes.
    validate_schedule_compat(ckpt, saved_cfg, checkpoint_global_step=10)

    # Alpha drift raises.
    diff_alpha = replace(saved_cfg, train=replace(saved_cfg.train, wsd_power_alpha=0.7))
    with pytest.raises(ValueError, match="wsd_power_alpha"):
        validate_schedule_compat(ckpt, diff_alpha, checkpoint_global_step=10)

    # Token-scale drift raises.
    diff_tokens = replace(saved_cfg, train=replace(saved_cfg.train, wsd_power_tokens=200_000))
    with pytest.raises(ValueError, match="wsd_power_tokens"):
        validate_schedule_compat(ckpt, diff_tokens, checkpoint_global_step=10)


# --- End-to-end CPU tests: full curve, checkpoint resume, decay branching ------


def _power_cfg(
    out_dir: Path,
    data: Path,
    *,
    max_steps: int,
    warmup_steps: int = 2,
    stable_steps: int = 4,
    lr: float = 1e-2,
    min_lr: float = 1e-3,
    wsd_power_alpha: float = 0.5,
    wsd_power_tokens: int | None = 512,
    optimizer: str = "adamw",
    save_every: int = 10_000,
    resume_from: str | None = None,
    branch_from: str | None = None,
) -> Any:
    cfg = tiny_train_cfg(
        out_dir,
        data,
        max_steps=max_steps,
        tokens_per_step=256,
        batch_tokens=256,
        pack_sequences=True,
        optimizer=optimizer,
        lr=lr,
        min_lr=min_lr,
        scheduler="wsd_power",
        warmup_steps=warmup_steps,
        stable_steps=stable_steps,
        log_every=1,
        save_every=save_every,
        resume_from=resume_from,
        branch_from=branch_from,
    )
    cfg.train = replace(
        cfg.train,
        wsd_power_alpha=wsd_power_alpha,
        wsd_power_tokens=wsd_power_tokens,
    )
    return cfg


@pytest.mark.slow
def test_wsd_power_e2e_token_curve_and_resume_equivalence(
    training_parquet: Path, tmp_path: Path
) -> None:
    from oplm.training.trainer import Trainer

    # 2 warmup + 4 power + 4 linear decay = 10 steps total.
    full_cfg = _power_cfg(
        tmp_path / "full",
        training_parquet,
        max_steps=10,
        warmup_steps=2,
        stable_steps=4,
        save_every=4,
    )
    full_cb = FullRecordingCallback()
    full_trainer = Trainer(full_cfg, callbacks=[full_cb])
    full_trainer.train()

    logs = dict(full_cb.train_logs)
    assert len(logs) == 10

    # Warmup steps 1 -> 0.5*lr, 2 -> 1.0*lr.
    assert logs[1]["train/lr"] == pytest.approx(0.005)
    assert logs[2]["train/lr"] == pytest.approx(0.01)

    # Power-law pre-decay steps 3..5: exact formula using logged tokens.
    warmup_end_tokens = logs[2]["train/tokens"]
    for step in (3, 4, 5):
        elapsed = logs[step]["train/tokens"] - warmup_end_tokens
        expected_mult = max(0.1, (1.0 + elapsed / 512.0) ** (-0.5))
        assert logs[step]["train/lr"] == pytest.approx(0.01 * expected_mult)

    # Decay boundary at step 6: starts at exact power-law multiplier at step 6's tokens.
    elapsed_6 = logs[6]["train/tokens"] - warmup_end_tokens
    start_mult = max(0.1, (1.0 + elapsed_6 / 512.0) ** (-0.5))
    assert logs[6]["train/lr"] == pytest.approx(0.01 * start_mult)

    # Linear decay steps 7..10 reach min_lr=0.001 at step 10.
    for step in (7, 8, 9, 10):
        progress = (step - 6) / 4.0
        expected_mult = 0.1 + (start_mult - 0.1) * (1.0 - progress)
        assert logs[step]["train/lr"] == pytest.approx(0.01 * expected_mult)
    assert logs[10]["train/lr"] == pytest.approx(0.001)

    # Resume from checkpoint-4 (mid-power phase) and checkpoint-8 (mid-decay phase):
    # LR trajectory matches the uninterrupted run at every single remaining step.
    for ckpt_step in (4, 8):
        ckpt_dir = tmp_path / "full" / f"checkpoint-{ckpt_step}"
        assert ckpt_dir.is_dir()
        res_cfg = _power_cfg(
            tmp_path / f"resumed_{ckpt_step}",
            training_parquet,
            max_steps=10,
            warmup_steps=2,
            stable_steps=4,
            resume_from=str(ckpt_dir),
        )
        res_cb = FullRecordingCallback()
        Trainer(res_cfg, callbacks=[res_cb]).train()
        res_logs = dict(res_cb.train_logs)
        assert list(res_logs.keys()) == list(range(ckpt_step + 1, 11))
        for step in range(ckpt_step + 1, 11):
            assert res_logs[step]["train/lr"] == pytest.approx(logs[step]["train/lr"])


@pytest.mark.slow
def test_wsd_power_branch_decay_has_zero_discontinuity(
    training_parquet: Path, tmp_path: Path
) -> None:
    from oplm.training.trainer import Trainer

    # Parent: long horizon-free power-law run (Muon + auxiliary AdamW), stopping at step 5.
    parent_cfg = _power_cfg(
        tmp_path / "parent",
        training_parquet,
        max_steps=5,
        warmup_steps=2,
        stable_steps=100,
        lr=1e-2,
        min_lr=0.0,
        wsd_power_alpha=0.5,
        wsd_power_tokens=512,
        optimizer="muon",
        save_every=5,
    )
    parent_cb = FullRecordingCallback()
    Trainer(parent_cfg, callbacks=[parent_cb]).train()
    parent_lr_at_5 = dict(parent_cb.train_logs)[5]["train/lr"]
    parent_adamw_lr_at_5 = dict(parent_cb.train_logs)[5]["train/lr_adamw"]
    assert 0.0 < parent_lr_at_5 < 1e-2

    # Branch a 4-step linear decay off checkpoint-5 (warmup=2, stable=3 -> decay starts at step 5).
    ckpt5 = tmp_path / "parent" / "checkpoint-5"
    branch_cfg = _power_cfg(
        tmp_path / "branch",
        training_parquet,
        max_steps=9,
        warmup_steps=2,
        stable_steps=3,
        lr=1e-2,
        min_lr=0.0,
        wsd_power_alpha=0.5,
        wsd_power_tokens=512,
        optimizer="muon",
        branch_from=str(ckpt5),
    )
    branch_cb = FullRecordingCallback()
    branch_trainer = Trainer(branch_cfg, callbacks=[branch_cb])

    # Before the first branch step runs, both Muon and AdamW LRs match checkpoint-5 exactly.
    assert branch_trainer.scheduler.get_last_lr()[0] == pytest.approx(parent_lr_at_5)
    assert branch_trainer.schedulers[-1].get_last_lr()[0] == pytest.approx(parent_adamw_lr_at_5)

    branch_trainer.train()
    branch_logs = dict(branch_cb.train_logs)
    assert list(branch_logs.keys()) == [6, 7, 8, 9]
    for idx, step in enumerate((6, 7, 8, 9), start=1):
        expected_frac = 1.0 - idx / 4.0
        assert branch_logs[step]["train/lr"] == pytest.approx(parent_lr_at_5 * expected_frac)
        assert branch_logs[step]["train/lr_adamw"] == pytest.approx(
            parent_adamw_lr_at_5 * expected_frac
        )
    assert branch_logs[9]["train/lr"] == pytest.approx(0.0)
