"""Tests for token-indexed batch-size ramping (``train.batch_schedule``)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from oplm.config import (
    BatchMilestone,
    BatchStage,
    TrainConfig,
    active_batch_stage,
    load_config,
    parse_batch_schedule,
    resolve_batch_schedule,
    serialize_config,
)
from tests.training.conftest import FullRecordingCallback, tiny_train_cfg

if TYPE_CHECKING:
    from pathlib import Path


# --- Unit tests: config parsing, validation, and resolution --------------------


def test_parse_batch_schedule_none_and_empty() -> None:
    assert parse_batch_schedule(None, batch_tokens=None) == ()
    assert parse_batch_schedule([], batch_tokens=None) == ()
    assert parse_batch_schedule([], batch_tokens=4096) == ()
    assert TrainConfig(batch_schedule=[]).batch_schedule is None
    assert (
        TrainConfig(tokens_per_step=4096, batch_tokens=4096, batch_schedule=[]).batch_schedule
        is None
    )


def test_parse_batch_schedule_valid_and_normalized() -> None:
    raw = (
        {"tokens": 100_000, "tokens_per_step": 8192},
        {"tokens": 500_000, "tokens_per_step": 16384},
    )
    parsed = parse_batch_schedule(raw, batch_tokens=4096)
    assert parsed == (
        BatchMilestone(tokens=100_000, tokens_per_step=8192),
        BatchMilestone(tokens=500_000, tokens_per_step=16384),
    )
    tc = TrainConfig(tokens_per_step=4096, batch_tokens=4096, batch_schedule=raw)
    assert tc.batch_schedule == [
        {"tokens": 100_000, "tokens_per_step": 8192},
        {"tokens": 500_000, "tokens_per_step": 16384},
    ]


def test_batch_schedule_requires_token_mode() -> None:
    with pytest.raises(ValueError, match="requires token mode"):
        TrainConfig(batch_schedule=[{"tokens": 1000, "tokens_per_step": 4096}])


@pytest.mark.parametrize(
    ("bad", "pattern"),
    [
        ("not-a-list", "must be a list"),
        ({"tokens": 1000, "tokens_per_step": 4096}, "must be a list"),
        ([123], "must be a .* mapping"),
        ([{"tokens": 1000}], "must have exactly keys"),
        ([{"tokens": 1000, "tokens_per_step": 4096, "extra": 1}], "must have exactly keys"),
        ([{"tokens": 0, "tokens_per_step": 4096}], r"\.tokens must be an int > 0"),
        ([{"tokens": -10, "tokens_per_step": 4096}], r"\.tokens must be an int > 0"),
        ([{"tokens": True, "tokens_per_step": 4096}], r"\.tokens must be an int > 0"),
        ([{"tokens": 1000.5, "tokens_per_step": 4096}], r"\.tokens must be an int > 0"),
        ([{"tokens": 1000, "tokens_per_step": 0}], r"\.tokens_per_step must be an int >= 1"),
        ([{"tokens": 1000, "tokens_per_step": True}], r"\.tokens_per_step must be an int >= 1"),
        ([{"tokens": 1000, "tokens_per_step": 6000}], "multiple of train.batch_tokens"),
        (
            [
                {"tokens": 2000, "tokens_per_step": 8192},
                {"tokens": 2000, "tokens_per_step": 16384},
            ],
            "strictly greater",
        ),
        (
            [
                {"tokens": 2000, "tokens_per_step": 8192},
                {"tokens": 1000, "tokens_per_step": 16384},
            ],
            "strictly greater",
        ),
    ],
)
def test_batch_schedule_rejects_invalid_entries(bad: Any, pattern: str) -> None:
    with pytest.raises(ValueError, match=pattern):
        TrainConfig(tokens_per_step=4096, batch_tokens=4096, batch_schedule=bad)


def test_resolve_batch_schedule_validates_world_size_and_selects_active_stage() -> None:
    train = TrainConfig(
        tokens_per_step=4 * 4096,
        batch_tokens=4096,
        batch_schedule=[
            {"tokens": 10_000, "tokens_per_step": 8 * 4096},
            {"tokens": 30_000, "tokens_per_step": 16 * 4096},
        ],
    )
    stages = resolve_batch_schedule(train, world_size=4)
    assert stages == (
        BatchStage(tokens=0, tokens_per_step=4 * 4096, gradient_accumulation_steps=1),
        BatchStage(tokens=10_000, tokens_per_step=8 * 4096, gradient_accumulation_steps=2),
        BatchStage(tokens=30_000, tokens_per_step=16 * 4096, gradient_accumulation_steps=4),
    )

    assert active_batch_stage(stages, 0) == stages[0]
    assert active_batch_stage(stages, 9_999) == stages[0]
    assert active_batch_stage(stages, 10_000) == stages[1]
    assert active_batch_stage(stages, 29_999) == stages[1]
    assert active_batch_stage(stages, 30_000) == stages[2]
    assert active_batch_stage(stages, 999_999) == stages[2]

    # Milestone divisible by batch_tokens (4096) but NOT by batch_tokens * world_size (4 * 4096).
    bad_world = TrainConfig(
        tokens_per_step=4 * 4096,
        batch_tokens=4096,
        batch_schedule=[{"tokens": 10_000, "tokens_per_step": 6 * 4096}],
    )
    with pytest.raises(ValueError, match=r"batch_schedule\[0\].*world size"):
        resolve_batch_schedule(bad_world, world_size=4)


def test_batch_schedule_yaml_cli_and_serialize_roundtrip(tmp_path: Path) -> None:
    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text(
        "data:\n"
        "  pack_sequences: true\n"
        "train:\n"
        "  tokens_per_step: 4096\n"
        "  batch_tokens: 4096\n"
        "  batch_schedule:\n"
        "    - tokens: 10000\n"
        "      tokens_per_step: 8192\n"
        "    - tokens: 25000\n"
        "      tokens_per_step: 16384\n"
    )
    cfg = load_config(["--config", str(yaml_path)])
    assert cfg.train.batch_schedule == [
        {"tokens": 10_000, "tokens_per_step": 8192},
        {"tokens": 25_000, "tokens_per_step": 16384},
    ]

    dumped = tmp_path / "dumped.yaml"
    dumped.write_text(serialize_config(cfg))
    reloaded = load_config(["--config", str(dumped)])
    assert reloaded.train.batch_schedule == cfg.train.batch_schedule

    cli_cfg = load_config(
        [
            "data.pack_sequences=true",
            "train.tokens_per_step=4096",
            "train.batch_tokens=4096",
            "train.batch_schedule=[{tokens: 10000, tokens_per_step: 8192}]",
        ]
    )
    assert cli_cfg.train.batch_schedule == [{"tokens": 10_000, "tokens_per_step": 8192}]


# --- End-to-end CPU tests: runtime ramp, exact batch_fill, checkpoint resume ---


@pytest.mark.slow
def test_batch_schedule_ramps_accumulation_across_milestones(
    training_parquet: Path, tmp_path: Path
) -> None:
    from oplm.training.trainer import Trainer

    cfg = tiny_train_cfg(
        tmp_path,
        training_parquet,
        max_steps=6,
        tokens_per_step=256,
        batch_tokens=256,
        pack_sequences=True,
        log_every=1,
    )
    cfg.train = replace(
        cfg.train,
        batch_schedule=[
            {"tokens": 400, "tokens_per_step": 512},
            {"tokens": 1200, "tokens_per_step": 768},
        ],
    )
    callback = FullRecordingCallback()
    trainer = Trainer(cfg, callbacks=[callback])
    trainer.train()

    logs = [metrics for _, metrics in callback.train_logs]
    assert len(logs) == 6

    # Stage transitions occur right after tokens_seen crosses 400 and 1200.
    reported_tps = [int(m["train/tokens_per_step"]) for m in logs]
    assert reported_tps[0] == 256
    assert 512 in reported_tps
    assert 768 in reported_tps
    assert reported_tps == sorted(reported_tps)

    prev_tokens = 0
    for m in logs:
        tps = int(m["train/tokens_per_step"])
        delta = int(m["train/tokens"]) - prev_tokens
        prev_tokens = int(m["train/tokens"])
        assert 0.5 < delta / tps <= 1.0
        assert m["train/batch_fill"] == pytest.approx(delta / tps)
        assert math.isfinite(m["train/loss"])

    # Base config gradient_accumulation_steps stays unchanged so saved config.yaml reloads.
    assert trainer.cfg.train.gradient_accumulation_steps == 1
    assert trainer.accelerator.gradient_accumulation_steps == 3


@pytest.mark.slow
def test_batch_schedule_exact_batch_fill_across_window_transition(
    training_parquet: Path, tmp_path: Path
) -> None:
    from oplm.training.trainer import Trainer

    # Step 1 runs at 256 tokens (< 256 real tokens, crossing milestone=150),
    # step 2 runs at 512 tokens. With log_every=2, the single window's exact
    # capacity is 256 + 512 = 768, not 2 * 256 or 2 * 512.
    cfg = tiny_train_cfg(
        tmp_path,
        training_parquet,
        max_steps=2,
        tokens_per_step=256,
        batch_tokens=256,
        pack_sequences=True,
        log_every=2,
    )
    cfg.train = replace(
        cfg.train,
        batch_schedule=[{"tokens": 150, "tokens_per_step": 512}],
    )
    callback = FullRecordingCallback()
    trainer = Trainer(cfg, callbacks=[callback])
    trainer.train()

    assert len(callback.train_logs) == 1
    _, metrics = callback.train_logs[0]
    assert int(metrics["train/tokens_per_step"]) == 512
    assert metrics["train/batch_fill"] == pytest.approx(trainer.tokens_seen / (256 + 512))
    assert 0.5 < metrics["train/batch_fill"] <= 1.0


@pytest.mark.slow
def test_batch_schedule_checkpoint_resume_matches_uninterrupted(
    training_parquet: Path, tmp_path: Path
) -> None:
    from oplm.training.trainer import Trainer

    schedule = [{"tokens": 400, "tokens_per_step": 512}]

    full_cfg = tiny_train_cfg(
        tmp_path / "full",
        training_parquet,
        max_steps=5,
        tokens_per_step=256,
        batch_tokens=256,
        pack_sequences=True,
        log_every=1,
        save_every=3,
    )
    full_cfg.train = replace(full_cfg.train, batch_schedule=schedule)
    full_cb = FullRecordingCallback()
    full_trainer = Trainer(full_cfg, callbacks=[full_cb])
    full_trainer.train()

    ckpt3 = tmp_path / "full" / "checkpoint-3"
    assert ckpt3.is_dir()

    resumed_cfg = tiny_train_cfg(
        tmp_path / "resumed",
        training_parquet,
        max_steps=5,
        tokens_per_step=256,
        batch_tokens=256,
        pack_sequences=True,
        log_every=1,
        resume_from=str(ckpt3),
    )
    resumed_cfg.train = replace(resumed_cfg.train, batch_schedule=schedule)
    resumed_cb = FullRecordingCallback()
    resumed_trainer = Trainer(resumed_cfg, callbacks=[resumed_cb])
    # Already synced to the post-milestone stage before step 4 starts.
    assert resumed_trainer.accelerator.gradient_accumulation_steps == 2
    assert resumed_trainer._global_effective_batch_size() == 512
    resumed_trainer.train()

    # Steps 4 and 5 match the uninterrupted run's tokens, samples, batch size, and batch fill.
    assert resumed_trainer.tokens_seen == full_trainer.tokens_seen
    assert [int(m["train/tokens_per_step"]) for _, m in resumed_cb.train_logs] == [512, 512]
    assert [m["train/tokens"] for _, m in resumed_cb.train_logs] == [
        m["train/tokens"] for _, m in full_cb.train_logs[3:]
    ]
    assert [m["train/samples"] for _, m in resumed_cb.train_logs] == [
        m["train/samples"] for _, m in full_cb.train_logs[3:]
    ]
    for (_, rm), (_, fm) in zip(resumed_cb.train_logs, full_cb.train_logs[3:], strict=True):
        assert rm["train/batch_fill"] == pytest.approx(fm["train/batch_fill"])
        assert math.isfinite(rm["train/loss"])

    # Branching from checkpoint-3 into a new batch_schedule activates the right stage immediately.
    branch_cfg = tiny_train_cfg(
        tmp_path / "branched",
        training_parquet,
        max_steps=5,
        tokens_per_step=256,
        batch_tokens=256,
        pack_sequences=True,
        branch_from=str(ckpt3),
    )
    branch_cfg.train = replace(
        branch_cfg.train,
        batch_schedule=[{"tokens": 400, "tokens_per_step": 768}],
    )
    branch_trainer = Trainer(branch_cfg, callbacks=[])
    assert branch_trainer.accelerator.gradient_accumulation_steps == 3
    assert branch_trainer._global_effective_batch_size() == 768
