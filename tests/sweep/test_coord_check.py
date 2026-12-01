"""Tests for the μP coord-check CLI (``oplm.sweep.coord_check``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow.parquet as pq
import pytest
import typer
from typer.testing import CliRunner

from oplm.sweep.cli import app
from oplm.sweep.common import Scaling, parse_depths
from oplm.sweep.coord_check import (
    _DEFAULT_SEQUENCES,
    _build_cfg_fn,
    _load_sequences,
    _resolve_train_cfg,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_load_sequences_builtin_when_no_data() -> None:
    """With no ``--data``, the built-in sequences are used (capped at ``n_seqs``)."""
    assert _load_sequences(None, 3) == _DEFAULT_SEQUENCES[:3]


def test_load_sequences_single_file(training_parquet: Path) -> None:
    """A single ``.parquet`` file yields ``n_seqs`` real sequences."""
    seqs = _load_sequences(training_parquet, 5)
    assert len(seqs) == 5
    assert all(isinstance(s, str) and s for s in seqs)


def test_load_sequences_shard_directory(training_parquet: Path, tmp_path: Path) -> None:
    """A directory of shards is discovered and read across shards up to ``n_seqs``."""
    table = pq.read_table(training_parquet, columns=["sequence"])
    half = table.num_rows // 2
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    # Two shards, each smaller than the request, so reading must cross shard files.
    pq.write_table(table.slice(0, half), shard_dir / "shard_00.parquet")
    pq.write_table(table.slice(half), shard_dir / "shard_01.parquet")

    n_seqs = half + 2  # forces a read past the first shard
    seqs = _load_sequences(shard_dir, n_seqs)
    assert len(seqs) == n_seqs
    assert all(isinstance(s, str) and s for s in seqs)


def test_parse_depths_validates_positive_ints() -> None:
    assert parse_depths("16,24,40,80") == [16, 24, 40, 80]
    with pytest.raises(typer.BadParameter):
        parse_depths("")
    with pytest.raises(typer.BadParameter):
        parse_depths("0,4")
    with pytest.raises(typer.BadParameter):
        parse_depths("abc")


def test_coord_check_resolves_production_model_features(tmp_path: Path) -> None:
    config = tmp_path / "base.yaml"
    config.write_text(
        """
model:
  norm_strategy: sandwich
  canon_enabled: true
  canon_positions: [A, B, C, D]
  residual_gate: channel
  value_residual: learnable
  mup_output_mult: 0.5
""".lstrip()
    )
    build = _build_cfg_fn(
        config=config,
        depth=24,
        mup=True,
        scaling=Scaling.preset_ray,
        base_width=768,
        output_mult=None,
    )

    cfg = build(1280)

    assert cfg.hidden_size == 1280
    assert cfg.num_hidden_layers == 40
    assert cfg.num_attention_heads == 20
    assert cfg.head_dim == 64
    assert cfg.norm_strategy == "sandwich"
    assert cfg.canon_positions == ["A", "B", "C", "D"]
    assert cfg.residual_gate == "channel"
    assert cfg.value_residual == "learnable"
    assert cfg.mup_base_width == 768
    assert cfg.mup_output_mult == pytest.approx(0.5)


def test_coord_check_preserves_train_config_and_allows_overrides(tmp_path: Path) -> None:
    """``--config``'s ``train.*`` knobs are preserved rather than silently replaced by defaults."""
    config = tmp_path / "esmc_like.yaml"
    config.write_text(
        """
train:
  optimizer: adamw
  lr: 0.0008
  adamw_lr_mult: 1.0
  mup_depth_lr_exponent: 0.5
  mup_depth_reference_layers: 24
""".lstrip()
    )

    resolved = _resolve_train_cfg(
        config=config,
        optimizer=None,
        lr=None,
        depth_lr_exponent=None,
    )
    assert resolved.optimizer == "adamw"
    assert resolved.lr == pytest.approx(0.0008)
    assert resolved.adamw_lr_mult == pytest.approx(1.0)
    assert resolved.mup_depth_lr_exponent == pytest.approx(0.5)
    assert resolved.mup_depth_reference_layers == 24

    overridden = _resolve_train_cfg(
        config=config,
        optimizer=None,
        lr=0.002,
        depth_lr_exponent=0.0,
    )
    assert overridden.lr == pytest.approx(0.002)
    assert overridden.mup_depth_lr_exponent == pytest.approx(0.0)


def test_coord_check_cli_depth_mode_writes_csv_and_plot(tmp_path: Path) -> None:
    """CLI ``--scaling depth`` sweeps ``--depths`` at fixed width and writes CSV + PNG."""
    config = tmp_path / "cfg.yaml"
    config.write_text("train:\n  mup_depth_reference_layers: 2\n")
    out_dir = tmp_path / "out"

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "coord-check",
            "--config",
            str(config),
            "--scaling",
            "depth",
            "--widths",
            "128",
            "--depths",
            "2,4",
            "--steps",
            "2",
            "--n-seqs",
            "2",
            "--max-length",
            "32",
            "--base-width",
            "128",
            "--depth-lr-exponent",
            "0.5",
            "--device",
            "cpu",
            "--out",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    csvs = list(out_dir.glob("*.csv"))
    pngs = list(out_dir.glob("*.png"))
    assert len(csvs) == 1
    assert len(pngs) == 1
    header = csvs[0].read_text().splitlines()[0]
    assert header == "width,depth,module,step,rms,delta_rms,update_rms"
