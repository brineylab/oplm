"""ProteinGym DMS task tests: config parsing plus a slow end-to-end run.

The slow test scores the committed real DMS fixture
(``tests/data/fixtures/variant/A0A2Z5U3Z0_9INFA_Wu_2014.csv``) end-to-end under
both scoring methods and checks the three leaderboard metrics land in range.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from oplm.config import (
    DataConfig,
    EvalDatasetEntry,
    OplmConfig,
    ScheduleSpec,
    TrainConfig,
)
from oplm.eval.tasks.proteingym import ProteinGymEvalTask, ProteinGymTaskConfig
from oplm.model import OplmConfig as OplmModelConfig

if TYPE_CHECKING:
    from collections.abc import Callable

    from oplm.model import OplmForMaskedLM

# The real DMS fixture's wild-type is 565 aa → tokenized length 567; the model
# context must exceed it so the assay is scored, not skipped.
_MAX_SEQ_LEN = 640

_DMS_FIXTURE_DIR = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "variant"


# --- pure config-parse tests (no model / fixtures) -----------------------------


def test_config_defaults() -> None:
    """Defaults: masked_marginals, batch 64, no cap, top 10%."""
    cfg = ProteinGymTaskConfig.from_extra({})
    assert cfg.scoring == "masked_marginals"
    assert cfg.mask_batch_size == 64
    assert cfg.max_assays is None
    assert cfg.top_k_fraction == pytest.approx(0.1)


def test_config_rejects_unknown_scoring() -> None:
    """An unknown scoring method is rejected."""
    with pytest.raises(ValueError, match="scoring"):
        ProteinGymTaskConfig.from_extra({"scoring": "bogus"})


@pytest.mark.parametrize("bad_batch", [0, 99999])
def test_config_mask_batch_size_range(bad_batch: int) -> None:
    """``mask_batch_size`` must lie in ``[1, 1024]``."""
    with pytest.raises(ValueError, match="mask_batch_size"):
        ProteinGymTaskConfig.from_extra({"mask_batch_size": bad_batch})


@pytest.mark.parametrize("bad_fraction", [0.0, 1.5, -0.1])
def test_config_top_k_fraction_range(bad_fraction: float) -> None:
    """``top_k_fraction`` must lie in ``(0, 1]``."""
    with pytest.raises(ValueError, match="top_k_fraction"):
        ProteinGymTaskConfig.from_extra({"top_k_fraction": bad_fraction})


def test_config_negative_max_assays_rejected() -> None:
    """A negative ``max_assays`` is rejected."""
    with pytest.raises(ValueError, match="max_assays"):
        ProteinGymTaskConfig.from_extra({"max_assays": -1})


# --- slow end-to-end test ------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("scoring", ["masked_marginals", "wt_marginals"])
def test_dms_eval_metrics_in_range(
    scoring: str, make_model: Callable[..., OplmForMaskedLM]
) -> None:
    """Both scoring modes produce finite spearman/auroc/top_k_precision in range."""
    from accelerate import Accelerator

    assert _DMS_FIXTURE_DIR.is_dir(), (
        f"DMS fixture dir missing: {_DMS_FIXTURE_DIR} (see fixtures/README.md)"
    )

    cfg = OplmConfig(
        model=OplmModelConfig(max_position_embeddings=_MAX_SEQ_LEN),
        train=TrainConfig(wandb_enabled=False),
        data=DataConfig(num_workers=0, pin_memory=False),
    )
    model = make_model(max_position_embeddings=_MAX_SEQ_LEN)
    entry = EvalDatasetEntry(
        name="dms",
        path=str(_DMS_FIXTURE_DIR),
        type="proteingym",
        schedule=ScheduleSpec("steps", 1),
        extra={"scoring": scoring},
    )
    task = ProteinGymEvalTask(entry, cfg)
    accelerator = Accelerator(cpu=True)

    metrics = task.evaluate(model, accelerator)

    assert math.isfinite(metrics["spearman"]) and -1.0 <= metrics["spearman"] <= 1.0
    assert math.isfinite(metrics["auroc"]) and 0.0 <= metrics["auroc"] <= 1.0
    assert math.isfinite(metrics["top_k_precision"]) and 0.0 <= metrics["top_k_precision"] <= 1.0

    # Guard against a silent fallback: the real fixture must actually be scored
    # and yield all defined metrics (it has DMS_score, DMS_score_bin, and single-only rows).
    assert task._assays is not None and len(task._assays) == 1
    result = task._score_assay(task._assays[0], model, accelerator.device)
    assert result is not None
    assert set(result) == {"spearman", "spearman_single", "auroc", "top_k_precision"}
    assert "spearman_multi" not in metrics


def test_proteingym_single_multi_stratification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact spearman_single / spearman_multi on mixed assays and omission when absent."""
    import csv

    import numpy as np
    from accelerate import Accelerator

    import oplm.eval.tasks.proteingym as pg_mod
    from oplm.eval.metrics.ranking import spearman_corr

    wt = "ACDEFGHIKLMNPQRSTVWY"
    cfg = OplmConfig(
        model=OplmModelConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4),
        train=TrainConfig(wandb_enabled=False),
        data=DataConfig(num_workers=0, pin_memory=False),
    )
    accelerator = Accelerator(cpu=True)

    # 1. Mixed assay: 3 single mutants (perfect +1 rank) + 3 multi mutants (perfect -1 rank)
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    mixed_rows = [
        ("A1G", 0.1, 0),
        ("C2S", 0.5, 1),
        ("D3E", 0.9, 1),
        ("A1G:C2S", 0.9, 1),
        ("C2S:D3E", 0.4, 0),
        ("A1G:D3E", -0.2, 0),
    ]
    with (mixed_dir / "mixed_assay.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mutant", "DMS_score", "DMS_score_bin", "wildtype"])
        for mut, score, bscore in mixed_rows:
            writer.writerow([mut, score, bscore, wt])

    fake_llrs = np.array([1.0, 2.0, 3.0, -3.0, -2.0, -1.0], dtype=np.float64)
    dms_scores = np.array([r[1] for r in mixed_rows], dtype=np.float64)

    class _DummyModel:
        config = cfg.model

    with monkeypatch.context() as mp:
        mp.setattr(pg_mod, "compute_variant_llrs", lambda *args, **kwargs: fake_llrs)
        entry = EvalDatasetEntry(
            name="dms_mixed",
            path=str(mixed_dir),
            type="proteingym",
            schedule=ScheduleSpec("steps", 1),
        )
        metrics = ProteinGymEvalTask(entry, cfg).evaluate(_DummyModel(), accelerator)  # type: ignore[arg-type]

    assert metrics["spearman_single"] == pytest.approx(1.0, abs=1e-7)
    assert metrics["spearman_multi"] == pytest.approx(-1.0, abs=1e-7)
    assert metrics["spearman"] == pytest.approx(spearman_corr(fake_llrs, dms_scores), abs=1e-7)
    assert "auroc" in metrics and "top_k_precision" in metrics

    # 2. Single-mutant-only directory omits spearman_multi cleanly (never logs misleading 0.0)
    single_dir = tmp_path / "single_only"
    single_dir.mkdir()
    with (single_dir / "single_assay.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mutant", "DMS_score", "DMS_score_bin", "wildtype"])
        for mut, score, bscore in mixed_rows[:3]:
            writer.writerow([mut, score, bscore, wt])

    with monkeypatch.context() as mp:
        mp.setattr(pg_mod, "compute_variant_llrs", lambda *args, **kwargs: fake_llrs[:3])
        entry_s = EvalDatasetEntry(
            name="dms_single",
            path=str(single_dir),
            type="proteingym",
            schedule=ScheduleSpec("steps", 1),
        )
        metrics_s = ProteinGymEvalTask(entry_s, cfg).evaluate(_DummyModel(), accelerator)  # type: ignore[arg-type]

    assert metrics_s["spearman_single"] == pytest.approx(1.0, abs=1e-7)
    assert metrics_s["spearman"] == pytest.approx(1.0, abs=1e-7)
    assert "spearman_multi" not in metrics_s

    # 3. Assay with only multi-mutants omits spearman_single cleanly
    multi_dir = tmp_path / "multi_only"
    multi_dir.mkdir()
    with (multi_dir / "multi_assay.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mutant", "DMS_score", "DMS_score_bin", "wildtype"])
        for mut, score, bscore in mixed_rows[3:]:
            writer.writerow([mut, score, bscore, wt])

    with monkeypatch.context() as mp:
        mp.setattr(pg_mod, "compute_variant_llrs", lambda *args, **kwargs: fake_llrs[3:])
        entry_m = EvalDatasetEntry(
            name="dms_multi",
            path=str(multi_dir),
            type="proteingym",
            schedule=ScheduleSpec("steps", 1),
        )
        metrics_m = ProteinGymEvalTask(entry_m, cfg).evaluate(_DummyModel(), accelerator)  # type: ignore[arg-type]

    assert metrics_m["spearman_multi"] == pytest.approx(-1.0, abs=1e-7)
    assert "spearman_single" not in metrics_m
