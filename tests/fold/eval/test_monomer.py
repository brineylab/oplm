"""score_result / score_target / summarize / CSV round trip / paired comparison."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

from oplm.fold.eval import monomer
from oplm.fold.eval.monomer import (
    METRICS,
    SamplingSettings,
    TargetScore,
    compare_scores,
    read_scores,
    score_result,
    score_target,
    summarize,
    write_scores,
)
from oplm.fold.eval.targets import load_targets

if TYPE_CHECKING:
    import numpy as np
from tests.fold.helpers import tiny_folder

if TYPE_CHECKING:
    from pathlib import Path


def _result(coords: np.ndarray, names: list[str], n_res: int) -> SimpleNamespace:
    return SimpleNamespace(
        coords=torch.tensor(coords), atom_names=names, plddt=torch.full((n_res,), 0.8), ptm=0.6
    )


def _row(key: str, tm: float, status: str = "ok", has_clash: float = 0.0) -> TargetScore:
    return TargetScore(
        target_set="cameo",
        entry_id=key,
        chain_id="A",
        length=50,
        resolved_residues=50,
        status=status,
        tm_score=tm,
        lddt_ca=tm,
        lddt=tm,
        plddt=0.5,
        ptm=0.5,
        has_clash=has_clash,
    )


def test_score_result_of_the_reference_itself_is_perfect(fixture_eval_cameo: Path) -> None:
    (t,), _ = load_targets(fixture_eval_cameo)
    scores = score_result(t, _result(t.coords, t.atom_names, len(t.sequence)))
    assert scores["tm_score"] == pytest.approx(1.0) and scores["lddt"] == pytest.approx(1.0)
    assert scores["lddt_ca"] == pytest.approx(1.0)
    assert scores["plddt"] == pytest.approx(0.8) and scores["ptm"] == pytest.approx(0.6)


def test_score_result_ignores_unresolved_reference_atoms(fixture_eval_valid: Path) -> None:
    (t,), _ = load_targets(fixture_eval_valid)  # 2ds7: 40 of 51 CA resolved
    pred = t.coords.copy()
    pred[~t.resolved] = 999.0
    scores = score_result(t, _result(pred, t.atom_names, len(t.sequence)))
    assert scores["tm_score"] == pytest.approx(1.0) and scores["lddt"] == pytest.approx(1.0)


def test_score_result_rejects_mismatched_coords_shape(fixture_eval_cameo: Path) -> None:
    (t,), _ = load_targets(fixture_eval_cameo)
    with pytest.raises(ValueError, match="shape"):
        score_result(t, _result(t.coords[:-1], t.atom_names[:-1], len(t.sequence)))


def test_score_result_does_not_check_atom_name_strings(fixture_eval_cameo: Path) -> None:
    (t,), _ = load_targets(fixture_eval_cameo)
    names = list(t.atom_names)
    names[1] = "CB"
    scores = score_result(t, _result(t.coords, names, len(t.sequence)))
    assert scores["tm_score"] == pytest.approx(1.0)


def test_score_result_resolves_c2_symmetric_side_chains(fixture_eval_cameo: Path) -> None:
    from oplm.fold.data.ccd import PROTEIN_1TO3, SYMMETRIC_SWAP_PAIRS
    from oplm.fold.diffusion import random_rotations
    from oplm.fold.eval.metrics import lddt as raw_lddt

    (t,), _ = load_targets(fixture_eval_cameo)  # 1crn: contains R, D, E, F, Y
    flipped = t.coords.copy()
    seen: set[str] = set()
    for res_idx, letter in enumerate(t.sequence):
        code = PROTEIN_1TO3[letter]
        if code not in SYMMETRIC_SWAP_PAIRS:
            continue
        seen.add(code)
        start = int((t.residue_index == res_idx).nonzero()[0][0])
        for i_slot, j_slot in SYMMETRIC_SWAP_PAIRS[code]:
            ai, aj = start + i_slot, start + j_slot
            flipped[ai], flipped[aj] = flipped[aj].copy(), flipped[ai].copy()
    assert seen == set(SYMMETRIC_SWAP_PAIRS)

    rot = random_rotations(
        1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=torch.Generator().manual_seed(3),
    )[0].numpy()
    pred = flipped @ rot + 5.0
    assert raw_lddt(pred, t.coords, t.resolved, residue_index=t.residue_index) < 0.99
    scores = score_result(t, _result(pred, t.atom_names, len(t.sequence)))
    assert scores["lddt"] == pytest.approx(1.0, abs=1e-5)
    assert scores["lddt_ca"] == pytest.approx(1.0, abs=1e-5)
    assert scores["tm_score"] == pytest.approx(1.0, abs=1e-5)


def test_score_target_folds_and_scores_with_a_tiny_model(fixture_eval_cameo: Path) -> None:
    (t,), _ = load_targets(fixture_eval_cameo)
    row = score_target(tiny_folder(), t, SamplingSettings(seed=0))
    assert row.status == "ok", row.error
    assert (row.entry_id, row.chain_id, row.length, row.resolved_residues) == ("1crn", "A", 46, 46)
    for name in METRICS:
        assert 0.0 <= getattr(row, name) <= 1.0, name
    assert row.seconds > 0


def test_score_target_records_failures(
    fixture_eval_cameo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (t,), _ = load_targets(fixture_eval_cameo)

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(monomer, "fold", boom)
    row = score_target(tiny_folder(), t, SamplingSettings())
    assert row.status == "failed" and row.error == "RuntimeError: boom"
    assert all(math.isnan(getattr(row, name)) for name in METRICS)


def test_summarize_averages_ok_rows_and_counts_failures() -> None:
    summary = summarize(
        [
            _row("a", 0.4, has_clash=1.0),
            _row("b", 0.6, has_clash=0.0),
            _row("c", math.nan, status="failed", has_clash=1.0),
        ]
    )
    assert summary["tm_score"] == pytest.approx(0.5)
    assert summary["clash_rate"] == pytest.approx(0.5)
    assert summary["targets"] == 2.0 and summary["failed"] == 1.0
    empty = summarize([])
    assert math.isnan(empty["tm_score"]) and math.isnan(empty["clash_rate"])
    assert empty["targets"] == 0.0


def test_score_table_round_trip(tmp_path: Path) -> None:
    rows = [_row("a", 0.4, has_clash=1.0), _row("b", math.nan, status="failed")]
    rows[1].error = "RuntimeError: boom, with a comma"
    write_scores(tmp_path / "targets.csv", rows)
    back = read_scores(tmp_path / "targets.csv")
    assert back[0] == rows[0]
    assert back[0].has_clash == 1.0
    assert back[1].error == rows[1].error and math.isnan(back[1].tm_score)

    # Legacy CSV without has_clash column still loads with default 0.0.
    legacy = tmp_path / "legacy.csv"
    legacy.write_text(
        "target_set,entry_id,chain_id,length,resolved_residues,status,error,seconds,"
        "tm_score,lddt_ca,lddt,plddt,ptm\n"
        "cameo,old,A,50,50,ok,,0.1,0.5,0.5,0.5,0.5,0.5\n"
    )
    legacy_back = read_scores(legacy)
    assert legacy_back[0].has_clash == 0.0


def test_compare_scores_is_paired_and_reproducible() -> None:
    a = [_row(k, v) for k, v in [("a", 0.40), ("b", 0.50), ("c", 0.60), ("x", 0.9)]]
    b = [_row(k, v) for k, v in [("a", 0.50), ("b", 0.62), ("c", 0.68), ("y", 0.1)]]
    b.append(_row("d", math.nan, status="failed"))
    out = compare_scores(a, b, samples=2000, seed=0)
    assert out["n"] == 3.0
    assert out["mean_diff"] == pytest.approx(0.1) and out["b_better_fraction"] == 1.0
    assert out["ci_low"] <= 0.1 <= out["ci_high"] and out["ci_low"] > 0.0
    assert compare_scores(a, b, samples=2000, seed=0) == out
    with pytest.raises(ValueError, match="metric"):
        compare_scores(a, b, metric="rmsd")
    with pytest.raises(ValueError, match="no target"):
        compare_scores(a[:1], b[1:2])
