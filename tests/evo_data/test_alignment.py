"""Tests for tools.evo_data.alignment."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tools.evo_data.alignment import (
    LG_ALPHABET,
    LG_PI,
    LG_Q,
    AlignmentResult,
    _blocks_to_cigar,
    _decode_parasail_cigar,
    align_pair,
    compute_lg_distance,
    lg_transition_matrix,
)
from tools.evo_data.schemas import apply_cigar, flip_cigar


def _rle(ops: str) -> str:
    """Run-length encode a per-column CIGAR operation string."""
    if not ops:
        raise ValueError("ops must not be empty")
    parts: list[str] = []
    cur = ops[0]
    count = 1
    for ch in ops[1:]:
        if ch == cur:
            count += 1
        else:
            parts.append(f"{count}{cur}")
            cur = ch
            count = 1
    parts.append(f"{count}{cur}")
    return "".join(parts)


def test_lg_matrix_detailed_balance_and_unit_rate() -> None:
    assert len(LG_ALPHABET) == 20
    assert LG_PI.shape == (20,)
    assert LG_Q.shape == (20, 20)
    assert np.all(LG_PI > 0.0)
    assert np.isclose(LG_PI.sum(), 1.0, atol=1e-6)
    assert np.allclose(LG_Q.sum(axis=1), 0.0, atol=1e-12)
    assert np.isclose(-np.sum(LG_PI * np.diag(LG_Q)), 1.0, atol=1e-12)

    # Detailed balance: pi_i Q_ij == pi_j Q_ji
    flux = LG_PI[:, None] * LG_Q
    assert np.allclose(flux, flux.T, atol=1e-10)

    p_half = lg_transition_matrix(0.5)
    assert p_half.shape == (20, 20)
    assert np.all(p_half > 0.0)
    assert np.allclose(p_half.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(LG_PI @ p_half, LG_PI, atol=1e-12)

    # Chapman-Kolmogorov semigroup property: P(0.3) @ P(0.7) == P(1.0)
    assert np.allclose(
        lg_transition_matrix(0.3) @ lg_transition_matrix(0.7),
        lg_transition_matrix(1.0),
        atol=1e-12,
    )

    # Zero branch length clamps >= 1e-300 while staying identity-like and row-stochastic
    p_zero = lg_transition_matrix(0.0)
    assert np.all(p_zero >= 1e-300)
    assert np.allclose(p_zero, np.eye(20), atol=1e-12)
    assert np.allclose(p_zero.sum(axis=1), 1.0, atol=1e-12)

    with pytest.raises(ValueError):
        lg_transition_matrix(-0.1)
    with pytest.raises(ValueError):
        lg_transition_matrix(math.nan)


def test_lg_mle_recovers_simulated_branch_lengths_and_symmetry() -> None:
    rng = np.random.default_rng(0)
    for true_t in (0.05, 0.25, 0.80, 1.80):
        idx_a = rng.choice(20, size=2000, p=LG_PI)
        p_mat = lg_transition_matrix(true_t)
        idx_b = np.array([rng.choice(20, p=p_mat[i]) for i in idx_a])
        seq_a = "".join(LG_ALPHABET[i] for i in idx_a)
        seq_b = "".join(LG_ALPHABET[i] for i in idx_b)
        cigar = _rle("".join("=" if a == b else "X" for a, b in zip(seq_a, seq_b, strict=True)))
        t_ab = compute_lg_distance(seq_a, seq_b, cigar)
        t_ba = compute_lg_distance(seq_b, seq_a, cigar)
        assert t_ab == pytest.approx(t_ba, abs=1e-6)
        assert abs(t_ab - true_t) / true_t < 0.08


def test_lg_mle_symmetry_with_asymmetric_indels() -> None:
    seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAK"
    seq_b = seq_a[:15] + "GGGG" + seq_a[15:40] + seq_a[43:55] + "WW" + seq_a[57:]
    res_ab = align_pair(seq_a, seq_b, backend="biopython")
    t_ab = compute_lg_distance(seq_a, seq_b, res_ab.cigar)
    t_ba = compute_lg_distance(seq_b, seq_a, flip_cigar(res_ab.cigar))
    assert t_ab == pytest.approx(t_ba, abs=1e-12)


def test_lg_mle_edge_cases_no_nan_or_inf() -> None:
    seq = "ACDEFGHIKLMNPQRSTVWY" * 10
    # Identical (0 subs) -> hits t_min cleanly without NaN
    t0 = compute_lg_distance(seq, seq, f"{len(seq)}=")
    assert math.isfinite(t0) and t0 == pytest.approx(0.005, abs=1e-4)

    # Indel-only pair (0 subs, 2 insertions) -> finite t_min
    t_indel = compute_lg_distance(seq, seq[:50] + "GG" + seq[50:], "50=2I150=")
    assert math.isfinite(t_indel) and t_indel < 0.01

    # Highly saturated random pair -> finite <= t_max
    rng = np.random.default_rng(1)
    rand_b = "".join(LG_ALPHABET[i] for i in rng.integers(0, 20, size=len(seq)))
    sat_cigar = _rle("".join("=" if a == b else "X" for a, b in zip(seq, rand_b, strict=True)))
    t_sat = compute_lg_distance(seq, rand_b, sat_cigar)
    assert math.isfinite(t_sat) and 2.0 < t_sat <= 3.0

    # Zero aligned non-gap columns -> ValueError
    with pytest.raises(ValueError):
        compute_lg_distance("AAAA", "CCCC", "4D4I")
    with pytest.raises(ValueError):
        compute_lg_distance("XXXXX", "YYYYY", "5X")

    # Invalid bounds or malformed CIGAR -> ValueError
    with pytest.raises(ValueError):
        compute_lg_distance(seq, seq, f"{len(seq)}=", t_min=1.0, t_max=0.5)
    with pytest.raises(ValueError):
        compute_lg_distance(seq, seq, f"{len(seq)}=", t_min=-0.1, t_max=1.0)
    with pytest.raises(ValueError):
        compute_lg_distance("ACDE", "ACDE", "3=")


def test_lg_mle_matches_fine_grid_optimum() -> None:
    rng = np.random.default_rng(7)
    idx_a = rng.choice(20, size=600, p=LG_PI)
    p_true = lg_transition_matrix(0.42)
    idx_b = np.array([rng.choice(20, p=p_true[i]) for i in idx_a])
    seq_a = "".join(LG_ALPHABET[i] for i in idx_a)
    seq_b = "".join(LG_ALPHABET[i] for i in idx_b)
    cigar = _rle("".join("=" if a == b else "X" for a, b in zip(seq_a, seq_b, strict=True)))

    t_mle = compute_lg_distance(seq_a, seq_b, cigar)

    counts = np.zeros((20, 20), dtype=np.float64)
    for ia, ib in zip(idx_a, idx_b, strict=True):
        counts[ia, ib] += 1.0
    sym_counts = 0.5 * (counts + counts.T)
    grid = np.linspace(0.005, 3.0, 3000)
    ll_grid = np.array(
        [float(np.sum(sym_counts * np.log(lg_transition_matrix(float(t))))) for t in grid]
    )
    t_grid = float(grid[int(np.argmax(ll_grid))])
    assert t_mle == pytest.approx(t_grid, abs=2e-3)
    ll_mle = float(np.sum(sym_counts * np.log(lg_transition_matrix(t_mle))))
    assert ll_mle >= float(np.max(ll_grid)) - 1e-8


def test_align_pair_roundtrip_and_order_symmetry() -> None:
    seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE"
    # Mutate 1 site + insert 3 residues + delete 2 residues
    seq_b = seq_a[:20] + "GGS" + seq_a[20:45] + seq_a[47:60] + "W" + seq_a[61:]
    res_ab = align_pair(seq_a, seq_b, backend="biopython")
    res_ba = align_pair(seq_b, seq_a, backend="biopython")
    assert isinstance(res_ab, AlignmentResult)
    stats = apply_cigar(seq_a, res_ab.cigar, seq_b)
    assert stats == res_ab.stats
    assert res_ab.score == pytest.approx(res_ba.score)
    assert res_ba.cigar == flip_cigar(res_ab.cigar)
    assert apply_cigar(seq_b, res_ba.cigar, seq_a) == res_ba.stats
    assert res_ab.stats.n_ins == 3 and res_ab.stats.n_del == 2 and res_ab.stats.n_sub == 1
    assert res_ab.stats.cov_a == pytest.approx(1.0) and res_ab.stats.cov_b == pytest.approx(1.0)


def test_align_pair_tied_homopolymer_order_symmetry() -> None:
    seq_a = "MKTAYAAAAAFVKSH"
    seq_b = "MKTAYAAAAAAFVKSH"
    res_ab = align_pair(seq_a, seq_b, backend="biopython")
    res_ba = align_pair(seq_b, seq_a, backend="biopython")
    assert res_ab.score == pytest.approx(res_ba.score)
    assert res_ba.cigar == flip_cigar(res_ab.cigar)
    assert apply_cigar(seq_a, res_ab.cigar, seq_b) == res_ab.stats
    assert apply_cigar(seq_b, res_ba.cigar, seq_a) == res_ba.stats


def test_align_pair_gap_scoring_1aa_3aa_and_terminal() -> None:
    # Exact BLOSUM62 + affine gap penalties: length-k gap scores -(11 + (k - 1) * 1).
    base_no_e = align_pair("ACDFGHIK", "ACDFGHIK", backend="biopython")
    gap_1aa = align_pair("ACDEFGHIK", "ACDFGHIK", backend="biopython")
    assert gap_1aa.cigar == "3=1D5="
    assert gap_1aa.score == pytest.approx(base_no_e.score - 11.0)

    base_3aa = align_pair("ACDHIK", "ACDHIK", backend="biopython")
    gap_3aa = align_pair("ACDEFGHIK", "ACDHIK", backend="biopython")
    assert gap_3aa.cigar == "3=3D3="
    assert gap_3aa.score == pytest.approx(base_3aa.score - 13.0)

    # Terminal gap uses the exact same affine gap open/extend penalty (global NW).
    base_core = align_pair("ACDEFGH", "ACDEFGH", backend="biopython")
    term_2aa = align_pair("MMACDEFGH", "ACDEFGH", backend="biopython")
    assert term_2aa.cigar == "2D7="
    assert term_2aa.score == pytest.approx(base_core.score - 12.0)


def test_align_pair_validation_errors() -> None:
    with pytest.raises(ValueError):
        align_pair("", "ACDE")
    with pytest.raises(ValueError):
        align_pair("ACDE", "")
    with pytest.raises(ValueError):
        align_pair("ACDE", "ACDE", backend="invalid")


def test_decode_parasail_cigar_direction_and_m_expansion() -> None:
    # In SAM/parasail nw_trace(s1=seq_a, s2=seq_b):
    #   SAM 'I' consumes seq_a (s1) -> edit 'D'
    #   SAM 'D' consumes seq_b (s2) -> edit 'I'
    seq_a = "MMACYDEP"
    seq_b = "ACWDEKTT"

    decoded_ext = _decode_parasail_cigar(b"2I2=1X2=1X2D", seq_a, seq_b)
    assert decoded_ext == "2D2=1X2=1X2I"
    stats_ext = apply_cigar(seq_a, decoded_ext, seq_b)
    assert (stats_ext.n_match, stats_ext.n_sub, stats_ext.n_ins, stats_ext.n_del) == (4, 2, 2, 2)

    # SAM 'M' op should be expanded cleanly into '=' and 'X' runs.
    decoded_m = _decode_parasail_cigar("2I6M2D", seq_a, seq_b)
    assert decoded_m == "2D2=1X2=1X2I"

    for bad in ("", "4S4=", "2I5=2D", "2I6M3D"):
        with pytest.raises(ValueError):
            _decode_parasail_cigar(bad, seq_a, seq_b)


def test_align_pair_parasail_backend_and_saturation_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, str, int, int]] = []
    sentinel_blosum = object()

    def fake_16(s1: str, s2: str, open_pen: int, ext_pen: int, matrix: object) -> object:
        assert matrix is sentinel_blosum
        calls.append(("16", s1, s2, open_pen, ext_pen))
        if s1.startswith("SAT"):
            return SimpleNamespace(saturated=True, score=0, cigar=SimpleNamespace(decode=b""))
        # Canonical order is s1="ACDEFGHIK", s2="ACDFGHIK" -> SAM 'I' consumes s1 ('E')
        return SimpleNamespace(
            saturated=False,
            score=37,
            cigar=SimpleNamespace(decode=b"3=1I5="),
        )

    def fake_32(s1: str, s2: str, open_pen: int, ext_pen: int, matrix: object) -> object:
        assert matrix is sentinel_blosum
        calls.append(("32", s1, s2, open_pen, ext_pen))
        return SimpleNamespace(
            saturated=False,
            score=40000,
            cigar=SimpleNamespace(decode=b"3=3I4="),
        )

    fake_parasail = SimpleNamespace(
        blosum62=sentinel_blosum,
        nw_trace_striped_16=fake_16,
        nw_trace_striped_32=fake_32,
    )
    monkeypatch.setitem(sys.modules, "parasail", fake_parasail)

    # 1-aa gap parity with biopython + SAM I -> edit D direction
    res_para = align_pair("ACDEFGHIK", "ACDFGHIK", backend="parasail")
    res_bio = align_pair("ACDEFGHIK", "ACDFGHIK", backend="biopython")
    assert res_para.cigar == res_bio.cigar == "3=1D5="
    assert res_para.score == pytest.approx(res_bio.score)
    assert calls[-1] == ("16", "ACDEFGHIK", "ACDFGHIK", 11, 1)

    # Reversed order canonicalizes to ("ACDEFGHIK", "ACDFGHIK") then flips edit CIGAR
    res_para_rev = align_pair("ACDFGHIK", "ACDEFGHIK", backend="parasail")
    assert res_para_rev.cigar == "3=1I5="
    assert res_para_rev.score == pytest.approx(res_bio.score)

    # Saturation fallback to nw_trace_striped_32
    res_sat = align_pair("SATDEFGHIK", "SATGHIK", backend="parasail")
    assert [c[0] for c in calls[-2:]] == ["16", "32"]
    assert res_sat.cigar == "3=3D4="
    assert res_sat.score == 40000.0
    assert apply_cigar("SATDEFGHIK", res_sat.cigar, "SATGHIK") == res_sat.stats

    # Auto mode picks up parasail when available
    res_auto = align_pair("ACDEFGHIK", "ACDFGHIK", backend="auto")
    assert res_auto.cigar == "3=1D5="

    # Double saturation raises RuntimeError
    def always_sat(s1: str, s2: str, open_pen: int, ext_pen: int, matrix: object) -> object:
        return SimpleNamespace(saturated=True, score=0, cigar=SimpleNamespace(decode=b""))

    monkeypatch.setattr(fake_parasail, "nw_trace_striped_32", always_sat)
    with pytest.raises(RuntimeError):
        align_pair("SATDEFGHIK", "SATGHIK", backend="parasail")


def test_align_pair_auto_fallback_and_blocks_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "parasail", None)
    res_auto = align_pair("ACDEFGHIK", "ACDHIK", backend="auto")
    assert res_auto.cigar == "3=3D3="
    assert res_auto.score == pytest.approx(23.0)

    with pytest.raises(ModuleNotFoundError):
        align_pair("ACDEFGHIK", "ACDHIK", backend="parasail")

    assert _blocks_to_cigar("AAAA", "CCC", [], []) == "4D3I"
    res_dissim = align_pair("WWWW", "CCCC", backend="biopython")
    assert apply_cigar("WWWW", res_dissim.cigar, "CCCC") == res_dissim.stats


def test_alignment_import_and_parasail_without_biopython(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script = (
        "import sys\n"
        "from types import SimpleNamespace\n"
        "sys.modules['Bio'] = None\n"
        "sys.modules['Bio.Align'] = None\n"
        "from tools.evo_data.alignment import align_pair\n"
        "fake_parasail = SimpleNamespace(\n"
        "    blosum62=object(),\n"
        "    nw_trace_striped_16=lambda s1, s2, o, e, m: SimpleNamespace(\n"
        "        saturated=False, score=37, cigar=SimpleNamespace(decode=b'3=1I5=')\n"
        "    ),\n"
        "    nw_trace_striped_32=lambda s1, s2, o, e, m: None,\n"
        ")\n"
        "sys.modules['parasail'] = fake_parasail\n"
        "res = align_pair('ACDEFGHIK', 'ACDFGHIK', backend='parasail')\n"
        "assert res.cigar == '3=1D5='\n"
        "assert res.score == 37.0\n"
        "try:\n"
        "    align_pair('ACDEFGHIK', 'ACDFGHIK', backend='biopython')\n"
        "except ModuleNotFoundError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Expected ModuleNotFoundError when Bio is absent')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
