"""Symmetric global pairwise alignment and closed-form LG MLE evolutionary distance."""

from __future__ import annotations

import importlib
import importlib.util
import math
import re
import sys
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from tools.evo_data.schemas import CigarStats, apply_cigar, flip_cigar

if TYPE_CHECKING:
    from collections.abc import Callable

    from Bio.Align import PairwiseAligner

LG_ALPHABET: str = "ARNDCQEGHILKMFPSTWYV"
_AA_TO_IDX: dict[str, int] = {aa: idx for idx, aa in enumerate(LG_ALPHABET)}

# Le & Gascuel (2008), Mol. Biol. Evol. 25(7):1307-1320 (PAML lg.dat).
# Lower-triangular exchangeabilities S_ij (i > j) in ARNDCQEGHILKMFPSTWYV order.
_LG_LOWER_TRIANGLE: tuple[float, ...] = (
    # R
    0.425093,
    # N
    0.276818,
    0.751878,
    # D
    0.395144,
    0.123954,
    5.076149,
    # C
    2.489084,
    0.534551,
    0.528768,
    0.062556,
    # Q
    0.969894,
    2.807908,
    1.695752,
    0.523386,
    0.084808,
    # E
    1.038545,
    0.363970,
    0.541712,
    5.243870,
    0.003499,
    4.128591,
    # G
    2.066040,
    0.390192,
    1.437645,
    0.844926,
    0.569265,
    0.267959,
    0.348847,
    # H
    0.358858,
    2.426601,
    4.509238,
    0.927114,
    0.640543,
    4.813505,
    0.423881,
    0.311484,
    # I
    0.149830,
    0.126991,
    0.191503,
    0.010690,
    0.320627,
    0.072854,
    0.044265,
    0.008705,
    0.108882,
    # L
    0.395337,
    0.301848,
    0.068427,
    0.015076,
    0.594007,
    0.582457,
    0.069673,
    0.044261,
    0.366317,
    4.145067,
    # K
    0.536518,
    6.326067,
    2.145078,
    0.282959,
    0.013266,
    3.234294,
    1.807177,
    0.296636,
    0.697264,
    0.159069,
    0.137500,
    # M
    1.124035,
    0.484133,
    0.371004,
    0.025548,
    0.893680,
    1.672569,
    0.173735,
    0.139538,
    0.442472,
    4.273607,
    6.312358,
    0.656604,
    # F
    0.253701,
    0.052722,
    0.089525,
    0.017416,
    1.105251,
    0.035855,
    0.018811,
    0.089586,
    0.682139,
    1.112727,
    2.592692,
    0.023918,
    1.798853,
    # P
    1.177651,
    0.332533,
    0.161787,
    0.394456,
    0.075382,
    0.624294,
    0.419409,
    0.196961,
    0.508851,
    0.078281,
    0.249060,
    0.390322,
    0.099849,
    0.094464,
    # S
    4.727182,
    0.858151,
    4.008358,
    1.240275,
    2.784478,
    1.223828,
    0.611973,
    1.739990,
    0.990012,
    0.064105,
    0.182287,
    0.748683,
    0.346960,
    0.361819,
    1.338132,
    # T
    2.139501,
    0.578987,
    2.000679,
    0.425860,
    1.143480,
    1.080136,
    0.604545,
    0.129836,
    0.584262,
    1.033739,
    0.302936,
    1.136863,
    2.020366,
    0.165001,
    0.571468,
    6.472279,
    # W
    0.180717,
    0.593607,
    0.045376,
    0.029890,
    0.670128,
    0.236199,
    0.077852,
    0.268491,
    0.597054,
    0.111660,
    0.619632,
    0.049906,
    0.696175,
    2.457121,
    0.095131,
    0.248862,
    0.140825,
    # Y
    0.218959,
    0.314440,
    0.612025,
    0.135107,
    1.165532,
    0.257336,
    0.120037,
    0.054679,
    5.306834,
    0.232523,
    0.299648,
    0.131932,
    0.481306,
    7.803902,
    0.089613,
    0.400547,
    0.245841,
    3.151815,
    # V
    2.547870,
    0.170887,
    0.083688,
    0.037967,
    1.959291,
    0.210332,
    0.245034,
    0.076701,
    0.119013,
    10.649107,
    1.702745,
    0.185202,
    1.898718,
    0.654683,
    0.296501,
    0.098369,
    2.188158,
    0.189510,
    0.249313,
)

# Stationary amino acid frequencies from lg.dat, normalized to exact unit sum for RNG sampling.
_LG_RAW_PI: np.ndarray = np.array(
    [
        0.079066,
        0.055941,
        0.041977,
        0.053052,
        0.012937,
        0.040767,
        0.071586,
        0.057337,
        0.022355,
        0.062157,
        0.099081,
        0.064600,
        0.022951,
        0.042302,
        0.044040,
        0.061197,
        0.053287,
        0.012066,
        0.034155,
        0.069147,
    ],
    dtype=np.float64,
)


def _build_lg_factors() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Construct normalized LG equilibrium frequencies, Q matrix, and eigh factors."""
    pi = _LG_RAW_PI / _LG_RAW_PI.sum()

    s_mat = np.zeros((20, 20), dtype=np.float64)
    tril_rows, tril_cols = np.tril_indices(20, k=-1)
    s_mat[tril_rows, tril_cols] = _LG_LOWER_TRIANGLE
    s_mat += s_mat.T

    q_mat = s_mat * pi[None, :]
    np.fill_diagonal(q_mat, -q_mat.sum(axis=1))
    mean_rate = float(-np.sum(pi * np.diag(q_mat)))
    q_mat /= mean_rate

    sqrt_pi = np.sqrt(pi)
    inv_sqrt_pi = 1.0 / sqrt_pi
    sym_q = (sqrt_pi[:, None] * q_mat) * inv_sqrt_pi[None, :]
    sym_q = 0.5 * (sym_q + sym_q.T)
    eigvals, eigvecs = np.linalg.eigh(sym_q)
    eigvals = np.minimum(eigvals, 0.0)

    for arr in (pi, q_mat, sqrt_pi, inv_sqrt_pi, eigvals, eigvecs):
        arr.setflags(write=False)

    return pi, q_mat, sqrt_pi, inv_sqrt_pi, eigvals, eigvecs


LG_PI: np.ndarray
LG_Q: np.ndarray
LG_SQRT_PI: np.ndarray
LG_INV_SQRT_PI: np.ndarray
LG_EIGVALS: np.ndarray
LG_EIGVECS: np.ndarray
LG_PI, LG_Q, LG_SQRT_PI, LG_INV_SQRT_PI, LG_EIGVALS, LG_EIGVECS = _build_lg_factors()

_EDIT_CIGAR_RE = re.compile(r"(\d+)([=XID])")
_PARASAIL_CIGAR_RE = re.compile(r"(\d+)([=XIDM])")
_GAP_OPEN = 11
_GAP_EXTEND = 1
_BLOSUM62_LOCK = threading.Lock()
_BLOSUM62: Any = None
_THREAD_LOCAL = threading.local()
_PARASAIL_SPEC_AVAILABLE: bool = importlib.util.find_spec("parasail") is not None


@dataclass(frozen=True, slots=True)
class AlignmentResult:
    """Result of symmetric global pairwise alignment."""

    cigar: str
    stats: CigarStats
    score: float


def lg_transition_matrix(t: float) -> np.ndarray:
    """Compute the 20x20 row-stochastic LG transition matrix ``exp(t * LG_Q)``."""
    if not math.isfinite(t) or t < 0.0:
        raise ValueError(f"Branch length t must be finite and >= 0, got {t!r}")
    exp_eigs = np.exp(t * LG_EIGVALS)
    core = (LG_EIGVECS * exp_eigs) @ LG_EIGVECS.T
    mat = (LG_INV_SQRT_PI[:, None] * core) * LG_SQRT_PI[None, :]
    np.maximum(mat, 0.0, out=mat)
    mat /= mat.sum(axis=1, keepdims=True)
    np.maximum(mat, 1e-300, out=mat)
    return mat


def _parse_cigar_runs(cigar: str, pattern: re.Pattern[str]) -> list[tuple[int, str]]:
    """Parse a CIGAR string matching ``pattern`` into positive ``(count, op)`` runs."""
    if not cigar:
        raise ValueError("CIGAR string must not be empty")
    runs: list[tuple[int, str]] = []
    pos = 0
    for match in pattern.finditer(cigar):
        if match.start() != pos:
            raise ValueError(f"Malformed CIGAR at index {pos}: {cigar!r}")
        count = int(match.group(1))
        if count <= 0:
            raise ValueError(f"CIGAR run length must be positive, got {count} in {cigar!r}")
        runs.append((count, match.group(2)))
        pos = match.end()
    if pos != len(cigar):
        raise ValueError(f"Malformed CIGAR at index {pos}: {cigar!r}")
    return runs


def _append_run(runs: list[tuple[str, int]], op: str, count: int) -> None:
    """Append a CIGAR run while merging adjacent runs with the same operator."""
    if count <= 0:
        return
    if runs and runs[-1][0] == op:
        runs[-1] = (op, runs[-1][1] + count)
    else:
        runs.append((op, count))


def _emit_match_mismatch_runs(
    runs: list[tuple[str, int]],
    seq_a: str,
    seq_b: str,
    start_a: int,
    start_b: int,
    length: int,
) -> None:
    """Emit run-length-encoded ``=``/``X`` runs across an aligned ungapped block."""
    if length <= 0:
        return
    cur_op = "=" if seq_a[start_a] == seq_b[start_b] else "X"
    cur_len = 1
    for offset in range(1, length):
        op = "=" if seq_a[start_a + offset] == seq_b[start_b + offset] else "X"
        if op == cur_op:
            cur_len += 1
        else:
            _append_run(runs, cur_op, cur_len)
            cur_op = op
            cur_len = 1
    _append_run(runs, cur_op, cur_len)


def _brent_maximize(
    fn: Callable[[float], float],
    low: float,
    high: float,
    *,
    tol: float = 1e-5,
    max_iter: int = 60,
) -> float:
    """Maximize a 1D scalar function on ``[low, high]`` via pure-Python Brent search."""
    golden_c = 0.5 * (3.0 - math.sqrt(5.0))
    sqrt_eps = math.sqrt(float(np.finfo(np.float64).eps))

    a = float(low)
    b = float(high)
    x = w = v = a + golden_c * (b - a)
    gx = gw = fv_g = -fn(x)
    d = 0.0
    e = 0.0

    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        tol1 = sqrt_eps * abs(x) + tol / 3.0
        tol2 = 2.0 * tol1
        if abs(x - mid) <= tol2 - 0.5 * (b - a):
            break

        use_golden = True
        u = 0.0
        if abs(e) > tol1:
            r = (x - w) * (gx - fv_g)
            q = (x - v) * (gx - gw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            else:
                q = -q
            e_temp = e
            e = d
            if abs(p) < abs(0.5 * q * e_temp) and q * (a - x) < p < q * (b - x):
                d = p / q
                u = x + d
                if (u - a) < tol2 or (b - u) < tol2:
                    d = tol1 if x < mid else -tol1
                use_golden = False

        if use_golden:
            e = (b - x) if x < mid else (a - x)
            d = golden_c * e

        u = x + d if abs(d) >= tol1 else x + (tol1 if d >= 0.0 else -tol1)
        gu = -fn(u)

        if gu <= gx:
            if u < x:
                b = x
            else:
                a = x
            v, fv_g = w, gw
            w, gw = x, gx
            x, gx = u, gu
        else:
            if u < x:
                a = u
            else:
                b = u
            if gu <= gw or w == x:
                v, fv_g = w, gw
                w, gw = u, gu
            elif gu <= fv_g or v in (x, w):
                v, fv_g = u, gu

    # Check interval endpoints so boundary optima (e.g. 0-sub or saturated pairs) are exact.
    g_low = -fn(low)
    if g_low < gx:
        x, gx = low, g_low
    g_high = -fn(high)
    if g_high < gx:
        x = high
    return float(x)


def compute_lg_distance(
    seq_a: str,
    seq_b: str,
    cigar: str,
    *,
    t_min: float = 0.005,
    t_max: float = 3.0,
) -> float:
    """Estimate symmetric pairwise LG MLE evolutionary distance ``T`` over aligned columns.

    Raises:
        ValueError: If bounds are invalid, ``cigar`` does not match the sequences,
            or there are zero aligned non-gap standard amino-acid pairs.
    """
    if not (math.isfinite(t_min) and math.isfinite(t_max) and 0.0 <= t_min < t_max):
        raise ValueError(f"Expected 0 <= t_min < t_max, got t_min={t_min!r}, t_max={t_max!r}")

    runs = _parse_cigar_runs(cigar, _EDIT_CIGAR_RE)
    len_a = len(seq_a)
    len_b = len(seq_b)
    ia = 0
    ib = 0
    counts = np.zeros((20, 20), dtype=np.float64)
    n_pairs = 0
    aa_to_idx = _AA_TO_IDX

    for count, op in runs:
        if op == "=":
            if ia + count > len_a or ib + count > len_b:
                raise ValueError(f"CIGAR op {count}= exceeds sequence bounds")
            if seq_a[ia : ia + count] != seq_b[ib : ib + count]:
                raise ValueError(f"CIGAR op {count}= covers mismatched residues")
            for ch in seq_a[ia : ia + count]:
                idx = aa_to_idx.get(ch)
                if idx is not None:
                    counts[idx, idx] += 1.0
                    n_pairs += 1
            ia += count
            ib += count
        elif op == "X":
            if ia + count > len_a or ib + count > len_b:
                raise ValueError(f"CIGAR op {count}X exceeds sequence bounds")
            for offset in range(count):
                ca = seq_a[ia + offset]
                cb = seq_b[ib + offset]
                if ca == cb:
                    raise ValueError(f"CIGAR op {count}X covers identical residues")
                idx_a = aa_to_idx.get(ca)
                idx_b = aa_to_idx.get(cb)
                if idx_a is not None and idx_b is not None:
                    counts[idx_a, idx_b] += 1.0
                    n_pairs += 1
            ia += count
            ib += count
        elif op == "I":
            if ib + count > len_b:
                raise ValueError(f"CIGAR op {count}I exceeds seq_b bounds")
            ib += count
        elif op == "D":
            if ia + count > len_a:
                raise ValueError(f"CIGAR op {count}D exceeds seq_a bounds")
            ia += count

    if ia != len_a or ib != len_b:
        raise ValueError(f"CIGAR consumed ({ia}, {ib}) residues, expected ({len_a}, {len_b})")
    if n_pairs == 0:
        raise ValueError("Cannot compute LG distance with zero aligned non-gap pairs")

    sym_counts = 0.5 * (counts + counts.T)
    nz_rows, nz_cols = np.nonzero(sym_counts)
    weights = sym_counts[nz_rows, nz_cols]

    def _log_likelihood(t: float) -> float:
        p_mat = lg_transition_matrix(t)
        return float(np.dot(weights, np.log(p_mat[nz_rows, nz_cols])))

    return _brent_maximize(_log_likelihood, t_min, t_max, tol=1e-5, max_iter=60)


def _get_biopython_aligner() -> PairwiseAligner:
    """Return a thread-local Bio.Align.PairwiseAligner configured for global BLOSUM62 NW."""
    global _BLOSUM62
    aligner = getattr(_THREAD_LOCAL, "biopython_aligner", None)
    if aligner is None:
        from Bio.Align import PairwiseAligner, substitution_matrices

        if _BLOSUM62 is None:
            with _BLOSUM62_LOCK:
                if _BLOSUM62 is None:
                    _BLOSUM62 = substitution_matrices.load("BLOSUM62")
        aligner = PairwiseAligner(
            mode="global",
            substitution_matrix=_BLOSUM62,
            open_gap_score=-float(_GAP_OPEN),
            extend_gap_score=-float(_GAP_EXTEND),
        )
        _THREAD_LOCAL.biopython_aligner = aligner
    return aligner


def _blocks_to_cigar(
    seq_a: str,
    seq_b: str,
    aligned_a: Any,
    aligned_b: Any,
) -> str:
    """Convert BioPython ``alignment.aligned`` block intervals into an edit CIGAR."""
    runs: list[tuple[str, int]] = []
    ia = 0
    ib = 0

    for (sa_start, sa_end), (sb_start, sb_end) in zip(aligned_a, aligned_b, strict=True):
        sa_s, sa_e = int(sa_start), int(sa_end)
        sb_s, sb_e = int(sb_start), int(sb_end)
        da = sa_s - ia
        db = sb_s - ib
        if da > 0:
            _append_run(runs, "D", da)
        if db > 0:
            _append_run(runs, "I", db)
        block_len = sa_e - sa_s
        if block_len != sb_e - sb_s:
            raise ValueError("Aligned block lengths do not match")
        _emit_match_mismatch_runs(runs, seq_a, seq_b, sa_s, sb_s, block_len)
        ia = sa_e
        ib = sb_e

    _append_run(runs, "D", len(seq_a) - ia)
    _append_run(runs, "I", len(seq_b) - ib)
    return "".join(f"{count}{op}" for op, count in runs)


def _align_biopython(seq_a: str, seq_b: str) -> tuple[str, float]:
    """Run global BLOSUM62 Needleman-Wunsch alignment via Bio.Align.PairwiseAligner."""
    aligner = _get_biopython_aligner()
    aln = aligner.align(seq_a, seq_b)[0]
    aligned_a, aligned_b = aln.aligned
    cigar = _blocks_to_cigar(seq_a, seq_b, aligned_a, aligned_b)
    return cigar, float(aln.score)


def _decode_parasail_cigar(raw_cigar: str | bytes, seq_a: str, seq_b: str) -> str:
    """Convert a parasail SAM CIGAR (``s1=seq_a``, ``s2=seq_b``) to edit CIGAR ``seq_a -> seq_b``.

    In SAM / ``parasail.nw_trace(s1, s2, ...)``, ``I`` consumes query ``s1`` (``seq_a``) and
    ``D`` consumes ref ``s2`` (``seq_b``), which is the inverse of edit CIGARs in
    ``tools.evo_data.schemas``.
    """
    cigar_str = raw_cigar.decode("ascii") if isinstance(raw_cigar, bytes) else raw_cigar
    sam_runs = _parse_cigar_runs(cigar_str, _PARASAIL_CIGAR_RE)

    runs: list[tuple[str, int]] = []
    ia = 0
    ib = 0
    len_a = len(seq_a)
    len_b = len(seq_b)

    for count, op in sam_runs:
        if op == "I":
            if ia + count > len_a:
                raise ValueError(f"Parasail SAM op {count}I exceeds seq_a bounds")
            _append_run(runs, "D", count)
            ia += count
        elif op == "D":
            if ib + count > len_b:
                raise ValueError(f"Parasail SAM op {count}D exceeds seq_b bounds")
            _append_run(runs, "I", count)
            ib += count
        elif op in ("=", "X", "M"):
            if ia + count > len_a or ib + count > len_b:
                raise ValueError(f"Parasail SAM op {count}{op} exceeds sequence bounds")
            if op == "M":
                _emit_match_mismatch_runs(runs, seq_a, seq_b, ia, ib, count)
            else:
                _append_run(runs, op, count)
            ia += count
            ib += count

    if ia != len_a or ib != len_b:
        raise ValueError(
            f"Parasail CIGAR consumed ({ia}, {ib}) residues, expected ({len_a}, {len_b})"
        )

    return "".join(f"{count}{op}" for op, count in runs)


def _align_parasail(seq_a: str, seq_b: str) -> tuple[str, float]:
    """Run global BLOSUM62 Needleman-Wunsch alignment via ``parasail``."""
    parasail = importlib.import_module("parasail")
    result = parasail.nw_trace_striped_16(seq_a, seq_b, _GAP_OPEN, _GAP_EXTEND, parasail.blosum62)
    if result.saturated:
        result = parasail.nw_trace_striped_32(
            seq_a, seq_b, _GAP_OPEN, _GAP_EXTEND, parasail.blosum62
        )
        if result.saturated:
            raise RuntimeError("Parasail alignment saturated in both 16-bit and 32-bit modes")
    cigar = _decode_parasail_cigar(result.cigar.decode, seq_a, seq_b)
    return cigar, float(result.score)


def _resolve_backend(backend: str) -> str:
    """Resolve ``backend`` (``'auto'``, ``'parasail'``, or ``'biopython'``)."""
    if backend == "auto":
        if "parasail" in sys.modules:
            return "parasail" if sys.modules["parasail"] is not None else "biopython"
        return "parasail" if _PARASAIL_SPEC_AVAILABLE else "biopython"
    if backend in ("parasail", "biopython"):
        return backend
    raise ValueError(f"Unsupported alignment backend: {backend!r}")


def align_pair(seq_a: str, seq_b: str, *, backend: str = "auto") -> AlignmentResult:
    """Symmetrically globally align ``seq_a`` to ``seq_b`` using BLOSUM62 (open=11, extend=1).

    Order symmetry is enforced by aligning in lexicographically canonical sequence order
    and flipping ``I``/``D`` back when ``seq_b < seq_a``.
    """
    if not seq_a or not seq_b:
        raise ValueError("Both seq_a and seq_b must be non-empty")

    resolved = _resolve_backend(backend)
    swapped = seq_b < seq_a
    canon_a, canon_b = (seq_b, seq_a) if swapped else (seq_a, seq_b)

    if resolved == "parasail":
        canon_cigar, score = _align_parasail(canon_a, canon_b)
    else:
        canon_cigar, score = _align_biopython(canon_a, canon_b)

    cigar = flip_cigar(canon_cigar) if swapped else canon_cigar
    stats = apply_cigar(seq_a, cigar, seq_b)
    return AlignmentResult(cigar=cigar, stats=stats, score=score)
