"""Clean-room CIGAR bridge sampler for continuous-time OPLM.evo annealing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from oplm.model.evo_modules import EVO_AA_TO_INDEX

if TYPE_CHECKING:
    import numpy as np

__all__ = ["BridgeSample", "flip_cigar", "sample_evo_bridge"]

_CIGAR_TOKEN_RE = re.compile(r"(\d+)([=XIDM])")
_FLIP_TABLE = str.maketrans("ID", "DI")
_MAX_RESAMPLE_ATTEMPTS = 64


@dataclass(frozen=True)
class BridgeSample:
    """One sampled continuous-time evolutionary bridge state ``(x_u, t_rem)``.

    All residue positions use 1-based token coordinates inside the segment
    (``0`` is ``<bos>``, ``1..L_u`` are residues, ``L_u + 1`` is ``<eos>``).
    Insertion slots span ``0..L_u`` (slot ``i`` inserts immediately to the right
    of token ``i``). Amino-acid indices span ``0..19`` in :data:`EVO_AA_ORDER`.
    """

    seq_u: str
    t_rem: float
    distance_t: float
    sub_budget: float
    has_sub_budget: bool
    indel_budget: float
    has_indel_budget: bool
    locked_mask: list[int]
    slot_locked: list[int]
    sub_edits: list[tuple[int, int]]
    del_indices: list[int]
    ins_edits: list[tuple[int, int, int]]


def _parse_cigar(cigar: str) -> list[tuple[str, int]]:
    """Parse an extended CIGAR string into ``(op, count)`` pairs."""
    if not cigar:
        raise ValueError("CIGAR string must not be empty.")
    ops: list[tuple[str, int]] = []
    pos = 0
    for match in _CIGAR_TOKEN_RE.finditer(cigar):
        if match.start() != pos:
            raise ValueError(f"Malformed CIGAR string {cigar!r} near index {pos}.")
        count = int(match.group(1))
        if count <= 0:
            raise ValueError(f"CIGAR operation count must be > 0, got {count} in {cigar!r}.")
        ops.append((match.group(2), count))
        pos = match.end()
    if pos != len(cigar):
        raise ValueError(f"Malformed CIGAR string {cigar!r} near index {pos}.")
    return ops


def flip_cigar(cigar: str) -> str:
    """Invert an extended CIGAR string (``seq_a -> seq_b`` to ``seq_b -> seq_a``).

    Swaps ``I`` and ``D`` operations while preserving ``=``, ``X``, and counts.
    """
    _parse_cigar(cigar)
    return cigar.translate(_FLIP_TABLE)


def _first_canonical_idx(seq: str) -> int | None:
    """Return the canonical 0..19 index of the next canonical AA in ``seq``, or ``None``."""
    for ch in seq:
        idx = EVO_AA_TO_INDEX.get(ch)
        if idx is not None:
            return idx
    return None


def _build_alignment_segments(seq_a: str, seq_b: str, cigar: str) -> list[tuple[str, str, str]]:
    """Decompose ``(seq_a, seq_b, cigar)`` into atomic per-site and coalesced-``I`` ops."""
    ops = _parse_cigar(cigar)
    pos_a = 0
    pos_b = 0
    len_a = len(seq_a)
    len_b = len(seq_b)
    segments: list[tuple[str, str, str]] = []
    pending_ins: list[str] = []

    def _flush_ins() -> None:
        if pending_ins:
            segments.append(("I", "", "".join(pending_ins)))
            pending_ins.clear()

    for op, count in ops:
        if op in ("=", "X", "M"):
            if pos_a + count > len_a or pos_b + count > len_b:
                raise ValueError(
                    f"CIGAR {cigar!r} exceeds sequence lengths (seq_a={len_a}, seq_b={len_b})."
                )
            _flush_ins()
            for offset in range(count):
                aa_a = seq_a[pos_a + offset]
                aa_b = seq_b[pos_b + offset]
                resolved_op = "=" if (op == "=" or aa_a == aa_b) else "X"
                segments.append((resolved_op, aa_a, aa_b))
            pos_a += count
            pos_b += count
        elif op == "D":
            if pos_a + count > len_a:
                raise ValueError(f"CIGAR {cigar!r} exceeds seq_a length ({len_a}) on deletion.")
            _flush_ins()
            for offset in range(count):
                segments.append(("D", seq_a[pos_a + offset], ""))
            pos_a += count
        elif op == "I":
            if pos_b + count > len_b:
                raise ValueError(f"CIGAR {cigar!r} exceeds seq_b length ({len_b}) on insertion.")
            pending_ins.append(seq_b[pos_b : pos_b + count])
            pos_b += count
        else:  # pragma: no cover - guarded by _CIGAR_TOKEN_RE
            raise ValueError(f"Unsupported CIGAR op {op!r} in {cigar!r}.")

    _flush_ins()
    if pos_a != len_a or pos_b != len_b:
        raise ValueError(
            f"CIGAR {cigar!r} consumed ({pos_a}, {pos_b}) residues, "
            f"expected (len(seq_a)={len_a}, len(seq_b)={len_b})."
        )
    return segments


def _draw_bridge(
    segments: list[tuple[str, str, str]],
    u: float,
    rng: np.random.Generator,
    *,
    force_delete_all: bool = False,
    force_min_insert: bool = False,
) -> tuple[str, list[tuple[int, int]], list[int], list[tuple[int, int, int]], list[bool]]:
    """Sample intermediate sequence ``seq_u`` and remaining edits at interpolation time ``u``."""
    chars: list[str] = []
    has_rem_edit: list[bool] = []
    sub_edits: list[tuple[int, int]] = []
    del_indices: list[int] = []
    ins_edits: list[tuple[int, int, int]] = []

    for op, aa_a, aa_b in segments:
        if op == "=":
            chars.append(aa_a)
            has_rem_edit.append(False)
        elif op == "X":
            if u > 0.0 and float(rng.random()) < u:
                chars.append(aa_b)
                has_rem_edit.append(False)
            else:
                chars.append(aa_a)
                aa_idx = EVO_AA_TO_INDEX.get(aa_b)
                if aa_idx is not None and aa_b != aa_a:
                    sub_edits.append((len(chars), aa_idx))
                    has_rem_edit.append(True)
                else:
                    has_rem_edit.append(False)
        elif op == "D":
            applied = force_delete_all or (u > 0.0 and float(rng.random()) < u)
            if not applied:
                chars.append(aa_a)
                del_indices.append(len(chars))
                has_rem_edit.append(True)
        else:  # op == "I"
            ins_seq = aa_b
            k = len(ins_seq)
            m = 0 if force_delete_all or u <= 0.0 else int(rng.binomial(k, u))
            if force_min_insert and not chars and m == 0:
                m = 1
            for ch in ins_seq[:m]:
                chars.append(ch)
                has_rem_edit.append(False)
            if m < k:
                slot = len(chars)
                rem_count = k - m
                next_aa_idx = _first_canonical_idx(ins_seq[m:])
                if next_aa_idx is not None:
                    if ins_edits and ins_edits[-1][0] == slot:
                        prev_slot, prev_count, prev_aa = ins_edits[-1]
                        ins_edits[-1] = (prev_slot, prev_count + rem_count, prev_aa)
                    else:
                        ins_edits.append((slot, rem_count, next_aa_idx))

    return "".join(chars), sub_edits, del_indices, ins_edits, has_rem_edit


def sample_evo_bridge(
    seq_a: str,
    seq_b: str,
    cigar: str,
    distance_t: float,
    *,
    rng: np.random.Generator,
    max_seq_len: int = 2046,
    t_min: float = 0.005,
    eps_u: float = 0.02,
    p_flip: float = 0.5,
    p_drop_budget: float = 0.50,
    p_indel_only_budget: float = 0.15,
    p_sub_only_budget: float = 0.10,
    p_lock: float = 0.50,
) -> BridgeSample:
    """Sample a continuous-time evolutionary bridge state ``(x_u, t_rem)`` from a CIGAR pair.

    Enforces ``1 <= len(seq_u) <= max_seq_len`` via resampling (with deterministic endpoint
    fallback if all resamples overshoot) and preserves the locked-motif invariant
    ``slot_locked[i] = locked_mask[i] & locked_mask[i + 1]`` with sentinel ``0`` at
    ``<bos>`` (0) and ``<eos>`` (``L_u + 1``).
    """
    if max_seq_len < 1:
        raise ValueError(f"max_seq_len must be >= 1; got {max_seq_len}.")
    if t_min <= 0.0:
        raise ValueError(f"t_min must be > 0; got {t_min}.")
    if not (0.0 <= eps_u < 1.0):
        raise ValueError(f"eps_u must be in [0, 1); got {eps_u}.")
    if not (0.0 <= p_flip <= 1.0):
        raise ValueError(f"p_flip must be in [0, 1]; got {p_flip}.")
    if (
        p_drop_budget < 0.0
        or p_indel_only_budget < 0.0
        or p_sub_only_budget < 0.0
        or (p_drop_budget + p_indel_only_budget + p_sub_only_budget) > 1.0 + 1e-9
    ):
        raise ValueError(
            "p_drop_budget, p_indel_only_budget, and p_sub_only_budget must be non-negative "
            f"and sum to <= 1.0; got {p_drop_budget}, {p_indel_only_budget}, "
            f"{p_sub_only_budget}."
        )
    if distance_t < 0.0:
        raise ValueError(f"distance_t must be >= 0; got {distance_t}.")
    if not (0.0 <= p_lock <= 1.0):
        raise ValueError(f"p_lock must be in [0, 1]; got {p_lock}.")
    if not seq_a and not seq_b:
        raise ValueError("Cannot sample an evolutionary bridge from two empty sequences.")

    if float(rng.random()) < p_flip:
        seq_a, seq_b = seq_b, seq_a
        cigar = flip_cigar(cigar)

    segments = _build_alignment_segments(seq_a, seq_b, cigar)
    u_hi = 1.0 - float(eps_u)

    chosen: (
        tuple[str, list[tuple[int, int]], list[int], list[tuple[int, int, int]], list[bool]] | None
    ) = None
    chosen_u = 0.0

    for _ in range(_MAX_RESAMPLE_ATTEMPTS):
        u = float(rng.uniform(0.0, u_hi))
        draw = _draw_bridge(segments, u, rng)
        l_u = len(draw[0])
        if 1 <= l_u <= max_seq_len:
            chosen = draw
            chosen_u = u
            break

    if chosen is None:
        if 1 <= len(seq_a) <= max_seq_len:
            chosen_u = 0.0
            chosen = _draw_bridge(segments, 0.0, rng)
        elif 1 <= len(seq_b) <= max_seq_len:
            chosen_u = float(rng.uniform(0.0, u_hi))
            chosen = _draw_bridge(
                segments,
                chosen_u,
                rng,
                force_delete_all=len(seq_a) > max_seq_len,
                force_min_insert=len(seq_a) == 0,
            )
            if not (1 <= len(chosen[0]) <= max_seq_len):
                raise ValueError(
                    f"Unable to sample bridge within [1, {max_seq_len}] "
                    f"for lengths ({len(seq_a)}, {len(seq_b)})."
                )
        else:
            raise ValueError(
                f"Both sequences exceed max_seq_len={max_seq_len} "
                f"(len(seq_a)={len(seq_a)}, len(seq_b)={len(seq_b)})."
            )

    seq_u, sub_edits, del_indices, ins_edits, has_rem_edit = chosen
    l_u = len(seq_u)
    t_rem = max((1.0 - chosen_u) * float(distance_t), float(t_min))

    raw_sub_budget = len(sub_edits) / l_u
    n_rem_ins = sum(count for _, count, _ in ins_edits)
    raw_indel_budget = min(1.0, (len(del_indices) + n_rem_ins) / l_u)

    r_budget = float(rng.random())
    if r_budget < p_drop_budget:
        has_sub_budget = False
        has_indel_budget = False
        sub_budget = 0.0
        indel_budget = 0.0
    elif r_budget < p_drop_budget + p_indel_only_budget:
        has_sub_budget = False
        has_indel_budget = True
        sub_budget = 0.0
        indel_budget = raw_indel_budget
    elif r_budget < p_drop_budget + p_indel_only_budget + p_sub_only_budget:
        has_sub_budget = True
        has_indel_budget = False
        sub_budget = raw_sub_budget
        indel_budget = 0.0
    else:
        has_sub_budget = True
        has_indel_budget = True
        sub_budget = raw_sub_budget
        indel_budget = raw_indel_budget

    locked_mask = [0] * (l_u + 2)
    if float(rng.random()) < p_lock:
        eligible = [pos for pos, blocked in enumerate(has_rem_edit, start=1) if not blocked]
        if eligible:
            f_lock = float(rng.uniform(0.05, 0.60))
            n_lock = min(len(eligible), max(1, round(f_lock * len(eligible))))
            picked = rng.choice(eligible, size=n_lock, replace=False)
            for pos in picked:
                locked_mask[int(pos)] = 1
            for slot, _, _ in ins_edits:
                if locked_mask[slot] and locked_mask[slot + 1]:
                    locked_mask[slot + 1] = 0

    slot_locked = [locked_mask[i] & locked_mask[i + 1] for i in range(l_u + 1)]

    return BridgeSample(
        seq_u=seq_u,
        t_rem=t_rem,
        distance_t=float(distance_t),
        sub_budget=sub_budget,
        has_sub_budget=has_sub_budget,
        indel_budget=indel_budget,
        has_indel_budget=has_indel_budget,
        locked_mask=locked_mask,
        slot_locked=slot_locked,
        sub_edits=sub_edits,
        del_indices=del_indices,
        ins_edits=ins_edits,
    )
