"""Bidirectional CTMC zero-shot variant effect predictor (VEP) for OPLM.evo."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from oplm.data.sequence.collate import tokenize_and_pad
from oplm.model.evo_modules import EVO_AA_ORDER, EVO_AA_TO_INDEX, EvoRateOutputs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from oplm.model import OplmForMaskedLM, OplmTokenizerFast

__all__ = [
    "extract_variant_edits",
    "score_variants_ctmc",
]

_MATCH_SCORE = 2
_MISMATCH_SCORE = -2
_GAP_OPEN = -4
_GAP_EXTEND = -1
_NEG_INF = -(10**9)
_MIN_RATE = 1e-12
_LOG_NUM_AA = math.log(len(EVO_AA_ORDER))


@dataclass(frozen=True)
class _AlignedEdits:
    """Bidirectional variant edit decomposition with aligned wt/mut coordinates."""

    subs: list[tuple[int, int, str, str]]  # (pos_wt, pos_mut, wt_aa, mut_aa)
    dels: list[tuple[int, int, str]]  # (pos_wt, slot_mut, deleted_seq)
    ins: list[tuple[int, int, str]]  # (slot_wt, pos_mut, inserted_seq)


@dataclass(frozen=True)
class _CachedRateLogArrays:
    """Pre-extracted fp64 log-rates and log-probabilities for one sequence."""

    log_sub_rate: np.ndarray
    log_del_rate: np.ndarray
    log_ins_rate: np.ndarray
    sub_log_probs: np.ndarray
    ins_log_probs: np.ndarray


def _gotoh_align(seq_a: str, seq_b: str) -> list[tuple[str, int, int]]:
    """Run Gotoh affine-gap global alignment on ``(seq_a, seq_b)``."""
    n = len(seq_a)
    m = len(seq_b)
    stride = m + 1
    size = (n + 1) * stride

    m_score = [_NEG_INF] * size
    d_score = [_NEG_INF] * size
    i_score = [_NEG_INF] * size
    bp_m = bytearray(size)
    bp_d = bytearray(size)
    bp_i = bytearray(size)

    m_score[0] = 0
    for j in range(1, m + 1):
        i_score[j] = _GAP_OPEN + j * _GAP_EXTEND
        bp_i[j] = 0 if j == 1 else 2
    for i in range(1, n + 1):
        row = i * stride
        d_score[row] = _GAP_OPEN + i * _GAP_EXTEND
        bp_d[row] = 0 if i == 1 else 1

    open_extend = _GAP_OPEN + _GAP_EXTEND
    for i in range(1, n + 1):
        row = i * stride
        prev_row = row - stride
        ch_a = seq_a[i - 1]
        for j in range(1, m + 1):
            idx = row + j
            diag = prev_row + j - 1
            up = prev_row + j
            left = idx - 1

            best_prev_m = m_score[diag]
            prev_s_m = 0
            d_diag = d_score[diag]
            if d_diag > best_prev_m:
                best_prev_m = d_diag
                prev_s_m = 1
            i_diag = i_score[diag]
            if i_diag > best_prev_m:
                best_prev_m = i_diag
                prev_s_m = 2
            m_score[idx] = best_prev_m + (_MATCH_SCORE if ch_a == seq_b[j - 1] else _MISMATCH_SCORE)
            bp_m[idx] = prev_s_m

            best_d = d_score[up] + _GAP_EXTEND
            prev_s_d = 1
            from_m_d = m_score[up] + open_extend
            if from_m_d > best_d:
                best_d = from_m_d
                prev_s_d = 0
            from_i_d = i_score[up] + open_extend
            if from_i_d > best_d:
                best_d = from_i_d
                prev_s_d = 2
            d_score[idx] = best_d
            bp_d[idx] = prev_s_d

            best_i = i_score[left] + _GAP_EXTEND
            prev_s_i = 2
            from_m_i = m_score[left] + open_extend
            if from_m_i > best_i:
                best_i = from_m_i
                prev_s_i = 0
            from_d_i = d_score[left] + open_extend
            if from_d_i > best_i:
                best_i = from_d_i
                prev_s_i = 1
            i_score[idx] = best_i
            bp_i[idx] = prev_s_i

    end = n * stride + m
    best_end = m_score[end]
    state = 0
    if d_score[end] > best_end:
        best_end = d_score[end]
        state = 1
    if i_score[end] > best_end:
        state = 2

    ops: list[tuple[str, int, int]] = []
    i = n
    j = m
    while i > 0 or j > 0:
        idx = i * stride + j
        if state == 0:
            op = "=" if seq_a[i - 1] == seq_b[j - 1] else "X"
            ops.append((op, i - 1, j - 1))
            state = bp_m[idx]
            i -= 1
            j -= 1
        elif state == 1:
            ops.append(("D", i - 1, j))
            state = bp_d[idx]
            i -= 1
        else:
            ops.append(("I", i, j - 1))
            state = bp_i[idx]
            j -= 1

    ops.reverse()
    return ops


def _extract_aligned_edits(wildtype: str, mutant: str) -> _AlignedEdits:
    """Decompose ``(wildtype, mutant)`` into aligned substitutions, deletions, and insertions."""
    if wildtype == mutant:
        return _AlignedEdits(subs=[], dels=[], ins=[])

    len_wt = len(wildtype)
    len_mut = len(mutant)
    limit = min(len_wt, len_mut)

    prefix = 0
    while prefix < limit and wildtype[prefix] == mutant[prefix]:
        prefix += 1

    suffix = 0
    rem_limit = limit - prefix
    while suffix < rem_limit and wildtype[len_wt - 1 - suffix] == mutant[len_mut - 1 - suffix]:
        suffix += 1

    mid_wt = wildtype[prefix : len_wt - suffix]
    mid_mut = mutant[prefix : len_mut - suffix]

    if not mid_wt:
        return _AlignedEdits(subs=[], dels=[], ins=[(prefix, prefix, mid_mut)])
    if not mid_mut:
        return _AlignedEdits(subs=[], dels=[(prefix, prefix, mid_wt)], ins=[])
    if len(mid_wt) == 1 and len(mid_mut) == 1:
        return _AlignedEdits(
            subs=[(prefix, prefix, mid_wt, mid_mut)],
            dels=[],
            ins=[],
        )

    # Canonicalize orientation so (mut, wt) yields the exact mirror alignment of (wt, mut).
    if mid_wt > mid_mut:
        raw_ops = _gotoh_align(mid_mut, mid_wt)
        ops = [
            ("I" if op == "D" else ("D" if op == "I" else op), pos_wt, pos_mut)
            for op, pos_mut, pos_wt in raw_ops
        ]
    else:
        ops = _gotoh_align(mid_wt, mid_mut)

    subs: list[tuple[int, int, str, str]] = []
    dels: list[tuple[int, int, str]] = []
    ins: list[tuple[int, int, str]] = []

    del_start: int | None = None
    del_slot_mut = 0
    del_chars: list[str] = []

    ins_slot_wt = 0
    ins_start: int | None = None
    ins_chars: list[str] = []

    def _flush_del() -> None:
        nonlocal del_start
        if del_start is not None:
            dels.append((del_start, del_slot_mut, "".join(del_chars)))
            del_start = None
            del_chars.clear()

    def _flush_ins() -> None:
        nonlocal ins_start
        if ins_start is not None:
            ins.append((ins_slot_wt, ins_start, "".join(ins_chars)))
            ins_start = None
            ins_chars.clear()

    for op, rel_wt, rel_mut in ops:
        abs_wt = prefix + rel_wt
        abs_mut = prefix + rel_mut
        if op == "=":
            _flush_del()
            _flush_ins()
        elif op == "X":
            _flush_del()
            _flush_ins()
            subs.append((abs_wt, abs_mut, wildtype[abs_wt], mutant[abs_mut]))
        elif op == "D":
            _flush_ins()
            if del_start is None:
                del_start = abs_wt
                del_slot_mut = abs_mut
            del_chars.append(wildtype[abs_wt])
        else:  # op == "I"
            _flush_del()
            if ins_start is None:
                ins_slot_wt = abs_wt
                ins_start = abs_mut
            ins_chars.append(mutant[abs_mut])

    _flush_del()
    _flush_ins()
    return _AlignedEdits(subs=subs, dels=dels, ins=ins)


def extract_variant_edits(
    wildtype: str, mutant: str
) -> tuple[list[tuple[int, str, str]], list[tuple[int, str]], list[tuple[int, str]]]:
    """Extract substitutions, deletions, and insertions mapping ``wildtype`` to ``mutant``.

    Returns:
        ``(subs, dels, ins)`` where:
        - ``subs`` lists ``(pos_wt, wt_aa, mut_aa)`` with 0-based ``pos_wt``.
        - ``dels`` lists contiguous ``(pos_wt, deleted_seq)`` with 0-based ``pos_wt``.
        - ``ins`` lists contiguous ``(slot_wt, inserted_seq)`` with ``slot_wt`` in
          ``0..len(wildtype)`` (``0`` = N-terminal before index ``0``,
          ``len(wildtype)`` = C-terminal after index ``len(wildtype) - 1``).
    """
    edits = _extract_aligned_edits(wildtype, mutant)
    return (
        [(pos_wt, wt_aa, mut_aa) for pos_wt, _, wt_aa, mut_aa in edits.subs],
        [(pos_wt, deleted_seq) for pos_wt, _, deleted_seq in edits.dels],
        [(slot_wt, inserted_seq) for slot_wt, _, inserted_seq in edits.ins],
    )


def _require_aa_index(aa: str) -> int:
    idx = EVO_AA_TO_INDEX.get(aa)
    if idx is None:
        raise ValueError(
            f"Amino acid {aa!r} is not in canonical EVO_AA_ORDER ({EVO_AA_ORDER!r}); cannot score."
        )
    return idx


def _extract_evo_rates(output: Any) -> EvoRateOutputs:
    evo_rates = (
        output["evo_rates"] if isinstance(output, dict) else getattr(output, "evo_rates", None)
    )
    if evo_rates is None:
        raise RuntimeError("OplmForMaskedLM returned evo_rates=None when return_evo_rates=True.")
    return evo_rates


def _forward_rate_arrays(
    sequences: Sequence[str],
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    device: torch.device,
    t_vep: float,
    max_seq_len: int,
) -> list[_CachedRateLogArrays]:
    tok_batch = tokenize_and_pad(sequences, tokenizer, max_length=max_seq_len + 2)
    input_ids = tok_batch["input_ids"].to(device=device, dtype=torch.long)
    attention_mask = tok_batch["attention_mask"].to(device=device, dtype=torch.long)
    evo_time = attention_mask.to(dtype=torch.float32) * float(t_vep)

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else contextlib.nullcontext()
    )
    with torch.no_grad(), autocast_ctx:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            evo_time=evo_time,
            sub_budget=None,
            has_sub_budget=None,
            indel_budget=None,
            has_indel_budget=None,
            locked_mask=None,
            return_evo_rates=True,
        )
        rates = _extract_evo_rates(outputs)

    sub_r = rates.sub_rate.detach().cpu().numpy().astype(np.float64)
    del_r = rates.del_rate.detach().cpu().numpy().astype(np.float64)
    ins_r = rates.ins_rate.detach().cpu().numpy().astype(np.float64)
    sub_lp = rates.sub_log_probs.detach().cpu().numpy().astype(np.float64)
    ins_lp = rates.ins_log_probs.detach().cpu().numpy().astype(np.float64)

    result: list[_CachedRateLogArrays] = []
    for row_idx, seq in enumerate(sequences):
        seq_len = len(seq)
        result.append(
            _CachedRateLogArrays(
                log_sub_rate=np.log(np.clip(sub_r[row_idx, 1 : seq_len + 1], _MIN_RATE, None)),
                log_del_rate=np.log(np.clip(del_r[row_idx, 1 : seq_len + 1], _MIN_RATE, None)),
                log_ins_rate=np.log(np.clip(ins_r[row_idx, 0 : seq_len + 1], _MIN_RATE, None)),
                sub_log_probs=sub_lp[row_idx, 1 : seq_len + 1],
                ins_log_probs=ins_lp[row_idx, 0 : seq_len + 1],
            )
        )
    return result


def _score_pair_llr(
    edits: _AlignedEdits,
    wt_rates: _CachedRateLogArrays,
    mut_rates: _CachedRateLogArrays,
) -> float:
    log_fwd = 0.0
    log_rev = 0.0

    for pos_wt, pos_mut, wt_aa, mut_aa in edits.subs:
        wt_idx = _require_aa_index(wt_aa)
        mut_idx = _require_aa_index(mut_aa)
        log_fwd += float(wt_rates.log_sub_rate[pos_wt]) + float(
            wt_rates.sub_log_probs[pos_wt, mut_idx]
        )
        log_rev += float(mut_rates.log_sub_rate[pos_mut]) + float(
            mut_rates.sub_log_probs[pos_mut, wt_idx]
        )

    for pos_wt, slot_mut, deleted_seq in edits.dels:
        k = len(deleted_seq)
        aa_indices = [_require_aa_index(aa) for aa in deleted_seq]
        log_fwd += float(wt_rates.log_del_rate[pos_wt : pos_wt + k].sum())
        log_rev += k * float(mut_rates.log_ins_rate[slot_mut]) + float(
            mut_rates.ins_log_probs[slot_mut, aa_indices].sum()
        )

    for slot_wt, pos_mut, inserted_seq in edits.ins:
        k = len(inserted_seq)
        aa_indices = [_require_aa_index(aa) for aa in inserted_seq]
        log_fwd += k * float(wt_rates.log_ins_rate[slot_wt]) + float(
            wt_rates.ins_log_probs[slot_wt, aa_indices].sum()
        )
        log_rev += float(mut_rates.log_del_rate[pos_mut : pos_mut + k].sum())

    return log_fwd - log_rev


def score_variants_ctmc(
    wildtype: str,
    mutants: Sequence[str],
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    device: torch.device,
    *,
    t_vep: float = 0.05,
    batch_size: int = 32,
    length_normalize: bool = False,
) -> np.ndarray:
    """Compute bidirectional detailed-balance CTMC log-likelihood ratios for variants.

    Caches the single autonomous Mode 1b forward pass on ``wildtype`` and batches
    mutant forward passes in chunks of ``batch_size``. Returns a ``(len(mutants),)``
    ``np.float64`` array containing
    ``log lambda(wt -> mut; t_vep) - log lambda(mut -> wt; t_vep)``. When
    ``length_normalize=True``, adds ``(len(mut) - len(wildtype)) * ln(20)`` to cancel
    the per-residue insertion alphabet-entropy offset while preserving exact
    ``(wt, mut)`` antisymmetry (and leaving equal-length substitutions unchanged).
    """
    if not getattr(model.config, "evo_enabled", False):
        raise ValueError("score_variants_ctmc requires evo_enabled=True on model.config.")
    if not math.isfinite(t_vep) or t_vep <= 0.0:
        raise ValueError(f"t_vep must be finite and > 0; got {t_vep}.")
    if isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size}.")
    if not isinstance(length_normalize, bool):
        raise ValueError(f"length_normalize must be a bool; got {length_normalize!r}.")

    max_seq_len = int(getattr(model.config, "max_position_embeddings", 2048)) - 2
    if not wildtype or len(wildtype) > max_seq_len:
        raise ValueError(f"wildtype length {len(wildtype)} must lie in [1, {max_seq_len}].")

    n_mutants = len(mutants)
    if n_mutants == 0:
        return np.empty(0, dtype=np.float64)

    for idx, mut in enumerate(mutants):
        if not mut or len(mut) > max_seq_len:
            raise ValueError(
                f"mutant at index {idx} has length {len(mut)} outside [1, {max_seq_len}]."
            )

    scores = np.zeros(n_mutants, dtype=np.float64)
    non_wt_indices: list[int] = []
    non_wt_seqs: list[str] = []
    non_wt_edits: list[_AlignedEdits] = []

    for idx, mut in enumerate(mutants):
        if mut == wildtype:
            continue
        edits = _extract_aligned_edits(wildtype, mut)
        # Validate canonical AA edit residues before model forwards.
        for _, _, wt_aa, mut_aa in edits.subs:
            _require_aa_index(wt_aa)
            _require_aa_index(mut_aa)
        for _, _, del_seq in edits.dels:
            for ch in del_seq:
                _require_aa_index(ch)
        for _, _, ins_seq in edits.ins:
            for ch in ins_seq:
                _require_aa_index(ch)
        non_wt_indices.append(idx)
        non_wt_seqs.append(mut)
        non_wt_edits.append(edits)

    if not non_wt_indices:
        return scores

    wt_rates = _forward_rate_arrays([wildtype], model, tokenizer, device, t_vep, max_seq_len)[0]

    for start in range(0, len(non_wt_seqs), batch_size):
        end = start + batch_size
        chunk_seqs = non_wt_seqs[start:end]
        chunk_edits = non_wt_edits[start:end]
        chunk_indices = non_wt_indices[start:end]
        mut_rates_list = _forward_rate_arrays(
            chunk_seqs, model, tokenizer, device, t_vep, max_seq_len
        )
        for out_idx, mut_seq, edits, mut_rates in zip(
            chunk_indices, chunk_seqs, chunk_edits, mut_rates_list, strict=True
        ):
            score = _score_pair_llr(edits, wt_rates, mut_rates)
            if length_normalize:
                score += (len(mut_seq) - len(wildtype)) * _LOG_NUM_AA
            scores[out_idx] = score

    return scores
