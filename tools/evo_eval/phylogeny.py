"""Offline Pinion-style branch substitution and PHYLA-style tree recovery evaluations."""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pyarrow.parquet as pq
import torch
from tools.evo_eval.trees import TreeNode, parse_newick

from oplm.data.sequence.collate import tokenize_and_pad
from oplm.data.tokenizer import get_tokenizer
from oplm.eval.metrics.classification import roc_auc_score
from oplm.eval.metrics.ranking import spearman_corr
from oplm.evo.vep import (
    _AlignedEdits,
    _CachedRateLogArrays,
    _extract_aligned_edits,
    _extract_evo_rates,
    _forward_rate_arrays,
    _require_aa_index,
)
from oplm.model import OplmForMaskedLM
from oplm.model.evo_modules import EVO_AA_TO_INDEX, EVO_AA_TOKEN_IDS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from oplm.model import OplmTokenizerFast

__all__ = [
    "SUPPORTED_BRANCH_SCORINGS",
    "SUPPORTED_TREE_METHODS",
    "BranchTransition",
    "evaluate_branch_substitutions",
    "evaluate_tree_recovery",
    "load_branch_transitions",
    "load_tree_recovery_families",
    "main",
    "neighbor_joining",
    "normalized_rf_distance",
    "patristic_distance_matrix",
    "tree_bipartitions",
]

SUPPORTED_BRANCH_SCORINGS: tuple[str, ...] = ("ctmc", "wt_marginals")
SUPPORTED_TREE_METHODS: tuple[str, ...] = (
    "ctmc_divergence",
    "embedding_evo_cosine",
    "embedding_mlm_cosine",
    "hamming_jc",
)

_MIN_RATE = 1e-12
_GAP_CHARS = frozenset("-.")
_PEINT_HEADER_RE = re.compile(r"^\d+\s+transitions?$", re.IGNORECASE)
_ALIGNMENT_SUFFIXES: tuple[str, ...] = (".a3m", ".a3m.gz", ".fasta", ".fa", ".fasta.gz", ".fa.gz")
_TREE_SUFFIXES: tuple[str, ...] = (".nwk", ".treefile")
_PARQUET_SUFFIXES = frozenset({".parquet", ".parq", ".pq"})
_MIN_JC_IDENTITY = 0.05
_DEFAULT_T_MIN = 0.005


@dataclass(frozen=True)
class BranchTransition:
    """Single ancestor-to-descendant evolutionary branch transition.

    Attributes:
        branch_id: Unique identifier for the branch transition.
        parent_seq: Ancestral (parent) amino-acid sequence.
        child_seq: Descendant (child) amino-acid sequence.
        branch_length: Non-negative phylogenetic branch length ``Delta t``.
        family_id: Optional protein family identifier.
    """

    branch_id: str
    parent_seq: str
    child_seq: str
    branch_length: float
    family_id: str = ""


def _resolve_device(model: Any, device: torch.device | None) -> torch.device:
    if device is not None:
        return device
    first_param = next(iter(model.parameters()), None)
    return first_param.device if first_param is not None else torch.device("cpu")


def _validate_positive_batch_size(batch_size: int) -> int:
    if isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1; got {batch_size!r}.")
    return int(batch_size)


def _validate_branch_length(value: Any, *, context: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"branch_length must be numeric, got bool ({context}).")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid branch_length {value!r} ({context}).") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"branch_length must be finite and >= 0; got {parsed!r} ({context}).")
    return parsed


def _parse_transition_mapping(
    raw: Mapping[str, Any], idx: int, *, source: Path
) -> BranchTransition:
    for required in ("parent_seq", "child_seq", "branch_length"):
        if required not in raw or raw[required] is None:
            raise ValueError(f"Missing required field {required!r} at row {idx} in {source}.")
    family_id = "" if raw.get("family_id") is None else str(raw["family_id"])
    raw_branch_id = raw.get("branch_id")
    if raw_branch_id is None or str(raw_branch_id) == "":
        branch_id = f"{family_id}:{idx}" if family_id else f"branch_{idx}"
    else:
        branch_id = str(raw_branch_id)
    branch_length = _validate_branch_length(raw["branch_length"], context=f"{source}:{idx}")
    return BranchTransition(
        branch_id=branch_id,
        parent_seq=str(raw["parent_seq"]).strip(),
        child_seq=str(raw["child_seq"]).strip(),
        branch_length=branch_length,
        family_id=family_id,
    )


def _parse_peint_txt_file(path: Path, *, limit: int | None) -> list[BranchTransition]:
    stem = path.stem
    family_id = stem.rsplit("__", 1)[-1] if "__" in stem else stem
    transitions: list[BranchTransition] = []
    saw_content = False

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if not saw_content and _PEINT_HEADER_RE.match(line):
            saw_content = True
            continue
        saw_content = True
        tokens = line.split()
        if len(tokens) != 3:
            raise ValueError(
                f"Expected 3 whitespace-separated tokens '<parent> <child> <t>' at "
                f"{path}:{line_no}; got {len(tokens)}."
            )
        parent_seq, child_seq, raw_len = tokens
        branch_length = _validate_branch_length(raw_len, context=f"{path}:{line_no}")
        idx = len(transitions)
        transitions.append(
            BranchTransition(
                branch_id=f"{family_id}:{idx}",
                parent_seq=parent_seq,
                child_seq=child_seq,
                branch_length=branch_length,
                family_id=family_id,
            )
        )
        if limit is not None and len(transitions) >= limit:
            break
    return transitions


def load_branch_transitions(
    path: Path,
    *,
    max_branches: int | None = None,
) -> list[BranchTransition]:
    """Load ancestor-to-descendant branch transitions from text, JSON/JSONL, or Parquet.

    Supports:
    - PEINT ``zenodo_meta`` ``.txt`` file or directory of ``.txt`` files (optional
      first header line ``<N> transitions`` followed by ``<parent> <child> <t>``
      rows; ``family_id`` is taken after the last ``__`` in the file stem).
    - JSON (list or ``{"transitions": [...]}``), JSONL, or Parquet manifests with
      columns ``parent_seq``, ``child_seq``, ``branch_length``, and optional
      ``branch_id`` / ``family_id``.

    Args:
        path: Input file or directory path.
        max_branches: Optional maximum number of transitions to return.

    Returns:
        List of parsed :class:`BranchTransition` records.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the format is unsupported or a record is malformed.
    """
    if max_branches is not None and (isinstance(max_branches, bool) or max_branches < 0):
        raise ValueError(f"max_branches must be >= 0 or None; got {max_branches!r}.")
    if not path.exists():
        raise FileNotFoundError(f"Branch transitions path not found: {path}")
    if max_branches == 0:
        return []

    if path.is_dir():
        txt_files = sorted(p for p in path.rglob("*.txt") if p.is_file())
        if not txt_files:
            raise ValueError(f"No .txt transition files found in directory: {path}")
        collected: list[BranchTransition] = []
        for txt_path in txt_files:
            remaining = None if max_branches is None else max_branches - len(collected)
            if remaining is not None and remaining <= 0:
                break
            collected.extend(_parse_peint_txt_file(txt_path, limit=remaining))
        return collected

    suffix = path.suffix.lower()
    if suffix == ".txt":
        return _parse_peint_txt_file(path, limit=max_branches)

    if suffix in (".json", ".jsonl"):
        text = path.read_text(encoding="utf-8")
        if suffix == ".jsonl":
            raw_rows: Any = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            payload = json.loads(text)
            raw_rows = (
                payload["transitions"]
                if isinstance(payload, dict) and "transitions" in payload
                else payload
            )
        if not isinstance(raw_rows, list):
            raise ValueError(f"Unsupported branch transitions manifest format in {path}.")
        if max_branches is not None:
            raw_rows = raw_rows[:max_branches]
        parsed: list[BranchTransition] = []
        for idx, row in enumerate(raw_rows):
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at row {idx} in {path}.")
            parsed.append(_parse_transition_mapping(cast("dict[str, Any]", row), idx, source=path))
        return parsed

    if suffix in _PARQUET_SUFFIXES:
        table = pq.read_table(path)
        required = {"parent_seq", "child_seq", "branch_length"}
        missing = required - set(table.column_names)
        if missing:
            raise ValueError(
                f"Parquet manifest {path} is missing required columns: {sorted(missing)}."
            )
        if max_branches is not None:
            table = table.slice(0, max_branches)
        rows = table.to_pylist()
        return [_parse_transition_mapping(row, idx, source=path) for idx, row in enumerate(rows)]

    raise ValueError(f"Unsupported branch transitions format: {path}")


def _clean_branch_pair(parent_seq: str, child_seq: str) -> tuple[str, str] | None:
    """Return equal-length ungapped ``(parent, child)`` or ``None`` for indel/identical pairs."""
    p = parent_seq.strip().upper()
    c = child_seq.strip().upper()
    if not p or not c:
        return None
    if len(p) != len(c):
        return None

    has_gap = any(ch in _GAP_CHARS for ch in p) or any(ch in _GAP_CHARS for ch in c)
    if has_gap:
        p_chars: list[str] = []
        c_chars: list[str] = []
        for ch_p, ch_c in zip(p, c, strict=True):
            p_gap = ch_p in _GAP_CHARS
            c_gap = ch_c in _GAP_CHARS
            if p_gap != c_gap:
                # Single-sided gap in an aligned pair is an indel, not a pure substitution.
                return None
            if not p_gap:
                p_chars.append(ch_p)
                c_chars.append(ch_c)
        p = "".join(p_chars)
        c = "".join(c_chars)
        if not p:
            return None

    if p == c:
        return None
    return p, c


def _autocast_ctx(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _forward_rate_arrays_with_times(
    sequences: Sequence[str],
    evo_times: Sequence[float],
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    device: torch.device,
    max_seq_len: int,
) -> list[_CachedRateLogArrays]:
    first_t = float(evo_times[0])
    if all(math.isclose(float(t), first_t, rel_tol=0.0, abs_tol=1e-12) for t in evo_times):
        return _forward_rate_arrays(sequences, model, tokenizer, device, first_t, max_seq_len)

    tok_batch = tokenize_and_pad(sequences, tokenizer, max_length=max_seq_len + 2)
    input_ids = tok_batch["input_ids"].to(device=device, dtype=torch.long)
    attention_mask = tok_batch["attention_mask"].to(device=device, dtype=torch.long)
    t_col = torch.tensor(evo_times, device=device, dtype=torch.float32).unsqueeze(-1)
    evo_time = attention_mask.to(dtype=torch.float32) * t_col

    with torch.no_grad(), _autocast_ctx(device):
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


def _forward_mlm_aa_log_probs(
    sequences: Sequence[str],
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    device: torch.device,
    max_seq_len: int,
) -> list[np.ndarray]:
    tok_batch = tokenize_and_pad(sequences, tokenizer, max_length=max_seq_len + 2)
    input_ids = tok_batch["input_ids"].to(device=device, dtype=torch.long)
    attention_mask = tok_batch["attention_mask"].to(device=device, dtype=torch.long)
    aa_ids = torch.tensor(EVO_AA_TOKEN_IDS, device=device, dtype=torch.long)

    with torch.no_grad(), _autocast_ctx(device):
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            evo_time=None,
        )
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        aa_lp = log_probs.index_select(dim=-1, index=aa_ids)

    aa_lp_np = aa_lp.detach().cpu().numpy().astype(np.float64)
    return [aa_lp_np[row_idx, 1 : len(seq) + 1] for row_idx, seq in enumerate(sequences)]


def _score_branch_arrays(
    parent_seq: str,
    child_seq: str,
    *,
    site_scores: np.ndarray,
    joint_scores: np.ndarray,
    cond_log_probs: np.ndarray,
    rate_ratio: float | None,
) -> dict[str, float | None]:
    seq_len = len(parent_seq)
    wt_indices = np.array([_require_aa_index(ch) for ch in parent_seq], dtype=np.int64)
    obs_pairs: list[tuple[int, int]] = []
    site_labels = np.zeros(seq_len, dtype=np.float64)
    obs_mask = np.zeros((seq_len, 20), dtype=np.float64)

    for pos, (wt_ch, mut_ch) in enumerate(zip(parent_seq, child_seq, strict=True)):
        if wt_ch != mut_ch:
            mut_idx = _require_aa_index(mut_ch)
            obs_pairs.append((pos, mut_idx))
            site_labels[pos] = 1.0
            obs_mask[pos, mut_idx] = 1.0

    n_obs = len(obs_pairs)
    site_auroc: float | None = None
    if 0 < int(site_labels.sum()) < seq_len:
        site_auroc = roc_auc_score(site_labels, site_scores)

    valid_mask = np.ones((seq_len, 20), dtype=bool)
    valid_mask[np.arange(seq_len), wt_indices] = False
    scores_19l = joint_scores[valid_mask]
    labels_19l = obs_mask[valid_mask]

    next_sub_auroc: float | None = None
    if 0 < int(labels_19l.sum()) < labels_19l.size:
        next_sub_auroc = roc_auc_score(labels_19l, scores_19l)

    obs_scores = scores_19l[labels_19l == 1.0]
    neg_scores = scores_19l[labels_19l == 0.0]
    if neg_scores.size == 0:
        next_sub_mrr: float | None = 1.0
    else:
        neg_sorted = np.sort(neg_scores)
        n_le = np.searchsorted(neg_sorted, obs_scores, side="right")
        n_lt = np.searchsorted(neg_sorted, obs_scores, side="left")
        n_gt = neg_sorted.size - n_le
        n_eq = n_le - n_lt
        ranks = 1.0 + n_gt + 0.5 * n_eq
        next_sub_mrr = float(np.mean(1.0 / ranks))

    desc_order = np.argsort(-scores_19l, kind="stable")
    top_10_hits = float(labels_19l[desc_order[: min(10, labels_19l.size)]].sum())
    top_50_hits = float(labels_19l[desc_order[: min(50, labels_19l.size)]].sum())

    top1_correct = 0
    nll_sum = 0.0
    nll_count = 0
    for pos, mut_idx in obs_pairs:
        row_lp = cond_log_probs[pos].copy()
        row_lp[wt_indices[pos]] = -np.inf
        if int(np.argmax(row_lp)) == mut_idx:
            top1_correct += 1
        lp_val = float(row_lp[mut_idx])
        if math.isfinite(lp_val):
            nll_sum += -lp_val
            nll_count += 1

    return {
        "site_mutation_auroc": site_auroc,
        "next_sub_auroc": next_sub_auroc,
        "next_sub_mrr": next_sub_mrr,
        "top_10_recall": float(top_10_hits / n_obs),
        "top_50_recall": float(top_50_hits / n_obs),
        "aa_given_site_top1_acc": float(top1_correct / n_obs),
        "aa_given_site_nll": float(nll_sum / nll_count) if nll_count > 0 else None,
        "expected_vs_observed_rate_ratio": rate_ratio,
    }


def _mean_finite(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(sum(clean) / len(clean)) if clean else None


def evaluate_branch_substitutions(
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    transitions: Sequence[BranchTransition],
    *,
    scoring: str = "ctmc",
    batch_size: int = 32,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate Pinion-style ancestral branch substitution ranking metrics.

    Args:
        model: ``OplmForMaskedLM`` (requires ``evo_enabled=True`` for ``scoring="ctmc"``).
        tokenizer: Canonical :class:`~oplm.model.OplmTokenizerFast`.
        transitions: Sequence of :class:`BranchTransition` records.
        scoring: ``"ctmc"`` (Mode 1b instantaneous rates at ``max(t, evo_t_min)``) or
            ``"wt_marginals"`` (base MLM ``evo_time=None`` wild-type marginal LLRs).
        batch_size: Number of parent sequences per batched forward pass.
        device: Optional torch device override.

    Returns:
        Dictionary of macro-averaged branch metrics and explicit skip counters.

    Raises:
        ValueError: If ``scoring`` is unknown, ``batch_size < 1``, or ``ctmc`` is
            requested on a non-evo model.
    """
    if scoring not in SUPPORTED_BRANCH_SCORINGS:
        raise ValueError(
            f"Unsupported scoring mode {scoring!r}; expected one of {SUPPORTED_BRANCH_SCORINGS}."
        )
    batch_size = _validate_positive_batch_size(batch_size)
    if scoring == "ctmc" and not getattr(model.config, "evo_enabled", False):
        raise ValueError("scoring='ctmc' requires evo_enabled=True on model.config.")

    resolved_device = _resolve_device(model, device)
    max_seq_len = int(getattr(model.config, "max_position_embeddings", 2048)) - 2
    t_min = float(getattr(model.config, "evo_t_min", _DEFAULT_T_MIN))
    if scoring == "ctmc" and (not math.isfinite(t_min) or t_min <= 0.0):
        raise ValueError(f"model.config.evo_t_min must be finite and > 0; got {t_min!r}.")

    n_skipped_indel_or_identical = 0
    n_skipped_too_long = 0
    n_skipped_non_canonical = 0
    n_clamped_branch_length = 0

    scorable: list[tuple[BranchTransition, str, str, float]] = []
    for tr in transitions:
        branch_len = _validate_branch_length(tr.branch_length, context=tr.branch_id)
        cleaned = _clean_branch_pair(tr.parent_seq, tr.child_seq)
        if cleaned is None:
            n_skipped_indel_or_identical += 1
            continue
        parent_seq, child_seq = cleaned
        if len(parent_seq) > max_seq_len:
            n_skipped_too_long += 1
            continue
        try:
            for ch in parent_seq:
                _require_aa_index(ch)
            for ch in child_seq:
                _require_aa_index(ch)
        except ValueError:
            n_skipped_non_canonical += 1
            continue
        t_eff = branch_len
        if scoring == "ctmc" and branch_len < t_min:
            t_eff = t_min
            n_clamped_branch_length += 1
        scorable.append((tr, parent_seq, child_seq, t_eff))

    metric_keys = (
        "site_mutation_auroc",
        "next_sub_auroc",
        "next_sub_mrr",
        "top_10_recall",
        "top_50_recall",
        "aa_given_site_top1_acc",
        "aa_given_site_nll",
        "expected_vs_observed_rate_ratio",
    )
    metric_lists: dict[str, list[float | None]] = {key: [] for key in metric_keys}

    for start in range(0, len(scorable), batch_size):
        chunk = scorable[start : start + batch_size]
        chunk_parents = [item[1] for item in chunk]
        chunk_times = [item[3] for item in chunk]

        if scoring == "ctmc":
            rate_list = _forward_rate_arrays_with_times(
                chunk_parents, chunk_times, model, tokenizer, resolved_device, max_seq_len
            )
            for (_, parent_seq, child_seq, t_eff), rates in zip(chunk, rate_list, strict=True):
                sub_rate = np.exp(rates.log_sub_rate)
                joint_log_rate = rates.log_sub_rate[:, None] + rates.sub_log_probs
                n_obs = sum(1 for a, b in zip(parent_seq, child_seq, strict=True) if a != b)
                rate_ratio = float(t_eff * sub_rate.sum() / n_obs)
                branch_metrics = _score_branch_arrays(
                    parent_seq,
                    child_seq,
                    site_scores=sub_rate,
                    joint_scores=joint_log_rate,
                    cond_log_probs=rates.sub_log_probs,
                    rate_ratio=rate_ratio,
                )
                for key in metric_keys:
                    metric_lists[key].append(branch_metrics[key])
        else:
            aa_lp_list = _forward_mlm_aa_log_probs(
                chunk_parents, model, tokenizer, resolved_device, max_seq_len
            )
            for (_, parent_seq, child_seq, _), pos_lp in zip(chunk, aa_lp_list, strict=True):
                seq_len = len(parent_seq)
                wt_idx = np.array([_require_aa_index(ch) for ch in parent_seq], dtype=np.int64)
                wt_lp = pos_lp[np.arange(seq_len), wt_idx]
                site_scores = 1.0 - np.exp(wt_lp)
                joint_scores = pos_lp - wt_lp[:, None]

                cond_lp = pos_lp.copy()
                cond_lp[np.arange(seq_len), wt_idx] = -np.inf
                max_lp = np.max(cond_lp, axis=1, keepdims=True)
                lse = max_lp + np.log(np.sum(np.exp(cond_lp - max_lp), axis=1, keepdims=True))
                cond_lp = cond_lp - lse

                branch_metrics = _score_branch_arrays(
                    parent_seq,
                    child_seq,
                    site_scores=site_scores,
                    joint_scores=joint_scores,
                    cond_log_probs=cond_lp,
                    rate_ratio=None,
                )
                for key in metric_keys:
                    metric_lists[key].append(branch_metrics[key])

    summary: dict[str, Any] = {
        "scoring": scoring,
        "n_total": len(transitions),
        "n_scored": len(scorable),
        "n_skipped_indel_or_identical": n_skipped_indel_or_identical,
        "n_skipped_too_long": n_skipped_too_long,
        "n_skipped_non_canonical": n_skipped_non_canonical,
        "n_clamped_branch_length": n_clamped_branch_length,
        "t_min_used": t_min if scoring == "ctmc" else None,
    }
    for key in metric_keys:
        summary[key] = _mean_finite(metric_lists[key])
    return summary


def _collect_tree_leaves(tree: TreeNode) -> set[str]:
    leaves: set[str] = set()

    def _walk(node: TreeNode) -> None:
        if not node.children:
            if not node.name:
                raise ValueError("Leaf node must have a non-empty name.")
            if node.name in leaves:
                raise ValueError(f"Duplicate leaf name {node.name!r} in tree.")
            leaves.add(node.name)
            return
        for child in node.children:
            _walk(child)

    _walk(tree)
    return leaves


def patristic_distance_matrix(tree: TreeNode, leaf_names: Sequence[str]) -> np.ndarray:
    """Compute exact pairwise patristic (shortest-path) distances between leaves.

    Args:
        tree: Root :class:`TreeNode` of the phylogenetic tree.
        leaf_names: Ordered leaf labels defining rows and columns of the output matrix.

    Returns:
        Symmetric ``(M, M)`` ``np.float64`` matrix with zero diagonal.

    Raises:
        ValueError: If leaf labels are empty/duplicated or missing from ``tree``, or if
            any branch length is negative or non-finite.
    """
    n_req = len(leaf_names)
    if len(set(leaf_names)) != n_req:
        raise ValueError("leaf_names must not contain duplicates.")

    adj: list[list[tuple[int, float]]] = []
    leaf_to_node_id: dict[str, int] = {}

    def _build(node: TreeNode) -> int:
        node_id = len(adj)
        adj.append([])
        if not node.children:
            if not node.name:
                raise ValueError("Leaf node must have a non-empty name.")
            if node.name in leaf_to_node_id:
                raise ValueError(f"Duplicate leaf name {node.name!r} in tree.")
            leaf_to_node_id[node.name] = node_id
            return node_id
        for child in node.children:
            if not math.isfinite(child.branch_length) or child.branch_length < 0.0:
                raise ValueError(
                    f"Branch length must be finite and >= 0; got {child.branch_length!r}."
                )
            child_id = _build(child)
            weight = float(child.branch_length)
            adj[node_id].append((child_id, weight))
            adj[child_id].append((node_id, weight))
        return node_id

    _build(tree)
    missing = [name for name in leaf_names if name not in leaf_to_node_id]
    if missing:
        raise ValueError(f"Leaves not found in tree: {missing}.")

    if n_req == 0:
        return np.zeros((0, 0), dtype=np.float64)

    req_ids = [leaf_to_node_id[name] for name in leaf_names]
    dist_mat = np.zeros((n_req, n_req), dtype=np.float64)
    n_nodes = len(adj)

    for row_idx, start_id in enumerate(req_ids):
        dists = [-1.0] * n_nodes
        dists[start_id] = 0.0
        stack = [start_id]
        while stack:
            cur = stack.pop()
            cur_d = dists[cur]
            for nxt, weight in adj[cur]:
                if dists[nxt] < 0.0:
                    dists[nxt] = cur_d + weight
                    stack.append(nxt)
        for col_idx in range(row_idx + 1, n_req):
            d_val = dists[req_ids[col_idx]]
            dist_mat[row_idx, col_idx] = d_val
            dist_mat[col_idx, row_idx] = d_val

    return dist_mat


def _with_branch_length(node: TreeNode, branch_length: float) -> TreeNode:
    clamped = 0.0 if branch_length <= 0.0 else float(branch_length)
    return TreeNode(name=node.name, branch_length=clamped, children=node.children)


def neighbor_joining(dist_matrix: np.ndarray, leaf_names: Sequence[str]) -> TreeNode:
    """Reconstruct an unrooted phylogenetic tree via Saitou-Nei Neighbor-Joining.

    Negative intermediate branch lengths are clamped to ``0.0``.

    Args:
        dist_matrix: Symmetric ``(M, M)`` distance matrix with ``M >= 2``.
        leaf_names: Sequence of ``M`` distinct non-empty leaf names.

    Returns:
        Root :class:`TreeNode` representing the reconstructed tree.

    Raises:
        ValueError: If inputs are non-square, asymmetric, non-finite, have fewer than
            2 leaves, or have empty/duplicate leaf names.
    """
    d_in = np.asarray(dist_matrix, dtype=np.float64)
    if d_in.ndim != 2 or d_in.shape[0] != d_in.shape[1]:
        raise ValueError(f"dist_matrix must be a square 2-D array; got shape {d_in.shape}.")
    n_leaves = d_in.shape[0]
    if n_leaves < 2:
        raise ValueError(f"neighbor_joining requires at least 2 leaves; got {n_leaves}.")
    if len(leaf_names) != n_leaves:
        raise ValueError(
            f"leaf_names length ({len(leaf_names)}) must match dist_matrix size ({n_leaves})."
        )
    if any(not name for name in leaf_names):
        raise ValueError("leaf_names must not contain empty strings.")
    if len(set(leaf_names)) != n_leaves:
        raise ValueError("leaf_names must not contain duplicates.")
    if not np.isfinite(d_in).all():
        raise ValueError("dist_matrix must contain only finite values.")
    if not np.allclose(d_in, d_in.T, atol=1e-6):
        raise ValueError("dist_matrix must be symmetric.")

    d_cur = 0.5 * (d_in + d_in.T)
    np.fill_diagonal(d_cur, 0.0)
    active_nodes: list[TreeNode] = [TreeNode(name=name, branch_length=0.0) for name in leaf_names]

    while len(active_nodes) > 2:
        n = len(active_nodes)
        row_sums = d_cur.sum(axis=1)
        q_mat = (n - 2) * d_cur - row_sums[:, None] - row_sums[None, :]
        triu_i, triu_j = np.triu_indices(n, k=1)
        best_flat = int(np.argmin(q_mat[triu_i, triu_j]))
        i = int(triu_i[best_flat])
        j = int(triu_j[best_flat])

        d_ij = float(d_cur[i, j])
        delta = float((row_sums[i] - row_sums[j]) / (n - 2))
        len_i = max(0.0, 0.5 * (d_ij + delta))
        len_j = max(0.0, 0.5 * (d_ij - delta))

        merged = TreeNode(
            name="",
            branch_length=0.0,
            children=(
                _with_branch_length(active_nodes[i], len_i),
                _with_branch_length(active_nodes[j], len_j),
            ),
        )

        keep = [idx for idx in range(n) if idx not in (i, j)]
        new_size = n - 1
        d_next = np.zeros((new_size, new_size), dtype=np.float64)
        for new_a, old_a in enumerate(keep):
            for new_b in range(new_a + 1, new_size - 1):
                old_b = keep[new_b]
                d_next[new_a, new_b] = d_cur[old_a, old_b]
                d_next[new_b, new_a] = d_cur[old_a, old_b]
            d_uk = 0.5 * float(d_cur[i, old_a] + d_cur[j, old_a] - d_ij)
            d_next[new_a, new_size - 1] = d_uk
            d_next[new_size - 1, new_a] = d_uk

        active_nodes = [active_nodes[idx] for idx in keep] + [merged]
        d_cur = d_next

    final_dist = max(0.0, float(d_cur[0, 1]))
    return TreeNode(
        name="",
        branch_length=0.0,
        children=(
            _with_branch_length(active_nodes[0], 0.5 * final_dist),
            _with_branch_length(active_nodes[1], 0.5 * final_dist),
        ),
    )


def tree_bipartitions(tree: TreeNode) -> set[frozenset[str]]:
    """Return canonical non-trivial unrooted bipartitions of a tree.

    Trivial 1-leaf and full-leaf splits are excluded. Each split is canonicalized
    to the smaller side (or the side containing the lexicographically smallest leaf
    on an equal-size tie).

    Args:
        tree: Root :class:`TreeNode`.

    Returns:
        Set of canonical ``frozenset[str]`` splits (empty when ``M <= 3``).
    """
    all_leaves = _collect_tree_leaves(tree)
    n_leaves = len(all_leaves)
    if n_leaves <= 3:
        return set()

    splits: set[frozenset[str]] = set()

    def _walk(node: TreeNode, *, is_root: bool) -> frozenset[str]:
        if not node.children:
            return frozenset((node.name,))
        subset: set[str] = set()
        for child in node.children:
            subset.update(_walk(child, is_root=False))
        if not is_root and 1 < len(subset) < n_leaves - 1:
            comp = all_leaves - subset
            if len(subset) < len(comp):
                splits.add(frozenset(subset))
            elif len(comp) < len(subset):
                splits.add(frozenset(comp))
            else:
                splits.add(frozenset(subset if min(subset) < min(comp) else comp))
        return frozenset(subset)

    _walk(tree, is_root=True)
    return splits


def normalized_rf_distance(tree_a: TreeNode, tree_b: TreeNode) -> float:
    """Compute the normalized Robinson-Foulds topology distance in ``[0, 1]``.

    Returns ``0.0`` when both trees contain no non-trivial splits (e.g. ``M <= 3``
    or star topologies). Raises ``ValueError`` if leaf sets differ.
    """
    leaves_a = _collect_tree_leaves(tree_a)
    leaves_b = _collect_tree_leaves(tree_b)
    if leaves_a != leaves_b:
        only_a = sorted(leaves_a - leaves_b)
        only_b = sorted(leaves_b - leaves_a)
        raise ValueError(
            f"Tree leaf sets do not match (only_in_a={only_a[:5]}, only_in_b={only_b[:5]})."
        )
    splits_a = tree_bipartitions(tree_a)
    splits_b = tree_bipartitions(tree_b)
    denom = len(splits_a) + len(splits_b)
    if denom == 0:
        return 0.0
    return float(len(splits_a ^ splits_b) / denom)


def _read_fasta_records(path: Path) -> list[tuple[str, str]]:
    is_a3m = path.name.lower().endswith((".a3m", ".a3m.gz"))
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None and chunks:
                    records.append((header, "".join(chunks).replace(".", "-").upper()))
                header = line[1:].strip()
                chunks = []
            elif header is not None:
                if is_a3m:
                    line = "".join(ch for ch in line if not ch.islower())
                chunks.append(line)
    if header is not None and chunks:
        records.append((header, "".join(chunks).replace(".", "-").upper()))
    return records


def _map_records_to_leaves(
    records: Sequence[tuple[str, str]],
    leaf_names: Sequence[str],
) -> dict[str, str]:
    exact_map: dict[str, str] = {}
    token_map: dict[str, str] = {}
    stem_map: dict[str, str] = {}
    for header, seq in records:
        exact_map.setdefault(header, seq)
        if header:
            first_token = header.split()[0]
            token_map.setdefault(first_token, seq)
            stem_map.setdefault(Path(first_token).stem, seq)

    mapped: dict[str, str] = {}
    for leaf in leaf_names:
        if leaf in exact_map:
            mapped[leaf] = exact_map[leaf]
        elif leaf in token_map:
            mapped[leaf] = token_map[leaf]
        elif leaf in stem_map:
            mapped[leaf] = stem_map[leaf]
    return mapped


def load_tree_recovery_families(
    path: Path,
    *,
    max_families: int | None = None,
) -> list[dict[str, Any]]:
    """Load tree-recovery families from a JSON/JSONL manifest or tree+alignment directory.

    Directory mode matches sibling ``<family_id>.{nwk,treefile}`` and
    ``<family_id>.{a3m,a3m.gz,fasta,fa,fasta.gz,fa.gz}`` files, stripping lowercase
    insertions from ``.a3m`` files and matching FASTA headers to Newick leaf labels
    by exact header, first whitespace token, or ``Path(token).stem``.

    Args:
        path: Manifest file or directory path.
        max_families: Optional maximum number of families to return.

    Returns:
        List of dicts ``{"family_id": str, "newick": str, "leaf_sequences": dict[str, str]}``.
    """
    if max_families is not None and (isinstance(max_families, bool) or max_families < 0):
        raise ValueError(f"max_families must be >= 0 or None; got {max_families!r}.")
    if not path.exists():
        raise FileNotFoundError(f"Tree recovery path not found: {path}")
    if max_families == 0:
        return []

    families: list[dict[str, Any]] = []
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix not in (".json", ".jsonl"):
            raise ValueError(f"Unsupported tree recovery manifest format: {path}")
        text = path.read_text(encoding="utf-8")
        if suffix == ".jsonl":
            raw_items: Any = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            payload = json.loads(text)
            raw_items = (
                payload["families"]
                if isinstance(payload, dict) and "families" in payload
                else payload
            )
        if not isinstance(raw_items, list):
            raise ValueError(f"Unsupported tree recovery manifest structure in {path}.")
        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                raise ValueError(f"Expected object at row {idx} in {path}.")
            item_map = cast("dict[str, Any]", item)
            for required in ("family_id", "newick", "leaf_sequences"):
                if required not in item_map:
                    raise ValueError(f"Missing required field {required!r} at row {idx} in {path}.")
            leaf_seqs = item_map["leaf_sequences"]
            if not isinstance(leaf_seqs, dict):
                raise ValueError(f"leaf_sequences must be a mapping at row {idx} in {path}.")
            families.append(
                {
                    "family_id": str(item_map["family_id"]),
                    "newick": str(item_map["newick"]),
                    "leaf_sequences": {str(k): str(v) for k, v in leaf_seqs.items()},
                }
            )
            if max_families is not None and len(families) >= max_families:
                break
        return families

    tree_files = sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in _TREE_SUFFIXES
    )
    for tree_path in tree_files:
        family_id = tree_path.stem
        aln_path: Path | None = None
        for aln_suffix in _ALIGNMENT_SUFFIXES:
            candidate = tree_path.parent / f"{family_id}{aln_suffix}"
            if candidate.is_file():
                aln_path = candidate
                break
        if aln_path is None:
            continue
        newick_text = tree_path.read_text(encoding="utf-8").strip()
        if not newick_text:
            raise ValueError(f"Empty Newick file: {tree_path}")
        tree = parse_newick(newick_text)
        leaf_names = sorted(_collect_tree_leaves(tree))
        records = _read_fasta_records(aln_path)
        mapped = _map_records_to_leaves(records, leaf_names)
        if len(mapped) < 2:
            continue
        families.append(
            {
                "family_id": family_id,
                "newick": newick_text,
                "leaf_sequences": mapped,
            }
        )
        if max_families is not None and len(families) >= max_families:
            break
    return families


def _aligned_pair_edits(seq_u: str, seq_v: str) -> _AlignedEdits:
    """Build exact ``_AlignedEdits`` from two equal-length aligned sequences in ``O(L)``."""
    subs: list[tuple[int, int, str, str]] = []
    dels: list[tuple[int, int, str]] = []
    ins: list[tuple[int, int, str]] = []

    pos_u = 0
    pos_v = 0
    del_start: int | None = None
    del_slot_v = 0
    del_chars: list[str] = []
    ins_slot_u = 0
    ins_start: int | None = None
    ins_chars: list[str] = []

    def _flush_del() -> None:
        nonlocal del_start
        if del_start is not None:
            dels.append((del_start, del_slot_v, "".join(del_chars)))
            del_start = None
            del_chars.clear()

    def _flush_ins() -> None:
        nonlocal ins_start
        if ins_start is not None:
            ins.append((ins_slot_u, ins_start, "".join(ins_chars)))
            ins_start = None
            ins_chars.clear()

    for ch_u, ch_v in zip(seq_u, seq_v, strict=True):
        gap_u = ch_u in _GAP_CHARS
        gap_v = ch_v in _GAP_CHARS
        if gap_u and gap_v:
            continue
        if not gap_u and not gap_v:
            _flush_del()
            _flush_ins()
            if ch_u != ch_v:
                subs.append((pos_u, pos_v, ch_u, ch_v))
            pos_u += 1
            pos_v += 1
        elif gap_v:
            _flush_ins()
            if del_start is None:
                del_start = pos_u
                del_slot_v = pos_v
            del_chars.append(ch_u)
            pos_u += 1
        else:
            _flush_del()
            if ins_start is None:
                ins_slot_u = pos_u
                ins_start = pos_v
            ins_chars.append(ch_v)
            pos_v += 1

    _flush_del()
    _flush_ins()
    return _AlignedEdits(subs=subs, dels=dels, ins=ins)


def _directional_log_rate(edits: _AlignedEdits, src_rates: _CachedRateLogArrays) -> float:
    log_fwd = 0.0
    for pos_wt, _, _, mut_aa in edits.subs:
        mut_idx = _require_aa_index(mut_aa)
        log_fwd += float(src_rates.log_sub_rate[pos_wt]) + float(
            src_rates.sub_log_probs[pos_wt, mut_idx]
        )
    for pos_wt, _, deleted_seq in edits.dels:
        k = len(deleted_seq)
        log_fwd += float(src_rates.log_del_rate[pos_wt : pos_wt + k].sum())
    for slot_wt, _, inserted_seq in edits.ins:
        k = len(inserted_seq)
        aa_indices = [_require_aa_index(aa) for aa in inserted_seq]
        log_fwd += k * float(src_rates.log_ins_rate[slot_wt]) + float(
            src_rates.ins_log_probs[slot_wt, aa_indices].sum()
        )
    return log_fwd


def _reverse_edits(edits: _AlignedEdits) -> _AlignedEdits:
    return _AlignedEdits(
        subs=[(pos_mut, pos_wt, mut_aa, wt_aa) for pos_wt, pos_mut, wt_aa, mut_aa in edits.subs],
        dels=[(pos_mut, slot_wt, ins_seq) for slot_wt, pos_mut, ins_seq in edits.ins],
        ins=[(slot_mut, pos_wt, del_seq) for pos_wt, slot_mut, del_seq in edits.dels],
    )


def _ctmc_distance_matrix(
    raw_seqs: Sequence[str],
    ungapped_seqs: Sequence[str],
    rates_list: Sequence[_CachedRateLogArrays],
    *,
    is_aligned: bool,
) -> np.ndarray:
    n_leaves = len(ungapped_seqs)
    dist_mat = np.zeros((n_leaves, n_leaves), dtype=np.float64)
    for u in range(n_leaves):
        seq_u = ungapped_seqs[u]
        rates_u = rates_list[u]
        for v in range(u + 1, n_leaves):
            seq_v = ungapped_seqs[v]
            if seq_u == seq_v:
                continue
            edits = (
                _aligned_pair_edits(raw_seqs[u], raw_seqs[v])
                if is_aligned
                else _extract_aligned_edits(seq_u, seq_v)
            )
            log_fwd = _directional_log_rate(edits, rates_u)
            log_rev = _directional_log_rate(_reverse_edits(edits), rates_list[v])
            avg_len = 0.5 * (len(seq_u) + len(seq_v))
            cost = max(0.0, -0.5 * (log_fwd + log_rev) / avg_len)
            dist_mat[u, v] = cost
            dist_mat[v, u] = cost
    return dist_mat


def _forward_leaf_embeddings(
    sequences: Sequence[str],
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    device: torch.device,
    max_seq_len: int,
    *,
    batch_size: int,
    evo_time_val: float | None,
) -> np.ndarray:
    pooled_rows: list[np.ndarray] = []
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start : start + batch_size]
        tok_batch = tokenize_and_pad(chunk, tokenizer, max_length=max_seq_len + 2)
        input_ids = tok_batch["input_ids"].to(device=device, dtype=torch.long)
        attention_mask = tok_batch["attention_mask"].to(device=device, dtype=torch.long)
        evo_time = (
            attention_mask.to(dtype=torch.float32) * float(evo_time_val)
            if evo_time_val is not None
            else None
        )

        with torch.no_grad(), _autocast_ctx(device):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                evo_time=evo_time,
                output_hidden_states=True,
            )
            hidden_states = (
                outputs["hidden_states"] if isinstance(outputs, dict) else outputs.hidden_states
            )
            if hidden_states is None:
                raise RuntimeError(
                    "Model returned hidden_states=None with output_hidden_states=True."
                )
            last_hidden = hidden_states[-1].detach().float().cpu().numpy()

        for row_idx, seq in enumerate(chunk):
            pooled_rows.append(last_hidden[row_idx, 1 : len(seq) + 1].mean(axis=0))

    return np.stack(pooled_rows, axis=0).astype(np.float64, copy=False)


def _cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    unit = embeddings / safe_norms
    sim = unit @ unit.T
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    return 0.5 * (dist + dist.T)


def _hamming_jc_distance_matrix(
    raw_seqs: Sequence[str],
    ungapped_seqs: Sequence[str],
    *,
    is_aligned: bool,
) -> np.ndarray:
    n_leaves = len(ungapped_seqs)
    dist_mat = np.zeros((n_leaves, n_leaves), dtype=np.float64)
    for u in range(n_leaves):
        for v in range(u + 1, n_leaves):
            if ungapped_seqs[u] == ungapped_seqs[v]:
                continue
            if is_aligned:
                n_cols = 0
                n_match = 0
                for ch_u, ch_v in zip(raw_seqs[u], raw_seqs[v], strict=True):
                    gap_u = ch_u in _GAP_CHARS
                    gap_v = ch_v in _GAP_CHARS
                    if gap_u and gap_v:
                        continue
                    n_cols += 1
                    if ch_u == ch_v:
                        n_match += 1
                seq_id = (n_match / n_cols) if n_cols > 0 else 1.0
            else:
                edits = _extract_aligned_edits(ungapped_seqs[u], ungapped_seqs[v])
                n_subs = len(edits.subs)
                n_del = sum(len(s) for _, _, s in edits.dels)
                n_ins = sum(len(s) for _, _, s in edits.ins)
                aln_len = 0.5 * (len(ungapped_seqs[u]) + len(ungapped_seqs[v]) + n_del + n_ins)
                n_match = max(0.0, aln_len - n_subs - n_del - n_ins)
                seq_id = (n_match / aln_len) if aln_len > 0.0 else 1.0
            d_val = max(0.0, -math.log(max(seq_id, _MIN_JC_IDENTITY)))
            dist_mat[u, v] = d_val
            dist_mat[v, u] = d_val
    return dist_mat


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 2 or b.size < 2:
        return None
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = math.sqrt(float((a_c * a_c).sum()) * float((b_c * b_c).sum()))
    if denom == 0.0:
        return None
    return float((a_c * b_c).sum() / denom)


def _score_distance_matrix(
    true_tree: TreeNode,
    true_dist: np.ndarray,
    pred_dist: np.ndarray,
    leaf_names: Sequence[str],
) -> dict[str, float | None]:
    triu_i, triu_j = np.triu_indices(len(leaf_names), k=1)
    true_vec = true_dist[triu_i, triu_j]
    pred_vec = pred_dist[triu_i, triu_j]

    spearman: float | None
    try:
        spearman = spearman_corr(true_vec, pred_vec)
    except ValueError:
        spearman = None
    pearson = _pearson_corr(true_vec, pred_vec)

    if len(leaf_names) < 4:
        nrf: float | None = None
        split_recovery: float | None = None
    else:
        pred_tree = neighbor_joining(pred_dist, leaf_names)
        nrf = normalized_rf_distance(true_tree, pred_tree)
        split_recovery = float(1.0 - nrf)
    return {
        "patristic_spearman": spearman,
        "patristic_pearson": pearson,
        "normalized_rf": nrf,
        "split_recovery": split_recovery,
    }


def _prune_tree_to_leaves(tree: TreeNode, keep: set[str]) -> TreeNode:
    """Restrict ``tree`` to ``keep`` leaves while preserving exact pairwise patristic distances."""

    def _prune(node: TreeNode) -> TreeNode | None:
        if not node.children:
            return node if node.name in keep else None
        kept_children: list[TreeNode] = []
        for child in node.children:
            pruned = _prune(child)
            if pruned is not None:
                kept_children.append(pruned)
        if not kept_children:
            return None
        if len(kept_children) == 1:
            only = kept_children[0]
            return TreeNode(
                name=only.name,
                branch_length=node.branch_length + only.branch_length,
                children=only.children,
            )
        return TreeNode(
            name=node.name,
            branch_length=node.branch_length,
            children=tuple(kept_children),
        )

    pruned_root = _prune(tree)
    if pruned_root is None:
        raise ValueError("No leaves retained after pruning tree to available leaf sequences.")
    return pruned_root


def evaluate_tree_recovery(
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    families: Sequence[Mapping[str, Any]],
    *,
    methods: Sequence[str] = SUPPORTED_TREE_METHODS,
    t_probe: float = 0.3,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate PHYLA-style distance correlation and NJ topology recovery across families.

    Every neural method runs strictly ``O(M)`` leaf forward passes per family (one batched
    pass per chunk of leaves, cached across all ``C(M, 2)`` pairs).

    Args:
        model: ``OplmForMaskedLM`` checkpoint.
        tokenizer: Canonical :class:`~oplm.model.OplmTokenizerFast`.
        families: Sequence of dicts containing ``family_id``, ``newick``, and
            ``leaf_sequences`` (``{leaf_name: seq}``).
        methods: Subset of :data:`SUPPORTED_TREE_METHODS`.
        t_probe: Positive evolutionary probe time for ``ctmc_divergence`` and
            ``embedding_evo_cosine``.
        batch_size: Number of leaf sequences per batched forward pass.
        device: Optional torch device override.

    Returns:
        Dictionary with per-method macro-averaged metrics and per-family breakdowns.
    """
    if not methods:
        raise ValueError("methods must be non-empty.")
    unknown = [m for m in methods if m not in SUPPORTED_TREE_METHODS]
    if unknown:
        raise ValueError(
            f"Unsupported tree-recovery methods {unknown}; expected subset of "
            f"{SUPPORTED_TREE_METHODS}."
        )
    if not math.isfinite(t_probe) or t_probe <= 0.0:
        raise ValueError(f"t_probe must be finite and > 0; got {t_probe!r}.")
    batch_size = _validate_positive_batch_size(batch_size)

    needs_evo = any(m in ("ctmc_divergence", "embedding_evo_cosine") for m in methods)
    if needs_evo and not getattr(model.config, "evo_enabled", False):
        raise ValueError(
            "ctmc_divergence and embedding_evo_cosine require evo_enabled=True on model.config."
        )

    resolved_device = _resolve_device(model, device)
    max_seq_len = int(getattr(model.config, "max_position_embeddings", 2048)) - 2
    dedup_methods = tuple(dict.fromkeys(methods))

    method_records: dict[str, list[dict[str, float | None]]] = {m: [] for m in dedup_methods}
    method_skipped_non_canonical: dict[str, int] = dict.fromkeys(dedup_methods, 0)
    per_family: list[dict[str, Any]] = []
    n_families_skipped = 0

    for fam in families:
        family_id = str(fam["family_id"])
        tree = parse_newick(str(fam["newick"]))
        tree_leaves = _collect_tree_leaves(tree)
        raw_leaf_map = {str(k): str(v).strip().upper() for k, v in fam["leaf_sequences"].items()}

        leaf_names: list[str] = []
        raw_seqs: list[str] = []
        ungapped_seqs: list[str] = []
        for leaf in sorted(tree_leaves):
            if leaf not in raw_leaf_map:
                continue
            raw_seq = raw_leaf_map[leaf].replace(".", "-")
            ungapped = raw_seq.replace("-", "")
            if not ungapped or len(ungapped) > max_seq_len:
                continue
            leaf_names.append(leaf)
            raw_seqs.append(raw_seq)
            ungapped_seqs.append(ungapped)

        if len(leaf_names) < 3:
            n_families_skipped += 1
            continue

        keep_set = set(leaf_names)
        eval_tree = tree if keep_set == tree_leaves else _prune_tree_to_leaves(tree, keep_set)
        true_dist = patristic_distance_matrix(eval_tree, leaf_names)
        is_aligned = len({len(s) for s in raw_seqs}) == 1
        has_non_canonical = any(ch not in EVO_AA_TO_INDEX for s in ungapped_seqs for ch in s)

        fam_entry: dict[str, Any] = {
            "family_id": family_id,
            "n_leaves": len(leaf_names),
            "methods": {},
        }

        for method in dedup_methods:
            if method == "ctmc_divergence":
                if has_non_canonical:
                    method_skipped_non_canonical[method] += 1
                    continue
                cached_rates: list[_CachedRateLogArrays] = []
                for start in range(0, len(ungapped_seqs), batch_size):
                    chunk = ungapped_seqs[start : start + batch_size]
                    cached_rates.extend(
                        _forward_rate_arrays(
                            chunk, model, tokenizer, resolved_device, float(t_probe), max_seq_len
                        )
                    )
                pred_dist = _ctmc_distance_matrix(
                    raw_seqs, ungapped_seqs, cached_rates, is_aligned=is_aligned
                )
            elif method == "embedding_evo_cosine":
                embs = _forward_leaf_embeddings(
                    ungapped_seqs,
                    model,
                    tokenizer,
                    resolved_device,
                    max_seq_len,
                    batch_size=batch_size,
                    evo_time_val=float(t_probe),
                )
                pred_dist = _cosine_distance_matrix(embs)
            elif method == "embedding_mlm_cosine":
                embs = _forward_leaf_embeddings(
                    ungapped_seqs,
                    model,
                    tokenizer,
                    resolved_device,
                    max_seq_len,
                    batch_size=batch_size,
                    evo_time_val=None,
                )
                pred_dist = _cosine_distance_matrix(embs)
            else:  # method == "hamming_jc"
                pred_dist = _hamming_jc_distance_matrix(
                    raw_seqs, ungapped_seqs, is_aligned=is_aligned
                )

            scores = _score_distance_matrix(eval_tree, true_dist, pred_dist, leaf_names)
            fam_entry["methods"][method] = scores
            method_records[method].append(scores)

        per_family.append(fam_entry)

    methods_summary: dict[str, Any] = {}
    for method in dedup_methods:
        recs = method_records[method]
        methods_summary[method] = {
            "n_families": len(recs),
            "n_skipped_non_canonical": method_skipped_non_canonical[method],
            "patristic_spearman": _mean_finite([r["patristic_spearman"] for r in recs]),
            "patristic_pearson": _mean_finite([r["patristic_pearson"] for r in recs]),
            "normalized_rf": _mean_finite([r["normalized_rf"] for r in recs]),
            "split_recovery": _mean_finite([r["split_recovery"] for r in recs]),
        }

    return {
        "t_probe": float(t_probe),
        "n_families_total": len(families),
        "n_families_scored": len(per_family),
        "n_families_skipped": n_families_skipped,
        "methods": methods_summary,
        "families": per_family,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.evo_eval.phylogeny",
        description="Pinion branch substitution ranking and PHYLA tree recovery evaluations.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    branches = subparsers.add_parser(
        "branches", help="Score ancestral branch substitutions (Pinion-style)."
    )
    branches.add_argument("--checkpoint", type=Path, required=True, help="HF checkpoint directory.")
    branches.add_argument(
        "--transitions-path",
        type=Path,
        required=True,
        help="Path to PEINT .txt file/dir, JSON, JSONL, or Parquet branch transitions.",
    )
    branches.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    branches.add_argument(
        "--scoring",
        choices=SUPPORTED_BRANCH_SCORINGS,
        default="ctmc",
        help="Scoring mode: ctmc or wt_marginals.",
    )
    branches.add_argument("--batch-size", type=int, default=32)
    branches.add_argument("--max-branches", type=int, default=None)
    branches.add_argument("--device", type=str, default=None)

    trees = subparsers.add_parser(
        "trees", help="Evaluate distance correlation and NJ topology recovery (PHYLA-style)."
    )
    trees.add_argument("--checkpoint", type=Path, required=True, help="HF checkpoint directory.")
    trees.add_argument(
        "--trees-path",
        type=Path,
        required=True,
        help="Path to JSON/JSONL manifest or directory of .nwk/.treefile + .a3m/.fasta files.",
    )
    trees.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    trees.add_argument(
        "--methods",
        type=str,
        default=",".join(SUPPORTED_TREE_METHODS),
        help="Comma-separated tree-recovery methods.",
    )
    trees.add_argument("--t-probe", type=float, default=0.3)
    trees.add_argument("--batch-size", type=int, default=32)
    trees.add_argument("--max-families", type=int, default=None)
    trees.add_argument("--device", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for phylogenetic branch substitution and tree recovery evals."""
    args = _build_arg_parser().parse_args(argv)
    resolved_device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = OplmForMaskedLM.from_pretrained(str(args.checkpoint)).to(resolved_device).eval()
    tokenizer = get_tokenizer()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "branches":
        transitions = load_branch_transitions(args.transitions_path, max_branches=args.max_branches)
        report = evaluate_branch_substitutions(
            model,
            tokenizer,
            transitions,
            scoring=args.scoring,
            batch_size=args.batch_size,
            device=resolved_device,
        )
        out_path = args.out_dir / "branches_summary.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0

    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    families = load_tree_recovery_families(args.trees_path, max_families=args.max_families)
    report = evaluate_tree_recovery(
        model,
        tokenizer,
        families,
        methods=methods,
        t_probe=args.t_probe,
        batch_size=args.batch_size,
        device=resolved_device,
    )
    out_path = args.out_dir / "trees_summary.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
