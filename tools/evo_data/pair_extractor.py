"""Layer 2 unified CPU evolutionary pair extractor for OPLM.evo."""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import signal
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tools.evo_data.alignment import align_pair, compute_lg_distance
from tools.evo_data.holdouts import run_mmseqs_screen
from tools.evo_data.schemas import (
    BIT_STRUCTURE,
    BIT_TRROSETTA,
    BIT_UNIREF_EVAL,
    DIVERGENCE_BINS,
    MAX_DISTANCE_T,
    MAX_INDEL_FRAC,
    MAX_INDEL_LEN,
    MAX_SEQ_LEN,
    MIN_DISTANCE_T,
    MIN_RECIPROCAL_COV,
    MIN_SEQ_LEN,
    PAIR_SCHEMA,
    canonicalize_pair,
    divergence_bin,
    is_valid_protein,
    parse_a3m_text,
    shard_bucket,
    unalign_a3m_seq,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class SourceBudget:
    """Per-source candidate proposal and superfamily retention budget."""

    canonical_source: str
    max_proposals: int
    c30_cap: int


SOURCE_PRESETS: dict[str, SourceBudget] = {
    "trrosetta": SourceBudget(canonical_source="trrosetta", max_proposals=1500, c30_cap=1000),
    "openproteinset": SourceBudget(
        canonical_source="openproteinset", max_proposals=300, c30_cap=200
    ),
    "uniref50_pilot": SourceBudget(canonical_source="uniref50", max_proposals=64, c30_cap=128),
    "uniref50": SourceBudget(canonical_source="uniref50", max_proposals=24, c30_cap=128),
    "uniref50_val": SourceBudget(canonical_source="uniref50", max_proposals=64, c30_cap=32),
    "uniref50_test": SourceBudget(canonical_source="uniref50", max_proposals=64, c30_cap=32),
}

_CANONICAL_SOURCES: frozenset[str] = frozenset({"trrosetta", "openproteinset", "uniref50"})
_EVAL_SOURCES: frozenset[str] = frozenset({"uniref50_val", "uniref50_test"})
_SHARD_FILE_RE = re.compile(r"^shard-(\d+)\.parquet$")

_REQUIRED_HOLDOUT_SCREENS: tuple[tuple[str, float, float, int], ...] = (
    ("bit0_exemplars.fa", 0.30, 0.50, 1),
    ("bit0_leaves95.fa", 0.70, 0.80, 0),
    ("bit1_struct.fa", 0.30, 0.50, 1),
    ("bit2_uniref.fa", 0.70, 0.80, 0),
)
_BIT3_HOLDOUT_SCREENS: tuple[tuple[str, float, float, int], ...] = (
    ("bit3_evo_val.fa", 0.30, 0.50, 1),
    ("bit3_evo_test.fa", 0.30, 0.50, 1),
)


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] {msg}", flush=True)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _resolve_canonical_source(source: str) -> str:
    """Map a preset or canonical source name into ``PAIR_SCHEMA.source``."""
    if source in SOURCE_PRESETS:
        return SOURCE_PRESETS[source].canonical_source
    if source in _CANONICAL_SOURCES:
        return source
    raise ValueError(f"Unsupported source: {source!r}")


def _deterministic_rng(seed: int, key: str) -> random.Random:
    """Create a deterministic ``random.Random`` seeded from ``(seed, key)``."""
    digest = hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _extract_match_columns(a3m_seq: str) -> str:
    """Keep uppercase match-column residues and ``-`` gaps, stripping insertions/pads."""
    return "".join(ch for ch in a3m_seq if ch == "-" or ("A" <= ch <= "Z"))


def _infer_db_source(canonical_source: str, id_a: str, id_b: str) -> str:
    """Infer ``PAIR_SCHEMA.db_source`` from canonical source and original A3M headers."""
    if canonical_source in ("trrosetta", "openproteinset"):
        return "hhblits"
    a_env = id_a.startswith("envdb:")
    b_env = id_b.startswith("envdb:")
    if a_env and b_env:
        return "envdb"
    if a_env or b_env:
        return "uniref30+envdb"
    return "uniref30"


def _sample_pairs_between(
    group_a: Sequence[tuple[str, str]],
    group_b: Sequence[tuple[str, str]],
    *,
    same_group: bool,
    limit: int,
    rng: random.Random,
) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    """Sample up to ``limit`` distinct pairs without full O(N^2) enumeration on large MSAs."""
    if limit <= 0:
        return []

    if same_group:
        n = len(group_a)
        if n < 2:
            return []
        total_possible = (n * (n - 1)) // 2
        if total_possible <= max(limit * 4, 512):
            all_pairs = [(group_a[i], group_a[j]) for i in range(n) for j in range(i + 1, n)]
            rng.shuffle(all_pairs)
            return all_pairs[:limit]

        target = min(limit, total_possible)
        seen_idx: set[tuple[int, int]] = set()
        sampled: list[tuple[tuple[str, str], tuple[str, str]]] = []
        max_attempts = target * 16
        attempts = 0
        while len(sampled) < target and attempts < max_attempts:
            attempts += 1
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i == j:
                continue
            pair_key = (i, j) if i < j else (j, i)
            if pair_key in seen_idx:
                continue
            seen_idx.add(pair_key)
            sampled.append((group_a[pair_key[0]], group_a[pair_key[1]]))
        return sampled

    na = len(group_a)
    nb = len(group_b)
    if na == 0 or nb == 0:
        return []
    total_possible = na * nb
    if total_possible <= max(limit * 4, 512):
        all_pairs = [(a, b) for a in group_a for b in group_b]
        rng.shuffle(all_pairs)
        return all_pairs[:limit]

    target = min(limit, total_possible)
    seen_cross: set[tuple[int, int]] = set()
    sampled = []
    max_attempts = target * 16
    attempts = 0
    while len(sampled) < target and attempts < max_attempts:
        attempts += 1
        i = rng.randrange(na)
        j = rng.randrange(nb)
        if (i, j) in seen_cross:
            continue
        seen_cross.add((i, j))
        sampled.append((group_a[i], group_b[j]))
    return sampled


def _interleave_pools(
    pools: Sequence[Sequence[tuple[tuple[str, str], tuple[str, str]]]],
    limit: int,
) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    """Round-robin across ``pools`` up to ``limit`` items."""
    if limit <= 0 or not pools:
        return []
    cursors = [0] * len(pools)
    out: list[tuple[tuple[str, str], tuple[str, str]]] = []
    while len(out) < limit:
        made_progress = False
        for idx, pool in enumerate(pools):
            pos = cursors[idx]
            if pos < len(pool):
                out.append(pool[pos])
                cursors[idx] = pos + 1
                made_progress = True
                if len(out) == limit:
                    break
        if not made_progress:
            break
    return out


def propose_candidates(
    a3m_text: str,
    *,
    max_proposals: int,
    rng: random.Random,
    source: str,
) -> list[tuple[str, str, str, str, str]]:
    """Propose stratified query-anchored and leaf-leaf sequence pairs from one A3M MSA.

    Unaligns each record via :func:`unalign_a3m_seq` (retaining former lowercase
    insertions), removes sequences failing :func:`is_valid_protein`, deduplicates
    identical unaligned sequences, stratifies homologs across crude A3M match-column
    identity buckets (``80-99%``, ``50-80%``, ``20-50%``, plus ``<20%`` twilight fallback),
    and combines query-anchored with leaf-leaf candidate pairs.

    Args:
        a3m_text: Raw A3M alignment text (record 0 treated as query).
        max_proposals: Maximum number of candidate pairs to emit.
        rng: Random number generator controlling deterministic sampling.
        source: Source preset or canonical source name.

    Returns:
        List of ``(id_a, seq_a, id_b, seq_b, db_source)`` tuples.
    """
    canonical_source = _resolve_canonical_source(source)
    if max_proposals < 0:
        raise ValueError(f"max_proposals must be >= 0, got {max_proposals}")
    if max_proposals == 0:
        return []

    records = parse_a3m_text(a3m_text)
    if len(records) < 2:
        return []

    q_id, q_raw = records[0]
    q_match = _extract_match_columns(q_raw)
    q_non_gap = sum(1 for ch in q_match if ch != "-")
    q_seq = unalign_a3m_seq(q_raw)
    q_valid = is_valid_protein(q_seq, min_len=MIN_SEQ_LEN, max_len=MAX_SEQ_LEN)
    q_entry: tuple[str, str] | None = (q_id, q_seq) if q_valid else None

    seen_seqs: set[str] = {q_seq} if q_valid else set()
    b_high: list[tuple[str, str]] = []
    b_mid: list[tuple[str, str]] = []
    b_low: list[tuple[str, str]] = []
    b_twilight: list[tuple[str, str]] = []

    for h_id, h_raw in records[1:]:
        h_seq = unalign_a3m_seq(h_raw)
        if not is_valid_protein(h_seq, min_len=MIN_SEQ_LEN, max_len=MAX_SEQ_LEN):
            continue
        if h_seq in seen_seqs:
            continue
        seen_seqs.add(h_seq)

        if q_non_gap == 0:
            crude_id = 0.0
        else:
            h_match = _extract_match_columns(h_raw)
            matches = sum(
                1 for qc, hc in zip(q_match, h_match, strict=False) if qc != "-" and qc == hc
            )
            crude_id = matches / q_non_gap

        entry = (h_id, h_seq)
        if crude_id >= 0.80:
            b_high.append(entry)
        elif crude_id >= 0.50:
            b_mid.append(entry)
        elif crude_id >= 0.20:
            b_low.append(entry)
        else:
            b_twilight.append(entry)

    for bucket in (b_high, b_mid, b_low, b_twilight):
        rng.shuffle(bucket)

    qa_high: list[tuple[tuple[str, str], tuple[str, str]]] = (
        [(q_entry, h) for h in b_high] if q_entry is not None else []
    )
    qa_mid: list[tuple[tuple[str, str], tuple[str, str]]] = (
        [(q_entry, h) for h in b_mid] if q_entry is not None else []
    )
    qa_low: list[tuple[tuple[str, str], tuple[str, str]]] = (
        [(q_entry, h) for h in b_low] if q_entry is not None else []
    )
    qa_twi: list[tuple[tuple[str, str], tuple[str, str]]] = (
        [(q_entry, h) for h in b_twilight] if q_entry is not None else []
    )

    ll_high = _sample_pairs_between(b_high, b_high, same_group=True, limit=max_proposals, rng=rng)
    ll_mid = _interleave_pools(
        [
            _sample_pairs_between(b_mid, b_mid, same_group=True, limit=max_proposals, rng=rng),
            _sample_pairs_between(b_high, b_mid, same_group=False, limit=max_proposals, rng=rng),
        ],
        max_proposals,
    )
    ll_low = _interleave_pools(
        [
            _sample_pairs_between(b_low, b_low, same_group=True, limit=max_proposals, rng=rng),
            _sample_pairs_between(b_high, b_low, same_group=False, limit=max_proposals, rng=rng),
            _sample_pairs_between(b_mid, b_low, same_group=False, limit=max_proposals, rng=rng),
        ],
        max_proposals,
    )
    non_twilight = [*b_high, *b_mid, *b_low]
    ll_twi = _interleave_pools(
        [
            _sample_pairs_between(
                b_twilight, non_twilight, same_group=False, limit=max_proposals, rng=rng
            ),
            _sample_pairs_between(
                b_twilight, b_twilight, same_group=True, limit=max_proposals, rng=rng
            ),
        ],
        max_proposals,
    )

    qa_primary_ordered = _interleave_pools([qa_high, qa_mid, qa_low], max_proposals)
    ll_primary_ordered = _interleave_pools([ll_high, ll_mid, ll_low], max_proposals)

    has_any_ll = bool(ll_primary_ordered or ll_twi)
    qa_quota = (max_proposals + 1) // 2 if (q_entry is not None and has_any_ll) else max_proposals

    chosen: list[tuple[tuple[str, str], tuple[str, str]]] = []
    seen_pair_keys: set[tuple[str, str]] = set()

    def _extend_unique(
        items: Iterable[tuple[tuple[str, str], tuple[str, str]]], limit: int
    ) -> None:
        for (id_a, seq_a), (id_b, seq_b) in items:
            if len(chosen) >= limit:
                break
            if seq_a == seq_b:
                continue
            key = (seq_a, seq_b) if seq_a <= seq_b else (seq_b, seq_a)
            if key in seen_pair_keys:
                continue
            seen_pair_keys.add(key)
            chosen.append(((id_a, seq_a), (id_b, seq_b)))

    _extend_unique(qa_primary_ordered, min(qa_quota, max_proposals))
    _extend_unique(ll_primary_ordered, max_proposals)
    if len(chosen) < max_proposals:
        _extend_unique(qa_primary_ordered, max_proposals)
    if len(chosen) < max_proposals:
        _extend_unique(_interleave_pools([qa_twi, ll_twi], max_proposals), max_proposals)

    return [
        (id_a, seq_a, id_b, seq_b, _infer_db_source(canonical_source, id_a, id_b))
        for (id_a, seq_a), (id_b, seq_b) in chosen
    ]


def _bin_balanced_cap(
    records: Sequence[dict[str, Any]],
    *,
    cap: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Subsample ``records`` up to ``cap`` via round-robin water-filling across divergence bins."""
    if cap <= 0:
        return []
    if len(records) <= cap:
        return list(records)

    buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in DIVERGENCE_BINS}
    for rec in records:
        buckets[divergence_bin(float(rec["distance_t"]))].append(rec)

    for b in DIVERGENCE_BINS:
        buckets[b].sort(key=lambda r: str(r["pair_id"]))
        rng.shuffle(buckets[b])

    bin_order = list(DIVERGENCE_BINS)
    rng.shuffle(bin_order)
    cursors = {b: 0 for b in DIVERGENCE_BINS}
    picked: list[dict[str, Any]] = []
    while len(picked) < cap:
        made_progress = False
        for b in bin_order:
            idx = cursors[b]
            if idx < len(buckets[b]):
                picked.append(buckets[b][idx])
                cursors[b] = idx + 1
                made_progress = True
                if len(picked) == cap:
                    break
        if not made_progress:
            break
    return picked


def extract_pairs_from_msa(
    family_id: str,
    c30_cluster_id: str,
    source: str,
    a3m_text: str,
    *,
    max_proposals: int,
    max_retained: int,
    seed: int,
    align_backend: str = "auto",
) -> list[dict[str, Any]]:
    """Extract, align, filter, and canonicalize clean evolutionary pairs from one A3M MSA.

    Args:
        family_id: Source MSA query / family identifier.
        c30_cluster_id: 30%-identity superfamily cluster identifier.
        source: Source preset or canonical source name.
        a3m_text: Raw A3M alignment text.
        max_proposals: Maximum candidate pairs proposed before alignment.
        max_retained: Maximum pairs retained per MSA after filtering.
        seed: Random seed for deterministic proposal and capping.
        align_backend: Alignment backend passed to :func:`align_pair`.

    Returns:
        List of dictionaries matching all columns of :data:`PAIR_SCHEMA`.
    """
    canonical_source = _resolve_canonical_source(source)
    if max_proposals < 0:
        raise ValueError(f"max_proposals must be >= 0, got {max_proposals}")
    if max_retained < 0:
        raise ValueError(f"max_retained must be >= 0, got {max_retained}")
    if max_proposals == 0 or max_retained == 0:
        return []

    c30_id = c30_cluster_id or family_id
    rng = _deterministic_rng(seed, f"propose:{family_id}")
    candidates = propose_candidates(
        a3m_text,
        max_proposals=max_proposals,
        rng=rng,
        source=source,
    )
    if not candidates:
        return []

    extracted: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()

    for _id_a, seq_a, _id_b, seq_b, db_source in candidates:
        res = align_pair(seq_a, seq_b, backend=align_backend)
        stats = res.stats
        if stats.cov_a < MIN_RECIPROCAL_COV or stats.cov_b < MIN_RECIPROCAL_COV:
            continue
        if stats.max_indel_len > MAX_INDEL_LEN:
            continue
        if (stats.n_ins + stats.n_del) / max(len(seq_a), len(seq_b)) > MAX_INDEL_FRAC:
            continue
        if stats.n_sub + stats.n_ins + stats.n_del < 1:
            continue

        distance_t_raw = compute_lg_distance(seq_a, seq_b, res.cigar)
        # Round to float32 before bounds/bin checks so Arrow serialization never crosses boundaries.
        distance_t = float(np.float32(distance_t_raw))
        if not (MIN_DISTANCE_T <= distance_t <= MAX_DISTANCE_T):
            continue

        canon_a, canon_b, canon_cigar, pair_id = canonicalize_pair(seq_a, seq_b, res.cigar)
        if pair_id in seen_pair_ids:
            continue
        seen_pair_ids.add(pair_id)

        swapped = seq_b < seq_a
        n_ins = stats.n_del if swapped else stats.n_ins
        n_del = stats.n_ins if swapped else stats.n_del

        extracted.append(
            {
                "pair_id": pair_id,
                "seq_a": canon_a,
                "seq_b": canon_b,
                "cigar": canon_cigar,
                "distance_t": distance_t,
                "seq_identity": float(np.float32(stats.seq_identity)),
                "n_sub": int(stats.n_sub),
                "n_ins": int(n_ins),
                "n_del": int(n_del),
                "max_indel_len": int(stats.max_indel_len),
                "family_id": family_id,
                "c30_cluster_id": c30_id,
                "source": canonical_source,
                "db_source": db_source,
            }
        )

    if len(extracted) > max_retained:
        cap_rng = _deterministic_rng(seed, f"retain:{family_id}")
        extracted = _bin_balanced_cap(extracted, cap=max_retained, rng=cap_rng)
    return extracted


def dedup_and_cap_pairs(
    records: Iterable[dict[str, Any]],
    *,
    c30_cap: int,
    exclude_pair_ids: set[str] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deduplicate pairs globally, subtract higher-priority IDs, and cap per ``c30_cluster_id``.

    Args:
        records: Iterable of pair dictionaries containing at least ``pair_id``,
            ``c30_cluster_id``, and ``distance_t``.
        c30_cap: Maximum pairs retained per ``c30_cluster_id`` (bin-balanced across
            ``short`` / ``medium`` / ``deep``).
        exclude_pair_ids: Optional set of ``pair_id`` strings to subtract upfront.
        seed: Random seed for deterministic bin-balanced capping.

    Returns:
        Deduplicated and capped list of pair records in deterministic order.
    """
    if c30_cap < 0:
        raise ValueError(f"c30_cap must be >= 0, got {c30_cap}")
    if c30_cap == 0:
        return []

    seen_pair_ids: set[str] = set()
    by_c30: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        pid = str(rec["pair_id"])
        if exclude_pair_ids is not None and pid in exclude_pair_ids:
            continue
        if pid in seen_pair_ids:
            continue
        seen_pair_ids.add(pid)
        c30_id = str(rec["c30_cluster_id"])
        by_c30[c30_id].append(rec)

    out: list[dict[str, Any]] = []
    for c30_id in sorted(by_c30):
        group = by_c30[c30_id]
        group.sort(key=lambda r: str(r["pair_id"]))
        if len(group) <= c30_cap:
            out.extend(group)
        else:
            cluster_rng = _deterministic_rng(seed, f"c30:{c30_id}")
            capped = _bin_balanced_cap(group, cap=c30_cap, rng=cluster_rng)
            capped.sort(key=lambda r: str(r["pair_id"]))
            out.extend(capped)
    return out


def filter_pairs_by_endpoint_hits(
    pairs: Sequence[dict[str, Any]],
    hit_seq_ids: set[str],
    seq_to_id: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Drop every pair where either ``seq_a`` or ``seq_b`` maps to a hit ID in ``hit_seq_ids``.

    Args:
        pairs: Input pair records containing ``seq_a`` and ``seq_b``.
        hit_seq_ids: Set of temporary endpoint FASTA IDs that matched holdouts.
        seq_to_id: Mapping from endpoint amino-acid sequence to FASTA ID.

    Returns:
        Filtered list of pairs with neither endpoint in ``hit_seq_ids``.
    """
    if not hit_seq_ids:
        return list(pairs)

    kept: list[dict[str, Any]] = []
    for pair in pairs:
        id_a = seq_to_id.get(str(pair["seq_a"]))
        id_b = seq_to_id.get(str(pair["seq_b"]))
        if (id_a is not None and id_a in hit_seq_ids) or (id_b is not None and id_b in hit_seq_ids):
            continue
        kept.append(pair)
    return kept


def screen_pair_endpoints(
    pairs: Sequence[dict[str, Any]],
    holdout_dir: Path,
    *,
    mmseqs_bin: Path,
    threads: int,
    screen_bit3: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Screen all unique ``seq_a | seq_b`` endpoints against frozen Bits 0-3 holdout FASTAs.

    Args:
        pairs: Input pair dictionaries containing ``seq_a`` and ``seq_b``.
        holdout_dir: Directory containing frozen holdout FASTA files.
        mmseqs_bin: Path to the ``mmseqs`` executable.
        threads: CPU threads for MMseqs2 searches.
        screen_bit3: Whether to also screen against ``bit3_evo_{val,test}.fa``.

    Returns:
        Tuple ``(kept_pairs, stats)`` with per-screen hit counts.
    """
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    if not holdout_dir.is_dir():
        raise FileNotFoundError(f"holdout-dir not found: {holdout_dir}")

    screens = list(_REQUIRED_HOLDOUT_SCREENS)
    if screen_bit3:
        screens.extend(_BIT3_HOLDOUT_SCREENS)

    for fname, _, _, _ in screens:
        target_fa = holdout_dir / fname
        if not target_fa.is_file():
            raise FileNotFoundError(f"Required holdout FASTA not found: {target_fa}")

    if not pairs:
        return [], {
            "pairs_in": 0,
            "pairs_out": 0,
            "pairs_dropped": 0,
            "unique_endpoints": 0,
            "bit0_exemplars_hits": 0,
            "bit0_leaves95_hits": 0,
            "bit1_struct_hits": 0,
            "bit2_uniref_hits": 0,
            "bit3_val_hits": 0,
            "bit3_test_hits": 0,
            "total_hit_endpoints": 0,
        }

    unique_seqs = sorted({str(p["seq_a"]) for p in pairs} | {str(p["seq_b"]) for p in pairs})
    seq_to_id = {seq: f"ep_{idx:08d}" for idx, seq in enumerate(unique_seqs)}

    tmp_dir = Path(tempfile.mkdtemp(prefix="evo_endpoint_screen_"))
    try:
        query_fa = tmp_dir / "endpoints.fa"
        with query_fa.open("w", encoding="utf-8") as fh:
            for seq, ep_id in seq_to_id.items():
                fh.write(f">{ep_id}\n{seq}\n")

        hits_by_file: dict[str, set[str]] = {}
        all_hits: set[str] = set()
        for fname, min_seq_id, cov, cov_mode in screens:
            target_fa = holdout_dir / fname
            hits = run_mmseqs_screen(
                mmseqs_bin,
                query_fa,
                target_fa,
                tmp_dir,
                min_seq_id=min_seq_id,
                cov=cov,
                cov_mode=cov_mode,
                threads=threads,
                sensitivity=5.7,
            )
            hits_by_file[fname] = hits
            all_hits |= hits
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    kept = filter_pairs_by_endpoint_hits(pairs, all_hits, seq_to_id)
    stats: dict[str, int] = {
        "pairs_in": len(pairs),
        "pairs_out": len(kept),
        "pairs_dropped": len(pairs) - len(kept),
        "unique_endpoints": len(unique_seqs),
        "bit0_exemplars_hits": len(hits_by_file.get("bit0_exemplars.fa", set())),
        "bit0_leaves95_hits": len(hits_by_file.get("bit0_leaves95.fa", set())),
        "bit1_struct_hits": len(hits_by_file.get("bit1_struct.fa", set())),
        "bit2_uniref_hits": len(hits_by_file.get("bit2_uniref.fa", set())),
        "bit3_val_hits": len(hits_by_file.get("bit3_evo_val.fa", set())),
        "bit3_test_hits": len(hits_by_file.get("bit3_evo_test.fa", set())),
        "total_hit_endpoints": len(all_hits),
    }
    return kept, stats


def _pairs_to_arrow_table(records: Sequence[dict[str, Any]]) -> pa.Table:
    """Convert ordered pair dictionaries into an Arrow table matching ``PAIR_SCHEMA``."""
    return pa.table(
        {
            "pair_id": pa.array([str(r["pair_id"]) for r in records], type=pa.string()),
            "seq_a": pa.array([str(r["seq_a"]) for r in records], type=pa.string()),
            "seq_b": pa.array([str(r["seq_b"]) for r in records], type=pa.string()),
            "cigar": pa.array([str(r["cigar"]) for r in records], type=pa.string()),
            "distance_t": pa.array([float(r["distance_t"]) for r in records], type=pa.float32()),
            "seq_identity": pa.array(
                [float(r["seq_identity"]) for r in records], type=pa.float32()
            ),
            "n_sub": pa.array([int(r["n_sub"]) for r in records], type=pa.int32()),
            "n_ins": pa.array([int(r["n_ins"]) for r in records], type=pa.int32()),
            "n_del": pa.array([int(r["n_del"]) for r in records], type=pa.int32()),
            "max_indel_len": pa.array([int(r["max_indel_len"]) for r in records], type=pa.int32()),
            "family_id": pa.array([str(r["family_id"]) for r in records], type=pa.string()),
            "c30_cluster_id": pa.array(
                [str(r["c30_cluster_id"]) for r in records], type=pa.string()
            ),
            "source": pa.array([str(r["source"]) for r in records], type=pa.string()),
            "db_source": pa.array([str(r["db_source"]) for r in records], type=pa.string()),
        },
        schema=PAIR_SCHEMA,
    )


def _cleanup_stale_shards(bin_dir: Path, *, num_shards: int) -> None:
    """Remove leftover ``shard-*.parquet`` files with indices ``>= num_shards``."""
    if not bin_dir.is_dir():
        return
    for path in bin_dir.iterdir():
        match = _SHARD_FILE_RE.match(path.name)
        if match is not None and int(match.group(1)) >= num_shards:
            path.unlink(missing_ok=True)


def write_bin_sharded_pairs(
    pairs: Sequence[dict[str, Any]],
    out_dir: Path,
    *,
    pairs_per_shard: int = 250_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Partition pairs into ``{short,medium,deep}/shard-XXXXX.parquet`` zstd shards.

    Each non-empty divergence bin is partitioned via :func:`shard_bucket`, sorted within
    each shard by ``(digest, pair_id)``, and atomically written as zstd level-3 Parquet
    with ``row_group_size=10_000`` matching :data:`PAIR_SCHEMA`.

    Args:
        pairs: Sequence of pair records matching :data:`PAIR_SCHEMA`.
        out_dir: Output root directory for divergence-bin subdirectories.
        pairs_per_shard: Target maximum rows per shard file.
        seed: Hash seed passed to :func:`shard_bucket`.

    Returns:
        Summary dictionary of per-bin row and shard counts.
    """
    if pairs_per_shard < 1:
        raise ValueError(f"pairs_per_shard must be >= 1, got {pairs_per_shard}")

    out_dir.mkdir(parents=True, exist_ok=True)
    by_bin: dict[str, list[dict[str, Any]]] = {b: [] for b in DIVERGENCE_BINS}

    for rec in pairs:
        t_raw = float(rec["distance_t"])
        # Validate float64 bounds first, then route by the exact float32 value written to Parquet.
        bin_raw = divergence_bin(t_raw)
        t_f32 = float(np.float32(t_raw))
        bin_name = divergence_bin(t_f32) if MIN_DISTANCE_T <= t_f32 <= MAX_DISTANCE_T else bin_raw
        by_bin[bin_name].append(rec)

    bin_summaries: dict[str, dict[str, Any]] = {}
    for bin_name in DIVERGENCE_BINS:
        bin_pairs = by_bin[bin_name]
        bin_dir = out_dir / bin_name
        if not bin_pairs:
            _cleanup_stale_shards(bin_dir, num_shards=0)
            bin_summaries[bin_name] = {
                "rows": 0,
                "num_shards": 0,
                "shard_counts": [],
            }
            continue

        bin_dir.mkdir(parents=True, exist_ok=True)
        num_shards = max(1, math.ceil(len(bin_pairs) / pairs_per_shard))
        buckets: list[list[tuple[bytes, str, dict[str, Any]]]] = [[] for _ in range(num_shards)]

        for rec in bin_pairs:
            pid = str(rec["pair_id"])
            bucket, digest = shard_bucket(pid, num_shards, seed=seed)
            buckets[bucket].append((digest, pid, rec))

        shard_counts: list[int] = []
        for bucket_idx in range(num_shards):
            bucket_items = buckets[bucket_idx]
            bucket_items.sort(key=lambda item: (item[0], item[1]))
            ordered = [item[2] for item in bucket_items]
            table = _pairs_to_arrow_table(ordered)

            final_path = bin_dir / f"shard-{bucket_idx:05d}.parquet"
            tmp_path = bin_dir / f".{final_path.name}.tmp.{os.getpid()}"
            try:
                pq.write_table(
                    table,
                    tmp_path,
                    compression="zstd",
                    compression_level=3,
                    row_group_size=10_000,
                )
                tmp_path.replace(final_path)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise

            shard_counts.append(len(ordered))
            buckets[bucket_idx].clear()

        _cleanup_stale_shards(bin_dir, num_shards=num_shards)
        bin_summaries[bin_name] = {
            "rows": len(bin_pairs),
            "num_shards": num_shards,
            "shard_counts": shard_counts,
        }

    return {
        "total_rows": len(pairs),
        "pairs_per_shard": pairs_per_shard,
        "seed": seed,
        "out_dir": str(out_dir),
        "bins": bin_summaries,
    }


def iter_layer1_parquet_msas(
    input_dir: Path,
    *,
    allowed_seq_ids: set[str] | None = None,
    disallowed_flag_mask: int = 0xFFFF,
    min_depth: int = 2,
) -> Iterator[tuple[str, str, str]]:
    """Stream eligible ``(family_id, c30_cluster_id, msa_a3m)`` triples from Layer 1 Parquets.

    Args:
        input_dir: Directory containing Layer 1 ``MSA_SCHEMA`` ``*.parquet`` shards.
        allowed_seq_ids: Optional whitelist of ``sequence_id``s (for Bit 3 val/test splits).
        disallowed_flag_mask: Bitmask of holdout bits that disqualify a row.
        min_depth: Minimum ``msa_depth`` required (default ``2``).

    Yields:
        Tuples ``(sequence_id, c30_cluster_id, msa_a3m)`` sequentially per shard.
    """
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input-dir not found: {input_dir}")

    shards = [p for p in sorted(input_dir.glob("*.parquet")) if not p.name.startswith(".")]
    if not shards:
        raise FileNotFoundError(f"No Parquet shards found in {input_dir}")

    cols = ["sequence_id", "msa_a3m", "msa_depth", "c30_cluster_id", "holdout_flags"]
    for shard_path in shards:
        pf = pq.ParquetFile(shard_path)
        for batch in pf.iter_batches(batch_size=10_000, columns=cols):
            sids = batch.column("sequence_id").to_pylist()
            a3ms = batch.column("msa_a3m").to_pylist()
            depths = batch.column("msa_depth").to_pylist()
            c30s = batch.column("c30_cluster_id").to_pylist()
            flags = batch.column("holdout_flags").to_pylist()

            for sid, a3m_text, depth, c30_id, flag in zip(
                sids, a3ms, depths, c30s, flags, strict=True
            ):
                if sid is None or a3m_text is None:
                    continue
                seq_id = str(sid)
                if allowed_seq_ids is not None and seq_id not in allowed_seq_ids:
                    continue
                if int(depth) < min_depth:
                    continue
                if (int(flag) & disallowed_flag_mask) != 0:
                    continue
                c30 = str(c30_id) if c30_id else seq_id
                yield (seq_id, c30, str(a3m_text))


def iter_a3m_dir_msas(
    input_dir: Path,
    *,
    allowed_family_ids: set[str] | None = None,
) -> Iterator[tuple[str, str, str]]:
    """Recursively discover ``.a3m`` and ``.a3m.gz`` MSAs under ``input_dir``.

    Uses each file's unique relative stem (POSIX path without ``.a3m`` / ``.a3m.gz``)
    as both ``family_id`` and ``c30_cluster_id``.

    Args:
        input_dir: Root directory containing ``.a3m`` or ``.a3m.gz`` files.
        allowed_family_ids: Optional whitelist of relative-stem ``family_id``s.

    Yields:
        Tuples ``(family_id, family_id, a3m_text)`` in sorted path order.
    """
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input-dir not found: {input_dir}")

    paths = sorted(
        p
        for p in {*input_dir.rglob("*.a3m"), *input_dir.rglob("*.a3m.gz")}
        if p.is_file() and not p.name.startswith(".")
    )
    if not paths:
        raise FileNotFoundError(f"No .a3m or .a3m.gz files found in {input_dir}")

    seen_family_ids: set[str] = set()
    for path in paths:
        rel = path.relative_to(input_dir)
        rel_no_ext = (
            rel.with_name(rel.name[:-7]) if rel.name.endswith(".a3m.gz") else rel.with_suffix("")
        )
        family_id = rel_no_ext.as_posix()
        if family_id in seen_family_ids:
            raise ValueError(f"Duplicate relative A3M stem {family_id!r} at {path}")
        seen_family_ids.add(family_id)
        if allowed_family_ids is not None and family_id not in allowed_family_ids:
            continue
        if path.name.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
        yield (family_id, family_id, text)


def load_pair_ids_from_dirs(dirs: Sequence[Path]) -> set[str]:
    """Load all ``pair_id`` strings from existing Layer 2 Parquet directories.

    Args:
        dirs: Sequence of Layer 2 pair output directories.

    Returns:
        Union set of ``pair_id`` values across all discovered ``*.parquet`` shards.
    """
    pair_ids: set[str] = set()
    for root in dirs:
        if not root.is_dir():
            raise FileNotFoundError(f"exclude-pairs-dir not found: {root}")
        parquet_files = sorted(
            p for p in root.rglob("*.parquet") if p.is_file() and not p.name.startswith(".")
        )
        for pq_path in parquet_files:
            tbl = pq.read_table(pq_path, columns=["pair_id"])
            for pid in tbl["pair_id"].to_pylist():
                if pid is not None:
                    pair_ids.add(str(pid))
    return pair_ids


def _extract_msa_worker(
    task: tuple[str, str, str, str, int, int, int, str],
) -> list[dict[str, Any]]:
    """Picklable multiprocessing worker wrapper for :func:`extract_pairs_from_msa`."""
    (
        family_id,
        c30_cluster_id,
        source,
        a3m_text,
        max_proposals,
        max_retained,
        seed,
        align_backend,
    ) = task
    return extract_pairs_from_msa(
        family_id,
        c30_cluster_id,
        source,
        a3m_text,
        max_proposals=max_proposals,
        max_retained=max_retained,
        seed=seed,
        align_backend=align_backend,
    )


def _iter_batches(
    items: Iterable[tuple[str, str, str]],
    batch_size: int,
) -> Iterator[list[tuple[str, str, str]]]:
    batch: list[tuple[str, str, str]] = []
    for item in items:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


@contextlib.contextmanager
def _sigterm_as_system_exit() -> Iterator[None]:
    """Convert SIGTERM to SystemExit on the main thread so worker pools terminate cleanly."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous = signal.getsignal(signal.SIGTERM)

    def _raise_exit(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _raise_exit)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _extract_all_msas(
    msa_iter: Iterable[tuple[str, str, str]],
    *,
    source: str,
    max_proposals: int,
    max_retained: int,
    seed: int,
    align_backend: str,
    workers: int,
) -> tuple[list[dict[str, Any]], int]:
    """Extract pairs across all MSAs sequentially or via a ``spawn`` worker pool."""
    all_pairs: list[dict[str, Any]] = []
    n_msas = 0

    if workers == 1:
        for family_id, c30_cluster_id, a3m_text in msa_iter:
            n_msas += 1
            all_pairs.extend(
                extract_pairs_from_msa(
                    family_id,
                    c30_cluster_id,
                    source,
                    a3m_text,
                    max_proposals=max_proposals,
                    max_retained=max_retained,
                    seed=seed,
                    align_backend=align_backend,
                )
            )
        return all_pairs, n_msas

    ctx = mp.get_context("spawn")
    batch_size = max(64, workers * 16)
    with _sigterm_as_system_exit():
        pool = ctx.Pool(processes=workers)
        try:
            for batch in _iter_batches(msa_iter, batch_size):
                n_msas += len(batch)
                tasks = [
                    (
                        family_id,
                        c30_cluster_id,
                        source,
                        a3m_text,
                        max_proposals,
                        max_retained,
                        seed,
                        align_backend,
                    )
                    for family_id, c30_cluster_id, a3m_text in batch
                ]
                chunksize = max(1, len(tasks) // (workers * 4))
                for result_pairs in pool.map(_extract_msa_worker, tasks, chunksize=chunksize):
                    all_pairs.extend(result_pairs)
            pool.close()
        except BaseException:
            pool.terminate()
            raise
        finally:
            pool.join()

    return all_pairs, n_msas


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Layer 2 unified CPU evolutionary pair extractor for OPLM.evo."
    )
    parser.add_argument(
        "--source",
        choices=(
            "trrosetta",
            "openproteinset",
            "uniref50_pilot",
            "uniref50",
            "uniref50_val",
            "uniref50_test",
        ),
        required=True,
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--input-format", choices=("parquet", "a3m-dir"), required=True)
    parser.add_argument("--holdout-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--exclude-pairs-dir", type=Path, action="append", default=[])
    parser.add_argument("--bit3-split-json", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--mmseqs-bin",
        type=Path,
        default=Path("/mnt/data/colabfold_db/mmseqs_gpu/bin/mmseqs"),
    )
    parser.add_argument(
        "--align-backend",
        choices=("auto", "parasail", "biopython"),
        default="auto",
    )
    parser.add_argument("--max-proposals", type=int, default=None)
    parser.add_argument("--c30-cap", type=int, default=None)
    parser.add_argument("--pairs-per-shard", type=int, default=250_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Layer 2 evolutionary pair extraction."""
    args = _build_arg_parser().parse_args(argv)

    if args.workers < 1:
        raise ValueError(f"--workers must be >= 1, got {args.workers}")
    if args.pairs_per_shard < 1:
        raise ValueError(f"--pairs-per-shard must be >= 1, got {args.pairs_per_shard}")

    budget = SOURCE_PRESETS[args.source]
    max_proposals = budget.max_proposals if args.max_proposals is None else args.max_proposals
    c30_cap = budget.c30_cap if args.c30_cap is None else args.c30_cap
    if max_proposals < 1:
        raise ValueError(f"--max-proposals must be >= 1, got {max_proposals}")
    if c30_cap < 1:
        raise ValueError(f"--c30-cap must be >= 1, got {c30_cap}")

    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"input-dir not found: {args.input_dir}")
    if not args.holdout_dir.is_dir():
        raise FileNotFoundError(f"holdout-dir not found: {args.holdout_dir}")
    if not args.mmseqs_bin.is_file():
        raise FileNotFoundError(f"mmseqs binary not found: {args.mmseqs_bin}")

    is_eval_split = args.source in _EVAL_SOURCES
    screen_bit3 = not is_eval_split
    required_fastas = [fname for fname, _, _, _ in _REQUIRED_HOLDOUT_SCREENS]
    if screen_bit3:
        required_fastas.extend(fname for fname, _, _, _ in _BIT3_HOLDOUT_SCREENS)
    for fname in required_fastas:
        target_fa = args.holdout_dir / fname
        if not target_fa.is_file():
            raise FileNotFoundError(f"Required holdout FASTA not found: {target_fa}")

    allowed_seq_ids: set[str] | None = None
    if is_eval_split:
        if args.bit3_split_json is None:
            raise ValueError(f"--bit3-split-json is required for source={args.source!r}")
        if not args.bit3_split_json.is_file():
            raise FileNotFoundError(f"bit3-split-json not found: {args.bit3_split_json}")
        split_data = json.loads(args.bit3_split_json.read_text(encoding="utf-8"))
        split_key = "val" if args.source == "uniref50_val" else "test"
        if split_key not in split_data or not isinstance(split_data[split_key], list):
            raise ValueError(
                f"bit3-split-json missing list key {split_key!r}: {args.bit3_split_json}"
            )
        allowed_seq_ids = {str(x) for x in split_data[split_key]}

    exclude_pair_ids = load_pair_ids_from_dirs(args.exclude_pairs_dir)

    if args.input_format == "parquet":
        disallowed_mask = (
            (BIT_TRROSETTA | BIT_STRUCTURE | BIT_UNIREF_EVAL) if is_eval_split else 0xFFFF
        )
        msa_iter: Iterable[tuple[str, str, str]] = iter_layer1_parquet_msas(
            args.input_dir,
            allowed_seq_ids=allowed_seq_ids,
            disallowed_flag_mask=disallowed_mask,
            min_depth=2,
        )
    else:
        msa_iter = iter_a3m_dir_msas(
            args.input_dir,
            allowed_family_ids=allowed_seq_ids,
        )

    t_start = time.perf_counter()
    _log(
        f"Starting Layer 2 pair extraction: source={args.source}, format={args.input_format}, "
        f"workers={args.workers}, max_proposals={max_proposals}, c30_cap={c30_cap}, "
        f"excluded_ids={len(exclude_pair_ids):,}"
    )

    raw_pairs, n_msas = _extract_all_msas(
        msa_iter,
        source=args.source,
        max_proposals=max_proposals,
        max_retained=max_proposals,
        seed=args.seed,
        align_backend=args.align_backend,
        workers=args.workers,
    )
    _log(f"Extracted {len(raw_pairs):,} raw filtered pairs across {n_msas:,} MSAs.")

    capped_pairs = dedup_and_cap_pairs(
        raw_pairs,
        c30_cap=c30_cap,
        exclude_pair_ids=exclude_pair_ids,
        seed=args.seed,
    )
    del raw_pairs
    _log(f"After dedup, priority subtraction, and c30 cap: {len(capped_pairs):,} pairs.")

    screened_pairs, screen_stats = screen_pair_endpoints(
        capped_pairs,
        args.holdout_dir,
        mmseqs_bin=args.mmseqs_bin,
        threads=args.workers,
        screen_bit3=screen_bit3,
    )
    del capped_pairs
    _log(
        f"After endpoint holdout screening (screen_bit3={screen_bit3}): "
        f"{len(screened_pairs):,} pairs kept ({screen_stats['pairs_dropped']:,} dropped)."
    )

    write_summary = write_bin_sharded_pairs(
        screened_pairs,
        args.out_dir,
        pairs_per_shard=args.pairs_per_shard,
        seed=args.seed,
    )

    wall_s = round(time.perf_counter() - t_start, 2)
    summary = {
        "source_preset": args.source,
        "canonical_source": budget.canonical_source,
        "input_dir": str(args.input_dir),
        "input_format": args.input_format,
        "msas_processed": n_msas,
        "max_proposals": max_proposals,
        "c30_cap": c30_cap,
        "excluded_pair_ids_loaded": len(exclude_pair_ids),
        "screen_bit3": screen_bit3,
        "screen_stats": screen_stats,
        "write_summary": write_summary,
        "wall_seconds": wall_s,
    }
    _atomic_write_text(args.out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    _log(f"Layer 2 extraction complete in {wall_s}s: {write_summary['total_rows']:,} pairs.")


if __name__ == "__main__":
    main()
