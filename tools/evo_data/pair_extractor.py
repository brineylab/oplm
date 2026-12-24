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
import subprocess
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
from tools.evo_data.holdouts import run_mmseqs_screen, run_mmseqs_screen_grouped
from tools.evo_data.s3_stream import (
    closing_iterator,
    is_s3_uri,
    iter_prefetched_s3_files,
    list_s3_parquet_uris,
)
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
_MAX_OPEN_WRITERS: int = 64
_ENDPOINT_STAGE_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("ep_id", pa.string(), nullable=False),
        pa.field("seq", pa.string(), nullable=False),
    ]
)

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
_DEFAULT_RUN_MMSEQS_SCREEN = run_mmseqs_screen
_HIGH_ID_SENSITIVITY: float = 2.5
_LOW_ID_SENSITIVITY: float = 5.7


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


def _atomic_write_parquet(
    table: pa.Table,
    final_path: Path,
    *,
    compression_level: int = 3,
    row_group_size: int = 10_000,
) -> None:
    """Write ``table`` to ``final_path`` atomically as zstd Parquet."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_path.with_name(f".{final_path.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(
            table,
            tmp_path,
            compression="zstd",
            compression_level=compression_level,
            row_group_size=row_group_size,
        )
        tmp_path.replace(final_path)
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


def _endpoint_digest(seq: str) -> bytes:
    """Return a collision-resistant 128-bit BLAKE2b digest for an endpoint sequence."""
    return hashlib.blake2b(seq.encode("utf-8"), digest_size=16).digest()


def _endpoint_id(seq: str) -> str:
    """Return a deterministic FASTA ID for an endpoint sequence."""
    return f"ep_{_endpoint_digest(seq).hex()}"


def _try_parse_hex64_batch(ids: Sequence[str]) -> tuple[np.ndarray, list[tuple[int, str]]]:
    """Parse 16-char hex IDs into native ``uint64`` alongside any non-hex fallback items."""
    if not ids:
        return np.empty(0, dtype=np.uint64), []
    if all(len(s) == 16 for s in ids):
        try:
            raw = bytes.fromhex("".join(ids))
            if len(raw) == 8 * len(ids):
                arr = np.frombuffer(raw, dtype=np.dtype(">u8")).astype(np.uint64)
                return arr, []
        except ValueError:
            pass

    arr = np.empty(len(ids), dtype=np.uint64)
    fallback: list[tuple[int, str]] = []
    for idx, val in enumerate(ids):
        if len(val) == 16:
            try:
                arr[idx] = int(val, 16)
                continue
            except ValueError:
                pass
        arr[idx] = 0
        fallback.append((idx, val))
    return arr, fallback


def _dedup_sorted_u64(arr: np.ndarray) -> np.ndarray:
    """Sort and deduplicate a 1D ``uint64`` array with minimal extra copies."""
    if arr.size <= 1:
        return np.ascontiguousarray(arr, dtype=np.uint64)
    arr.sort()
    keep = np.empty(arr.size, dtype=bool)
    keep[0] = True
    keep[1:] = arr[1:] != arr[:-1]
    if bool(keep.all()):
        return arr
    return np.ascontiguousarray(arr[keep], dtype=np.uint64)


class _CompactPairIdSet:
    """Memory-compact membership set storing 16-char hex ``pair_id``s as sorted ``uint64``."""

    def __init__(self, sorted_u64: np.ndarray, fallback_strs: frozenset[str]) -> None:
        self._u64 = sorted_u64
        self._fallback = fallback_strs

    @classmethod
    def empty(cls) -> _CompactPairIdSet:
        return cls(np.empty(0, dtype=np.uint64), frozenset())

    @classmethod
    def from_ids(cls, pair_ids: Iterable[str]) -> _CompactPairIdSet:
        batch = list(pair_ids)
        if not batch:
            return cls.empty()
        arr, fb_pairs = _try_parse_hex64_batch(batch)
        if not fb_pairs:
            return cls(_dedup_sorted_u64(arr), frozenset())
        fb_indices = {idx for idx, _ in fb_pairs}
        keep_mask = np.ones(len(batch), dtype=bool)
        for idx in fb_indices:
            keep_mask[idx] = False
        hex_u64 = _dedup_sorted_u64(arr[keep_mask].copy())
        return cls(hex_u64, frozenset(val for _, val in fb_pairs))

    @classmethod
    def from_parquet_dirs(cls, dirs: Sequence[Path]) -> _CompactPairIdSet:
        """Stream all ``pair_id`` values from Parquet directories into sorted ``uint64``."""
        parquet_files = _collect_parquet_files(dirs)
        if not parquet_files:
            return cls.empty()

        u64_chunks: list[np.ndarray] = []
        fallback: set[str] = set()
        for pq_path in parquet_files:
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(batch_size=250_000, columns=["pair_id"]):
                pids = [str(x) for x in batch.column("pair_id").to_pylist() if x is not None]
                if not pids:
                    continue
                arr, fb_pairs = _try_parse_hex64_batch(pids)
                if not fb_pairs:
                    u64_chunks.append(arr)
                else:
                    keep_mask = np.ones(len(pids), dtype=bool)
                    for idx, val in fb_pairs:
                        keep_mask[idx] = False
                        fallback.add(val)
                    if bool(keep_mask.any()):
                        u64_chunks.append(arr[keep_mask].copy())

        if not u64_chunks:
            return cls(np.empty(0, dtype=np.uint64), frozenset(fallback))
        combined = u64_chunks[0] if len(u64_chunks) == 1 else np.concatenate(u64_chunks)
        u64_chunks.clear()
        return cls(_dedup_sorted_u64(combined), frozenset(fallback))

    def __len__(self) -> int:
        return int(self._u64.size) + len(self._fallback)

    def __bool__(self) -> bool:
        return bool(self._u64.size or self._fallback)

    def contains_mask(self, pair_ids: Sequence[str]) -> np.ndarray:
        """Return boolean mask of elements in ``pair_ids`` present in this set."""
        n = len(pair_ids)
        if n == 0 or not self:
            return np.zeros(n, dtype=bool)

        arr, fb_pairs = _try_parse_hex64_batch(pair_ids)
        if self._u64.size > 0:
            idx = np.searchsorted(self._u64, arr)
            clipped = np.minimum(idx, self._u64.size - 1)
            mask = (idx < self._u64.size) & (self._u64[clipped] == arr)
        else:
            mask = np.zeros(n, dtype=bool)

        for pos, val in fb_pairs:
            mask[pos] = val in self._fallback
        return mask


def _collect_parquet_files(dirs: Sequence[Path]) -> list[Path]:
    """Validate each directory in ``dirs`` and return sorted ``*.parquet`` files."""
    files: list[Path] = []
    for root in dirs:
        if not root.is_dir():
            raise FileNotFoundError(f"exclude-pairs-dir not found: {root}")
        files.extend(
            sorted(p for p in root.rglob("*.parquet") if p.is_file() and not p.name.startswith("."))
        )
    return files


def _count_parquet_rows(files: Sequence[Path]) -> int:
    """Count total rows across Parquet files using footer metadata only."""
    return sum(int(pq.ParquetFile(path).metadata.num_rows) for path in files)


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


def _select_bin_balanced_indices(
    pair_ids: Sequence[str],
    distances_t: Sequence[float],
    *,
    cap: int,
    rng: random.Random,
) -> list[int]:
    """Select up to ``cap`` row indices via round-robin water-filling across divergence bins."""
    n = len(pair_ids)
    if cap <= 0 or n == 0:
        return []
    if n <= cap:
        order = list(range(n))
        order.sort(key=lambda idx: pair_ids[idx])
        return order

    buckets: dict[str, list[int]] = {b: [] for b in DIVERGENCE_BINS}
    for idx, t in enumerate(distances_t):
        buckets[divergence_bin(float(t))].append(idx)

    for b in DIVERGENCE_BINS:
        buckets[b].sort(key=lambda idx: pair_ids[idx])
        rng.shuffle(buckets[b])

    bin_order = list(DIVERGENCE_BINS)
    rng.shuffle(bin_order)
    cursors = {b: 0 for b in DIVERGENCE_BINS}
    picked: list[int] = []
    while len(picked) < cap:
        made_progress = False
        for b in bin_order:
            pos = cursors[b]
            if pos < len(buckets[b]):
                picked.append(buckets[b][pos])
                cursors[b] = pos + 1
                made_progress = True
                if len(picked) == cap:
                    break
        if not made_progress:
            break
    picked.sort(key=lambda idx: pair_ids[idx])
    return picked


def _bin_balanced_cap(
    records: Sequence[dict[str, Any]],
    *,
    cap: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Subsample ``records`` up to ``cap`` via round-robin water-filling across divergence bins."""
    indices = _select_bin_balanced_indices(
        [str(r["pair_id"]) for r in records],
        [float(r["distance_t"]) for r in records],
        cap=cap,
        rng=rng,
    )
    return [records[idx] for idx in indices]


def _extract_pairs_with_stats(
    family_id: str,
    c30_cluster_id: str,
    source: str,
    a3m_text: str,
    *,
    max_proposals: int,
    max_retained: int,
    seed: int,
    align_backend: str = "auto",
) -> tuple[list[dict[str, Any]], int]:
    """Extract clean evolutionary pairs from one A3M MSA and count aligned candidates."""
    canonical_source = _resolve_canonical_source(source)
    if max_proposals < 0:
        raise ValueError(f"max_proposals must be >= 0, got {max_proposals}")
    if max_retained < 0:
        raise ValueError(f"max_retained must be >= 0, got {max_retained}")
    if max_proposals == 0 or max_retained == 0:
        return [], 0

    c30_id = c30_cluster_id or family_id
    rng = _deterministic_rng(seed, f"propose:{family_id}")
    candidates = propose_candidates(
        a3m_text,
        max_proposals=max_proposals,
        rng=rng,
        source=source,
    )
    if not candidates:
        return [], 0

    extracted: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()
    n_aligned = 0

    for _id_a, seq_a, _id_b, seq_b, db_source in candidates:
        n_aligned += 1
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
    return extracted, n_aligned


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
    extracted, _ = _extract_pairs_with_stats(
        family_id,
        c30_cluster_id,
        source,
        a3m_text,
        max_proposals=max_proposals,
        max_retained=max_retained,
        seed=seed,
        align_backend=align_backend,
    )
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

    seen_pair_ids.clear()
    del seen_pair_ids

    out: list[dict[str, Any]] = []
    for c30_id in sorted(by_c30):
        group = by_c30.pop(c30_id)
        if len(group) <= c30_cap:
            group.sort(key=lambda r: str(r["pair_id"]))
            out.extend(group)
        else:
            cluster_rng = _deterministic_rng(seed, f"c30:{c30_id}")
            out.extend(_bin_balanced_cap(group, cap=c30_cap, rng=cluster_rng))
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


def _has_nonempty_fasta_record(fasta_path: Path) -> bool:
    """Return True if ``fasta_path`` contains at least one ``>`` header with sequence data."""
    has_header = False
    with fasta_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                has_header = True
            elif has_header:
                return True
    return False


def _validate_holdout_screens(
    holdout_dir: Path,
    *,
    screen_bit3: bool,
) -> list[tuple[str, float, float, int]]:
    """Validate ``holdout_dir`` and required FASTA targets, returning screen definitions."""
    if not holdout_dir.is_dir():
        raise FileNotFoundError(f"holdout-dir not found: {holdout_dir}")

    screens = list(_REQUIRED_HOLDOUT_SCREENS)
    if screen_bit3:
        screens.extend(_BIT3_HOLDOUT_SCREENS)

    for fname, _, _, _ in screens:
        target_fa = holdout_dir / fname
        if not target_fa.is_file():
            raise FileNotFoundError(f"Required holdout FASTA not found: {target_fa}")
        if not _has_nonempty_fasta_record(target_fa):
            raise ValueError(
                f"Required holdout FASTA is empty (no records with sequence): {target_fa}"
            )
    return screens


def _screen_sensitivity(min_seq_id: float) -> float:
    """Choose MMseqs2 search sensitivity based on identity threshold."""
    return _HIGH_ID_SENSITIVITY if min_seq_id >= 0.70 else _LOW_ID_SENSITIVITY


def _run_holdout_screens(
    *,
    mmseqs_bin: Path,
    query_fa: Path,
    holdout_dir: Path,
    tmp_dir: Path,
    screens: Sequence[tuple[str, float, float, int]],
    threads: int,
) -> tuple[dict[str, set[str]], set[str]]:
    """Execute holdout screens against ``query_fa`` grouped by identical MMseqs2 thresholds."""
    hits_by_file: dict[str, set[str]] = {}
    all_hits: set[str] = set()
    if not screens or not _has_nonempty_fasta_record(query_fa):
        return {fname: set() for fname, _, _, _ in screens}, all_hits

    if run_mmseqs_screen is not _DEFAULT_RUN_MMSEQS_SCREEN:
        for fname, min_seq_id, cov, cov_mode in screens:
            target_fa = holdout_dir / fname
            screen_tmp = tmp_dir / Path(fname).stem
            screen_tmp.mkdir(parents=True, exist_ok=True)
            hits = run_mmseqs_screen(
                mmseqs_bin,
                query_fa,
                target_fa,
                screen_tmp,
                min_seq_id=min_seq_id,
                cov=cov,
                cov_mode=cov_mode,
                threads=threads,
                sensitivity=_screen_sensitivity(min_seq_id),
            )
            hits_by_file[fname] = hits
            all_hits |= hits
        return hits_by_file, all_hits

    groups: dict[tuple[float, float, int, float], dict[str, Path]] = {}
    for fname, min_seq_id, cov, cov_mode in screens:
        sens = _screen_sensitivity(min_seq_id)
        key = (min_seq_id, cov, cov_mode, sens)
        groups.setdefault(key, {})[fname] = holdout_dir / fname

    shared_qdb_dir = Path(tempfile.mkdtemp(prefix="mmseqs_qdb_", dir=tmp_dir))
    try:
        shared_query_db = shared_qdb_dir / "query_db"
        subprocess.run(
            [str(mmseqs_bin), "createdb", str(query_fa), str(shared_query_db)],
            check=True,
        )
        for group_idx, ((min_seq_id, cov, cov_mode, sens), target_fastas) in enumerate(
            groups.items()
        ):
            t0 = time.perf_counter()
            group_tmp = tmp_dir / f"group_{group_idx}"
            group_tmp.mkdir(parents=True, exist_ok=True)
            group_hits = run_mmseqs_screen_grouped(
                mmseqs_bin,
                query_fa,
                target_fastas,
                group_tmp,
                min_seq_id=min_seq_id,
                cov=cov,
                cov_mode=cov_mode,
                threads=threads,
                sensitivity=sens,
                query_db=shared_query_db,
            )
            group_union: set[str] = set()
            for fname, hits in group_hits.items():
                hits_by_file[fname] = hits
                group_union |= hits
                all_hits |= hits
            _log(
                f"MMseqs2 group {group_idx + 1}/{len(groups)} "
                f"(id>={min_seq_id:.2f}, c>={cov:.2f}, cov_mode={cov_mode}, -s {sens:.1f}, "
                f"files={sorted(target_fastas)}): {len(group_union):,} hit endpoints "
                f"in {time.perf_counter() - t0:.1f}s."
            )
    finally:
        shutil.rmtree(shared_qdb_dir, ignore_errors=True)
    return hits_by_file, all_hits


def _build_screen_stats(
    *,
    pairs_in: int,
    pairs_out: int,
    unique_endpoints: int,
    hits_by_file: Mapping[str, set[str]],
    all_hits: set[str],
) -> dict[str, int]:
    return {
        "pairs_in": pairs_in,
        "pairs_out": pairs_out,
        "pairs_dropped": pairs_in - pairs_out,
        "unique_endpoints": unique_endpoints,
        "bit0_exemplars_hits": len(hits_by_file.get("bit0_exemplars.fa", set())),
        "bit0_leaves95_hits": len(hits_by_file.get("bit0_leaves95.fa", set())),
        "bit1_struct_hits": len(hits_by_file.get("bit1_struct.fa", set())),
        "bit2_uniref_hits": len(hits_by_file.get("bit2_uniref.fa", set())),
        "bit3_val_hits": len(hits_by_file.get("bit3_evo_val.fa", set())),
        "bit3_test_hits": len(hits_by_file.get("bit3_evo_test.fa", set())),
        "total_hit_endpoints": len(all_hits),
    }


def screen_pair_endpoints(
    pairs: Sequence[dict[str, Any]],
    holdout_dir: Path,
    *,
    mmseqs_bin: Path,
    threads: int,
    screen_bit3: bool = True,
    tmp_parent: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Screen all unique ``seq_a | seq_b`` endpoints against frozen Bits 0-3 holdout FASTAs.

    Args:
        pairs: Input pair dictionaries containing ``seq_a`` and ``seq_b``.
        holdout_dir: Directory containing frozen holdout FASTA files.
        mmseqs_bin: Path to the ``mmseqs`` executable.
        threads: CPU threads for MMseqs2 searches.
        screen_bit3: Whether to also screen against ``bit3_evo_{val,test}.fa``.
        tmp_parent: Optional parent directory for scratch files.

    Returns:
        Tuple ``(kept_pairs, stats)`` with per-screen hit counts.
    """
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    screens = _validate_holdout_screens(holdout_dir, screen_bit3=screen_bit3)

    if not pairs:
        return [], _build_screen_stats(
            pairs_in=0,
            pairs_out=0,
            unique_endpoints=0,
            hits_by_file={},
            all_hits=set(),
        )

    if tmp_parent is not None:
        tmp_parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="evo_endpoint_screen_", dir=tmp_parent))
    with _sigterm_as_system_exit():
        try:
            query_fa = tmp_dir / "endpoints.fa"
            seen_digests: set[bytes] = set()
            unique_endpoints = 0
            with query_fa.open("w", encoding="utf-8") as fh:
                for pair in pairs:
                    for key in ("seq_a", "seq_b"):
                        seq = str(pair[key])
                        digest = _endpoint_digest(seq)
                        if digest not in seen_digests:
                            seen_digests.add(digest)
                            unique_endpoints += 1
                            fh.write(f">ep_{digest.hex()}\n{seq}\n")
            seen_digests.clear()
            del seen_digests

            hits_by_file, all_hits = _run_holdout_screens(
                mmseqs_bin=mmseqs_bin,
                query_fa=query_fa,
                holdout_dir=holdout_dir,
                tmp_dir=tmp_dir,
                screens=screens,
                threads=threads,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if not all_hits:
        kept = list(pairs)
    else:
        kept = [
            pair
            for pair in pairs
            if _endpoint_id(str(pair["seq_a"])) not in all_hits
            and _endpoint_id(str(pair["seq_b"])) not in all_hits
        ]

    stats = _build_screen_stats(
        pairs_in=len(pairs),
        pairs_out=len(kept),
        unique_endpoints=unique_endpoints,
        hits_by_file=hits_by_file,
        all_hits=all_hits,
    )
    return kept, stats


def _pairs_to_arrow_table(
    records: Sequence[dict[str, Any]],
    indices: Sequence[int] | None = None,
) -> pa.Table:
    """Convert selected pair dictionaries into an Arrow table matching ``PAIR_SCHEMA``."""
    selected = records if indices is None else [records[i] for i in indices]
    return pa.table(
        {
            "pair_id": pa.array([str(r["pair_id"]) for r in selected], type=pa.string()),
            "seq_a": pa.array([str(r["seq_a"]) for r in selected], type=pa.string()),
            "seq_b": pa.array([str(r["seq_b"]) for r in selected], type=pa.string()),
            "cigar": pa.array([str(r["cigar"]) for r in selected], type=pa.string()),
            "distance_t": pa.array([float(r["distance_t"]) for r in selected], type=pa.float32()),
            "seq_identity": pa.array(
                [float(r["seq_identity"]) for r in selected], type=pa.float32()
            ),
            "n_sub": pa.array([int(r["n_sub"]) for r in selected], type=pa.int32()),
            "n_ins": pa.array([int(r["n_ins"]) for r in selected], type=pa.int32()),
            "n_del": pa.array([int(r["n_del"]) for r in selected], type=pa.int32()),
            "max_indel_len": pa.array([int(r["max_indel_len"]) for r in selected], type=pa.int32()),
            "family_id": pa.array([str(r["family_id"]) for r in selected], type=pa.string()),
            "c30_cluster_id": pa.array(
                [str(r["c30_cluster_id"]) for r in selected], type=pa.string()
            ),
            "source": pa.array([str(r["source"]) for r in selected], type=pa.string()),
            "db_source": pa.array([str(r["db_source"]) for r in selected], type=pa.string()),
        },
        schema=PAIR_SCHEMA,
    )


def _route_distance_bin(t_raw: float) -> str:
    """Validate bounds and route ``distance_t`` using its exact float32 value."""
    bin_raw = divergence_bin(t_raw)
    t_f32 = float(np.float32(t_raw))
    return divergence_bin(t_f32) if MIN_DISTANCE_T <= t_f32 <= MAX_DISTANCE_T else bin_raw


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
    by_bin_idx: dict[str, list[int]] = {b: [] for b in DIVERGENCE_BINS}

    for idx, rec in enumerate(pairs):
        bin_name = _route_distance_bin(float(rec["distance_t"]))
        by_bin_idx[bin_name].append(idx)

    bin_summaries: dict[str, dict[str, Any]] = {}
    with _sigterm_as_system_exit():
        for bin_name in DIVERGENCE_BINS:
            bin_indices = by_bin_idx[bin_name]
            bin_dir = out_dir / bin_name
            if not bin_indices:
                _cleanup_stale_shards(bin_dir, num_shards=0)
                bin_summaries[bin_name] = {
                    "rows": 0,
                    "num_shards": 0,
                    "shard_counts": [],
                }
                continue

            bin_dir.mkdir(parents=True, exist_ok=True)
            total_bin_rows = len(bin_indices)
            num_shards = max(1, math.ceil(total_bin_rows / pairs_per_shard))
            buckets: list[list[tuple[bytes, str, int]]] = [[] for _ in range(num_shards)]

            for idx in bin_indices:
                pid = str(pairs[idx]["pair_id"])
                bucket, digest = shard_bucket(pid, num_shards, seed=seed)
                buckets[bucket].append((digest, pid, idx))
            bin_indices.clear()

            shard_counts: list[int] = []
            for bucket_idx in range(num_shards):
                bucket_items = buckets[bucket_idx]
                bucket_items.sort(key=lambda item: (item[0], item[1]))
                ordered_indices = [item[2] for item in bucket_items]
                bucket_items.clear()

                table = _pairs_to_arrow_table(pairs, ordered_indices)
                final_path = bin_dir / f"shard-{bucket_idx:05d}.parquet"
                _atomic_write_parquet(table, final_path, compression_level=3, row_group_size=10_000)
                del table

                shard_counts.append(len(ordered_indices))

            _cleanup_stale_shards(bin_dir, num_shards=num_shards)
            bin_summaries[bin_name] = {
                "rows": total_bin_rows,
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


def _discover_layer1_shards(
    input_dir: Path | str,
    *,
    endpoint_url: str | None = None,
    s5cmd_bin: str = "s5cmd",
) -> tuple[bool, list[tuple[str, str | Path]]]:
    """Discover sorted Layer 1 Parquet shards from a local directory or S3 prefix."""
    if is_s3_uri(input_dir):
        uris = list_s3_parquet_uris(
            str(input_dir),
            endpoint_url=endpoint_url,
            pattern="*.parquet",
            s5cmd_bin=s5cmd_bin,
        )
        return True, [(uri.rstrip("/").rsplit("/", 1)[-1], uri) for uri in uris]

    local_dir = Path(input_dir)
    if not local_dir.is_dir():
        raise FileNotFoundError(f"input-dir not found: {local_dir}")
    shards = [p for p in sorted(local_dir.glob("*.parquet")) if not p.name.startswith(".")]
    if not shards:
        raise FileNotFoundError(f"No Parquet shards found in {local_dir}")
    return False, [(p.name, p) for p in shards]


def iter_layer1_parquet_shards(
    input_dir: Path | str,
    *,
    endpoint_url: str | None = None,
    prefetch: int = 1,
    cache_dir: Path | None = None,
    s5cmd_bin: str = "s5cmd",
    skip_stems: set[str] | frozenset[str] = frozenset(),
) -> Iterator[tuple[str, Path]]:
    """Yield ``(shard_name, local_path)`` for Layer 1 Parquet shards (local or S3-streamed).

    When ``input_dir`` is an ``s3://`` URI, shards whose stem is in ``skip_stems`` are
    skipped before downloading, and each downloaded shard is deleted immediately after
    being yielded.

    Args:
        input_dir: Local directory or ``s3://`` prefix containing Layer 1 ``*.parquet`` shards.
        endpoint_url: Optional custom S3 endpoint URL for ``s5cmd``.
        prefetch: Number of S3 shards to prefetch ahead of consumption (``0`` = synchronous).
        cache_dir: Optional local directory for transient S3 downloads. When omitted, a
            temporary directory is created and removed automatically on exit.
        s5cmd_bin: Executable name or path for ``s5cmd``.
        skip_stems: Optional set of shard filename stems to skip before downloading/yielding.

    Yields:
        Tuples ``(shard_name, local_shard_path)`` in deterministic sorted shard order.
    """
    is_s3, discovered = _discover_layer1_shards(
        input_dir, endpoint_url=endpoint_url, s5cmd_bin=s5cmd_bin
    )
    pending = [(name, loc) for name, loc in discovered if Path(name).stem not in skip_stems]
    if not pending:
        return

    if not is_s3:
        for name, loc in pending:
            yield name, Path(loc)
        return

    pending_uris = [str(loc) for _, loc in pending]
    owned_tmp_dir: Path | None = None
    active_cache_dir = cache_dir
    if active_cache_dir is None:
        owned_tmp_dir = Path(tempfile.mkdtemp(prefix="evo_s3_l1_cache_"))
        active_cache_dir = owned_tmp_dir / "shards"

    try:
        stream = iter_prefetched_s3_files(
            pending_uris,
            active_cache_dir,
            endpoint_url=endpoint_url,
            prefetch=prefetch,
            s5cmd_bin=s5cmd_bin,
        )
        with closing_iterator(stream):
            yield from stream
    finally:
        if owned_tmp_dir is not None:
            shutil.rmtree(owned_tmp_dir, ignore_errors=True)


def _iter_single_parquet_msas(
    shard_path: Path,
    *,
    allowed_seq_ids: set[str] | None = None,
    disallowed_flag_mask: int = 0xFFFF,
    min_depth: int = 2,
) -> Iterator[tuple[str, str, str]]:
    """Yield eligible ``(sequence_id, c30_cluster_id, msa_a3m)`` triples from one shard."""
    cols = ["sequence_id", "msa_a3m", "msa_depth", "c30_cluster_id", "holdout_flags"]
    pf = pq.ParquetFile(shard_path)
    try:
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
    finally:
        del pf


def iter_layer1_parquet_msas(
    input_dir: Path | str,
    *,
    allowed_seq_ids: set[str] | None = None,
    disallowed_flag_mask: int = 0xFFFF,
    min_depth: int = 2,
    endpoint_url: str | None = None,
    prefetch: int = 1,
    cache_dir: Path | None = None,
    s5cmd_bin: str = "s5cmd",
) -> Iterator[tuple[str, str, str]]:
    """Stream eligible ``(family_id, c30_cluster_id, msa_a3m)`` triples from Layer 1 Parquets.

    Args:
        input_dir: Local directory or ``s3://`` prefix containing Layer 1 ``MSA_SCHEMA``
            ``*.parquet`` shards.
        allowed_seq_ids: Optional whitelist of ``sequence_id``s (for Bit 3 val/test splits).
        disallowed_flag_mask: Bitmask of holdout bits that disqualify a row.
        min_depth: Minimum ``msa_depth`` required (default ``2``).
        endpoint_url: Optional custom S3 endpoint URL when ``input_dir`` is an ``s3://`` URI.
        prefetch: Number of S3 shards to prefetch ahead of consumption (``0`` = synchronous).
        cache_dir: Optional local cache directory for transient S3 downloads.
        s5cmd_bin: Executable name or path for ``s5cmd``.

    Yields:
        Tuples ``(sequence_id, c30_cluster_id, msa_a3m)`` sequentially per shard.
    """
    shard_iter = iter_layer1_parquet_shards(
        input_dir,
        endpoint_url=endpoint_url,
        prefetch=prefetch,
        cache_dir=cache_dir,
        s5cmd_bin=s5cmd_bin,
    )
    with closing_iterator(shard_iter):
        for _shard_name, shard_path in shard_iter:
            yield from _iter_single_parquet_msas(
                shard_path,
                allowed_seq_ids=allowed_seq_ids,
                disallowed_flag_mask=disallowed_flag_mask,
                min_depth=min_depth,
            )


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
    for pq_path in _collect_parquet_files(dirs):
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(batch_size=250_000, columns=["pair_id"]):
            for pid in batch.column("pair_id").to_pylist():
                if pid is not None:
                    pair_ids.add(str(pid))
    return pair_ids


def _extract_msa_worker(
    task: tuple[str, str, str, str, int, int, int, str],
) -> tuple[list[dict[str, Any]], int]:
    """Picklable multiprocessing worker wrapper for :func:`_extract_pairs_with_stats`."""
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
    return _extract_pairs_with_stats(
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
    """Convert SIGTERM to SystemExit on the main thread so cleanup runs cleanly."""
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


class _ArrowBucketWriters:
    """Bounded-memory persistent ``ParquetWriter`` pool creating <= 1 file per bucket."""

    def __init__(
        self,
        out_dir: Path,
        schema: pa.Schema,
        *,
        prefix: str,
        num_buckets: int,
        flush_rows: int,
        compression_level: int = 1,
    ) -> None:
        if num_buckets < 1:
            raise ValueError(f"num_buckets must be >= 1, got {num_buckets}")
        if flush_rows < 1:
            raise ValueError(f"flush_rows must be >= 1, got {flush_rows}")
        self._out_dir = out_dir
        self._schema = schema
        self._prefix = prefix
        self._num_buckets = num_buckets
        self._flush_rows = flush_rows
        self._compression_level = compression_level
        self._bufs: list[list[pa.Table]] = [[] for _ in range(num_buckets)]
        self._buf_counts: list[int] = [0] * num_buckets
        self._total_buffered = 0
        self._writers: list[pq.ParquetWriter | None] = [None] * num_buckets
        self.paths: dict[int, Path] = {}
        self._closed = False

    def __enter__(self) -> _ArrowBucketWriters:
        return self

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
        if self._closed:
            return
        try:
            if exc_type is None:
                for b in range(self._num_buckets):
                    self._flush_bucket(b)
        finally:
            self._close_writers()

    def _open_writer(self, bucket_idx: int) -> pq.ParquetWriter:
        writer = self._writers[bucket_idx]
        if writer is None:
            self._out_dir.mkdir(parents=True, exist_ok=True)
            path = self._out_dir / f"{self._prefix}_{bucket_idx:05d}.parquet"
            writer = pq.ParquetWriter(
                path,
                self._schema,
                compression="zstd",
                compression_level=self._compression_level,
            )
            self._writers[bucket_idx] = writer
            self.paths[bucket_idx] = path
        return writer

    def write_table_now(self, bucket_idx: int, table: pa.Table) -> None:
        """Write ``table`` immediately to ``bucket_idx``'s persistent Parquet writer."""
        if table.num_rows == 0:
            return
        self._open_writer(bucket_idx).write_table(table)

    def append_table(self, bucket_idx: int, table: pa.Table) -> None:
        """Buffer ``table`` for ``bucket_idx`` and drain down to half watermark when full."""
        if table.num_rows == 0:
            return
        self._bufs[bucket_idx].append(table)
        self._buf_counts[bucket_idx] += table.num_rows
        self._total_buffered += table.num_rows
        if self._total_buffered >= self._flush_rows:
            target = self._flush_rows // 2
            while self._total_buffered > target:
                largest = max(range(self._num_buckets), key=lambda idx: self._buf_counts[idx])
                if self._buf_counts[largest] == 0:
                    break
                self._flush_bucket(largest)

    def _flush_bucket(self, bucket_idx: int) -> None:
        tbls = self._bufs[bucket_idx]
        if not tbls:
            return
        combined = tbls[0] if len(tbls) == 1 else pa.concat_tables(tbls)
        tbls.clear()
        self._total_buffered -= self._buf_counts[bucket_idx]
        self._buf_counts[bucket_idx] = 0
        self.write_table_now(bucket_idx, combined)

    def _close_writers(self) -> None:
        self._closed = True
        first_err: BaseException | None = None
        for idx, writer in enumerate(self._writers):
            if writer is not None:
                self._writers[idx] = None
                try:
                    writer.close()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
        for buf in self._bufs:
            buf.clear()
        self._total_buffered = 0
        if first_err is not None:
            raise first_err

    def close(self) -> dict[int, Path]:
        """Flush any buffered chunks, close all writers, and return written bucket paths."""
        if not self._closed:
            try:
                for b in range(self._num_buckets):
                    self._flush_bucket(b)
            finally:
                self._close_writers()
        return dict(self.paths)


def _extract_msas_to_pair_buckets(
    msa_iter: Iterable[tuple[str, str, str]],
    pair_stage_dir: Path,
    *,
    source: str,
    max_proposals: int,
    max_retained: int,
    seed: int,
    align_backend: str,
    workers: int,
    num_buckets: int,
    flush_rows: int,
    pool: Any | None = None,
) -> tuple[int, int, int]:
    """Extract MSAs and spill rows into <= ``num_buckets`` persistent Parquet files."""
    pair_stage_dir.mkdir(parents=True, exist_ok=True)
    bucket_bufs: list[list[dict[str, Any]]] = [[] for _ in range(num_buckets)]
    buffered_rows = 0
    extracted_total = 0
    pairs_aligned = 0
    n_msas = 0

    with _ArrowBucketWriters(
        pair_stage_dir,
        PAIR_SCHEMA,
        prefix="b",
        num_buckets=num_buckets,
        flush_rows=flush_rows,
    ) as pair_writers:

        def _flush_dict_bucket(bucket_idx: int) -> None:
            nonlocal buffered_rows
            rows = bucket_bufs[bucket_idx]
            if not rows:
                return
            tbl = _pairs_to_arrow_table(rows)
            buffered_rows -= len(rows)
            rows.clear()
            pair_writers.write_table_now(bucket_idx, tbl)

        def _record_pairs(pairs: list[dict[str, Any]]) -> None:
            nonlocal buffered_rows, extracted_total
            for rec in pairs:
                bucket_idx, _ = shard_bucket(str(rec["pair_id"]), num_buckets, seed=seed)
                bucket_bufs[bucket_idx].append(rec)
                buffered_rows += 1
                extracted_total += 1
            if buffered_rows >= flush_rows:
                target = flush_rows // 2
                while buffered_rows > target:
                    largest_idx = max(range(num_buckets), key=lambda idx: len(bucket_bufs[idx]))
                    if not bucket_bufs[largest_idx]:
                        break
                    _flush_dict_bucket(largest_idx)

        if workers == 1:
            for family_id, c30_cluster_id, a3m_text in msa_iter:
                n_msas += 1
                result_pairs, n_aligned = _extract_pairs_with_stats(
                    family_id,
                    c30_cluster_id,
                    source,
                    a3m_text,
                    max_proposals=max_proposals,
                    max_retained=max_retained,
                    seed=seed,
                    align_backend=align_backend,
                )
                pairs_aligned += n_aligned
                _record_pairs(result_pairs)
        else:
            batch_size = max(64, workers * 16)
            next_progress_log = 250_000
            owns_pool = pool is None
            active_pool = mp.get_context("spawn").Pool(processes=workers) if owns_pool else pool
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
                    for result_pairs, n_aligned in active_pool.map(
                        _extract_msa_worker, tasks, chunksize=chunksize
                    ):
                        pairs_aligned += n_aligned
                        _record_pairs(result_pairs)
                    if n_msas >= next_progress_log:
                        _log(
                            f"Extraction progress: {n_msas:,} MSAs, "
                            f"{pairs_aligned:,} aligned, {extracted_total:,} filtered pairs."
                        )
                        next_progress_log += 250_000
                if owns_pool:
                    active_pool.close()
            except BaseException:
                if owns_pool:
                    active_pool.terminate()
                raise
            finally:
                if owns_pool:
                    active_pool.join()

        for bucket_idx in range(num_buckets):
            _flush_dict_bucket(bucket_idx)

    return extracted_total, pairs_aligned, n_msas


def _load_shard_done_marker(
    done_path: Path,
    shard_stem: str,
    shard_out_dir: Path,
) -> tuple[int, int, int] | None:
    """Validate an existing Stage-1 shard done marker and return ``(msas, aligned, extracted)``."""
    if not done_path.is_file():
        return None
    try:
        data = json.loads(done_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("shard") != shard_stem:
        return None
    try:
        msas = int(data["msas"])
        aligned = int(data["aligned"])
        extracted = int(data["extracted"])
    except (KeyError, TypeError, ValueError):
        return None
    if msas < 0 or aligned < 0 or extracted < 0:
        return None
    if extracted > 0 and (
        not shard_out_dir.is_dir()
        or not any(
            p.is_file() and not p.name.startswith(".") for p in shard_out_dir.glob("b*.parquet")
        )
    ):
        return None
    return msas, aligned, extracted


def _extract_shards_to_pair_buckets(
    input_dir: Path | str,
    pair_stage_dir: Path,
    *,
    source: str,
    max_proposals: int,
    max_retained: int,
    seed: int,
    align_backend: str,
    workers: int,
    num_buckets: int,
    flush_rows: int,
    allowed_seq_ids: set[str] | None,
    disallowed_flag_mask: int,
    min_depth: int,
    endpoint_url: str | None = None,
    prefetch: int = 1,
    s3_cache_dir: Path | None = None,
    s5cmd_bin: str = "s5cmd",
) -> tuple[int, int, int]:
    """Extract Layer 1 shards with per-shard Stage-1 checkpointing and worker-pool reuse."""
    is_s3, discovered = _discover_layer1_shards(
        input_dir, endpoint_url=endpoint_url, s5cmd_bin=s5cmd_bin
    )
    shards_root = pair_stage_dir / "shards"
    done_root = pair_stage_dir / "done"
    shards_root.mkdir(parents=True, exist_ok=True)
    done_root.mkdir(parents=True, exist_ok=True)

    stage_cfg_path = pair_stage_dir / "stage_config.json"
    expected_cfg = {
        "num_buckets": num_buckets,
        "seed": seed,
        "source": source,
        "max_proposals": max_proposals,
    }
    has_existing_markers = any(
        p.is_file() and not p.name.startswith(".") and p.suffix == ".json"
        for p in done_root.iterdir()
    )
    if has_existing_markers and stage_cfg_path.is_file():
        saved_cfg = json.loads(stage_cfg_path.read_text(encoding="utf-8"))
        for cfg_key, expected_val in expected_cfg.items():
            if saved_cfg.get(cfg_key) != expected_val:
                raise ValueError(
                    f"Resume work dir {pair_stage_dir.parent} Stage-1 config mismatch on "
                    f"{cfg_key!r}: checkpoint has {saved_cfg.get(cfg_key)!r}, "
                    f"current run has {expected_val!r}"
                )
    if not stage_cfg_path.is_file() or not has_existing_markers:
        _atomic_write_text(stage_cfg_path, json.dumps(expected_cfg, indent=2) + "\n")

    discovered_stems = {Path(name).stem for name, _ in discovered}
    for done_entry in done_root.iterdir():
        if done_entry.name.startswith("."):
            done_entry.unlink(missing_ok=True)
            continue
        if done_entry.suffix == ".json" and done_entry.stem not in discovered_stems:
            raise ValueError(
                f"Resume work dir {pair_stage_dir.parent} contains checkpoint marker "
                f"{done_entry.name!r} not present in input {input_dir!r}"
            )

    completed_stems: set[str] = set()
    pending: list[tuple[str, str | Path]] = []
    extracted_total = 0
    pairs_aligned = 0
    n_msas = 0

    for shard_name, loc in discovered:
        shard_stem = Path(shard_name).stem
        done_path = done_root / f"{shard_stem}.json"
        shard_out_dir = shards_root / shard_stem
        saved = _load_shard_done_marker(done_path, shard_stem, shard_out_dir)
        if saved is not None:
            saved_msas, saved_aligned, saved_extracted = saved
            n_msas += saved_msas
            pairs_aligned += saved_aligned
            extracted_total += saved_extracted
            completed_stems.add(shard_stem)
            continue

        done_path.unlink(missing_ok=True)
        if shard_out_dir.exists():
            shutil.rmtree(shard_out_dir)
        pending.append((shard_name, loc))

    for child in list(shards_root.iterdir()):
        if child.name not in completed_stems:
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)

    _log(
        f"Stage 1 shards: {len(discovered)} total, {len(completed_stems)} completed (resumed), "
        f"{len(pending)} pending."
    )
    if not pending:
        return extracted_total, pairs_aligned, n_msas

    shard_stream: Iterator[tuple[str, Path]]
    if is_s3:
        if s3_cache_dir is None:
            raise ValueError("s3_cache_dir must be provided when streaming from S3")
        shard_stream = iter_prefetched_s3_files(
            [str(loc) for _, loc in pending],
            s3_cache_dir,
            endpoint_url=endpoint_url,
            prefetch=prefetch,
            s5cmd_bin=s5cmd_bin,
        )
    else:
        shard_stream = ((name, Path(loc)) for name, loc in pending)

    pool = mp.get_context("spawn").Pool(processes=workers) if workers > 1 else None
    done_count = len(completed_stems)
    try:
        with closing_iterator(shard_stream):
            for shard_name, local_shard_path in shard_stream:
                shard_stem = Path(shard_name).stem
                shard_out_dir = shards_root / shard_stem
                if shard_out_dir.exists():
                    shutil.rmtree(shard_out_dir)

                shard_msas_iter = _iter_single_parquet_msas(
                    local_shard_path,
                    allowed_seq_ids=allowed_seq_ids,
                    disallowed_flag_mask=disallowed_flag_mask,
                    min_depth=min_depth,
                )
                shard_extracted, shard_aligned, shard_msas = _extract_msas_to_pair_buckets(
                    shard_msas_iter,
                    shard_out_dir,
                    source=source,
                    max_proposals=max_proposals,
                    max_retained=max_retained,
                    seed=seed,
                    align_backend=align_backend,
                    workers=workers,
                    num_buckets=num_buckets,
                    flush_rows=flush_rows,
                    pool=pool,
                )
                marker = {
                    "shard": shard_stem,
                    "msas": shard_msas,
                    "aligned": shard_aligned,
                    "extracted": shard_extracted,
                }
                _atomic_write_text(
                    done_root / f"{shard_stem}.json",
                    json.dumps(marker) + "\n",
                )
                n_msas += shard_msas
                pairs_aligned += shard_aligned
                extracted_total += shard_extracted
                done_count += 1
                _log(
                    f"Shard {shard_stem} done ({done_count}/{len(discovered)}): "
                    f"{shard_msas:,} MSAs, {shard_aligned:,} aligned, "
                    f"{shard_extracted:,} filtered pairs."
                )
        if pool is not None:
            pool.close()
    except BaseException:
        if pool is not None:
            pool.terminate()
        raise
    finally:
        if pool is not None:
            pool.join()

    return extracted_total, pairs_aligned, n_msas


def _select_spilled_exclusions(
    exclude_dirs: Sequence[Path],
    pair_stage_dir: Path,
    *,
    extracted_total: int,
) -> tuple[_CompactPairIdSet, int]:
    """Build a compact exclusion set without materializing 200M IDs for small runs."""
    exclude_files = _collect_parquet_files(exclude_dirs)
    if not exclude_files:
        return _CompactPairIdSet.empty(), 0

    total_exclude_rows = _count_parquet_rows(exclude_files)
    if total_exclude_rows == 0 or extracted_total == 0:
        return _CompactPairIdSet.empty(), total_exclude_rows

    if extracted_total <= 5_000_000 and extracted_total * 4 <= total_exclude_rows:
        candidate_ids: list[str] = []
        for pq_path in sorted(pair_stage_dir.rglob("*.parquet")):
            if not pq_path.is_file() or pq_path.name.startswith("."):
                continue
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(batch_size=250_000, columns=["pair_id"]):
                candidate_ids.extend(
                    str(pid) for pid in batch.column("pair_id").to_pylist() if pid is not None
                )
        candidate_set = _CompactPairIdSet.from_ids(candidate_ids)
        del candidate_ids

        matched_ids: set[str] = set()
        target_count = len(candidate_set)
        for pq_path in exclude_files:
            if len(matched_ids) >= target_count:
                break
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(batch_size=250_000, columns=["pair_id"]):
                pids = [str(x) for x in batch.column("pair_id").to_pylist() if x is not None]
                if not pids:
                    continue
                mask = candidate_set.contains_mask(pids)
                if bool(mask.any()):
                    for idx in np.flatnonzero(mask):
                        matched_ids.add(pids[int(idx)])
                    if len(matched_ids) >= target_count:
                        break
        return _CompactPairIdSet.from_ids(matched_ids), total_exclude_rows

    return _CompactPairIdSet.from_parquet_dirs(exclude_dirs), total_exclude_rows


def _collect_pair_stage_bucket_groups(pair_stage_dir: Path) -> list[tuple[str, list[Path]]]:
    """Group ``pair_stage`` bucket files by bucket name across flat and per-shard layouts."""
    grouped: dict[str, list[Path]] = defaultdict(list)

    for pq_path in sorted(pair_stage_dir.glob("b*.parquet")):
        if pq_path.is_file() and not pq_path.name.startswith("."):
            grouped[pq_path.name].append(pq_path)

    shards_root = pair_stage_dir / "shards"
    if shards_root.is_dir():
        for shard_dir in sorted(shards_root.iterdir()):
            if not shard_dir.is_dir() or shard_dir.name.startswith("."):
                continue
            for pq_path in sorted(shard_dir.glob("b*.parquet")):
                if pq_path.is_file() and not pq_path.name.startswith("."):
                    grouped[pq_path.name].append(pq_path)

    return [(bucket_name, grouped[bucket_name]) for bucket_name in sorted(grouped)]


def _dedup_and_repartition_to_c30(
    pair_stage_dir: Path,
    c30_stage_dir: Path,
    *,
    exclude_set: _CompactPairIdSet,
    num_buckets: int,
    seed: int,
    flush_rows: int,
    delete_inputs: bool = True,
) -> int:
    """Subtract exclusions, deduplicate ``pair_id``, and route to ``num_buckets`` c30 files."""
    c30_stage_dir.mkdir(parents=True, exist_ok=True)
    deduped_total = 0

    with _ArrowBucketWriters(
        c30_stage_dir,
        PAIR_SCHEMA,
        prefix="c",
        num_buckets=num_buckets,
        flush_rows=flush_rows,
    ) as c30_writers:
        for _bucket_name, bucket_paths in _collect_pair_stage_bucket_groups(pair_stage_dir):
            seen_pids: set[str] = set()
            for pq_path in bucket_paths:
                pf = pq.ParquetFile(pq_path)
                for batch in pf.iter_batches(batch_size=100_000):
                    tbl = pa.Table.from_batches([batch], schema=PAIR_SCHEMA)
                    if tbl.num_rows == 0:
                        continue
                    pids = [str(x) for x in tbl.column("pair_id").to_pylist()]
                    c30s = [str(x) for x in tbl.column("c30_cluster_id").to_pylist()]
                    excl_mask = exclude_set.contains_mask(pids)

                    c30_groups: dict[int, list[int]] = defaultdict(list)
                    for row_idx, (pid, c30_id, is_excl) in enumerate(
                        zip(pids, c30s, excl_mask, strict=True)
                    ):
                        if bool(is_excl) or pid in seen_pids:
                            continue
                        seen_pids.add(pid)
                        c_bucket, _ = shard_bucket(c30_id, num_buckets, seed=seed)
                        c30_groups[c_bucket].append(row_idx)
                        deduped_total += 1

                    for c_bucket, row_indices in c30_groups.items():
                        c30_writers.append_table(c_bucket, tbl.take(row_indices))
                del pf
                if delete_inputs:
                    pq_path.unlink(missing_ok=True)
            seen_pids.clear()
    return deduped_total


def _cap_c30_buckets(
    c30_stage_dir: Path,
    capped_dir: Path,
    *,
    c30_cap: int,
    seed: int,
) -> int:
    """Apply deterministic bin-balanced ``c30_cap`` per ``c30_cluster_id`` bucket file."""
    capped_dir.mkdir(parents=True, exist_ok=True)
    capped_total = 0

    for c_path in sorted(c30_stage_dir.glob("c_*.parquet")):
        full_tbl = pq.read_table(c_path)
        c_path.unlink(missing_ok=True)
        if full_tbl.num_rows == 0:
            continue

        pids = [str(x) for x in full_tbl.column("pair_id").to_pylist()]
        c30s = [str(x) for x in full_tbl.column("c30_cluster_id").to_pylist()]
        dists = [float(x) for x in full_tbl.column("distance_t").to_pylist()]

        by_c30: dict[str, list[int]] = defaultdict(list)
        for idx, c30_id in enumerate(c30s):
            by_c30[c30_id].append(idx)

        kept_indices: list[int] = []
        for c30_id in sorted(by_c30):
            group_idx = by_c30.pop(c30_id)
            if len(group_idx) <= c30_cap:
                group_idx.sort(key=lambda idx: pids[idx])
                kept_indices.extend(group_idx)
            else:
                cluster_rng = _deterministic_rng(seed, f"c30:{c30_id}")
                sub_sel = _select_bin_balanced_indices(
                    [pids[i] for i in group_idx],
                    [dists[i] for i in group_idx],
                    cap=c30_cap,
                    rng=cluster_rng,
                )
                kept_indices.extend(group_idx[pos] for pos in sub_sel)

        if kept_indices:
            capped_tbl = full_tbl.take(kept_indices)
            capped_total += capped_tbl.num_rows
            _atomic_write_parquet(
                capped_tbl,
                capped_dir / f"capped_{c_path.stem}.parquet",
                compression_level=1,
                row_group_size=50_000,
            )
            del capped_tbl
        del full_tbl
    return capped_total


def _screen_spilled_endpoints(
    capped_dir: Path,
    work_dir: Path,
    holdout_dir: Path,
    *,
    capped_total: int,
    mmseqs_bin: Path,
    threads: int,
    screen_bit3: bool,
    num_ep_buckets: int,
    flush_rows: int,
) -> tuple[set[str], dict[str, int]]:
    """Deduplicate endpoints across <= ``num_ep_buckets`` Parquet files, write FASTA, and screen."""
    screens = _validate_holdout_screens(holdout_dir, screen_bit3=screen_bit3)
    if capped_total == 0:
        return set(), _build_screen_stats(
            pairs_in=0,
            pairs_out=0,
            unique_endpoints=0,
            hits_by_file={},
            all_hits=set(),
        )

    ep_stage_dir = work_dir / "ep_stage"
    screen_dir = work_dir / "screen"
    ep_stage_dir.mkdir(parents=True, exist_ok=True)
    screen_dir.mkdir(parents=True, exist_ok=True)
    try:
        with _ArrowBucketWriters(
            ep_stage_dir,
            _ENDPOINT_STAGE_SCHEMA,
            prefix="ep",
            num_buckets=num_ep_buckets,
            flush_rows=flush_rows,
        ) as ep_writers:
            for capped_path in sorted(capped_dir.glob("capped_*.parquet")):
                pf = pq.ParquetFile(capped_path)
                for batch in pf.iter_batches(batch_size=100_000, columns=["seq_a", "seq_b"]):
                    per_bucket_ids: dict[int, list[str]] = defaultdict(list)
                    per_bucket_seqs: dict[int, list[str]] = defaultdict(list)
                    for col_name in ("seq_a", "seq_b"):
                        for raw_seq in batch.column(col_name).to_pylist():
                            seq = str(raw_seq)
                            digest = _endpoint_digest(seq)
                            ep_bucket = digest[0] % num_ep_buckets
                            per_bucket_ids[ep_bucket].append(f"ep_{digest.hex()}")
                            per_bucket_seqs[ep_bucket].append(seq)
                    for ep_bucket, ids in per_bucket_ids.items():
                        tbl = pa.table(
                            {
                                "ep_id": pa.array(ids, type=pa.string()),
                                "seq": pa.array(per_bucket_seqs[ep_bucket], type=pa.string()),
                            },
                            schema=_ENDPOINT_STAGE_SCHEMA,
                        )
                        ep_writers.append_table(ep_bucket, tbl)

        query_fa = screen_dir / "endpoints.fa"
        unique_endpoints = 0
        with query_fa.open("w", encoding="utf-8") as fh:
            for ep_path in sorted(ep_stage_dir.glob("ep_*.parquet")):
                seen_ep: set[str] = set()
                pf = pq.ParquetFile(ep_path)
                for batch in pf.iter_batches(batch_size=100_000):
                    for ep_id, seq in zip(
                        batch.column("ep_id").to_pylist(),
                        batch.column("seq").to_pylist(),
                        strict=True,
                    ):
                        ep_s = str(ep_id)
                        if ep_s not in seen_ep:
                            seen_ep.add(ep_s)
                            unique_endpoints += 1
                            fh.write(f">{ep_s}\n{seq}\n")
                seen_ep.clear()
                del pf
                ep_path.unlink(missing_ok=True)
        shutil.rmtree(ep_stage_dir, ignore_errors=True)

        hits_by_file, all_hits = _run_holdout_screens(
            mmseqs_bin=mmseqs_bin,
            query_fa=query_fa,
            holdout_dir=holdout_dir,
            tmp_dir=screen_dir,
            screens=screens,
            threads=threads,
        )
    finally:
        shutil.rmtree(ep_stage_dir, ignore_errors=True)
        shutil.rmtree(screen_dir, ignore_errors=True)

    return all_hits, {
        "unique_endpoints": unique_endpoints,
        "bit0_exemplars_hits": len(hits_by_file.get("bit0_exemplars.fa", set())),
        "bit0_leaves95_hits": len(hits_by_file.get("bit0_leaves95.fa", set())),
        "bit1_struct_hits": len(hits_by_file.get("bit1_struct.fa", set())),
        "bit2_uniref_hits": len(hits_by_file.get("bit2_uniref.fa", set())),
        "bit3_val_hits": len(hits_by_file.get("bit3_evo_val.fa", set())),
        "bit3_test_hits": len(hits_by_file.get("bit3_evo_test.fa", set())),
        "total_hit_endpoints": len(all_hits),
    }


def _filter_and_route_to_bins(
    capped_dir: Path,
    bin_stage_dir: Path,
    *,
    hit_ep_ids: set[str],
    flush_rows: int,
) -> tuple[dict[str, int], int]:
    """Drop endpoint-hit pairs and spill surviving rows into <= 3 bin Parquet files."""
    bin_stage_dir.mkdir(parents=True, exist_ok=True)
    bin_to_idx = {name: idx for idx, name in enumerate(DIVERGENCE_BINS)}
    bin_counts: dict[str, int] = {b: 0 for b in DIVERGENCE_BINS}
    kept_total = 0

    with _ArrowBucketWriters(
        bin_stage_dir,
        PAIR_SCHEMA,
        prefix="bin",
        num_buckets=len(DIVERGENCE_BINS),
        flush_rows=flush_rows,
    ) as bin_writers:
        for capped_path in sorted(capped_dir.glob("capped_*.parquet")):
            pf = pq.ParquetFile(capped_path)
            for batch in pf.iter_batches(batch_size=100_000):
                tbl = pa.Table.from_batches([batch], schema=PAIR_SCHEMA)
                if tbl.num_rows == 0:
                    continue

                dists = [float(x) for x in tbl.column("distance_t").to_pylist()]
                if hit_ep_ids:
                    seq_as = tbl.column("seq_a").to_pylist()
                    seq_bs = tbl.column("seq_b").to_pylist()
                    keep_mask = [
                        _endpoint_id(str(sa)) not in hit_ep_ids
                        and _endpoint_id(str(sb)) not in hit_ep_ids
                        for sa, sb in zip(seq_as, seq_bs, strict=True)
                    ]
                else:
                    keep_mask = [True] * tbl.num_rows

                by_bin: dict[str, list[int]] = {b: [] for b in DIVERGENCE_BINS}
                for row_idx, (keep, t_val) in enumerate(zip(keep_mask, dists, strict=True)):
                    if keep:
                        by_bin[_route_distance_bin(t_val)].append(row_idx)

                for bin_name in DIVERGENCE_BINS:
                    indices = by_bin[bin_name]
                    if not indices:
                        continue
                    sub_tbl = tbl.take(indices)
                    bin_counts[bin_name] += sub_tbl.num_rows
                    kept_total += sub_tbl.num_rows
                    bin_writers.append_table(bin_to_idx[bin_name], sub_tbl)
            del pf
            capped_path.unlink(missing_ok=True)

    return bin_counts, kept_total


def _write_sorted_shard(
    table: pa.Table,
    final_path: Path,
    *,
    num_shards: int,
    seed: int,
) -> int:
    """Sort one Arrow shard table by ``(digest, pair_id)`` and write atomically."""
    if table.num_rows > 1:
        pids = [str(x) for x in table.column("pair_id").to_pylist()]
        order = sorted(
            range(len(pids)),
            key=lambda idx: (shard_bucket(pids[idx], num_shards, seed=seed)[1], pids[idx]),
        )
        sorted_tbl = table.take(order)
    else:
        sorted_tbl = table
    _atomic_write_parquet(sorted_tbl, final_path, compression_level=3, row_group_size=10_000)
    return int(sorted_tbl.num_rows)


def _split_and_write_shards(
    src_path: Path,
    stage_dir: Path,
    bin_out_dir: Path,
    *,
    start_shard: int,
    end_shard: int,
    total_num_shards: int,
    seed: int,
    flush_rows: int,
    max_open_writers: int,
    shard_counts_out: list[int],
    pass_id: int = 0,
) -> None:
    """Fan out ``src_path`` into ``[start_shard, end_shard)`` using <= ``max_open_writers`` FDs."""
    span = end_shard - start_shard
    if span <= 0:
        src_path.unlink(missing_ok=True)
        return

    if span <= max_open_writers:
        leaf_dir = stage_dir / f"leaf_{pass_id}_{start_shard}"
        with _ArrowBucketWriters(
            leaf_dir,
            PAIR_SCHEMA,
            prefix="s",
            num_buckets=span,
            flush_rows=flush_rows,
        ) as shard_writers:
            pf = pq.ParquetFile(src_path)
            for batch in pf.iter_batches(batch_size=100_000):
                tbl = pa.Table.from_batches([batch], schema=PAIR_SCHEMA)
                if tbl.num_rows == 0:
                    continue
                pids = [str(x) for x in tbl.column("pair_id").to_pylist()]
                groups: dict[int, list[int]] = defaultdict(list)
                for row_idx, pid in enumerate(pids):
                    shard_idx, _ = shard_bucket(pid, total_num_shards, seed=seed)
                    groups[shard_idx - start_shard].append(row_idx)
                for local_idx, indices in groups.items():
                    shard_writers.append_table(local_idx, tbl.take(indices))
            del pf
        src_path.unlink(missing_ok=True)

        written_paths = shard_writers.paths
        for local_idx in range(span):
            global_idx = start_shard + local_idx
            s_path = written_paths.get(local_idx)
            if s_path is not None and s_path.is_file():
                shard_tbl = pq.read_table(s_path)
                s_path.unlink(missing_ok=True)
            else:
                shard_tbl = pa.Table.from_pylist([], schema=PAIR_SCHEMA)
            shard_counts_out[global_idx] = _write_sorted_shard(
                shard_tbl,
                bin_out_dir / f"shard-{global_idx:05d}.parquet",
                num_shards=total_num_shards,
                seed=seed,
            )
            del shard_tbl
        shutil.rmtree(leaf_dir, ignore_errors=True)
        return

    group_size = math.ceil(span / max_open_writers)
    num_groups = math.ceil(span / group_size)
    coarse_dir = stage_dir / f"coarse_{pass_id}_{start_shard}"
    with _ArrowBucketWriters(
        coarse_dir,
        PAIR_SCHEMA,
        prefix="g",
        num_buckets=num_groups,
        flush_rows=flush_rows,
    ) as coarse_writers:
        pf = pq.ParquetFile(src_path)
        for batch in pf.iter_batches(batch_size=100_000):
            tbl = pa.Table.from_batches([batch], schema=PAIR_SCHEMA)
            if tbl.num_rows == 0:
                continue
            pids = [str(x) for x in tbl.column("pair_id").to_pylist()]
            groups_map: dict[int, list[int]] = defaultdict(list)
            for row_idx, pid in enumerate(pids):
                shard_idx, _ = shard_bucket(pid, total_num_shards, seed=seed)
                groups_map[(shard_idx - start_shard) // group_size].append(row_idx)
            for group_idx, indices in groups_map.items():
                coarse_writers.append_table(group_idx, tbl.take(indices))
        del pf
    src_path.unlink(missing_ok=True)

    coarse_paths = coarse_writers.paths
    for group_idx in range(num_groups):
        g_start = start_shard + group_idx * group_size
        g_end = min(end_shard, g_start + group_size)
        g_path = coarse_paths.get(group_idx)
        if g_path is not None and g_path.is_file():
            _split_and_write_shards(
                g_path,
                stage_dir,
                bin_out_dir,
                start_shard=g_start,
                end_shard=g_end,
                total_num_shards=total_num_shards,
                seed=seed,
                flush_rows=flush_rows,
                max_open_writers=max_open_writers,
                shard_counts_out=shard_counts_out,
                pass_id=pass_id + 1,
            )
        else:
            empty_tbl = pa.Table.from_pylist([], schema=PAIR_SCHEMA)
            for global_idx in range(g_start, g_end):
                shard_counts_out[global_idx] = _write_sorted_shard(
                    empty_tbl,
                    bin_out_dir / f"shard-{global_idx:05d}.parquet",
                    num_shards=total_num_shards,
                    seed=seed,
                )
    shutil.rmtree(coarse_dir, ignore_errors=True)


def _shuffle_bin_stage_to_shards(
    bin_stage_dir: Path,
    shard_stage_dir: Path,
    out_dir: Path,
    *,
    bin_counts: Mapping[str, int],
    pairs_per_shard: int,
    seed: int,
    flush_rows: int,
) -> dict[str, Any]:
    """Out-of-core shard partition, sort, and atomic write per divergence bin."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_summaries: dict[str, dict[str, Any]] = {}
    total_rows = 0

    for bin_idx, bin_name in enumerate(DIVERGENCE_BINS):
        total_bin_rows = int(bin_counts.get(bin_name, 0))
        bin_out_dir = out_dir / bin_name
        bin_src_path = bin_stage_dir / f"bin_{bin_idx:05d}.parquet"

        if total_bin_rows == 0:
            _cleanup_stale_shards(bin_out_dir, num_shards=0)
            bin_src_path.unlink(missing_ok=True)
            bin_summaries[bin_name] = {
                "rows": 0,
                "num_shards": 0,
                "shard_counts": [],
            }
            continue

        total_rows += total_bin_rows
        bin_out_dir.mkdir(parents=True, exist_ok=True)
        num_shards = max(1, math.ceil(total_bin_rows / pairs_per_shard))

        if num_shards == 1:
            full_tbl = pq.read_table(bin_src_path)
            bin_src_path.unlink(missing_ok=True)
            rows_written = _write_sorted_shard(
                full_tbl,
                bin_out_dir / "shard-00000.parquet",
                num_shards=1,
                seed=seed,
            )
            del full_tbl
            _cleanup_stale_shards(bin_out_dir, num_shards=1)
            bin_summaries[bin_name] = {
                "rows": rows_written,
                "num_shards": 1,
                "shard_counts": [rows_written],
            }
            continue

        shard_counts = [0] * num_shards
        _split_and_write_shards(
            bin_src_path,
            shard_stage_dir / bin_name,
            bin_out_dir,
            start_shard=0,
            end_shard=num_shards,
            total_num_shards=num_shards,
            seed=seed,
            flush_rows=flush_rows,
            max_open_writers=_MAX_OPEN_WRITERS,
            shard_counts_out=shard_counts,
        )
        _cleanup_stale_shards(bin_out_dir, num_shards=num_shards)
        bin_summaries[bin_name] = {
            "rows": total_bin_rows,
            "num_shards": num_shards,
            "shard_counts": shard_counts,
        }

    return {
        "total_rows": total_rows,
        "pairs_per_shard": pairs_per_shard,
        "seed": seed,
        "out_dir": str(out_dir),
        "bins": bin_summaries,
    }


def _run_spilled_stages_from_pair_stage(
    work_dir: Path,
    pair_stage_dir: Path,
    *,
    extracted_total: int,
    pairs_aligned: int,
    n_msas: int,
    t_start: float,
    source: str,
    holdout_dir: Path,
    out_dir: Path,
    exclude_pairs_dirs: Sequence[Path],
    mmseqs_bin: Path,
    max_proposals: int,
    c30_cap: int,
    pairs_per_shard: int,
    workers: int,
    seed: int,
    screen_bit3: bool,
    spill_buckets: int,
    spill_flush_rows: int,
    delete_pair_stage_on_read: bool,
) -> dict[str, Any]:
    """Run Stages 2-5 (dedup, c30 cap, endpoint screen, bin/shard shuffle) from ``pair_stage``."""
    c30_stage_dir = work_dir / "c30_stage"
    capped_dir = work_dir / "capped_stage"
    bin_stage_dir = work_dir / "bin_stage"
    shard_stage_dir = work_dir / "shard_stage"
    for stale_dir in (
        c30_stage_dir,
        capped_dir,
        bin_stage_dir,
        shard_stage_dir,
        work_dir / "ep_stage",
        work_dir / "screen",
    ):
        shutil.rmtree(stale_dir, ignore_errors=True)

    exclude_set, exclude_dir_rows = _select_spilled_exclusions(
        exclude_pairs_dirs,
        pair_stage_dir,
        extracted_total=extracted_total,
    )
    deduped_total = _dedup_and_repartition_to_c30(
        pair_stage_dir,
        c30_stage_dir,
        exclude_set=exclude_set,
        num_buckets=spill_buckets,
        seed=seed,
        flush_rows=spill_flush_rows,
        delete_inputs=delete_pair_stage_on_read,
    )
    excluded_matches = len(exclude_set)
    del exclude_set
    shutil.rmtree(pair_stage_dir, ignore_errors=True)

    capped_total = _cap_c30_buckets(
        c30_stage_dir,
        capped_dir,
        c30_cap=c30_cap,
        seed=seed,
    )
    shutil.rmtree(c30_stage_dir, ignore_errors=True)
    _log(
        f"After dedup ({deduped_total:,}), priority subtraction, "
        f"and c30 cap: {capped_total:,} pairs."
    )

    num_ep_buckets = min(32, spill_buckets)
    hit_ep_ids, partial_screen_stats = _screen_spilled_endpoints(
        capped_dir,
        work_dir,
        holdout_dir,
        capped_total=capped_total,
        mmseqs_bin=mmseqs_bin,
        threads=workers,
        screen_bit3=screen_bit3,
        num_ep_buckets=num_ep_buckets,
        flush_rows=spill_flush_rows,
    )

    bin_counts, kept_total = _filter_and_route_to_bins(
        capped_dir,
        bin_stage_dir,
        hit_ep_ids=hit_ep_ids,
        flush_rows=spill_flush_rows,
    )
    shutil.rmtree(capped_dir, ignore_errors=True)
    screen_stats = {
        "pairs_in": capped_total,
        "pairs_out": kept_total,
        "pairs_dropped": capped_total - kept_total,
        **partial_screen_stats,
    }
    _log(
        f"After endpoint holdout screening (screen_bit3={screen_bit3}): "
        f"{kept_total:,} pairs kept ({screen_stats['pairs_dropped']:,} dropped)."
    )

    write_summary = _shuffle_bin_stage_to_shards(
        bin_stage_dir,
        shard_stage_dir,
        out_dir,
        bin_counts=bin_counts,
        pairs_per_shard=pairs_per_shard,
        seed=seed,
        flush_rows=spill_flush_rows,
    )
    shutil.rmtree(bin_stage_dir, ignore_errors=True)
    shutil.rmtree(shard_stage_dir, ignore_errors=True)

    wall_s = round(time.perf_counter() - t_start, 2)
    canonical_source = _resolve_canonical_source(source)
    return {
        "source_preset": source,
        "canonical_source": canonical_source,
        "msas_processed": n_msas,
        "pairs_aligned": pairs_aligned,
        "pairs_passed_filters": extracted_total,
        "pairs_written": write_summary["total_rows"],
        "extracted_raw_pairs": extracted_total,
        "deduped_pairs": deduped_total,
        "max_proposals": max_proposals,
        "c30_cap": c30_cap,
        "exclude_dir_rows_scanned": exclude_dir_rows,
        "excluded_ids_loaded": excluded_matches,
        "screen_bit3": screen_bit3,
        "screen_stats": screen_stats,
        "write_summary": write_summary,
        "wall_seconds": wall_s,
    }


def _run_spilled_pipeline(
    msa_iter: Iterable[tuple[str, str, str]],
    *,
    source: str,
    holdout_dir: Path,
    out_dir: Path,
    exclude_pairs_dirs: Sequence[Path],
    mmseqs_bin: Path,
    align_backend: str,
    max_proposals: int,
    c30_cap: int,
    pairs_per_shard: int,
    workers: int,
    seed: int,
    screen_bit3: bool,
    spill_buckets: int = 64,
    spill_flush_rows: int = 100_000,
    tmp_parent: Path | None = None,
) -> dict[str, Any]:
    """Execute the full bounded-memory out-of-core extraction, dedup, screen, and shuffle."""
    if spill_buckets < 1:
        raise ValueError(f"spill_buckets must be >= 1, got {spill_buckets}")
    if spill_flush_rows < 1:
        raise ValueError(f"spill_flush_rows must be >= 1, got {spill_flush_rows}")

    t_start = time.perf_counter()
    if tmp_parent is not None:
        tmp_parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="evo_pairs_work_", dir=tmp_parent))
    with _sigterm_as_system_exit():
        try:
            pair_stage_dir = work_dir / "pair_stage"
            extracted_total, pairs_aligned, n_msas = _extract_msas_to_pair_buckets(
                msa_iter,
                pair_stage_dir,
                source=source,
                max_proposals=max_proposals,
                max_retained=max_proposals,
                seed=seed,
                align_backend=align_backend,
                workers=workers,
                num_buckets=spill_buckets,
                flush_rows=spill_flush_rows,
            )
            _log(
                f"Extracted {extracted_total:,} filtered pairs from {pairs_aligned:,} "
                f"aligned candidates across {n_msas:,} MSAs."
            )
            return _run_spilled_stages_from_pair_stage(
                work_dir,
                pair_stage_dir,
                extracted_total=extracted_total,
                pairs_aligned=pairs_aligned,
                n_msas=n_msas,
                t_start=t_start,
                source=source,
                holdout_dir=holdout_dir,
                out_dir=out_dir,
                exclude_pairs_dirs=exclude_pairs_dirs,
                mmseqs_bin=mmseqs_bin,
                max_proposals=max_proposals,
                c30_cap=c30_cap,
                pairs_per_shard=pairs_per_shard,
                workers=workers,
                seed=seed,
                screen_bit3=screen_bit3,
                spill_buckets=spill_buckets,
                spill_flush_rows=spill_flush_rows,
                delete_pair_stage_on_read=True,
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


def _run_spilled_pipeline_from_shards(
    input_dir: Path | str,
    *,
    source: str,
    holdout_dir: Path,
    out_dir: Path,
    exclude_pairs_dirs: Sequence[Path],
    mmseqs_bin: Path,
    align_backend: str,
    max_proposals: int,
    c30_cap: int,
    pairs_per_shard: int,
    workers: int,
    seed: int,
    screen_bit3: bool,
    allowed_seq_ids: set[str] | None = None,
    disallowed_flag_mask: int = 0xFFFF,
    min_depth: int = 2,
    spill_buckets: int = 64,
    spill_flush_rows: int = 100_000,
    tmp_parent: Path | None = None,
    resume_work_dir: Path | None = None,
    endpoint_url: str | None = None,
    prefetch: int = 1,
    s5cmd_bin: str = "s5cmd",
) -> dict[str, Any]:
    """Execute the spilled pipeline over Layer 1 Parquet shards (local or S3, resumable)."""
    if spill_buckets < 1:
        raise ValueError(f"spill_buckets must be >= 1, got {spill_buckets}")
    if spill_flush_rows < 1:
        raise ValueError(f"spill_flush_rows must be >= 1, got {spill_flush_rows}")
    if prefetch < 0:
        raise ValueError(f"prefetch must be >= 0, got {prefetch}")

    t_start = time.perf_counter()
    if tmp_parent is not None:
        tmp_parent.mkdir(parents=True, exist_ok=True)

    if resume_work_dir is not None:
        resume_work_dir.mkdir(parents=True, exist_ok=True)
        work_dir = resume_work_dir
        cleanup_work_dir = False
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="evo_pairs_work_", dir=tmp_parent))
        cleanup_work_dir = True

    s3_cache_parent: Path | None = None
    s3_cache_dir: Path | None = None
    if is_s3_uri(input_dir):
        cache_base = tmp_parent if tmp_parent is not None else work_dir
        s3_cache_parent = Path(tempfile.mkdtemp(prefix="evo_s3_l1_cache_", dir=cache_base))
        s3_cache_dir = s3_cache_parent / "shards"

    with _sigterm_as_system_exit():
        try:
            pair_stage_dir = work_dir / "pair_stage"
            if resume_work_dir is not None:
                extracted_total, pairs_aligned, n_msas = _extract_shards_to_pair_buckets(
                    input_dir,
                    pair_stage_dir,
                    source=source,
                    max_proposals=max_proposals,
                    max_retained=max_proposals,
                    seed=seed,
                    align_backend=align_backend,
                    workers=workers,
                    num_buckets=spill_buckets,
                    flush_rows=spill_flush_rows,
                    allowed_seq_ids=allowed_seq_ids,
                    disallowed_flag_mask=disallowed_flag_mask,
                    min_depth=min_depth,
                    endpoint_url=endpoint_url,
                    prefetch=prefetch,
                    s3_cache_dir=s3_cache_dir,
                    s5cmd_bin=s5cmd_bin,
                )
            else:
                msa_iter = iter_layer1_parquet_msas(
                    input_dir,
                    allowed_seq_ids=allowed_seq_ids,
                    disallowed_flag_mask=disallowed_flag_mask,
                    min_depth=min_depth,
                    endpoint_url=endpoint_url,
                    prefetch=prefetch,
                    cache_dir=s3_cache_dir,
                    s5cmd_bin=s5cmd_bin,
                )
                with closing_iterator(msa_iter):
                    extracted_total, pairs_aligned, n_msas = _extract_msas_to_pair_buckets(
                        msa_iter,
                        pair_stage_dir,
                        source=source,
                        max_proposals=max_proposals,
                        max_retained=max_proposals,
                        seed=seed,
                        align_backend=align_backend,
                        workers=workers,
                        num_buckets=spill_buckets,
                        flush_rows=spill_flush_rows,
                    )

            _log(
                f"Extracted {extracted_total:,} filtered pairs from {pairs_aligned:,} "
                f"aligned candidates across {n_msas:,} MSAs."
            )
            return _run_spilled_stages_from_pair_stage(
                work_dir,
                pair_stage_dir,
                extracted_total=extracted_total,
                pairs_aligned=pairs_aligned,
                n_msas=n_msas,
                t_start=t_start,
                source=source,
                holdout_dir=holdout_dir,
                out_dir=out_dir,
                exclude_pairs_dirs=exclude_pairs_dirs,
                mmseqs_bin=mmseqs_bin,
                max_proposals=max_proposals,
                c30_cap=c30_cap,
                pairs_per_shard=pairs_per_shard,
                workers=workers,
                seed=seed,
                screen_bit3=screen_bit3,
                spill_buckets=spill_buckets,
                spill_flush_rows=spill_flush_rows,
                delete_pair_stage_on_read=(resume_work_dir is None),
            )
        finally:
            if s3_cache_parent is not None:
                shutil.rmtree(s3_cache_parent, ignore_errors=True)
            if cleanup_work_dir:
                shutil.rmtree(work_dir, ignore_errors=True)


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
    parser.add_argument("--input-dir", type=str, required=True)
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
    parser.add_argument("--tmp-dir", type=Path, default=None)
    parser.add_argument("--s3-endpoint", type=str, default=None)
    parser.add_argument("--s3-prefetch", type=int, default=1)
    parser.add_argument("--resume-work-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Layer 2 evolutionary pair extraction."""
    args = _build_arg_parser().parse_args(argv)

    if args.workers < 1:
        raise ValueError(f"--workers must be >= 1, got {args.workers}")
    if args.pairs_per_shard < 1:
        raise ValueError(f"--pairs-per-shard must be >= 1, got {args.pairs_per_shard}")
    if args.s3_prefetch < 0:
        raise ValueError(f"--s3-prefetch must be >= 0, got {args.s3_prefetch}")

    budget = SOURCE_PRESETS[args.source]
    max_proposals = budget.max_proposals if args.max_proposals is None else args.max_proposals
    c30_cap = budget.c30_cap if args.c30_cap is None else args.c30_cap
    if max_proposals < 1:
        raise ValueError(f"--max-proposals must be >= 1, got {max_proposals}")
    if c30_cap < 1:
        raise ValueError(f"--c30-cap must be >= 1, got {c30_cap}")

    input_is_s3 = is_s3_uri(args.input_dir)
    if input_is_s3:
        if args.input_format != "parquet":
            raise ValueError(
                f"S3 --input-dir is only supported with --input-format parquet, "
                f"got {args.input_format!r}"
            )
    else:
        input_path = Path(args.input_dir)
        if not input_path.is_dir():
            raise FileNotFoundError(f"input-dir not found: {input_path}")

    if args.resume_work_dir is not None and args.input_format != "parquet":
        raise ValueError(
            f"--resume-work-dir is only supported with --input-format parquet, "
            f"got {args.input_format!r}"
        )

    if not args.mmseqs_bin.is_file():
        raise FileNotFoundError(f"mmseqs binary not found: {args.mmseqs_bin}")

    is_eval_split = args.source in _EVAL_SOURCES
    screen_bit3 = not is_eval_split
    _validate_holdout_screens(args.holdout_dir, screen_bit3=screen_bit3)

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

    # Validate --exclude-pairs-dir upfront before long alignment work begins.
    _collect_parquet_files(args.exclude_pairs_dir)

    _log(
        f"Starting Layer 2 pair extraction: source={args.source}, format={args.input_format}, "
        f"workers={args.workers}, max_proposals={max_proposals}, c30_cap={c30_cap}"
    )

    if args.input_format == "parquet":
        disallowed_mask = (
            (BIT_TRROSETTA | BIT_STRUCTURE | BIT_UNIREF_EVAL) if is_eval_split else 0xFFFF
        )
        summary = _run_spilled_pipeline_from_shards(
            args.input_dir if input_is_s3 else Path(args.input_dir),
            source=args.source,
            holdout_dir=args.holdout_dir,
            out_dir=args.out_dir,
            exclude_pairs_dirs=args.exclude_pairs_dir,
            mmseqs_bin=args.mmseqs_bin,
            align_backend=args.align_backend,
            max_proposals=max_proposals,
            c30_cap=c30_cap,
            pairs_per_shard=args.pairs_per_shard,
            workers=args.workers,
            seed=args.seed,
            screen_bit3=screen_bit3,
            allowed_seq_ids=allowed_seq_ids,
            disallowed_flag_mask=disallowed_mask,
            min_depth=2,
            tmp_parent=args.tmp_dir,
            resume_work_dir=args.resume_work_dir,
            endpoint_url=args.s3_endpoint,
            prefetch=args.s3_prefetch,
        )
    else:
        msa_iter = iter_a3m_dir_msas(
            Path(args.input_dir),
            allowed_family_ids=allowed_seq_ids,
        )
        summary = _run_spilled_pipeline(
            msa_iter,
            source=args.source,
            holdout_dir=args.holdout_dir,
            out_dir=args.out_dir,
            exclude_pairs_dirs=args.exclude_pairs_dir,
            mmseqs_bin=args.mmseqs_bin,
            align_backend=args.align_backend,
            max_proposals=max_proposals,
            c30_cap=c30_cap,
            pairs_per_shard=args.pairs_per_shard,
            workers=args.workers,
            seed=args.seed,
            screen_bit3=screen_bit3,
            tmp_parent=args.tmp_dir,
        )

    summary["input_dir"] = str(args.input_dir)
    summary["input_format"] = args.input_format

    _atomic_write_text(args.out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    write_summary = summary["write_summary"]
    _log(
        f"Layer 2 extraction complete in {summary['wall_seconds']}s: "
        f"{write_summary['total_rows']:,} pairs."
    )


if __name__ == "__main__":
    main()
