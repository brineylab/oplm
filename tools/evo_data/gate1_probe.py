"""Gate 1 10k-cluster MSA-recipe diagnostic probe: stratified sampling and report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
from tools.evo_data.schemas import (
    DIVERGENCE_BINS,
    MANIFEST_SCHEMA,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

FULL_SCALE_CLUSTERS: int = 35_360_000
LEN_SHORT_MAX: int = 1022
INDEL_BUCKETS: tuple[str, ...] = ("1", "2-3", "4-10", "11-50")
_CIGAR_RUN_RE = re.compile(r"([0-9]+)([=XID])")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` atomically via a sibling temporary file."""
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


def _stratum_key(seq_len: int, n_members: int | None) -> str:
    """Map sequence length and optional cluster size to a Gate 1 stratum key."""
    len_bin = "len_50_1022" if seq_len <= LEN_SHORT_MAX else "len_1023_2046"
    if n_members is None:
        return len_bin
    if n_members <= 1:
        nm_bin = "nm_1"
    elif n_members <= 10:
        nm_bin = "nm_2_10"
    else:
        nm_bin = "nm_gt10"
    return f"{len_bin}__{nm_bin}"


def _all_strata(with_members: bool) -> list[str]:
    len_bins = ("len_50_1022", "len_1023_2046")
    if not with_members:
        return list(len_bins)
    nm_bins = ("nm_1", "nm_2_10", "nm_gt10")
    return [f"{lb}__{nb}" for lb in len_bins for nb in nm_bins]


def _parse_member_count(mem_val: object) -> int:
    """Parse ``n_members`` / ``cluster_size`` / ``members`` cell values into a positive count."""
    if mem_val is None:
        return 1
    if isinstance(mem_val, (list, tuple, set, frozenset)):
        return max(1, len(mem_val))
    if isinstance(mem_val, (int, float)) and not isinstance(mem_val, bool):
        return max(1, int(mem_val))
    if isinstance(mem_val, str):
        stripped = mem_val.strip()
        if not stripped:
            return 1
        try:
            return max(1, int(stripped))
        except ValueError:
            pass
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
            if isinstance(parsed, list):
                return max(1, len(parsed))
        parts = [tok for tok in re.split(r"[,;\s|]+", stripped) if tok]
        return max(1, len(parts))
    raise TypeError(f"Unsupported member count/list value type {type(mem_val).__name__}")


def _load_uniref_member_counts(uniref_train_dir: Path) -> dict[str, int]:
    """Stream UniRef50 training shards and extract ``sequence_id -> n_members``."""
    if not uniref_train_dir.is_dir():
        raise FileNotFoundError(f"uniref_train_dir not found: {uniref_train_dir}")
    shards = sorted(uniref_train_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No Parquet shards found in {uniref_train_dir}")

    counts: dict[str, int] = {}
    for shard_path in shards:
        pf = pq.ParquetFile(shard_path)
        names = pf.schema_arrow.names
        member_col: str | None = None
        for candidate in ("n_members", "cluster_size", "members"):
            if candidate in names:
                member_col = candidate
                break
        cols = ["sequence_id"] + ([member_col] if member_col is not None else [])
        for batch in pf.iter_batches(batch_size=50_000, columns=cols):
            sids = batch.column(0).to_pylist()
            if member_col is None:
                for sid in sids:
                    if sid is not None:
                        counts[str(sid)] = 1
            else:
                mems = batch.column(1).to_pylist()
                for sid, mem_val in zip(sids, mems, strict=True):
                    if sid is None:
                        continue
                    counts[str(sid)] = _parse_member_count(mem_val)
    return counts


def sample_gate1_manifest(
    manifest_dir: Path,
    uniref_members: Mapping[str, int] | None,
    out_shard: Path,
    *,
    n_queries: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Stream manifest shards and draw a stratified Gate 1 sample of ``holdout_flags == 0`` rows.

    Uses bounded per-stratum Vitter Algorithm R reservoirs (capacity ``n_queries`` per stratum)
    so memory remains O(``n_queries``) even on the full 35.36M-row manifest, with water-filling
    backfill from populated strata when any stratum is sparse.

    Args:
        manifest_dir: Directory containing ``shard-*.parquet`` manifest files.
        uniref_members: Optional mapping from ``sequence_id`` to UniRef50 ``n_members``.
            When provided, stratifies across 2 length bins x 3 ``n_members`` bins; otherwise
            stratifies across the 2 length bins.
        out_shard: Output Parquet path for the sampled manifest shard.
        n_queries: Target number of sampled queries.
        seed: Random seed for reservoir sampling and output shuffling.

    Returns:
        Summary dictionary describing sampled counts and per-stratum statistics.
    """
    if n_queries < 1:
        raise ValueError(f"n_queries must be >= 1, got {n_queries}")
    shards = sorted(manifest_dir.glob("shard-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No shard-*.parquet files found in {manifest_dir}")

    with_members = uniref_members is not None
    strata = _all_strata(with_members)
    reservoirs: dict[str, list[tuple[str, str, int]]] = {s: [] for s in strata}
    seen_per_stratum: dict[str, int] = {s: 0 for s in strata}
    rng = random.Random(seed)

    total_scanned = 0
    total_eligible = 0

    for shard_path in shards:
        pf = pq.ParquetFile(shard_path)
        for batch in pf.iter_batches(
            batch_size=50_000, columns=["sequence_id", "sequence", "holdout_flags"]
        ):
            sids = batch.column(0).to_pylist()
            seqs = batch.column(1).to_pylist()
            flags = batch.column(2).to_pylist()
            total_scanned += len(sids)

            for sid, seq, flag in zip(sids, seqs, flags, strict=True):
                if int(flag) != 0:
                    continue
                total_eligible += 1
                sid_str = str(sid)
                seq_str = str(seq)
                n_mem = uniref_members.get(sid_str, 1) if uniref_members is not None else None
                key = _stratum_key(len(seq_str), n_mem)
                seen_per_stratum[key] += 1
                seen = seen_per_stratum[key]
                res = reservoirs[key]
                if len(res) < n_queries:
                    res.append((sid_str, seq_str, 0))
                else:
                    idx = rng.randrange(seen)
                    if idx < n_queries:
                        res[idx] = (sid_str, seq_str, 0)

    if total_eligible == 0:
        raise ValueError(f"No holdout_flags == 0 rows found in {manifest_dir}")

    # Water-filling allocation across strata with smooth sparse-stratum backfill.
    alloc: dict[str, int] = {s: 0 for s in strata}
    remaining = min(n_queries, sum(len(reservoirs[s]) for s in strata))
    while remaining > 0:
        active = [s for s in strata if alloc[s] < len(reservoirs[s])]
        if not active:
            break
        if remaining < len(active):
            for s in active[:remaining]:
                alloc[s] += 1
            remaining = 0
            break
        quota = remaining // len(active)
        for s in active:
            give = min(quota, len(reservoirs[s]) - alloc[s])
            alloc[s] += give
            remaining -= give

    selected: list[tuple[str, str, int]] = []
    sampled_per_stratum: dict[str, int] = {}
    for s in strata:
        res = reservoirs[s]
        rng.shuffle(res)
        take = alloc[s]
        sampled_per_stratum[s] = take
        selected.extend(res[:take])

    rng.shuffle(selected)

    table = pa.Table.from_pydict(
        {
            "sequence_id": [row[0] for row in selected],
            "sequence": [row[1] for row in selected],
            "holdout_flags": [row[2] for row in selected],
        },
        schema=MANIFEST_SCHEMA,
    )
    _atomic_write_parquet(table, out_shard, compression_level=3, row_group_size=10_000)

    return {
        "out_shard": str(out_shard),
        "n_requested": n_queries,
        "n_sampled": len(selected),
        "total_eligible": total_eligible,
        "total_scanned": total_scanned,
        "shards_read": len(shards),
        "seed": seed,
        "stratified_by_members": with_members,
        "stratum_seen": seen_per_stratum,
        "stratum_sampled": sampled_per_stratum,
    }


def _parse_cigar_ops(cigar: str) -> list[tuple[int, str]]:
    """Parse an extended CIGAR string into ``[(count, op), ...]`` without building strings."""
    if not cigar:
        raise ValueError("CIGAR string must not be empty")
    runs: list[tuple[int, str]] = []
    pos = 0
    for match in _CIGAR_RUN_RE.finditer(cigar):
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


def _analyze_pairs_dir(
    pairs_dir: Path,
    *,
    n_queries: int | None,
    target_family_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Stream Layer 2 bin shards to compute deep-pair yield, indel histograms, and terminal gaps."""
    if not pairs_dir.is_dir():
        raise FileNotFoundError(f"Pairs directory not found: {pairs_dir}")

    bin_counts: dict[str, int] = {b: 0 for b in DIVERGENCE_BINS}
    indel_hist: dict[str, int] = {k: 0 for k in INDEL_BUCKETS}
    total_indels = 0
    indels_gt50 = 0
    terminal_gap_pairs = 0
    total_pairs = 0
    shards_read = 0
    matched_family_ids: set[str] = set()
    family_digests: set[bytes] = set()

    for bin_name in DIVERGENCE_BINS:
        bin_dir = pairs_dir / bin_name
        if not bin_dir.is_dir():
            continue
        shards = sorted(bin_dir.glob("shard-*.parquet"))
        if not shards:
            shards = sorted(bin_dir.glob("*.parquet"))
        for shard_path in shards:
            shards_read += 1
            pf = pq.ParquetFile(shard_path)
            for batch in pf.iter_batches(batch_size=50_000, columns=["cigar", "family_id"]):
                cigars = batch.column(0).to_pylist()
                families = batch.column(1).to_pylist()
                n_batch = len(cigars)
                bin_counts[bin_name] += n_batch
                total_pairs += n_batch

                for cigar, fam in zip(cigars, families, strict=True):
                    fam_str = str(fam)
                    if target_family_ids is not None and fam_str in target_family_ids:
                        matched_family_ids.add(fam_str)
                    family_digests.add(hashlib.blake2b(fam_str.encode(), digest_size=8).digest())

                    runs = _parse_cigar_ops(str(cigar))
                    if runs[0][1] in ("I", "D") or runs[-1][1] in ("I", "D"):
                        terminal_gap_pairs += 1
                    for count, op in runs:
                        if op in ("I", "D"):
                            total_indels += 1
                            if count == 1:
                                indel_hist["1"] += 1
                            elif count <= 3:
                                indel_hist["2-3"] += 1
                            elif count <= 10:
                                indel_hist["4-10"] += 1
                            elif count <= 50:
                                indel_hist["11-50"] += 1
                            else:
                                indels_gt50 += 1

    indel_hist_norm = {
        k: (indel_hist[k] / total_indels if total_indels > 0 else 0.0) for k in INDEL_BUCKETS
    }
    deep_pairs = bin_counts["deep"]
    deep_fraction = deep_pairs / total_pairs if total_pairs > 0 else 0.0
    deep_pairs_per_query = (
        deep_pairs / n_queries if (n_queries is not None and n_queries > 0) else None
    )
    terminal_gap_rate = terminal_gap_pairs / total_pairs if total_pairs > 0 else 0.0

    survival_rate: float | None = None
    filter_survival_rate: float | None = None
    summary_path = pairs_dir / "summary.json"
    if summary_path.is_file():
        try:
            meta = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                aligned = meta.get("pairs_aligned")
                written = meta.get("pairs_written")
                if written is None:
                    write_summary = meta.get("write_summary")
                    if isinstance(write_summary, dict):
                        written = write_summary.get("total_rows")
                passed = meta.get("pairs_passed_filters")
                if (
                    isinstance(aligned, (int, float))
                    and not isinstance(aligned, bool)
                    and aligned > 0
                ):
                    if isinstance(written, (int, float)) and not isinstance(written, bool):
                        survival_rate = float(written) / float(aligned)
                    if isinstance(passed, (int, float)) and not isinstance(passed, bool):
                        filter_survival_rate = float(passed) / float(aligned)
        except (OSError, ValueError):
            survival_rate = None
            filter_survival_rate = None

    return {
        "pairs_dir": str(pairs_dir),
        "shards_read": shards_read,
        "total_pairs": total_pairs,
        "bin_counts": bin_counts,
        "deep_pairs": deep_pairs,
        "deep_fraction": deep_fraction,
        "deep_pairs_per_query": deep_pairs_per_query,
        "unique_families": len(family_digests),
        "survival_rate": survival_rate,
        "filter_survival_rate": filter_survival_rate,
        "indel_length_histogram": indel_hist,
        "indel_length_distribution": indel_hist_norm,
        "total_indels": total_indels,
        "indels_gt50": indels_gt50,
        "terminal_gap_pairs": terminal_gap_pairs,
        "terminal_gap_rate": terminal_gap_rate,
        "matched_family_ids": matched_family_ids,
    }


def _scan_msa_depths(
    msa_pq: Path,
    *,
    filter_ids: set[str] | None = None,
    min_depth_threshold: int = 10,
) -> tuple[int, set[str]]:
    """Stream an MSA Parquet file and return ``(n_rows, matching_ids)``.

    When ``filter_ids`` is None, returns ``sequence_id``s with ``msa_depth < 5`` (shallow
    clusters). When ``filter_ids`` is provided, returns the subset of ``filter_ids`` whose
    ``msa_depth >= min_depth_threshold``.
    """
    if not msa_pq.is_file():
        raise FileNotFoundError(f"MSA Parquet file not found: {msa_pq}")
    pf = pq.ParquetFile(msa_pq)
    n_rows = 0
    matched_ids: set[str] = set()
    for batch in pf.iter_batches(batch_size=50_000, columns=["sequence_id", "msa_depth"]):
        sids = batch.column(0).to_pylist()
        dvals = batch.column(1).to_pylist()
        n_rows += len(sids)
        for sid, depth in zip(sids, dvals, strict=True):
            sid_str = str(sid)
            d_int = int(depth)
            if filter_ids is None:
                if d_int < 5:
                    matched_ids.add(sid_str)
            elif sid_str in filter_ids and d_int >= min_depth_threshold:
                matched_ids.add(sid_str)
    if n_rows == 0:
        raise ValueError(f"MSA Parquet file is empty: {msa_pq}")
    return n_rows, matched_ids


def compute_gate1_report(
    u30_msa_pq: Path,
    full_msa_pq: Path,
    u30_pairs_dir: Path,
    full_pairs_dir: Path,
    hhblits_pairs_dir: Path | None,
    *,
    timing: Mapping[str, float],
    disk_limit_tb: float = 2.5,
) -> dict[str, Any]:
    """Compare ``uniref30``-only vs. ``uniref30 + envdb`` Gate 1 outputs and decide Approach 1/2.

    Args:
        u30_msa_pq: Gate 1 Layer 1 Parquet produced with ``uniref30`` only.
        full_msa_pq: Gate 1 Layer 1 Parquet produced with ``uniref30 + envdb``.
        u30_pairs_dir: Gate 1 Layer 2 pair directory for ``u30``.
        full_pairs_dir: Gate 1 Layer 2 pair directory for ``full``.
        hhblits_pairs_dir: Optional HHblits reference Layer 2 directory (TrRosetta/OPS).
        timing: Mapping containing ``u30_sec`` and ``full_sec`` (plus optional
            ``num_gpus`` / ``u30_num_gpus`` / ``full_num_gpus``, defaulting to 1.0).
        disk_limit_tb: Maximum projected Layer 1 footprint in TB before triggering early exit.

    Returns:
        Structured report dictionary with rescue rate, deep-pair yield, indel-length
        histograms, terminal-gap stats, 35.36M projections, and ``recommendation``.
    """
    if "u30_sec" not in timing or "full_sec" not in timing:
        raise ValueError("timing must contain 'u30_sec' and 'full_sec'")
    u30_sec = float(timing["u30_sec"])
    full_sec = float(timing["full_sec"])
    u30_gpus = float(timing.get("u30_num_gpus", timing.get("num_gpus", 1.0)))
    full_gpus = float(timing.get("full_num_gpus", timing.get("num_gpus", 1.0)))
    if u30_sec <= 0 or full_sec <= 0 or u30_gpus <= 0 or full_gpus <= 0:
        raise ValueError("timing seconds and GPU counts must be > 0")

    u30_rows, u30_shallow_ids = _scan_msa_depths(u30_msa_pq)
    full_rows, full_rescued_depth_ids = _scan_msa_depths(
        full_msa_pq, filter_ids=u30_shallow_ids, min_depth_threshold=10
    )

    u30_pair_stats = _analyze_pairs_dir(u30_pairs_dir, n_queries=u30_rows)
    full_pair_stats = _analyze_pairs_dir(
        full_pairs_dir,
        n_queries=full_rows,
        target_family_ids=full_rescued_depth_ids,
    )
    hhblits_pair_stats = (
        _analyze_pairs_dir(hhblits_pairs_dir, n_queries=None)
        if hhblits_pairs_dir is not None
        else None
    )

    rescued_with_pairs = len(full_pair_stats["matched_family_ids"])
    dark_cluster_rescue_rate = rescued_with_pairs / len(u30_shallow_ids) if u30_shallow_ids else 0.0

    u30_bytes_per_row = u30_msa_pq.stat().st_size / u30_rows
    full_bytes_per_row = full_msa_pq.stat().st_size / full_rows
    u30_projected_tb = u30_bytes_per_row * FULL_SCALE_CLUSTERS / (1024.0**4)
    full_projected_tb = full_bytes_per_row * FULL_SCALE_CLUSTERS / (1024.0**4)
    u30_projected_node_days = (
        (u30_sec * u30_gpus / 8.0) * (FULL_SCALE_CLUSTERS / u30_rows) / 86400.0
    )
    full_projected_node_days = (
        (full_sec * full_gpus / 8.0) * (FULL_SCALE_CLUSTERS / full_rows) / 86400.0
    )
    u30_recommended_num_shards = 354 if (u30_projected_tb * 1024.0 / 354.0 <= 2.5) else 708
    full_recommended_num_shards = 354 if (full_projected_tb * 1024.0 / 354.0 <= 2.5) else 708

    indel_tv_distance: float | None = None
    if (
        hhblits_pair_stats is not None
        and full_pair_stats["total_indels"] > 0
        and hhblits_pair_stats["total_indels"] > 0
    ):
        p = full_pair_stats["indel_length_distribution"]
        q = hhblits_pair_stats["indel_length_distribution"]
        indel_tv_distance = 0.5 * sum(abs(p[k] - q[k]) for k in INDEL_BUCKETS)

    early_exit_reasons: list[str] = []
    if dark_cluster_rescue_rate < 0.10:
        early_exit_reasons.append(f"dark_cluster_rescue_rate={dark_cluster_rescue_rate:.4f} < 0.10")
    if full_projected_tb > disk_limit_tb:
        early_exit_reasons.append(
            f"full_projected_tb={full_projected_tb:.4f} > disk_limit_tb={disk_limit_tb:.4f}"
        )
    if indel_tv_distance is not None and indel_tv_distance > 0.35:
        early_exit_reasons.append(f"indel_tv_distance={indel_tv_distance:.4f} > 0.35")

    recommendation = "approach_1_early_exit" if early_exit_reasons else "carry_both_to_gate2"

    def _public_arm(stats: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in stats.items() if k != "matched_family_ids"}

    arms: dict[str, Any] = {
        "u30": _public_arm(u30_pair_stats),
        "full": _public_arm(full_pair_stats),
    }
    if hhblits_pair_stats is not None:
        arms["hhblits"] = _public_arm(hhblits_pair_stats)

    return {
        "full_scale_clusters": FULL_SCALE_CLUSTERS,
        "u30_rows": u30_rows,
        "full_rows": full_rows,
        "n_u30_shallow": len(u30_shallow_ids),
        "n_rescued_depth_only": len(full_rescued_depth_ids),
        "n_rescued_with_pairs": rescued_with_pairs,
        "dark_cluster_rescue_rate": dark_cluster_rescue_rate,
        "u30_bytes_per_row": u30_bytes_per_row,
        "full_bytes_per_row": full_bytes_per_row,
        "u30_projected_tb": u30_projected_tb,
        "full_projected_tb": full_projected_tb,
        "u30_projected_node_days": u30_projected_node_days,
        "full_projected_node_days": full_projected_node_days,
        "u30_recommended_num_shards": u30_recommended_num_shards,
        "full_recommended_num_shards": full_recommended_num_shards,
        "disk_limit_tb": disk_limit_tb,
        "indel_tv_distance_full_vs_hhblits": indel_tv_distance,
        "early_exit_reasons": early_exit_reasons,
        "recommendation": recommendation,
        "arms": arms,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gate 1 10k-cluster MSA-recipe diagnostic probe.")
    parser.add_argument("--mode", choices=("sample", "report"), required=True)
    # sample mode flags
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--out-shard", type=Path, default=None)
    parser.add_argument("--n-queries", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--uniref-train-dir", type=Path, default=None)
    # report mode flags
    parser.add_argument("--u30-msa", type=Path, default=None)
    parser.add_argument("--full-msa", type=Path, default=None)
    parser.add_argument("--u30-pairs", type=Path, default=None)
    parser.add_argument("--full-pairs", type=Path, default=None)
    parser.add_argument("--hhblits-pairs", type=Path, default=None)
    parser.add_argument("--u30-sec", type=float, default=None)
    parser.add_argument("--full-sec", type=float, default=None)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--disk-limit-tb", type=float, default=2.5)
    parser.add_argument("--out-json", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Gate 1 stratified manifest sampling and diagnostic reporting."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.mode == "sample":
        if args.manifest_dir is None or args.out_shard is None:
            parser.error("--mode sample requires --manifest-dir and --out-shard")
        members = (
            _load_uniref_member_counts(args.uniref_train_dir)
            if args.uniref_train_dir is not None
            else None
        )
        summary = sample_gate1_manifest(
            args.manifest_dir,
            members,
            args.out_shard,
            n_queries=args.n_queries,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2))
        return

    required_report = (
        args.u30_msa,
        args.full_msa,
        args.u30_pairs,
        args.full_pairs,
        args.u30_sec,
        args.full_sec,
    )
    if any(val is None for val in required_report):
        parser.error(
            "--mode report requires --u30-msa, --full-msa, --u30-pairs, --full-pairs, "
            "--u30-sec, and --full-sec"
        )
    report = compute_gate1_report(
        args.u30_msa,
        args.full_msa,
        args.u30_pairs,
        args.full_pairs,
        args.hhblits_pairs,
        timing={
            "u30_sec": float(args.u30_sec),
            "full_sec": float(args.full_sec),
            "num_gpus": float(args.num_gpus),
        },
        disk_limit_tb=args.disk_limit_tb,
    )
    rendered = json.dumps(report, indent=2) + "\n"
    if args.out_json is not None:
        _atomic_write_text(args.out_json, rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
