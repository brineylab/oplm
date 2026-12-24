"""§9 verification suite for Layer 1/Layer 2 Parquets and HF dataset-card generator."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tools.evo_data.s3_stream import (
    closing_iterator,
    is_s3_uri,
    iter_prefetched_s3_files,
    list_s3_parquet_uris,
)
from tools.evo_data.schemas import (
    BIT_EVO_VALTEST,
    BIT_STRUCTURE,
    BIT_TRROSETTA,
    BIT_UNIREF_EVAL,
    DIVERGENCE_BINS,
    MAX_DISTANCE_T,
    MAX_INDEL_FRAC,
    MAX_INDEL_LEN,
    MAX_SEQ_LEN,
    MEDIUM_T_MAX,
    MIN_DISTANCE_T,
    MIN_RECIPROCAL_COV,
    MIN_SEQ_LEN,
    MSA_SCHEMA,
    PAIR_SCHEMA,
    SHORT_T_MAX,
    apply_cigar,
    parse_a3m_text,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

_VALID_PROTEIN_RE = r"\A[ACDEFGHIKLMNPQRSTVWY]+\z"
_VALID_PROTEIN_OPTS = pc.MatchSubstringOptions(pattern=_VALID_PROTEIN_RE)
_ID128_DTYPE = np.dtype([("hi", "<u8"), ("lo", "<u8")])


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


class _StreamingAutocorr:
    """O(1)-memory streaming Pearson lag-1 autocorrelation and standard deviation."""

    def __init__(self) -> None:
        self.n_values: int = 0
        self.n_pairs: int = 0
        self._offset: float | None = None
        self._prev: float | None = None
        self._sum_v: float = 0.0
        self._sum_v2: float = 0.0
        self._sum_x: float = 0.0
        self._sum_y: float = 0.0
        self._sum_x2: float = 0.0
        self._sum_y2: float = 0.0
        self._sum_xy: float = 0.0

    def update(self, values: np.ndarray) -> None:
        """Incorporate a contiguous 1D array of observations in row order."""
        if values.size == 0:
            return
        vals = values.astype(np.float64, copy=False)
        if self._offset is None:
            self._offset = float(vals[0])
        d = vals - self._offset
        self.n_values += int(d.size)
        self._sum_v += float(d.sum())
        self._sum_v2 += float(np.dot(d, d))

        if self._prev is not None:
            px = self._prev - self._offset
            py = float(d[0])
            self.n_pairs += 1
            self._sum_x += px
            self._sum_y += py
            self._sum_x2 += px * px
            self._sum_y2 += py * py
            self._sum_xy += px * py

        if d.size > 1:
            a = d[:-1]
            b = d[1:]
            self.n_pairs += int(a.size)
            self._sum_x += float(a.sum())
            self._sum_y += float(b.sum())
            self._sum_x2 += float(np.dot(a, a))
            self._sum_y2 += float(np.dot(b, b))
            self._sum_xy += float(np.dot(a, b))

        self._prev = float(vals[-1])

    def stats(self) -> tuple[int, float, float]:
        """Return ``(n_values, lag1_autocorr_r, std)``."""
        if self.n_values == 0:
            return 0, 0.0, 0.0
        mean_v = self._sum_v / self.n_values
        var_v = max(0.0, self._sum_v2 / self.n_values - mean_v * mean_v)
        std = math.sqrt(var_v)
        if self.n_pairs < 2 or std == 0.0:
            return self.n_values, 0.0, std
        mx = self._sum_x / self.n_pairs
        my = self._sum_y / self.n_pairs
        vx = max(0.0, self._sum_x2 / self.n_pairs - mx * mx)
        vy = max(0.0, self._sum_y2 / self.n_pairs - my * my)
        if vx <= 0.0 or vy <= 0.0:
            return self.n_values, 0.0, std
        cov = self._sum_xy / self.n_pairs - mx * my
        r = cov / math.sqrt(vx * vy)
        r = max(-1.0, min(1.0, r))
        return self.n_values, r, std


def _hash_strings_128(strings: Sequence[str]) -> np.ndarray:
    """Hash a batch of strings into a compact 128-bit structured NumPy array."""
    buf = bytearray(len(strings) * 16)
    blake = hashlib.blake2b
    for idx, s in enumerate(strings):
        off = idx * 16
        buf[off : off + 16] = blake(s.encode("utf-8"), digest_size=16).digest()
    return np.frombuffer(buf, dtype=_ID128_DTYPE).copy()


def _hash_pair_ids_64(pair_ids: Sequence[str]) -> np.ndarray:
    """Convert 16-char hex ``pair_id`` strings (or arbitrary strings) into ``uint64``."""
    out = np.empty(len(pair_ids), dtype=np.uint64)
    for idx, pid in enumerate(pair_ids):
        if len(pid) == 16:
            try:
                out[idx] = int(pid, 16)
                continue
            except ValueError:
                pass
        digest = hashlib.blake2b(pid.encode("utf-8"), digest_size=8).digest()
        out[idx] = int.from_bytes(digest, "big")
    return out


def _pc_all_true(bool_arr: pa.Array) -> bool:
    """Return True iff every element in a boolean Arrow array is True."""
    return bool(pc.call_function("all", [bool_arr]).as_py())


def _assert_non_empty_strings(str_col: pa.Array, field_name: str, shard_path: Path) -> None:
    """Raise AssertionError if any string in ``str_col`` is empty."""
    lengths = pc.call_function("utf8_length", [str_col]).to_numpy(zero_copy_only=False)
    if np.any(lengths < 1):
        raise AssertionError(f"Empty {field_name} found in {shard_path}")


def _assert_valid_sequences(seq_col: pa.Array, label: str) -> np.ndarray:
    """Validate protein length and standard-AA alphabet via C++ Arrow kernels; return lengths."""
    lengths = pc.call_function("utf8_length", [seq_col]).to_numpy(zero_copy_only=False)
    if np.any((lengths < MIN_SEQ_LEN) | (lengths > MAX_SEQ_LEN)):
        raise AssertionError(f"{label} sequence length outside [{MIN_SEQ_LEN}, {MAX_SEQ_LEN}]")
    valid_aas = pc.call_function("match_substring_regex", [seq_col], options=_VALID_PROTEIN_OPTS)
    if not _pc_all_true(valid_aas):
        raise AssertionError(f"{label} contains non-standard amino acid characters")
    return lengths


def verify_layer1(
    msa_dir: Path | str,
    *,
    deep_check_shards: int = 20,
    deep_check_rows: int = 500,
    require_all_bits: bool = True,
    require_near_clones: bool = False,
    endpoint_url: str | None = None,
    prefetch: int = 1,
    tmp_dir: Path | None = None,
    s5cmd_bin: str = "s5cmd",
) -> dict[str, Any]:
    """Verify Layer 1 ``MSA_SCHEMA`` Parquet shards against §9 acceptance criteria.

    Args:
        msa_dir: Local directory or ``s3://`` URI prefix containing Layer 1
            ``shard-*.parquet`` files.
        deep_check_shards: Maximum number of leading shards to sample for A3M parsing checks.
        deep_check_rows: Maximum total rows to parse and inspect in A3M deep checks.
        require_all_bits: If True, assert non-zero row counts for all four holdout bits (0–3).
        require_near_clones: If True, always require >=1 homolog with 95–99% match-column
            identity; otherwise enforced automatically when ``multi_seq_checked >= 500``.
        endpoint_url: Optional custom S3 endpoint URL when ``msa_dir`` is an ``s3://`` URI.
        prefetch: Number of S3 shards to prefetch ahead of verification (``0`` = synchronous).
        tmp_dir: Optional parent directory for transient S3 download cache.
        s5cmd_bin: Executable name or path for ``s5cmd``.

    Returns:
        Summary dictionary of counts, holdout bit coverage, A3M checks, and autocorrelation.

    Raises:
        AssertionError: On any §9 schema, uniqueness, value, A3M, holdout, or shuffle violation.
        ValueError: If ``prefetch < 0``.
    """
    if prefetch < 0:
        raise ValueError(f"prefetch must be >= 0, got {prefetch}")

    use_s3 = is_s3_uri(msa_dir)
    shard_uris: list[str] = []
    local_shards: list[Path] = []
    if use_s3:
        try:
            shard_uris = list_s3_parquet_uris(
                str(msa_dir),
                endpoint_url=endpoint_url,
                pattern="shard-*.parquet",
                s5cmd_bin=s5cmd_bin,
            )
        except FileNotFoundError as exc:
            if exc.errno is None:
                raise AssertionError(f"No shard-*.parquet files found in {msa_dir}") from exc
            raise
        num_shards = len(shard_uris)
    else:
        local_shards = sorted(Path(msa_dir).glob("shard-*.parquet"))
        if not local_shards:
            raise AssertionError(f"No shard-*.parquet files found in {msa_dir}")
        num_shards = len(local_shards)

    total_rows = 0
    id_chunks: list[np.ndarray] = []
    len_autocorr = _StreamingAutocorr()

    bit_counts = {
        "bit0_trrosetta": 0,
        "bit1_structure": 0,
        "bit2_uniref_eval": 0,
        "bit3_evo_valtest": 0,
        "unflagged": 0,
    }

    spot_shard_limit = min(num_shards, max(0, deep_check_shards))
    per_shard_budget = (
        max(1, math.ceil(deep_check_rows / spot_shard_limit))
        if (spot_shard_limit > 0 and deep_check_rows > 0)
        else 0
    )
    deep_checked_rows = 0
    multi_seq_checked = 0
    multi_seq_with_insertions = 0
    multi_seq_with_near_clones = 0

    light_cols = [
        "sequence_id",
        "sequence",
        "msa_depth",
        "neff",
        "neff_sqrt_l",
        "n_insert_seqs",
        "n_uniref30_hits",
        "n_envdb_hits",
        "c30_cluster_id",
        "holdout_flags",
    ]

    cache_root: Path | None = None
    if use_s3:
        if tmp_dir is not None:
            tmp_dir.mkdir(parents=True, exist_ok=True)
        cache_root = Path(tempfile.mkdtemp(prefix="evo_verify_l1_s3_", dir=tmp_dir))

    try:
        shard_stream: Iterator[Path]
        if use_s3:
            assert cache_root is not None
            prefetched = iter_prefetched_s3_files(
                shard_uris,
                cache_root / "shards",
                endpoint_url=endpoint_url,
                prefetch=prefetch,
                s5cmd_bin=s5cmd_bin,
            )

            def _s3_paths() -> Iterator[Path]:
                with closing_iterator(prefetched):
                    for _name, local_path in prefetched:
                        yield local_path

            shard_stream = _s3_paths()
        else:
            shard_stream = iter(local_shards)

        with closing_iterator(shard_stream):
            for shard_idx, shard_path in enumerate(shard_stream):
                pf = pq.ParquetFile(shard_path)
                try:
                    if not pf.schema_arrow.equals(MSA_SCHEMA):
                        raise AssertionError(
                            f"Schema mismatch in {shard_path}: "
                            f"got {pf.schema_arrow}, expected {MSA_SCHEMA}"
                        )
                    if pf.metadata.num_rows == 0:
                        continue

                    # Check null counts across all columns via row-group metadata / streaming.
                    for batch in pf.iter_batches(batch_size=50_000, columns=light_cols):
                        for col_name, col_arr in zip(light_cols, batch.columns, strict=True):
                            if col_arr.null_count > 0:
                                raise AssertionError(
                                    f"Null values found in column {col_name} of {shard_path}"
                                )

                        n_batch = batch.num_rows
                        total_rows += n_batch

                        seq_ids = batch.column(0).to_pylist()
                        _assert_non_empty_strings(batch.column(0), "sequence_id", shard_path)
                        id_chunks.append(_hash_strings_128(seq_ids))

                        lengths = _assert_valid_sequences(
                            batch.column(1), f"Layer 1 ({shard_path.name})"
                        )
                        len_autocorr.update(lengths)

                        depths = batch.column(2).to_numpy(zero_copy_only=False)
                        if np.any(depths < 1):
                            raise AssertionError(f"msa_depth < 1 found in {shard_path}")

                        neff = batch.column(3).to_numpy(zero_copy_only=False)
                        if not np.all(np.isfinite(neff) & (neff >= 1.0)):
                            raise AssertionError(f"neff < 1.0 or non-finite found in {shard_path}")

                        neff_sqrt_l = batch.column(4).to_numpy(zero_copy_only=False)
                        if not np.all(np.isfinite(neff_sqrt_l) & (neff_sqrt_l > 0.0)):
                            raise AssertionError(f"Invalid neff_sqrt_l found in {shard_path}")

                        _assert_non_empty_strings(batch.column(8), "c30_cluster_id", shard_path)

                        flags = batch.column(9).to_numpy(zero_copy_only=False)
                        bit_counts["bit0_trrosetta"] += int(np.count_nonzero(flags & BIT_TRROSETTA))
                        bit_counts["bit1_structure"] += int(np.count_nonzero(flags & BIT_STRUCTURE))
                        bit_counts["bit2_uniref_eval"] += int(
                            np.count_nonzero(flags & BIT_UNIREF_EVAL)
                        )
                        bit_counts["bit3_evo_valtest"] += int(
                            np.count_nonzero(flags & BIT_EVO_VALTEST)
                        )
                        bit_counts["unflagged"] += int(np.count_nonzero(flags == 0))

                    # Verify msa_a3m has zero nulls across the whole shard using Parquet metadata
                    # if available, falling back to column scan when statistics are absent.
                    a3m_col_idx = MSA_SCHEMA.get_field_index("msa_a3m")
                    rg_has_nulls = False
                    stats_missing = False
                    for rg_idx in range(pf.metadata.num_row_groups):
                        col_meta = pf.metadata.row_group(rg_idx).column(a3m_col_idx)
                        if not col_meta.is_stats_set or col_meta.statistics is None:
                            stats_missing = True
                            break
                        if col_meta.statistics.null_count > 0:
                            rg_has_nulls = True
                            break
                    if rg_has_nulls:
                        raise AssertionError(f"Null values found in msa_a3m of {shard_path}")
                    if stats_missing:
                        for batch in pf.iter_batches(batch_size=10_000, columns=["msa_a3m"]):
                            if batch.column(0).null_count > 0:
                                raise AssertionError(
                                    f"Null values found in msa_a3m of {shard_path}"
                                )

                    if shard_idx < spot_shard_limit and deep_checked_rows < deep_check_rows:
                        take_shard = min(per_shard_budget, deep_check_rows - deep_checked_rows)
                        shard_checked = 0
                        for batch in pf.iter_batches(
                            batch_size=min(1000, take_shard),
                            columns=["sequence_id", "sequence", "msa_a3m", "msa_depth"],
                        ):
                            sids = batch.column(0).to_pylist()
                            seqs = batch.column(1).to_pylist()
                            a3ms = batch.column(2).to_pylist()
                            dvals = batch.column(3).to_pylist()
                            for sid, seq, a3m_text, depth in zip(
                                sids, seqs, a3ms, dvals, strict=True
                            ):
                                if a3m_text is None:
                                    raise AssertionError(f"Null msa_a3m in {shard_path}")
                                records = parse_a3m_text(a3m_text)
                                if not records:
                                    raise AssertionError(
                                        f"Empty parsed A3M for {sid} in {shard_path}"
                                    )
                                rec0_id, rec0_seq = records[0]
                                if rec0_id != sid or rec0_seq != seq:
                                    raise AssertionError(
                                        f"Record 0 mismatch for {sid} in {shard_path}: "
                                        f"got header {rec0_id!r}"
                                    )
                                if int(depth) > 1:
                                    multi_seq_checked += 1
                                    has_ins = False
                                    has_near_clone = False
                                    q_len = len(seq)
                                    for _, hseq in records[1:]:
                                        if not has_ins and any(ch.islower() for ch in hseq):
                                            has_ins = True
                                        if not has_near_clone and q_len > 0:
                                            match_cols = "".join(
                                                ch for ch in hseq if not ch.islower()
                                            )
                                            if len(match_cols) == q_len:
                                                ident = (
                                                    sum(
                                                        1
                                                        for qa, ha in zip(
                                                            seq, match_cols, strict=True
                                                        )
                                                        if qa == ha
                                                    )
                                                    / q_len
                                                )
                                                if 0.95 <= ident <= 0.99:
                                                    has_near_clone = True
                                        if has_ins and has_near_clone:
                                            break
                                    if has_ins:
                                        multi_seq_with_insertions += 1
                                    if has_near_clone:
                                        multi_seq_with_near_clones += 1

                                deep_checked_rows += 1
                                shard_checked += 1
                                if shard_checked >= take_shard or (
                                    deep_checked_rows >= deep_check_rows
                                ):
                                    break
                            if shard_checked >= take_shard or deep_checked_rows >= deep_check_rows:
                                break
                finally:
                    del pf
    finally:
        if cache_root is not None:
            shutil.rmtree(cache_root, ignore_errors=True)

    if total_rows == 0:
        raise AssertionError(f"Layer 1 shards in {msa_dir} contain 0 total rows")

    all_ids = np.concatenate(id_chunks) if id_chunks else np.empty(0, dtype=_ID128_DTYPE)
    all_ids.sort()
    has_dups = bool(np.any(all_ids[1:] == all_ids[:-1])) if all_ids.size > 1 else False
    if has_dups:
        raise AssertionError(f"Found duplicate sequence_id(s) across Layer 1 shards in {msa_dir}")

    if require_all_bits:
        missing_bits = [
            name
            for name in (
                "bit0_trrosetta",
                "bit1_structure",
                "bit2_uniref_eval",
                "bit3_evo_valtest",
            )
            if bit_counts[name] == 0
        ]
        if missing_bits:
            raise AssertionError(f"Missing holdout bit coverage in {msa_dir}: {missing_bits}")

    frac_with_insertions = (
        multi_seq_with_insertions / multi_seq_checked if multi_seq_checked > 0 else 0.0
    )
    if multi_seq_checked > 0 and not (frac_with_insertions > 0.3):
        raise AssertionError(
            f"MSA lowercase insertion fraction too low ({frac_with_insertions:.3f} <= 0.30); "
            "insertions appear stripped"
        )

    frac_with_near_clones = (
        multi_seq_with_near_clones / multi_seq_checked if multi_seq_checked > 0 else 0.0
    )
    if (require_near_clones or multi_seq_checked >= 500) and multi_seq_with_near_clones == 0:
        raise AssertionError(
            "No 95-99% match-column identity near-clone homologs found in multi-seq MSAs"
        )

    n_len, r_len, std_len = len_autocorr.stats()
    if n_len >= 2000 and std_len > 0.0 and abs(r_len) >= 0.01:
        raise AssertionError(
            f"Adjacent-row sequence length autocorrelation |r|={abs(r_len):.5f} >= 0.01"
        )

    return {
        "layer": "msa",
        "msa_dir": str(msa_dir),
        "num_shards": num_shards,
        "total_rows": total_rows,
        "global_duplicates": 0,
        "holdout_counts": bit_counts,
        "deep_checked_rows": deep_checked_rows,
        "multi_seq_checked": multi_seq_checked,
        "frac_with_insertions": frac_with_insertions,
        "frac_with_near_clones": frac_with_near_clones,
        "length_autocorr_r": r_len,
        "length_std": std_len,
    }


def _collect_pair_shards(pairs_dir: Path) -> list[tuple[str, Path]]:
    """Collect ``(bin_name, shard_path)`` across existing ``DIVERGENCE_BINS`` subdirs."""
    found: list[tuple[str, Path]] = []
    for bin_name in DIVERGENCE_BINS:
        bin_dir = pairs_dir / bin_name
        if not bin_dir.is_dir():
            continue
        for shard_path in sorted(bin_dir.glob("shard-*.parquet")):
            found.append((bin_name, shard_path))
    return found


def verify_layer2(
    pairs_dir: Path,
    *,
    source: str,
    deep_check_rows: int = 10_000,
    exclude_pair_ids_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Verify Layer 2 ``PAIR_SCHEMA`` shards against §9 acceptance criteria.

    Args:
        pairs_dir: Layer 2 source directory containing ``{short,medium,deep}/shard-*.parquet``.
        source: Expected value of the ``source`` column across every row.
        deep_check_rows: Maximum number of rows to run full ``apply_cigar`` round-trip checks on.
        exclude_pair_ids_dirs: Optional Layer 2 directories whose ``pair_id``s must be disjoint.

    Returns:
        Summary dictionary with per-bin counts, CIGAR check count, and autocorrelations.

    Raises:
        AssertionError: On any §9 schema, uniqueness, overlap, bound, bin, CIGAR, or
            shuffle violation.
    """
    shard_entries = _collect_pair_shards(pairs_dir)
    if not shard_entries:
        raise AssertionError(
            f"No shard-*.parquet files found under {DIVERGENCE_BINS} in {pairs_dir}"
        )

    excl_shard_groups: list[tuple[Path, list[Path]]] = []
    for excl_dir in exclude_pair_ids_dirs:
        if not excl_dir.is_dir():
            raise FileNotFoundError(f"Excluded pairs directory not found: {excl_dir}")
        excl_entries = _collect_pair_shards(excl_dir)
        excl_paths = [p for _, p in excl_entries]
        if not excl_paths:
            excl_paths = sorted(excl_dir.glob("shard-*.parquet"))
        if not excl_paths:
            raise AssertionError(
                f"No shard-*.parquet files found in excluded pairs directory {excl_dir}"
            )
        excl_shard_groups.append((excl_dir, excl_paths))

    total_rows = 0
    id_chunks: list[np.ndarray] = []
    bin_counts: dict[str, int] = {b: 0 for b in DIVERGENCE_BINS}
    bin_autocorr: dict[str, tuple[_StreamingAutocorr, _StreamingAutocorr, _StreamingAutocorr]] = {
        b: (_StreamingAutocorr(), _StreamingAutocorr(), _StreamingAutocorr())
        for b in DIVERGENCE_BINS
    }

    per_shard_budget = (
        max(1, math.ceil(deep_check_rows / len(shard_entries))) if deep_check_rows > 0 else 0
    )
    deep_checked = 0

    for bin_name, shard_path in shard_entries:
        pf = pq.ParquetFile(shard_path)
        if not pf.schema_arrow.equals(PAIR_SCHEMA):
            raise AssertionError(
                f"Schema mismatch in {shard_path}: got {pf.schema_arrow}, expected {PAIR_SCHEMA}"
            )
        if pf.metadata.num_rows == 0:
            continue

        shard_checked = 0
        ac_len_a, ac_len_b, ac_dt = bin_autocorr[bin_name]

        for batch in pf.iter_batches(batch_size=50_000):
            for field, col_arr in zip(PAIR_SCHEMA, batch.columns, strict=True):
                if col_arr.null_count > 0:
                    raise AssertionError(
                        f"Null values found in column {field.name} of {shard_path}"
                    )

            n_batch = batch.num_rows
            total_rows += n_batch
            bin_counts[bin_name] += n_batch

            pids = batch.column(0).to_pylist()
            id_chunks.append(_hash_pair_ids_64(pids))

            seq_a_col = batch.column(1)
            seq_b_col = batch.column(2)
            len_a = _assert_valid_sequences(seq_a_col, f"seq_a ({shard_path.name})")
            len_b = _assert_valid_sequences(seq_b_col, f"seq_b ({shard_path.name})")
            ac_len_a.update(len_a)
            ac_len_b.update(len_b)

            if not _pc_all_true(pc.call_function("less_equal", [seq_a_col, seq_b_col])):
                raise AssertionError(f"Non-canonical seq_a > seq_b ordering in {shard_path}")

            expected_src = pa.scalar(source, type=pa.string())
            if not _pc_all_true(pc.call_function("equal", [batch.column(12), expected_src])):
                raise AssertionError(
                    f"Unexpected source value (expected {source!r}) in {shard_path}"
                )

            dt = batch.column(4).to_numpy(zero_copy_only=False).astype(np.float64)
            if not np.all(np.isfinite(dt) & (dt >= MIN_DISTANCE_T) & (dt <= MAX_DISTANCE_T)):
                raise AssertionError(
                    f"distance_t outside [{MIN_DISTANCE_T}, {MAX_DISTANCE_T}] in {shard_path}"
                )
            ac_dt.update(dt)

            if bin_name == "short":
                in_bin = dt <= SHORT_T_MAX
            elif bin_name == "medium":
                in_bin = (dt > SHORT_T_MAX) & (dt <= MEDIUM_T_MAX)
            else:
                in_bin = dt > MEDIUM_T_MAX
            if not np.all(in_bin):
                raise AssertionError(
                    f"Row(s) in {bin_name}/ violate divergence bin bounds for distance_t"
                )

            n_sub = batch.column(6).to_numpy(zero_copy_only=False)
            n_ins = batch.column(7).to_numpy(zero_copy_only=False)
            n_del = batch.column(8).to_numpy(zero_copy_only=False)
            max_indel = batch.column(9).to_numpy(zero_copy_only=False)

            if np.any((max_indel < 0) | (max_indel > MAX_INDEL_LEN)):
                raise AssertionError(f"max_indel_len > {MAX_INDEL_LEN} in {shard_path}")

            max_len = np.maximum(len_a, len_b)
            if np.any((n_ins + n_del) / max_len > MAX_INDEL_FRAC):
                raise AssertionError(f"Total indel fraction > {MAX_INDEL_FRAC} in {shard_path}")

            if np.any((n_sub + n_ins + n_del) < 1):
                raise AssertionError(f"Identical pair with zero edits found in {shard_path}")

            if shard_checked < per_shard_budget and deep_checked < deep_check_rows:
                need = min(
                    per_shard_budget - shard_checked, deep_check_rows - deep_checked, n_batch
                )
                sa_list = seq_a_col.slice(0, need).to_pylist()
                sb_list = seq_b_col.slice(0, need).to_pylist()
                cigar_list = batch.column(3).slice(0, need).to_pylist()
                for row_i in range(need):
                    try:
                        cstats = apply_cigar(sa_list[row_i], cigar_list[row_i], sb_list[row_i])
                    except ValueError as exc:
                        raise AssertionError(
                            f"CIGAR round-trip failed in {shard_path}: {exc}"
                        ) from exc
                    if (
                        cstats.n_sub != int(n_sub[row_i])
                        or cstats.n_ins != int(n_ins[row_i])
                        or cstats.n_del != int(n_del[row_i])
                        or cstats.max_indel_len != int(max_indel[row_i])
                    ):
                        raise AssertionError(
                            f"CIGAR edit counts mismatch row metadata in {shard_path}"
                        )
                    if cstats.cov_a < MIN_RECIPROCAL_COV or cstats.cov_b < MIN_RECIPROCAL_COV:
                        raise AssertionError(
                            f"Reciprocal coverage below {MIN_RECIPROCAL_COV} in {shard_path}"
                        )
                    shard_checked += 1
                    deep_checked += 1

    if total_rows == 0:
        raise AssertionError(f"Layer 2 shards in {pairs_dir} contain 0 total rows")

    own_ids = np.concatenate(id_chunks) if id_chunks else np.empty(0, dtype=np.uint64)
    own_ids.sort()
    if own_ids.size > 1 and bool(np.any(own_ids[1:] == own_ids[:-1])):
        raise AssertionError(f"Found duplicate pair_id(s) within {pairs_dir}")

    # Streaming disjointness check against excluded Layer 2 directories.
    for excl_dir, excl_paths in excl_shard_groups:
        for excl_path in excl_paths:
            epf = pq.ParquetFile(excl_path)
            for batch in epf.iter_batches(batch_size=50_000, columns=["pair_id"]):
                excl_hashes = _hash_pair_ids_64(batch.column(0).to_pylist())
                if excl_hashes.size == 0 or own_ids.size == 0:
                    continue
                idx = np.searchsorted(own_ids, excl_hashes)
                in_bounds = idx < own_ids.size
                if np.any(in_bounds):
                    matched = own_ids[idx[in_bounds]] == excl_hashes[in_bounds]
                    if np.any(matched):
                        raise AssertionError(
                            f"Found pair_id overlap between {pairs_dir} and {excl_dir}"
                        )

    bin_stats: dict[str, dict[str, Any]] = {}
    for bin_name in DIVERGENCE_BINS:
        ac_len_a, ac_len_b, ac_dt = bin_autocorr[bin_name]
        n_a, r_a, std_a = ac_len_a.stats()
        n_b, r_b, std_b = ac_len_b.stats()
        n_dt, r_dt, std_dt = ac_dt.stats()
        for metric_name, n_obs, r_val, std_val in (
            ("len_a", n_a, r_a, std_a),
            ("len_b", n_b, r_b, std_b),
            ("distance_t", n_dt, r_dt, std_dt),
        ):
            if n_obs >= 2000 and std_val > 0.0 and abs(r_val) >= 0.01:
                raise AssertionError(
                    f"Bin {bin_name} {metric_name} autocorrelation |r|={abs(r_val):.5f} >= 0.01"
                )
        bin_stats[bin_name] = {
            "rows": bin_counts[bin_name],
            "len_a_autocorr_r": r_a,
            "len_b_autocorr_r": r_b,
            "distance_t_autocorr_r": r_dt,
        }

    return {
        "layer": "pairs",
        "source": source,
        "pairs_dir": str(pairs_dir),
        "num_shards": len(shard_entries),
        "total_rows": total_rows,
        "global_duplicates": 0,
        "deep_checked_rows": deep_checked,
        "bin_counts": bin_counts,
        "bins": bin_stats,
    }


def render_hf_dataset_card(layer: str, summary: Mapping[str, Any]) -> str:
    """Render a Hugging Face dataset ``README.md`` with YAML ``configs:`` frontmatter.

    Args:
        layer: Either ``"msa"`` (Layer 1 UniRef50 A3M MSAs) or ``"pairs"`` (Layer 2 pairs).
        summary: Verification or build summary dictionary. For ``"pairs"``, ``sources``
            (sequence of source names) or ``source`` (single source name) controls configs.

    Returns:
        Complete Markdown string starting with valid YAML frontmatter (``--- ... ---``).

    Raises:
        ValueError: If ``layer`` is not ``"msa"`` or ``"pairs"``.
    """
    if layer == "msa":
        total_rows = summary.get("total_rows", "N/A")
        num_shards = summary.get("num_shards", "N/A")
        frontmatter_lines = [
            "---",
            "license: mit",
            "task_categories:",
            "  - protein-sequence-modeling",
            "tags:",
            "  - biology",
            "  - protein",
            "  - evolution",
            "  - msa",
            "configs:",
            "  - config_name: msa",
            "    default: true",
            "    data_files:",
            "      - split: train",
            "        path: msa/shard-*.parquet",
            "---",
        ]
        body_lines = [
            "# OPLM.evo Layer 1 — UniRef50 Full-A3M Corpus",
            "",
            "Community UniRef50 multiple sequence alignments (`MSA_SCHEMA`) as zstd Parquet.",
            "",
            f"- **Total rows:** {total_rows}",
            f"- **Shards:** {num_shards}",
            "- **Columns:** `sequence_id`, `sequence`, `msa_a3m`, `msa_depth`, `neff`, "
            "`neff_sqrt_l`, `n_insert_seqs`, `n_uniref30_hits`, `n_envdb_hits`, "
            "`c30_cluster_id`, `holdout_flags`",
        ]
        return "\n".join([*frontmatter_lines, "", *body_lines, ""])

    if layer == "pairs":
        raw_sources = summary.get("sources")
        if raw_sources is None:
            single = summary.get("source")
            sources = [str(single)] if single else ["trrosetta", "openproteinset", "uniref50"]
        else:
            sources = [str(s) for s in raw_sources]
        if not sources:
            raise ValueError("summary['sources'] must not be empty for layer='pairs'")

        frontmatter_lines = [
            "---",
            "license: mit",
            "task_categories:",
            "  - protein-sequence-modeling",
            "tags:",
            "  - biology",
            "  - protein",
            "  - evolution",
            "  - pairwise-alignments",
            "configs:",
        ]
        for idx, src in enumerate(sources):
            frontmatter_lines.append(f"  - config_name: {src}")
            if idx == 0:
                frontmatter_lines.append("    default: true")
            frontmatter_lines.extend(
                [
                    "    data_files:",
                    "      - split: train",
                    f"        path: pairs/{src}/*/*.parquet",
                ]
            )
            for bin_name in DIVERGENCE_BINS:
                frontmatter_lines.extend(
                    [
                        f"  - config_name: {src}_{bin_name}",
                        "    data_files:",
                        "      - split: train",
                        f"        path: pairs/{src}/{bin_name}/shard-*.parquet",
                    ]
                )
        frontmatter_lines.append("---")

        total_rows = summary.get("total_rows", "N/A")
        body_lines = [
            "# OPLM.evo Layer 2 — Evolutionary Sequence Pairs",
            "",
            "Canonicalized, holdout-screened evolutionary protein pairs (`PAIR_SCHEMA`) "
            "partitioned by source and divergence bin (`short`, `medium`, `deep`).",
            "",
            f"- **Sources:** {', '.join(sources)}",
            f"- **Total rows:** {total_rows}",
        ]
        return "\n".join([*frontmatter_lines, "", *body_lines, ""])

    raise ValueError(f"Unsupported layer {layer!r}; expected 'msa' or 'pairs'")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="§9 Layer 1/2 verification and HF card generator.")
    parser.add_argument("--layer", type=int, choices=(1, 2), required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--source", type=str, default=None)
    parser.add_argument("--exclude-pairs-dir", type=Path, action="append", default=[])
    parser.add_argument("--deep-check-shards", type=int, default=20)
    parser.add_argument("--deep-check-rows", type=int, default=None)
    parser.add_argument("--no-require-all-bits", action="store_true")
    parser.add_argument("--require-near-clones", action="store_true")
    parser.add_argument("--s3-endpoint", type=str, default=None)
    parser.add_argument("--s3-prefetch", type=int, default=1)
    parser.add_argument("--tmp-dir", type=Path, default=None)
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument("--card-out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for §9 Layer 1/2 verification and HF dataset card generation."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.s3_prefetch < 0:
        raise ValueError(f"--s3-prefetch must be >= 0, got {args.s3_prefetch}")

    if args.layer == 1:
        deep_rows = 500 if args.deep_check_rows is None else args.deep_check_rows
        data_target: Path | str = args.data_dir if is_s3_uri(args.data_dir) else Path(args.data_dir)
        summary = verify_layer1(
            data_target,
            deep_check_shards=args.deep_check_shards,
            deep_check_rows=deep_rows,
            require_all_bits=not args.no_require_all_bits,
            require_near_clones=args.require_near_clones,
            endpoint_url=args.s3_endpoint,
            prefetch=args.s3_prefetch,
            tmp_dir=args.tmp_dir,
        )
        card = render_hf_dataset_card("msa", summary)
    else:
        if is_s3_uri(args.data_dir):
            raise ValueError(
                f"--layer 2 does not support S3 --data-dir URIs; got {args.data_dir!r}"
            )
        if not args.source:
            parser.error("--layer 2 requires --source")
        deep_rows = 10_000 if args.deep_check_rows is None else args.deep_check_rows
        summary = verify_layer2(
            Path(args.data_dir),
            source=args.source,
            deep_check_rows=deep_rows,
            exclude_pair_ids_dirs=args.exclude_pairs_dir,
        )
        card = render_hf_dataset_card("pairs", summary)

    if args.summary_out is not None:
        _atomic_write_text(args.summary_out, json.dumps(summary, indent=2) + "\n")
    if args.card_out is not None:
        _atomic_write_text(args.card_out, card)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
