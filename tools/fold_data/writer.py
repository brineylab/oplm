"""Stage 5 out-of-core bucket-shuffled writer emitting final ``STRUCTURE_SCHEMA`` v2 shards."""

from __future__ import annotations

import datetime
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tools.fold_data.casp import build_casp15_16_eval
from tools.fold_data.schemas import PROVENANCE_FIELDS

from oplm.data.build.manifest import write_manifest
from oplm.fold.data.complex import (
    STRUCTURE_SCHEMA,
    complex_to_row,
    rows_to_table,
    table_row_to_complex,
)

_EVAL_COHORTS: tuple[str, ...] = (
    "valid_monomer",
    "test_monomer",
    "valid_prot_prot",
    "test_prot_prot",
    "valid_ab_ag",
    "test_ab_ag",
    "valid_na",
    "test_na",
    "valid_prot_ligand",
    "test_prot_ligand",
)
_MONOMER_COHORTS: frozenset[str] = frozenset({"valid_monomer", "test_monomer"})
_AB_AG_COHORTS: frozenset[str] = frozenset({"valid_ab_ag", "test_ab_ag"})
_REQUIRED_ASSIGNMENT_COLS: frozenset[str] = frozenset(
    {"id", "split", "cohort", "sampling_weight", "scored_ligand_chains", "ab_ag_keep_chains"}
)
_VALID_SPLITS: frozenset[str] = frozenset({"train", "valid", "test"})
_COMPLEX_EVAL_SCHEMA: pa.Schema = pa.schema(
    [*STRUCTURE_SCHEMA, pa.field("scored_ligand_chains", pa.list_(pa.string()))]
)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_table_atomic(table: pa.Table, out_path: Path, *, row_group_size: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    rg_size = min(row_group_size, max(1, table.num_rows))
    try:
        pq.write_table(table, tmp_path, compression="zstd", row_group_size=rg_size)
        tmp_path.replace(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _bucket_for_id(row_id: str, seed: int, n_buckets: int) -> int:
    digest = hashlib.blake2b(f"{seed}:{row_id}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % n_buckets


def _scan_part_schemas(part_paths: list[Path]) -> tuple[pa.Field, ...]:
    required = set(STRUCTURE_SCHEMA.names)
    present_prov: set[str] = set()
    prov_names = {f.name for f in PROVENANCE_FIELDS}
    for part in part_paths:
        names = set(pq.ParquetFile(part).schema_arrow.names)
        missing = sorted(required - names)
        if missing:
            raise ValueError(f"{part}: missing required STRUCTURE_SCHEMA columns: {missing}")
        present_prov.update(names & prov_names)
    return tuple(f for f in PROVENANCE_FIELDS if f.name in present_prov)


def _load_assignments(assignments_path: Path) -> dict[str, dict[str, Any]]:
    table = pq.read_table(assignments_path)
    missing = sorted(_REQUIRED_ASSIGNMENT_COLS - set(table.schema.names))
    if missing:
        raise ValueError(f"{assignments_path}: missing required assignment columns: {missing}")
    assignments: dict[str, dict[str, Any]] = {}
    for row in table.to_pylist():
        aid = str(row["id"])
        if aid in assignments:
            raise ValueError(f"Duplicate id in {assignments_path}: {aid}")
        split = str(row["split"])
        if split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split {split!r} for id {aid} in {assignments_path}")
        assignments[aid] = row
    return assignments


def _align_to_schema(
    table: pa.Table,
    target_schema: pa.Schema,
    *,
    extra_arrays: dict[str, pa.Array] | None = None,
) -> pa.Table:
    available = set(table.schema.names)
    extras = extra_arrays or {}
    columns: list[pa.Array | pa.ChunkedArray] = []
    for field in target_schema:
        if field.name in extras:
            columns.append(extras[field.name])
        elif field.name in available:
            col = table.column(field.name)
            if col.type != field.type:
                col = col.cast(field.type)
            columns.append(col)
        else:
            columns.append(pa.nulls(table.num_rows, type=field.type))
    return pa.Table.from_arrays(columns, schema=target_schema)


def _slice_ab_ag_row(one_row_table: pa.Table, keep_chains: list[str]) -> pa.Table:
    cpx = table_row_to_complex(one_row_table, 0)
    if not keep_chains:
        raise ValueError(f"{cpx.id}: ab_ag_keep_chains is empty")
    keep_set = set(str(cid) for cid in keep_chains)
    available = {ch.chain_id for ch in cpx.chains}
    missing = sorted(keep_set - available)
    if missing:
        raise ValueError(f"{cpx.id}: ab_ag_keep_chains missing from complex: {missing}")
    keep_chain_indices = sorted(idx for idx, ch in enumerate(cpx.chains) if ch.chain_id in keep_set)
    keep_tokens = np.flatnonzero(np.isin(cpx.token_asym_id, keep_chain_indices))
    if keep_tokens.size == 0:
        raise ValueError(f"{cpx.id}: slicing by {sorted(keep_set)} yielded 0 tokens")
    sliced = cpx.select_tokens(keep_tokens)
    return rows_to_table([complex_to_row(sliced)])


def _write_shuffled_train_shards(
    bucket_dir: Path,
    train_dir: Path,
    train_schema: pa.Schema,
    *,
    n_buckets: int,
    train_row_group_size: int,
    train_rows_per_shard: int,
    seed: int,
) -> tuple[int, int]:
    train_dir.mkdir(parents=True, exist_ok=True)
    shard_idx = 0
    shard_writer: pq.ParquetWriter | None = None
    shard_tmp: Path | None = None
    shard_final: Path | None = None
    shard_rows = 0
    rg_buf: list[pa.Table] = []
    rg_buf_rows = 0
    total_rows = 0

    def _open_shard() -> None:
        nonlocal shard_writer, shard_tmp, shard_final, shard_rows
        shard_final = train_dir / f"shard-{shard_idx:05d}.parquet"
        shard_tmp = shard_final.with_name(f"{shard_final.name}.tmp")
        shard_writer = pq.ParquetWriter(shard_tmp, train_schema, compression="zstd")
        shard_rows = 0

    def _flush_rg() -> None:
        nonlocal rg_buf, rg_buf_rows
        if not rg_buf:
            return
        assert shard_writer is not None
        batch = rg_buf[0] if len(rg_buf) == 1 else pa.concat_tables(rg_buf)
        shard_writer.write_table(batch, row_group_size=train_row_group_size)
        rg_buf = []
        rg_buf_rows = 0

    def _close_shard() -> None:
        nonlocal shard_writer, shard_tmp, shard_final, shard_idx
        if shard_writer is None:
            return
        _flush_rg()
        shard_writer.close()
        shard_writer = None
        assert shard_tmp is not None and shard_final is not None
        shard_tmp.replace(shard_final)
        shard_tmp = None
        shard_final = None
        shard_idx += 1

    try:
        for b in range(n_buckets):
            bucket_path = bucket_dir / f"bucket-{b:05d}.parquet"
            if not bucket_path.is_file():
                continue
            bucket_tbl = pq.read_table(bucket_path)
            if bucket_tbl.num_rows == 0:
                bucket_path.unlink(missing_ok=True)
                continue
            perm = np.random.default_rng(seed + b).permutation(bucket_tbl.num_rows)
            shuffled = bucket_tbl.take(pa.array(perm, type=pa.int64()))
            del bucket_tbl
            offset = 0
            n_rows = shuffled.num_rows
            while offset < n_rows:
                if shard_writer is None:
                    _open_shard()
                shard_space = train_rows_per_shard - shard_rows - rg_buf_rows
                rg_space = train_row_group_size - rg_buf_rows
                take_n = min(n_rows - offset, shard_space, rg_space)
                rg_buf.append(shuffled.slice(offset, take_n))
                rg_buf_rows += take_n
                offset += take_n
                total_rows += take_n
                if rg_buf_rows == train_row_group_size:
                    _flush_rg()
                    shard_rows += train_row_group_size
                if shard_rows + rg_buf_rows == train_rows_per_shard:
                    _flush_rg()
                    shard_rows = train_rows_per_shard
                    _close_shard()
            del shuffled
            bucket_path.unlink(missing_ok=True)

        if shard_writer is not None:
            _close_shard()
    except BaseException:
        if shard_writer is not None:
            shard_writer.close()
        if shard_tmp is not None:
            shard_tmp.unlink(missing_ok=True)
        raise

    return total_rows, shard_idx


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def _extract_protein_fasta_records(eval_cohort_dir: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    if not eval_cohort_dir.is_dir():
        return records
    for shard in sorted(eval_cohort_dir.glob("*.parquet")):
        table = pq.read_table(shard, columns=["id", "chain_ids", "protein_sequences"])
        ids = table.column("id").to_pylist()
        chain_ids_col = table.column("chain_ids").to_pylist()
        seqs_col = table.column("protein_sequences").to_pylist()
        for aid, cids, seqs in zip(ids, chain_ids_col, seqs_col, strict=True):
            for c_idx, raw_seq in enumerate(seqs or ()):
                seq = "".join(str(raw_seq or "").upper().split())
                if not seq:
                    continue
                cid = str(cids[c_idx]) if cids and c_idx < len(cids) else str(c_idx)
                records.append((f"{aid}:{cid}", seq))
    return records


def write_final_shards(
    parsed_dir: Path,
    split_dir: Path,
    out_dir: Path,
    *,
    n_buckets: int = 256,
    train_row_group_size: int = 512,
    train_rows_per_shard: int = 8192,
    eval_row_group_size: int = 256,
    seed: int = 42,
    casp_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Bucket-shuffle ``train/``, slice ``ab_ag`` eval cohorts, and emit verified shard metadata.

    Performs a two-pass out-of-core bucket shuffle over ``parsed_dir/part-*.parquet`` for
    ``split == "train"`` rows (never slicing train assemblies), attaches ``sampling_weight`` and
    any present ``PROVENANCE_FIELDS``, slices ``valid_ab_ag`` / ``test_ab_ag`` complexes to their
    ``ab_ag_keep_chains`` via :meth:`MolecularComplex.select_tokens`, appends
    ``scored_ligand_chains`` on complex eval cohorts, optionally builds CASP15/16, copies
    ``eval_screen_db/``, writes ``manifest.parquet``, and drops ``_SUCCESS``.
    """
    if n_buckets < 1:
        raise ValueError(f"n_buckets must be >= 1; got {n_buckets}")
    if train_row_group_size < 1:
        raise ValueError(f"train_row_group_size must be >= 1; got {train_row_group_size}")
    if train_rows_per_shard < 1:
        raise ValueError(f"train_rows_per_shard must be >= 1; got {train_rows_per_shard}")
    if eval_row_group_size < 1:
        raise ValueError(f"eval_row_group_size must be >= 1; got {eval_row_group_size}")
    if seed < 0:
        raise ValueError(f"seed must be >= 0; got {seed}")
    if casp_dir is not None and not casp_dir.is_dir():
        raise FileNotFoundError(f"CASP directory not found: {casp_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    success_path = out_dir / "_SUCCESS"
    summary_path = out_dir / "summary.json"
    if success_path.exists() and not force:
        if summary_path.is_file():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            return {**existing, "resumed_skip": True}
        return {"resumed_skip": True}

    assignments_path = split_dir / "assignments.parquet"
    if not assignments_path.is_file():
        raise FileNotFoundError(f"assignments.parquet not found: {assignments_path}")
    part_paths = sorted(parsed_dir.glob("part-*.parquet"))
    if not part_paths:
        raise FileNotFoundError(f"No part-*.parquet shards found under {parsed_dir}")

    prov_fields = _scan_part_schemas(part_paths)
    train_schema = pa.schema(
        [*STRUCTURE_SCHEMA, *prov_fields, pa.field("sampling_weight", pa.float32(), nullable=False)]
    )
    assignments = _load_assignments(assignments_path)

    # Clear any prior/stale outputs before writing fresh shards.
    success_path.unlink(missing_ok=True)
    summary_path.unlink(missing_ok=True)
    (out_dir / "manifest.parquet").unlink(missing_ok=True)
    _reset_dir(out_dir / "train")
    _reset_dir(out_dir / "eval")
    for stale in out_dir.glob(".tmp_buckets_*"):
        if stale.is_dir() and not stale.is_symlink():
            shutil.rmtree(stale)
        else:
            stale.unlink(missing_ok=True)

    train_dir = out_dir / "train"
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    eval_by_cohort: dict[str, list[tuple[str, pa.Table, list[str]]]] = {
        cohort: [] for cohort in _EVAL_COHORTS
    }
    matched_ids: set[str] = set()

    with tempfile.TemporaryDirectory(prefix=".tmp_buckets_", dir=out_dir) as bucket_root_str:
        bucket_dir = Path(bucket_root_str)
        writers: dict[int, pq.ParquetWriter] = {}
        try:
            for part_path in part_paths:
                pf = pq.ParquetFile(part_path)
                for rg_idx in range(pf.num_row_groups):
                    rg_table = pf.read_row_group(rg_idx)
                    ids = rg_table.column("id").to_pylist()
                    bucket_indices: dict[int, list[int]] = {}
                    bucket_weights: dict[int, list[float]] = {}
                    for row_i, raw_id in enumerate(ids):
                        aid = str(raw_id)
                        asn = assignments.get(aid)
                        if asn is None:
                            continue
                        if aid in matched_ids:
                            raise ValueError(f"Duplicate assigned assembly id across parts: {aid}")
                        matched_ids.add(aid)
                        split = str(asn["split"])
                        if split == "train":
                            b = _bucket_for_id(aid, seed, n_buckets)
                            bucket_indices.setdefault(b, []).append(row_i)
                            bucket_weights.setdefault(b, []).append(float(asn["sampling_weight"]))
                        else:
                            cohort = str(asn["cohort"])
                            if cohort not in eval_by_cohort:
                                raise ValueError(f"Unknown eval cohort {cohort!r} for id {aid}")
                            one_row = rg_table.take(pa.array([row_i], type=pa.int64()))
                            if cohort in _AB_AG_COHORTS:
                                keep_chains = [str(c) for c in (asn["ab_ag_keep_chains"] or [])]
                                eval_row = _slice_ab_ag_row(one_row, keep_chains)
                            else:
                                eval_row = _align_to_schema(one_row, STRUCTURE_SCHEMA)
                            scored = [str(c) for c in (asn["scored_ligand_chains"] or [])]
                            eval_by_cohort[cohort].append((aid, eval_row, scored))

                    for b, indices in bucket_indices.items():
                        sub = rg_table.take(pa.array(indices, type=pa.int64()))
                        weight_arr = pa.array(bucket_weights[b], type=pa.float32())
                        aligned = _align_to_schema(
                            sub, train_schema, extra_arrays={"sampling_weight": weight_arr}
                        )
                        writer = writers.get(b)
                        if writer is None:
                            writer = pq.ParquetWriter(
                                bucket_dir / f"bucket-{b:05d}.parquet",
                                train_schema,
                                compression="zstd",
                            )
                            writers[b] = writer
                        writer.write_table(aligned)
        finally:
            for writer in writers.values():
                writer.close()

        missing_ids = sorted(set(assignments) - matched_ids)
        if missing_ids:
            sample = missing_ids[:10]
            raise ValueError(
                f"{len(missing_ids)} assigned assembly IDs missing from {parsed_dir}: {sample}"
            )

        train_rows, train_shards = _write_shuffled_train_shards(
            bucket_dir,
            train_dir,
            train_schema,
            n_buckets=n_buckets,
            train_row_group_size=train_row_group_size,
            train_rows_per_shard=train_rows_per_shard,
            seed=seed,
        )

    train_summary = {
        "rows": train_rows,
        "shards": train_shards,
        "row_group_size": train_row_group_size,
        "rows_per_shard": train_rows_per_shard,
        "n_buckets": n_buckets,
        "seed": seed,
        "columns": list(train_schema.names),
    }
    _write_text_atomic(
        train_dir / "summary.json", json.dumps(train_summary, indent=2, sort_keys=True) + "\n"
    )

    eval_counts: dict[str, int] = {}
    for cohort in _EVAL_COHORTS:
        entries = sorted(eval_by_cohort[cohort], key=lambda item: item[0])
        eval_counts[cohort] = len(entries)
        if not entries:
            continue
        combined = pa.concat_tables([tbl for _, tbl, _ in entries])
        if cohort not in _MONOMER_COHORTS:
            scored_arr = pa.array([scored for _, _, scored in entries], type=pa.list_(pa.string()))
            combined = _align_to_schema(
                combined,
                _COMPLEX_EVAL_SCHEMA,
                extra_arrays={"scored_ligand_chains": scored_arr},
            )
        _write_table_atomic(
            combined,
            eval_dir / cohort / "shard-00000.parquet",
            row_group_size=eval_row_group_size,
        )

    casp_summary: dict[str, Any] | None = None
    if casp_dir is not None:
        casp_summary = build_casp15_16_eval(casp_dir, eval_dir / "casp15_16")
        eval_counts["casp15_16"] = int(casp_summary["exported"])

    screen_src = split_dir / "eval_screen_db"
    eval_screen_db_copied = False
    if screen_src.is_dir():
        shutil.copytree(
            screen_src,
            eval_dir / "eval_screen_db",
            ignore=shutil.ignore_patterns("*.tmp"),
            dirs_exist_ok=True,
        )
        eval_screen_db_copied = True

    casp_screen_fasta_written = False
    screen_dst = eval_dir / "eval_screen_db"
    if casp_dir is not None and screen_dst.is_dir():
        casp_records = _extract_protein_fasta_records(eval_dir / "casp15_16")
        _write_text_atomic(
            screen_dst / "casp15_16_40.fasta",
            "".join(f">{header}\n{seq}\n" for header, seq in casp_records),
        )
        casp_screen_fasta_written = True

    completed_utc = datetime.datetime.now(datetime.UTC).isoformat()
    summary: dict[str, Any] = {
        "completed_utc": completed_utc,
        "seed": seed,
        "n_buckets": n_buckets,
        "train_row_group_size": train_row_group_size,
        "train_rows_per_shard": train_rows_per_shard,
        "eval_row_group_size": eval_row_group_size,
        "train_rows": train_rows,
        "train_shards": train_shards,
        "eval_cohorts": eval_counts,
        "casp_summary": casp_summary,
        "eval_screen_db_copied": eval_screen_db_copied,
        "casp_screen_fasta_written": casp_screen_fasta_written,
    }
    _write_text_atomic(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    write_manifest(out_dir)
    _write_text_atomic(success_path, completed_utc + "\n")
    return summary
