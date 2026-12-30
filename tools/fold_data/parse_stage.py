"""Stage 3 chunked and parallel mmCIF parsing runner emitting Parquet parts and metadata."""

from __future__ import annotations

import datetime
import json
import logging
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
from tools.fold_data.ccd_index import load_ccd_index
from tools.fold_data.mmcif_parser import ParsedAssembly, parse_mmcif_entry
from tools.fold_data.sabdab import SabdabRecord, load_sabdab_index
from tools.fold_data.schemas import ASSEMBLY_META_SCHEMA, PROVENANCE_FIELDS, CCDEntry

from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.complex import STRUCTURE_SCHEMA, complex_to_row

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from concurrent.futures import Future
    from pathlib import Path

logger = logging.getLogger(__name__)

PART_SCHEMA: pa.Schema = pa.schema([*STRUCTURE_SCHEMA, *PROVENANCE_FIELDS])
_MAX_ROW_GROUP_SIZE = 512

_WORKER_CCD: dict[str, CCDEntry] | None = None
_WORKER_CONFORMERS: ReferenceConformers | None = None
_WORKER_SABDAB: Mapping[str, list[SabdabRecord]] | None = None
_WORKER_MAX_RESOLUTION: float = 4.5
_WORKER_MAX_CHAINS: int = 64
_WORKER_MAX_TOKENS: int = 5120


def _init_worker(
    ccd_index_path: Path,
    sabdab_tsv: Path | None,
    max_resolution: float,
    max_chains: int,
    max_tokens: int,
) -> None:
    global _WORKER_CCD, _WORKER_CONFORMERS, _WORKER_SABDAB
    global _WORKER_MAX_RESOLUTION, _WORKER_MAX_CHAINS, _WORKER_MAX_TOKENS
    _WORKER_CCD = load_ccd_index(ccd_index_path)
    _WORKER_CONFORMERS = ReferenceConformers.load()
    _WORKER_SABDAB = load_sabdab_index(sabdab_tsv) if sabdab_tsv is not None else None
    _WORKER_MAX_RESOLUTION = max_resolution
    _WORKER_MAX_CHAINS = max_chains
    _WORKER_MAX_TOKENS = max_tokens


def _parse_one_in_worker(path: Path) -> ParsedAssembly | str:
    assert _WORKER_CCD is not None
    try:
        return parse_mmcif_entry(
            path,
            _WORKER_CCD,
            conformers=_WORKER_CONFORMERS,
            sabdab_index=_WORKER_SABDAB,
            max_resolution=_WORKER_MAX_RESOLUTION,
            max_chains=_WORKER_MAX_CHAINS,
            max_tokens=_WORKER_MAX_TOKENS,
        )
    except (OSError, EOFError, RuntimeError, ValueError) as exc:
        logger.warning("Failed to parse %s: %s", path, exc)
        return "parse_error"


def _discover_mmcif_files(mmcif_dir: Path) -> list[Path]:
    found: list[tuple[str, Path]] = []
    for path in mmcif_dir.rglob("*"):
        if not path.is_file():
            continue
        name = path.name
        if name.endswith(".tmp"):
            continue
        if name.endswith(".cif.gz") or name.endswith(".cif"):
            found.append((path.relative_to(mmcif_dir).as_posix(), path))
    found.sort(key=lambda item: item[0])
    return [path for _, path in found]


def _write_table_atomic(table: pa.Table, out_path: Path) -> None:
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    rg_size = min(_MAX_ROW_GROUP_SIZE, max(1, table.num_rows))
    try:
        pq.write_table(table, tmp_path, compression="zstd", row_group_size=rg_size)
        tmp_path.replace(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_text_atomic(path: Path, text: str) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _flush_part(
    out_dir: Path,
    chunk_index: int,
    seq: int,
    assemblies: Sequence[ParsedAssembly],
) -> tuple[str, str]:
    part_name = f"part-{chunk_index:05d}-{seq:05d}.parquet"
    meta_name = f"meta-{chunk_index:05d}-{seq:05d}.parquet"
    part_path = out_dir / part_name
    meta_path = out_dir / meta_name

    part_rows: list[dict[str, object]] = []
    meta_rows: list[dict[str, Any]] = []
    for row_idx, parsed in enumerate(assemblies):
        row = complex_to_row(parsed.complex)
        row["source_dataset"] = "wwpdb"
        row["release_date"] = parsed.meta.release_date
        row["resolution"] = parsed.meta.resolution
        row["method"] = parsed.meta.method
        part_rows.append(row)
        meta_rows.append(
            replace(parsed.meta, part_file=part_name, part_row=row_idx).to_arrow_dict()
        )

    part_cols = [pa.array([r[f.name] for r in part_rows], type=f.type) for f in PART_SCHEMA]
    part_table = pa.Table.from_arrays(part_cols, schema=PART_SCHEMA)
    meta_table = pa.Table.from_pylist(meta_rows, schema=ASSEMBLY_META_SCHEMA)
    _write_table_atomic(part_table, part_path)
    _write_table_atomic(meta_table, meta_path)
    return part_name, meta_name


def run_parse_wwpdb(
    mmcif_dir: Path,
    ccd_index_path: Path,
    out_dir: Path,
    *,
    sabdab_tsv: Path | None = None,
    workers: int = 1,
    num_chunks: int = 1,
    chunk_index: int = 0,
    rows_per_part: int = 2048,
    max_resolution: float = 4.5,
    max_chains: int = 64,
    max_tokens: int = 5120,
    force: bool = False,
) -> dict[str, Any]:
    """Parse one deterministic slice of mmCIF files into Parquet structure and metadata shards.

    When ``num_chunks == 1``, writes ``parse_summary.json`` and ``_SUCCESS``. When
    ``num_chunks > 1``, writes ``parse_summary-{chunk_index:05d}.json`` and
    ``_SUCCESS-{chunk_index:05d}`` so parallel array tasks never overwrite one another.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1; got {workers}")
    if num_chunks < 1:
        raise ValueError(f"num_chunks must be >= 1; got {num_chunks}")
    if not (0 <= chunk_index < num_chunks):
        raise ValueError(f"chunk_index must be in [0, {num_chunks}); got {chunk_index}")
    if rows_per_part < 1:
        raise ValueError(f"rows_per_part must be >= 1; got {rows_per_part}")

    out_dir.mkdir(parents=True, exist_ok=True)
    if num_chunks == 1:
        summary_path = out_dir / "parse_summary.json"
        success_path = out_dir / "_SUCCESS"
    else:
        summary_path = out_dir / f"parse_summary-{chunk_index:05d}.json"
        success_path = out_dir / f"_SUCCESS-{chunk_index:05d}"

    if success_path.exists() and not force:
        if summary_path.is_file():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            return {**existing, "resumed_skip": True}
        return {"chunk_index": chunk_index, "num_chunks": num_chunks, "resumed_skip": True}

    if not mmcif_dir.is_dir():
        raise FileNotFoundError(f"mmCIF directory not found: {mmcif_dir}")

    if force:
        success_path.unlink(missing_ok=True)
    for pattern in (
        f"part-{chunk_index:05d}-*.parquet",
        f"meta-{chunk_index:05d}-*.parquet",
    ):
        for stale in out_dir.glob(pattern):
            stale.unlink(missing_ok=True)

    chunk_files = _discover_mmcif_files(mmcif_dir)[chunk_index::num_chunks]
    skip_counts: dict[str, int] = {}
    parts: list[str] = []
    meta_parts: list[str] = []
    buffer: list[ParsedAssembly] = []
    n_parsed = 0
    seq = 0

    def record_result(result: ParsedAssembly | str) -> None:
        nonlocal n_parsed, seq
        if isinstance(result, str):
            skip_counts[result] = skip_counts.get(result, 0) + 1
            return
        buffer.append(result)
        n_parsed += 1
        if len(buffer) >= rows_per_part:
            part_name, meta_name = _flush_part(out_dir, chunk_index, seq, buffer)
            parts.append(part_name)
            meta_parts.append(meta_name)
            buffer.clear()
            seq += 1

    if workers == 1:
        ccd_lookup = load_ccd_index(ccd_index_path)
        conformers = ReferenceConformers.load()
        sabdab_index = load_sabdab_index(sabdab_tsv) if sabdab_tsv is not None else None
        for path in chunk_files:
            try:
                result = parse_mmcif_entry(
                    path,
                    ccd_lookup,
                    conformers=conformers,
                    sabdab_index=sabdab_index,
                    max_resolution=max_resolution,
                    max_chains=max_chains,
                    max_tokens=max_tokens,
                )
            except (OSError, EOFError, RuntimeError, ValueError) as exc:
                logger.warning("Failed to parse %s: %s", path, exc)
                result = "parse_error"
            record_result(result)
    else:
        max_in_flight = 4 * workers
        pending: set[Future[ParsedAssembly | str]] = set()
        file_iter = iter(chunk_files)
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(ccd_index_path, sabdab_tsv, max_resolution, max_chains, max_tokens),
        ) as pool:
            for path in file_iter:
                pending.add(pool.submit(_parse_one_in_worker, path))
                if len(pending) >= max_in_flight:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        record_result(fut.result())
            if pending:
                done, _ = wait(pending)
                for fut in done:
                    record_result(fut.result())

    if buffer:
        part_name, meta_name = _flush_part(out_dir, chunk_index, seq, buffer)
        parts.append(part_name)
        meta_parts.append(meta_name)
        buffer.clear()

    completed_utc = datetime.datetime.now(datetime.UTC).isoformat()
    summary: dict[str, Any] = {
        "completed_utc": completed_utc,
        "chunk_index": chunk_index,
        "num_chunks": num_chunks,
        "files_seen": len(chunk_files),
        "parsed": n_parsed,
        "skipped": sum(skip_counts.values()),
        "skip_counts": dict(sorted(skip_counts.items())),
        "parts": parts,
        "meta_parts": meta_parts,
    }
    _write_text_atomic(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_text_atomic(success_path, completed_utc + "\n")
    return summary
