"""Zero-copy sidecar view manifests (``structure_view_v1``) over ``STRUCTURE_SCHEMA`` shards.

A view Parquet file indexes a subset and optional 1-level or 2-level nested cluster grouping of
rows inside a master ``shards/`` directory without duplicating heavy coordinate arrays. Each row
of a view corresponds to one active ``(shard_idx, rg_idx)`` Parquet row group in the referenced
shard directory, carrying CSR cluster offsets over row-group-local indices plus per-chain length
and resolved-residue counts so :class:`~oplm.fold.data.dataset.StructureDataset` initializes
without scanning coordinate shards.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq

from oplm.data.sequence.dataset import ShardedProteinDataset
from oplm.fold.data.complex import STRUCTURE_SCHEMA

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = [
    "SHARDS_FINGERPRINT_KEY",
    "SHARDS_RELPATH_KEY",
    "VIEW_FORMAT_KEY",
    "VIEW_FORMAT_VERSION",
    "VIEW_SCHEMA",
    "compute_shards_fingerprint",
    "is_view_parquet",
    "materialize_view_flat",
    "resolve_view_shards",
    "write_view",
]

VIEW_FORMAT_KEY = b"oplm.fold.format"
VIEW_FORMAT_VERSION = b"structure_view_v1"
SHARDS_RELPATH_KEY = b"oplm.fold.shards_relpath"
SHARDS_FINGERPRINT_KEY = b"oplm.fold.shards_fingerprint"

_PARQUET_SUFFIXES = frozenset({".parquet", ".parq", ".pq"})

VIEW_SCHEMA = pa.schema(
    [
        ("shard_idx", pa.int32()),
        ("rg_idx", pa.int32()),
        ("rg_offset", pa.int32()),
        ("local_rows", pa.list_(pa.int32())),
        ("chain_lengths", pa.list_(pa.list_(pa.int32()))),
        ("chain_resolved", pa.list_(pa.list_(pa.int32()))),
        ("cluster_offsets", pa.list_(pa.int32())),
        ("cluster_sub_offsets", pa.list_(pa.int32())),
        ("subcluster_offsets", pa.list_(pa.int32())),
    ]
)


def is_view_parquet(path: str | Path) -> bool:
    """Return ``True`` iff ``path`` is a ``structure_view_v1`` sidecar Parquet manifest."""
    p = Path(path)
    if not p.is_file() or p.suffix.lower() not in _PARQUET_SUFFIXES:
        return False
    meta = pq.read_schema(p).metadata
    return bool(meta and meta.get(VIEW_FORMAT_KEY) == VIEW_FORMAT_VERSION)


def compute_shards_fingerprint(shards: Sequence[Path]) -> str:
    """Hex sha256 over shard filenames and Parquet footers (mirrors ``train_data_fingerprint``)."""
    h = hashlib.sha256()
    for shard in shards:
        h.update(shard.name.encode("utf-8"))
        h.update(b"\x00")
        with shard.open("rb") as fh:
            fh.seek(-8, os.SEEK_END)
            footer_len = int.from_bytes(fh.read(4), "little")
            fh.seek(-8 - footer_len, os.SEEK_END)
            h.update(fh.read(footer_len))
    return h.hexdigest()


def resolve_view_shards(view_path: str | Path, *, verify_fingerprint: bool = False) -> list[Path]:
    """Resolve the sorted master shard paths referenced by ``view_path``.

    Raises:
        ValueError: ``view_path`` is not a ``structure_view_v1`` manifest, or
            ``verify_fingerprint=True`` detects a shard-footer mismatch.
        FileNotFoundError: The referenced shard directory does not exist or has no Parquet shards.
    """
    p = Path(view_path)
    meta = pq.read_schema(p).metadata or {}
    if meta.get(VIEW_FORMAT_KEY) != VIEW_FORMAT_VERSION:
        raise ValueError(f"{p} is not a structure_view_v1 manifest")
    rel = meta.get(SHARDS_RELPATH_KEY, b"../shards").decode("utf-8")
    shards_dir = (p.parent / rel).resolve()
    shards = ShardedProteinDataset._discover_shards(shards_dir)
    if verify_fingerprint and SHARDS_FINGERPRINT_KEY in meta:
        expected = meta[SHARDS_FINGERPRINT_KEY].decode("utf-8")
        actual = compute_shards_fingerprint(shards)
        if actual != expected:
            raise ValueError(
                f"{p}: shards fingerprint mismatch (expected {expected[:12]}, got {actual[:12]})"
            )
    return shards


def _validate_csr(offsets: Sequence[int], end: int, *, label: str) -> list[int]:
    vals = [int(x) for x in offsets]
    if len(vals) < 2:
        raise ValueError(f"{label}: expected at least 2 CSR offsets, got {len(vals)}")
    if vals[0] != 0 or vals[-1] != end:
        raise ValueError(f"{label}: CSR bounds must be [0, {end}], got [{vals[0]}, {vals[-1]}]")
    for prev, nxt in zip(vals[:-1], vals[1:], strict=True):
        if nxt <= prev:
            raise ValueError(f"{label}: CSR offsets must be strictly increasing ({prev} -> {nxt})")
    return vals


def _validate_unit(unit: Mapping[str, Any], *, n_shards: int, idx: int) -> dict[str, Any]:
    shard_idx = int(unit["shard_idx"])
    rg_idx = int(unit["rg_idx"])
    rg_offset = int(unit["rg_offset"])
    if not 0 <= shard_idx < n_shards:
        raise ValueError(f"unit {idx}: shard_idx {shard_idx} out of range [0, {n_shards})")
    if rg_idx < 0 or rg_offset < 0:
        raise ValueError(f"unit {idx}: rg_idx ({rg_idx}) and rg_offset ({rg_offset}) must be >= 0")

    local_rows = [int(r) for r in unit["local_rows"]]
    chain_lengths = [[int(x) for x in cl] for cl in unit["chain_lengths"]]
    chain_resolved = [[int(x) for x in cr] for cr in unit["chain_resolved"]]
    n_members = len(local_rows)
    if n_members == 0:
        raise ValueError(f"unit {idx}: local_rows must be non-empty")
    if any(r < 0 for r in local_rows):
        raise ValueError(f"unit {idx}: local_rows must be non-negative")
    if len(chain_lengths) != n_members or len(chain_resolved) != n_members:
        raise ValueError(
            f"unit {idx}: chain_lengths ({len(chain_lengths)}) and chain_resolved "
            f"({len(chain_resolved)}) must match local_rows ({n_members})"
        )
    for m, (cl, cr) in enumerate(zip(chain_lengths, chain_resolved, strict=True)):
        if len(cl) != len(cr):
            raise ValueError(
                f"unit {idx} member {m}: chain_lengths ({len(cl)}) != chain_resolved ({len(cr)})"
            )

    cluster_offsets = _validate_csr(
        unit["cluster_offsets"], n_members, label=f"unit {idx} cluster_offsets"
    )
    raw_c_sub = unit.get("cluster_sub_offsets")
    raw_sub = unit.get("subcluster_offsets")
    if (raw_c_sub is None) != (raw_sub is None):
        raise ValueError(
            f"unit {idx}: cluster_sub_offsets and subcluster_offsets must both be set or both None"
        )
    cluster_sub_offsets: list[int] | None = None
    subcluster_offsets: list[int] | None = None
    if raw_c_sub is not None and raw_sub is not None:
        subcluster_offsets = _validate_csr(
            raw_sub, n_members, label=f"unit {idx} subcluster_offsets"
        )
        n_subclusters = len(subcluster_offsets) - 1
        cluster_sub_offsets = _validate_csr(
            raw_c_sub, n_subclusters, label=f"unit {idx} cluster_sub_offsets"
        )
        if len(cluster_sub_offsets) != len(cluster_offsets):
            raise ValueError(
                f"unit {idx}: cluster_sub_offsets length ({len(cluster_sub_offsets)}) must equal "
                f"cluster_offsets length ({len(cluster_offsets)})"
            )
        for c in range(len(cluster_offsets) - 1):
            s_lo, s_hi = cluster_sub_offsets[c], cluster_sub_offsets[c + 1]
            if (
                subcluster_offsets[s_lo] != cluster_offsets[c]
                or subcluster_offsets[s_hi] != cluster_offsets[c + 1]
            ):
                raise ValueError(
                    f"unit {idx} cluster {c}: subcluster_offsets span "
                    f"[{subcluster_offsets[s_lo]}, {subcluster_offsets[s_hi]}) disagrees with "
                    f"cluster_offsets [{cluster_offsets[c]}, {cluster_offsets[c + 1]})"
                )

    return {
        "shard_idx": shard_idx,
        "rg_idx": rg_idx,
        "rg_offset": rg_offset,
        "local_rows": local_rows,
        "chain_lengths": chain_lengths,
        "chain_resolved": chain_resolved,
        "cluster_offsets": cluster_offsets,
        "cluster_sub_offsets": cluster_sub_offsets,
        "subcluster_offsets": subcluster_offsets,
    }


def write_view(
    units: Sequence[Mapping[str, Any]],
    out_path: str | Path,
    *,
    shards_dir: str | Path,
    extra_metadata: Mapping[str, str] | None = None,
) -> Path:
    """Validate and atomically write a ``structure_view_v1`` Parquet manifest."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    shards_root = Path(shards_dir).resolve()
    shards = ShardedProteinDataset._discover_shards(shards_root)
    relpath = Path(os.path.relpath(shards_root, out.parent.resolve())).as_posix()
    fingerprint = compute_shards_fingerprint(shards)

    validated = [_validate_unit(u, n_shards=len(shards), idx=i) for i, u in enumerate(units)]
    meta: dict[bytes, bytes] = {
        VIEW_FORMAT_KEY: VIEW_FORMAT_VERSION,
        SHARDS_RELPATH_KEY: relpath.encode("utf-8"),
        SHARDS_FINGERPRINT_KEY: fingerprint.encode("utf-8"),
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[k.encode("utf-8")] = str(v).encode("utf-8")

    schema = VIEW_SCHEMA.with_metadata(meta)
    columns = [pa.array([row[f.name] for row in validated], type=f.type) for f in VIEW_SCHEMA]
    table = pa.Table.from_arrays(columns, schema=schema)

    tmp = out.with_name(f".{out.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, out)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return out


def materialize_view_flat(
    view_path: str | Path,
    out_dir: str | Path,
    *,
    rows_per_shard: int = 10_000,
    row_group_size: int = 512,
) -> dict[str, int]:
    """Compact all rows referenced by ``view_path`` into standalone ``STRUCTURE_SCHEMA`` shards."""
    if rows_per_shard < 1 or row_group_size < 1:
        raise ValueError("rows_per_shard and row_group_size must be >= 1")
    shards = resolve_view_shards(view_path, verify_fingerprint=True)
    view_tbl = pq.read_table(view_path, columns=["shard_idx", "rg_idx", "local_rows"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    shard_indices = view_tbl["shard_idx"].to_pylist()
    rg_indices = view_tbl["rg_idx"].to_pylist()
    local_row_lists = view_tbl["local_rows"].to_pylist()

    buffered: list[pa.Table] = []
    buffered_rows = 0
    total_rows = 0
    shards_written = 0

    def _flush() -> None:
        nonlocal buffered, buffered_rows, shards_written
        if not buffered:
            return
        combined = pa.concat_tables(buffered)
        target = out / f"shard-{shards_written:05d}.parquet"
        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        try:
            pq.write_table(combined, tmp, compression="zstd", row_group_size=row_group_size)
            os.replace(tmp, target)
        except BaseException:
            if tmp.exists():
                tmp.unlink()
            raise
        shards_written += 1
        buffered = []
        buffered_rows = 0

    open_idx: int | None = None
    open_pf: pq.ParquetFile | None = None
    for s_idx, rg_idx, lrows in zip(shard_indices, rg_indices, local_row_lists, strict=True):
        if open_idx != s_idx or open_pf is None:
            open_pf = pq.ParquetFile(shards[s_idx])
            open_idx = s_idx
        avail = set(open_pf.schema_arrow.names)
        cols = [name for name in STRUCTURE_SCHEMA.names if name in avail]
        rg_tbl = open_pf.read_row_group(rg_idx, columns=cols)
        sub = rg_tbl.take(pa.array(lrows, type=pa.int32()))
        # Align missing optional columns (if any legacy shard omitted them) to STRUCTURE_SCHEMA.
        arrays = [
            sub[f.name] if f.name in avail else pa.nulls(len(sub), type=f.type)
            for f in STRUCTURE_SCHEMA
        ]
        chunk = pa.Table.from_arrays(arrays, schema=STRUCTURE_SCHEMA)
        offset = 0
        n = len(chunk)
        while offset < n:
            take_n = min(rows_per_shard - buffered_rows, n - offset)
            buffered.append(chunk.slice(offset, take_n))
            buffered_rows += take_n
            total_rows += take_n
            offset += take_n
            if buffered_rows >= rows_per_shard:
                _flush()

    _flush()
    return {"rows": total_rows, "shards": shards_written, "units": len(shard_indices)}
