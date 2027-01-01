"""Predicted-structure parser, chunked runner, and OpenProteinSet sync for fold distillation."""

from __future__ import annotations

import datetime
import gzip
import hashlib
import json
import logging
import math
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
import zlib
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gemmi
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tools.fold_data.ccd_index import load_ccd_index
from tools.fold_data.clustering import cluster_sequences
from tools.fold_data.mmcif_parser import _build_assembly_from_block
from tools.fold_data.parse_stage import (
    PART_SCHEMA,
    _write_table_atomic,
    _write_text_atomic,
)
from tools.fold_data.schemas import AF3_CRYSTALLIZATION_AIDS, DISTILL_META_SCHEMA
from tools.fold_data.splits import (
    _clean_seq,
    _is_qualifying_drug_ligand,
    screen_against_eval_db,
)
from tools.fold_data.verify import verify_dataset_dir
from tools.fold_data.weights import compute_af3_sampling_weights
from tools.fold_data.writer import (
    _align_to_schema,
    _bucket_for_id,
    _reset_dir,
    _scan_part_schemas,
    _write_shuffled_train_shards,
)

from oplm.data.build.manifest import write_manifest
from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.complex import STRUCTURE_SCHEMA, complex_to_row
from oplm.fold.data.vocab import MolType

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from concurrent.futures import Future

    from tools.fold_data.schemas import CCDEntry

    from oplm.fold.data.complex import MolecularComplex

logger = logging.getLogger(__name__)

_SUPPORTED_FORMATS: frozenset[str] = frozenset({"pdb", "pdb.gz", "cif", "cif.gz"})
_VALID_PLDDT_SCALES: frozenset[float] = frozenset({1.0, 100.0})
_PLDDT70_THRESHOLD: np.float32 = np.float32(0.70)
_FLOAT32_EPS: float = 1e-6
_MIN_LEN_CLUSTER: int = 10
_FALLBACK_CHAIN_CHARS: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_FORMAT_RANK: dict[str, int] = {"pdb.gz": 0, "pdb": 1, "cif.gz": 2, "cif": 3}
_CIF_RANK_MIN: int = 2
_CIF_SETTLED: int = 99
_STRUCTURE_EXTS: tuple[tuple[str, str], ...] = (
    (".cif.gz", "cif.gz"),
    (".pdb.gz", "pdb.gz"),
    (".cif", "cif"),
    (".pdb", "pdb"),
)
_ARCHIVE_EXTS: tuple[tuple[str, str], ...] = (
    (".tar.gz", "tar.gz"),
    (".tgz", "tgz"),
    (".tar", "tar"),
    (".zip", "zip"),
)

_WORKER_CCD: dict[str, CCDEntry] | None = None
_WORKER_CONFORMERS: ReferenceConformers | None = None
_WORKER_SOURCE_NAME: str = "openproteinset"
_WORKER_PLDDT_SCALE: float = 100.0
_WORKER_MAX_CHAINS: int = 64
_WORKER_MAX_TOKENS: int = 5120


def _next_chain_name(used: set[str]) -> str:
    for ch in _FALLBACK_CHAIN_CHARS:
        if ch not in used:
            used.add(ch)
            return ch
    idx = 1
    while f"C{idx}" in used:
        idx += 1
    name = f"C{idx}"
    used.add(name)
    return name


def _assign_missing_chain_names(st: gemmi.Structure) -> None:
    """Give unnamed PDB chains deterministic names so ``setup_entities`` recognizes them."""
    used = {chain.name.strip() for model in st for chain in model if chain.name.strip()}
    for model in st:
        model_used = set(used)
        for chain in model:
            if not chain.name.strip():
                chain.name = _next_chain_name(model_used)


@dataclass(frozen=True, slots=True)
class ParsedDistillEntry:
    """Parsed predicted structure and its ``DISTILL_META_SCHEMA`` metadata dictionary."""

    complex: MolecularComplex
    meta: dict[str, Any]


def validate_plddt_scale(plddt_scale: float) -> float:
    """Validate that ``plddt_scale`` is explicitly ``100.0`` or ``1.0``.

    Raises:
        ValueError: ``plddt_scale`` is a boolean, non-finite, or neither ``100.0`` nor ``1.0``.
    """
    if isinstance(plddt_scale, (bool, np.bool_)):
        raise ValueError(f"plddt_scale must be 100.0 or 1.0, got bool {plddt_scale!r}")
    try:
        value = float(plddt_scale)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"plddt_scale must be 100.0 or 1.0, got {plddt_scale!r}") from exc
    if not math.isfinite(value) or value not in _VALID_PLDDT_SCALES:
        raise ValueError(f"plddt_scale must be 100.0 or 1.0, got {plddt_scale!r}")
    return value


def _normalize_format(fmt: str) -> str:
    norm = fmt.strip().lower()
    if norm.startswith("."):
        norm = norm[1:]
    if norm not in _SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported structure format {fmt!r}; expected one of {sorted(_SUPPORTED_FORMATS)}"
        )
    return norm


def _pdb_string_to_structure_and_block(text: str) -> tuple[gemmi.Structure, gemmi.cif.Block] | None:
    st = gemmi.read_pdb_string(text)
    st.remove_empty_chains()
    if len(st) == 0 or len(st[0]) == 0:
        return None
    _assign_missing_chain_names(st)
    st.setup_entities()
    st.assign_label_seq_id(True)

    all_subchains: set[str] = set()
    for model in st:
        for chain in model:
            for res in chain:
                if res.subchain:
                    all_subchains.add(res.subchain)
    for ent in st.entities:
        all_subchains.update(ent.subchains)

    rename_map: dict[str, str] = {}
    for chain in st[0]:
        cname = chain.name.strip()
        if not cname or cname in all_subchains:
            continue
        poly = chain.get_polymer()
        if len(poly) == 0:
            continue
        old_id = poly.subchain_id()
        if not old_id or old_id == cname or old_id in rename_map:
            continue
        rename_map[old_id] = cname
        all_subchains.discard(old_id)
        all_subchains.add(cname)

    if rename_map:
        for model in st:
            for chain in model:
                for res in chain:
                    new_id = rename_map.get(res.subchain)
                    if new_id is not None:
                        res.subchain = new_id
        for ent in st.entities:
            ent.subchains = [rename_map.get(sid, sid) for sid in ent.subchains]

    block = st.make_mmcif_block()
    return st, block


def _cif_string_to_structure_and_block(text: str) -> tuple[gemmi.Structure, gemmi.cif.Block] | None:
    doc = gemmi.cif.read_string(text)
    if len(doc) == 0:
        return None
    block = doc[0]
    st = gemmi.make_structure_from_block(block)
    if len(st) == 0 or len(st[0]) == 0:
        return None
    if not st.entities or any(
        ent.entity_type == gemmi.EntityType.Polymer
        and ent.polymer_type == gemmi.PolymerType.Unknown
        for ent in st.entities
    ):
        st.setup_entities()
    if any(res.label_seq is None for chain in st[0] for res in chain.get_polymer()):
        st.assign_label_seq_id(True)
    return st, block


def parse_predicted_structure_bytes(
    raw_bytes: bytes,
    fmt: str,
    *,
    entry_id: str,
    source_dataset: str = "openproteinset",
    ccd_lookup: Mapping[str, CCDEntry] | None = None,
    conformers: ReferenceConformers | None = None,
    plddt_scale: float = 100.0,
    max_chains: int = 64,
    max_tokens: int = 5120,
) -> ParsedDistillEntry | str:
    """Parse one predicted ``.pdb`` or ``.cif`` structure into a distillation complex and metadata.

    Args:
        raw_bytes: Raw or gzip-compressed structure bytes.
        fmt: File format in ``{"pdb", "pdb.gz", "cif", "cif.gz"}`` (case-insensitive,
            optional leading dot).
        entry_id: Unique identifier assigned to ``complex.id`` and metadata ``id``/``pdb_id``.
        source_dataset: Provenance dataset label recorded in metadata.
        ccd_lookup: Optional CCD lookup table for ligands and modified residues. When ``None``,
            canonical protein/RNA/DNA polymers parse normally and unknown HETATMs are dropped.
        conformers: Optional preloaded :class:`ReferenceConformers` table.
        plddt_scale: Explicit divisor for B-factor pLDDT values (``100.0`` or ``1.0``).
        max_chains: Maximum chains kept when capping giant complexes.
        max_tokens: Maximum tokens kept when capping giant complexes.

    Returns:
        A :class:`ParsedDistillEntry` with ``complex.is_distillation is True`` and
        ``complex.atom_plddt`` in ``[0, 1]`` (``float32``), or a short skip-reason string
        (``"empty"``, ``"invalid_plddt"``, ``"clash_artifact"``, or ``"parse_error"``).
    """
    scale = validate_plddt_scale(plddt_scale)
    norm_fmt = _normalize_format(fmt)

    try:
        payload = gzip.decompress(raw_bytes) if norm_fmt.endswith(".gz") else raw_bytes
        if not payload or not payload.strip():
            return "empty"
        text = payload.decode("utf-8", errors="replace")
        loaded = (
            _pdb_string_to_structure_and_block(text)
            if norm_fmt.startswith("pdb")
            else _cif_string_to_structure_and_block(text)
        )
        if loaded is None:
            return "empty"
        st, block = loaded
        lookup: Mapping[str, CCDEntry] = {} if ccd_lookup is None else ccd_lookup
        parsed = _build_assembly_from_block(
            block,
            st,
            lookup,
            conformers=conformers,
            sabdab_index=None,
            entry_id=entry_id,
            pdb_id=entry_id,
            release_date=None,
            resolution=None,
            method="PREDICTED",
            is_distillation=True,
            plddt_scale=scale,
            use_assembly_gen=not norm_fmt.startswith("pdb"),
            max_chains=max_chains,
            max_tokens=max_tokens,
            crystallization_aids=AF3_CRYSTALLIZATION_AIDS,
        )
    except (OSError, EOFError, zlib.error, RuntimeError, ValueError):
        return "parse_error"

    if isinstance(parsed, str):
        return parsed

    cpx = parsed.complex
    center_atoms = cpx.token_center_atom
    center_resolved = cpx.atom_resolved[center_atoms]
    if not bool(np.any(center_resolved)):
        return "empty"

    center_plddt = cpx.atom_plddt[center_atoms]
    resolved_center_plddt = center_plddt[center_resolved]
    mean_plddt = float(np.mean(resolved_center_plddt.astype(np.float64)))
    plddt70_frac = float(np.mean(resolved_center_plddt >= _PLDDT70_THRESHOLD))

    chain_mean_plddt: list[float] = []
    chain_plddt70_frac: list[float] = []
    for asym in range(len(cpx.chains)):
        toks = cpx.chain_tokens(asym)
        ch_resolved = center_resolved[toks]
        if bool(np.any(ch_resolved)):
            ch_vals = center_plddt[toks][ch_resolved]
            chain_mean_plddt.append(float(np.mean(ch_vals.astype(np.float64))))
            chain_plddt70_frac.append(float(np.mean(ch_vals >= _PLDDT70_THRESHOLD)))
        else:
            chain_mean_plddt.append(0.0)
            chain_plddt70_frac.append(0.0)

    meta = parsed.meta.to_arrow_dict()
    meta["source_dataset"] = source_dataset
    meta["mean_plddt"] = mean_plddt
    meta["plddt70_frac"] = plddt70_frac
    meta["chain_mean_plddt"] = chain_mean_plddt
    meta["chain_plddt70_frac"] = chain_plddt70_frac
    return ParsedDistillEntry(complex=cpx, meta=meta)


@dataclass(frozen=True, slots=True)
class _LooseFileSpec:
    rel_no_ext: str
    path: Path
    fmt: str


@dataclass(frozen=True, slots=True)
class _LooseContainer:
    label: str
    files: tuple[_LooseFileSpec, ...]


@dataclass(frozen=True, slots=True)
class _ArchiveSpec:
    label: str
    path: Path
    kind: str


def _split_structure_rel(rel_posix: str) -> tuple[str, str] | None:
    """Split a relative POSIX path into ``(rel_no_ext, fmt)`` or ``None`` if ignored/unsupported."""
    raw_parts = [p for p in rel_posix.replace("\\", "/").split("/") if p and p != "."]
    if not raw_parts:
        return None
    if any(p.startswith(".") or p == ".." for p in raw_parts):
        return None
    if raw_parts[-1].lower().endswith(".tmp"):
        return None
    joined = "/".join(raw_parts)
    lower = joined.lower()
    for ext, fmt in _STRUCTURE_EXTS:
        if lower.endswith(ext):
            rel_no_ext = joined[: -len(ext)]
            if not rel_no_ext or rel_no_ext.endswith("/"):
                return None
            return rel_no_ext, fmt
    return None


def _classify_archive_name(rel_posix: str) -> tuple[str, str] | None:
    """Return ``(stem_without_archive_ext, kind)`` if ``rel_posix`` is a supported archive."""
    lower = rel_posix.lower()
    if lower.endswith(".tmp"):
        return None
    for ext, kind in _ARCHIVE_EXTS:
        if lower.endswith(ext):
            stem = rel_posix[: -len(ext)]
            if not stem or stem.endswith("/"):
                return None
            return stem, kind
    return None


def _sanitize_prefix(label: str) -> str:
    cleaned = "_".join(
        p for p in label.strip().replace("\\", "/").split("/") if p and p not in {".", ".."}
    )
    cleaned = "_".join(cleaned.split())
    return cleaned or "container"


def _assign_container_prefixes(raw_labels: Sequence[str]) -> list[str]:
    """Assign deterministic unique container prefixes (empty string when only one container)."""
    if len(raw_labels) <= 1:
        return ["" for _ in raw_labels]
    sanitized = [_sanitize_prefix(label) for label in raw_labels]
    counts = Counter(sanitized)
    used: set[str] = {label for label, count in counts.items() if count == 1}
    assigned: list[str] = []
    next_idx: dict[str, int] = {}
    for label in sanitized:
        if counts[label] == 1:
            assigned.append(label)
            continue
        idx = next_idx.get(label, 0)
        while f"{label}_{idx}" in used:
            idx += 1
        candidate = f"{label}_{idx}"
        used.add(candidate)
        next_idx[label] = idx + 1
        assigned.append(candidate)
    return assigned


def derive_distill_entry_id(prefix: str, rel_no_ext: str) -> str:
    """Derive a deterministic, collision-resistant distillation entry ID.

    Strips optional trailing ``.gz`` then ``.cif``/``.pdb`` extensions, drops redundant ``pdb``
    path segments when multiple path segments exist, collapses adjacent identical trailing
    segments (e.g. ``aa/U1/pdb/U1`` -> ``aa_U1``), joins segments with ``_``, and prepends
    ``<prefix>__`` whenever ``prefix`` is non-empty.
    """
    normalized = rel_no_ext.strip().replace("\\", "/")
    lower = normalized.lower()
    if lower.endswith(".gz"):
        normalized = normalized[:-3]
        lower = normalized.lower()
    if lower.endswith(".cif") or lower.endswith(".pdb"):
        normalized = normalized[:-4]

    parts = [p for p in normalized.split("/") if p and p != "."]
    if not parts:
        raise ValueError(f"Cannot derive entry ID from empty path {rel_no_ext!r}")
    if len(parts) > 1:
        filtered = [p for p in parts if p.lower() != "pdb"]
        if filtered:
            parts = filtered
    while len(parts) >= 2 and parts[-1] == parts[-2]:
        parts.pop()
    stem = "_".join(parts)
    clean_prefix = prefix.strip()
    return f"{clean_prefix}__{stem}" if clean_prefix else stem


def _discover_inputs(
    inputs: Sequence[Path],
) -> tuple[list[tuple[str, Path, str]], list[tuple[str, _ArchiveSpec]]]:
    """Discover deduplicated loose structure files and archive containers across ``inputs``."""
    seen_resolved: set[Path] = set()
    unique_inputs: list[Path] = []
    for raw_path in inputs:
        if not raw_path.exists():
            raise FileNotFoundError(f"Input path not found: {raw_path}")
        resolved = raw_path.resolve()
        if resolved not in seen_resolved:
            seen_resolved.add(resolved)
            unique_inputs.append(raw_path)

    containers: list[_LooseContainer | _ArchiveSpec] = []
    direct_group_idx: dict[Path, int] = {}
    direct_files_by_parent: dict[Path, dict[str, _LooseFileSpec]] = {}

    for root in unique_inputs:
        if root.is_dir():
            root_label = root.name or "root"
            candidates: list[tuple[str, Path]] = []
            for item in root.rglob("*"):
                if not item.is_file():
                    continue
                rel_parts = item.relative_to(root).parts
                if any(p.startswith(".") for p in rel_parts):
                    continue
                if item.name.lower().endswith(".tmp"):
                    continue
                candidates.append(("/".join(rel_parts), item))
            candidates.sort(key=lambda pair: pair[0])

            loose_by_rel: dict[str, _LooseFileSpec] = {}
            nested_archives: list[_ArchiveSpec] = []
            for rel_posix, item in candidates:
                arch_info = _classify_archive_name(rel_posix)
                if arch_info is not None:
                    arch_stem, kind = arch_info
                    label = (
                        f"{root_label}_{arch_stem.replace('/', '_')}"
                        if len(unique_inputs) > 1
                        else arch_stem.replace("/", "_")
                    )
                    nested_archives.append(_ArchiveSpec(label=label, path=item, kind=kind))
                    continue
                struct_info = _split_structure_rel(rel_posix)
                if struct_info is None:
                    continue
                rel_no_ext, fmt = struct_info
                prev = loose_by_rel.get(rel_no_ext)
                if prev is None or _FORMAT_RANK[fmt] > _FORMAT_RANK[prev.fmt]:
                    loose_by_rel[rel_no_ext] = _LooseFileSpec(
                        rel_no_ext=rel_no_ext, path=item, fmt=fmt
                    )

            if loose_by_rel:
                ordered_loose = tuple(loose_by_rel[k] for k in sorted(loose_by_rel))
                containers.append(_LooseContainer(label=root_label, files=ordered_loose))
            containers.extend(nested_archives)
        elif root.is_file():
            arch_info = _classify_archive_name(root.name)
            if arch_info is not None:
                arch_stem, kind = arch_info
                containers.append(_ArchiveSpec(label=arch_stem, path=root, kind=kind))
                continue
            struct_info = _split_structure_rel(root.name)
            if struct_info is None:
                raise ValueError(f"Unsupported input file format: {root}")
            rel_no_ext, fmt = struct_info
            parent = root.resolve().parent
            if parent not in direct_group_idx:
                direct_group_idx[parent] = len(containers)
                direct_files_by_parent[parent] = {}
                containers.append(_LooseContainer(label=parent.name or "files", files=()))
            group = direct_files_by_parent[parent]
            prev = group.get(rel_no_ext)
            if prev is None or _FORMAT_RANK[fmt] > _FORMAT_RANK[prev.fmt]:
                group[rel_no_ext] = _LooseFileSpec(rel_no_ext=rel_no_ext, path=root, fmt=fmt)
        else:
            raise ValueError(f"Unsupported input path (not a file or directory): {root}")

    for parent, idx in direct_group_idx.items():
        group = direct_files_by_parent[parent]
        placeholder = containers[idx]
        assert isinstance(placeholder, _LooseContainer)
        containers[idx] = _LooseContainer(
            label=placeholder.label,
            files=tuple(group[k] for k in sorted(group)),
        )

    prefixes = _assign_container_prefixes([c.label for c in containers])
    loose_entries: list[tuple[str, Path, str]] = []
    archive_entries: list[tuple[str, _ArchiveSpec]] = []
    for prefix, container in zip(prefixes, containers, strict=True):
        if isinstance(container, _LooseContainer):
            for spec in container.files:
                entry_id = derive_distill_entry_id(prefix, spec.rel_no_ext)
                loose_entries.append((entry_id, spec.path, spec.fmt))
        else:
            archive_entries.append((prefix, container))
    return loose_entries, archive_entries


def _chunk_for_key(key: str, num_chunks: int) -> int:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % num_chunks


def _iter_zip_members(
    archive_path: Path,
    *,
    chunk_index: int,
    num_chunks: int,
    filter_by_chunk: bool,
) -> Iterator[tuple[str, str, bytes]]:
    with zipfile.ZipFile(archive_path, "r") as zf:
        best: dict[str, tuple[int, str, zipfile.ZipInfo]] = {}
        for info in zf.infolist():
            if info.is_dir():
                continue
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                continue
            parsed = _split_structure_rel(info.filename)
            if parsed is None:
                continue
            rel_no_ext, fmt = parsed
            rank = _FORMAT_RANK[fmt]
            prev = best.get(rel_no_ext)
            if prev is None or rank > prev[0]:
                best[rel_no_ext] = (rank, fmt, info)

        for dedup_idx, rel_no_ext in enumerate(sorted(best)):
            if filter_by_chunk and (dedup_idx % num_chunks != chunk_index):
                continue
            _, fmt, info = best[rel_no_ext]
            yield rel_no_ext, fmt, zf.read(info)


def _iter_tar_members(
    archive_path: Path,
    *,
    chunk_index: int,
    num_chunks: int,
    filter_by_chunk: bool,
) -> Iterator[tuple[str, str, bytes]]:
    with tarfile.open(archive_path, "r:") as tf:
        best: dict[str, tuple[int, str, tarfile.TarInfo]] = {}
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parsed = _split_structure_rel(member.name)
            if parsed is None:
                continue
            rel_no_ext, fmt = parsed
            rank = _FORMAT_RANK[fmt]
            prev = best.get(rel_no_ext)
            if prev is None or rank > prev[0]:
                best[rel_no_ext] = (rank, fmt, member)

        for dedup_idx, rel_no_ext in enumerate(sorted(best)):
            if filter_by_chunk and (dedup_idx % num_chunks != chunk_index):
                continue
            _, fmt, member = best[rel_no_ext]
            fh = tf.extractfile(member)
            if fh is not None:
                with fh:
                    payload = fh.read()
            else:
                payload = b""
            yield rel_no_ext, fmt, payload


def _init_distill_worker(
    ccd_index_path: Path | None,
    source_name: str,
    plddt_scale: float,
    max_chains: int,
    max_tokens: int,
) -> None:
    global _WORKER_CCD, _WORKER_CONFORMERS
    global _WORKER_SOURCE_NAME, _WORKER_PLDDT_SCALE, _WORKER_MAX_CHAINS, _WORKER_MAX_TOKENS
    _WORKER_CCD = load_ccd_index(ccd_index_path) if ccd_index_path is not None else None
    _WORKER_CONFORMERS = ReferenceConformers.load()
    _WORKER_SOURCE_NAME = source_name
    _WORKER_PLDDT_SCALE = plddt_scale
    _WORKER_MAX_CHAINS = max_chains
    _WORKER_MAX_TOKENS = max_tokens


def _parse_distill_payload_in_worker(
    raw_bytes: bytes,
    fmt: str,
    entry_id: str,
) -> ParsedDistillEntry | str:
    return parse_predicted_structure_bytes(
        raw_bytes,
        fmt,
        entry_id=entry_id,
        source_dataset=_WORKER_SOURCE_NAME,
        ccd_lookup=_WORKER_CCD,
        conformers=_WORKER_CONFORMERS,
        plddt_scale=_WORKER_PLDDT_SCALE,
        max_chains=_WORKER_MAX_CHAINS,
        max_tokens=_WORKER_MAX_TOKENS,
    )


def _parse_distill_file_in_worker(
    path: Path,
    fmt: str,
    entry_id: str,
) -> ParsedDistillEntry | str:
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        logger.warning("Failed to read %s: %s", path, exc)
        return "parse_error"
    return _parse_distill_payload_in_worker(raw_bytes, fmt, entry_id)


def _entries_to_distill_tables(
    entries: Sequence[ParsedDistillEntry],
    *,
    part_name: str,
) -> tuple[pa.Table, pa.Table]:
    part_rows: list[dict[str, object]] = []
    meta_rows: list[dict[str, Any]] = []
    for row_idx, parsed in enumerate(entries):
        row = complex_to_row(parsed.complex)
        row["source_dataset"] = parsed.meta["source_dataset"]
        row["release_date"] = parsed.meta["release_date"]
        row["resolution"] = parsed.meta["resolution"]
        row["method"] = parsed.meta["method"]
        part_rows.append(row)
        meta_rows.append({**parsed.meta, "part_file": part_name, "part_row": row_idx})

    part_cols = [pa.array([r[f.name] for r in part_rows], type=f.type) for f in PART_SCHEMA]
    part_table = pa.Table.from_arrays(part_cols, schema=PART_SCHEMA)
    meta_table = pa.Table.from_pylist(meta_rows, schema=DISTILL_META_SCHEMA)
    return part_table, meta_table


def _flush_distill_part(
    out_dir: Path,
    chunk_index: int,
    seq: int,
    entries: Sequence[ParsedDistillEntry],
) -> tuple[str, str]:
    part_name = f"part-{chunk_index:05d}-{seq:05d}.parquet"
    meta_name = f"meta-{chunk_index:05d}-{seq:05d}.parquet"
    part_table, meta_table = _entries_to_distill_tables(entries, part_name=part_name)
    _write_table_atomic(part_table, out_dir / part_name)
    _write_table_atomic(meta_table, out_dir / meta_name)
    return part_name, meta_name


def _write_distill_tables_part(
    out_dir: Path,
    chunk_index: int,
    seq: int,
    part_table: pa.Table,
    meta_table: pa.Table,
) -> tuple[str, str]:
    part_name = f"part-{chunk_index:05d}-{seq:05d}.parquet"
    meta_name = f"meta-{chunk_index:05d}-{seq:05d}.parquet"
    n_rows = part_table.num_rows
    part_file_idx = DISTILL_META_SCHEMA.get_field_index("part_file")
    part_row_idx = DISTILL_META_SCHEMA.get_field_index("part_row")
    updated_meta = meta_table.set_column(
        part_file_idx,
        DISTILL_META_SCHEMA.field(part_file_idx),
        pa.array([part_name] * n_rows, type=pa.string()),
    ).set_column(
        part_row_idx,
        DISTILL_META_SCHEMA.field(part_row_idx),
        pa.array(range(n_rows), type=pa.int32()),
    )
    _write_table_atomic(part_table, out_dir / part_name)
    _write_table_atomic(updated_meta, out_dir / meta_name)
    return part_name, meta_name


def run_parse_distill(
    inputs: Sequence[Path],
    out_dir: Path,
    *,
    source_name: str = "openproteinset",
    ccd_index_path: Path | None = None,
    plddt_scale: float = 100.0,
    workers: int = 1,
    num_chunks: int = 1,
    chunk_index: int = 0,
    rows_per_part: int = 2048,
    max_chains: int = 64,
    max_tokens: int = 5120,
    force: bool = False,
) -> dict[str, Any]:
    """Parse one deterministic slice of predicted structures into Parquet parts and metadata.

    Accepts files (``.tar``, ``.tar.gz``, ``.tgz``, ``.zip``, or direct ``.pdb[.gz]``/``.cif[.gz]``)
    and directories (recursively discovering loose structure files and nested archives while
    ignoring dotfiles and ``*.tmp``). Deduplicates dual-format siblings preferring ``.cif`` over
    ``.pdb`` (including single-pass streaming ``.tar.gz``/``.tgz`` archives). Writes
    ``PART_SCHEMA`` ``part-*.parquet`` shards, ``DISTILL_META_SCHEMA`` ``meta-*.parquet`` shards,
    and per-chunk ``parse_summary*.json`` + ``_SUCCESS*`` markers.
    """
    scale = validate_plddt_scale(plddt_scale)
    if not source_name or not source_name.strip():
        raise ValueError(f"source_name must be non-empty; got {source_name!r}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1; got {workers}")
    if num_chunks < 1:
        raise ValueError(f"num_chunks must be >= 1; got {num_chunks}")
    if not (0 <= chunk_index < num_chunks):
        raise ValueError(f"chunk_index must be in [0, {num_chunks}); got {chunk_index}")
    if rows_per_part < 1:
        raise ValueError(f"rows_per_part must be >= 1; got {rows_per_part}")
    if max_chains < 1:
        raise ValueError(f"max_chains must be >= 1; got {max_chains}")
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1; got {max_tokens}")
    if not inputs:
        raise ValueError("inputs must contain at least one path")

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
        return {
            "source_name": source_name,
            "chunk_index": chunk_index,
            "num_chunks": num_chunks,
            "resumed_skip": True,
        }

    if ccd_index_path is not None and not ccd_index_path.is_file():
        raise FileNotFoundError(f"CCD index not found: {ccd_index_path}")

    loose_entries, archive_entries = _discover_inputs(inputs)

    out_dir.mkdir(parents=True, exist_ok=True)
    if force:
        success_path.unlink(missing_ok=True)
    for pattern in (
        f"part-{chunk_index:05d}-*.parquet",
        f"meta-{chunk_index:05d}-*.parquet",
        f"part-{chunk_index:05d}-*.parquet.tmp",
        f"meta-{chunk_index:05d}-*.parquet.tmp",
    ):
        for stale in out_dir.glob(pattern):
            stale.unlink(missing_ok=True)
    for stale_tmp in out_dir.glob(f".tmp_tgz_{chunk_index:05d}_*"):
        if stale_tmp.is_dir() and not stale_tmp.is_symlink():
            shutil.rmtree(stale_tmp)
        else:
            stale_tmp.unlink(missing_ok=True)

    selected_loose = loose_entries[chunk_index::num_chunks]
    if len(archive_entries) >= num_chunks:
        selected_archives = archive_entries[chunk_index::num_chunks]
        filter_archive_members = False
    else:
        selected_archives = archive_entries
        filter_archive_members = num_chunks > 1

    skip_counts: dict[str, int] = {}
    parts: list[str] = []
    meta_parts: list[str] = []
    buffer: list[ParsedDistillEntry] = []
    files_seen = 0
    n_parsed = 0
    seq = 0

    def flush_buffer() -> None:
        nonlocal seq
        if not buffer:
            return
        part_name, meta_name = _flush_distill_part(out_dir, chunk_index, seq, buffer)
        parts.append(part_name)
        meta_parts.append(meta_name)
        buffer.clear()
        seq += 1

    def emit_tables(part_table: pa.Table, meta_table: pa.Table) -> None:
        nonlocal n_parsed, seq
        n_rows = part_table.num_rows
        if n_rows == 0:
            return
        part_name, meta_name = _write_distill_tables_part(
            out_dir, chunk_index, seq, part_table, meta_table
        )
        parts.append(part_name)
        meta_parts.append(meta_name)
        n_parsed += n_rows
        seq += 1

    def record_result(result: ParsedDistillEntry | str) -> None:
        nonlocal n_parsed
        if isinstance(result, str):
            skip_counts[result] = skip_counts.get(result, 0) + 1
            return
        buffer.append(result)
        n_parsed += 1
        if len(buffer) >= rows_per_part:
            flush_buffer()

    pending: dict[Future[ParsedDistillEntry | str], Callable[[ParsedDistillEntry | str], None]] = {}
    max_inflight = 4 * workers

    if selected_loose or selected_archives:
        with ExitStack() as stack:
            local_ccd: dict[str, CCDEntry] | None = None
            local_conformers: ReferenceConformers | None = None
            pool: ProcessPoolExecutor | None = None

            if workers == 1:
                local_ccd = load_ccd_index(ccd_index_path) if ccd_index_path is not None else None
                local_conformers = ReferenceConformers.load()
            else:
                pool = stack.enter_context(
                    ProcessPoolExecutor(
                        max_workers=workers,
                        initializer=_init_distill_worker,
                        initargs=(ccd_index_path, source_name, scale, max_chains, max_tokens),
                    )
                )

            def harvest_once() -> None:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    cb = pending.pop(fut)
                    cb(fut.result())

            def drain() -> None:
                while pending:
                    harvest_once()

            def submit_payload(
                raw_bytes: bytes,
                fmt: str,
                entry_id: str,
                on_result: Callable[[ParsedDistillEntry | str], None],
            ) -> None:
                if pool is None:
                    res = parse_predicted_structure_bytes(
                        raw_bytes,
                        fmt,
                        entry_id=entry_id,
                        source_dataset=source_name,
                        ccd_lookup=local_ccd,
                        conformers=local_conformers,
                        plddt_scale=scale,
                        max_chains=max_chains,
                        max_tokens=max_tokens,
                    )
                    on_result(res)
                    return
                fut = pool.submit(_parse_distill_payload_in_worker, raw_bytes, fmt, entry_id)
                pending[fut] = on_result
                if len(pending) >= max_inflight:
                    harvest_once()

            def submit_file(
                path: Path,
                fmt: str,
                entry_id: str,
                on_result: Callable[[ParsedDistillEntry | str], None],
            ) -> None:
                if pool is None:
                    try:
                        raw_bytes = path.read_bytes()
                    except OSError as exc:
                        logger.warning("Failed to read %s: %s", path, exc)
                        on_result("parse_error")
                        return
                    submit_payload(raw_bytes, fmt, entry_id, on_result)
                    return
                fut = pool.submit(_parse_distill_file_in_worker, path, fmt, entry_id)
                pending[fut] = on_result
                if len(pending) >= max_inflight:
                    harvest_once()

            def process_streaming_tgz(prefix: str, arch_path: Path) -> None:
                nonlocal files_seen
                seen_rank: dict[str, int] = {}
                pending_pdb: dict[str, ParsedDistillEntry] = {}
                pending_pdb_skips: dict[str, str] = {}
                spill_files: list[tuple[Path, Path]] = []
                spilled_rel_to_loc: dict[str, tuple[int, int]] = {}
                superseded_locs: set[tuple[int, int]] = set()

                with tempfile.TemporaryDirectory(
                    prefix=f".tmp_tgz_{chunk_index:05d}_",
                    dir=out_dir,
                ) as tmp_tgz_str:
                    tmp_tgz_dir = Path(tmp_tgz_str)

                    def spill_pending_pdb() -> None:
                        if not pending_pdb:
                            return
                        spill_idx = len(spill_files)
                        ordered_keys = sorted(pending_pdb)
                        ordered_entries = [pending_pdb[k] for k in ordered_keys]
                        sp_part = tmp_tgz_dir / f"spill-{spill_idx:05d}-part.parquet"
                        sp_meta = tmp_tgz_dir / f"spill-{spill_idx:05d}-meta.parquet"
                        sp_part_tbl, sp_meta_tbl = _entries_to_distill_tables(
                            ordered_entries, part_name=sp_part.name
                        )
                        _write_table_atomic(sp_part_tbl, sp_part)
                        _write_table_atomic(sp_meta_tbl, sp_meta)
                        for row_idx, rel_key in enumerate(ordered_keys):
                            spilled_rel_to_loc[rel_key] = (spill_idx, row_idx)
                        spill_files.append((sp_part, sp_meta))
                        pending_pdb.clear()

                    with tarfile.open(arch_path, "r|gz") as tf:
                        for member in tf:
                            # stdlib TarFile.members grows in next() but is absent from typeshed.
                            tf.members.clear()  # ty: ignore[unresolved-attribute]
                            if not member.isfile():
                                continue
                            parsed_rel = _split_structure_rel(member.name)
                            if parsed_rel is None:
                                continue
                            rel_no_ext, fmt = parsed_rel
                            if (
                                filter_archive_members
                                and _chunk_for_key(rel_no_ext, num_chunks) != chunk_index
                            ):
                                continue

                            rank = _FORMAT_RANK[fmt]
                            prev_rank = seen_rank.get(rel_no_ext)
                            if prev_rank is not None and (
                                prev_rank >= _CIF_RANK_MIN or rank <= prev_rank
                            ):
                                continue

                            fh = tf.extractfile(member)
                            if fh is not None:
                                with fh:
                                    payload = fh.read()
                            else:
                                payload = b""
                            entry_id = derive_distill_entry_id(prefix, rel_no_ext)

                            if rank >= _CIF_RANK_MIN:
                                seen_rank[rel_no_ext] = _CIF_SETTLED
                                pending_pdb.pop(rel_no_ext, None)
                                pending_pdb_skips.pop(rel_no_ext, None)
                                if (
                                    old_loc := spilled_rel_to_loc.pop(rel_no_ext, None)
                                ) is not None:
                                    superseded_locs.add(old_loc)
                                submit_payload(payload, fmt, entry_id, record_result)
                            else:
                                seen_rank[rel_no_ext] = rank
                                pending_pdb.pop(rel_no_ext, None)
                                pending_pdb_skips.pop(rel_no_ext, None)
                                if (
                                    old_loc := spilled_rel_to_loc.pop(rel_no_ext, None)
                                ) is not None:
                                    superseded_locs.add(old_loc)

                                def _on_pdb_done(
                                    res: ParsedDistillEntry | str,
                                    _rel: str = rel_no_ext,
                                    _rank: int = rank,
                                ) -> None:
                                    if seen_rank.get(_rel) != _rank:
                                        return
                                    if isinstance(res, str):
                                        pending_pdb_skips[_rel] = res
                                        return
                                    pending_pdb[_rel] = res
                                    if len(pending_pdb) >= rows_per_part:
                                        spill_pending_pdb()

                                submit_payload(payload, fmt, entry_id, _on_pdb_done)

                    drain()
                    files_seen += len(seen_rank)
                    for rel_key in sorted(pending_pdb_skips):
                        record_result(pending_pdb_skips[rel_key])
                    pending_pdb_skips.clear()

                    if spill_files:
                        flush_buffer()
                        carry_parts: list[pa.Table] = []
                        carry_metas: list[pa.Table] = []
                        carry_rows = 0

                        def _flush_carry(count: int) -> None:
                            nonlocal carry_rows
                            if count <= 0:
                                return
                            cat_part = (
                                carry_parts[0]
                                if len(carry_parts) == 1
                                else pa.concat_tables(carry_parts)
                            )
                            cat_meta = (
                                carry_metas[0]
                                if len(carry_metas) == 1
                                else pa.concat_tables(carry_metas)
                            )
                            emit_tables(cat_part.slice(0, count), cat_meta.slice(0, count))
                            rem = cat_part.num_rows - count
                            carry_parts.clear()
                            carry_metas.clear()
                            if rem > 0:
                                carry_parts.append(cat_part.slice(count, rem))
                                carry_metas.append(cat_meta.slice(count, rem))
                            carry_rows = rem

                        for spill_idx, (sp_part, sp_meta) in enumerate(spill_files):
                            sp_part_tbl = pq.read_table(sp_part)
                            sp_meta_tbl = pq.read_table(sp_meta)
                            keep_indices = [
                                row_idx
                                for row_idx in range(sp_part_tbl.num_rows)
                                if (spill_idx, row_idx) not in superseded_locs
                            ]
                            if not keep_indices:
                                continue
                            if len(keep_indices) < sp_part_tbl.num_rows:
                                idx_arr = pa.array(keep_indices, type=pa.int64())
                                sp_part_tbl = sp_part_tbl.take(idx_arr)
                                sp_meta_tbl = sp_meta_tbl.take(idx_arr)
                            carry_parts.append(sp_part_tbl)
                            carry_metas.append(sp_meta_tbl)
                            carry_rows += sp_part_tbl.num_rows
                            while carry_rows >= rows_per_part:
                                _flush_carry(rows_per_part)

                        if carry_rows > 0:
                            _flush_carry(carry_rows)

                    for rel_key in sorted(pending_pdb):
                        record_result(pending_pdb[rel_key])
                    pending_pdb.clear()
                    seen_rank.clear()
                    spilled_rel_to_loc.clear()
                    superseded_locs.clear()

            for entry_id, path, fmt in selected_loose:
                files_seen += 1
                submit_file(path, fmt, entry_id, record_result)

            for prefix, arch in selected_archives:
                if arch.kind in ("tar.gz", "tgz"):
                    process_streaming_tgz(prefix, arch.path)
                elif arch.kind == "tar":
                    for rel_no_ext, fmt, payload in _iter_tar_members(
                        arch.path,
                        chunk_index=chunk_index,
                        num_chunks=num_chunks,
                        filter_by_chunk=filter_archive_members,
                    ):
                        files_seen += 1
                        submit_payload(
                            payload, fmt, derive_distill_entry_id(prefix, rel_no_ext), record_result
                        )
                elif arch.kind == "zip":
                    for rel_no_ext, fmt, payload in _iter_zip_members(
                        arch.path,
                        chunk_index=chunk_index,
                        num_chunks=num_chunks,
                        filter_by_chunk=filter_archive_members,
                    ):
                        files_seen += 1
                        submit_payload(
                            payload, fmt, derive_distill_entry_id(prefix, rel_no_ext), record_result
                        )

            drain()

    flush_buffer()

    completed_utc = datetime.datetime.now(datetime.UTC).isoformat()
    summary: dict[str, Any] = {
        "completed_utc": completed_utc,
        "source_name": source_name,
        "plddt_scale": scale,
        "chunk_index": chunk_index,
        "num_chunks": num_chunks,
        "files_seen": files_seen,
        "parsed": n_parsed,
        "skipped": sum(skip_counts.values()),
        "skip_counts": dict(sorted(skip_counts.items())),
        "parts": parts,
        "meta_parts": meta_parts,
    }
    _write_text_atomic(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_text_atomic(success_path, completed_utc + "\n")
    return summary


def download_openproteinset(
    raw_dir: Path,
    *,
    s3_uri: str = "s3://openfold/uniclust30/",
    aws: str = "aws",
    force: bool = False,
) -> dict[str, Any]:
    """Sync only predicted structure files from OpenProteinSet S3 into ``raw_dir/uniclust30``.

    Uses ``aws s3 sync --no-sign-request`` with ``--exclude *`` and ``--include`` rules for
    ``*.pdb``, ``*.pdb.gz``, ``*.cif``, and ``*.cif.gz`` so huge MSA files are skipped. Writes
    ``download_openproteinset_summary.json`` and ``_SUCCESS`` and skips cleanly on resume unless
    ``force=True``.

    Raises:
        FileNotFoundError: ``aws`` executable cannot be found on ``PATH`` or at the given path.
        ValueError: ``s3_uri`` is empty.
    """
    if not s3_uri or not s3_uri.strip():
        raise ValueError(f"s3_uri must be non-empty; got {s3_uri!r}")

    success_path = raw_dir / "_SUCCESS"
    summary_path = raw_dir / "download_openproteinset_summary.json"
    if success_path.exists() and not force:
        if summary_path.is_file():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            return {**existing, "resumed_skip": True}
        return {"s3_uri": s3_uri, "dest_dir": str(raw_dir / "uniclust30"), "resumed_skip": True}

    if shutil.which(aws) is None:
        raise FileNotFoundError(f"AWS CLI executable not found: {aws}")

    raw_dir.mkdir(parents=True, exist_ok=True)
    dest_dir = raw_dir / "uniclust30"
    dest_dir.mkdir(parents=True, exist_ok=True)
    if force:
        success_path.unlink(missing_ok=True)

    cmd = [
        aws,
        "s3",
        "sync",
        s3_uri,
        str(dest_dir),
        "--no-sign-request",
        "--exclude",
        "*",
        "--include",
        "*.pdb",
        "--include",
        "*.pdb.gz",
        "--include",
        "*.cif",
        "--include",
        "*.cif.gz",
    ]
    subprocess.run(cmd, check=True)

    completed_utc = datetime.datetime.now(datetime.UTC).isoformat()
    summary: dict[str, Any] = {
        "completed_utc": completed_utc,
        "s3_uri": s3_uri,
        "dest_dir": str(dest_dir),
        "command": cmd,
    }
    _write_text_atomic(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_text_atomic(success_path, completed_utc + "\n")
    return summary


def _validate_build_distill_args(
    *,
    eval_screen_db: Path | None,
    skip_eval_screen: bool,
    extra_monomer_eval_dirs: Sequence[Path],
    ccd_index_path: Path | None,
    min_tokens: int,
    max_tokens: int,
    min_mean_plddt: float,
    min_plddt70_frac: float,
    min_chain_resolved_frac: float,
    min_long_range_contacts: int,
    min_interface_contacts: int,
    cluster_protein_seq_id: float,
    cluster_na_seq_id: float,
    threads: int,
    n_buckets: int,
    train_row_group_size: int,
    train_rows_per_shard: int,
    seed: int,
) -> None:
    if eval_screen_db is None and not skip_eval_screen:
        raise ValueError("eval_screen_db is required unless skip_eval_screen=True")
    if not skip_eval_screen and eval_screen_db is not None and not eval_screen_db.is_dir():
        raise FileNotFoundError(f"eval_screen_db directory not found: {eval_screen_db}")
    if not skip_eval_screen:
        for extra_dir in extra_monomer_eval_dirs:
            if not extra_dir.is_dir():
                raise FileNotFoundError(f"Extra monomer eval directory not found: {extra_dir}")
            if not any(extra_dir.glob("*.parquet")):
                raise ValueError(
                    f"Extra monomer eval directory contains no *.parquet shards: {extra_dir}"
                )
    if ccd_index_path is not None and not ccd_index_path.is_file():
        raise FileNotFoundError(f"CCD index not found: {ccd_index_path}")
    if min_tokens < 1:
        raise ValueError(f"min_tokens must be >= 1; got {min_tokens}")
    if max_tokens < min_tokens:
        raise ValueError(f"max_tokens ({max_tokens}) must be >= min_tokens ({min_tokens})")
    for name, val in (
        ("min_mean_plddt", min_mean_plddt),
        ("min_plddt70_frac", min_plddt70_frac),
        ("min_chain_resolved_frac", min_chain_resolved_frac),
    ):
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be finite and in [0.0, 1.0]; got {val}")
    if min_long_range_contacts < 0:
        raise ValueError(f"min_long_range_contacts must be >= 0; got {min_long_range_contacts}")
    if min_interface_contacts < 0:
        raise ValueError(f"min_interface_contacts must be >= 0; got {min_interface_contacts}")
    for name, val in (
        ("cluster_protein_seq_id", cluster_protein_seq_id),
        ("cluster_na_seq_id", cluster_na_seq_id),
    ):
        if not math.isfinite(val) or not (0.0 < val <= 1.0):
            raise ValueError(f"{name} must be finite and in (0.0, 1.0]; got {val}")
    if threads < 1:
        raise ValueError(f"threads must be >= 1; got {threads}")
    if n_buckets < 1:
        raise ValueError(f"n_buckets must be >= 1; got {n_buckets}")
    if train_row_group_size < 1:
        raise ValueError(f"train_row_group_size must be >= 1; got {train_row_group_size}")
    if train_rows_per_shard < 1:
        raise ValueError(f"train_rows_per_shard must be >= 1; got {train_rows_per_shard}")
    if seed < 0:
        raise ValueError(f"seed must be >= 0; got {seed}")


def _load_distill_metas(meta_paths: Sequence[Path]) -> list[dict[str, Any]]:
    required_cols = set(DISTILL_META_SCHEMA.names)
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in meta_paths:
        table = pq.read_table(path)
        missing = sorted(required_cols - set(table.schema.names))
        if missing:
            raise ValueError(f"{path}: missing required DISTILL_META_SCHEMA columns: {missing}")
        for row in table.to_pylist():
            aid = str(row["id"])
            if aid in seen_ids:
                raise ValueError(f"Duplicate distillation entry id across metadata shards: {aid}")
            seen_ids.add(aid)
            rows.append(row)
    return rows


def _quality_drop_reason(
    meta: Mapping[str, Any],
    *,
    min_tokens: int,
    max_tokens: int,
    min_mean_plddt: float,
    min_plddt70_frac: float,
    min_chain_resolved_frac: float,
    min_long_range_contacts: int,
    min_interface_contacts: int,
) -> str | None:
    num_tokens = int(meta["num_tokens"])
    if num_tokens < min_tokens:
        return "min_tokens"
    if num_tokens > max_tokens:
        return "max_tokens"

    mean_plddt = float(meta["mean_plddt"])
    if not math.isfinite(mean_plddt) or mean_plddt < min_mean_plddt - _FLOAT32_EPS:
        return "min_mean_plddt"

    plddt70_frac = float(meta["plddt70_frac"])
    if not math.isfinite(plddt70_frac) or plddt70_frac < min_plddt70_frac - _FLOAT32_EPS:
        return "min_plddt70_frac"

    res_fracs = [float(x) for x in (meta["chain_resolved_frac"] or ())]
    if not res_fracs or any(
        not math.isfinite(f) or f < min_chain_resolved_frac - _FLOAT32_EPS for f in res_fracs
    ):
        return "min_chain_resolved_frac"

    if min_long_range_contacts > 0:
        protein_lr = [
            int(lr)
            for mt, lr in zip(
                meta["chain_mol_types"], meta["chain_long_range_contacts"], strict=True
            )
            if int(mt) == int(MolType.PROTEIN)
        ]
        if protein_lr and max(protein_lr) < min_long_range_contacts:
            return "min_long_range_contacts"

    if min_interface_contacts > 0:
        num_chains = int(meta["num_chains"])
        max_iface = max((int(n) for n in (meta["contacting_pairs_n"] or ())), default=0)
        if num_chains < 2 or max_iface < min_interface_contacts:
            return "min_interface_contacts"

    return None


def _has_qualifying_drug_ligand(meta: Mapping[str, Any]) -> bool:
    return any(
        _is_qualifying_drug_ligand(str(ccd), int(heavy), bool(is_sacc))
        for ccd, heavy, is_sacc in zip(
            meta["ligand_ccds"],
            meta["ligand_heavy_atoms"],
            meta["ligand_is_saccharide"],
            strict=True,
        )
    )


def _build_distill_dataset_impl(
    parsed_dir: Path,
    out_dir: Path,
    *,
    eval_screen_db: Path | None,
    skip_eval_screen: bool,
    extra_monomer_eval_dirs: Sequence[Path],
    ccd_index_path: Path | None,
    min_tokens: int,
    max_tokens: int,
    min_mean_plddt: float,
    min_plddt70_frac: float,
    min_chain_resolved_frac: float,
    min_long_range_contacts: int,
    min_interface_contacts: int,
    cluster_protein_seq_id: float,
    cluster_na_seq_id: float,
    mmseqs: str,
    threads: int,
    n_buckets: int,
    train_row_group_size: int,
    train_rows_per_shard: int,
    seed: int,
    force: bool,
    max_train_rows_check: int = 128,
    crop_size: int = 64,
) -> dict[str, Any]:
    _validate_build_distill_args(
        eval_screen_db=eval_screen_db,
        skip_eval_screen=skip_eval_screen,
        extra_monomer_eval_dirs=extra_monomer_eval_dirs,
        ccd_index_path=ccd_index_path,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        min_mean_plddt=min_mean_plddt,
        min_plddt70_frac=min_plddt70_frac,
        min_chain_resolved_frac=min_chain_resolved_frac,
        min_long_range_contacts=min_long_range_contacts,
        min_interface_contacts=min_interface_contacts,
        cluster_protein_seq_id=cluster_protein_seq_id,
        cluster_na_seq_id=cluster_na_seq_id,
        threads=threads,
        n_buckets=n_buckets,
        train_row_group_size=train_row_group_size,
        train_rows_per_shard=train_rows_per_shard,
        seed=seed,
    )

    success_path = out_dir / "_SUCCESS"
    summary_path = out_dir / "summary.json"
    if success_path.exists() and not force:
        if summary_path.is_file():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            return {**existing, "resumed_skip": True}
        return {"resumed_skip": True}

    meta_paths = sorted(parsed_dir.glob("meta-*.parquet"))
    if not meta_paths:
        raise FileNotFoundError(f"No meta-*.parquet shards found under {parsed_dir}")
    part_paths = sorted(parsed_dir.glob("part-*.parquet"))
    if not part_paths:
        raise FileNotFoundError(f"No part-*.parquet shards found under {parsed_dir}")

    prov_fields = _scan_part_schemas(part_paths)
    train_schema = pa.schema(
        [*STRUCTURE_SCHEMA, *prov_fields, pa.field("sampling_weight", pa.float32(), nullable=False)]
    )

    all_metas = _load_distill_metas(meta_paths)
    filter_drops: dict[str, int] = {}
    filtered_metas: list[dict[str, Any]] = []
    for meta in all_metas:
        reason = _quality_drop_reason(
            meta,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            min_mean_plddt=min_mean_plddt,
            min_plddt70_frac=min_plddt70_frac,
            min_chain_resolved_frac=min_chain_resolved_frac,
            min_long_range_contacts=min_long_range_contacts,
            min_interface_contacts=min_interface_contacts,
        )
        if reason is not None:
            filter_drops[reason] = filter_drops.get(reason, 0) + 1
        else:
            filtered_metas.append(meta)

    if not filtered_metas:
        raise ValueError(
            f"0 distillation candidates survived quality filtering "
            f"(input={len(all_metas)}, filter_drops={dict(sorted(filter_drops.items()))})"
        )

    resolved_extra_eval_dirs: list[Path] = [] if skip_eval_screen else list(extra_monomer_eval_dirs)
    casp_sibling_autodetected = False
    if not skip_eval_screen and eval_screen_db is not None:
        pl_screen_path = eval_screen_db / "prot_ligand_pairs.parquet"
        if (
            ccd_index_path is None
            and pl_screen_path.is_file()
            and pq.ParquetFile(pl_screen_path).metadata.num_rows > 0
        ):
            drug_cand_ids = [str(m["id"]) for m in filtered_metas if _has_qualifying_drug_ligand(m)]
            if drug_cand_ids:
                sample = drug_cand_ids[:5]
                raise ValueError(
                    f"ccd_index_path (--ccd-index) is required when screening candidates with "
                    f"qualifying drug ligands against non-empty {pl_screen_path} "
                    f"({len(drug_cand_ids)} candidates, e.g. {sample}); omitting it would "
                    f"silently bypass Morgan-fingerprint Tanimoto >= 0.85 screening."
                )

        casp_fasta = eval_screen_db / "casp15_16_40.fasta"
        sibling_casp = eval_screen_db.resolve().parent / "casp15_16"
        if (
            not casp_fasta.is_file()
            and sibling_casp.is_dir()
            and any(sibling_casp.glob("*.parquet"))
        ):
            sibling_resolved = sibling_casp.resolve()
            if not any(p.resolve() == sibling_resolved for p in resolved_extra_eval_dirs):
                resolved_extra_eval_dirs.append(sibling_casp)
                casp_sibling_autodetected = True

    with tempfile.TemporaryDirectory(prefix="fold_distill_build_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)

        excluded_ids: set[str] = set()
        if not skip_eval_screen and eval_screen_db is not None:
            filtered_meta_tmp = tmp_root / "filtered_meta.parquet"
            pq.write_table(
                pa.Table.from_pylist(filtered_metas, schema=DISTILL_META_SCHEMA),
                filtered_meta_tmp,
            )
            excluded_ids = screen_against_eval_db(
                [filtered_meta_tmp],
                eval_screen_db,
                tmp_root / "eval_screen",
                extra_monomer_eval_dirs=resolved_extra_eval_dirs,
                ccd_index_path=ccd_index_path,
                mmseqs=mmseqs,
                threads=threads,
            )

        kept_metas = [m for m in filtered_metas if str(m["id"]) not in excluded_ids]
        eval_screen_dropped = len(filtered_metas) - len(kept_metas)
        if not kept_metas:
            raise ValueError(
                f"0 distillation candidates survived eval screening "
                f"(post_filter={len(filtered_metas)}, eval_screen_dropped={eval_screen_dropped})"
            )

        prot_seqs: dict[str, str] = {}
        na_seqs: dict[str, str] = {}
        prot_entities: dict[str, str] = {}
        na_entities: dict[str, str] = {}
        ligand_entities: set[str] = set()

        for meta in kept_metas:
            for mt_raw, seq_raw, ek_raw in zip(
                meta["chain_mol_types"],
                meta["chain_sequences"],
                meta["chain_entity_keys"],
                strict=True,
            ):
                mt = int(mt_raw)
                seq = _clean_seq(str(seq_raw))
                ek = str(ek_raw)
                if mt == int(MolType.PROTEIN):
                    if seq:
                        prot_seqs[seq] = seq
                    prot_entities[ek] = seq
                elif mt in (int(MolType.DNA), int(MolType.RNA)):
                    if seq:
                        na_seqs[seq] = seq
                    na_entities[ek] = seq
                elif mt == int(MolType.LIGAND):
                    ligand_entities.add(ek)

        prot_clu = cluster_sequences(
            prot_seqs,
            tmp_root / "clu_prot",
            min_seq_id=cluster_protein_seq_id,
            dbtype=1,
            min_len_mmseqs=_MIN_LEN_CLUSTER,
            mmseqs=mmseqs,
            threads=threads,
        )
        na_clu = cluster_sequences(
            na_seqs,
            tmp_root / "clu_na",
            min_seq_id=cluster_na_seq_id,
            dbtype=2,
            min_len_mmseqs=_MIN_LEN_CLUSTER,
            mmseqs=mmseqs,
            threads=threads,
        )

        entity_clusters: dict[tuple[int, str], str] = {}
        for ek, seq in prot_entities.items():
            clu = prot_clu.get(seq, ek)
            entity_clusters[(int(MolType.PROTEIN), ek)] = f"p:{clu}"
        for ek, seq in na_entities.items():
            clu = na_clu.get(seq, ek)
            entity_clusters[(int(MolType.DNA), ek)] = f"n:{clu}"
            entity_clusters[(int(MolType.RNA), ek)] = f"n:{clu}"
        for ek in ligand_entities:
            entity_clusters[(int(MolType.LIGAND), ek)] = f"l:{ek}"

        weights = compute_af3_sampling_weights(kept_metas, entity_clusters)

    # Clear stale outputs only after filtering, screening, clustering, and weighting succeed.
    out_dir.mkdir(parents=True, exist_ok=True)
    success_path.unlink(missing_ok=True)
    summary_path.unlink(missing_ok=True)
    (out_dir / "manifest.parquet").unlink(missing_ok=True)
    _reset_dir(out_dir / "train")
    for stale in out_dir.glob(".tmp_buckets_*"):
        if stale.is_dir() and not stale.is_symlink():
            shutil.rmtree(stale)
        else:
            stale.unlink(missing_ok=True)

    train_dir = out_dir / "train"
    existing_part_names = {p.name for p in part_paths}
    needed_parts = {str(m["part_file"]) for m in kept_metas if m.get("part_file")}
    scan_paths = (
        [p for p in part_paths if p.name in needed_parts]
        if needed_parts and needed_parts <= existing_part_names
        else part_paths
    )

    matched_ids: set[str] = set()
    with tempfile.TemporaryDirectory(prefix=".tmp_buckets_", dir=out_dir) as bucket_root_str:
        bucket_dir = Path(bucket_root_str)
        writers: dict[int, pq.ParquetWriter] = {}
        try:
            for part_path in scan_paths:
                pf = pq.ParquetFile(part_path)
                for rg_idx in range(pf.num_row_groups):
                    rg_table = pf.read_row_group(rg_idx)
                    ids = rg_table.column("id").to_pylist()
                    bucket_indices: dict[int, list[int]] = {}
                    bucket_weights: dict[int, list[float]] = {}
                    for row_i, raw_id in enumerate(ids):
                        aid = str(raw_id)
                        weight = weights.get(aid)
                        if weight is None:
                            continue
                        if aid in matched_ids:
                            raise ValueError(f"Duplicate distillation entry id across parts: {aid}")
                        matched_ids.add(aid)
                        b = _bucket_for_id(aid, seed, n_buckets)
                        bucket_indices.setdefault(b, []).append(row_i)
                        bucket_weights.setdefault(b, []).append(float(weight))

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

        missing_ids = sorted(set(weights) - matched_ids)
        if missing_ids:
            sample = missing_ids[:10]
            raise ValueError(
                f"{len(missing_ids)} surviving distillation IDs missing from {parsed_dir}: {sample}"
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

    completed_utc = datetime.datetime.now(datetime.UTC).isoformat()
    summary: dict[str, Any] = {
        "completed_utc": completed_utc,
        "parsed_dir": str(parsed_dir),
        "eval_screen_db": (
            None if skip_eval_screen or eval_screen_db is None else str(eval_screen_db)
        ),
        "skip_eval_screen": skip_eval_screen,
        "extra_monomer_eval_dirs": [str(p) for p in resolved_extra_eval_dirs],
        "casp_sibling_autodetected": casp_sibling_autodetected,
        "filters": {
            "min_tokens": min_tokens,
            "max_tokens": max_tokens,
            "min_mean_plddt": min_mean_plddt,
            "min_plddt70_frac": min_plddt70_frac,
            "min_chain_resolved_frac": min_chain_resolved_frac,
            "min_long_range_contacts": min_long_range_contacts,
            "min_interface_contacts": min_interface_contacts,
        },
        "clustering": {
            "protein_seq_id": cluster_protein_seq_id,
            "na_seq_id": cluster_na_seq_id,
            "protein_clusters": len(set(prot_clu.values())),
            "na_clusters": len(set(na_clu.values())),
            "ligand_entities": len(ligand_entities),
        },
        "input_rows": len(all_metas),
        "filter_drops": dict(sorted(filter_drops.items())),
        "post_filter_rows": len(filtered_metas),
        "eval_screen_dropped": eval_screen_dropped,
        "train_rows": train_rows,
        "train_shards": train_shards,
        "seed": seed,
        "n_buckets": n_buckets,
        "train_row_group_size": train_row_group_size,
        "train_rows_per_shard": train_rows_per_shard,
    }
    _write_text_atomic(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    write_manifest(out_dir)
    verify_res = verify_dataset_dir(
        out_dir,
        max_train_rows_check=max_train_rows_check,
        crop_size=crop_size,
    )
    _write_text_atomic(success_path, completed_utc + "\n")
    return {**summary, "verify": verify_res}


def build_distill_dataset(
    parsed_dir: Path,
    out_dir: Path,
    *,
    eval_screen_db: Path | None = None,
    skip_eval_screen: bool = False,
    extra_monomer_eval_dirs: Sequence[Path] = (),
    ccd_index_path: Path | None = None,
    min_tokens: int = 200,
    max_tokens: int = 1024,
    min_mean_plddt: float = 0.70,
    min_plddt70_frac: float = 0.50,
    min_chain_resolved_frac: float = 0.70,
    min_long_range_contacts: int = 10,
    min_interface_contacts: int = 0,
    cluster_protein_seq_id: float = 0.40,
    cluster_na_seq_id: float = 0.80,
    mmseqs: str = "mmseqs",
    threads: int = 8,
    n_buckets: int = 256,
    train_row_group_size: int = 512,
    train_rows_per_shard: int = 8192,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    """Filter cached ``parse-distill`` shards, decontaminate, weight, and write verified shards.

    Applies AF2/OpenFold-style quality filters in deterministic order, screens surviving candidates
    against ``eval_screen_db`` (automatically including sibling ``<eval_screen_db>/../casp15_16``
    when ``casp15_16_40.fasta`` is absent, plus any ``extra_monomer_eval_dirs``), enforces the
    missing-``ccd_index_path`` guard when surviving candidates carry qualifying drug ligands and
    ``prot_ligand_pairs.parquet`` is non-empty, clusters entities via MMseqs2, computes AF3
    ``sampling_weight`` values, bucket-shuffles rows into ``out_dir/train/shard-*.parquet``, writes
    ``manifest.parquet`` and ``summary.json``, runs ``verify_dataset_dir(out_dir)``, and writes
    ``_SUCCESS``.
    """
    return _build_distill_dataset_impl(
        parsed_dir,
        out_dir,
        eval_screen_db=eval_screen_db,
        skip_eval_screen=skip_eval_screen,
        extra_monomer_eval_dirs=extra_monomer_eval_dirs,
        ccd_index_path=ccd_index_path,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        min_mean_plddt=min_mean_plddt,
        min_plddt70_frac=min_plddt70_frac,
        min_chain_resolved_frac=min_chain_resolved_frac,
        min_long_range_contacts=min_long_range_contacts,
        min_interface_contacts=min_interface_contacts,
        cluster_protein_seq_id=cluster_protein_seq_id,
        cluster_na_seq_id=cluster_na_seq_id,
        mmseqs=mmseqs,
        threads=threads,
        n_buckets=n_buckets,
        train_row_group_size=train_row_group_size,
        train_rows_per_shard=train_rows_per_shard,
        seed=seed,
        force=force,
    )


def curate_distill_dataset(
    inputs: Sequence[Path],
    *,
    work_dir: Path,
    out_dir: Path,
    source_name: str = "openproteinset",
    ccd_index_path: Path | None = None,
    plddt_scale: float = 100.0,
    workers: int = 1,
    rows_per_part: int = 2048,
    max_chains: int = 64,
    parse_max_tokens: int = 5120,
    eval_screen_db: Path | None = None,
    skip_eval_screen: bool = False,
    extra_monomer_eval_dirs: Sequence[Path] = (),
    min_tokens: int = 200,
    max_tokens: int = 1024,
    min_mean_plddt: float = 0.70,
    min_plddt70_frac: float = 0.50,
    min_chain_resolved_frac: float = 0.70,
    min_long_range_contacts: int = 10,
    min_interface_contacts: int = 0,
    cluster_protein_seq_id: float = 0.40,
    cluster_na_seq_id: float = 0.80,
    mmseqs: str = "mmseqs",
    threads: int = 8,
    n_buckets: int = 256,
    train_row_group_size: int = 512,
    train_rows_per_shard: int = 8192,
    seed: int = 42,
    max_train_rows_check: int = 128,
    crop_size: int = 64,
    force: bool = False,
) -> dict[str, Any]:
    """Run ``parse-distill -> build-distill -> verify`` while keeping cached ``work_dir/parsed``.

    Separates ``parse_max_tokens`` (forwarded to :func:`run_parse_distill` so cached parsed
    assemblies are not prematurely truncated) from ``max_tokens`` (forwarded to
    :func:`build_distill_dataset` as a fast re-filterable upper bound).
    """
    validate_plddt_scale(plddt_scale)
    _validate_build_distill_args(
        eval_screen_db=eval_screen_db,
        skip_eval_screen=skip_eval_screen,
        extra_monomer_eval_dirs=extra_monomer_eval_dirs,
        ccd_index_path=ccd_index_path,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        min_mean_plddt=min_mean_plddt,
        min_plddt70_frac=min_plddt70_frac,
        min_chain_resolved_frac=min_chain_resolved_frac,
        min_long_range_contacts=min_long_range_contacts,
        min_interface_contacts=min_interface_contacts,
        cluster_protein_seq_id=cluster_protein_seq_id,
        cluster_na_seq_id=cluster_na_seq_id,
        threads=threads,
        n_buckets=n_buckets,
        train_row_group_size=train_row_group_size,
        train_rows_per_shard=train_rows_per_shard,
        seed=seed,
    )

    parsed_dir = work_dir / "parsed"
    parse_res = run_parse_distill(
        inputs,
        parsed_dir,
        source_name=source_name,
        ccd_index_path=ccd_index_path,
        plddt_scale=plddt_scale,
        workers=workers,
        rows_per_part=rows_per_part,
        max_chains=max_chains,
        max_tokens=parse_max_tokens,
        force=force,
    )
    build_res = _build_distill_dataset_impl(
        parsed_dir,
        out_dir,
        eval_screen_db=eval_screen_db,
        skip_eval_screen=skip_eval_screen,
        extra_monomer_eval_dirs=extra_monomer_eval_dirs,
        ccd_index_path=ccd_index_path,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        min_mean_plddt=min_mean_plddt,
        min_plddt70_frac=min_plddt70_frac,
        min_chain_resolved_frac=min_chain_resolved_frac,
        min_long_range_contacts=min_long_range_contacts,
        min_interface_contacts=min_interface_contacts,
        cluster_protein_seq_id=cluster_protein_seq_id,
        cluster_na_seq_id=cluster_na_seq_id,
        mmseqs=mmseqs,
        threads=threads,
        n_buckets=n_buckets,
        train_row_group_size=train_row_group_size,
        train_rows_per_shard=train_rows_per_shard,
        seed=seed,
        force=force,
        max_train_rows_check=max_train_rows_check,
        crop_size=crop_size,
    )
    if build_res.get("resumed_skip") or "verify" not in build_res:
        verify_res = verify_dataset_dir(
            out_dir,
            max_train_rows_check=max_train_rows_check,
            crop_size=crop_size,
        )
    else:
        verify_res = build_res["verify"]
    return {"parse": parse_res, "build": build_res, "verify": verify_res}
