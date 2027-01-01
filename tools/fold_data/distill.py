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
import zipfile
import zlib
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import gemmi
import numpy as np
import pyarrow as pa
from tools.fold_data.ccd_index import load_ccd_index
from tools.fold_data.mmcif_parser import _build_assembly_from_block
from tools.fold_data.parse_stage import (
    PART_SCHEMA,
    _write_table_atomic,
    _write_text_atomic,
)
from tools.fold_data.schemas import AF3_CRYSTALLIZATION_AIDS, DISTILL_META_SCHEMA

from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.complex import complex_to_row

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from concurrent.futures import Future
    from pathlib import Path

    from tools.fold_data.schemas import CCDEntry

    from oplm.fold.data.complex import MolecularComplex

logger = logging.getLogger(__name__)

_SUPPORTED_FORMATS: frozenset[str] = frozenset({"pdb", "pdb.gz", "cif", "cif.gz"})
_VALID_PLDDT_SCALES: frozenset[float] = frozenset({1.0, 100.0})
_PLDDT70_THRESHOLD: np.float32 = np.float32(0.70)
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
            use_assembly_gen=False,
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
            payload = fh.read() if fh is not None else b""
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


def _flush_distill_part(
    out_dir: Path,
    chunk_index: int,
    seq: int,
    entries: Sequence[ParsedDistillEntry],
) -> tuple[str, str]:
    part_name = f"part-{chunk_index:05d}-{seq:05d}.parquet"
    meta_name = f"meta-{chunk_index:05d}-{seq:05d}.parquet"
    part_path = out_dir / part_name
    meta_path = out_dir / meta_name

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
    _write_table_atomic(part_table, part_path)
    _write_table_atomic(meta_table, meta_path)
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

    def record_result(result: ParsedDistillEntry | str) -> None:
        nonlocal n_parsed, seq
        if isinstance(result, str):
            skip_counts[result] = skip_counts.get(result, 0) + 1
            return
        buffer.append(result)
        n_parsed += 1
        if len(buffer) >= rows_per_part:
            part_name, meta_name = _flush_distill_part(out_dir, chunk_index, seq, buffer)
            parts.append(part_name)
            meta_parts.append(meta_name)
            buffer.clear()
            seq += 1

    pending: dict[Future[ParsedDistillEntry | str], Callable[[ParsedDistillEntry | str], None]] = {}
    max_inflight = 4 * workers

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
            pending_pdb: dict[str, ParsedDistillEntry | str] = {}

            with tarfile.open(arch_path, "r|gz") as tf:
                for member in tf:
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
                    if prev_rank is not None and (prev_rank >= _CIF_RANK_MIN or rank <= prev_rank):
                        continue

                    fh = tf.extractfile(member)
                    payload = fh.read() if fh is not None else b""
                    entry_id = derive_distill_entry_id(prefix, rel_no_ext)

                    if rank >= _CIF_RANK_MIN:
                        seen_rank[rel_no_ext] = _CIF_SETTLED
                        pending_pdb.pop(rel_no_ext, None)
                        submit_payload(payload, fmt, entry_id, record_result)
                    else:
                        seen_rank[rel_no_ext] = rank
                        pending_pdb.pop(rel_no_ext, None)

                        def _on_pdb_done(
                            res: ParsedDistillEntry | str,
                            _rel: str = rel_no_ext,
                            _rank: int = rank,
                        ) -> None:
                            if seen_rank.get(_rel) == _rank:
                                pending_pdb[_rel] = res

                        submit_payload(payload, fmt, entry_id, _on_pdb_done)

            drain()
            files_seen += len(seen_rank)
            for rel_key in sorted(pending_pdb):
                record_result(pending_pdb[rel_key])
            pending_pdb.clear()
            seen_rank.clear()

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

    if buffer:
        part_name, meta_name = _flush_distill_part(out_dir, chunk_index, seq, buffer)
        parts.append(part_name)
        meta_parts.append(meta_name)
        buffer.clear()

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
