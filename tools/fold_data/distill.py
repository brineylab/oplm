"""Unified ``.pdb``/``.cif`` predicted-structure parser for fold distillation curation."""

from __future__ import annotations

import gzip
import math
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import gemmi
import numpy as np
from tools.fold_data.mmcif_parser import _build_assembly_from_block
from tools.fold_data.schemas import AF3_CRYSTALLIZATION_AIDS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from tools.fold_data.schemas import CCDEntry

    from oplm.fold.data.ccd import ReferenceConformers
    from oplm.fold.data.complex import MolecularComplex

_SUPPORTED_FORMATS: frozenset[str] = frozenset({"pdb", "pdb.gz", "cif", "cif.gz"})
_VALID_PLDDT_SCALES: frozenset[float] = frozenset({1.0, 100.0})
_PLDDT70_THRESHOLD: np.float32 = np.float32(0.70)
_FALLBACK_CHAIN_CHARS: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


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
