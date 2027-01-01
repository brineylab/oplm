"""All-atom mmCIF biological assembly parser producing ``MolecularComplex`` and ``AssemblyMeta``."""

from __future__ import annotations

import datetime
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import gemmi
import numpy as np
from tools.fold_data.ccd_index import find_heavy_atom_automorphisms
from tools.fold_data.sabdab import SabdabRecord, extract_cdrh3_from_vh
from tools.fold_data.schemas import (
    AF3_CRYSTALLIZATION_AIDS,
    ALLOWED_EXPERIMENTAL_METHODS,
    COORD_METAL_ELEMENTS,
    COUNTERION_EXCLUDE_CCDS,
    AssemblyMeta,
    CCDEntry,
)

from oplm.fold.clash import ELEMENT_SYMBOLS
from oplm.fold.data.ccd import ReferenceConformers, ResidueTemplate
from oplm.fold.data.complex import ChainInfo, MolecularComplex
from oplm.fold.data.vocab import (
    DNA_RES_TYPES,
    PROTEIN_3TO1,
    PROTEIN_RES_TYPES,
    RNA_RES_TYPES,
    UNK_DNA_RES_TYPE,
    UNK_RES_TYPE,
    UNK_RNA_RES_TYPE,
    MolType,
    encode_atom_name,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from collections.abc import Set as AbstractSet
    from pathlib import Path

_MISSING_CIF: frozenset[str] = frozenset({"", "?", "."})
_WATER_CCDS: frozenset[str] = frozenset({"HOH", "DOD"})
_HYDROGEN_SYMBOLS: frozenset[str] = frozenset({"H", "D", "T"})
_STANDARD_PROTEIN_CCDS: frozenset[str] = frozenset(PROTEIN_RES_TYPES) - {"UNK"}
_STANDARD_RNA_CCDS: frozenset[str] = frozenset({"A", "G", "C", "U"})
_STANDARD_DNA_CCDS: frozenset[str] = frozenset({"DA", "DG", "DC", "DT"})
_UNKNOWN_POLY_CCDS: frozenset[str] = frozenset({"UNK", "UNK_RNA", "UNK_DNA"})

_MAX_STORED_SYMMETRIES = 256
_COORD_METAL_CUTOFF = 3.5
_CONTACT_CUTOFF = 5.0
_BOND_DIST_CUTOFF = 3.0
_CLASH_CUTOFF = 1.7
_CLASH_FRACTION_LIMIT = 0.30
_LONG_RANGE_MIN_SEQ_SEP = 24
_LONG_RANGE_CB_CUTOFF = 8.0
_MIN_POLYMER_RESOLVED_RESIDUES = 4
_FRAME_SIN_THRESHOLD = 1e-3
_DIST_CHUNK = 512
_DIST_CHUNK_B = 4096

_OPER_GROUP_RE = re.compile(r"\(([^)]+)\)")
_SYMBOL_TO_Z: dict[str, int] = {sym.upper(): z for z, sym in enumerate(ELEMENT_SYMBOLS) if z > 0}


@dataclass(frozen=True, slots=True)
class ParsedAssembly:
    """Parsed biological assembly and its curation metadata record."""

    complex: MolecularComplex
    meta: AssemblyMeta


@dataclass(slots=True)
class _ResolvedAtom:
    name: str
    element: int
    coords: tuple[float, float, float]
    occ: float
    resolved: bool
    altloc: str
    b_iso: float = 100.0


@dataclass(slots=True)
class _AsuResidue:
    comp_id: str
    label_asym_id: str
    auth_asym_id: str
    entity_id: str
    label_seq: int | None
    auth_seq: int
    ins_code: str
    atoms: dict[str, _ResolvedAtom]


@dataclass(slots=True)
class _AsuSubchain:
    label_asym_id: str
    auth_asym_id: str
    entity_id: str
    residues: list[_AsuResidue]


@dataclass(slots=True)
class _ExpandedSubchain:
    chain_id: str
    orig_label_asym_id: str
    orig_author_chain_id: str
    entity_id: str
    copy_key: tuple[int, int]
    residues: list[_AsuResidue]


@dataclass(slots=True)
class _RawConn:
    conn_type: str
    p1_asym: str
    p1_comp: str
    p1_label_seq: int | None
    p1_auth_seq: int | None
    p1_ins: str
    p1_atom: str
    p1_sym: str
    p2_asym: str
    p2_comp: str
    p2_label_seq: int | None
    p2_auth_seq: int | None
    p2_ins: str
    p2_atom: str
    p2_sym: str


@dataclass(slots=True)
class _Component:
    chain_id: str
    chain_idx: int
    res_index: int
    comp_id: str
    orig_label_asym_id: str
    copy_key: tuple[int, int]
    label_seq: int | None
    auth_seq: int
    ins_code: str
    mol_type: MolType
    is_atom_tokenized: bool
    is_unknown: bool
    is_saccharide: bool
    seq_char: str
    template: ResidueTemplate | None
    ccd_entry: CCDEntry | None
    obs_atoms: dict[str, _ResolvedAtom]
    atom_names: list[str] = field(default_factory=list)
    atom_elements: list[int] = field(default_factory=list)
    atom_charges: list[int] = field(default_factory=list)
    atom_coords: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    atom_resolved: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.bool_))
    atom_b_iso: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    atom_ref_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    internal_bonds: list[tuple[int, int, int]] = field(default_factory=list)
    dropped_raw: bool = False
    atom_name_to_local: dict[str, int] = field(default_factory=dict)

    @property
    def num_tokens(self) -> int:
        return len(self.atom_names) if self.is_atom_tokenized else 1

    @property
    def num_atoms(self) -> int:
        return len(self.atom_names)


@dataclass(slots=True)
class _ChainBuild:
    chain_id: str
    orig_label_asym_id: str
    orig_author_chain_id: str
    copy_key: tuple[int, int]
    mol_type: MolType
    entity_type: str
    sequence: str
    entity_key: str
    has_modres: bool
    components: list[_Component]
    resolved_coords: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    num_tokens: int = 0


def _clean_cif(raw: str | None) -> str:
    if not raw:
        return ""
    val = gemmi.cif.as_string(raw).strip()
    return "" if val in _MISSING_CIF else val


def _parse_int(raw: str | None) -> int | None:
    val = _clean_cif(raw)
    if not val:
        return None
    try:
        return int(val)
    except ValueError:
        return None


def _parse_float(raw: str | None) -> float | None:
    val = _clean_cif(raw)
    if not val:
        return None
    try:
        num = float(val)
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def _parse_release_date(block: gemmi.cif.Block) -> str | None:
    for tag in (
        "_pdbx_audit_revision_history.revision_date",
        "_pdbx_database_status.recvd_initial_deposition_date",
    ):
        dates: list[datetime.date] = []
        for raw in block.find_values(tag):
            val = _clean_cif(raw)
            if not val:
                continue
            try:
                dates.append(datetime.date.fromisoformat(val[:10]))
            except ValueError:
                continue
        if dates:
            return min(dates).isoformat()
    return None


def _parse_method_and_resolution(
    block: gemmi.cif.Block,
    max_resolution: float,
) -> tuple[str, float] | str:
    methods = [_clean_cif(v).upper() for v in block.find_values("_exptl.method")]
    methods = [m for m in methods if m]
    if not methods:
        return "method_unsupported"
    allowed = next((m for m in methods if m in ALLOWED_EXPERIMENTAL_METHODS), None)
    if allowed is None:
        if any("NMR" in m for m in methods):
            return "method_nmr"
        return "method_unsupported"

    tags = (
        ("_em_3d_reconstruction.resolution", "_refine.ls_d_res_high", "_reflns.d_resolution_high")
        if allowed == "ELECTRON MICROSCOPY"
        else (
            "_refine.ls_d_res_high",
            "_em_3d_reconstruction.resolution",
            "_reflns.d_resolution_high",
        )
    )
    resolution: float | None = None
    for tag in tags:
        for raw in block.find_values(tag):
            val = _parse_float(raw)
            if val is not None and val > 0.0:
                resolution = val
                break
        if resolution is not None:
            break
    if resolution is None:
        return "missing_resolution"
    if resolution > max_resolution:
        return "resolution_gt_max"
    return allowed, resolution


def _read_table_cols(block: gemmi.cif.Block, prefix: str, cols: Sequence[str]) -> list[list[str]]:
    raw_cols = [list(block.find_values(f"{prefix}.{col}")) for col in cols]
    if not raw_cols or not raw_cols[0]:
        return []
    n_rows = len(raw_cols[0])
    out: list[list[str]] = []
    for i in range(n_rows):
        out.append([_clean_cif(col[i]) if i < len(col) else "" for col in raw_cols])
    return out


def _parse_entity_maps(
    block: gemmi.cif.Block,
    st: gemmi.Structure,
) -> tuple[dict[str, str], dict[str, str], dict[str, list[tuple[int, str]]], dict[str, str]]:
    entity_types: dict[str, str] = {}
    for eid, etype in _read_table_cols(block, "_entity", ("id", "type")):
        if eid and etype:
            entity_types[eid] = etype.lower()
    for ent in st.entities:
        if ent.name not in entity_types:
            if ent.entity_type == gemmi.EntityType.Polymer:
                entity_types[ent.name] = "polymer"
            elif ent.entity_type == gemmi.EntityType.Branched:
                entity_types[ent.name] = "branched"
            elif ent.entity_type == gemmi.EntityType.NonPolymer:
                entity_types[ent.name] = "non-polymer"
            elif ent.entity_type == gemmi.EntityType.Water:
                entity_types[ent.name] = "water"

    poly_types: dict[str, str] = {}
    for eid, ptype in _read_table_cols(block, "_entity_poly", ("entity_id", "type")):
        if eid and ptype:
            poly_types[eid] = ptype.lower()
    for ent in st.entities:
        if ent.entity_type == gemmi.EntityType.Polymer and ent.name not in poly_types:
            if ent.polymer_type == gemmi.PolymerType.PeptideL:
                poly_types[ent.name] = "polypeptide(l)"
            elif ent.polymer_type == gemmi.PolymerType.PeptideD:
                poly_types[ent.name] = "polypeptide(d)"
            elif ent.polymer_type == gemmi.PolymerType.Rna:
                poly_types[ent.name] = "polyribonucleotide"
            elif ent.polymer_type == gemmi.PolymerType.Dna:
                poly_types[ent.name] = "polydeoxyribonucleotide"
            elif ent.polymer_type == gemmi.PolymerType.DnaRnaHybrid:
                poly_types[ent.name] = "polydeoxyribonucleotide/polyribonucleotide hybrid"

    poly_seq_map: dict[str, dict[int, str]] = {}
    for eid, num_s, mon_id in _read_table_cols(
        block, "_entity_poly_seq", ("entity_id", "num", "mon_id")
    ):
        num = _parse_int(num_s)
        if eid and num is not None and mon_id:
            poly_seq_map.setdefault(eid, {}).setdefault(num, mon_id.upper())
    poly_seq = {eid: sorted(seq.items()) for eid, seq in poly_seq_map.items()}

    asym_to_entity: dict[str, str] = {}
    for aid, eid in _read_table_cols(block, "_struct_asym", ("id", "entity_id")):
        if aid and eid:
            asym_to_entity[aid] = eid
    for ent in st.entities:
        for sid in ent.subchains:
            if sid and sid not in asym_to_entity:
                asym_to_entity[sid] = ent.name
    return entity_types, poly_types, poly_seq, asym_to_entity


def _parse_struct_conns(block: gemmi.cif.Block) -> list[_RawConn]:
    cols = (
        "conn_type_id",
        "ptnr1_label_asym_id",
        "ptnr1_label_comp_id",
        "ptnr1_label_seq_id",
        "ptnr1_auth_seq_id",
        "ptnr1_pdbx_PDB_ins_code",
        "ptnr1_label_atom_id",
        "ptnr1_symmetry",
        "ptnr2_label_asym_id",
        "ptnr2_label_comp_id",
        "ptnr2_label_seq_id",
        "ptnr2_auth_seq_id",
        "ptnr2_pdbx_PDB_ins_code",
        "ptnr2_label_atom_id",
        "ptnr2_symmetry",
    )
    out: list[_RawConn] = []
    for row in _read_table_cols(block, "_struct_conn", cols):
        conn_type = row[0].lower()
        if conn_type not in {"covale", "modres", "disulf"}:
            continue
        p1_asym, p1_atom = row[1], row[6].upper()
        p2_asym, p2_atom = row[8], row[13].upper()
        if not (p1_asym and p1_atom and p2_asym and p2_atom):
            continue
        out.append(
            _RawConn(
                conn_type=conn_type,
                p1_asym=p1_asym,
                p1_comp=row[2].upper(),
                p1_label_seq=_parse_int(row[3]),
                p1_auth_seq=_parse_int(row[4]),
                p1_ins=row[5],
                p1_atom=p1_atom,
                p1_sym=row[7] or "1_555",
                p2_asym=p2_asym,
                p2_comp=row[9].upper(),
                p2_label_seq=_parse_int(row[10]),
                p2_auth_seq=_parse_int(row[11]),
                p2_ins=row[12],
                p2_atom=p2_atom,
                p2_sym=row[14] or "1_555",
            )
        )
    return out


def _expand_oper_tokens(token: str) -> list[str]:
    ids: list[str] = []
    for part in token.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = _parse_int(lo_s), _parse_int(hi_s)
            if lo is not None and hi is not None and lo <= hi:
                ids.extend(str(i) for i in range(lo, hi + 1))
                continue
        ids.append(part)
    return ids


def _parse_generators_from_cif(
    block: gemmi.cif.Block,
    assembly_id: str,
) -> list[tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]]:
    op_cols = [
        "id",
        "matrix[1][1]",
        "matrix[1][2]",
        "matrix[1][3]",
        "vector[1]",
        "matrix[2][1]",
        "matrix[2][2]",
        "matrix[2][3]",
        "vector[2]",
        "matrix[3][1]",
        "matrix[3][2]",
        "matrix[3][3]",
        "vector[3]",
    ]
    ops: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for row in _read_table_cols(block, "_pdbx_struct_oper_list", op_cols):
        op_id = row[0]
        vals = [_parse_float(v) for v in row[1:]]
        if not op_id or any(v is None for v in vals):
            continue
        fvals = [float(v) for v in vals if v is not None]
        mat = np.array(
            [
                [fvals[0], fvals[1], fvals[2]],
                [fvals[4], fvals[5], fvals[6]],
                [fvals[8], fvals[9], fvals[10]],
            ],
            dtype=np.float64,
        )
        vec = np.array([fvals[3], fvals[7], fvals[11]], dtype=np.float64)
        ops[op_id] = (mat, vec)

    generators: list[tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]] = []
    for aid, expr, asym_csv in _read_table_cols(
        block, "_pdbx_struct_assembly_gen", ("assembly_id", "oper_expression", "asym_id_list")
    ):
        if aid != assembly_id or not expr or not asym_csv:
            continue
        groups = _OPER_GROUP_RE.findall(expr) or [expr]
        combos: list[tuple[np.ndarray, np.ndarray]] = [
            (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
        ]
        valid = True
        for group in groups:
            next_combos: list[tuple[np.ndarray, np.ndarray]] = []
            for op_id in _expand_oper_tokens(group):
                if op_id not in ops:
                    valid = False
                    break
                m2, v2 = ops[op_id]
                for m1, v1 in combos:
                    next_combos.append((m1 @ m2, m1 @ v2 + v1))
            if not valid:
                break
            combos = next_combos
        subchains = [s.strip() for s in asym_csv.split(",") if s.strip()]
        if valid and subchains and combos:
            generators.append((subchains, combos))
    return generators


def _select_assembly(
    block: gemmi.cif.Block,
    st: gemmi.Structure,
    asu_subchains: Mapping[str, _AsuSubchain],
) -> tuple[str, list[tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]]]:
    asu_ids = list(asu_subchains)
    rows = _read_table_cols(block, "_pdbx_struct_assembly", ("id", "details"))
    chosen_id: str | None = None
    for aid, details in rows:
        low = details.lower()
        if "author_defined_assembly" in low or "author_and_software_defined_assembly" in low:
            chosen_id = aid
            break
    if chosen_id is None:
        for aid, details in rows:
            if "software_defined_assembly" in details.lower():
                chosen_id = aid
                break

    if chosen_id is not None:
        for asm in st.assemblies:
            if asm.name == chosen_id and asm.generators:
                gens: list[tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]] = []
                for gen in asm.generators:
                    subchains = list(gen.subchains)
                    if not subchains and gen.chains:
                        chain_set = set(gen.chains)
                        subchains = [
                            sid
                            for sid, sub in asu_subchains.items()
                            if sub.auth_asym_id in chain_set
                        ]
                    transforms = [
                        (
                            np.asarray(op.transform.mat.tolist(), dtype=np.float64),
                            np.asarray(op.transform.vec.tolist(), dtype=np.float64),
                        )
                        for op in gen.operators
                    ]
                    if subchains and transforms:
                        gens.append((subchains, transforms))
                if gens:
                    return chosen_id, gens
        cif_gens = _parse_generators_from_cif(block, chosen_id)
        if cif_gens:
            return chosen_id, cif_gens

    return "0", [(asu_ids, [(np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))])]


def _resolve_residue_atoms(res: gemmi.Residue) -> dict[str, _ResolvedAtom]:
    chosen: dict[str, _ResolvedAtom] = {}
    best_key: dict[str, tuple[float, str]] = {}
    for atom in res:
        sym = atom.element.name.upper()
        atomic_num = int(atom.element.atomic_number)
        if sym in _HYDROGEN_SYMBOLS or atomic_num == 1 or atom.is_hydrogen():
            continue
        name = atom.name.strip().upper()
        if not name:
            continue
        alt = "" if atom.altloc in ("\x00", " ", ".") else str(atom.altloc).upper()
        x, y, z = float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)
        xyz_ok = math.isfinite(x) and math.isfinite(y) and math.isfinite(z)
        occ = float(atom.occ)
        occ_ok = math.isfinite(occ) and occ > 0.0
        resolved = occ_ok and xyz_ok
        eff_occ = occ if resolved else 0.0
        key = (-eff_occ, alt)
        if name not in best_key or key < best_key[name]:
            best_key[name] = key
            if atomic_num <= 0:
                atomic_num = _SYMBOL_TO_Z.get(sym, 0)
            chosen[name] = _ResolvedAtom(
                name=name,
                element=atomic_num,
                coords=(x, y, z) if resolved else (0.0, 0.0, 0.0),
                occ=occ if occ_ok else 0.0,
                resolved=resolved,
                altloc=alt,
                b_iso=float(atom.b_iso),
            )
    return chosen


def _extract_asu_subchains(
    model: gemmi.Model,
    asym_to_entity: Mapping[str, str],
) -> dict[str, _AsuSubchain]:
    subchains: dict[str, _AsuSubchain] = {}
    for chain in model:
        auth_asym = chain.name.strip()
        for res in chain:
            label_asym = (res.subchain or auth_asym).strip()
            entity_id = (res.entity_id or asym_to_entity.get(label_asym, "")).strip()
            atoms = _resolve_residue_atoms(res)
            label_seq = (
                int(res.label_seq) if res.label_seq is not None and res.label_seq > 0 else None
            )
            ins_code = str(res.seqid.icode).strip() if res.seqid.icode else ""
            asu_res = _AsuResidue(
                comp_id=res.name.strip().upper(),
                label_asym_id=label_asym,
                auth_asym_id=auth_asym,
                entity_id=entity_id,
                label_seq=label_seq,
                auth_seq=int(res.seqid.num) if res.seqid.num is not None else 0,
                ins_code=ins_code,
                atoms=atoms,
            )
            if label_asym not in subchains:
                subchains[label_asym] = _AsuSubchain(
                    label_asym_id=label_asym,
                    auth_asym_id=auth_asym,
                    entity_id=entity_id,
                    residues=[],
                )
            subchains[label_asym].residues.append(asu_res)
    return subchains


def _transform_residue(
    res: _AsuResidue,
    mat: np.ndarray,
    vec: np.ndarray,
) -> _AsuResidue:
    atoms: dict[str, _ResolvedAtom] = {}
    for name, atom in res.atoms.items():
        if atom.resolved:
            xyz = mat @ np.asarray(atom.coords, dtype=np.float64) + vec
            if np.isfinite(xyz).all():
                coords = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
                resolved = True
            else:
                coords = (0.0, 0.0, 0.0)
                resolved = False
        else:
            coords = (0.0, 0.0, 0.0)
            resolved = False
        atoms[name] = _ResolvedAtom(
            name=name,
            element=atom.element,
            coords=coords,
            occ=atom.occ,
            resolved=resolved,
            altloc=atom.altloc,
            b_iso=atom.b_iso,
        )
    return _AsuResidue(
        comp_id=res.comp_id,
        label_asym_id=res.label_asym_id,
        auth_asym_id=res.auth_asym_id,
        entity_id=res.entity_id,
        label_seq=res.label_seq,
        auth_seq=res.auth_seq,
        ins_code=res.ins_code,
        atoms=atoms,
    )


def _expand_assembly(
    asu_subchains: Mapping[str, _AsuSubchain],
    generators: Sequence[tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]],
) -> list[_ExpandedSubchain]:
    used_ids: set[str] = set(asu_subchains)
    copy_count: dict[str, int] = {}
    expanded: list[_ExpandedSubchain] = []
    for gen_idx, (subchain_ids, transforms) in enumerate(generators):
        for op_idx, (mat, vec) in enumerate(transforms):
            copy_key = (gen_idx, op_idx)
            for orig_id in subchain_ids:
                sub = asu_subchains.get(orig_id)
                if sub is None:
                    continue
                idx = copy_count.get(orig_id, 0)
                copy_count[orig_id] = idx + 1
                if idx == 0:
                    exp_id = orig_id
                else:
                    suffix = 2
                    while f"{orig_id}_{suffix}" in used_ids:
                        suffix += 1
                    exp_id = f"{orig_id}_{suffix}"
                    used_ids.add(exp_id)
                residues = [_transform_residue(r, mat, vec) for r in sub.residues]
                expanded.append(
                    _ExpandedSubchain(
                        chain_id=exp_id,
                        orig_label_asym_id=orig_id,
                        orig_author_chain_id=sub.auth_asym_id,
                        entity_id=sub.entity_id,
                        copy_key=copy_key,
                        residues=residues,
                    )
                )
    return expanded


def _polymer_mol_type(
    poly_type: str,
    res_codes: Sequence[str],
) -> MolType | None:
    if poly_type == "polypeptide(l)":
        return MolType.PROTEIN
    if poly_type == "polypeptide(d)":
        return None
    if poly_type == "polyribonucleotide":
        return MolType.RNA
    if poly_type == "polydeoxyribonucleotide":
        return MolType.DNA
    if poly_type == "polydeoxyribonucleotide/polyribonucleotide hybrid":
        n_rna = sum(1 for code in res_codes if code in _STANDARD_RNA_CCDS)
        n_dna = sum(1 for code in res_codes if code in _STANDARD_DNA_CCDS)
        return MolType.RNA if n_rna >= n_dna else MolType.DNA
    return None


def _residue_seq_char(
    comp_id: str,
    mol_type: MolType,
    ccd_entry: CCDEntry | None,
) -> str:
    parent = (ccd_entry.parent_comp_id or "").upper() if ccd_entry is not None else ""
    if mol_type == MolType.PROTEIN:
        if comp_id in _STANDARD_PROTEIN_CCDS:
            return PROTEIN_3TO1[comp_id]
        return PROTEIN_3TO1.get(parent, "X")
    if mol_type == MolType.RNA:
        if comp_id in _STANDARD_RNA_CCDS:
            return comp_id
        return parent if parent in _STANDARD_RNA_CCDS else "N"
    if comp_id in _STANDARD_DNA_CCDS:
        return comp_id[1]
    return parent[1] if parent in _STANDARD_DNA_CCDS else "N"


def _is_standard_code(comp_id: str, mol_type: MolType) -> bool:
    if mol_type == MolType.PROTEIN:
        return comp_id in _STANDARD_PROTEIN_CCDS
    if mol_type == MolType.RNA:
        return comp_id in _STANDARD_RNA_CCDS
    if mol_type == MolType.DNA:
        return comp_id in _STANDARD_DNA_CCDS
    return False


def _unk_template_code(mol_type: MolType) -> str:
    if mol_type == MolType.PROTEIN:
        return "UNK"
    if mol_type == MolType.RNA:
        return "UNK_RNA"
    return "UNK_DNA"


def _build_standard_component_arrays(comp: _Component) -> None:
    tmpl = comp.template
    assert tmpl is not None
    n = tmpl.num_atoms
    coords = np.zeros((n, 3), dtype=np.float32)
    resolved = np.zeros(n, dtype=np.bool_)
    b_iso = np.zeros(n, dtype=np.float32)
    name_to_local: dict[str, int] = {}
    for i, name in enumerate(tmpl.atoms):
        upper = name.upper()
        name_to_local[upper] = i
        obs = comp.obs_atoms.get(upper)
        if obs is not None and obs.resolved:
            coords[i] = obs.coords
            resolved[i] = True
            b_iso[i] = obs.b_iso
    comp.atom_names = list(tmpl.atoms)
    comp.atom_elements = list(tmpl.elements)
    comp.atom_charges = list(tmpl.charges)
    comp.atom_coords = coords
    comp.atom_resolved = resolved
    comp.atom_b_iso = b_iso
    comp.atom_ref_pos = tmpl.positions.numpy().astype(np.float32)
    comp.atom_name_to_local = name_to_local


def _build_initial_chains(
    expanded: Sequence[_ExpandedSubchain],
    entity_types: Mapping[str, str],
    poly_types: Mapping[str, str],
    poly_seq: Mapping[str, list[tuple[int, str]]],
    ccd_lookup: Mapping[str, CCDEntry],
    conformers: ReferenceConformers,
    crystallization_aids: AbstractSet[str],
) -> list[_ChainBuild]:
    chains: list[_ChainBuild] = []
    for sub in expanded:
        if not sub.residues:
            continue
        etype = entity_types.get(sub.entity_id, "")
        if etype == "water":
            continue
        if not etype:
            if sub.entity_id in poly_types or sub.entity_id in poly_seq:
                etype = "polymer"
            else:
                etype = "non-polymer"

        if etype == "polymer":
            seq_entries = poly_seq.get(sub.entity_id)
            if not seq_entries:
                seen_seq: dict[int, str] = {}
                for pos, res in enumerate(sub.residues, start=1):
                    key = res.label_seq if res.label_seq is not None else pos
                    seen_seq.setdefault(key, res.comp_id)
                seq_entries = sorted(seen_seq.items())
            mol_type = _polymer_mol_type(
                poly_types.get(sub.entity_id, ""),
                [mon for _, mon in seq_entries],
            )
            if mol_type is None:
                continue

            seq_dict = dict(seq_entries)
            obs_by_label_seq: dict[int, _AsuResidue] = {}
            obs_by_auth_seq: dict[int, _AsuResidue] = {}
            for res in sub.residues:
                if res.label_seq is not None:
                    prev = obs_by_label_seq.get(res.label_seq)
                    if prev is None or (
                        res.comp_id != prev.comp_id and res.comp_id == seq_dict.get(res.label_seq)
                    ):
                        obs_by_label_seq[res.label_seq] = res
                obs_by_auth_seq.setdefault(res.auth_seq, res)

            components: list[_Component] = []
            seq_chars: list[str] = []
            mods_sig: list[tuple[int, str]] = []
            n_resolved_res = 0
            n_unknown_res = 0
            has_modres = False
            for res_i, (seq_num, mon_id) in enumerate(seq_entries):
                obs_res = obs_by_label_seq.get(seq_num)
                if obs_res is None:
                    cand = obs_by_auth_seq.get(seq_num)
                    if cand is not None and cand.comp_id == mon_id and cand.label_seq is None:
                        obs_res = cand
                obs_atoms = obs_res.atoms if obs_res is not None else {}
                auth_seq = obs_res.auth_seq if obs_res is not None else seq_num
                ins_code = obs_res.ins_code if obs_res is not None else ""

                if _is_standard_code(mon_id, mol_type):
                    tmpl = conformers[mon_id]
                    ch = _residue_seq_char(mon_id, mol_type, None)
                    comp = _Component(
                        chain_id=sub.chain_id,
                        chain_idx=-1,
                        res_index=res_i,
                        comp_id=mon_id,
                        orig_label_asym_id=sub.orig_label_asym_id,
                        copy_key=sub.copy_key,
                        label_seq=seq_num,
                        auth_seq=auth_seq,
                        ins_code=ins_code,
                        mol_type=mol_type,
                        is_atom_tokenized=False,
                        is_unknown=False,
                        is_saccharide=False,
                        seq_char=ch,
                        template=tmpl,
                        ccd_entry=None,
                        obs_atoms=obs_atoms,
                    )
                    _build_standard_component_arrays(comp)
                else:
                    entry = ccd_lookup.get(mon_id)
                    if (
                        mon_id in _UNKNOWN_POLY_CCDS
                        or entry is None
                        or not entry.valid
                        or not entry.atom_names
                    ):
                        unk_code = _unk_template_code(mol_type)
                        tmpl = conformers[unk_code]
                        ch = _residue_seq_char(mon_id, mol_type, entry)
                        is_unk = mon_id in _UNKNOWN_POLY_CCDS or entry is None
                        if mon_id not in _UNKNOWN_POLY_CCDS:
                            has_modres = True
                            mods_sig.append((res_i, mon_id))
                        comp = _Component(
                            chain_id=sub.chain_id,
                            chain_idx=-1,
                            res_index=res_i,
                            comp_id=mon_id,
                            orig_label_asym_id=sub.orig_label_asym_id,
                            copy_key=sub.copy_key,
                            label_seq=seq_num,
                            auth_seq=auth_seq,
                            ins_code=ins_code,
                            mol_type=mol_type,
                            is_atom_tokenized=False,
                            is_unknown=is_unk,
                            is_saccharide=False,
                            seq_char=ch,
                            template=tmpl,
                            ccd_entry=None,
                            obs_atoms=obs_atoms,
                        )
                        _build_standard_component_arrays(comp)
                    else:
                        has_modres = True
                        mods_sig.append((res_i, mon_id))
                        ch = _residue_seq_char(mon_id, mol_type, entry)
                        comp = _Component(
                            chain_id=sub.chain_id,
                            chain_idx=-1,
                            res_index=res_i,
                            comp_id=mon_id,
                            orig_label_asym_id=sub.orig_label_asym_id,
                            copy_key=sub.copy_key,
                            label_seq=seq_num,
                            auth_seq=auth_seq,
                            ins_code=ins_code,
                            mol_type=mol_type,
                            is_atom_tokenized=True,
                            is_unknown=False,
                            is_saccharide=entry.is_saccharide,
                            seq_char=ch,
                            template=None,
                            ccd_entry=entry,
                            obs_atoms=obs_atoms,
                        )
                if comp.is_unknown:
                    n_unknown_res += 1
                if comp.is_atom_tokenized:
                    ccd_entry = comp.ccd_entry
                    assert ccd_entry is not None
                    if any(
                        (a := comp.obs_atoms.get(name.upper())) is not None and a.resolved
                        for name in ccd_entry.atom_names
                    ):
                        n_resolved_res += 1
                elif bool(np.any(comp.atom_resolved)):
                    n_resolved_res += 1
                seq_chars.append(comp.seq_char)
                components.append(comp)

            if (
                not components
                or n_resolved_res < _MIN_POLYMER_RESOLVED_RESIDUES
                or n_unknown_res == len(components)
            ):
                continue
            seq_str = "".join(seq_chars)
            mods_str = ",".join(f"{p}:{c}" for p, c in mods_sig)
            chains.append(
                _ChainBuild(
                    chain_id=sub.chain_id,
                    orig_label_asym_id=sub.orig_label_asym_id,
                    orig_author_chain_id=sub.orig_author_chain_id,
                    copy_key=sub.copy_key,
                    mol_type=mol_type,
                    entity_type=etype,
                    sequence=seq_str,
                    entity_key=f"{int(mol_type)}:{seq_str}:{mods_str}",
                    has_modres=has_modres,
                    components=components,
                )
            )
            continue

        # Non-polymer or branched entity
        components = []
        for res_i, res in enumerate(sub.residues):
            code = res.comp_id
            if (
                code in _WATER_CCDS
                or code in crystallization_aids
                or code in COUNTERION_EXCLUDE_CCDS
            ):
                continue
            entry = ccd_lookup.get(code)
            if entry is None or not entry.valid or not entry.atom_names:
                continue
            n_res_heavy = sum(
                1
                for name in entry.atom_names
                if (a := res.atoms.get(name.upper())) is not None and a.resolved
            )
            if n_res_heavy == 0:
                continue
            components.append(
                _Component(
                    chain_id=sub.chain_id,
                    chain_idx=-1,
                    res_index=res_i,
                    comp_id=code,
                    orig_label_asym_id=sub.orig_label_asym_id,
                    copy_key=sub.copy_key,
                    label_seq=res.label_seq,
                    auth_seq=res.auth_seq,
                    ins_code=res.ins_code,
                    mol_type=MolType.LIGAND,
                    is_atom_tokenized=True,
                    is_unknown=False,
                    is_saccharide=entry.is_saccharide or etype == "branched",
                    seq_char="",
                    template=None,
                    ccd_entry=entry,
                    obs_atoms=res.atoms,
                )
            )
        if not components:
            continue
        entity_key = f"ligand:{','.join(c.comp_id for c in components)}"
        chains.append(
            _ChainBuild(
                chain_id=sub.chain_id,
                orig_label_asym_id=sub.orig_label_asym_id,
                orig_author_chain_id=sub.orig_author_chain_id,
                copy_key=sub.copy_key,
                mol_type=MolType.LIGAND,
                entity_type=etype,
                sequence="",
                entity_key=entity_key,
                has_modres=False,
                components=components,
            )
        )
    return chains


def _is_coord_metal_chain(ch: _ChainBuild) -> bool:
    if ch.mol_type != MolType.LIGAND or len(ch.components) != 1:
        return False
    entry = ch.components[0].ccd_entry
    if entry is None or len(entry.atom_names) != 1:
        return False
    z = entry.atom_elements[0]
    sym = ELEMENT_SYMBOLS[z].upper() if 0 < z < len(ELEMENT_SYMBOLS) else ""
    return sym in COORD_METAL_ELEMENTS


def _raw_resolved_coords_for_comp(comp: _Component) -> np.ndarray:
    if not comp.is_atom_tokenized:
        return comp.atom_coords[comp.atom_resolved]
    assert comp.ccd_entry is not None
    pts = [
        atom.coords
        for name in comp.ccd_entry.atom_names
        if (atom := comp.obs_atoms.get(name.upper())) is not None and atom.resolved
    ]
    return np.asarray(pts, dtype=np.float32) if pts else np.zeros((0, 3), dtype=np.float32)


def _chain_aabb(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if pts.shape[0] == 0:
        return None
    pts64 = pts.astype(np.float64, copy=False)
    return np.min(pts64, axis=0), np.max(pts64, axis=0)


def _aabbs_overlap(
    box_a: tuple[np.ndarray, np.ndarray] | None,
    box_b: tuple[np.ndarray, np.ndarray] | None,
    cutoff: float,
) -> bool:
    if box_a is None or box_b is None:
        return False
    min_a, max_a = box_a
    min_b, max_b = box_b
    return not bool((min_a - cutoff > max_b).any() or (min_b - cutoff > max_a).any())


def _min_dist_to_target(pts_a: np.ndarray, pts_b: np.ndarray) -> np.ndarray:
    """For each point in ``pts_a``, return its minimum Euclidean distance to ``pts_b``."""
    out = np.full(pts_a.shape[0], np.inf, dtype=np.float64)
    if pts_a.shape[0] == 0 or pts_b.shape[0] == 0:
        return out
    a64 = pts_a.astype(np.float64, copy=False)
    b64 = pts_b.astype(np.float64, copy=False)
    for start_a in range(0, a64.shape[0], _DIST_CHUNK):
        chunk_a = a64[start_a : start_a + _DIST_CHUNK]
        min_d2 = np.full(chunk_a.shape[0], np.inf, dtype=np.float64)
        for start_b in range(0, b64.shape[0], _DIST_CHUNK_B):
            chunk_b = b64[start_b : start_b + _DIST_CHUNK_B]
            diff = chunk_a[:, None, :] - chunk_b[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1)
            np.minimum(min_d2, np.min(dist2, axis=1), out=min_d2)
        out[start_a : start_a + _DIST_CHUNK] = np.sqrt(min_d2)
    return out


def _pair_distance_stats(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    cutoff: float,
) -> tuple[int, float]:
    """Return ``(count_lt_cutoff, min_dist)`` between two ``(N, 3)`` arrays."""
    if pts_a.shape[0] == 0 or pts_b.shape[0] == 0:
        return 0, float("inf")
    cutoff2 = cutoff * cutoff
    count = 0
    min_d2 = float("inf")
    a64 = pts_a.astype(np.float64, copy=False)
    b64 = pts_b.astype(np.float64, copy=False)
    for start_a in range(0, a64.shape[0], _DIST_CHUNK):
        chunk_a = a64[start_a : start_a + _DIST_CHUNK]
        for start_b in range(0, b64.shape[0], _DIST_CHUNK_B):
            chunk_b = b64[start_b : start_b + _DIST_CHUNK_B]
            diff = chunk_a[:, None, :] - chunk_b[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1)
            count += int(np.sum(dist2 < cutoff2))
            chunk_min = float(np.min(dist2))
            if chunk_min < min_d2:
                min_d2 = chunk_min
    return count, math.sqrt(min_d2) if math.isfinite(min_d2) else float("inf")


def _filter_uncoordinated_metals(chains: list[_ChainBuild]) -> list[_ChainBuild]:
    non_metal_entries: list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]] = []
    for ch in chains:
        if _is_coord_metal_chain(ch):
            continue
        chunks = [_raw_resolved_coords_for_comp(comp) for comp in ch.components]
        non_empty = [c for c in chunks if c.shape[0] > 0]
        if non_empty:
            pts = np.concatenate(non_empty, axis=0)
            box = _chain_aabb(pts)
            if box is not None:
                non_metal_entries.append((pts, box))
    if not non_metal_entries:
        return [ch for ch in chains if not _is_coord_metal_chain(ch)]
    kept: list[_ChainBuild] = []
    for ch in chains:
        if not _is_coord_metal_chain(ch):
            kept.append(ch)
            continue
        pts = _raw_resolved_coords_for_comp(ch.components[0])
        metal_box = _chain_aabb(pts)
        if metal_box is None:
            continue
        coordinated = False
        for anchor_pts, anchor_box in non_metal_entries:
            if not _aabbs_overlap(metal_box, anchor_box, _COORD_METAL_CUTOFF):
                continue
            if float(np.min(_min_dist_to_target(pts, anchor_pts))) < _COORD_METAL_CUTOFF:
                coordinated = True
                break
        if coordinated:
            kept.append(ch)
    return kept


def _build_comp_lookup(
    chains: Sequence[_ChainBuild],
) -> tuple[
    dict[tuple[str, int], list[_Component]],
    dict[tuple[str, int, str], list[_Component]],
    dict[tuple[str, str], list[_Component]],
]:
    by_label: dict[tuple[str, int], list[_Component]] = {}
    by_auth: dict[tuple[str, int, str], list[_Component]] = {}
    by_comp: dict[tuple[str, str], list[_Component]] = {}
    for ch in chains:
        for comp in ch.components:
            if comp.label_seq is not None:
                by_label.setdefault((comp.orig_label_asym_id, comp.label_seq), []).append(comp)
            by_auth.setdefault((comp.orig_label_asym_id, comp.auth_seq, comp.ins_code), []).append(
                comp
            )
            by_comp.setdefault((comp.orig_label_asym_id, comp.comp_id), []).append(comp)
    return by_label, by_auth, by_comp


def _lookup_conn_components(
    asym: str,
    comp_id: str,
    label_seq: int | None,
    auth_seq: int | None,
    ins_code: str,
    by_label: Mapping[tuple[str, int], list[_Component]],
    by_auth: Mapping[tuple[str, int, str], list[_Component]],
    by_comp: Mapping[tuple[str, str], list[_Component]],
) -> list[_Component]:
    if label_seq is not None:
        return by_label.get((asym, label_seq), [])
    if auth_seq is not None:
        return by_auth.get((asym, auth_seq, ins_code), [])
    if comp_id:
        return by_comp.get((asym, comp_id), [])
    return []


def _comp_has_atom(comp: _Component, atom_name: str) -> bool:
    if comp.is_atom_tokenized:
        assert comp.ccd_entry is not None
        return any(n.upper() == atom_name for n in comp.ccd_entry.atom_names)
    assert comp.template is not None
    return any(n.upper() == atom_name for n in comp.template.atoms)


def _comp_atom_obs(comp: _Component, atom_name: str) -> _ResolvedAtom | None:
    if not _comp_has_atom(comp, atom_name):
        return None
    return comp.obs_atoms.get(atom_name)


def _is_standard_backbone_link(
    comp_a: _Component,
    atom_a: str,
    comp_b: _Component,
    atom_b: str,
) -> bool:
    if (
        comp_a.chain_id != comp_b.chain_id
        or comp_a.is_atom_tokenized
        or comp_b.is_atom_tokenized
        or abs(comp_a.res_index - comp_b.res_index) != 1
    ):
        return False
    pair = {atom_a, atom_b}
    if comp_a.mol_type == MolType.PROTEIN:
        return pair == {"C", "N"}
    if comp_a.mol_type in {MolType.RNA, MolType.DNA}:
        return pair == {"O3'", "P"}
    return False


def _resolve_struct_conns(
    chains: Sequence[_ChainBuild],
    raw_conns: Sequence[_RawConn],
) -> list[tuple[str, _Component, str, _Component, str]]:
    """Resolve ``_struct_conn`` rows onto surviving expanded components."""
    by_label, by_auth, by_comp = _build_comp_lookup(chains)
    resolved_links: list[tuple[str, _Component, str, _Component, str]] = []
    seen: set[tuple[str, str, int, str, str, int, str]] = set()
    for conn in raw_conns:
        cands_a = _lookup_conn_components(
            conn.p1_asym,
            conn.p1_comp,
            conn.p1_label_seq,
            conn.p1_auth_seq,
            conn.p1_ins,
            by_label,
            by_auth,
            by_comp,
        )
        cands_b = _lookup_conn_components(
            conn.p2_asym,
            conn.p2_comp,
            conn.p2_label_seq,
            conn.p2_auth_seq,
            conn.p2_ins,
            by_label,
            by_auth,
            by_comp,
        )
        if not cands_a or not cands_b:
            continue

        same_sym = conn.p1_sym == conn.p2_sym
        same_gen_exists = any(a.copy_key[0] == b.copy_key[0] for a in cands_a for b in cands_b)
        for comp_a in cands_a:
            for comp_b in cands_b:
                if comp_a is comp_b and conn.p1_atom == conn.p2_atom:
                    continue
                intra_copy = same_sym and same_gen_exists and comp_a.copy_key == comp_b.copy_key
                if same_sym and same_gen_exists and not intra_copy:
                    continue
                if conn.conn_type in {"covale", "modres"} and _is_standard_backbone_link(
                    comp_a, conn.p1_atom, comp_b, conn.p2_atom
                ):
                    continue
                if not _comp_has_atom(comp_a, conn.p1_atom) or not _comp_has_atom(
                    comp_b, conn.p2_atom
                ):
                    continue
                atom_a = comp_a.obs_atoms.get(conn.p1_atom)
                atom_b = comp_b.obs_atoms.get(conn.p2_atom)
                both_resolved = (
                    atom_a is not None
                    and atom_b is not None
                    and atom_a.resolved
                    and atom_b.resolved
                )
                if both_resolved:
                    assert atom_a is not None and atom_b is not None
                    if math.dist(atom_a.coords, atom_b.coords) >= _BOND_DIST_CUTOFF:
                        continue
                elif not intra_copy:
                    continue
                left = (comp_a.chain_id, comp_a.res_index, conn.p1_atom)
                right = (comp_b.chain_id, comp_b.res_index, conn.p2_atom)
                key = (
                    (conn.conn_type, *left, *right)
                    if left <= right
                    else (conn.conn_type, *right, *left)
                )
                if key in seen:
                    continue
                seen.add(key)
                resolved_links.append((conn.conn_type, comp_a, conn.p1_atom, comp_b, conn.p2_atom))
    return resolved_links


def _refresh_chain_coords(chains: Sequence[_ChainBuild]) -> None:
    for ch in chains:
        chunks = [_raw_resolved_coords_for_comp(c) for c in ch.components]
        non_empty = [c for c in chunks if c.shape[0] > 0]
        ch.resolved_coords = (
            np.concatenate(non_empty, axis=0) if non_empty else np.zeros((0, 3), dtype=np.float32)
        )


def _has_clash_artifact(
    chains: Sequence[_ChainBuild],
    covalent_chain_pairs: AbstractSet[tuple[str, str]],
) -> bool:
    aabbs = [_chain_aabb(ch.resolved_coords) for ch in chains]
    for i in range(len(chains)):
        ch_a = chains[i]
        pts_a = ch_a.resolved_coords
        box_a = aabbs[i]
        if box_a is None:
            continue
        for j in range(i + 1, len(chains)):
            ch_b = chains[j]
            pts_b = ch_b.resolved_coords
            box_b = aabbs[j]
            if box_b is None or not _aabbs_overlap(box_a, box_b, _CLASH_CUTOFF):
                continue
            pair = (
                (ch_a.chain_id, ch_b.chain_id)
                if ch_a.chain_id < ch_b.chain_id
                else (ch_b.chain_id, ch_a.chain_id)
            )
            if pair in covalent_chain_pairs:
                continue
            if pts_a.shape[0] <= pts_b.shape[0]:
                min_d = _min_dist_to_target(pts_a, pts_b)
                if float(np.sum(min_d < _CLASH_CUTOFF)) / pts_a.shape[0] > _CLASH_FRACTION_LIMIT:
                    return True
            else:
                min_d = _min_dist_to_target(pts_b, pts_a)
                if float(np.sum(min_d < _CLASH_CUTOFF)) / pts_b.shape[0] > _CLASH_FRACTION_LIMIT:
                    return True
    return False


def _estimate_chain_tokens(
    chains: Sequence[_ChainBuild],
    bonded_names_by_comp: Mapping[tuple[str, int], AbstractSet[str]],
) -> None:
    for ch in chains:
        poly_len = len(ch.components)
        total = 0
        for comp in ch.components:
            if not comp.is_atom_tokenized:
                total += 1
                continue
            assert comp.ccd_entry is not None
            bonded = bonded_names_by_comp.get((comp.chain_id, comp.res_index), frozenset())
            kept = _select_kept_raw_atoms(comp, bonded, poly_len)
            total += len(kept)
        ch.num_tokens = total


def _select_kept_raw_atoms(
    comp: _Component,
    bonded_atom_names: AbstractSet[str],
    poly_len: int,
) -> list[int]:
    entry = comp.ccd_entry
    assert entry is not None
    is_poly = comp.mol_type != MolType.LIGAND
    has_cov = bool(bonded_atom_names)
    kept: list[int] = []
    for raw_i, (name, is_leaving) in enumerate(
        zip(entry.atom_names, entry.leaving_flags, strict=True)
    ):
        upper = name.upper()
        if is_leaving and upper not in comp.obs_atoms:
            if is_poly:
                if (upper == "OXT" and comp.res_index < poly_len - 1) or (
                    upper != "OXT" and has_cov
                ):
                    continue
            elif has_cov:
                continue
        kept.append(raw_i)
    return kept if kept else list(range(len(entry.atom_names)))


def _collect_bonded_atom_names(
    chains: Sequence[_ChainBuild],
    links: Sequence[tuple[str, _Component, str, _Component, str]],
) -> dict[tuple[str, int], set[str]]:
    bonded: dict[tuple[str, int], set[str]] = {}
    for ch in chains:
        if ch.mol_type == MolType.LIGAND:
            continue
        link_atoms = ("C", "N") if ch.mol_type == MolType.PROTEIN else ("O3'", "P")
        for i in range(1, len(ch.components)):
            prev_c, curr_c = ch.components[i - 1], ch.components[i]
            if not (prev_c.is_atom_tokenized or curr_c.is_atom_tokenized):
                continue
            a_prev = _comp_atom_obs(prev_c, link_atoms[0])
            a_curr = _comp_atom_obs(curr_c, link_atoms[1])
            if (
                a_prev is not None
                and a_curr is not None
                and a_prev.resolved
                and a_curr.resolved
                and math.dist(a_prev.coords, a_curr.coords) >= _BOND_DIST_CUTOFF
            ):
                continue
            bonded.setdefault((prev_c.chain_id, prev_c.res_index), set()).add(link_atoms[0])
            bonded.setdefault((curr_c.chain_id, curr_c.res_index), set()).add(link_atoms[1])

    for _, comp_a, atom_a, comp_b, atom_b in links:
        bonded.setdefault((comp_a.chain_id, comp_a.res_index), set()).add(atom_a)
        bonded.setdefault((comp_b.chain_id, comp_b.res_index), set()).add(atom_b)
    return bonded


def _cap_giant_assembly(
    chains: list[_ChainBuild],
    links: Sequence[tuple[str, _Component, str, _Component, str]],
    max_chains: int,
    max_tokens: int,
) -> list[_ChainBuild]:
    if len(chains) <= max_chains and sum(ch.num_tokens for ch in chains) <= max_tokens:
        return chains

    chain_by_id = {ch.chain_id: i for i, ch in enumerate(chains)}
    cov_ligand_adj: dict[int, set[int]] = {i: set() for i in range(len(chains))}
    ligand_host_polys: dict[int, set[int]] = {i: set() for i in range(len(chains))}
    for conn_type, comp_a, _, comp_b, _ in links:
        if conn_type not in {"covale", "modres"}:
            continue
        ia, ib = chain_by_id[comp_a.chain_id], chain_by_id[comp_b.chain_id]
        if ia == ib:
            continue
        a_lig = chains[ia].mol_type == MolType.LIGAND
        b_lig = chains[ib].mol_type == MolType.LIGAND
        if a_lig and b_lig:
            cov_ligand_adj[ia].add(ib)
            cov_ligand_adj[ib].add(ia)
        elif not a_lig and b_lig:
            cov_ligand_adj[ia].add(ib)
            ligand_host_polys[ib].add(ia)
        elif a_lig and not b_lig:
            cov_ligand_adj[ib].add(ia)
            ligand_host_polys[ia].add(ib)

    def ligand_bundle(idx: int) -> set[int]:
        bundle = {idx}
        stack = [idx]
        while stack:
            cur = stack.pop()
            for nbr in cov_ligand_adj[cur]:
                if nbr not in bundle:
                    bundle.add(nbr)
                    stack.append(nbr)
        return bundle

    n = len(chains)
    aabbs = [_chain_aabb(ch.resolved_coords) for ch in chains]
    contacts = np.zeros((n, n), dtype=np.int32)
    min_dists = np.full((n, n), np.inf, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            if not _aabbs_overlap(aabbs[i], aabbs[j], _CONTACT_CUTOFF):
                continue
            cnt, md = _pair_distance_stats(
                chains[i].resolved_coords, chains[j].resolved_coords, _CONTACT_CUTOFF
            )
            contacts[i, j] = cnt
            contacts[j, i] = cnt
            min_dists[i, j] = md
            min_dists[j, i] = md

    poly_indices = [i for i, ch in enumerate(chains) if ch.mol_type != MolType.LIGAND]
    seed_pool = poly_indices if poly_indices else list(range(n))
    seed_order = sorted(
        seed_pool,
        key=lambda i: (-int(np.sum(contacts[i])), chains[i].chain_id),
    )

    selected: set[int] = set()
    used_tokens = 0
    for seed in seed_order:
        bundle = ligand_bundle(seed)
        b_toks = sum(chains[i].num_tokens for i in bundle)
        if len(bundle) <= max_chains and b_toks <= max_tokens:
            selected = set(bundle)
            used_tokens = b_toks
            break
    if not selected:
        for seed in seed_order:
            if max_chains >= 1 and chains[seed].num_tokens <= max_tokens:
                selected = {seed}
                used_tokens = chains[seed].num_tokens
                break
    if not selected:
        return []

    def candidate_bundle(idx: int) -> set[int]:
        bundle = ligand_bundle(idx)
        if chains[idx].mol_type != MolType.LIGAND:
            return bundle
        hosts = [h for lig in bundle for h in ligand_host_polys[lig] if h not in selected]
        for host in hosts:
            bundle.update(ligand_bundle(host))
        return bundle

    while len(selected) < max_chains:
        candidates: list[tuple[float, int, str, int]] = []
        for idx in range(n):
            if idx in selected:
                continue
            c_to_sel = sum(int(contacts[idx, s]) for s in selected)
            if c_to_sel <= 0:
                continue
            md = min(float(min_dists[idx, s]) for s in selected)
            candidates.append((md, -c_to_sel, chains[idx].chain_id, idx))
        if not candidates:
            break
        candidates.sort()
        added = False
        for _, _, _, cand in candidates:
            new_members = candidate_bundle(cand) - selected
            add_toks = sum(chains[i].num_tokens for i in new_members)
            if (
                len(selected) + len(new_members) <= max_chains
                and used_tokens + add_toks <= max_tokens
            ):
                selected.update(new_members)
                used_tokens += add_toks
                added = True
                break
        if not added:
            break

    return [ch for i, ch in enumerate(chains) if i in selected]


def _finalize_atom_tokenized_component(
    comp: _Component,
    bonded_atom_names: AbstractSet[str],
    poly_len: int,
) -> tuple[bool, list[int]]:
    """Drop leaving atoms, populate arrays, and report whether symmetry must be recomputed."""
    entry = comp.ccd_entry
    assert entry is not None
    kept_raw = _select_kept_raw_atoms(comp, bonded_atom_names, poly_len)
    dropped = len(kept_raw) != len(entry.atom_names)
    raw_to_local = {raw_i: local_i for local_i, raw_i in enumerate(kept_raw)}

    raw_ref = np.asarray(entry.ref_pos, dtype=np.float32).reshape(len(entry.atom_names), 3)
    ref_kept = raw_ref[kept_raw]
    ref_kept = (ref_kept - ref_kept.mean(axis=0, keepdims=True)).astype(np.float32)

    names: list[str] = []
    elements: list[int] = []
    charges: list[int] = []
    coords = np.zeros((len(kept_raw), 3), dtype=np.float32)
    resolved = np.zeros(len(kept_raw), dtype=np.bool_)
    b_iso = np.zeros(len(kept_raw), dtype=np.float32)
    name_to_local: dict[str, int] = {}
    for local_i, raw_i in enumerate(kept_raw):
        name = entry.atom_names[raw_i]
        upper = name.upper()
        names.append(name)
        elements.append(int(entry.atom_elements[raw_i]))
        charges.append(int(entry.atom_charges[raw_i]))
        name_to_local[upper] = local_i
        obs = comp.obs_atoms.get(upper)
        if obs is not None and obs.resolved:
            coords[local_i] = obs.coords
            resolved[local_i] = True
            b_iso[local_i] = obs.b_iso

    bonds: list[tuple[int, int, int]] = []
    for u_raw, v_raw, order in zip(
        entry.bonds_src, entry.bonds_dst, entry.bonds_order, strict=True
    ):
        u = raw_to_local.get(u_raw)
        v = raw_to_local.get(v_raw)
        if u is not None and v is not None and u != v:
            bonds.append((min(u, v), max(u, v), int(order)))
    bonds.sort()

    comp.atom_names = names
    comp.atom_elements = elements
    comp.atom_charges = charges
    comp.atom_coords = coords
    comp.atom_resolved = resolved
    comp.atom_b_iso = b_iso
    comp.atom_ref_pos = ref_kept
    comp.internal_bonds = bonds
    comp.dropped_raw = dropped
    comp.atom_name_to_local = name_to_local

    bonded_local = sorted(name_to_local[n] for n in bonded_atom_names if n in name_to_local)
    return dropped or bool(bonded_local), bonded_local


def _atom_tokenized_frame(
    center_local: int,
    adj: Sequence[list[int]],
    coords: np.ndarray,
    resolved: np.ndarray,
    atom_offset: int,
) -> tuple[tuple[int, int, int], bool]:
    if not bool(resolved[center_local]):
        return (0, 0, 0), False
    nbrs = [nbr for nbr in adj[center_local] if bool(resolved[nbr])]
    if len(nbrs) < 2:
        return (0, 0, 0), False
    b_xyz = coords[center_local].astype(np.float64)
    best_sin = -1.0
    best_pair: tuple[int, int] | None = None
    for i in range(len(nbrs)):
        a = nbrs[i]
        u = coords[a].astype(np.float64) - b_xyz
        nu = float(np.linalg.norm(u))
        if nu < 1e-6:
            continue
        for j in range(i + 1, len(nbrs)):
            c = nbrs[j]
            v = coords[c].astype(np.float64) - b_xyz
            nv = float(np.linalg.norm(v))
            if nv < 1e-6:
                continue
            sin_theta = float(np.linalg.norm(np.cross(u, v))) / (nu * nv)
            if sin_theta > best_sin:
                best_sin = sin_theta
                best_pair = (a, c)
    if best_pair is None or best_sin < _FRAME_SIN_THRESHOLD:
        return (0, 0, 0), False
    return (
        atom_offset + best_pair[0],
        atom_offset + center_local,
        atom_offset + best_pair[1],
    ), True


def _protein_long_range_contacts(ch: _ChainBuild) -> int:
    if ch.mol_type != MolType.PROTEIN:
        return 0
    cb_pts: list[tuple[int, np.ndarray]] = []
    for comp in ch.components:
        n2l = comp.atom_name_to_local
        cb_i = n2l.get("CB")
        if cb_i is not None and bool(comp.atom_resolved[cb_i]):
            cb_pts.append((comp.res_index, comp.atom_coords[cb_i].astype(np.float64)))
            continue
        ca_i = n2l.get("CA")
        if comp.comp_id == "GLY" and ca_i is not None and bool(comp.atom_resolved[ca_i]):
            cb_pts.append((comp.res_index, comp.atom_coords[ca_i].astype(np.float64)))
            continue
        n_i, c_i = n2l.get("N"), n2l.get("C")
        if (
            n_i is not None
            and ca_i is not None
            and c_i is not None
            and bool(comp.atom_resolved[n_i])
            and bool(comp.atom_resolved[ca_i])
            and bool(comp.atom_resolved[c_i])
        ):
            n_xyz = comp.atom_coords[n_i].astype(np.float64)
            ca_xyz = comp.atom_coords[ca_i].astype(np.float64)
            c_xyz = comp.atom_coords[c_i].astype(np.float64)
            b = ca_xyz - n_xyz
            c = c_xyz - ca_xyz
            a = np.cross(b, c)
            cb_virt = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + ca_xyz
            cb_pts.append((comp.res_index, cb_virt))

    if len(cb_pts) < 2:
        return 0
    res_idx = np.asarray([p[0] for p in cb_pts], dtype=np.int32)
    xyz = np.stack([p[1] for p in cb_pts], axis=0)
    cutoff2 = _LONG_RANGE_CB_CUTOFF * _LONG_RANGE_CB_CUTOFF
    count = 0
    for i in range(len(cb_pts) - 1):
        mask = (res_idx[i + 1 :] - res_idx[i]) >= _LONG_RANGE_MIN_SEQ_SEP
        if not np.any(mask):
            continue
        diff = xyz[i + 1 :][mask] - xyz[i]
        count += int(np.sum(np.sum(diff * diff, axis=-1) < cutoff2))
    return count


def _is_saccharide_chain(ch: _ChainBuild) -> bool:
    return ch.mol_type == MolType.LIGAND and (
        ch.entity_type == "branched" or any(comp.is_saccharide for comp in ch.components)
    )


def _matches_antigen_type(ch: _ChainBuild, antigen_type: str | None) -> bool:
    if _is_coord_metal_chain(ch):
        return False
    if not antigen_type:
        return True
    at = antigen_type.lower()
    has_prot = "protein" in at or "peptide" in at
    has_nuc = "nucleic" in at or "dna" in at or "rna" in at
    has_carb = "carbohydrate" in at or "glycan" in at
    has_hapten = "hapten" in at
    if not (has_prot or has_nuc or has_carb or has_hapten):
        return True
    if has_prot and ch.mol_type == MolType.PROTEIN:
        return True
    if has_nuc and ch.mol_type in {MolType.DNA, MolType.RNA}:
        return True
    if has_carb and _is_saccharide_chain(ch):
        return True
    return has_hapten and ch.mol_type == MolType.LIGAND


def _pair_sabdab_records(
    chains: Sequence[_ChainBuild],
    sabdab_records: Sequence[SabdabRecord],
    contact_counts: Mapping[tuple[str, str], int],
    contact_min_dists: Mapping[tuple[str, str], float],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    h_out: list[str] = []
    l_out: list[str] = []
    ag_out: list[str] = []
    cdrh3_out: list[str] = []
    seen: set[tuple[str, str, str]] = set()

    def pair_stats(cid_a: str, cid_b: str) -> tuple[int, float]:
        key = (cid_a, cid_b) if cid_a < cid_b else (cid_b, cid_a)
        return contact_counts.get(key, 0), contact_min_dists.get(key, float("inf"))

    for rec in sabdab_records:
        if rec.h_chain is None:
            continue
        h_chains = [
            ch
            for ch in chains
            if ch.orig_author_chain_id == rec.h_chain and ch.mol_type == MolType.PROTEIN
        ]
        l_chains = (
            [
                ch
                for ch in chains
                if ch.orig_author_chain_id == rec.l_chain and ch.mol_type == MolType.PROTEIN
            ]
            if rec.l_chain is not None
            else []
        )
        ag_set = set(rec.antigen_chains)
        ag_chains = [
            ch
            for ch in chains
            if ch.orig_author_chain_id in ag_set and _matches_antigen_type(ch, rec.antigen_type)
        ]

        for h_ch in h_chains:
            best_l: str = ""
            if l_chains:
                l_cands: list[tuple[int, float, str]] = []
                for l_ch in l_chains:
                    if l_ch.chain_id == h_ch.chain_id:
                        continue
                    cnt, md = pair_stats(h_ch.chain_id, l_ch.chain_id)
                    if cnt > 0:
                        l_cands.append((-cnt, md, l_ch.chain_id))
                if l_cands:
                    l_cands.sort()
                    best_l = l_cands[0][2]

            ag_hits: list[str] = []
            for ag_ch in ag_chains:
                if ag_ch.chain_id == h_ch.chain_id or (best_l and ag_ch.chain_id == best_l):
                    continue
                cnt_h, _ = pair_stats(h_ch.chain_id, ag_ch.chain_id)
                cnt_l, _ = pair_stats(best_l, ag_ch.chain_id) if best_l else (0, float("inf"))
                if cnt_h > 0 or cnt_l > 0:
                    ag_hits.append(ag_ch.chain_id)
            ag_csv = ",".join(sorted(set(ag_hits)))
            dedup_key = (h_ch.chain_id, best_l, ag_csv)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            h_out.append(h_ch.chain_id)
            l_out.append(best_l)
            ag_out.append(ag_csv)
            cdrh3_out.append(extract_cdrh3_from_vh(h_ch.sequence) or "")

    return tuple(h_out), tuple(l_out), tuple(ag_out), tuple(cdrh3_out)


def _build_assembly_from_block(
    block: gemmi.cif.Block,
    st: gemmi.Structure,
    ccd_lookup: Mapping[str, CCDEntry],
    *,
    conformers: ReferenceConformers | None = None,
    sabdab_index: Mapping[str, list[SabdabRecord]] | None = None,
    entry_id: str | None = None,
    pdb_id: str = "",
    release_date: str | None = None,
    resolution: float | None = None,
    method: str | None = None,
    is_distillation: bool = False,
    plddt_scale: float = 100.0,
    use_assembly_gen: bool = True,
    max_chains: int = 64,
    max_tokens: int = 5120,
    crystallization_aids: AbstractSet[str] = AF3_CRYSTALLIZATION_AIDS,
) -> ParsedAssembly | str:
    """Build a ``ParsedAssembly`` from a parsed ``gemmi.cif.Block`` and ``gemmi.Structure``."""
    if len(st) == 0 or len(st[0]) == 0:
        return "empty"

    table = conformers or ReferenceConformers.load()
    entity_types, poly_types, poly_seq, asym_to_entity = _parse_entity_maps(block, st)
    raw_conns = _parse_struct_conns(block)
    asu_subchains = _extract_asu_subchains(st[0], asym_to_entity)
    if not asu_subchains:
        return "empty"

    if use_assembly_gen:
        assembly_id, generators = _select_assembly(block, st, asu_subchains)
    else:
        assembly_id = "0"
        generators = [
            (list(asu_subchains), [(np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))])
        ]
    expanded = _expand_assembly(asu_subchains, generators)
    chains = _build_initial_chains(
        expanded, entity_types, poly_types, poly_seq, ccd_lookup, table, crystallization_aids
    )
    chains = _filter_uncoordinated_metals(chains)
    if not chains:
        return "empty"

    _refresh_chain_coords(chains)
    links = _resolve_struct_conns(chains, raw_conns)
    covalent_chain_pairs: set[tuple[str, str]] = set()
    for conn_type, comp_a, _, comp_b, _ in links:
        if conn_type in {"covale", "modres", "disulf"} and comp_a.chain_id != comp_b.chain_id:
            a_id, b_id = comp_a.chain_id, comp_b.chain_id
            covalent_chain_pairs.add((a_id, b_id) if a_id < b_id else (b_id, a_id))

    if _has_clash_artifact(chains, covalent_chain_pairs):
        return "clash_artifact"

    bonded_by_comp = _collect_bonded_atom_names(chains, links)
    _estimate_chain_tokens(chains, bonded_by_comp)
    chains = _cap_giant_assembly(chains, links, max_chains, max_tokens)
    if not chains:
        return "empty"

    kept_ids = {ch.chain_id for ch in chains}
    links = [lnk for lnk in links if lnk[1].chain_id in kept_ids and lnk[3].chain_id in kept_ids]
    bonded_by_comp = _collect_bonded_atom_names(chains, links)

    # Assign dense entity IDs and dense per-entity sym IDs over the surviving chains.
    entity_to_id: dict[str, int] = {}
    entity_copies: dict[int, int] = {}
    chain_entity_ids: list[int] = []
    chain_sym_ids: list[int] = []
    for asym, ch in enumerate(chains):
        ent_id = entity_to_id.setdefault(ch.entity_key, len(entity_to_id))
        sym_id = entity_copies.get(ent_id, 0)
        entity_copies[ent_id] = sym_id + 1
        chain_entity_ids.append(ent_id)
        chain_sym_ids.append(sym_id)
        for comp in ch.components:
            comp.chain_idx = asym

    # Pass 2: finalize arrays, leaving-atom drops, frames, sym groups, and explicit bonds.
    tok_res_type: list[int] = []
    tok_mol_type: list[int] = []
    tok_asym_id: list[int] = []
    tok_entity_id: list[int] = []
    tok_sym_id: list[int] = []
    tok_residue_index: list[int] = []
    tok_center_atom: list[int] = []
    tok_rep_atom: list[int] = []
    tok_atom_start: list[int] = []
    tok_atom_count: list[int] = []
    tok_frame_atoms: list[tuple[int, int, int]] = []
    tok_frame_valid: list[bool] = []
    tok_lm_pos: list[int] = []

    atom_coords_chunks: list[np.ndarray] = []
    atom_resolved_chunks: list[np.ndarray] = []
    atom_b_iso_chunks: list[np.ndarray] = []
    atom_element_list: list[int] = []
    atom_charge_list: list[int] = []
    atom_name_chars: list[tuple[int, int, int, int]] = []
    atom_ref_pos_chunks: list[np.ndarray] = []
    atom_ref_uid_list: list[int] = []

    tok_bonds: set[tuple[int, int]] = set()
    atom_bonds: set[tuple[int, int]] = set()
    sym_groups_chunks: list[np.ndarray] = []
    sym_offsets: list[int] = []
    sym_cursor = 0

    comp_atom_lookup: dict[tuple[str, int, str], tuple[int, int]] = {}
    chain_resolved_atoms: list[int] = []
    chain_total_atoms: list[int] = []
    chain_bb_resolved: list[int] = []
    chain_bb_total: list[int] = []
    ligand_chain_ids: list[str] = []
    ligand_ccds: list[str] = []
    ligand_heavy_atoms: list[int] = []
    ligand_is_saccharide: list[bool] = []

    def add_tok_bond(u: int, v: int) -> None:
        if u != v:
            tok_bonds.add((min(u, v), max(u, v)))

    def add_atom_bond(u: int, v: int) -> None:
        if u != v:
            atom_bonds.add((min(u, v), max(u, v)))

    atom_offset = 0
    next_uid = 0
    for asym, ch in enumerate(chains):
        ent_id = chain_entity_ids[asym]
        sym_id = chain_sym_ids[asym]
        poly_len = len(ch.components)
        ch_res_atoms = 0
        ch_tot_atoms = 0
        ch_bb_res = 0
        ch_bb_tot = 0
        for comp in ch.components:
            uid = next_uid
            next_uid += 1
            mol_val = int(comp.mol_type)
            lm_pos = comp.res_index + 1 if comp.mol_type == MolType.PROTEIN else -1

            if comp.is_atom_tokenized:
                bonded_names = bonded_by_comp.get((comp.chain_id, comp.res_index), frozenset())
                recompute_sym, bonded_local = _finalize_atom_tokenized_component(
                    comp, bonded_names, poly_len
                )
                n_atoms = len(comp.atom_names)
                adj: list[list[int]] = [[] for _ in range(n_atoms)]
                for u, v, _ in comp.internal_bonds:
                    adj[u].append(v)
                    adj[v].append(u)
                for nbrs in adj:
                    nbrs.sort()

                base_tok = len(tok_res_type)
                base_atom = atom_offset
                res_type = (
                    UNK_RNA_RES_TYPE
                    if comp.mol_type == MolType.RNA
                    else UNK_DNA_RES_TYPE
                    if comp.mol_type == MolType.DNA
                    else UNK_RES_TYPE
                )
                for local_i, name in enumerate(comp.atom_names):
                    tok_i = base_tok + local_i
                    atom_i = base_atom + local_i
                    tok_res_type.append(res_type)
                    tok_mol_type.append(mol_val)
                    tok_asym_id.append(asym)
                    tok_entity_id.append(ent_id)
                    tok_sym_id.append(sym_id)
                    tok_residue_index.append(comp.res_index)
                    tok_center_atom.append(atom_i)
                    tok_rep_atom.append(atom_i)
                    tok_atom_start.append(atom_i)
                    tok_atom_count.append(1)
                    frame_atoms, frame_valid = _atom_tokenized_frame(
                        local_i, adj, comp.atom_coords, comp.atom_resolved, base_atom
                    )
                    tok_frame_atoms.append(frame_atoms)
                    tok_frame_valid.append(frame_valid)
                    tok_lm_pos.append(lm_pos)
                    comp_atom_lookup[(comp.chain_id, comp.res_index, name.upper())] = (
                        atom_i,
                        tok_i,
                    )

                for u, v, _ in comp.internal_bonds:
                    add_tok_bond(base_tok + u, base_tok + v)
                    add_atom_bond(base_atom + u, base_atom + v)

                if n_atoms > 1:
                    perms_arr: np.ndarray | None = None
                    if recompute_sym:
                        perms = find_heavy_atom_automorphisms(
                            comp.atom_elements,
                            comp.atom_charges,
                            comp.internal_bonds,
                            max_perms=_MAX_STORED_SYMMETRIES + 1,
                            fixed_atoms=bonded_local,
                        )
                        if 1 < len(perms) <= _MAX_STORED_SYMMETRIES:
                            perms_arr = np.asarray(perms, dtype=np.int32) + base_atom
                    else:
                        entry = comp.ccd_entry
                        assert entry is not None
                        if (
                            entry.sym_perms is not None
                            and 1 < entry.sym_n_perms <= _MAX_STORED_SYMMETRIES
                        ):
                            perms_arr = (
                                np.asarray(entry.sym_perms, dtype=np.int32).reshape(
                                    entry.sym_n_perms, n_atoms
                                )
                                + base_atom
                            )
                    if perms_arr is not None:
                        flat = perms_arr.reshape(-1)
                        sym_groups_chunks.append(flat)
                        sym_offsets.extend((sym_cursor, n_atoms, int(perms_arr.shape[0])))
                        sym_cursor += int(flat.size)

                if comp.mol_type == MolType.PROTEIN:
                    ch_bb_tot += 1
                    if all(
                        (idx := comp.atom_name_to_local.get(an)) is not None
                        and bool(comp.atom_resolved[idx])
                        for an in ("N", "CA", "C")
                    ):
                        ch_bb_res += 1
                elif comp.mol_type != MolType.LIGAND:
                    ch_bb_tot += 1
                    if all(
                        (idx := comp.atom_name_to_local.get(an)) is not None
                        and bool(comp.atom_resolved[idx])
                        for an in ("C1'", "C3'", "C4'")
                    ):
                        ch_bb_res += 1
            else:
                tmpl = comp.template
                assert tmpl is not None
                n_atoms = tmpl.num_atoms
                tok_i = len(tok_res_type)
                base_atom = atom_offset
                if comp.mol_type == MolType.PROTEIN:
                    res_type = PROTEIN_RES_TYPES.get(comp.comp_id, UNK_RES_TYPE)
                elif comp.mol_type == MolType.RNA:
                    res_type = RNA_RES_TYPES.get(comp.comp_id, UNK_RNA_RES_TYPE)
                else:
                    res_type = DNA_RES_TYPES.get(comp.comp_id, UNK_DNA_RES_TYPE)
                f0, f1, f2 = tmpl.frame_atoms
                frame_ok = (
                    bool(comp.atom_resolved[f0])
                    and bool(comp.atom_resolved[f1])
                    and bool(comp.atom_resolved[f2])
                )
                tok_res_type.append(res_type)
                tok_mol_type.append(mol_val)
                tok_asym_id.append(asym)
                tok_entity_id.append(ent_id)
                tok_sym_id.append(sym_id)
                tok_residue_index.append(comp.res_index)
                tok_center_atom.append(base_atom + tmpl.center_atom)
                tok_rep_atom.append(base_atom + tmpl.representative_atom)
                tok_atom_start.append(base_atom)
                tok_atom_count.append(n_atoms)
                tok_frame_atoms.append(
                    (base_atom + f0, base_atom + f1, base_atom + f2) if frame_ok else (0, 0, 0)
                )
                tok_frame_valid.append(frame_ok)
                tok_lm_pos.append(lm_pos)
                ch_bb_tot += 1
                if frame_ok:
                    ch_bb_res += 1
                for local_i, name in enumerate(tmpl.atoms):
                    comp_atom_lookup[(comp.chain_id, comp.res_index, name.upper())] = (
                        base_atom + local_i,
                        tok_i,
                    )

            atom_coords_chunks.append(comp.atom_coords)
            atom_resolved_chunks.append(comp.atom_resolved)
            atom_b_iso_chunks.append(comp.atom_b_iso)
            atom_element_list.extend(comp.atom_elements)
            atom_charge_list.extend(comp.atom_charges)
            atom_name_chars.extend(encode_atom_name(n.upper()) for n in comp.atom_names)
            atom_ref_pos_chunks.append(comp.atom_ref_pos)
            atom_ref_uid_list.extend([uid] * len(comp.atom_names))
            ch_res_atoms += int(np.sum(comp.atom_resolved))
            ch_tot_atoms += len(comp.atom_names)
            atom_offset += len(comp.atom_names)

        chain_resolved_atoms.append(ch_res_atoms)
        chain_total_atoms.append(ch_tot_atoms)
        chain_bb_resolved.append(ch_bb_res)
        chain_bb_total.append(ch_bb_tot)
        if ch.mol_type == MolType.LIGAND:
            ligand_chain_ids.append(ch.chain_id)
            ligand_ccds.append("-".join(comp.comp_id for comp in ch.components))
            ligand_heavy_atoms.append(ch_tot_atoms)
            ligand_is_saccharide.append(_is_saccharide_chain(ch))

    # Refresh chain resolved coords from finalized arrays for contact/SAbDab calculations.
    for ch in chains:
        pts_list = [
            comp.atom_coords[comp.atom_resolved]
            for comp in ch.components
            if np.any(comp.atom_resolved)
        ]
        ch.resolved_coords = (
            np.concatenate(pts_list, axis=0) if pts_list else np.zeros((0, 3), dtype=np.float32)
        )

    # Modified-residue polymer backbone junctions -> BOTH token_bonds and atom_bonds.
    for ch in chains:
        if ch.mol_type == MolType.LIGAND:
            continue
        link_atoms = ("C", "N") if ch.mol_type == MolType.PROTEIN else ("O3'", "P")
        for i in range(1, len(ch.components)):
            prev_c, curr_c = ch.components[i - 1], ch.components[i]
            if not (prev_c.is_atom_tokenized or curr_c.is_atom_tokenized):
                continue
            hit_a = comp_atom_lookup.get((prev_c.chain_id, prev_c.res_index, link_atoms[0]))
            hit_b = comp_atom_lookup.get((curr_c.chain_id, curr_c.res_index, link_atoms[1]))
            if hit_a is None or hit_b is None:
                continue
            a_prev = _comp_atom_obs(prev_c, link_atoms[0])
            a_curr = _comp_atom_obs(curr_c, link_atoms[1])
            if (
                a_prev is not None
                and a_curr is not None
                and a_prev.resolved
                and a_curr.resolved
                and math.dist(a_prev.coords, a_curr.coords) >= _BOND_DIST_CUTOFF
            ):
                continue
            add_atom_bond(hit_a[0], hit_b[0])
            add_tok_bond(hit_a[1], hit_b[1])

    # _struct_conn: covale/modres -> BOTH; disulf -> atom_bonds ONLY; metalc/hydrog ignored.
    for conn_type, comp_a, atom_a, comp_b, atom_b in links:
        hit_a = comp_atom_lookup.get((comp_a.chain_id, comp_a.res_index, atom_a))
        hit_b = comp_atom_lookup.get((comp_b.chain_id, comp_b.res_index, atom_b))
        if hit_a is None or hit_b is None:
            continue
        add_atom_bond(hit_a[0], hit_b[0])
        if conn_type in {"covale", "modres"}:
            add_tok_bond(hit_a[1], hit_b[1])

    atom_coords = np.concatenate(atom_coords_chunks, axis=0).astype(np.float32)
    atom_resolved = np.concatenate(atom_resolved_chunks, axis=0).astype(np.bool_)
    atom_b_iso = np.concatenate(atom_b_iso_chunks, axis=0).astype(np.float32)
    atom_ref_pos = np.concatenate(atom_ref_pos_chunks, axis=0).astype(np.float32)

    if is_distillation:
        if (
            isinstance(plddt_scale, (bool, np.bool_))
            or not math.isfinite(float(plddt_scale))
            or float(plddt_scale) <= 0.0
        ):
            raise ValueError(f"plddt_scale must be positive and finite; got {plddt_scale!r}")
        atom_plddt = np.zeros(atom_resolved.shape, dtype=np.float32)
        resolved_b = atom_b_iso[atom_resolved]
        if resolved_b.size > 0:
            if not bool(np.all(np.isfinite(resolved_b))):
                return "invalid_plddt"
            scaled = resolved_b.astype(np.float64) / float(plddt_scale)
            if bool(np.any((scaled < 0.0) | (scaled > 1.0))):
                return "invalid_plddt"
            atom_plddt[atom_resolved] = scaled.astype(np.float32)
    else:
        atom_plddt = atom_resolved.astype(np.float32)

    sorted_tok_bonds = sorted(tok_bonds)
    sorted_atom_bonds = sorted(atom_bonds)
    sym_atom_groups = (
        np.concatenate(sym_groups_chunks).astype(np.int32) if sym_groups_chunks else None
    )
    sym_group_offsets = np.asarray(sym_offsets, dtype=np.int32) if sym_offsets else None

    if is_distillation:
        complex_id = entry_id if entry_id is not None else pdb_id
    else:
        complex_id = f"{pdb_id}_asm{assembly_id}"

    chain_infos = [
        ChainInfo(
            chain_id=ch.chain_id,
            mol_type=int(ch.mol_type),
            protein_sequence=ch.sequence if ch.mol_type == MolType.PROTEIN else "",
        )
        for ch in chains
    ]
    mol_complex = MolecularComplex(
        id=complex_id,
        is_distillation=is_distillation,
        token_res_type=np.asarray(tok_res_type, dtype=np.int8),
        token_mol_type=np.asarray(tok_mol_type, dtype=np.int8),
        token_asym_id=np.asarray(tok_asym_id, dtype=np.int32),
        token_entity_id=np.asarray(tok_entity_id, dtype=np.int32),
        token_sym_id=np.asarray(tok_sym_id, dtype=np.int32),
        token_residue_index=np.asarray(tok_residue_index, dtype=np.int32),
        token_center_atom=np.asarray(tok_center_atom, dtype=np.int32),
        token_rep_atom=np.asarray(tok_rep_atom, dtype=np.int32),
        token_atom_start=np.asarray(tok_atom_start, dtype=np.int32),
        token_atom_count=np.asarray(tok_atom_count, dtype=np.int32),
        token_frame_atoms=np.asarray(tok_frame_atoms, dtype=np.int32),
        token_frame_valid=np.asarray(tok_frame_valid, dtype=np.bool_),
        token_lm_pos=np.asarray(tok_lm_pos, dtype=np.int32),
        atom_coords=atom_coords,
        atom_resolved=atom_resolved,
        atom_plddt=atom_plddt,
        atom_element=np.asarray(atom_element_list, dtype=np.uint8),
        atom_charge=np.asarray(atom_charge_list, dtype=np.int8),
        atom_name_chars=np.asarray(atom_name_chars, dtype=np.uint8),
        atom_ref_pos=atom_ref_pos,
        atom_ref_space_uid=np.asarray(atom_ref_uid_list, dtype=np.int32),
        token_bonds_src=np.asarray([u for u, _ in sorted_tok_bonds], dtype=np.int32),
        token_bonds_dst=np.asarray([v for _, v in sorted_tok_bonds], dtype=np.int32),
        atom_bonds_src=np.asarray([u for u, _ in sorted_atom_bonds], dtype=np.int32),
        atom_bonds_dst=np.asarray([v for _, v in sorted_atom_bonds], dtype=np.int32),
        chains=chain_infos,
        sym_atom_groups=sym_atom_groups,
        sym_group_offsets=sym_group_offsets,
    )

    # Cross-chain heavy-atom contacts (< 5.0 A)
    chain_aabbs = [_chain_aabb(ch.resolved_coords) for ch in chains]
    contact_counts: dict[tuple[str, str], int] = {}
    contact_min_dists: dict[tuple[str, str], float] = {}
    for i in range(len(chains)):
        for j in range(i + 1, len(chains)):
            if not _aabbs_overlap(chain_aabbs[i], chain_aabbs[j], _CONTACT_CUTOFF):
                continue
            cnt, md = _pair_distance_stats(
                chains[i].resolved_coords, chains[j].resolved_coords, _CONTACT_CUTOFF
            )
            if cnt > 0:
                a_id, b_id = chains[i].chain_id, chains[j].chain_id
                key = (a_id, b_id) if a_id < b_id else (b_id, a_id)
                contact_counts[key] = cnt
                contact_min_dists[key] = md
    sorted_pairs = sorted(contact_counts.items())

    sabdab_records = sabdab_index.get(pdb_id, ()) if sabdab_index is not None else ()
    h_asyms, l_asyms, ag_csvs, cdrh3_seqs = (
        _pair_sabdab_records(chains, sabdab_records, contact_counts, contact_min_dists)
        if sabdab_records
        else ((), (), (), ())
    )

    meta = AssemblyMeta(
        id=complex_id,
        pdb_id=pdb_id,
        part_file="",
        part_row=-1,
        release_date=release_date,
        resolution=resolution,
        method=method,
        num_chains=len(chains),
        num_tokens=mol_complex.num_tokens,
        num_atoms=mol_complex.num_atoms,
        chain_ids=tuple(ch.chain_id for ch in chains),
        chain_author_ids=tuple(ch.orig_author_chain_id for ch in chains),
        chain_mol_types=tuple(int(ch.mol_type) for ch in chains),
        chain_sequences=tuple(ch.sequence for ch in chains),
        chain_entity_keys=tuple(ch.entity_key for ch in chains),
        chain_has_modres=tuple(ch.has_modres for ch in chains),
        chain_resolved_frac=tuple(
            (res_n / tot_n) if tot_n > 0 else 0.0
            for res_n, tot_n in zip(chain_resolved_atoms, chain_total_atoms, strict=True)
        ),
        chain_backbone_resolved_frac=tuple(
            (bb_r / bb_t) if bb_t > 0 else 0.0
            for bb_r, bb_t in zip(chain_bb_resolved, chain_bb_total, strict=True)
        ),
        chain_long_range_contacts=tuple(_protein_long_range_contacts(ch) for ch in chains),
        ligand_chain_ids=tuple(ligand_chain_ids),
        ligand_ccds=tuple(ligand_ccds),
        ligand_heavy_atoms=tuple(ligand_heavy_atoms),
        ligand_is_saccharide=tuple(ligand_is_saccharide),
        contacting_pairs_a=tuple(k[0] for k, _ in sorted_pairs),
        contacting_pairs_b=tuple(k[1] for k, _ in sorted_pairs),
        contacting_pairs_n=tuple(v for _, v in sorted_pairs),
        is_sabdab_entry=bool(h_asyms),
        sabdab_h_asyms=h_asyms,
        sabdab_l_asyms=l_asyms,
        sabdab_ag_asyms_csv=ag_csvs,
        cdrh3_seqs=cdrh3_seqs,
    )
    return ParsedAssembly(complex=mol_complex, meta=meta)


def parse_mmcif_entry(
    path: Path,
    ccd_lookup: Mapping[str, CCDEntry],
    *,
    conformers: ReferenceConformers | None = None,
    sabdab_index: Mapping[str, list[SabdabRecord]] | None = None,
    max_resolution: float = 4.5,
    max_chains: int = 64,
    max_tokens: int = 5120,
    crystallization_aids: AbstractSet[str] = AF3_CRYSTALLIZATION_AIDS,
) -> ParsedAssembly | str:
    """Parse one wwPDB mmCIF entry into its biological assembly and curation metadata.

    Returns a short skip-reason string (such as ``"missing_release_date"``, ``"method_nmr"``,
    ``"method_unsupported"``, ``"missing_resolution"``, ``"resolution_gt_max"``,
    ``"clash_artifact"``, or ``"empty"``) when the entry is filtered out.
    """
    doc = gemmi.cif.read(str(path))
    if len(doc) == 0:
        return "empty"
    block = doc[0]

    pdb_id = (_clean_cif(block.find_value("_entry.id")) or path.name.split(".")[0]).lower()
    release_date = _parse_release_date(block)
    if release_date is None:
        return "missing_release_date"

    method_res = _parse_method_and_resolution(block, max_resolution)
    if isinstance(method_res, str):
        return method_res
    method, resolution = method_res

    st = gemmi.make_structure_from_block(block)
    return _build_assembly_from_block(
        block,
        st,
        ccd_lookup,
        conformers=conformers,
        sabdab_index=sabdab_index,
        entry_id=None,
        pdb_id=pdb_id,
        release_date=release_date,
        resolution=resolution,
        method=method,
        is_distillation=False,
        plddt_scale=100.0,
        use_assembly_gen=True,
        max_chains=max_chains,
        max_tokens=max_tokens,
        crystallization_aids=crystallization_aids,
    )
