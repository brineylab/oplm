"""All-atom inference recipe schema, CCD/SMILES conformer loading, and featurization.

Covers protein, DNA, RNA, modified polymer residues, CCD ligands/glycans/ions, SMILES ligands,
and explicit covalent bonds without requiring ``rdkit`` at import time (or at all for polymer
and CCD-with-coordinates complexes). ``rdkit`` is lazily imported only for SMILES ligands or CCD
entries lacking coordinates; install it via ``pip install 'oplm[fold-chem]'``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
import yaml

from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.featurize import FoldFeatures, _lm_row, _pad_lm_rows
from oplm.fold.data.vocab import (
    DNA_RES_TYPES,
    PROTEIN_1TO3,
    PROTEIN_RES_TYPES,
    RNA_RES_TYPES,
    UNK_DNA_RES_TYPE,
    UNK_RES_TYPE,
    UNK_RNA_RES_TYPE,
    MolType,
    encode_atom_name,
)
from oplm.fold.interactions import InteractionConstraints

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "BondSpec",
    "ComplexSpec",
    "ContactSpec",
    "InferenceComplex",
    "LigandSpec",
    "ModificationSpec",
    "PolymerSpec",
    "SiteSpec",
    "featurize_inference_complex",
    "load_complex_spec",
]

_RNA_1TO3: dict[str, str] = {"A": "A", "G": "G", "C": "C", "U": "U"}
_DNA_1TO3: dict[str, str] = {"A": "DA", "G": "DG", "C": "DC", "T": "DT"}
_MOL_TYPE_TO_ENUM: dict[str, MolType] = {
    "protein": MolType.PROTEIN,
    "dna": MolType.DNA,
    "rna": MolType.RNA,
}
_TOP_LEVEL_KEYS = frozenset(
    {"polymers", "ligands", "bonds", "sites", "contacts", "interaction_constraints"}
)
_POLYMER_KEYS = frozenset({"chain_id", "mol_type", "sequence", "copies", "modifications"})
_MOD_KEYS = frozenset({"position", "ccd"})
_LIGAND_KEYS = frozenset({"chain_id", "smiles", "ccd", "copies"})
_BOND_KEYS = frozenset({"chain_a", "res_a", "atom_a", "chain_b", "res_b", "atom_b"})
_SITE_KEYS = frozenset({"chain", "partner_chain", "residue", "atom"})
_CONTACT_KEYS = frozenset({"chain_a", "res_a", "chain_b", "res_b", "atom_a", "atom_b"})
_INTERACTION_KEYS = frozenset({"sites", "contacts"})
_RDKIT_INSTALL_HINT = "pip install 'oplm[fold-chem]'"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_nonempty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
    return value.strip()


def _check_keys(mapping: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(mapping) - allowed)
    if extra:
        raise ValueError(f"unknown key(s) in {context}: {', '.join(extra)}")


@dataclass(frozen=True)
class ModificationSpec:
    """Modified residue substitution at a 0-based position along a polymer sequence."""

    position: int
    ccd: str

    def __post_init__(self) -> None:
        if not _is_int(self.position) or self.position < 0:
            raise ValueError(
                f"modification position must be a non-negative integer, got {self.position!r}"
            )
        object.__setattr__(self, "ccd", _require_nonempty_str(self.ccd, "modification ccd").upper())


@dataclass(frozen=True)
class PolymerSpec:
    """Polymer entity specification (protein, DNA, or RNA) with optional copy expansion."""

    chain_id: str
    mol_type: Literal["protein", "dna", "rna"]
    sequence: str
    copies: int = 1
    modifications: tuple[ModificationSpec, ...] = ()

    def __post_init__(self) -> None:
        chain_id = _require_nonempty_str(self.chain_id, "polymer chain_id")
        if self.mol_type not in _MOL_TYPE_TO_ENUM:
            raise ValueError(
                f"polymer {chain_id!r} mol_type must be 'protein', 'dna', or 'rna', "
                f"got {self.mol_type!r}"
            )
        seq = _require_nonempty_str(self.sequence, f"polymer {chain_id!r} sequence").upper()
        if not _is_int(self.copies) or self.copies < 1:
            raise ValueError(f"copies must be >= 1 for chain {chain_id!r}, got {self.copies!r}")
        seen_pos: set[int] = set()
        for mod in self.modifications:
            if mod.position >= len(seq):
                raise ValueError(
                    f"modification position {mod.position} out of range for chain {chain_id!r} "
                    f"(length {len(seq)})"
                )
            if mod.position in seen_pos:
                raise ValueError(
                    f"duplicate modification position {mod.position} on chain {chain_id!r}"
                )
            seen_pos.add(mod.position)
        object.__setattr__(self, "chain_id", chain_id)
        object.__setattr__(self, "sequence", seq)


@dataclass(frozen=True)
class LigandSpec:
    """Non-polymer ligand, glycan, or ion specified by exactly one of ``smiles`` or ``ccd``."""

    chain_id: str
    smiles: str | None = None
    ccd: str | None = None
    copies: int = 1

    def __post_init__(self) -> None:
        chain_id = _require_nonempty_str(self.chain_id, "ligand chain_id")
        if (self.smiles is None) == (self.ccd is None):
            raise ValueError(f"ligand {chain_id!r} must specify exactly one of 'smiles' or 'ccd'")
        if not _is_int(self.copies) or self.copies < 1:
            raise ValueError(f"copies must be >= 1 for chain {chain_id!r}, got {self.copies!r}")
        object.__setattr__(self, "chain_id", chain_id)
        if self.smiles is not None:
            object.__setattr__(
                self, "smiles", _require_nonempty_str(self.smiles, f"ligand {chain_id!r} smiles")
            )
        if self.ccd is not None:
            object.__setattr__(
                self, "ccd", _require_nonempty_str(self.ccd, f"ligand {chain_id!r} ccd").upper()
            )


@dataclass(frozen=True)
class BondSpec:
    """Explicit covalent bond between two heavy atoms (0-based residue indices; 0 for ligands)."""

    chain_a: str
    res_a: int
    atom_a: str
    chain_b: str
    res_b: int
    atom_b: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "chain_a", _require_nonempty_str(self.chain_a, "bond chain_a"))
        object.__setattr__(self, "chain_b", _require_nonempty_str(self.chain_b, "bond chain_b"))
        object.__setattr__(
            self, "atom_a", _require_nonempty_str(self.atom_a, "bond atom_a").upper()
        )
        object.__setattr__(
            self, "atom_b", _require_nonempty_str(self.atom_b, "bond atom_b").upper()
        )
        if not _is_int(self.res_a) or self.res_a < 0:
            raise ValueError(f"bond res_a must be a non-negative integer, got {self.res_a!r}")
        if not _is_int(self.res_b) or self.res_b < 0:
            raise ValueError(f"bond res_b must be a non-negative integer, got {self.res_b!r}")


@dataclass(frozen=True)
class SiteSpec:
    """Trunk ``SITE`` constraint requiring a residue, ligand copy, or atom to contact a partner."""

    chain: str
    partner_chain: str
    residue: int | None = None
    atom: str | None = None

    def __post_init__(self) -> None:
        chain = _require_nonempty_str(self.chain, "site chain")
        partner = _require_nonempty_str(self.partner_chain, "site partner_chain")
        if chain == partner:
            raise ValueError(f"site chain and partner_chain must differ, got {chain!r}")
        if self.residue is not None and (not _is_int(self.residue) or self.residue < 0):
            raise ValueError(
                f"site residue must be a non-negative integer or None, got {self.residue!r}"
            )
        object.__setattr__(self, "chain", chain)
        object.__setattr__(self, "partner_chain", partner)
        if self.atom is not None:
            object.__setattr__(self, "atom", _require_nonempty_str(self.atom, "site atom").upper())


@dataclass(frozen=True)
class ContactSpec:
    """Trunk ``CONTACT`` constraint between two tokens (0-based residues; optional atom names)."""

    chain_a: str
    res_a: int
    chain_b: str
    res_b: int
    atom_a: str | None = None
    atom_b: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "chain_a", _require_nonempty_str(self.chain_a, "contact chain_a"))
        object.__setattr__(self, "chain_b", _require_nonempty_str(self.chain_b, "contact chain_b"))
        if not _is_int(self.res_a) or self.res_a < 0:
            raise ValueError(f"contact res_a must be a non-negative integer, got {self.res_a!r}")
        if not _is_int(self.res_b) or self.res_b < 0:
            raise ValueError(f"contact res_b must be a non-negative integer, got {self.res_b!r}")
        if self.atom_a is not None:
            object.__setattr__(
                self, "atom_a", _require_nonempty_str(self.atom_a, "contact atom_a").upper()
            )
        if self.atom_b is not None:
            object.__setattr__(
                self, "atom_b", _require_nonempty_str(self.atom_b, "contact atom_b").upper()
            )


@dataclass(frozen=True)
class ComplexSpec:
    """Complete all-atom inference recipe."""

    polymers: tuple[PolymerSpec, ...] = ()
    ligands: tuple[LigandSpec, ...] = ()
    bonds: tuple[BondSpec, ...] = ()
    sites: tuple[SiteSpec, ...] = ()
    contacts: tuple[ContactSpec, ...] = ()

    def __post_init__(self) -> None:
        if not self.polymers and not self.ligands:
            raise ValueError("ComplexSpec requires at least one polymer or ligand")


@dataclass
class InferenceComplex:
    """Featurized all-atom inference input plus unpadded metadata for mmCIF writing."""

    features: FoldFeatures
    chain_ids: list[str]
    chain_mol_types: list[int]
    sequences: list[str]
    atom_names: list[str]
    atom_elements: list[int]
    atom_residue_names: list[str]
    atom_residue_index: Tensor  # (A_real,) long
    atom_chain_index: Tensor  # (A_real,) long
    atom_is_hetatm: list[bool]
    explicit_bonds: list[tuple[int, int]]


@dataclass(frozen=True)
class _Conformer:
    name: str
    atoms: tuple[str, ...]
    elements: tuple[int, ...]
    charges: tuple[int, ...]
    positions: Tensor  # (n_atoms, 3) float32, centered at origin
    bonds: tuple[tuple[int, int], ...]  # canonical undirected heavy-atom index pairs


@dataclass(frozen=True)
class _ExpandedChain:
    chain_id: str
    entity_id: int
    sym_id: int
    spec: PolymerSpec | LigandSpec


def _expand_spec_chains(spec: ComplexSpec) -> list[_ExpandedChain]:
    """Expand ``copies`` to unique chain IDs (``ID``, ``ID_2``, ...) sharing ``entity_id``."""
    entities: dict[tuple[Any, ...], int] = {}
    copies_seen: dict[int, int] = {}
    seen_ids: set[str] = set()
    out: list[_ExpandedChain] = []

    def add_copies(item: PolymerSpec | LigandSpec, key: tuple[Any, ...]) -> None:
        ent = entities.setdefault(key, len(entities))
        for k in range(item.copies):
            sym = copies_seen.get(ent, 0)
            copies_seen[ent] = sym + 1
            cid = item.chain_id if k == 0 else f"{item.chain_id}_{k + 1}"
            if cid in seen_ids:
                raise ValueError(f"duplicate chain id {cid!r}")
            seen_ids.add(cid)
            out.append(_ExpandedChain(chain_id=cid, entity_id=ent, sym_id=sym, spec=item))

    for poly in spec.polymers:
        mods_key = tuple(sorted((m.position, m.ccd) for m in poly.modifications))
        add_copies(poly, ("polymer", poly.mol_type, poly.sequence, mods_key))
    for lig in spec.ligands:
        lig_key = (
            ("ligand", "ccd", lig.ccd) if lig.ccd is not None else ("ligand", "smiles", lig.smiles)
        )
        add_copies(lig, lig_key)
    return out


def _as_list(raw: Mapping[str, Any], key: str) -> list[Any]:
    val = raw.get(key, [])
    if val is None:
        return []
    if not isinstance(val, list):
        raise ValueError(f"{key!r} must be a list, got {type(val).__name__}")
    return val


def load_complex_spec(path: str | Path) -> ComplexSpec:
    """Load and validate a :class:`ComplexSpec` from a ``.json``, ``.yaml``, or ``.yml`` file."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    text = file_path.read_text()
    if suffix == ".json":
        raw = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        raw = yaml.safe_load(text)
        if raw is None:
            raw = {}
    else:
        raise ValueError(
            f"unsupported recipe extension {file_path.suffix!r} for {file_path}; "
            "expected .json, .yaml, or .yml"
        )
    if not isinstance(raw, Mapping):
        raise ValueError(f"recipe top-level must be a mapping, got {type(raw).__name__}")
    _check_keys(raw, _TOP_LEVEL_KEYS, "complex recipe")

    polymers: list[PolymerSpec] = []
    for idx, entry in enumerate(_as_list(raw, "polymers")):
        if not isinstance(entry, Mapping):
            raise ValueError(f"polymers[{idx}] must be a mapping")
        _check_keys(entry, _POLYMER_KEYS, f"polymers[{idx}]")
        for req in ("chain_id", "mol_type", "sequence"):
            if req not in entry:
                raise ValueError(f"polymers[{idx}] missing required key {req!r}")
        raw_mods = entry.get("modifications", [])
        if raw_mods is None:
            raw_mods = []
        if not isinstance(raw_mods, list):
            raise ValueError(f"polymers[{idx}].modifications must be a list")
        mods: list[ModificationSpec] = []
        for m_idx, mod_entry in enumerate(raw_mods):
            if not isinstance(mod_entry, Mapping):
                raise ValueError(f"polymers[{idx}].modifications[{m_idx}] must be a mapping")
            _check_keys(mod_entry, _MOD_KEYS, f"polymers[{idx}].modifications[{m_idx}]")
            for req in ("position", "ccd"):
                if req not in mod_entry:
                    raise ValueError(
                        f"polymers[{idx}].modifications[{m_idx}] missing required key {req!r}"
                    )
            mods.append(ModificationSpec(position=mod_entry["position"], ccd=mod_entry["ccd"]))
        polymers.append(
            PolymerSpec(
                chain_id=entry["chain_id"],
                mol_type=entry["mol_type"],
                sequence=entry["sequence"],
                copies=entry.get("copies", 1),
                modifications=tuple(mods),
            )
        )

    ligands: list[LigandSpec] = []
    for idx, entry in enumerate(_as_list(raw, "ligands")):
        if not isinstance(entry, Mapping):
            raise ValueError(f"ligands[{idx}] must be a mapping")
        _check_keys(entry, _LIGAND_KEYS, f"ligands[{idx}]")
        if "chain_id" not in entry:
            raise ValueError(f"ligands[{idx}] missing required key 'chain_id'")
        ligands.append(
            LigandSpec(
                chain_id=entry["chain_id"],
                smiles=entry.get("smiles"),
                ccd=entry.get("ccd"),
                copies=entry.get("copies", 1),
            )
        )

    bonds: list[BondSpec] = []
    for idx, entry in enumerate(_as_list(raw, "bonds")):
        if not isinstance(entry, Mapping):
            raise ValueError(f"bonds[{idx}] must be a mapping")
        _check_keys(entry, _BOND_KEYS, f"bonds[{idx}]")
        for req in ("chain_a", "res_a", "atom_a", "chain_b", "res_b", "atom_b"):
            if req not in entry:
                raise ValueError(f"bonds[{idx}] missing required key {req!r}")
        bonds.append(
            BondSpec(
                chain_a=entry["chain_a"],
                res_a=entry["res_a"],
                atom_a=entry["atom_a"],
                chain_b=entry["chain_b"],
                res_b=entry["res_b"],
                atom_b=entry["atom_b"],
            )
        )

    if "interaction_constraints" in raw and ("sites" in raw or "contacts" in raw):
        raise ValueError(
            "specify interaction constraints either via top-level 'sites'/'contacts' or via "
            "'interaction_constraints', not both"
        )
    if "interaction_constraints" in raw:
        raw_ic = raw["interaction_constraints"]
        if raw_ic is None:
            ic_map: Mapping[str, Any] = {}
        elif isinstance(raw_ic, Mapping):
            _check_keys(raw_ic, _INTERACTION_KEYS, "interaction_constraints")
            ic_map = raw_ic
        else:
            raise ValueError(
                f"'interaction_constraints' must be a mapping, got {type(raw_ic).__name__}"
            )
        raw_sites = _as_list(ic_map, "sites")
        raw_contacts = _as_list(ic_map, "contacts")
    else:
        raw_sites = _as_list(raw, "sites")
        raw_contacts = _as_list(raw, "contacts")

    sites: list[SiteSpec] = []
    for idx, entry in enumerate(raw_sites):
        if not isinstance(entry, Mapping):
            raise ValueError(f"sites[{idx}] must be a mapping")
        _check_keys(entry, _SITE_KEYS, f"sites[{idx}]")
        for req in ("chain", "partner_chain"):
            if req not in entry:
                raise ValueError(f"sites[{idx}] missing required key {req!r}")
        sites.append(
            SiteSpec(
                chain=entry["chain"],
                partner_chain=entry["partner_chain"],
                residue=entry.get("residue"),
                atom=entry.get("atom"),
            )
        )

    contacts: list[ContactSpec] = []
    for idx, entry in enumerate(raw_contacts):
        if not isinstance(entry, Mapping):
            raise ValueError(f"contacts[{idx}] must be a mapping")
        _check_keys(entry, _CONTACT_KEYS, f"contacts[{idx}]")
        for req in ("chain_a", "res_a", "chain_b", "res_b"):
            if req not in entry:
                raise ValueError(f"contacts[{idx}] missing required key {req!r}")
        contacts.append(
            ContactSpec(
                chain_a=entry["chain_a"],
                res_a=entry["res_a"],
                chain_b=entry["chain_b"],
                res_b=entry["res_b"],
                atom_a=entry.get("atom_a"),
                atom_b=entry.get("atom_b"),
            )
        )

    spec = ComplexSpec(
        polymers=tuple(polymers),
        ligands=tuple(ligands),
        bonds=tuple(bonds),
        sites=tuple(sites),
        contacts=tuple(contacts),
    )
    _expand_spec_chains(spec)
    return spec


def _unique_heavy_atom_name(symbol: str, count: int) -> str:
    sym = symbol.upper()
    suffix = str(count)
    if len(sym) + len(suffix) <= 4:
        return f"{sym}{suffix}"
    return f"{sym[: max(1, 4 - len(suffix))]}{suffix}"[:4]


def _conformer_from_smiles(smiles: str, *, name: str = "LIG") -> _Conformer:
    """Build a centered heavy-atom 3D conformer from SMILES via lazy-imported RDKit."""
    try:
        from rdkit import Chem  # ty: ignore[unresolved-import]
        from rdkit.Chem import AllChem  # ty: ignore[unresolved-import]
    except ImportError as exc:
        raise ImportError(
            f"SMILES inference requires rdkit; install with `{_RDKIT_INSTALL_HINT}`"
        ) from exc

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES string: {smiles!r}")
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 0
    if AllChem.EmbedMolecule(mol_h, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol_h, params) != 0:
            raise ValueError(f"failed to embed 3D conformer for SMILES: {smiles!r}")
    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        AllChem.MMFFOptimizeMolecule(mol_h)
    else:
        AllChem.UFFOptimizeMolecule(mol_h)
    mol_heavy = Chem.RemoveHs(mol_h)
    conf = mol_heavy.GetConformer()

    atoms: list[str] = []
    elements: list[int] = []
    charges: list[int] = []
    coords: list[list[float]] = []
    counts_by_elem: dict[str, int] = {}
    old_to_new: dict[int, int] = {}
    for atom_idx, atom in enumerate(mol_heavy.GetAtoms()):
        z = int(atom.GetAtomicNum())
        if z <= 1:
            continue
        sym = str(atom.GetSymbol()).upper()
        counts_by_elem[sym] = counts_by_elem.get(sym, 0) + 1
        old_to_new[atom_idx] = len(atoms)
        atoms.append(_unique_heavy_atom_name(sym, counts_by_elem[sym]))
        elements.append(z)
        charges.append(int(atom.GetFormalCharge()))
        p = conf.GetAtomPosition(atom_idx)
        coords.append([float(p.x), float(p.y), float(p.z)])

    if not atoms:
        raise ValueError(f"SMILES {smiles!r} produced no heavy atoms")
    bond_set: set[tuple[int, int]] = set()
    for bond in mol_heavy.GetBonds():
        u = old_to_new.get(int(bond.GetBeginAtomIdx()))
        v = old_to_new.get(int(bond.GetEndAtomIdx()))
        if u is not None and v is not None and u != v:
            bond_set.add((min(u, v), max(u, v)))
    pos = torch.tensor(coords, dtype=torch.float32)
    pos = pos - pos.mean(dim=0)
    return _Conformer(
        name=name,
        atoms=tuple(atoms),
        elements=tuple(elements),
        charges=tuple(charges),
        positions=pos,
        bonds=tuple(sorted(bond_set)),
    )


def _extract_ccd_coords(
    atom_cols: dict[str, list[str]],
    heavy_indices: list[int],
    prefixes: tuple[str, str, str],
) -> list[list[float]] | None:
    import gemmi

    x_vals, y_vals, z_vals = (atom_cols.get(p, []) for p in prefixes)
    if not (x_vals and y_vals and z_vals):
        return None
    coords: list[list[float]] = []
    for idx in heavy_indices:
        raw_x, raw_y, raw_z = x_vals[idx], y_vals[idx], z_vals[idx]
        if gemmi.cif.is_null(raw_x) or gemmi.cif.is_null(raw_y) or gemmi.cif.is_null(raw_z):
            return None
        coords.append([float(raw_x), float(raw_y), float(raw_z)])
    return coords


def _find_ccd_smiles(block: Any) -> str | None:
    import gemmi

    types = list(block.find_values("_pdbx_chem_comp_descriptor.type"))
    descs = list(block.find_values("_pdbx_chem_comp_descriptor.descriptor"))
    fallback: str | None = None
    for dtype, raw_desc in zip(types, descs, strict=False):
        if gemmi.cif.is_null(raw_desc):
            continue
        desc_type = gemmi.cif.as_string(dtype).strip().upper()
        desc = gemmi.cif.as_string(raw_desc).strip()
        if desc_type == "SMILES_CANONICAL":
            return desc
        if desc_type == "SMILES" and fallback is None:
            fallback = desc
    return fallback


def _parse_ccd_block(block: Any, code: str) -> _Conformer:
    import gemmi

    atom_ids = list(block.find_values("_chem_comp_atom.atom_id"))
    symbols = list(block.find_values("_chem_comp_atom.type_symbol"))
    if not atom_ids or len(atom_ids) != len(symbols):
        raise ValueError(f"CCD block {code!r} is missing valid _chem_comp_atom entries")

    n_rows = len(atom_ids)
    atom_cols: dict[str, list[str]] = {}
    for col in (
        "charge",
        "pdbx_model_Cartn_x_ideal",
        "pdbx_model_Cartn_y_ideal",
        "pdbx_model_Cartn_z_ideal",
        "model_Cartn_x",
        "model_Cartn_y",
        "model_Cartn_z",
    ):
        vals = list(block.find_values(f"_chem_comp_atom.{col}"))
        if len(vals) == n_rows:
            atom_cols[col] = vals

    charge_vals = atom_cols.get("charge")
    atoms: list[str] = []
    elements: list[int] = []
    charges: list[int] = []
    heavy_indices: list[int] = []
    name_to_idx: dict[str, int] = {}
    for row_idx, (raw_id, raw_sym) in enumerate(zip(atom_ids, symbols, strict=True)):
        sym = gemmi.cif.as_string(raw_sym).strip()
        if sym.upper() in ("H", "D"):
            continue
        atomic_num = int(gemmi.Element(sym).atomic_number)
        if atomic_num <= 1:
            continue
        atom_name = gemmi.cif.as_string(raw_id).strip().upper()
        name_to_idx[atom_name] = len(atoms)
        atoms.append(atom_name)
        elements.append(atomic_num)
        raw_q = charge_vals[row_idx] if charge_vals is not None else "0"
        charges.append(0 if gemmi.cif.is_null(raw_q) else round(float(raw_q)))
        heavy_indices.append(row_idx)

    if not atoms:
        raise ValueError(f"CCD block {code!r} contains no heavy atoms")

    coords = _extract_ccd_coords(
        atom_cols,
        heavy_indices,
        ("pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal"),
    )
    if coords is None:
        coords = _extract_ccd_coords(
            atom_cols,
            heavy_indices,
            ("model_Cartn_x", "model_Cartn_y", "model_Cartn_z"),
        )
    if coords is None:
        smiles = _find_ccd_smiles(block)
        if smiles is None:
            raise ValueError(
                f"CCD block {code!r} lacks coordinates and has no SMILES descriptor fallback"
            )
        return _conformer_from_smiles(smiles, name=code)

    pos = torch.tensor(coords, dtype=torch.float32)
    pos = pos - pos.mean(dim=0)

    bond_a = list(block.find_values("_chem_comp_bond.atom_id_1"))
    bond_b = list(block.find_values("_chem_comp_bond.atom_id_2"))
    bond_set: set[tuple[int, int]] = set()
    for raw_u, raw_v in zip(bond_a, bond_b, strict=False):
        u_name = gemmi.cif.as_string(raw_u).strip().upper()
        v_name = gemmi.cif.as_string(raw_v).strip().upper()
        u = name_to_idx.get(u_name)
        v = name_to_idx.get(v_name)
        if u is not None and v is not None and u != v:
            bond_set.add((min(u, v), max(u, v)))

    return _Conformer(
        name=code,
        atoms=tuple(atoms),
        elements=tuple(elements),
        charges=tuple(charges),
        positions=pos,
        bonds=tuple(sorted(bond_set)),
    )


class _CcdResolver:
    """Resolve CCD codes from packaged conformers first, then a local file or directory."""

    def __init__(self, table: ReferenceConformers, ccd_path: Path | None) -> None:
        self._table = table
        self._table_codes = set(table.codes)
        self._ccd_path = ccd_path
        self._archive_doc: Any | None = None
        self._cache: dict[str, _Conformer] = {}

    def resolve(self, code: str) -> _Conformer:
        upper = code.upper()
        if upper in self._cache:
            return self._cache[upper]
        if upper in self._table_codes:
            tmpl = self._table[upper]
            conf = _Conformer(
                name=tmpl.name,
                atoms=tmpl.atoms,
                elements=tmpl.elements,
                charges=tmpl.charges,
                positions=tmpl.positions,
                bonds=(),
            )
            self._cache[upper] = conf
            return conf
        if self._ccd_path is None:
            raise ValueError(
                f"CCD code {upper!r} is not in reference_conformers.json; "
                "pass --ccd <path> to a local CCD .cif/.cif.gz file or directory"
            )
        import gemmi

        if self._ccd_path.is_dir():
            cand = next(
                (
                    p
                    for p in (
                        self._ccd_path / f"{upper}.cif",
                        self._ccd_path / f"{upper}.cif.gz",
                    )
                    if p.is_file()
                ),
                None,
            )
            if cand is None:
                raise ValueError(f"CCD code {upper!r} not found in directory {self._ccd_path}")
            doc = gemmi.cif.read(str(cand))
            block = doc.find_block(upper) or doc.sole_block()
        elif self._ccd_path.is_file():
            if self._archive_doc is None:
                self._archive_doc = gemmi.cif.read(str(self._ccd_path))
            block = self._archive_doc.find_block(upper)
            if block is None:
                raise ValueError(f"CCD code {upper!r} not found in {self._ccd_path}")
        else:
            raise ValueError(f"CCD path does not exist: {self._ccd_path}")

        conf = _parse_ccd_block(block, upper)
        self._cache[upper] = conf
        return conf


def _resolve_bond_atom(
    chain_id: str,
    res_idx: int,
    atom_name: str,
    valid_chains: set[str],
    chain_residues: dict[str, set[int]],
    atom_lookup: dict[tuple[str, int, str], tuple[int, int]],
) -> tuple[int, int]:
    if chain_id not in valid_chains:
        raise ValueError(f"bond references unknown chain {chain_id!r}")
    if res_idx not in chain_residues[chain_id]:
        raise ValueError(f"bond references unknown residue {res_idx} on chain {chain_id!r}")
    hit = atom_lookup.get((chain_id, res_idx, atom_name))
    if hit is None:
        raise ValueError(
            f"bond references unknown atom {atom_name!r} at residue {res_idx} on chain {chain_id!r}"
        )
    return hit


def featurize_inference_complex(
    spec: ComplexSpec,
    *,
    conformers: ReferenceConformers | None = None,
    ccd_path: str | Path | None = None,
    pad_tokens_to: int | None = None,
    atom_pad_multiple: int = 32,
) -> InferenceComplex:
    """Featurize an all-atom :class:`ComplexSpec` into model inputs and mmCIF metadata.

    Standard protein, DNA, and RNA residues use packaged ``ReferenceConformers`` (no external
    files and no ``rdkit``). Modified polymer residues and non-polymer ligands/glycans/ions are
    atom-tokenized with one shared ``ref_space_uid`` per residue/ligand copy and internal heavy
    atom covalent bonds added to ``token_bonds``. Adjacent backbone links touching modified
    residues and explicit :class:`BondSpec` links are added to both ``token_bonds`` and
    ``explicit_bonds``.
    """
    if atom_pad_multiple < 1:
        raise ValueError(f"atom_pad_multiple must be >= 1, got {atom_pad_multiple}")
    table = conformers or ReferenceConformers.load()
    ccd_resolver = _CcdResolver(table, None if ccd_path is None else Path(ccd_path))
    smiles_cache: dict[str, _Conformer] = {}
    expanded = _expand_spec_chains(spec)

    tok_residue: list[int] = []
    tok_asym: list[int] = []
    tok_entity: list[int] = []
    tok_sym: list[int] = []
    tok_res_type: list[int] = []
    tok_mol_type: list[int] = []
    tok_center_atom: list[int] = []
    tok_rep_atom: list[int] = []
    tok_lm_row: list[int] = []
    tok_lm_pos: list[int] = []

    atom_pos: list[Tensor] = []
    atom_elem: list[int] = []
    atom_charge: list[float] = []
    atom_chars: list[tuple[int, int, int, int]] = []
    atom_uid: list[int] = []
    atom_tok: list[int] = []
    atom_names: list[str] = []
    atom_res_names: list[str] = []
    atom_res_idx: list[int] = []
    atom_chain_idx: list[int] = []
    atom_is_hetatm: list[bool] = []

    lm_rows: list[list[int]] = []
    chain_ids: list[str] = []
    chain_mol_types: list[int] = []
    sequences: list[str] = []
    token_bond_set: set[tuple[int, int]] = set()
    explicit_bonds: list[tuple[int, int]] = []
    explicit_bond_seen: set[tuple[int, int]] = set()
    atom_lookup: dict[tuple[str, int, str], tuple[int, int]] = {}
    residue_tokens: dict[tuple[str, int], list[int]] = {}
    chain_to_asym: dict[str, int] = {}
    chain_residues: dict[str, set[int]] = {}

    def record_token_bond(tok_a: int, tok_b: int) -> None:
        if tok_a != tok_b:
            token_bond_set.add((min(tok_a, tok_b), max(tok_a, tok_b)))

    def record_explicit_bond(pair_a: tuple[int, int], pair_b: tuple[int, int]) -> None:
        atom_a, tok_a = pair_a
        atom_b, tok_b = pair_b
        record_token_bond(tok_a, tok_b)
        canon = (min(atom_a, atom_b), max(atom_a, atom_b))
        if atom_a != atom_b and canon not in explicit_bond_seen:
            explicit_bond_seen.add(canon)
            explicit_bonds.append((atom_a, atom_b))

    def append_atom_tokenized(
        conf: _Conformer,
        *,
        chain_id: str,
        asym: int,
        entity: int,
        sym: int,
        res_idx: int,
        res_type: int,
        mol_type_id: int,
        res_name: str,
        lm_row_idx: int,
        lm_pos_val: int,
        uid: int,
    ) -> None:
        tok_indices: list[int] = []
        for name, elem, charge, pos in zip(
            conf.atoms, conf.elements, conf.charges, conf.positions, strict=True
        ):
            tok_idx = len(tok_residue)
            atom_idx = len(atom_pos)
            tok_indices.append(tok_idx)
            tok_residue.append(res_idx)
            tok_asym.append(asym)
            tok_entity.append(entity)
            tok_sym.append(sym)
            tok_res_type.append(res_type)
            tok_mol_type.append(mol_type_id)
            tok_center_atom.append(atom_idx)
            tok_rep_atom.append(atom_idx)
            tok_lm_row.append(lm_row_idx)
            tok_lm_pos.append(lm_pos_val)

            atom_pos.append(pos)
            atom_elem.append(elem)
            atom_charge.append(float(charge))
            atom_chars.append(encode_atom_name(name))
            atom_uid.append(uid)
            atom_tok.append(tok_idx)
            atom_names.append(name)
            atom_res_names.append(res_name)
            atom_res_idx.append(res_idx)
            atom_chain_idx.append(asym)
            atom_is_hetatm.append(True)
            atom_lookup[(chain_id, res_idx, name)] = (atom_idx, tok_idx)
        residue_tokens.setdefault((chain_id, res_idx), []).extend(tok_indices)
        for u, v in conf.bonds:
            record_token_bond(tok_indices[u], tok_indices[v])

    next_uid = 0
    for asym, entry in enumerate(expanded):
        cid = entry.chain_id
        chain_ids.append(cid)
        chain_to_asym[cid] = asym
        chain_residues[cid] = set()
        if isinstance(entry.spec, PolymerSpec):
            poly = entry.spec
            mol_enum = _MOL_TYPE_TO_ENUM[poly.mol_type]
            mol_type_id = int(mol_enum)
            chain_mol_types.append(mol_type_id)
            sequences.append(poly.sequence)
            mod_map = {m.position: m.ccd for m in poly.modifications}
            if mol_enum == MolType.PROTEIN:
                lm_row_idx = len(lm_rows)
                lm_seq = "".join("X" if i in mod_map else c for i, c in enumerate(poly.sequence))
                lm_rows.append(_lm_row(lm_seq))
                unk_type = UNK_RES_TYPE
            elif mol_enum == MolType.RNA:
                lm_row_idx = 0
                unk_type = UNK_RNA_RES_TYPE
            else:
                lm_row_idx = 0
                unk_type = UNK_DNA_RES_TYPE

            for res_idx, letter in enumerate(poly.sequence):
                chain_residues[cid].add(res_idx)
                uid = next_uid
                next_uid += 1
                lm_pos_val = res_idx + 1 if mol_enum == MolType.PROTEIN else 0
                if res_idx in mod_map:
                    conf = ccd_resolver.resolve(mod_map[res_idx])
                    append_atom_tokenized(
                        conf,
                        chain_id=cid,
                        asym=asym,
                        entity=entry.entity_id,
                        sym=entry.sym_id,
                        res_idx=res_idx,
                        res_type=unk_type,
                        mol_type_id=mol_type_id,
                        res_name=conf.name,
                        lm_row_idx=lm_row_idx,
                        lm_pos_val=lm_pos_val,
                        uid=uid,
                    )
                else:
                    if mol_enum == MolType.PROTEIN:
                        code = PROTEIN_1TO3.get(letter, "UNK")
                        res_type = PROTEIN_RES_TYPES[code]
                    elif mol_enum == MolType.RNA:
                        code = _RNA_1TO3.get(letter, "UNK_RNA")
                        res_type = RNA_RES_TYPES[code]
                    else:
                        code = _DNA_1TO3.get(letter, "UNK_DNA")
                        res_type = DNA_RES_TYPES[code]
                    tmpl = table[code]
                    tok_idx = len(tok_residue)
                    offset = len(atom_pos)
                    tok_residue.append(res_idx)
                    tok_asym.append(asym)
                    tok_entity.append(entry.entity_id)
                    tok_sym.append(entry.sym_id)
                    tok_res_type.append(res_type)
                    tok_mol_type.append(mol_type_id)
                    tok_center_atom.append(offset + tmpl.center_atom)
                    tok_rep_atom.append(offset + tmpl.representative_atom)
                    tok_lm_row.append(lm_row_idx)
                    tok_lm_pos.append(lm_pos_val)
                    residue_tokens.setdefault((cid, res_idx), []).append(tok_idx)
                    for name, elem, charge, pos in zip(
                        tmpl.atoms, tmpl.elements, tmpl.charges, tmpl.positions, strict=True
                    ):
                        atom_idx = len(atom_pos)
                        atom_pos.append(pos)
                        atom_elem.append(elem)
                        atom_charge.append(float(charge))
                        atom_chars.append(encode_atom_name(name))
                        atom_uid.append(uid)
                        atom_tok.append(tok_idx)
                        atom_names.append(name)
                        atom_res_names.append(code)
                        atom_res_idx.append(res_idx)
                        atom_chain_idx.append(asym)
                        atom_is_hetatm.append(False)
                        atom_lookup[(cid, res_idx, name.upper())] = (atom_idx, tok_idx)

            # Link modified residues to neighboring polymer residues along the backbone.
            link_atoms = ("C", "N") if mol_enum == MolType.PROTEIN else ("O3'", "P")
            for res_idx in range(1, len(poly.sequence)):
                if (res_idx - 1) in mod_map or res_idx in mod_map:
                    prev_pair = atom_lookup.get((cid, res_idx - 1, link_atoms[0]))
                    curr_pair = atom_lookup.get((cid, res_idx, link_atoms[1]))
                    if prev_pair is not None and curr_pair is not None:
                        record_explicit_bond(prev_pair, curr_pair)
        else:
            lig = entry.spec
            mol_type_id = int(MolType.LIGAND)
            chain_mol_types.append(mol_type_id)
            if lig.ccd is not None:
                sequences.append(lig.ccd)
                conf = ccd_resolver.resolve(lig.ccd)
                res_name = lig.ccd
            else:
                assert lig.smiles is not None
                sequences.append(lig.smiles)
                if lig.smiles not in smiles_cache:
                    smiles_cache[lig.smiles] = _conformer_from_smiles(lig.smiles, name="LIG")
                conf = smiles_cache[lig.smiles]
                res_name = "LIG"
            chain_residues[cid].add(0)
            uid = next_uid
            next_uid += 1
            append_atom_tokenized(
                conf,
                chain_id=cid,
                asym=asym,
                entity=entry.entity_id,
                sym=entry.sym_id,
                res_idx=0,
                res_type=UNK_RES_TYPE,
                mol_type_id=mol_type_id,
                res_name=res_name,
                lm_row_idx=0,
                lm_pos_val=0,
                uid=uid,
            )

    valid_chains = set(chain_ids)
    for bond in spec.bonds:
        pair_a = _resolve_bond_atom(
            bond.chain_a, bond.res_a, bond.atom_a, valid_chains, chain_residues, atom_lookup
        )
        pair_b = _resolve_bond_atom(
            bond.chain_b, bond.res_b, bond.atom_b, valid_chains, chain_residues, atom_lookup
        )
        record_explicit_bond(pair_a, pair_b)

    interactions: InteractionConstraints | None = None
    if spec.sites or spec.contacts:
        site_src: list[int] = []
        site_partner: list[int] = []
        site_group: list[int] = []
        for gid, site in enumerate(spec.sites):
            if site.chain not in chain_to_asym:
                raise ValueError(f"site references unknown chain {site.chain!r}")
            if site.partner_chain not in chain_to_asym:
                raise ValueError(f"site references unknown partner_chain {site.partner_chain!r}")
            partner_asym = chain_to_asym[site.partner_chain]
            res_set = chain_residues[site.chain]
            if site.residue is None:
                if site.atom is not None:
                    if len(res_set) != 1:
                        raise ValueError(
                            f"site on multi-residue chain {site.chain!r} with atom "
                            f"{site.atom!r} must specify residue"
                        )
                    res_idx = next(iter(res_set))
                    hit = atom_lookup.get((site.chain, res_idx, site.atom))
                    if hit is None:
                        raise ValueError(
                            f"site references unknown atom {site.atom!r} at residue {res_idx} "
                            f"on chain {site.chain!r}"
                        )
                    toks = [hit[1]]
                else:
                    toks = [
                        tok_i
                        for res_idx in sorted(res_set)
                        for tok_i in residue_tokens[(site.chain, res_idx)]
                    ]
            else:
                if site.residue not in res_set:
                    raise ValueError(
                        f"site references unknown residue {site.residue} on chain {site.chain!r}"
                    )
                if site.atom is not None:
                    hit = atom_lookup.get((site.chain, site.residue, site.atom))
                    if hit is None:
                        raise ValueError(
                            f"site references unknown atom {site.atom!r} at residue "
                            f"{site.residue} on chain {site.chain!r}"
                        )
                    toks = [hit[1]]
                else:
                    toks = list(residue_tokens[(site.chain, site.residue)])
            for tok_i in toks:
                site_src.append(tok_i)
                site_partner.append(partner_asym)
                site_group.append(gid)

        contact_a: list[int] = []
        contact_b: list[int] = []

        def resolve_contact_tok(chain_id: str, res_idx: int, atom_name: str | None) -> int:
            if chain_id not in chain_to_asym:
                raise ValueError(f"contact references unknown chain {chain_id!r}")
            if res_idx not in chain_residues[chain_id]:
                raise ValueError(
                    f"contact references unknown residue {res_idx} on chain {chain_id!r}"
                )
            if atom_name is not None:
                hit = atom_lookup.get((chain_id, res_idx, atom_name))
                if hit is None:
                    raise ValueError(
                        f"contact references unknown atom {atom_name!r} at residue {res_idx} "
                        f"on chain {chain_id!r}"
                    )
                return hit[1]
            toks = residue_tokens[(chain_id, res_idx)]
            if len(toks) != 1:
                raise ValueError(
                    f"contact at residue {res_idx} on chain {chain_id!r} spans {len(toks)} "
                    "atom tokens; specify an atom name"
                )
            return toks[0]

        for contact in spec.contacts:
            contact_a.append(resolve_contact_tok(contact.chain_a, contact.res_a, contact.atom_a))
            contact_b.append(resolve_contact_tok(contact.chain_b, contact.res_b, contact.atom_b))

        interactions = InteractionConstraints(
            site_src_tokens=torch.tensor([site_src], dtype=torch.long),
            site_partner_asym=torch.tensor([site_partner], dtype=torch.long),
            site_mask=torch.ones((1, len(site_src)), dtype=torch.bool),
            site_group_id=torch.tensor([site_group], dtype=torch.long),
            contact_tok_a=torch.tensor([contact_a], dtype=torch.long),
            contact_tok_b=torch.tensor([contact_b], dtype=torch.long),
            contact_mask=torch.ones((1, len(contact_a)), dtype=torch.bool),
        )

    n_tokens = len(tok_residue)
    L = n_tokens if pad_tokens_to is None else pad_tokens_to
    if n_tokens > L:
        raise ValueError(f"pad_tokens_to={pad_tokens_to} < token count {n_tokens}")
    n_atoms = len(atom_pos)
    A = -(-max(n_atoms, 1) // atom_pad_multiple) * atom_pad_multiple

    def tok(values: list[int], dtype: torch.dtype = torch.long) -> Tensor:
        t = torch.zeros(1, L, dtype=dtype)
        if n_tokens:
            t[0, :n_tokens] = torch.tensor(values, dtype=dtype)
        return t

    def atoms(values: list[Any], dtype: torch.dtype, trailing: tuple[int, ...] = ()) -> Tensor:
        t = torch.zeros(1, A, *trailing, dtype=dtype)
        if n_atoms:
            if isinstance(values[0], torch.Tensor):
                t[0, :n_atoms] = torch.stack(values)
            else:
                t[0, :n_atoms] = torch.tensor(values, dtype=dtype)
        return t

    lm_ids, lm_mask = _pad_lm_rows(lm_rows)
    token_mask = torch.zeros(1, L, dtype=torch.bool)
    token_mask[0, :n_tokens] = True
    atom_mask = torch.zeros(1, A, dtype=torch.bool)
    atom_mask[0, :n_atoms] = True

    sorted_bonds = sorted(token_bond_set)
    if sorted_bonds:
        tb_src = torch.tensor([[u for u, _ in sorted_bonds]], dtype=torch.long)
        tb_dst = torch.tensor([[v for _, v in sorted_bonds]], dtype=torch.long)
        tb_mask = torch.ones((1, len(sorted_bonds)), dtype=torch.bool)
    else:
        tb_src = torch.zeros((1, 0), dtype=torch.long)
        tb_dst = torch.zeros((1, 0), dtype=torch.long)
        tb_mask = torch.zeros((1, 0), dtype=torch.bool)

    features = FoldFeatures(
        token_index=tok(list(range(n_tokens))),
        residue_index=tok(tok_residue),
        asym_id=tok(tok_asym),
        entity_id=tok(tok_entity),
        sym_id=tok(tok_sym),
        res_type=tok(tok_res_type),
        mol_type=tok(tok_mol_type),
        token_mask=token_mask,
        center_atom_idx=tok(tok_center_atom),
        distogram_atom_idx=tok(tok_rep_atom),
        ref_pos=atoms(atom_pos, torch.float32, (3,)),
        ref_element=atoms(atom_elem, torch.long),
        ref_charge=atoms(atom_charge, torch.float32),
        ref_atom_name_chars=atoms([list(c) for c in atom_chars], torch.long, (4,)),
        ref_space_uid=atoms(atom_uid, torch.long),
        atom_mask=atom_mask,
        atom_to_token=atoms(atom_tok, torch.long),
        lm_input_ids=lm_ids,
        lm_attention_mask=lm_mask,
        lm_rows=tok(tok_lm_row),
        lm_positions=tok(tok_lm_pos),
        token_bonds_src=tb_src,
        token_bonds_dst=tb_dst,
        token_bonds_mask=tb_mask,
        chain_ids=list(chain_ids),
        interactions=interactions,
    )

    return InferenceComplex(
        features=features,
        chain_ids=chain_ids,
        chain_mol_types=chain_mol_types,
        sequences=sequences,
        atom_names=atom_names,
        atom_elements=atom_elem,
        atom_residue_names=atom_res_names,
        atom_residue_index=torch.tensor(atom_res_idx, dtype=torch.long),
        atom_chain_index=torch.tensor(atom_chain_idx, dtype=torch.long),
        atom_is_hetatm=atom_is_hetatm,
        explicit_bonds=explicit_bonds,
    )
