"""Shared Parquet schemas, dataclasses, and constants for wwPDB fold curation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pyarrow as pa

AF3_CRYSTALLIZATION_AIDS: frozenset[str] = frozenset(
    {
        "SO4",
        "GOL",
        "EDO",
        "PEG",
        "PGE",
        "PG4",
        "1PE",
        "P6G",
        "DMS",
        "ACT",
        "FMT",
        "MPD",
        "TRS",
        "EPE",
        "MES",
        "CIT",
        "TAR",
        "NO3",
        "PO4",
        "EOH",
        "IPA",
        "BME",
        "DTT",
        "BTB",
        "HED",
        "MTE",
        "POP",
        "ACY",
        "FLC",
        "MLA",
        "OXL",
        "PYR",
        "SGM",
        "TLA",
        "UNL",
        "UNX",
    }
)

ALLOWED_EXPERIMENTAL_METHODS: frozenset[str] = frozenset(
    {
        "X-RAY DIFFRACTION",
        "ELECTRON MICROSCOPY",
        "NEUTRON DIFFRACTION",
        "ELECTRON CRYSTALLOGRAPHY",
    }
)

COORD_METAL_ELEMENTS: frozenset[str] = frozenset(
    {"ZN", "MG", "MN", "FE", "CA", "CU", "CO", "NI", "K", "NA"}
)

COUNTERION_EXCLUDE_CCDS: frozenset[str] = frozenset({"CL", "BR", "IOD"})

PROVENANCE_FIELDS: tuple[pa.Field, ...] = (
    pa.field("source_dataset", pa.string()),
    pa.field("release_date", pa.string()),
    pa.field("resolution", pa.float32()),
    pa.field("method", pa.string()),
)

CCD_INDEX_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("code", pa.string(), nullable=False),
        pa.field("chem_type", pa.string(), nullable=False),
        pa.field("is_saccharide", pa.bool_(), nullable=False),
        pa.field("parent_comp_id", pa.string(), nullable=True),
        pa.field("smiles", pa.string(), nullable=True),
        pa.field("valid", pa.bool_(), nullable=False),
        pa.field("atom_names", pa.list_(pa.string()), nullable=False),
        pa.field("atom_elements", pa.list_(pa.uint8()), nullable=False),
        pa.field("atom_charges", pa.list_(pa.int8()), nullable=False),
        pa.field("leaving_flags", pa.list_(pa.bool_()), nullable=False),
        pa.field("bonds_src", pa.list_(pa.int32()), nullable=False),
        pa.field("bonds_dst", pa.list_(pa.int32()), nullable=False),
        pa.field("bonds_order", pa.list_(pa.uint8()), nullable=False),
        pa.field("ref_pos", pa.list_(pa.float32()), nullable=False),
        pa.field("fp_bytes", pa.binary(), nullable=False),
        pa.field("sym_perms", pa.list_(pa.int32()), nullable=True),
        pa.field("sym_n_perms", pa.int32(), nullable=False),
    ]
)

ASSEMBLY_META_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("pdb_id", pa.string(), nullable=False),
        pa.field("part_file", pa.string(), nullable=False),
        pa.field("part_row", pa.int32(), nullable=False),
        pa.field("release_date", pa.string(), nullable=True),
        pa.field("resolution", pa.float32(), nullable=True),
        pa.field("method", pa.string(), nullable=True),
        pa.field("num_chains", pa.int32(), nullable=False),
        pa.field("num_tokens", pa.int32(), nullable=False),
        pa.field("num_atoms", pa.int32(), nullable=False),
        pa.field("chain_ids", pa.list_(pa.string()), nullable=False),
        pa.field("chain_author_ids", pa.list_(pa.string()), nullable=False),
        pa.field("chain_mol_types", pa.list_(pa.uint8()), nullable=False),
        pa.field("chain_sequences", pa.list_(pa.string()), nullable=False),
        pa.field("chain_entity_keys", pa.list_(pa.string()), nullable=False),
        pa.field("chain_has_modres", pa.list_(pa.bool_()), nullable=False),
        pa.field("chain_resolved_frac", pa.list_(pa.float32()), nullable=False),
        pa.field("chain_backbone_resolved_frac", pa.list_(pa.float32()), nullable=False),
        pa.field("chain_long_range_contacts", pa.list_(pa.int32()), nullable=False),
        pa.field("ligand_chain_ids", pa.list_(pa.string()), nullable=False),
        pa.field("ligand_ccds", pa.list_(pa.string()), nullable=False),
        pa.field("ligand_heavy_atoms", pa.list_(pa.int32()), nullable=False),
        pa.field("ligand_is_saccharide", pa.list_(pa.bool_()), nullable=False),
        pa.field("contacting_pairs_a", pa.list_(pa.string()), nullable=False),
        pa.field("contacting_pairs_b", pa.list_(pa.string()), nullable=False),
        pa.field("contacting_pairs_n", pa.list_(pa.int32()), nullable=False),
        pa.field("is_sabdab_entry", pa.bool_(), nullable=False),
        pa.field("sabdab_h_asyms", pa.list_(pa.string()), nullable=False),
        pa.field("sabdab_l_asyms", pa.list_(pa.string()), nullable=False),
        pa.field("sabdab_ag_asyms_csv", pa.list_(pa.string()), nullable=False),
        pa.field("cdrh3_seqs", pa.list_(pa.string()), nullable=False),
    ]
)

DISTILL_EXTRA_META_FIELDS: tuple[pa.Field, ...] = (
    pa.field("source_dataset", pa.string(), nullable=False),
    pa.field("mean_plddt", pa.float32(), nullable=False),
    pa.field("plddt70_frac", pa.float32(), nullable=False),
    pa.field("chain_mean_plddt", pa.list_(pa.float32()), nullable=False),
    pa.field("chain_plddt70_frac", pa.list_(pa.float32()), nullable=False),
)

DISTILL_META_SCHEMA: pa.Schema = pa.schema([*ASSEMBLY_META_SCHEMA, *DISTILL_EXTRA_META_FIELDS])

ASSIGNMENT_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("pdb_id", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("cohort", pa.string(), nullable=False),
        pa.field("sampling_weight", pa.float32(), nullable=False),
        pa.field("scored_ligand_chains", pa.list_(pa.string()), nullable=False),
        pa.field("ab_ag_keep_chains", pa.list_(pa.string()), nullable=False),
        pa.field("strict_unseen_both_chains", pa.bool_(), nullable=False),
        pa.field("unseen_antigen_40", pa.bool_(), nullable=False),
    ]
)


@dataclass(frozen=True, slots=True)
class CCDEntry:
    """Indexed heavy-atom topology, reference conformer, fingerprint, and symmetries for a CCD."""

    code: str
    chem_type: str
    is_saccharide: bool
    parent_comp_id: str | None
    smiles: str | None
    valid: bool
    atom_names: tuple[str, ...]
    atom_elements: tuple[int, ...]
    atom_charges: tuple[int, ...]
    leaving_flags: tuple[bool, ...]
    bonds_src: tuple[int, ...]
    bonds_dst: tuple[int, ...]
    bonds_order: tuple[int, ...]
    ref_pos: tuple[float, ...]
    fp_bytes: bytes
    sym_perms: tuple[int, ...] | None
    sym_n_perms: int

    def to_arrow_dict(self) -> dict[str, Any]:
        """Convert this entry into a row dict matching ``CCD_INDEX_SCHEMA``."""
        return {
            "code": self.code,
            "chem_type": self.chem_type,
            "is_saccharide": self.is_saccharide,
            "parent_comp_id": self.parent_comp_id,
            "smiles": self.smiles,
            "valid": self.valid,
            "atom_names": list(self.atom_names),
            "atom_elements": list(self.atom_elements),
            "atom_charges": list(self.atom_charges),
            "leaving_flags": list(self.leaving_flags),
            "bonds_src": list(self.bonds_src),
            "bonds_dst": list(self.bonds_dst),
            "bonds_order": list(self.bonds_order),
            "ref_pos": list(self.ref_pos),
            "fp_bytes": self.fp_bytes,
            "sym_perms": None if self.sym_perms is None else list(self.sym_perms),
            "sym_n_perms": self.sym_n_perms,
        }


@dataclass(frozen=True, slots=True)
class AssemblyMeta:
    """Per-assembly metadata extracted during wwPDB curation Stage 2."""

    id: str
    pdb_id: str
    part_file: str
    part_row: int
    release_date: str | None
    resolution: float | None
    method: str | None
    num_chains: int
    num_tokens: int
    num_atoms: int
    chain_ids: tuple[str, ...]
    chain_author_ids: tuple[str, ...]
    chain_mol_types: tuple[int, ...]
    chain_sequences: tuple[str, ...]
    chain_entity_keys: tuple[str, ...]
    chain_has_modres: tuple[bool, ...]
    chain_resolved_frac: tuple[float, ...]
    chain_backbone_resolved_frac: tuple[float, ...]
    chain_long_range_contacts: tuple[int, ...]
    ligand_chain_ids: tuple[str, ...]
    ligand_ccds: tuple[str, ...]
    ligand_heavy_atoms: tuple[int, ...]
    ligand_is_saccharide: tuple[bool, ...]
    contacting_pairs_a: tuple[str, ...]
    contacting_pairs_b: tuple[str, ...]
    contacting_pairs_n: tuple[int, ...]
    is_sabdab_entry: bool
    sabdab_h_asyms: tuple[str, ...]
    sabdab_l_asyms: tuple[str, ...]
    sabdab_ag_asyms_csv: tuple[str, ...]
    cdrh3_seqs: tuple[str, ...]

    @property
    def sabdab_ab_pairs(self) -> list[tuple[str, str | None, tuple[str, ...]]]:
        """Return ``(heavy_asym, light_asym_or_none, antigen_asyms)`` tuples for SAbDab rows."""
        pairs: list[tuple[str, str | None, tuple[str, ...]]] = []
        for h_asym, l_asym, ag_csv in zip(
            self.sabdab_h_asyms, self.sabdab_l_asyms, self.sabdab_ag_asyms_csv, strict=True
        ):
            ag_asyms = tuple(part.strip() for part in ag_csv.split(",") if part.strip())
            pairs.append((h_asym, l_asym or None, ag_asyms))
        return pairs

    def to_arrow_dict(self) -> dict[str, Any]:
        """Convert this record into a row dict matching ``ASSEMBLY_META_SCHEMA``."""
        return {
            "id": self.id,
            "pdb_id": self.pdb_id,
            "part_file": self.part_file,
            "part_row": self.part_row,
            "release_date": self.release_date,
            "resolution": self.resolution,
            "method": self.method,
            "num_chains": self.num_chains,
            "num_tokens": self.num_tokens,
            "num_atoms": self.num_atoms,
            "chain_ids": list(self.chain_ids),
            "chain_author_ids": list(self.chain_author_ids),
            "chain_mol_types": list(self.chain_mol_types),
            "chain_sequences": list(self.chain_sequences),
            "chain_entity_keys": list(self.chain_entity_keys),
            "chain_has_modres": list(self.chain_has_modres),
            "chain_resolved_frac": list(self.chain_resolved_frac),
            "chain_backbone_resolved_frac": list(self.chain_backbone_resolved_frac),
            "chain_long_range_contacts": list(self.chain_long_range_contacts),
            "ligand_chain_ids": list(self.ligand_chain_ids),
            "ligand_ccds": list(self.ligand_ccds),
            "ligand_heavy_atoms": list(self.ligand_heavy_atoms),
            "ligand_is_saccharide": list(self.ligand_is_saccharide),
            "contacting_pairs_a": list(self.contacting_pairs_a),
            "contacting_pairs_b": list(self.contacting_pairs_b),
            "contacting_pairs_n": list(self.contacting_pairs_n),
            "is_sabdab_entry": self.is_sabdab_entry,
            "sabdab_h_asyms": list(self.sabdab_h_asyms),
            "sabdab_l_asyms": list(self.sabdab_l_asyms),
            "sabdab_ag_asyms_csv": list(self.sabdab_ag_asyms_csv),
            "cdrh3_seqs": list(self.cdrh3_seqs),
        }
