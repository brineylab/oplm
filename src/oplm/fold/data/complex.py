"""``MolecularComplex``: flat all-atom representation and self-contained Parquet contract.

Atoms and tokens are flat arrays in ``ReferenceConformers`` heavy-atom template order, derived
deterministically from chain sequences when reading rows. ``STRUCTURE_SCHEMA`` is the canonical
9-column Parquet row contract shared by training shards and monomer evaluation sets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pyarrow as pa

from oplm.fold.data.ccd import (
    PROTEIN_1TO3,
    PROTEIN_RES_TYPES,
    RES_TYPE_TO_CODE,
    ReferenceConformers,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = [
    "STRUCTURE_SCHEMA",
    "ChainInfo",
    "MolecularComplex",
    "complex_to_row",
    "from_chains_and_atoms",
    "row_to_complex",
    "rows_to_table",
]


@dataclass(frozen=True)
class ChainInfo:
    """One protein polymer chain: identity, entity/symmetry copy, and its full sequence."""

    chain_id: str
    entity_id: int
    sym_id: int
    sequence: str  # one letter per residue, X for unknown


@dataclass
class MolecularComplex:
    """Flat atoms, flat tokens, and chains derived from sequences + ``ReferenceConformers``."""

    id: str
    is_distillation: bool
    atom_coords: np.ndarray  # (A, 3) float32; zeros where unresolved
    atom_resolved: np.ndarray  # (A,) bool
    atom_plddt: np.ndarray  # (A,) float32 confidence in [0, 1]
    atom_to_token: np.ndarray  # (A,) int32
    token_res_type: np.ndarray  # (L,) int8 (PROTEIN_RES_TYPES values)
    token_asym_id: np.ndarray  # (L,) int32 index into ``chains``
    token_entity_id: np.ndarray  # (L,) int32
    token_sym_id: np.ndarray  # (L,) int32
    token_residue_index: np.ndarray  # (L,) int32, 0-based within the chain sequence
    token_center_atom: np.ndarray  # (L,) int32 flat atom index (CA)
    token_rep_atom: np.ndarray  # (L,) int32 flat atom index (CB; CA for GLY and UNK)
    token_atom_start: np.ndarray  # (L,) int32
    token_atom_count: np.ndarray  # (L,) int32
    chains: list[ChainInfo]

    @property
    def num_atoms(self) -> int:
        return int(self.atom_to_token.shape[0])

    @property
    def num_tokens(self) -> int:
        return int(self.token_res_type.shape[0])

    def chain_tokens(self, chain: int) -> np.ndarray:
        """Token indices of chain ``chain`` (an index into ``chains``), ascending."""
        return np.flatnonzero(self.token_asym_id == chain)

    def atom_names(self, conformers: ReferenceConformers | None = None) -> list[str]:
        """Flat heavy-atom names in model template order across all tokens."""
        table = conformers or ReferenceConformers.load()
        names: list[str] = []
        for rt in self.token_res_type:
            names.extend(table[RES_TYPE_TO_CODE[int(rt)]].atoms)
        return names

    def select_tokens(self, tokens: np.ndarray) -> MolecularComplex:
        """Return the sub-complex of ``tokens`` with atoms remapped and chains compacted.

        Residue indices, entity ids, symmetry ids, and chain identities are preserved;
        ``token_asym_id`` is renumbered densely over the chains that remain, in their original
        order.
        """
        tokens = np.unique(np.asarray(tokens, dtype=np.int64))
        if tokens.size == 0:
            return MolecularComplex(
                id=self.id,
                is_distillation=self.is_distillation,
                atom_coords=np.zeros((0, 3), dtype=np.float32),
                atom_resolved=np.zeros(0, dtype=np.bool_),
                atom_plddt=np.zeros(0, dtype=np.float32),
                atom_to_token=np.zeros(0, dtype=np.int32),
                token_res_type=np.zeros(0, dtype=np.int8),
                token_asym_id=np.zeros(0, dtype=np.int32),
                token_entity_id=np.zeros(0, dtype=np.int32),
                token_sym_id=np.zeros(0, dtype=np.int32),
                token_residue_index=np.zeros(0, dtype=np.int32),
                token_center_atom=np.zeros(0, dtype=np.int32),
                token_rep_atom=np.zeros(0, dtype=np.int32),
                token_atom_start=np.zeros(0, dtype=np.int32),
                token_atom_count=np.zeros(0, dtype=np.int32),
                chains=[],
            )
        counts = self.token_atom_count[tokens].astype(np.int32)
        atom_idx = np.concatenate(
            [
                np.arange(s, s + c, dtype=np.int64)
                for s, c in zip(self.token_atom_start[tokens], counts, strict=True)
            ]
        )
        starts = np.cumsum(counts, dtype=np.int32) - counts
        present = np.unique(self.token_asym_id[tokens])
        asym_map = np.full(len(self.chains), -1, dtype=np.int32)
        asym_map[present] = np.arange(present.size, dtype=np.int32)
        atom_map = np.full(self.num_atoms, -1, dtype=np.int64)
        atom_map[atom_idx] = np.arange(atom_idx.size)
        return MolecularComplex(
            id=self.id,
            is_distillation=self.is_distillation,
            atom_coords=self.atom_coords[atom_idx],
            atom_resolved=self.atom_resolved[atom_idx],
            atom_plddt=self.atom_plddt[atom_idx],
            atom_to_token=np.repeat(np.arange(tokens.size, dtype=np.int32), counts),
            token_res_type=self.token_res_type[tokens],
            token_asym_id=asym_map[self.token_asym_id[tokens]],
            token_entity_id=self.token_entity_id[tokens],
            token_sym_id=self.token_sym_id[tokens],
            token_residue_index=self.token_residue_index[tokens],
            token_center_atom=atom_map[self.token_center_atom[tokens]].astype(np.int32),
            token_rep_atom=atom_map[self.token_rep_atom[tokens]].astype(np.int32),
            token_atom_start=starts,
            token_atom_count=counts,
            chains=[self.chains[int(c)] for c in present],
        )


STRUCTURE_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("is_distillation", pa.bool_()),
        ("chain_ids", pa.list_(pa.string())),
        ("entity_ids", pa.list_(pa.int32())),
        ("sym_ids", pa.list_(pa.int32())),
        ("sequences", pa.list_(pa.string())),
        ("atom_coords", pa.list_(pa.float32())),  # flattened (A * 3) in template order
        ("atom_resolved", pa.list_(pa.bool_())),  # (A,)
        ("atom_plddt", pa.list_(pa.float32())),  # nullable (A,) in [0, 1]
    ]
)


def from_chains_and_atoms(
    id: str,
    chains: Sequence[ChainInfo],
    atom_coords: np.ndarray,
    atom_resolved: np.ndarray,
    *,
    atom_plddt: np.ndarray | None = None,
    is_distillation: bool = False,
    conformers: ReferenceConformers | None = None,
) -> MolecularComplex:
    """Build a :class:`MolecularComplex` by deriving token/atom spans from ``chains``.

    Raises:
        ValueError: ``atom_coords``, ``atom_resolved``, or ``atom_plddt`` length disagrees with
            the total heavy-atom count implied by ``chains`` and ``ReferenceConformers``.
    """
    table = conformers or ReferenceConformers.load()
    res_types: list[int] = []
    asym_ids: list[int] = []
    entity_ids: list[int] = []
    sym_ids: list[int] = []
    residue_indices: list[int] = []
    center_atoms: list[int] = []
    rep_atoms: list[int] = []
    atom_starts: list[int] = []
    atom_counts: list[int] = []
    offset = 0
    for asym, ch in enumerate(chains):
        for res_i, letter in enumerate(ch.sequence):
            code = PROTEIN_1TO3.get(letter, "UNK")
            tmpl = table[code]
            res_types.append(PROTEIN_RES_TYPES[code])
            asym_ids.append(asym)
            entity_ids.append(ch.entity_id)
            sym_ids.append(ch.sym_id)
            residue_indices.append(res_i)
            center_atoms.append(offset + tmpl.center_atom)
            rep_atoms.append(offset + tmpl.representative_atom)
            atom_starts.append(offset)
            atom_counts.append(tmpl.num_atoms)
            offset += tmpl.num_atoms

    coords = np.asarray(atom_coords, dtype=np.float32)
    if coords.ndim == 1:
        if coords.size != offset * 3:
            raise ValueError(
                f"{id}: atom_coords has {coords.size} floats, expected {offset * 3} "
                f"({offset} atoms)"
            )
        coords = coords.reshape(offset, 3)
    elif coords.shape != (offset, 3):
        raise ValueError(f"{id}: atom_coords shape {coords.shape}, expected ({offset}, 3)")

    resolved = np.asarray(atom_resolved, dtype=np.bool_)
    if resolved.shape != (offset,):
        raise ValueError(f"{id}: atom_resolved shape {resolved.shape}, expected ({offset},)")

    if atom_plddt is None:
        plddt = resolved.astype(np.float32)
    else:
        plddt = np.asarray(atom_plddt, dtype=np.float32)
        if plddt.shape != (offset,):
            raise ValueError(f"{id}: atom_plddt shape {plddt.shape}, expected ({offset},)")

    counts_arr = np.asarray(atom_counts, dtype=np.int32)
    return MolecularComplex(
        id=str(id),
        is_distillation=bool(is_distillation),
        atom_coords=coords,
        atom_resolved=resolved,
        atom_plddt=plddt,
        atom_to_token=np.repeat(np.arange(len(res_types), dtype=np.int32), counts_arr),
        token_res_type=np.asarray(res_types, dtype=np.int8),
        token_asym_id=np.asarray(asym_ids, dtype=np.int32),
        token_entity_id=np.asarray(entity_ids, dtype=np.int32),
        token_sym_id=np.asarray(sym_ids, dtype=np.int32),
        token_residue_index=np.asarray(residue_indices, dtype=np.int32),
        token_center_atom=np.asarray(center_atoms, dtype=np.int32),
        token_rep_atom=np.asarray(rep_atoms, dtype=np.int32),
        token_atom_start=np.asarray(atom_starts, dtype=np.int32),
        token_atom_count=counts_arr,
        chains=list(chains),
    )


def _default_entity_and_sym(sequences: Sequence[str]) -> tuple[list[int], list[int]]:
    entities: dict[str, int] = {}
    copies: dict[int, int] = {}
    entity_ids: list[int] = []
    sym_ids: list[int] = []
    for seq in sequences:
        ent = entities.setdefault(seq, len(entities))
        sym = copies.get(ent, 0)
        copies[ent] = sym + 1
        entity_ids.append(ent)
        sym_ids.append(sym)
    return entity_ids, sym_ids


def complex_to_row(c: MolecularComplex) -> dict[str, object]:
    """Serialize ``c`` into one :data:`STRUCTURE_SCHEMA` row dictionary."""
    return {
        "id": c.id,
        "is_distillation": bool(c.is_distillation),
        "chain_ids": [ch.chain_id for ch in c.chains],
        "entity_ids": [int(ch.entity_id) for ch in c.chains],
        "sym_ids": [int(ch.sym_id) for ch in c.chains],
        "sequences": [ch.sequence for ch in c.chains],
        "atom_coords": c.atom_coords.astype(np.float32).reshape(-1),
        "atom_resolved": c.atom_resolved.astype(np.bool_),
        "atom_plddt": c.atom_plddt.astype(np.float32),
    }


def rows_to_table(rows: Sequence[Mapping[str, object]]) -> pa.Table:
    """Assemble rows from :func:`complex_to_row` into a table with :data:`STRUCTURE_SCHEMA`."""
    columns = [pa.array([row[f.name] for row in rows], type=f.type) for f in STRUCTURE_SCHEMA]
    return pa.Table.from_arrays(columns, schema=STRUCTURE_SCHEMA)


def row_to_complex(
    row: Mapping[str, Any], *, conformers: ReferenceConformers | None = None
) -> MolecularComplex:
    """Rebuild a :class:`MolecularComplex` from one ``Table.to_pylist()`` row.

    Optional/nullable columns ``is_distillation``, ``entity_ids``, ``sym_ids``, and ``atom_plddt``
    fall back to experimental defaults when absent or ``None``.

    Raises:
        ValueError: Required columns are missing or null, chain metadata lists disagree in length,
            or atom arrays disagree with the heavy-atom count implied by ``sequences``.
    """
    for key in ("id", "chain_ids", "sequences", "atom_coords", "atom_resolved"):
        if key not in row or row[key] is None:
            raise ValueError(f"missing or null required column {key!r}")
    entry_id = str(row["id"])
    chain_ids = cast("list[str]", row["chain_ids"])
    sequences = cast("list[str]", row["sequences"])
    if len(chain_ids) != len(sequences):
        raise ValueError(f"{entry_id}: {len(chain_ids)} chain_ids for {len(sequences)} sequences")
    raw_entities = row.get("entity_ids")
    raw_syms = row.get("sym_ids")
    default_entities, default_syms = _default_entity_and_sym(sequences)
    entity_ids = default_entities if raw_entities is None else [int(x) for x in raw_entities]
    sym_ids = default_syms if raw_syms is None else [int(x) for x in raw_syms]
    if len(entity_ids) != len(sequences) or len(sym_ids) != len(sequences):
        raise ValueError(f"{entry_id}: chain entity_ids/sym_ids length differs from sequences")
    chains = [
        ChainInfo(str(cid), ent, sym, str(seq))
        for cid, ent, sym, seq in zip(chain_ids, entity_ids, sym_ids, sequences, strict=True)
    ]
    raw_plddt = row.get("atom_plddt")
    return from_chains_and_atoms(
        id=entry_id,
        chains=chains,
        atom_coords=np.asarray(row["atom_coords"], dtype=np.float32),
        atom_resolved=np.asarray(row["atom_resolved"], dtype=np.bool_),
        atom_plddt=None if raw_plddt is None else np.asarray(raw_plddt, dtype=np.float32),
        is_distillation=bool(row.get("is_distillation") or False),
        conformers=conformers,
    )
