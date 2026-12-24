"""``MolecularComplex``: pre-tokenized all-atom representation and ``STRUCTURE_SCHEMA`` v2.

All token, atom, reference-conformer, frame, LM-position, and covalent-bond arrays are stored
pre-tokenized in the 32-column Parquet contract ``STRUCTURE_SCHEMA``. Reading rows performs zero
sequence-to-atom derivation.

Optional ligand/glycan symmetry packing: ``sym_group_offsets`` holds flat ``int32`` triplets
``(start, n_atoms, n_perms)`` of length ``3 * G`` for ``G`` symmetric components. For component
``g``, ``sym_atom_groups[start : start + n_perms * n_atoms]`` reshapes to ``(n_perms, n_atoms)``
and stores flat atom indices for each automorphism permutation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pyarrow as pa

from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.vocab import PROTEIN_1TO3, PROTEIN_RES_TYPES, MolType, encode_atom_name

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = [
    "STRUCTURE_SCHEMA",
    "ChainInfo",
    "MolecularComplex",
    "complex_to_row",
    "protein_complex_from_sequences",
    "row_to_complex",
    "rows_to_table",
    "table_row_to_complex",
]


@dataclass(frozen=True)
class ChainInfo:
    """One chain in a biomolecular complex."""

    chain_id: str
    mol_type: int  # MolType value (0..3)
    protein_sequence: str  # 1-letter protein sequence; "" for non-protein chains


@dataclass
class MolecularComplex:
    """Flat pre-tokenized all-atom representation matching ``STRUCTURE_SCHEMA`` v2."""

    id: str
    is_distillation: bool
    token_res_type: np.ndarray  # (L,) int8
    token_mol_type: np.ndarray  # (L,) int8
    token_asym_id: np.ndarray  # (L,) int32 index into ``chains``
    token_entity_id: np.ndarray  # (L,) int32
    token_sym_id: np.ndarray  # (L,) int32
    token_residue_index: np.ndarray  # (L,) int32
    token_center_atom: np.ndarray  # (L,) int32
    token_rep_atom: np.ndarray  # (L,) int32
    token_atom_start: np.ndarray  # (L,) int32
    token_atom_count: np.ndarray  # (L,) int32
    token_frame_atoms: np.ndarray  # (L, 3) int32
    token_frame_valid: np.ndarray  # (L,) bool
    token_lm_pos: np.ndarray  # (L,) int32 (1-based into protein_sequence; -1 if non-protein)
    atom_coords: np.ndarray  # (A, 3) float32; zeros where unresolved
    atom_resolved: np.ndarray  # (A,) bool
    atom_plddt: np.ndarray  # (A,) float32 confidence in [0, 1]
    atom_element: np.ndarray  # (A,) uint8
    atom_charge: np.ndarray  # (A,) int8
    atom_name_chars: np.ndarray  # (A, 4) uint8 (ord(c) - 32)
    atom_ref_pos: np.ndarray  # (A, 3) float32 pre-centered reference conformer coords
    atom_ref_space_uid: np.ndarray  # (A,) int32
    token_bonds_src: np.ndarray  # (E_tok,) int32
    token_bonds_dst: np.ndarray  # (E_tok,) int32
    atom_bonds_src: np.ndarray  # (E_atom,) int32
    atom_bonds_dst: np.ndarray  # (E_atom,) int32
    chains: list[ChainInfo]
    sym_atom_groups: np.ndarray | None = None  # (S,) int32 CSR-packed automorphism perms
    sym_group_offsets: np.ndarray | None = None  # (3 * G,) int32 (start, n_atoms, n_perms)

    @property
    def num_atoms(self) -> int:
        return int(self.atom_coords.shape[0])

    @property
    def num_tokens(self) -> int:
        return int(self.token_res_type.shape[0])

    def chain_tokens(self, chain: int) -> np.ndarray:
        """Token indices of chain ``chain`` (an index into ``chains``), ascending."""
        return np.flatnonzero(self.token_asym_id == chain)

    def atom_names(self) -> list[str]:
        """Decode ``atom_name_chars`` back to stripped atom-name strings."""
        return ["".join(chr(int(c) + 32) for c in row).rstrip() for row in self.atom_name_chars]

    def select_tokens(self, tokens: np.ndarray) -> MolecularComplex:
        """Return the sub-complex of ``tokens`` with atoms, frames, bonds, and sym groups remapped.

        Input token indices are sorted and deduplicated. ``token_asym_id`` is renumbered densely
        over the surviving chains in original order; bonds keep only edges whose endpoints both
        survive; frames whose referenced atoms were dropped are marked invalid; optional
        ``sym_atom_groups`` keeps only components whose atoms all survive.
        """
        tokens = np.unique(np.asarray(tokens, dtype=np.int64))
        if tokens.size == 0:
            return MolecularComplex(
                id=self.id,
                is_distillation=self.is_distillation,
                token_res_type=np.zeros(0, dtype=np.int8),
                token_mol_type=np.zeros(0, dtype=np.int8),
                token_asym_id=np.zeros(0, dtype=np.int32),
                token_entity_id=np.zeros(0, dtype=np.int32),
                token_sym_id=np.zeros(0, dtype=np.int32),
                token_residue_index=np.zeros(0, dtype=np.int32),
                token_center_atom=np.zeros(0, dtype=np.int32),
                token_rep_atom=np.zeros(0, dtype=np.int32),
                token_atom_start=np.zeros(0, dtype=np.int32),
                token_atom_count=np.zeros(0, dtype=np.int32),
                token_frame_atoms=np.zeros((0, 3), dtype=np.int32),
                token_frame_valid=np.zeros(0, dtype=np.bool_),
                token_lm_pos=np.zeros(0, dtype=np.int32),
                atom_coords=np.zeros((0, 3), dtype=np.float32),
                atom_resolved=np.zeros(0, dtype=np.bool_),
                atom_plddt=np.zeros(0, dtype=np.float32),
                atom_element=np.zeros(0, dtype=np.uint8),
                atom_charge=np.zeros(0, dtype=np.int8),
                atom_name_chars=np.zeros((0, 4), dtype=np.uint8),
                atom_ref_pos=np.zeros((0, 3), dtype=np.float32),
                atom_ref_space_uid=np.zeros(0, dtype=np.int32),
                token_bonds_src=np.zeros(0, dtype=np.int32),
                token_bonds_dst=np.zeros(0, dtype=np.int32),
                atom_bonds_src=np.zeros(0, dtype=np.int32),
                atom_bonds_dst=np.zeros(0, dtype=np.int32),
                chains=[],
                sym_atom_groups=None,
                sym_group_offsets=None,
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

        atom_map = np.full(self.num_atoms, -1, dtype=np.int32)
        atom_map[atom_idx] = np.arange(atom_idx.size, dtype=np.int32)
        tok_map = np.full(self.num_tokens, -1, dtype=np.int32)
        tok_map[tokens] = np.arange(tokens.size, dtype=np.int32)

        raw_frame = self.token_frame_atoms[tokens]
        if self.num_atoms > 0:
            in_bounds = (raw_frame >= 0) & (raw_frame < self.num_atoms)
            mapped_frame = np.where(in_bounds, atom_map[np.where(in_bounds, raw_frame, 0)], -1)
            frame_valid = self.token_frame_valid[tokens] & (mapped_frame >= 0).all(axis=1)
            new_frame_atoms = np.where(frame_valid[:, None], mapped_frame, 0).astype(np.int32)
            new_center = atom_map[self.token_center_atom[tokens]]
            new_rep = atom_map[self.token_rep_atom[tokens]]
        else:
            frame_valid = np.zeros(tokens.size, dtype=np.bool_)
            new_frame_atoms = np.zeros((tokens.size, 3), dtype=np.int32)
            new_center = np.zeros(tokens.size, dtype=np.int32)
            new_rep = np.zeros(tokens.size, dtype=np.int32)

        tb_src, tb_dst = _remap_edges(self.token_bonds_src, self.token_bonds_dst, tok_map)
        ab_src, ab_dst = _remap_edges(self.atom_bonds_src, self.atom_bonds_dst, atom_map)
        sym_groups, sym_offsets = _compact_sym_groups(
            self.sym_atom_groups, self.sym_group_offsets, atom_map
        )

        return MolecularComplex(
            id=self.id,
            is_distillation=self.is_distillation,
            token_res_type=self.token_res_type[tokens],
            token_mol_type=self.token_mol_type[tokens],
            token_asym_id=asym_map[self.token_asym_id[tokens]],
            token_entity_id=self.token_entity_id[tokens],
            token_sym_id=self.token_sym_id[tokens],
            token_residue_index=self.token_residue_index[tokens],
            token_center_atom=new_center,
            token_rep_atom=new_rep,
            token_atom_start=starts,
            token_atom_count=counts,
            token_frame_atoms=new_frame_atoms,
            token_frame_valid=frame_valid,
            token_lm_pos=self.token_lm_pos[tokens],
            atom_coords=self.atom_coords[atom_idx],
            atom_resolved=self.atom_resolved[atom_idx],
            atom_plddt=self.atom_plddt[atom_idx],
            atom_element=self.atom_element[atom_idx],
            atom_charge=self.atom_charge[atom_idx],
            atom_name_chars=self.atom_name_chars[atom_idx],
            atom_ref_pos=self.atom_ref_pos[atom_idx],
            atom_ref_space_uid=self.atom_ref_space_uid[atom_idx],
            token_bonds_src=tb_src,
            token_bonds_dst=tb_dst,
            atom_bonds_src=ab_src,
            atom_bonds_dst=ab_dst,
            chains=[self.chains[int(c)] for c in present],
            sym_atom_groups=sym_groups,
            sym_group_offsets=sym_offsets,
        )


def _remap_edges(
    src: np.ndarray, dst: np.ndarray, index_map: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if src.size == 0 or index_map.size == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    src_m = index_map[src]
    dst_m = index_map[dst]
    keep = (src_m >= 0) & (dst_m >= 0)
    return src_m[keep].astype(np.int32), dst_m[keep].astype(np.int32)


def _compact_sym_groups(
    sym_atom_groups: np.ndarray | None,
    sym_group_offsets: np.ndarray | None,
    atom_map: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if sym_atom_groups is None or sym_group_offsets is None or sym_group_offsets.size == 0:
        return None, None
    if sym_group_offsets.size % 3 != 0:
        raise ValueError(
            f"sym_group_offsets length must be a multiple of 3, got {sym_group_offsets.size}"
        )
    kept_groups: list[np.ndarray] = []
    kept_offsets: list[int] = []
    cursor = 0
    for g in range(0, int(sym_group_offsets.size), 3):
        start = int(sym_group_offsets[g])
        n_atoms = int(sym_group_offsets[g + 1])
        n_perms = int(sym_group_offsets[g + 2])
        if start < 0 or n_atoms <= 0 or n_perms <= 0:
            raise ValueError(
                f"invalid sym_group_offsets triplet at {g}: "
                f"(start={start}, n_atoms={n_atoms}, n_perms={n_perms})"
            )
        expected = n_perms * n_atoms
        end = start + expected
        if end > sym_atom_groups.size:
            raise ValueError(
                f"sym_group_offsets triplet at {g} ends at {end}, "
                f"exceeding sym_atom_groups size {sym_atom_groups.size}"
            )
        span = sym_atom_groups[start:end]
        if span.size != expected:
            raise ValueError(
                f"sym_group_offsets triplet at {g} expected {expected} elements, got {span.size}"
            )
        if atom_map.size == 0:
            continue
        if np.any(span < 0) or np.any(span >= atom_map.size):
            continue
        mapped = atom_map[span]
        if np.all(mapped >= 0):
            kept_groups.append(mapped.astype(np.int32))
            kept_offsets.extend((cursor, n_atoms, n_perms))
            cursor += int(mapped.size)
    if not kept_groups:
        return None, None
    return np.concatenate(kept_groups), np.asarray(kept_offsets, dtype=np.int32)


STRUCTURE_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("is_distillation", pa.bool_()),
        ("chain_ids", pa.list_(pa.string())),
        ("chain_mol_types", pa.list_(pa.int8())),
        ("protein_sequences", pa.list_(pa.string())),
        ("token_res_type", pa.list_(pa.int8())),
        ("token_mol_type", pa.list_(pa.int8())),
        ("token_asym_id", pa.list_(pa.int32())),
        ("token_entity_id", pa.list_(pa.int32())),
        ("token_sym_id", pa.list_(pa.int32())),
        ("token_residue_index", pa.list_(pa.int32())),
        ("token_center_atom", pa.list_(pa.int32())),
        ("token_rep_atom", pa.list_(pa.int32())),
        ("token_atom_start", pa.list_(pa.int32())),
        ("token_atom_count", pa.list_(pa.int32())),
        ("token_frame_atoms", pa.list_(pa.int32())),
        ("token_frame_valid", pa.list_(pa.bool_())),
        ("token_lm_pos", pa.list_(pa.int32())),
        ("atom_coords", pa.list_(pa.float32())),
        ("atom_resolved", pa.list_(pa.bool_())),
        ("atom_plddt", pa.list_(pa.float32())),
        ("atom_element", pa.list_(pa.uint8())),
        ("atom_charge", pa.list_(pa.int8())),
        ("atom_name_chars", pa.list_(pa.uint8())),
        ("atom_ref_pos", pa.list_(pa.float32())),
        ("atom_ref_space_uid", pa.list_(pa.int32())),
        ("token_bonds_src", pa.list_(pa.int32())),
        ("token_bonds_dst", pa.list_(pa.int32())),
        ("atom_bonds_src", pa.list_(pa.int32())),
        ("atom_bonds_dst", pa.list_(pa.int32())),
        ("sym_atom_groups", pa.list_(pa.int32())),
        ("sym_group_offsets", pa.list_(pa.int32())),
    ]
)

_REQUIRED_ROW_KEYS = (
    "id",
    "chain_ids",
    "chain_mol_types",
    "protein_sequences",
    "token_res_type",
    "token_mol_type",
    "token_asym_id",
    "token_entity_id",
    "token_sym_id",
    "token_residue_index",
    "token_center_atom",
    "token_rep_atom",
    "token_atom_start",
    "token_atom_count",
    "token_frame_atoms",
    "token_frame_valid",
    "token_lm_pos",
    "atom_coords",
    "atom_resolved",
    "atom_element",
    "atom_charge",
    "atom_name_chars",
    "atom_ref_pos",
    "atom_ref_space_uid",
    "token_bonds_src",
    "token_bonds_dst",
    "atom_bonds_src",
    "atom_bonds_dst",
)


def complex_to_row(c: MolecularComplex) -> dict[str, object]:
    """Serialize ``c`` into one :data:`STRUCTURE_SCHEMA` v2 row dictionary."""
    return {
        "id": c.id,
        "is_distillation": bool(c.is_distillation),
        "chain_ids": [ch.chain_id for ch in c.chains],
        "chain_mol_types": np.asarray([ch.mol_type for ch in c.chains], dtype=np.int8),
        "protein_sequences": [ch.protein_sequence for ch in c.chains],
        "token_res_type": c.token_res_type.astype(np.int8),
        "token_mol_type": c.token_mol_type.astype(np.int8),
        "token_asym_id": c.token_asym_id.astype(np.int32),
        "token_entity_id": c.token_entity_id.astype(np.int32),
        "token_sym_id": c.token_sym_id.astype(np.int32),
        "token_residue_index": c.token_residue_index.astype(np.int32),
        "token_center_atom": c.token_center_atom.astype(np.int32),
        "token_rep_atom": c.token_rep_atom.astype(np.int32),
        "token_atom_start": c.token_atom_start.astype(np.int32),
        "token_atom_count": c.token_atom_count.astype(np.int32),
        "token_frame_atoms": c.token_frame_atoms.astype(np.int32).reshape(-1),
        "token_frame_valid": c.token_frame_valid.astype(np.bool_),
        "token_lm_pos": c.token_lm_pos.astype(np.int32),
        "atom_coords": c.atom_coords.astype(np.float32).reshape(-1),
        "atom_resolved": c.atom_resolved.astype(np.bool_),
        "atom_plddt": c.atom_plddt.astype(np.float32),
        "atom_element": c.atom_element.astype(np.uint8),
        "atom_charge": c.atom_charge.astype(np.int8),
        "atom_name_chars": c.atom_name_chars.astype(np.uint8).reshape(-1),
        "atom_ref_pos": c.atom_ref_pos.astype(np.float32).reshape(-1),
        "atom_ref_space_uid": c.atom_ref_space_uid.astype(np.int32),
        "token_bonds_src": c.token_bonds_src.astype(np.int32),
        "token_bonds_dst": c.token_bonds_dst.astype(np.int32),
        "atom_bonds_src": c.atom_bonds_src.astype(np.int32),
        "atom_bonds_dst": c.atom_bonds_dst.astype(np.int32),
        "sym_atom_groups": (
            None if c.sym_atom_groups is None else c.sym_atom_groups.astype(np.int32)
        ),
        "sym_group_offsets": (
            None if c.sym_group_offsets is None else c.sym_group_offsets.astype(np.int32)
        ),
    }


def rows_to_table(rows: Sequence[Mapping[str, object]]) -> pa.Table:
    """Assemble rows from :func:`complex_to_row` into a table with :data:`STRUCTURE_SCHEMA`."""
    columns = [pa.array([row[f.name] for row in rows], type=f.type) for f in STRUCTURE_SCHEMA]
    return pa.Table.from_arrays(columns, schema=STRUCTURE_SCHEMA)


def row_to_complex(row: Mapping[str, Any]) -> MolecularComplex:
    """Build a :class:`MolecularComplex` directly from one pre-tokenized row dictionary.

    Performs zero sequence-to-atom derivation. Nullable fields ``is_distillation``, ``atom_plddt``,
    ``sym_atom_groups``, and ``sym_group_offsets`` default when absent or ``None``.

    Raises:
        ValueError: Required columns are missing/null or array shapes disagree.
    """
    for key in _REQUIRED_ROW_KEYS:
        if key not in row or row[key] is None:
            raise ValueError(f"missing or null required column {key!r}")

    entry_id = str(row["id"])
    chain_ids = cast("list[str]", row["chain_ids"])
    chain_mol_types = cast("Sequence[int]", row["chain_mol_types"])
    protein_sequences = cast("list[str]", row["protein_sequences"])
    if not (len(chain_ids) == len(chain_mol_types) == len(protein_sequences)):
        raise ValueError(
            f"{entry_id}: chain_ids, chain_mol_types, and protein_sequences lengths disagree"
        )
    chains = [
        ChainInfo(str(cid), int(mt), str(seq))
        for cid, mt, seq in zip(chain_ids, chain_mol_types, protein_sequences, strict=True)
    ]

    token_res_type = np.asarray(row["token_res_type"], dtype=np.int8)
    n_tok = int(token_res_type.shape[0])
    token_mol_type = np.asarray(row["token_mol_type"], dtype=np.int8)
    token_asym_id = np.asarray(row["token_asym_id"], dtype=np.int32)
    token_entity_id = np.asarray(row["token_entity_id"], dtype=np.int32)
    token_sym_id = np.asarray(row["token_sym_id"], dtype=np.int32)
    token_residue_index = np.asarray(row["token_residue_index"], dtype=np.int32)
    token_center_atom = np.asarray(row["token_center_atom"], dtype=np.int32)
    token_rep_atom = np.asarray(row["token_rep_atom"], dtype=np.int32)
    token_atom_start = np.asarray(row["token_atom_start"], dtype=np.int32)
    token_atom_count = np.asarray(row["token_atom_count"], dtype=np.int32)
    token_frame_valid = np.asarray(row["token_frame_valid"], dtype=np.bool_)
    token_lm_pos = np.asarray(row["token_lm_pos"], dtype=np.int32)
    for name, arr in (
        ("token_mol_type", token_mol_type),
        ("token_asym_id", token_asym_id),
        ("token_entity_id", token_entity_id),
        ("token_sym_id", token_sym_id),
        ("token_residue_index", token_residue_index),
        ("token_center_atom", token_center_atom),
        ("token_rep_atom", token_rep_atom),
        ("token_atom_start", token_atom_start),
        ("token_atom_count", token_atom_count),
        ("token_frame_valid", token_frame_valid),
        ("token_lm_pos", token_lm_pos),
    ):
        if arr.shape != (n_tok,):
            raise ValueError(f"{entry_id}: {name} shape {arr.shape}, expected ({n_tok},)")
    frame_flat = np.asarray(row["token_frame_atoms"], dtype=np.int32)
    if frame_flat.shape != (n_tok * 3,) and frame_flat.shape != (n_tok, 3):
        raise ValueError(
            f"{entry_id}: token_frame_atoms size {frame_flat.size}, expected {n_tok * 3}"
        )
    token_frame_atoms = frame_flat.reshape(n_tok, 3)

    atom_resolved = np.asarray(row["atom_resolved"], dtype=np.bool_)
    n_atoms = int(atom_resolved.shape[0])
    coords_flat = np.asarray(row["atom_coords"], dtype=np.float32)
    if coords_flat.shape != (n_atoms * 3,) and coords_flat.shape != (n_atoms, 3):
        raise ValueError(f"{entry_id}: atom_coords size {coords_flat.size}, expected {n_atoms * 3}")
    atom_coords = coords_flat.reshape(n_atoms, 3)

    ref_flat = np.asarray(row["atom_ref_pos"], dtype=np.float32)
    if ref_flat.shape != (n_atoms * 3,) and ref_flat.shape != (n_atoms, 3):
        raise ValueError(f"{entry_id}: atom_ref_pos size {ref_flat.size}, expected {n_atoms * 3}")
    atom_ref_pos = ref_flat.reshape(n_atoms, 3)

    chars_flat = np.asarray(row["atom_name_chars"], dtype=np.uint8)
    if chars_flat.shape != (n_atoms * 4,) and chars_flat.shape != (n_atoms, 4):
        raise ValueError(
            f"{entry_id}: atom_name_chars size {chars_flat.size}, expected {n_atoms * 4}"
        )
    atom_name_chars = chars_flat.reshape(n_atoms, 4)

    raw_plddt = row.get("atom_plddt")
    atom_plddt = (
        atom_resolved.astype(np.float32)
        if raw_plddt is None
        else np.asarray(raw_plddt, dtype=np.float32)
    )
    atom_element = np.asarray(row["atom_element"], dtype=np.uint8)
    atom_charge = np.asarray(row["atom_charge"], dtype=np.int8)
    atom_ref_space_uid = np.asarray(row["atom_ref_space_uid"], dtype=np.int32)
    for name, arr in (
        ("atom_plddt", atom_plddt),
        ("atom_element", atom_element),
        ("atom_charge", atom_charge),
        ("atom_ref_space_uid", atom_ref_space_uid),
    ):
        if arr.shape != (n_atoms,):
            raise ValueError(f"{entry_id}: {name} shape {arr.shape}, expected ({n_atoms},)")

    token_bonds_src = np.asarray(row["token_bonds_src"], dtype=np.int32)
    token_bonds_dst = np.asarray(row["token_bonds_dst"], dtype=np.int32)
    if token_bonds_src.shape != token_bonds_dst.shape:
        raise ValueError(
            f"{entry_id}: token_bonds_src/dst length mismatch "
            f"({token_bonds_src.size} vs {token_bonds_dst.size})"
        )
    atom_bonds_src = np.asarray(row["atom_bonds_src"], dtype=np.int32)
    atom_bonds_dst = np.asarray(row["atom_bonds_dst"], dtype=np.int32)
    if atom_bonds_src.shape != atom_bonds_dst.shape:
        raise ValueError(
            f"{entry_id}: atom_bonds_src/dst length mismatch "
            f"({atom_bonds_src.size} vs {atom_bonds_dst.size})"
        )

    raw_sym_groups = row.get("sym_atom_groups")
    raw_sym_offsets = row.get("sym_group_offsets")
    if (raw_sym_groups is None) != (raw_sym_offsets is None):
        raise ValueError(
            f"{entry_id}: sym_atom_groups and sym_group_offsets must both be set or both be null"
        )
    sym_atom_groups = None if raw_sym_groups is None else np.asarray(raw_sym_groups, dtype=np.int32)
    sym_group_offsets = (
        None if raw_sym_offsets is None else np.asarray(raw_sym_offsets, dtype=np.int32)
    )
    if sym_group_offsets is not None and sym_group_offsets.size % 3 != 0:
        raise ValueError(f"{entry_id}: sym_group_offsets length must be a multiple of 3")

    return MolecularComplex(
        id=entry_id,
        is_distillation=bool(row.get("is_distillation") or False),
        token_res_type=token_res_type,
        token_mol_type=token_mol_type,
        token_asym_id=token_asym_id,
        token_entity_id=token_entity_id,
        token_sym_id=token_sym_id,
        token_residue_index=token_residue_index,
        token_center_atom=token_center_atom,
        token_rep_atom=token_rep_atom,
        token_atom_start=token_atom_start,
        token_atom_count=token_atom_count,
        token_frame_atoms=token_frame_atoms,
        token_frame_valid=token_frame_valid,
        token_lm_pos=token_lm_pos,
        atom_coords=atom_coords,
        atom_resolved=atom_resolved,
        atom_plddt=atom_plddt,
        atom_element=atom_element,
        atom_charge=atom_charge,
        atom_name_chars=atom_name_chars,
        atom_ref_pos=atom_ref_pos,
        atom_ref_space_uid=atom_ref_space_uid,
        token_bonds_src=token_bonds_src,
        token_bonds_dst=token_bonds_dst,
        atom_bonds_src=atom_bonds_src,
        atom_bonds_dst=atom_bonds_dst,
        chains=chains,
        sym_atom_groups=sym_atom_groups,
        sym_group_offsets=sym_group_offsets,
    )


def _arrow_list_numpy(table: pa.Table, name: str, index: int, dtype: np.dtype[Any]) -> np.ndarray:
    scalar = table.column(name)[index]
    if not scalar.is_valid:
        raise ValueError(f"required column {name!r} has null value at row {index}")
    values = cast("pa.ListScalar[Any]", scalar).values
    return np.asarray(values.to_numpy(zero_copy_only=False), dtype=dtype)


def _arrow_optional_list_numpy(
    table: pa.Table, name: str, index: int, dtype: np.dtype[Any]
) -> np.ndarray | None:
    scalar = table.column(name)[index]
    if not scalar.is_valid:
        return None
    values = cast("pa.ListScalar[Any]", scalar).values
    return np.asarray(values.to_numpy(zero_copy_only=False), dtype=dtype)


def table_row_to_complex(table: pa.Table, index: int) -> MolecularComplex:
    """Slice row ``index`` directly from a ``STRUCTURE_SCHEMA`` v2 Arrow table into NumPy arrays.

    Avoids ``Table.to_pylist()`` and performs no sequence-to-atom derivation.

    Raises:
        ValueError: Required ``STRUCTURE_SCHEMA`` columns are missing, or only one of
            ``sym_atom_groups`` / ``sym_group_offsets`` is set.
    """
    names = set(table.schema.names)
    missing = [key for key in _REQUIRED_ROW_KEYS if key not in names]
    if missing:
        raise ValueError(f"missing required STRUCTURE_SCHEMA columns: {', '.join(missing)}")

    f32 = np.dtype(np.float32)
    i32 = np.dtype(np.int32)
    i8 = np.dtype(np.int8)
    u8 = np.dtype(np.uint8)
    b1 = np.dtype(np.bool_)

    entry_id = str(table.column("id")[index].as_py())
    distill_val = (
        table.column("is_distillation")[index].as_py() if "is_distillation" in names else False
    )
    chain_ids = cast("list[str]", table.column("chain_ids")[index].as_py())
    chain_mol_types = _arrow_list_numpy(table, "chain_mol_types", index, i8)
    protein_sequences = cast("list[str]", table.column("protein_sequences")[index].as_py())
    chains = [
        ChainInfo(str(cid), int(mt), str(seq))
        for cid, mt, seq in zip(chain_ids, chain_mol_types, protein_sequences, strict=True)
    ]

    atom_resolved = _arrow_list_numpy(table, "atom_resolved", index, b1)
    raw_plddt = (
        _arrow_optional_list_numpy(table, "atom_plddt", index, f32)
        if "atom_plddt" in names
        else None
    )
    atom_plddt = atom_resolved.astype(np.float32) if raw_plddt is None else raw_plddt
    sym_atom_groups = (
        _arrow_optional_list_numpy(table, "sym_atom_groups", index, i32)
        if "sym_atom_groups" in names
        else None
    )
    sym_group_offsets = (
        _arrow_optional_list_numpy(table, "sym_group_offsets", index, i32)
        if "sym_group_offsets" in names
        else None
    )
    if (sym_atom_groups is None) != (sym_group_offsets is None):
        raise ValueError(
            f"{entry_id}: sym_atom_groups and sym_group_offsets must both be set or both be null"
        )

    return MolecularComplex(
        id=entry_id,
        is_distillation=bool(distill_val or False),
        token_res_type=_arrow_list_numpy(table, "token_res_type", index, i8),
        token_mol_type=_arrow_list_numpy(table, "token_mol_type", index, i8),
        token_asym_id=_arrow_list_numpy(table, "token_asym_id", index, i32),
        token_entity_id=_arrow_list_numpy(table, "token_entity_id", index, i32),
        token_sym_id=_arrow_list_numpy(table, "token_sym_id", index, i32),
        token_residue_index=_arrow_list_numpy(table, "token_residue_index", index, i32),
        token_center_atom=_arrow_list_numpy(table, "token_center_atom", index, i32),
        token_rep_atom=_arrow_list_numpy(table, "token_rep_atom", index, i32),
        token_atom_start=_arrow_list_numpy(table, "token_atom_start", index, i32),
        token_atom_count=_arrow_list_numpy(table, "token_atom_count", index, i32),
        token_frame_atoms=_arrow_list_numpy(table, "token_frame_atoms", index, i32).reshape(-1, 3),
        token_frame_valid=_arrow_list_numpy(table, "token_frame_valid", index, b1),
        token_lm_pos=_arrow_list_numpy(table, "token_lm_pos", index, i32),
        atom_coords=_arrow_list_numpy(table, "atom_coords", index, f32).reshape(-1, 3),
        atom_resolved=atom_resolved,
        atom_plddt=atom_plddt,
        atom_element=_arrow_list_numpy(table, "atom_element", index, u8),
        atom_charge=_arrow_list_numpy(table, "atom_charge", index, i8),
        atom_name_chars=_arrow_list_numpy(table, "atom_name_chars", index, u8).reshape(-1, 4),
        atom_ref_pos=_arrow_list_numpy(table, "atom_ref_pos", index, f32).reshape(-1, 3),
        atom_ref_space_uid=_arrow_list_numpy(table, "atom_ref_space_uid", index, i32),
        token_bonds_src=_arrow_list_numpy(table, "token_bonds_src", index, i32),
        token_bonds_dst=_arrow_list_numpy(table, "token_bonds_dst", index, i32),
        atom_bonds_src=_arrow_list_numpy(table, "atom_bonds_src", index, i32),
        atom_bonds_dst=_arrow_list_numpy(table, "atom_bonds_dst", index, i32),
        chains=chains,
        sym_atom_groups=sym_atom_groups,
        sym_group_offsets=sym_group_offsets,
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


def protein_complex_from_sequences(
    id: str,
    chain_ids: Sequence[str],
    sequences: Sequence[str],
    atom_coords: np.ndarray,
    atom_resolved: np.ndarray,
    *,
    entity_ids: Sequence[int] | None = None,
    sym_ids: Sequence[int] | None = None,
    atom_plddt: np.ndarray | None = None,
    is_distillation: bool = False,
    conformers: ReferenceConformers | None = None,
) -> MolecularComplex:
    """Build a protein-only v2 :class:`MolecularComplex` from sequences (for tests/migration)."""
    if len(chain_ids) != len(sequences):
        raise ValueError(f"{id}: {len(chain_ids)} chain_ids for {len(sequences)} sequences")
    default_entities, default_syms = _default_entity_and_sym(sequences)
    ent_ids = default_entities if entity_ids is None else [int(x) for x in entity_ids]
    s_ids = default_syms if sym_ids is None else [int(x) for x in sym_ids]
    if len(ent_ids) != len(sequences) or len(s_ids) != len(sequences):
        raise ValueError(f"{id}: entity_ids/sym_ids length differs from sequences")

    table = conformers or ReferenceConformers.load()
    res_types: list[int] = []
    asym_ids: list[int] = []
    tok_entity_ids: list[int] = []
    tok_sym_ids: list[int] = []
    residue_indices: list[int] = []
    center_atoms: list[int] = []
    rep_atoms: list[int] = []
    atom_starts: list[int] = []
    atom_counts: list[int] = []
    frame_atoms: list[tuple[int, int, int]] = []
    lm_positions: list[int] = []
    elements: list[int] = []
    charges: list[int] = []
    name_chars: list[tuple[int, int, int, int]] = []
    ref_pos_chunks: list[np.ndarray] = []
    ref_uids: list[int] = []

    offset = 0
    uid = 0
    for asym, seq in enumerate(sequences):
        for res_i, letter in enumerate(seq):
            code = PROTEIN_1TO3.get(letter, "UNK")
            tmpl = table[code]
            res_types.append(PROTEIN_RES_TYPES[code])
            asym_ids.append(asym)
            tok_entity_ids.append(ent_ids[asym])
            tok_sym_ids.append(s_ids[asym])
            residue_indices.append(res_i)
            center_atoms.append(offset + tmpl.center_atom)
            rep_atoms.append(offset + tmpl.representative_atom)
            atom_starts.append(offset)
            atom_counts.append(tmpl.num_atoms)
            frame_atoms.append(
                (
                    offset + tmpl.atoms.index("N"),
                    offset + tmpl.atoms.index("CA"),
                    offset + tmpl.atoms.index("C"),
                )
            )
            lm_positions.append(res_i + 1)
            elements.extend(tmpl.elements)
            charges.extend(tmpl.charges)
            name_chars.extend(encode_atom_name(name) for name in tmpl.atoms)
            ref_pos_chunks.append(tmpl.positions.numpy().astype(np.float32))
            ref_uids.extend([uid] * tmpl.num_atoms)
            offset += tmpl.num_atoms
            uid += 1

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

    n_tok = len(res_types)
    ref_pos = (
        np.concatenate(ref_pos_chunks, axis=0)
        if ref_pos_chunks
        else np.zeros((0, 3), dtype=np.float32)
    )
    frame_arr = (
        np.asarray(frame_atoms, dtype=np.int32) if frame_atoms else np.zeros((0, 3), dtype=np.int32)
    )
    chars_arr = (
        np.asarray(name_chars, dtype=np.uint8) if name_chars else np.zeros((0, 4), dtype=np.uint8)
    )
    empty_i32 = np.zeros(0, dtype=np.int32)

    return MolecularComplex(
        id=str(id),
        is_distillation=bool(is_distillation),
        token_res_type=np.asarray(res_types, dtype=np.int8),
        token_mol_type=np.full(n_tok, int(MolType.PROTEIN), dtype=np.int8),
        token_asym_id=np.asarray(asym_ids, dtype=np.int32),
        token_entity_id=np.asarray(tok_entity_ids, dtype=np.int32),
        token_sym_id=np.asarray(tok_sym_ids, dtype=np.int32),
        token_residue_index=np.asarray(residue_indices, dtype=np.int32),
        token_center_atom=np.asarray(center_atoms, dtype=np.int32),
        token_rep_atom=np.asarray(rep_atoms, dtype=np.int32),
        token_atom_start=np.asarray(atom_starts, dtype=np.int32),
        token_atom_count=np.asarray(atom_counts, dtype=np.int32),
        token_frame_atoms=frame_arr,
        token_frame_valid=np.ones(n_tok, dtype=np.bool_),
        token_lm_pos=np.asarray(lm_positions, dtype=np.int32),
        atom_coords=coords,
        atom_resolved=resolved,
        atom_plddt=plddt,
        atom_element=np.asarray(elements, dtype=np.uint8),
        atom_charge=np.asarray(charges, dtype=np.int8),
        atom_name_chars=chars_arr,
        atom_ref_pos=ref_pos,
        atom_ref_space_uid=np.asarray(ref_uids, dtype=np.int32),
        token_bonds_src=empty_i32.copy(),
        token_bonds_dst=empty_i32.copy(),
        atom_bonds_src=empty_i32.copy(),
        atom_bonds_dst=empty_i32.copy(),
        chains=[
            ChainInfo(str(cid), int(MolType.PROTEIN), str(seq))
            for cid, seq in zip(chain_ids, sequences, strict=True)
        ],
        sym_atom_groups=None,
        sym_group_offsets=None,
    )
