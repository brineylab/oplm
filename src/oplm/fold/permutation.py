"""Uncropped homomer reference metadata for chain-permutation alignment."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from torch import Tensor

    from oplm.fold.data.complex import MolecularComplex

__all__ = ["HomomerChainRef", "HomomerReference", "build_homomer_reference"]


@dataclass
class HomomerChainRef:
    """Uncropped ground-truth atom references across all physical copies of one homomer chain."""

    entity_id: int
    orig_copy: int
    num_copies: int
    crop_atom_indices: Tensor  # (A_r,) long
    copy_coords: Tensor  # (K, A_r, 3) float32
    copy_resolved: Tensor  # (K, A_r) bool
    copy_plddt: Tensor  # (K, A_r) float32

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> HomomerChainRef:
        """Return a copy with every tensor on ``device``."""
        return HomomerChainRef(
            entity_id=self.entity_id,
            orig_copy=self.orig_copy,
            num_copies=self.num_copies,
            crop_atom_indices=self.crop_atom_indices.to(device, non_blocking=non_blocking),
            copy_coords=self.copy_coords.to(device, non_blocking=non_blocking),
            copy_resolved=self.copy_resolved.to(device, non_blocking=non_blocking),
            copy_plddt=self.copy_plddt.to(device, non_blocking=non_blocking),
        )

    def pin_memory(self) -> HomomerChainRef:
        """Return a copy with every tensor in pinned host memory."""
        return HomomerChainRef(
            entity_id=self.entity_id,
            orig_copy=self.orig_copy,
            num_copies=self.num_copies,
            crop_atom_indices=self.crop_atom_indices.pin_memory(),
            copy_coords=self.copy_coords.pin_memory(),
            copy_resolved=self.copy_resolved.pin_memory(),
            copy_plddt=self.copy_plddt.pin_memory(),
        )


@dataclass
class HomomerReference:
    """Per-example homomer reference bundle stored on :class:`FoldTargets`."""

    chains: list[HomomerChainRef]

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> HomomerReference:
        """Return a copy with every chain reference on ``device``."""
        return HomomerReference(
            chains=[ch.to(device, non_blocking=non_blocking) for ch in self.chains]
        )

    def pin_memory(self) -> HomomerReference:
        """Return a copy with every chain reference in pinned host memory."""
        return HomomerReference(chains=[ch.pin_memory() for ch in self.chains])


@dataclass(frozen=True)
class _IndexedCopy:
    chain_id: str
    sym_id: int
    named_residues: set[int]
    res_token_counts: dict[int, int]
    name_map: dict[tuple[int, bytes], int]
    pos_map: dict[tuple[int, int, int], int]


def _index_chain_atoms(complex: MolecularComplex, chain_idx: int) -> _IndexedCopy:
    toks = complex.chain_tokens(chain_idx)
    res_groups: dict[int, list[int]] = defaultdict(list)
    for tok in toks:
        res_groups[int(complex.token_residue_index[tok])].append(int(tok))

    named_residues: set[int] = set()
    name_map: dict[tuple[int, bytes], int] = {}
    pos_map: dict[tuple[int, int, int], int] = {}

    for res_idx, res_toks in res_groups.items():
        local_names: dict[tuple[int, bytes], int] = {}
        seen_names: set[bytes] = set()
        names_valid = True
        for tok_offset, tok in enumerate(res_toks):
            start = int(complex.token_atom_start[tok])
            count = int(complex.token_atom_count[tok])
            for slot in range(count):
                atom = start + slot
                pos_map[(res_idx, tok_offset, slot)] = atom
                if names_valid:
                    raw_name = complex.atom_name_chars[atom]
                    if not bool(raw_name.any()):
                        names_valid = False
                    else:
                        name_bytes = bytes(raw_name)
                        if name_bytes in seen_names:
                            names_valid = False
                        else:
                            seen_names.add(name_bytes)
                            local_names[(res_idx, name_bytes)] = atom
        if names_valid and local_names:
            named_residues.add(res_idx)
            name_map.update(local_names)

    return _IndexedCopy(
        chain_id=complex.chains[chain_idx].chain_id,
        sym_id=int(complex.token_sym_id[toks[0]]),
        named_residues=named_residues,
        res_token_counts={res_idx: len(res_toks) for res_idx, res_toks in res_groups.items()},
        name_map=name_map,
        pos_map=pos_map,
    )


def build_homomer_reference(
    cropped: MolecularComplex, full_complex: MolecularComplex
) -> HomomerReference | None:
    """Build uncropped per-copy references for cropped chains belonging to repeated entities.

    Returns ``None`` when ``full_complex`` has no ``entity_id`` with at least two non-empty chains
    or when ``cropped`` contains no atoms from any repeated entity.
    """
    entity_chains: dict[int, list[int]] = defaultdict(list)
    for c_full in range(len(full_complex.chains)):
        toks = full_complex.chain_tokens(c_full)
        if toks.size == 0:
            continue
        ent = int(full_complex.token_entity_id[toks[0]])
        entity_chains[ent].append(c_full)

    repeated = {ent: idxs for ent, idxs in entity_chains.items() if len(idxs) >= 2}
    if not repeated:
        return None

    indexed_entities: dict[int, list[_IndexedCopy]] = {}
    id_sym_lookup: dict[int, dict[tuple[str, int], int]] = {}
    id_lookup: dict[int, dict[str, list[int]]] = {}
    ref_chains: list[HomomerChainRef] = []

    for c_crop in range(len(cropped.chains)):
        crop_toks = cropped.chain_tokens(c_crop)
        if crop_toks.size == 0:
            continue
        ent = int(cropped.token_entity_id[crop_toks[0]])
        if ent not in repeated:
            continue

        if ent not in indexed_entities:
            copies = [_index_chain_atoms(full_complex, c_full) for c_full in repeated[ent]]
            indexed_entities[ent] = copies
            by_id_sym: dict[tuple[str, int], int] = {}
            by_id: dict[str, list[int]] = defaultdict(list)
            for k, copy_info in enumerate(copies):
                by_id_sym[(copy_info.chain_id, copy_info.sym_id)] = k
                by_id[copy_info.chain_id].append(k)
            id_sym_lookup[ent] = by_id_sym
            id_lookup[ent] = by_id

        crop_chain_id = cropped.chains[c_crop].chain_id
        crop_sym_id = int(cropped.token_sym_id[crop_toks[0]])
        orig_copy = id_sym_lookup[ent].get((crop_chain_id, crop_sym_id))
        if orig_copy is None:
            candidates = id_lookup[ent].get(crop_chain_id, [])
            if len(candidates) == 1:
                orig_copy = candidates[0]
            else:
                raise ValueError(
                    f"cannot match cropped chain ({crop_chain_id!r}, sym_id={crop_sym_id}) "
                    f"of entity {ent} to full complex {full_complex.id!r}"
                )

        crop_atoms: list[int] = []
        atom_keys: list[tuple[int, bool, bytes, int, int]] = []
        orig_info = indexed_entities[ent][orig_copy]
        orig_named = orig_info.named_residues
        tok_offset_by_res: dict[int, int] = defaultdict(int)
        for tok in crop_toks:
            tok_i = int(tok)
            res_idx = int(cropped.token_residue_index[tok_i])
            tok_offset = tok_offset_by_res[res_idx]
            tok_offset_by_res[res_idx] = tok_offset + 1
            start = int(cropped.token_atom_start[tok_i])
            count = int(cropped.token_atom_count[tok_i])
            for slot in range(count):
                atom = start + slot
                raw_name = cropped.atom_name_chars[atom]
                use_name = (res_idx in orig_named) and bool(raw_name.any())
                crop_atoms.append(atom)
                atom_keys.append((res_idx, use_name, bytes(raw_name), tok_offset, slot))

        if not crop_atoms:
            continue

        for res_idx, use_name, _name_bytes, _tok_offset, _slot in atom_keys:
            if not use_name and tok_offset_by_res[res_idx] != orig_info.res_token_counts.get(
                res_idx
            ):
                raise ValueError(
                    f"partially sliced residue {res_idx} on chain {crop_chain_id!r} "
                    f"(kept {tok_offset_by_res[res_idx]} of "
                    f"{orig_info.res_token_counts.get(res_idx, 0)} tokens) lacks distinct "
                    "non-zero atom_name_chars; crop multi-token unnamed components intact "
                    "or provide distinct atom_name_chars"
                )

        copies = indexed_entities[ent]
        num_copies = len(copies)
        n_atoms = len(crop_atoms)
        copy_coords = np.zeros((num_copies, n_atoms, 3), dtype=np.float32)
        copy_resolved = np.zeros((num_copies, n_atoms), dtype=np.bool_)
        copy_plddt = np.zeros((num_copies, n_atoms), dtype=np.float32)

        for k, copy_info in enumerate(copies):
            for i, (res_idx, use_name, name_bytes, tok_offset, slot) in enumerate(atom_keys):
                if use_name:
                    a_full = (
                        copy_info.name_map.get((res_idx, name_bytes))
                        if res_idx in copy_info.named_residues
                        else None
                    )
                else:
                    a_full = copy_info.pos_map.get((res_idx, tok_offset, slot))
                if a_full is not None:
                    copy_coords[k, i] = full_complex.atom_coords[a_full]
                    copy_resolved[k, i] = full_complex.atom_resolved[a_full]
                    copy_plddt[k, i] = full_complex.atom_plddt[a_full]

        ref_chains.append(
            HomomerChainRef(
                entity_id=ent,
                orig_copy=orig_copy,
                num_copies=num_copies,
                crop_atom_indices=torch.from_numpy(np.asarray(crop_atoms, dtype=np.int64)),
                copy_coords=torch.from_numpy(copy_coords),
                copy_resolved=torch.from_numpy(copy_resolved),
                copy_plddt=torch.from_numpy(copy_plddt),
            )
        )

    if not ref_chains:
        return None
    return HomomerReference(chains=ref_chains)
