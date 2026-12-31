"""Sequences or pre-tokenized complexes -> model inputs and supervision tensors.

``featurize`` (protein sequences, prediction) and ``featurize_complex`` (a pre-tokenized
``MolecularComplex``, training) produce ``FoldFeatures`` (and ``FoldTargets`` for training).
``featurize_complex`` slices pre-tokenized NumPy arrays directly (no Python atom-by-atom loop,
no ``encode_atom_name``, no ``ReferenceConformers``), rotates ``atom_ref_pos`` rigidly per unique
``atom_ref_space_uid`` when ``generator`` is given, and builds LM rows only for chains with a
non-empty ``protein_sequence`` (slicing a centered ``max_chain_length`` window when a protein chain
exceeds ``max_chain_length``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from oplm.fold.data.ccd import PROTEIN_1TO3, PROTEIN_RES_TYPES, ReferenceConformers
from oplm.fold.data.vocab import MolType, encode_atom_name
from oplm.fold.permutation import build_homomer_reference
from oplm.model.tokenization_oplm import VOCAB

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

    from oplm.fold.data.complex import MolecularComplex
    from oplm.fold.interactions import InteractionConstraints
    from oplm.fold.permutation import HomomerReference

__all__ = [
    "ChainSpec",
    "FoldExample",
    "FoldFeatures",
    "FoldTargets",
    "featurize",
    "featurize_complex",
]

_BOS, _EOS, _PAD, _X = VOCAB["<cls>"], VOCAB["<eos>"], VOCAB["<pad>"], VOCAB["X"]


def _map_tensors(obj: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> dict[str, Any]:
    """Apply ``fn`` to every tensor field of a dataclass instance; other fields pass through."""
    out: dict[str, Any] = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        out[f.name] = fn(value) if isinstance(value, torch.Tensor) else value
    return out


def _np_to_tensor(arr: np.ndarray, np_dtype: type[Any]) -> Tensor:
    """Copy a (possibly read-only Arrow-backed) NumPy array into a writable PyTorch tensor."""
    return torch.from_numpy(np.array(arr, dtype=np_dtype, copy=True))


def _tensor_to_ipc(t: torch.Tensor) -> np.ndarray:
    """Convert a tensor into a contiguous CPU NumPy array for zero-FD worker IPC pickling."""
    return t.detach().cpu().contiguous().numpy()


@dataclass(frozen=True)
class ChainSpec:
    """One protein chain and how many identical copies of it the complex contains."""

    sequence: str
    chain_id: str
    copies: int = 1


@dataclass
class FoldFeatures:
    """Batched model inputs: token tensors ``(B, L)``, atom tensors ``(B, A)``.

    ``featurize``/``featurize_complex`` produce ``B == 1``; ``collate_examples`` stacks examples.
    LM rows are shared across the batch: ``lm_input_ids`` holds every protein chain of every
    example (shape ``(0, 0)`` when no protein chains exist) and ``lm_rows`` indexes into it.
    """

    token_index: Tensor
    residue_index: Tensor
    asym_id: Tensor
    entity_id: Tensor
    sym_id: Tensor
    res_type: Tensor
    mol_type: Tensor  # (B, L) long (MolType values)
    token_mask: Tensor  # bool
    center_atom_idx: Tensor  # (B, L) flat atom index of the token center atom
    distogram_atom_idx: Tensor  # (B, L) flat atom index of the representative atom
    ref_pos: Tensor  # (B, A, 3)
    ref_element: Tensor  # (B, A) atomic number, 0 = pad
    ref_charge: Tensor  # (B, A) float formal charge
    ref_atom_name_chars: Tensor  # (B, A, 4) long
    ref_space_uid: Tensor  # (B, A)
    atom_mask: Tensor  # (B, A) bool
    atom_to_token: Tensor  # (B, A) long, 0 on pads
    lm_input_ids: Tensor  # (C_prot, T) one row per protein chain, BOS ... EOS, right-padded
    lm_attention_mask: Tensor  # (C_prot, T)
    lm_rows: Tensor  # (B, L) row of each token in ``lm_input_ids`` (0 on pads / non-protein)
    lm_positions: Tensor  # (B, L) 1-based position inside LM row (0 on pads / non-protein)
    token_bonds_src: Tensor  # (B, E_tok) long
    token_bonds_dst: Tensor  # (B, E_tok) long
    token_bonds_mask: Tensor  # (B, E_tok) bool
    chain_ids: list[str]
    interactions: InteractionConstraints | None = None

    @property
    def num_tokens(self) -> int:
        return int(self.token_index.shape[1])

    @property
    def num_atoms(self) -> int:
        return int(self.atom_mask.shape[1])

    @property
    def num_chains(self) -> int:
        return int(self.lm_input_ids.shape[0])

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> FoldFeatures:
        """Return a copy with every tensor on ``device``."""
        mapped = _map_tensors(self, lambda t: t.to(device, non_blocking=non_blocking))
        if self.interactions is not None:
            mapped["interactions"] = self.interactions.to(device, non_blocking=non_blocking)
        return FoldFeatures(**mapped)

    def pin_memory(self) -> FoldFeatures:
        """Return a copy in pinned host memory; ``DataLoader(pin_memory=True)`` calls this."""
        mapped = _map_tensors(self, lambda t: t.pin_memory())
        if self.interactions is not None:
            mapped["interactions"] = self.interactions.pin_memory()
        return FoldFeatures(**mapped)

    def __getstate__(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            state[f.name] = _tensor_to_ipc(value) if isinstance(value, torch.Tensor) else value
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        for name, value in state.items():
            setattr(self, name, torch.from_numpy(value) if isinstance(value, np.ndarray) else value)


@dataclass
class FoldTargets:
    """Supervision aligned with :class:`FoldFeatures`' atom, token, and bond axes."""

    coords: Tensor  # (B, A, 3) fp32 Å
    resolved: Tensor  # (B, A) bool
    plddt: Tensor  # (B, A) fp32 confidence in [0, 1]
    frame_atom_idx: Tensor  # (B, L, 3) long
    frame_valid: Tensor  # (B, L) bool
    atom_bonds_src: Tensor  # (B, E_atom) long
    atom_bonds_dst: Tensor  # (B, E_atom) long
    atom_bonds_mask: Tensor  # (B, E_atom) bool
    is_distillation: Tensor  # (B,) bool
    sym_groups: list[tuple[Tensor, Tensor] | None] = field(default_factory=list)
    homomer_refs: list[HomomerReference | None] = field(default_factory=list)

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> FoldTargets:
        """Return a copy with every tensor on ``device``."""
        mapped = _map_tensors(self, lambda t: t.to(device, non_blocking=non_blocking))
        mapped["sym_groups"] = [
            None
            if entry is None
            else (
                entry[0].to(device, non_blocking=non_blocking),
                entry[1].to(device, non_blocking=non_blocking),
            )
            for entry in self.sym_groups
        ]
        mapped["homomer_refs"] = [
            None if ref is None else ref.to(device, non_blocking=non_blocking)
            for ref in self.homomer_refs
        ]
        return FoldTargets(**mapped)

    def pin_memory(self) -> FoldTargets:
        """Return a copy in pinned host memory; ``DataLoader(pin_memory=True)`` calls this."""
        mapped = _map_tensors(self, lambda t: t.pin_memory())
        mapped["sym_groups"] = [
            None if entry is None else (entry[0].pin_memory(), entry[1].pin_memory())
            for entry in self.sym_groups
        ]
        mapped["homomer_refs"] = [
            None if ref is None else ref.pin_memory() for ref in self.homomer_refs
        ]
        return FoldTargets(**mapped)

    def __getstate__(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, torch.Tensor):
                state[f.name] = _tensor_to_ipc(value)
            elif f.name == "sym_groups":
                state[f.name] = [
                    None if entry is None else (_tensor_to_ipc(entry[0]), _tensor_to_ipc(entry[1]))
                    for entry in value
                ]
            else:
                state[f.name] = value
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        for name, value in state.items():
            if isinstance(value, np.ndarray):
                setattr(self, name, torch.from_numpy(value))
            elif name == "sym_groups":
                setattr(
                    self,
                    name,
                    [
                        None
                        if entry is None
                        else (torch.from_numpy(entry[0]), torch.from_numpy(entry[1]))
                        for entry in value
                    ],
                )
            else:
                setattr(self, name, value)


@dataclass
class FoldExample:
    """One training example: ``<entry id>_<chain ids>``, its features and its targets."""

    id: str
    features: FoldFeatures
    targets: FoldTargets


def _expand_chains(chains: Sequence[ChainSpec]) -> list[tuple[str, str, int, int]]:
    """(chain_id, sequence, entity_id, sym_id) per chain copy; entities by first-seen sequence."""
    entities: dict[str, int] = {}
    copies_seen: dict[int, int] = {}
    seen_ids: set[str] = set()
    out = []
    for spec in chains:
        if spec.copies < 1:
            raise ValueError(f"copies must be >= 1 for chain {spec.chain_id!r}")
        entity = entities.setdefault(spec.sequence, len(entities))
        for k in range(spec.copies):
            sym = copies_seen.get(entity, 0)
            copies_seen[entity] = sym + 1
            chain_id = spec.chain_id if k == 0 else f"{spec.chain_id}_{k + 1}"
            if chain_id in seen_ids:
                raise ValueError(f"duplicate chain id {chain_id!r}")
            seen_ids.add(chain_id)
            out.append((chain_id, spec.sequence, entity, sym))
    return out


def _lm_row(sequence: str) -> list[int]:
    return [_BOS] + [VOCAB.get(c, _X) if c in PROTEIN_1TO3 else _X for c in sequence] + [_EOS]


def _random_rotations(n: int, generator: torch.Generator) -> Tensor:
    """Draw ``n`` random proper SO(3) rotations (QR of Gaussian matrices with sign fix)."""
    q, r = torch.linalg.qr(torch.randn(n, 3, 3, generator=generator))
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    q = q * torch.where(diag >= 0, 1.0, -1.0).unsqueeze(-2)
    flip = torch.det(q) < 0
    if flip.any():
        q = q.clone()
        q[flip, :, 0] = -q[flip, :, 0]
    return q


def _pad_lm_rows(lm_rows: list[list[int]]) -> tuple[Tensor, Tensor]:
    """Stack variable-length LM rows into ``(C_prot, T)`` id/mask tensors, or ``(0, 0)``."""
    if not lm_rows:
        return torch.zeros((0, 0), dtype=torch.long), torch.zeros((0, 0), dtype=torch.long)
    width = max(len(r) for r in lm_rows)
    lm_ids = torch.full((len(lm_rows), width), _PAD, dtype=torch.long)
    lm_mask = torch.zeros((len(lm_rows), width), dtype=torch.long)
    for idx, row in enumerate(lm_rows):
        lm_ids[idx, : len(row)] = torch.tensor(row, dtype=torch.long)
        lm_mask[idx, : len(row)] = 1
    return lm_ids, lm_mask


@dataclass
class _Lists:
    """Per-token and per-atom Python lists accumulated by ``featurize`` before assembly."""

    tok_residue: list[int] = field(default_factory=list)
    tok_asym: list[int] = field(default_factory=list)
    tok_entity: list[int] = field(default_factory=list)
    tok_sym: list[int] = field(default_factory=list)
    tok_res_type: list[int] = field(default_factory=list)
    tok_center_atom: list[int] = field(default_factory=list)
    tok_rep_atom: list[int] = field(default_factory=list)
    tok_lm_row: list[int] = field(default_factory=list)
    tok_lm_pos: list[int] = field(default_factory=list)
    atom_pos: list[Tensor] = field(default_factory=list)
    atom_elem: list[int] = field(default_factory=list)
    atom_charge: list[float] = field(default_factory=list)
    atom_chars: list[tuple[int, int, int, int]] = field(default_factory=list)
    atom_uid: list[int] = field(default_factory=list)
    atom_tok: list[int] = field(default_factory=list)
    lm_rows: list[list[int]] = field(default_factory=list)
    chain_ids: list[str] = field(default_factory=list)


def _assemble(lists: _Lists, *, pad_tokens_to: int | None, atom_pad_multiple: int) -> FoldFeatures:
    """Pad and tensorize the accumulated lists from ``featurize`` (batch size 1, protein-only)."""
    n_tokens = len(lists.tok_residue)
    L = n_tokens if pad_tokens_to is None else pad_tokens_to
    if n_tokens > L:
        raise ValueError(f"pad_tokens_to={pad_tokens_to} < token count {n_tokens}")
    n_atoms = len(lists.atom_pos)
    A = -(-max(n_atoms, 1) // atom_pad_multiple) * atom_pad_multiple

    def tok(values: list[int], dtype: torch.dtype = torch.long) -> Tensor:
        t = torch.zeros(1, L, dtype=dtype)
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

    lm_ids, lm_mask = _pad_lm_rows(lists.lm_rows)
    token_mask = torch.zeros(1, L, dtype=torch.bool)
    token_mask[0, :n_tokens] = True
    atom_mask = torch.zeros(1, A, dtype=torch.bool)
    atom_mask[0, :n_atoms] = True
    empty_bond_idx = torch.zeros((1, 0), dtype=torch.long)
    empty_bond_mask = torch.zeros((1, 0), dtype=torch.bool)
    return FoldFeatures(
        token_index=tok(list(range(n_tokens))),
        residue_index=tok(lists.tok_residue),
        asym_id=tok(lists.tok_asym),
        entity_id=tok(lists.tok_entity),
        sym_id=tok(lists.tok_sym),
        res_type=tok(lists.tok_res_type),
        mol_type=torch.full((1, L), int(MolType.PROTEIN), dtype=torch.long),
        token_mask=token_mask,
        center_atom_idx=tok(lists.tok_center_atom),
        distogram_atom_idx=tok(lists.tok_rep_atom),
        ref_pos=atoms(lists.atom_pos, torch.float32, (3,)),
        ref_element=atoms(lists.atom_elem, torch.long),
        ref_charge=atoms(lists.atom_charge, torch.float32),
        ref_atom_name_chars=atoms([list(c) for c in lists.atom_chars], torch.long, (4,)),
        ref_space_uid=atoms(lists.atom_uid, torch.long),
        atom_mask=atom_mask,
        atom_to_token=atoms(lists.atom_tok, torch.long),
        lm_input_ids=lm_ids,
        lm_attention_mask=lm_mask,
        lm_rows=tok(lists.tok_lm_row),
        lm_positions=tok(lists.tok_lm_pos),
        token_bonds_src=empty_bond_idx,
        token_bonds_dst=empty_bond_idx.clone(),
        token_bonds_mask=empty_bond_mask,
        chain_ids=lists.chain_ids,
    )


def featurize(
    chains: Sequence[ChainSpec],
    *,
    conformers: ReferenceConformers | None = None,
    pad_tokens_to: int | None = None,
    atom_pad_multiple: int = 32,
) -> FoldFeatures:
    """Build :class:`FoldFeatures` for protein chains (no coordinates; prediction inputs).

    Args:
        chains: Chains in order; ``copies`` expands homo-oligomers with increasing ``sym_id``.
        conformers: Reference geometry table; the packaged one when ``None``.
        pad_tokens_to: Pad the token axis to this length (crop/bucket size); ``None`` = no padding.
        atom_pad_multiple: Atom axis padding multiple (default: 32).

    Raises:
        ValueError: ``pad_tokens_to`` is smaller than the token count, a chain is empty, or
            two chains (after ``copies`` expansion to ``ID``, ``ID_2``, ...) share an id.
    """
    if atom_pad_multiple < 1:
        raise ValueError(f"atom_pad_multiple must be >= 1, got {atom_pad_multiple}")
    table = conformers or ReferenceConformers.load()
    expanded = _expand_chains(chains)
    if any(not seq for _, seq, _, _ in expanded):
        raise ValueError("empty chain sequence")
    lists = _Lists()
    token = 0
    for asym, (chain_id, seq, entity, sym) in enumerate(expanded):
        lists.chain_ids.append(chain_id)
        lists.lm_rows.append(_lm_row(seq))
        for res_i, letter in enumerate(seq):
            code = PROTEIN_1TO3.get(letter, "UNK")
            template = table[code]
            lists.tok_residue.append(res_i)
            lists.tok_asym.append(asym)
            lists.tok_entity.append(entity)
            lists.tok_sym.append(sym)
            lists.tok_res_type.append(PROTEIN_RES_TYPES[code])
            lists.tok_center_atom.append(len(lists.atom_pos) + template.center_atom)
            lists.tok_rep_atom.append(len(lists.atom_pos) + template.representative_atom)
            lists.tok_lm_row.append(asym)
            lists.tok_lm_pos.append(res_i + 1)
            for name, element, charge, pos in zip(
                template.atoms, template.elements, template.charges, template.positions, strict=True
            ):
                lists.atom_pos.append(pos)
                lists.atom_elem.append(element)
                lists.atom_charge.append(float(charge))
                lists.atom_chars.append(encode_atom_name(name))
                lists.atom_uid.append(token)
                lists.atom_tok.append(token)
            token += 1
    return _assemble(lists, pad_tokens_to=pad_tokens_to, atom_pad_multiple=atom_pad_multiple)


def _build_lm_features(
    complex: MolecularComplex,
    L: int,
    max_chain_length: int | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build compact LM rows for protein chains and remap 1-based ``token_lm_pos``."""
    lm_rows_list: list[list[int]] = []
    lm_rows_out = torch.zeros((1, L), dtype=torch.long)
    lm_positions_out = torch.zeros((1, L), dtype=torch.long)
    asym = complex.token_asym_id
    raw_lm_pos = complex.token_lm_pos

    for chain_idx, chain in enumerate(complex.chains):
        seq = chain.protein_sequence
        if not seq:
            continue
        row_idx = len(lm_rows_list)
        tok_indices = np.flatnonzero((asym == chain_idx) & (raw_lm_pos >= 1))
        if max_chain_length is not None and len(seq) > max_chain_length:
            if tok_indices.size > 0:
                pos0 = raw_lm_pos[tok_indices] - 1
                span_lo, span_hi = int(pos0.min()), int(pos0.max())
                start = (span_lo + span_hi + 1 - max_chain_length) // 2
                start = max(0, min(start, len(seq) - max_chain_length))
            else:
                start = 0
            window = seq[start : start + max_chain_length]
        else:
            start = 0
            window = seq
        lm_rows_list.append(_lm_row(window))
        if tok_indices.size > 0:
            shifted = raw_lm_pos[tok_indices].astype(np.int64) - start
            in_window = (shifted >= 1) & (shifted <= len(window))
            kept_toks = tok_indices[in_window]
            if kept_toks.size > 0:
                idx_t = torch.from_numpy(kept_toks.copy())
                lm_rows_out[0, idx_t] = row_idx
                lm_positions_out[0, idx_t] = torch.from_numpy(shifted[in_window].copy())

    lm_ids, lm_mask = _pad_lm_rows(lm_rows_list)
    return lm_ids, lm_mask, lm_rows_out, lm_positions_out


def featurize_complex(
    complex: MolecularComplex,
    *,
    pad_tokens_to: int | None = None,
    atom_pad_multiple: int = 32,
    max_chain_length: int | None = None,
    generator: torch.Generator | None = None,
    full_complex: MolecularComplex | None = None,
) -> FoldExample:
    """Build features and targets directly from a pre-tokenized ``MolecularComplex``.

    Slices flat NumPy buffers without Python atom loops or ``ReferenceConformers``. When
    ``generator`` is provided, draws one random proper SO(3) rotation per unique
    ``atom_ref_space_uid`` so multi-token ligands, glycans, and modified residues rotate rigidly.
    Builds LM rows only for chains with non-empty ``protein_sequence`` (producing shape ``(0, 0)``
    when none exist); chains longer than ``max_chain_length`` are sliced to a centered window of
    length ``max_chain_length`` with ``lm_positions`` remapped (non-protein ``-1`` and any
    out-of-window positions stay ``0``).

    Raises:
        ValueError: ``pad_tokens_to`` is smaller than the token count or ``max_chain_length < 1``.
    """
    n_tokens = complex.num_tokens
    L = n_tokens if pad_tokens_to is None else pad_tokens_to
    if n_tokens > L:
        raise ValueError(f"pad_tokens_to={pad_tokens_to} < token count {n_tokens}")
    if atom_pad_multiple < 1:
        raise ValueError(f"atom_pad_multiple must be >= 1, got {atom_pad_multiple}")
    if max_chain_length is not None and max_chain_length < 1:
        raise ValueError(f"max_chain_length must be >= 1, got {max_chain_length}")
    n_atoms = complex.num_atoms
    A = -(-max(n_atoms, 1) // atom_pad_multiple) * atom_pad_multiple

    def tok(arr: np.ndarray, np_dtype: type[Any]) -> Tensor:
        t = torch.zeros(1, L, dtype=torch.from_numpy(np.empty(0, dtype=np_dtype)).dtype)
        if n_tokens:
            t[0, :n_tokens] = _np_to_tensor(arr, np_dtype)
        return t

    def atom(arr: np.ndarray, np_dtype: type[Any], trailing: tuple[int, ...] = ()) -> Tensor:
        t = torch.zeros(1, A, *trailing, dtype=torch.from_numpy(np.empty(0, dtype=np_dtype)).dtype)
        if n_atoms:
            t[0, :n_atoms] = _np_to_tensor(arr, np_dtype)
        return t

    token_index = torch.zeros(1, L, dtype=torch.long)
    if n_tokens:
        token_index[0, :n_tokens] = torch.arange(n_tokens, dtype=torch.long)
    token_mask = torch.zeros(1, L, dtype=torch.bool)
    token_mask[0, :n_tokens] = True
    atom_mask = torch.zeros(1, A, dtype=torch.bool)
    atom_mask[0, :n_atoms] = True

    ref_pos = atom(complex.atom_ref_pos, np.float32, (3,))
    ref_space_uid = atom(complex.atom_ref_space_uid, np.int64)
    if n_atoms and generator is not None:
        unique_uids, inverse = torch.unique(
            ref_space_uid[0, :n_atoms], sorted=True, return_inverse=True
        )
        rotations = _random_rotations(int(unique_uids.shape[0]), generator)
        pos = ref_pos[0, :n_atoms]
        ref_pos[0, :n_atoms] = torch.bmm(rotations[inverse], pos.unsqueeze(-1)).squeeze(-1)

    atom_to_token = torch.zeros(1, A, dtype=torch.long)
    if n_atoms:
        mapped = np.repeat(
            np.arange(n_tokens, dtype=np.int64),
            complex.token_atom_count.astype(np.int64),
        )
        atom_to_token[0, :n_atoms] = torch.from_numpy(mapped)

    lm_ids, lm_mask, lm_rows, lm_positions = _build_lm_features(complex, L, max_chain_length)

    tb_src = _np_to_tensor(complex.token_bonds_src, np.int64).unsqueeze(0)
    tb_dst = _np_to_tensor(complex.token_bonds_dst, np.int64).unsqueeze(0)
    tb_mask = torch.ones((1, int(tb_src.shape[1])), dtype=torch.bool)
    ab_src = _np_to_tensor(complex.atom_bonds_src, np.int64).unsqueeze(0)
    ab_dst = _np_to_tensor(complex.atom_bonds_dst, np.int64).unsqueeze(0)
    ab_mask = torch.ones((1, int(ab_src.shape[1])), dtype=torch.bool)

    chain_ids = [ch.chain_id for ch in complex.chains]
    features = FoldFeatures(
        token_index=token_index,
        residue_index=tok(complex.token_residue_index, np.int64),
        asym_id=tok(complex.token_asym_id, np.int64),
        entity_id=tok(complex.token_entity_id, np.int64),
        sym_id=tok(complex.token_sym_id, np.int64),
        res_type=tok(complex.token_res_type, np.int64),
        mol_type=tok(complex.token_mol_type, np.int64),
        token_mask=token_mask,
        center_atom_idx=tok(complex.token_center_atom, np.int64),
        distogram_atom_idx=tok(complex.token_rep_atom, np.int64),
        ref_pos=ref_pos,
        ref_element=atom(complex.atom_element, np.int64),
        ref_charge=atom(complex.atom_charge, np.float32),
        ref_atom_name_chars=atom(complex.atom_name_chars, np.int64, (4,)),
        ref_space_uid=ref_space_uid,
        atom_mask=atom_mask,
        atom_to_token=atom_to_token,
        lm_input_ids=lm_ids,
        lm_attention_mask=lm_mask,
        lm_rows=lm_rows,
        lm_positions=lm_positions,
        token_bonds_src=tb_src,
        token_bonds_dst=tb_dst,
        token_bonds_mask=tb_mask,
        chain_ids=chain_ids,
    )

    frame_atom_idx = torch.zeros(1, L, 3, dtype=torch.long)
    if n_tokens:
        frame_atom_idx[0, :n_tokens] = _np_to_tensor(complex.token_frame_atoms, np.int64)
    sym_groups_arr = complex.sym_atom_groups
    sym_offsets_arr = complex.sym_group_offsets
    sym_groups: list[tuple[Tensor, Tensor] | None] = (
        [(_np_to_tensor(sym_groups_arr, np.int32), _np_to_tensor(sym_offsets_arr, np.int32))]
        if sym_groups_arr is not None and sym_offsets_arr is not None and sym_offsets_arr.size > 0
        else [None]
    )
    homomer_refs: list[HomomerReference | None] = [
        build_homomer_reference(complex, complex if full_complex is None else full_complex)
    ]
    targets = FoldTargets(
        coords=atom(complex.atom_coords, np.float32, (3,)),
        resolved=atom(complex.atom_resolved, np.bool_),
        plddt=atom(complex.atom_plddt, np.float32),
        frame_atom_idx=frame_atom_idx,
        frame_valid=tok(complex.token_frame_valid, np.bool_),
        atom_bonds_src=ab_src,
        atom_bonds_dst=ab_dst,
        atom_bonds_mask=ab_mask,
        is_distillation=torch.tensor([complex.is_distillation], dtype=torch.bool),
        sym_groups=sym_groups,
        homomer_refs=homomer_refs,
    )
    example_id = "_".join([complex.id, *chain_ids])
    return FoldExample(id=example_id, features=features, targets=targets)
