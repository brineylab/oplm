"""Batch ``FoldExample``s with token padding multiples and coarse atom-length bucketing.

Tokens pad to ``ceil(crop_size / pad_tokens_to_multiple) * pad_tokens_to_multiple``. Atoms pad to
the batch's max atom count rounded up to ``atom_bucket_multiple`` (capped at the atom budget and
rounded to ``atom_pad_multiple``), or to the fixed ``atoms_per_token_budget * crop_size`` budget
when ``atom_bucket_multiple is None``. An example exceeding ``crop_size`` or the atom budget is
rejected, never truncated. Sparse token and atom bond tensors are padded to the batch max edge
count; LM rows of all examples with protein chains are stacked and ``lm_rows`` is offset only on
tokens referencing an LM row.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from oplm.fold.data.featurize import FoldFeatures, FoldTargets
from oplm.fold.interactions import InteractionConstraints, empty_interaction_constraints
from oplm.model.tokenization_oplm import VOCAB

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor

    from oplm.fold.data.featurize import FoldExample
    from oplm.fold.permutation import HomomerReference

__all__ = ["FoldBatch", "atom_budget", "collate_examples", "collate_rows"]

_PAD = VOCAB["<pad>"]
_TOKEN_FIELDS = (
    "token_index",
    "residue_index",
    "asym_id",
    "entity_id",
    "sym_id",
    "res_type",
    "mol_type",
    "token_mask",
    "center_atom_idx",
    "distogram_atom_idx",
    "lm_rows",
    "lm_positions",
)
_ATOM_FIELDS = (
    "ref_pos",
    "ref_element",
    "ref_charge",
    "ref_atom_name_chars",
    "ref_space_uid",
    "atom_mask",
    "atom_to_token",
)
_TOKEN_BOND_FIELDS = ("token_bonds_src", "token_bonds_dst", "token_bonds_mask")
_ATOM_BOND_FIELDS = ("atom_bonds_src", "atom_bonds_dst", "atom_bonds_mask")


@dataclass
class FoldBatch:
    """A collated batch: ids, features ``(B, ...)`` and targets ``(B, ...)``."""

    ids: list[str]
    features: FoldFeatures
    targets: FoldTargets

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> FoldBatch:
        """Return a copy with every tensor on ``device`` (``DeviceDataLoader`` calls this)."""
        return FoldBatch(
            ids=list(self.ids),
            features=self.features.to(device, non_blocking=non_blocking),
            targets=self.targets.to(device, non_blocking=non_blocking),
        )

    def pin_memory(self) -> FoldBatch:
        """Return a copy in pinned host memory; ``DataLoader(pin_memory=True)`` calls this."""
        return FoldBatch(
            ids=list(self.ids),
            features=self.features.pin_memory(),
            targets=self.targets.pin_memory(),
        )


def atom_budget(crop_size: int, atoms_per_token_budget: int, atom_pad_multiple: int) -> int:
    """Padded atom-axis length for a crop: budget × crop rounded up to the block multiple."""
    return -(-atoms_per_token_budget * crop_size // atom_pad_multiple) * atom_pad_multiple


def _pad(t: Tensor, dim: int, size: int, value: float = 0) -> Tensor:
    if t.shape[dim] > size:
        raise ValueError(f"cannot pad dim {dim} of length {t.shape[dim]} down to {size}")
    if t.shape[dim] == size:
        return t
    shape = list(t.shape)
    shape[dim] = size - t.shape[dim]
    return torch.cat([t, torch.full(shape, value, dtype=t.dtype, device=t.device)], dim=dim)


def collate_examples(
    examples: Sequence[FoldExample],
    *,
    crop_size: int,
    atoms_per_token_budget: int = 24,
    atom_pad_multiple: int = 32,
    atom_bucket_multiple: int | None = 512,
    pad_tokens_to_multiple: int = 1,
) -> FoldBatch:
    """Stack examples into one :class:`FoldBatch`.

    Raises:
        ValueError: ``examples`` is empty, padding/bucket arguments are non-positive, an example
            has more tokens than ``crop_size``, or more real atoms than the atom budget.
    """
    if not examples:
        raise ValueError("collate_examples needs at least one example")
    if crop_size < 1:
        raise ValueError(f"crop_size must be >= 1, got {crop_size}")
    if atoms_per_token_budget < 1:
        raise ValueError(f"atoms_per_token_budget must be >= 1, got {atoms_per_token_budget}")
    if atom_pad_multiple < 1:
        raise ValueError(f"atom_pad_multiple must be >= 1, got {atom_pad_multiple}")
    if pad_tokens_to_multiple < 1:
        raise ValueError(f"pad_tokens_to_multiple must be >= 1, got {pad_tokens_to_multiple}")
    if atom_bucket_multiple is not None and atom_bucket_multiple < 1:
        raise ValueError(f"atom_bucket_multiple must be >= 1, got {atom_bucket_multiple}")

    L = -(-crop_size // pad_tokens_to_multiple) * pad_tokens_to_multiple
    budget = atom_budget(crop_size, atoms_per_token_budget, atom_pad_multiple)
    max_atoms = 0
    for ex in examples:
        n_tokens = int(ex.features.token_mask.sum())
        n_atoms = int(ex.features.atom_mask.sum())
        if n_tokens > crop_size:
            raise ValueError(f"{ex.id}: {n_tokens} tokens exceed crop_size={crop_size}")
        if n_atoms > budget:
            raise ValueError(
                f"{ex.id}: {n_atoms} atoms exceed the atom budget {budget} "
                f"({atoms_per_token_budget} per token × {crop_size}); recrop instead of truncating"
            )
        if n_atoms > max_atoms:
            max_atoms = n_atoms

    if atom_bucket_multiple is None:
        A = budget
    else:
        bucket = min(-(-max(max_atoms, 1) // atom_bucket_multiple) * atom_bucket_multiple, budget)
        A = -(-bucket // atom_pad_multiple) * atom_pad_multiple

    T = max(int(ex.features.lm_input_ids.shape[1]) for ex in examples)
    E_tok = max(int(ex.features.token_bonds_src.shape[1]) for ex in examples)
    E_atom = max(int(ex.targets.atom_bonds_src.shape[1]) for ex in examples)

    cols: dict[str, list[Tensor]] = {
        name: [] for name in (*_TOKEN_FIELDS, *_ATOM_FIELDS, *_TOKEN_BOND_FIELDS)
    }
    lm_ids: list[Tensor] = []
    lm_mask: list[Tensor] = []
    chain_ids: list[str] = []
    row_offset = 0
    for ex in examples:
        f = ex.features
        for name in _TOKEN_FIELDS:
            value = getattr(f, name)
            if name == "lm_rows":
                has_lm = f.token_mask & (f.lm_positions > 0)
                value = value + row_offset * has_lm.long()
            cols[name].append(_pad(value, 1, L))
        for name in _ATOM_FIELDS:
            cols[name].append(_pad(getattr(f, name), 1, A))
        for name in _TOKEN_BOND_FIELDS:
            cols[name].append(_pad(getattr(f, name), 1, E_tok))
        lm_ids.append(_pad(f.lm_input_ids, 1, T, _PAD))
        lm_mask.append(_pad(f.lm_attention_mask, 1, T))
        chain_ids.extend(f.chain_ids)
        row_offset += f.num_chains

    interactions: InteractionConstraints | None = None
    if any(ex.features.interactions is not None for ex in examples):
        ics = [
            ex.features.interactions
            if ex.features.interactions is not None
            else empty_interaction_constraints(
                int(ex.features.token_mask.shape[0]), device=ex.features.token_mask.device
            )
            for ex in examples
        ]
        s_site = max(int(ic.site_src_tokens.shape[1]) for ic in ics)
        s_c = max(int(ic.contact_tok_a.shape[1]) for ic in ics)
        interactions = InteractionConstraints(
            site_src_tokens=torch.cat([_pad(ic.site_src_tokens, 1, s_site) for ic in ics], dim=0),
            site_partner_asym=torch.cat(
                [_pad(ic.site_partner_asym, 1, s_site) for ic in ics], dim=0
            ),
            site_mask=torch.cat([_pad(ic.site_mask, 1, s_site) for ic in ics], dim=0),
            site_group_id=torch.cat([_pad(ic.site_group_id, 1, s_site) for ic in ics], dim=0),
            contact_tok_a=torch.cat([_pad(ic.contact_tok_a, 1, s_c) for ic in ics], dim=0),
            contact_tok_b=torch.cat([_pad(ic.contact_tok_b, 1, s_c) for ic in ics], dim=0),
            contact_mask=torch.cat([_pad(ic.contact_mask, 1, s_c) for ic in ics], dim=0),
        )

    features = FoldFeatures(
        **{
            name: torch.cat(cols[name], dim=0)
            for name in (*_TOKEN_FIELDS, *_ATOM_FIELDS, *_TOKEN_BOND_FIELDS)
        },
        lm_input_ids=torch.cat(lm_ids, dim=0),
        lm_attention_mask=torch.cat(lm_mask, dim=0),
        chain_ids=chain_ids,
        interactions=interactions,
    )
    sym_groups: list[tuple[Tensor, Tensor] | None] = []
    homomer_refs: list[HomomerReference | None] = []
    for ex in examples:
        ex_batch = int(ex.targets.is_distillation.shape[0])
        if ex.targets.sym_groups and len(ex.targets.sym_groups) != ex_batch:
            raise ValueError(
                f"{ex.id}: sym_groups length ({len(ex.targets.sym_groups)}) must match "
                f"batch size ({ex_batch})"
            )
        if ex.targets.homomer_refs and len(ex.targets.homomer_refs) != ex_batch:
            raise ValueError(
                f"{ex.id}: homomer_refs length ({len(ex.targets.homomer_refs)}) must match "
                f"batch size ({ex_batch})"
            )
        sym_groups.extend(ex.targets.sym_groups if ex.targets.sym_groups else [None] * ex_batch)
        homomer_refs.extend(
            ex.targets.homomer_refs if ex.targets.homomer_refs else [None] * ex_batch
        )

    targets = FoldTargets(
        coords=torch.cat([_pad(ex.targets.coords, 1, A) for ex in examples], dim=0),
        resolved=torch.cat([_pad(ex.targets.resolved, 1, A) for ex in examples], dim=0),
        plddt=torch.cat([_pad(ex.targets.plddt, 1, A) for ex in examples], dim=0),
        frame_atom_idx=torch.cat([_pad(ex.targets.frame_atom_idx, 1, L) for ex in examples], dim=0),
        frame_valid=torch.cat([_pad(ex.targets.frame_valid, 1, L) for ex in examples], dim=0),
        **{
            name: torch.cat([_pad(getattr(ex.targets, name), 1, E_atom) for ex in examples], dim=0)
            for name in _ATOM_BOND_FIELDS
        },
        is_distillation=torch.cat([ex.targets.is_distillation for ex in examples], dim=0),
        sym_groups=sym_groups,
        homomer_refs=homomer_refs,
    )
    return FoldBatch(ids=[ex.id for ex in examples], features=features, targets=targets)


def collate_rows(
    rows: Sequence[Mapping[str, object]],
    *,
    crop_size: int,
    atoms_per_token_budget: int = 24,
    atom_pad_multiple: int = 32,
    atom_bucket_multiple: int | None = 512,
    pad_tokens_to_multiple: int = 1,
) -> FoldBatch:
    """``collate_examples`` over ``StructureDataset`` rows (``{"id", "example"}`` dicts)."""
    examples = [row["example"] for row in rows]
    return collate_examples(
        examples,  # ty: ignore[invalid-argument-type]  # rows are untyped dicts by the dataset contract
        crop_size=crop_size,
        atoms_per_token_budget=atoms_per_token_budget,
        atom_pad_multiple=atom_pad_multiple,
        atom_bucket_multiple=atom_bucket_multiple,
        pad_tokens_to_multiple=pad_tokens_to_multiple,
    )
