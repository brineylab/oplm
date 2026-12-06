"""Pairwise features: relative positions, pair masks, outer ops, and distance bins."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "RelativePositionEncoding",
    "distance_bins",
    "outer_product_difference",
    "outer_sum",
    "pair_mask",
    "relpos_features",
]


def pair_mask(token_mask: Tensor) -> Tensor:
    """Outer product of the token mask, as float ``(B, L, L)``."""
    m = token_mask.float()
    return m[:, :, None] * m[:, None, :]


def outer_sum(row_vec: Tensor, col_vec: Tensor) -> Tensor:
    """``row_vec[:, i] + col_vec[:, j]`` -> ``(B, I, J, D)``."""
    return row_vec[:, :, None, :] + col_vec[:, None, :, :]


def outer_product_difference(x: Tensor) -> Tensor:
    """``cat[x_i * x_j, x_i - x_j]`` -> ``(B, L, L, 2D)``."""
    xi = x[:, :, None, :]
    xj = x[:, None, :, :]
    return torch.cat([xi * xj, xi - xj], dim=-1)


def distance_bins(coords: Tensor, boundaries: Tensor) -> Tensor:
    """Bin index ``sum(d > boundary)`` of pairwise distances between representative atoms.

    ``coords`` is ``(B, L, 3)``; the result is ``(B, L, L)`` long, values ``0..len(boundaries)``.
    """
    c = coords.float()
    d = torch.sqrt(((c[:, :, None, :] - c[:, None, :, :]) ** 2).sum(-1))
    return (d[..., None] > boundaries.to(d.device)).sum(-1).long()


def relpos_features(
    residue_index: Tensor,
    asym_id: Tensor,
    sym_id: Tensor,
    entity_id: Tensor,
    token_index: Tensor,
    *,
    r_max: int,
    s_max: int,
    row_slice: slice = slice(None),
) -> Tensor:
    """AF3/ESMFold2 relative-position one-hots, ``(B, I, L, 2*(2r+2) + 1 + (2s+2))``."""
    asym_i, asym_j = asym_id[:, row_slice, None], asym_id[:, None, :]
    res_i, res_j = residue_index[:, row_slice, None], residue_index[:, None, :]
    ent_i, ent_j = entity_id[:, row_slice, None], entity_id[:, None, :]
    tok_i, tok_j = token_index[:, row_slice, None], token_index[:, None, :]
    sym_i, sym_j = sym_id[:, row_slice, None], sym_id[:, None, :]
    same_chain = asym_i == asym_j
    same_residue = res_i == res_j
    same_entity = ent_i == ent_j
    d_res = (res_i - res_j + r_max).clamp(0, 2 * r_max)
    d_res = torch.where(same_chain, d_res, torch.full_like(d_res, 2 * r_max + 1))
    d_tok = (tok_i - tok_j + r_max).clamp(0, 2 * r_max)
    d_tok = torch.where(same_chain & same_residue, d_tok, torch.full_like(d_tok, 2 * r_max + 1))
    d_chain = (sym_i - sym_j + s_max).clamp(0, 2 * s_max)
    d_chain = torch.where(same_chain, torch.full_like(d_chain, 2 * s_max + 1), d_chain)
    return torch.cat(
        [
            F.one_hot(d_res.long(), 2 * r_max + 2).float(),
            F.one_hot(d_tok.long(), 2 * r_max + 2).float(),
            same_entity.float()[..., None],
            F.one_hot(d_chain.long(), 2 * s_max + 2).float(),
        ],
        dim=-1,
    )


class RelativePositionEncoding(nn.Module):
    """Linear embedding of :func:`relpos_features`."""

    def __init__(self, width: int, *, r_max: int, s_max: int) -> None:
        super().__init__()
        self.r_max, self.s_max = r_max, s_max
        feature_dim = 2 * (2 * r_max + 2) + 1 + (2 * s_max + 2)
        self.embed = nn.Linear(feature_dim, width, bias=False)

    def forward(
        self,
        residue_index: Tensor,
        asym_id: Tensor,
        sym_id: Tensor,
        entity_id: Tensor,
        token_index: Tensor,
        *,
        row_slice: slice = slice(None),
    ) -> Tensor:
        feats = relpos_features(
            residue_index,
            asym_id,
            sym_id,
            entity_id,
            token_index,
            r_max=self.r_max,
            s_max=self.s_max,
            row_slice=row_slice,
        )
        return self.embed(feats.to(self.embed.weight.dtype))
