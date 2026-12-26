"""Modular norm, FFN, transition, row-chunking, and pair dropout primitives for ``oplm.fold``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn
from torch.nn import functional as F

from oplm.model.norm import OplmLayerNorm, OplmRMSNorm

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from torch import Tensor

__all__ = [
    "GatedMLP",
    "LineDropout",
    "RowSharedDropout",
    "SquaredReLUMLP",
    "Transition",
    "make_fold_ffn",
    "make_fold_norm",
    "make_pair_dropout",
    "map_rows",
]

_VALID_NORM_TYPES = ("layernorm", "rmsnorm")
_VALID_FFN_TYPES = ("swiglu", "geglu", "relu2", "moe")
_VALID_DROPOUT_MODES = ("row_shared", "line", "none")
_VALID_LINE_AXES = ("row", "col")


def make_fold_norm(
    width: int,
    *,
    norm_type: str = "layernorm",
    eps: float = 1e-5,
    bias: bool = True,
) -> OplmLayerNorm | OplmRMSNorm:
    """Construct a LayerNorm or RMSNorm with fp32 internal compute.

    Args:
        width: Feature dimension to normalize over.
        norm_type: One of ``"layernorm"`` or ``"rmsnorm"``.
        eps: Numerical stability epsilon.
        bias: Whether LayerNorm includes a learnable bias (ignored for RMSNorm).

    Raises:
        ValueError: If ``norm_type`` is not recognized.
    """
    if norm_type == "layernorm":
        return OplmLayerNorm(width, eps=eps, bias=bias)
    if norm_type == "rmsnorm":
        return OplmRMSNorm(width, eps=eps)
    raise ValueError(f"Unknown norm_type {norm_type!r}; expected one of {_VALID_NORM_TYPES}.")


def map_rows(fn: Callable[[slice], Tensor], n: int, rows: int | None) -> Tensor:
    """``fn(slice(None))``, or ``fn`` over row slices of ``rows`` stitched along axis 1.

    For per-position pair work at inference (docs/FOLD.md, *Inference memory and maximum length*):
    with gradients off and ``rows < n``, ``fn`` sees one slice of the ``n`` rows at a time and
    writes into one output, so its intermediates exist for one chunk only. ``fn`` must be per
    position along axis 1, so the result equals the whole call. Under autograd the whole call runs:
    block checkpointing already bounds training memory and chunking would only add a concat.
    """
    if rows is None or torch.is_grad_enabled() or n <= rows:
        return fn(slice(None))
    out: Tensor | None = None
    for start in range(0, n, rows):
        sl = slice(start, start + rows)
        y = fn(sl)
        if out is None:
            out = y.new_empty(y.shape[0], n, *y.shape[2:])
        out[:, sl] = y
    assert out is not None
    return out


class GatedMLP(nn.Module):
    """``down_proj(act(a) * b)``, ``a, b = gate_up_proj(x).chunk(2)`` (SwiGLU / GeGLU)."""

    def __init__(
        self, width: int, hidden: int, *, activation: Literal["silu", "gelu"] = "silu"
    ) -> None:
        super().__init__()
        if activation not in ("silu", "gelu"):
            raise ValueError(f"activation must be 'silu' or 'gelu'; got {activation!r}")
        self.activation: Literal["silu", "gelu"] = activation
        self.gate_up_proj = nn.Linear(width, 2 * hidden, bias=False)
        self.down_proj = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.gate_up_proj(x).chunk(2, dim=-1)
        gate = F.silu(a) if self.activation == "silu" else F.gelu(a)
        return self.down_proj(gate * b)


class SquaredReLUMLP(nn.Module):
    """Non-gated Primer-style FFN: ``down_proj(relu(up_proj(x)) ** 2)``."""

    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(width, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).square())


def make_fold_ffn(
    width: int,
    hidden: int,
    *,
    ffn_type: str = "swiglu",
    moe_kwargs: Mapping[str, Any] | None = None,
) -> nn.Module:
    """Construct the fold FFN selected by ``ffn_type``.

    Args:
        width: Input and output channel width.
        hidden: Intermediate hidden width.
        ffn_type: One of ``"swiglu"``, ``"geglu"``, ``"relu2"``, or ``"moe"``.
        moe_kwargs: Optional keyword arguments forwarded to
            :class:`~oplm.fold.moe.GeometricMoE` when ``ffn_type == "moe"``.

    Raises:
        ValueError: If ``ffn_type`` is not recognized.
    """
    if ffn_type == "swiglu":
        return GatedMLP(width, hidden, activation="silu")
    if ffn_type == "geglu":
        return GatedMLP(width, hidden, activation="gelu")
    if ffn_type == "relu2":
        return SquaredReLUMLP(width, hidden)
    if ffn_type == "moe":
        from oplm.fold.moe import GeometricMoE

        return GeometricMoE(width, hidden, **(moe_kwargs or {}))
    raise ValueError(f"Unknown ffn_type {ffn_type!r}; expected one of {_VALID_FFN_TYPES}.")


class Transition(nn.Module):
    """Pre-norm FFN returning the delta; the caller adds the residual.

    ``row_chunk_size`` runs it through :func:`map_rows`, so at inference the
    expanded intermediates exist for that many rows at a time.
    """

    def __init__(
        self,
        width: int,
        expansion: int = 4,
        *,
        ffn_type: str = "swiglu",
        norm_type: str = "layernorm",
        eps: float = 1e-5,
        row_chunk_size: int | None = None,
        moe_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if expansion < 1:
            raise ValueError(f"expansion must be >= 1; got {expansion!r}")
        if row_chunk_size is not None and row_chunk_size < 1:
            raise ValueError(f"row_chunk_size must be >= 1 or None; got {row_chunk_size!r}")
        self.norm = make_fold_norm(width, norm_type=norm_type, eps=eps)
        self.is_moe = ffn_type == "moe"
        self.mlp = make_fold_ffn(width, expansion * width, ffn_type=ffn_type, moe_kwargs=moe_kwargs)
        self.row_chunk_size = row_chunk_size

    def forward(
        self,
        x: Tensor,
        *,
        mol_type: Tensor | None = None,
        asym_id: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        if not self.is_moe:
            return map_rows(
                lambda sl: self.mlp(self.norm(x[:, sl])), x.shape[1], self.row_chunk_size
            )
        from oplm.fold.moe import modality_1d_groups, modality_2d_groups

        def _rows(sl: slice) -> Tensor:
            h = self.norm(x[:, sl])
            if x.ndim == 4:
                group_ids = (
                    modality_2d_groups(mol_type, asym_id, sl)
                    if mol_type is not None and asym_id is not None
                    else None
                )
            else:
                group_ids = modality_1d_groups(mol_type[:, sl]) if mol_type is not None else None
            mask_sl = valid_mask[:, sl].bool() if valid_mask is not None else None
            return self.mlp(h, group_ids=group_ids, valid_mask=mask_sl)

        return map_rows(_rows, x.shape[1], self.row_chunk_size)


class RowSharedDropout(nn.Module):
    """Dropout with one mask per (batch, column, channel), shared along the row axis.

    AF2-style "row-wise" dropout for the triangle updates; identity in eval or at ``p == 0``.
    """

    def __init__(self, p: float) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout must be in [0, 1); got {p!r}")
        self.p = p

    def forward(self, delta: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return delta
        shape = (delta.shape[0], 1, *delta.shape[2:])
        keep = torch.rand(shape, device=delta.device) >= self.p
        return delta * keep.to(delta.dtype) / (1.0 - self.p)


class LineDropout(nn.Module):
    """Dropout dropping whole rows (``axis="row"``) or columns (``axis="col"``) per channel.

    On a pair tensor ``(B, I, J, C)``: ``axis="row"`` samples mask shape ``(B, I, 1, C)`` so
    every column in a dropped row is zeroed together; ``axis="col"`` samples ``(B, 1, J, C)``
    so every row in a dropped column is zeroed together.
    """

    def __init__(self, p: float, axis: Literal["row", "col"]) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout must be in [0, 1); got {p!r}")
        if axis not in _VALID_LINE_AXES:
            raise ValueError(f"axis must be one of {_VALID_LINE_AXES}; got {axis!r}")
        self.p = p
        self.axis: Literal["row", "col"] = axis

    def forward(self, delta: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return delta
        if self.axis == "row":
            shape = (delta.shape[0], delta.shape[1], 1, *delta.shape[3:])
        else:
            shape = (delta.shape[0], 1, *delta.shape[2:])
        keep = torch.rand(shape, device=delta.device) >= self.p
        return delta * keep.to(delta.dtype) / (1.0 - self.p)


def make_pair_dropout(p: float, mode: str, axis: Literal["row", "col"] = "row") -> nn.Module:
    """Construct the pair-track dropout module selected by ``mode``.

    Args:
        p: Drop probability in ``[0, 1)``.
        mode: One of ``"row_shared"``, ``"line"``, or ``"none"``.
        axis: Line axis when ``mode == "line"`` (``"row"`` or ``"col"``).

    Raises:
        ValueError: If ``p``, ``mode``, or ``axis`` is invalid.
    """
    if not 0.0 <= p < 1.0:
        raise ValueError(f"dropout must be in [0, 1); got {p!r}")
    if mode == "row_shared":
        return RowSharedDropout(p)
    if mode == "line":
        return LineDropout(p, axis=axis)
    if mode == "none":
        return nn.Identity()
    raise ValueError(f"Unknown dropout mode {mode!r}; expected one of {_VALID_DROPOUT_MODES}.")
