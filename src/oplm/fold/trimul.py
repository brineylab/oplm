"""Triangle multiplicative update: staged reference and the ``TriangleMultiplication`` module.

Clean-room asymmetric triangle multiplicative update supporting decoupled persistent pair width
(``width``) and inner contraction width (``hidden_width``), separate ``proj_in_signal`` and
``proj_in_gate`` linear projections (tagged ``_is_sigmoid_gate = True`` alongside ``proj_gate``
for optimizer partitioning), LayerNorm or RMSNorm with fp32 internals, and explicit
cuEquivariance dispatch on CUDA when both widths are multiples of 32 and
``norm_type == "layernorm"``.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Literal

import torch
from torch import nn
from torch.nn import functional as F

from oplm.fold.ffn import make_fold_norm

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "TRIMUL_EPS",
    "Backend",
    "Direction",
    "TriMulPath",
    "TriangleMultiplication",
    "cueq_available",
    "fused_trimul",
    "resolve_trimul_path",
    "trimul_contract",
    "trimul_post",
    "trimul_pre",
    "trimul_reference",
]

Direction = Literal["outgoing", "incoming"]
TRIMUL_EPS = 1e-5
_EINSUM: dict[str, str] = {"outgoing": "bikd,bjkd->bijd", "incoming": "bkid,bkjd->bijd"}

Backend = Literal["auto", "reference"]
TriMulPath = Literal["fused_autograd", "reference"]
_VALID_BACKENDS: tuple[str, ...] = ("auto", "reference")
_FUSED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)

try:
    _cueq_trimul = import_module("cuequivariance_torch").triangle_multiplicative_update
except (ImportError, AttributeError):  # optional `fold` extra: absent, or lacking the symbol
    _cueq_trimul = None


def cueq_available() -> bool:
    """Whether ``cuequivariance_torch.triangle_multiplicative_update`` is importable."""
    return _cueq_trimul is not None


def resolve_trimul_path(
    z: Tensor,
    *,
    needs_grad: bool = False,
    backend: Backend,
    hidden_width: int | None = None,
    norm_type: str = "layernorm",
) -> TriMulPath:
    """Pick the execution path: cuEquivariance on CUDA when ``auto``, else reference."""
    del needs_grad
    if backend == "reference" or not cueq_available() or not z.is_cuda:
        return "reference"
    if norm_type != "layernorm":
        return "reference"
    width = z.shape[-1]
    inner = width if hidden_width is None else hidden_width
    if width % 32 or inner % 32 or z.dtype not in _FUSED_DTYPES:
        return "reference"
    return "fused_autograd"


def fused_trimul(
    z: Tensor,
    direction: Direction,
    mask: Tensor | None,
    *weights: Tensor | None,
    eps: float = TRIMUL_EPS,
) -> Tensor:
    """cuEquivariance ``triangle_multiplicative_update`` with the module's weight mapping."""
    if _cueq_trimul is None:
        raise RuntimeError("cuequivariance_torch is not installed; pip install 'oplm[fold]'")
    (
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        g_in_weight,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        g_out_weight,
    ) = weights
    if norm_in_bias is None or norm_out_bias is None:
        raise ValueError("cuEquivariance fused trimul requires LayerNorm affine biases.")
    return _cueq_trimul(
        z,
        direction=direction,
        mask=None if mask is None else mask.to(z.dtype),
        norm_in_weight=norm_in_weight,
        norm_in_bias=norm_in_bias,
        p_in_weight=p_in_weight,
        g_in_weight=g_in_weight,
        norm_out_weight=norm_out_weight,
        norm_out_bias=norm_out_bias,
        p_out_weight=p_out_weight,
        g_out_weight=g_out_weight,
        eps=eps,
    )


def _norm_fp32(x: Tensor, weight: Tensor, bias: Tensor | None, eps: float) -> Tensor:
    """LayerNorm (when ``bias`` is provided) or RMSNorm with fp32 internals, cast back."""
    shape = (x.shape[-1],)
    if bias is None:
        return F.rms_norm(x.float(), shape, weight.float(), eps).to(x.dtype)
    return F.layer_norm(x.float(), shape, weight.float(), bias.float(), eps).to(x.dtype)


def trimul_pre(
    z: Tensor,
    mask: Tensor | None,
    norm_in_weight: Tensor,
    norm_in_bias: Tensor | None,
    p_in_weight: Tensor,
    g_in_weight: Tensor,
    *,
    eps: float = TRIMUL_EPS,
) -> tuple[Tensor, Tensor, Tensor]:
    """Stage 1 (pointwise): normalize, project, gate, mask.

    Args:
        z: Pair block ``(B, I, J, D)``; must be square (``I == J``), as the contraction
            and the output gate broadcast require.
        mask: Pair validity ``(B, I, J)`` (bool or float); ``None`` means all valid.
        norm_in_weight: ``norm_start`` affine weight ``(D,)``.
        norm_in_bias: ``norm_start`` affine bias ``(D,)``, or ``None`` for RMSNorm.
        p_in_weight: Signal projection ``(2H, D)`` (``proj_in_signal.weight``).
        g_in_weight: Gate-logit projection ``(2H, D)`` (``proj_in_gate.weight``).
        eps: Normalization epsilon.

    Returns:
        ``(left, right, zn)``: the two contraction operands ``(B, I, J, H)`` in ``z``'s
        dtype and the normalized input ``(B, I, J, D)`` used by the output gate.
    """
    zn = _norm_fp32(z, norm_in_weight, norm_in_bias, eps)
    routed = F.linear(zn, p_in_weight) * torch.sigmoid(F.linear(zn, g_in_weight))
    if mask is not None:
        routed = routed * mask.to(routed.dtype).unsqueeze(-1)
    left, right = routed.chunk(2, dim=-1)
    return left, right, zn


def trimul_contract(
    left: Tensor, right: Tensor, direction: Direction, *, chunk_size: int | None = 64
) -> Tensor:
    """Stage 2, the only cross-row/column op: the triangular contraction in fp32.

    ``outgoing``: ``out[b,i,j] = sum_k left[b,i,k] * right[b,j,k]``;
    ``incoming``: ``out[b,i,j] = sum_k left[b,k,i] * right[b,k,j]``.
    The operands ``(B, I, J, H)`` must come from a square pair block (``I == J``).
    Output rows are chunked, bounding memory under ``no_grad``. The result is fp32.
    """
    # ponytail: chunking only bounds the no-grad forward; with grad this holds full fp32
    # `left` and `right` plus einsum permute copies. The fused cuEquivariance path is the
    # production kernel; this is the oracle/fallback.
    equation = _EINSUM[direction]
    right32 = right.float()
    n = left.shape[1]
    with torch.autocast(device_type=left.device.type, enabled=False):
        if chunk_size is None or n <= chunk_size:
            return torch.einsum(equation, left.float(), right32)
        chunks = []
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            left_chunk = left[:, start:end] if direction == "outgoing" else left[:, :, start:end]
            chunks.append(torch.einsum(equation, left_chunk.float(), right32))
        return torch.cat(chunks, dim=1)


def trimul_post(
    contracted: Tensor,
    zn: Tensor,
    norm_out_weight: Tensor,
    norm_out_bias: Tensor | None,
    p_out_weight: Tensor,
    g_out_weight: Tensor,
    *,
    eps: float = TRIMUL_EPS,
) -> Tensor:
    """Stage 3 (pointwise): normalize the contraction in fp32, project out, apply the gate."""
    normed = _norm_fp32(contracted, norm_out_weight, norm_out_bias, eps)
    mixed = F.linear(normed.to(zn.dtype), p_out_weight)
    return mixed * torch.sigmoid(F.linear(zn, g_out_weight))


def trimul_reference(
    z: Tensor,
    direction: Direction,
    mask: Tensor | None,
    norm_in_weight: Tensor,
    norm_in_bias: Tensor | None,
    p_in_weight: Tensor,
    g_in_weight: Tensor,
    norm_out_weight: Tensor,
    norm_out_bias: Tensor | None,
    p_out_weight: Tensor,
    g_out_weight: Tensor,
    *,
    eps: float = TRIMUL_EPS,
    chunk_size: int | None = 64,
) -> Tensor:
    """The differentiable staged reference (CPU path, backward oracle, fused-path oracle)."""
    left, right, zn = trimul_pre(
        z, mask, norm_in_weight, norm_in_bias, p_in_weight, g_in_weight, eps=eps
    )
    contracted = trimul_contract(left, right, direction, chunk_size=chunk_size)
    return trimul_post(
        contracted, zn, norm_out_weight, norm_out_bias, p_out_weight, g_out_weight, eps=eps
    )


class TriangleMultiplication(nn.Module):
    """One triangle multiplicative update, returning the delta.

    Supports asymmetric bottlenecks via ``hidden_width`` (defaults to ``width``). The residual
    add and pair dropout live in the pair-update block that owns this module. The pair block
    passed to ``forward`` must be square (``I == J``).
    """

    def __init__(
        self,
        width: int,
        direction: Direction,
        *,
        hidden_width: int | None = None,
        norm_type: str = "layernorm",
        eps: float = TRIMUL_EPS,
        chunk_size: int | None = 64,
        backend: Backend = "auto",
    ) -> None:
        super().__init__()
        if direction not in _EINSUM:
            raise ValueError(f"direction must be 'outgoing' or 'incoming', got {direction!r}")
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"backend must be one of {_VALID_BACKENDS}, got {backend!r}")
        if width < 1:
            raise ValueError(f"width must be >= 1, got {width!r}")
        resolved_hidden = width if hidden_width is None else hidden_width
        if resolved_hidden < 1:
            raise ValueError(f"hidden_width must be >= 1 or None, got {hidden_width!r}")
        self.width = width
        self.hidden_width = resolved_hidden
        self.direction: Direction = direction
        self.norm_type = norm_type
        self.eps = eps
        self.chunk_size = chunk_size
        self.backend: Backend = backend
        self.norm_start = make_fold_norm(width, norm_type=norm_type, eps=eps)
        self.norm_mix = make_fold_norm(resolved_hidden, norm_type=norm_type, eps=eps)
        self.proj_in_signal = nn.Linear(width, 2 * resolved_hidden, bias=False)
        self.proj_in_gate = nn.Linear(width, 2 * resolved_hidden, bias=False)
        self.proj_emit = nn.Linear(resolved_hidden, width, bias=False)
        self.proj_gate = nn.Linear(width, width, bias=False)
        self.proj_in_gate._is_sigmoid_gate = True  # ty: ignore[unresolved-attribute]  # read by optim
        self.proj_gate._is_sigmoid_gate = True  # ty: ignore[unresolved-attribute]  # read by optim

    def kernel_weights(self) -> tuple[Tensor | None, ...]:
        """The eight functional/cuEquivariance operands in cuEq parameter order."""
        return (
            self.norm_start.weight,
            getattr(self.norm_start, "bias", None),
            self.proj_in_signal.weight,
            self.proj_in_gate.weight,
            self.norm_mix.weight,
            getattr(self.norm_mix, "bias", None),
            self.proj_emit.weight,
            self.proj_gate.weight,
        )

    def forward(self, z: Tensor, mask: Tensor | None = None) -> Tensor:
        norm_in_w, norm_in_b, p_in_w, g_in_w, norm_out_w, norm_out_b, p_out_w, g_out_w = (
            self.kernel_weights()
        )
        assert norm_in_w is not None and p_in_w is not None and g_in_w is not None
        assert norm_out_w is not None and p_out_w is not None and g_out_w is not None
        path = resolve_trimul_path(
            z,
            backend=self.backend,
            hidden_width=self.hidden_width,
            norm_type=self.norm_type,
        )
        if path == "reference":
            return trimul_reference(
                z,
                self.direction,
                mask,
                norm_in_w,
                norm_in_b,
                p_in_w,
                g_in_w,
                norm_out_w,
                norm_out_b,
                p_out_w,
                g_out_w,
                eps=self.eps,
                chunk_size=self.chunk_size,
            )
        return fused_trimul(
            z,
            self.direction,
            mask,
            norm_in_w,
            norm_in_b,
            p_in_w,
            g_in_w,
            norm_out_w,
            norm_out_b,
            p_out_w,
            g_out_w,
            eps=self.eps,
        )
