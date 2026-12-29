"""Triangle attention (starting and ending nodes) with cuEquivariance dispatch."""

from __future__ import annotations

import inspect
from importlib import import_module
from typing import TYPE_CHECKING, Literal

import torch
from torch import nn
from torch.nn import functional as F

from oplm.fold.ffn import make_fold_norm, map_rows

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "Backend",
    "Orientation",
    "TriAttnPath",
    "TriangleAttention",
    "build_triattn_kv_lengths",
    "cueq_triattn_available",
    "resolve_triattn_path",
]

Orientation = Literal["starting", "ending"]
Backend = Literal["auto", "reference"]
TriAttnPath = Literal["cueq", "reference"]

_VALID_ORIENTATIONS: tuple[str, ...] = ("starting", "ending")
_VALID_BACKENDS: tuple[str, ...] = ("auto", "reference")
_CUEQ_DTYPES = (torch.float32, torch.bfloat16, torch.float16)

try:
    _cueq_triattn = import_module("cuequivariance_torch").triangle_attention
    _cueq_supports_kv_lengths = "kv_lengths" in inspect.signature(_cueq_triattn).parameters
except (ImportError, AttributeError):  # optional `fold` extra: absent, or lacking the symbol
    _cueq_triattn = None
    _cueq_supports_kv_lengths = False


def build_triattn_kv_lengths(token_mask: Tensor) -> Tensor:
    """Build ``(B, L, 1, 1, 1)`` int32 ``kv_lengths`` for a right-padded ``token_mask (B, L)``.

    Valid rows receive the sequence's valid token count and padded rows receive ``0``, matching
    ``cuequivariance_torch.mask_to_kv_lengths`` for right-padded sequence masks while allocating
    ``O(B * L)`` instead of scanning a ``(B, L, L)`` boolean mask.
    """
    tm = token_mask.to(torch.bool)
    valid_len = tm.sum(dim=-1, dtype=torch.int32)
    row_len = torch.where(tm, valid_len[:, None], torch.zeros_like(valid_len[:, None]))
    return row_len[:, :, None, None, None].contiguous()


def cueq_triattn_available() -> bool:
    """Whether ``cuequivariance_torch.triangle_attention`` is importable."""
    return _cueq_triattn is not None


def resolve_triattn_path(z: Tensor, *, backend: Backend, head_dim: int) -> TriAttnPath:
    """Pick the execution path: cuEquivariance on CUDA when ``auto`` and supported."""
    if backend == "reference" or not cueq_triattn_available() or not z.is_cuda:
        return "reference"
    if z.dtype not in _CUEQ_DTYPES or head_dim > 128 or head_dim % 8 != 0:
        return "reference"
    return "cueq"


def _reference_triangle_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    bias: Tensor,
    mask: Tensor | None,
    *,
    scale: float,
) -> Tensor:
    """Dense fp32-softmax triangle attention returning ``(B, N, H, Q, D)`` in ``v.dtype``.

    Rows with zero valid keys produce exact ``0.0`` (finite in forward and backward).
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale + bias.float()
        if mask is None:
            probs = F.softmax(logits, dim=-1)
        else:
            any_valid = mask.any(dim=-1, keepdim=True)
            masked = logits.masked_fill(~mask, float("-inf"))
            safe = torch.where(any_valid, masked, torch.zeros_like(masked))
            probs = F.softmax(safe, dim=-1) * any_valid.float()
    return torch.matmul(probs.to(v.dtype), v)


class TriangleAttention(nn.Module):
    """Triangular self-attention along pair rows (``starting``) or columns (``ending``).

    For ``ending``, transposing ``(I, J) -> (J, I)`` on ``z`` and ``mask`` before starting-node
    attention (and transposing the result back) produces the exact AF2 Alg. 14 bias ``b_{ki}``
    and column-wise key masking.
    """

    def __init__(
        self,
        pair_width: int,
        head_dim: int,
        num_heads: int,
        *,
        orientation: Orientation,
        norm_type: str = "layernorm",
        eps: float = 1e-5,
        backend: Backend = "auto",
        row_chunk_size: int | None = None,
    ) -> None:
        super().__init__()
        if orientation not in _VALID_ORIENTATIONS:
            raise ValueError(
                f"orientation must be one of {_VALID_ORIENTATIONS}, got {orientation!r}"
            )
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"backend must be one of {_VALID_BACKENDS}, got {backend!r}")
        if pair_width < 1:
            raise ValueError(f"pair_width must be >= 1, got {pair_width!r}")
        if head_dim < 1:
            raise ValueError(f"head_dim must be >= 1, got {head_dim!r}")
        if num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {num_heads!r}")
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps!r}")
        if row_chunk_size is not None and row_chunk_size < 1:
            raise ValueError(f"row_chunk_size must be >= 1 or None, got {row_chunk_size!r}")

        self.pair_width = pair_width
        self.head_dim = head_dim
        self.heads = num_heads
        self.orientation: Orientation = orientation
        self.norm_type = norm_type
        self.eps = eps
        self.backend: Backend = backend
        self.row_chunk_size = row_chunk_size
        self.scale = head_dim**-0.5

        hidden_dim = num_heads * head_dim
        self.norm = make_fold_norm(pair_width, norm_type=norm_type, eps=eps)
        self.q_proj = nn.Linear(pair_width, hidden_dim, bias=False)
        self.k_proj = nn.Linear(pair_width, hidden_dim, bias=False)
        self.v_proj = nn.Linear(pair_width, hidden_dim, bias=False)
        self.bias_proj = nn.Linear(pair_width, num_heads, bias=False)
        self.gate_proj = nn.Linear(pair_width, hidden_dim, bias=False)
        self.gate_proj._is_sigmoid_gate = True  # ty: ignore[unresolved-attribute]  # read by optim
        self.out_proj = nn.Linear(hidden_dim, pair_width, bias=False)

    def _compute_bias(self, z: Tensor) -> Tensor:
        """Compute shared pair bias ``(B, 1, H, L, L)`` from full ``z``."""
        # bias_proj(norm(z)) has shape (B, Q, K, H) -> (B, 1, H, Q, K)
        raw = map_rows(
            lambda sl: self.bias_proj(self.norm(z[:, sl])),
            z.shape[1],
            self.row_chunk_size,
        )
        return raw.permute(0, 3, 1, 2).unsqueeze(1).contiguous()

    def _attend_slice(
        self,
        z: Tensor,
        mask_bool: Tensor | None,
        bias: Tensor,
        sl: slice,
        *,
        path: TriAttnPath,
        kv_lengths: Tensor | None = None,
    ) -> Tensor:
        zn_sl = self.norm(z[:, sl])
        b, n_sl, length, _ = zn_sl.shape
        h, d = self.heads, self.head_dim
        q = self.q_proj(zn_sl).view(b, n_sl, length, h, d).permute(0, 1, 3, 2, 4)
        k = self.k_proj(zn_sl).view(b, n_sl, length, h, d).permute(0, 1, 3, 2, 4)
        v = self.v_proj(zn_sl).view(b, n_sl, length, h, d).permute(0, 1, 3, 2, 4)
        key_mask = None if mask_bool is None else mask_bool[:, sl, None, None, :]

        if path == "cueq":
            assert _cueq_triattn is not None
            if kv_lengths is not None and _cueq_supports_kv_lengths:
                kv_sl = kv_lengths[:, sl].contiguous()
                attn = _cueq_triattn(
                    q.contiguous(),
                    k.contiguous(),
                    v.contiguous(),
                    bias,
                    mask=None,
                    scale=self.scale,
                    kv_lengths=kv_sl,
                )
                attn = attn * (kv_sl > 0).to(attn.dtype)
            else:
                cueq_mask = None if key_mask is None else key_mask.contiguous()
                attn = _cueq_triattn(
                    q.contiguous(),
                    k.contiguous(),
                    v.contiguous(),
                    bias.float(),
                    mask=cueq_mask,
                    scale=self.scale,
                )
                if key_mask is not None:
                    attn = attn * key_mask.any(dim=-1, keepdim=True).to(attn.dtype)
        else:
            attn = _reference_triangle_attention(q, k, v, bias, key_mask, scale=self.scale)

        merged = attn.permute(0, 1, 3, 2, 4).reshape(b, n_sl, length, h * d)
        gated = merged * torch.sigmoid(self.gate_proj(zn_sl))
        return self.out_proj(gated)

    def forward(
        self,
        z: Tensor,
        mask: Tensor | None = None,
        *,
        kv_lengths: Tensor | None = None,
    ) -> Tensor:
        if z.ndim != 4 or z.shape[1] != z.shape[2]:
            raise ValueError(
                f"TriangleAttention expects square pair input (B, L, L, C), got {tuple(z.shape)}"
            )
        z_work = z.transpose(1, 2) if self.orientation == "ending" else z
        mask_bool: Tensor | None = None
        if mask is not None:
            if mask.shape != z.shape[:3]:
                raise ValueError(
                    f"TriangleAttention mask must have shape {tuple(z.shape[:3])}, "
                    f"got {tuple(mask.shape)}"
                )
            mask_work = mask.transpose(1, 2) if self.orientation == "ending" else mask
            mask_bool = mask_work.to(torch.bool)
        if kv_lengths is not None:
            expected_kv = (z.shape[0], z.shape[1], 1, 1, 1)
            if tuple(kv_lengths.shape) != expected_kv:
                raise ValueError(
                    f"kv_lengths must have shape {expected_kv}, got {tuple(kv_lengths.shape)}"
                )

        path = resolve_triattn_path(z_work, backend=self.backend, head_dim=self.head_dim)
        bias = self._compute_bias(z_work)
        out = map_rows(
            lambda sl: self._attend_slice(
                z_work, mask_bool, bias, sl, path=path, kv_lengths=kv_lengths
            ),
            z_work.shape[1],
            self.row_chunk_size,
        )
        return out.transpose(1, 2) if self.orientation == "ending" else out
