"""Modular pair / pairformer stacks and recurrence modes for ``oplm.fold``.

Provides:
- :class:`PairOnlyBlock` (alias :data:`PairUpdateBlock`): ``tri_mul_out -> tri_mul_in ->
  pair_transition``
- :class:`PairformerBlock`: ``tri_mul_out -> tri_mul_in -> tri_attn_start -> tri_attn_end ->
  pair_transition`` plus single track ``single_attn -> single_transition``
- :class:`PairStack`: sequence of pair-only or pairformer blocks with block-level checkpointing
- :class:`ContractiveRecurrence` (alias :data:`Recurrence`), :class:`ResidualRecurrence`,
  :class:`NoRecurrence`, and factories :func:`make_pair_block` / :func:`make_recurrence`.
"""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING, Any, overload

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from oplm.fold.attention import AttentionBackend, pair_biased_attention
from oplm.fold.configuration_fold import FoldConfig
from oplm.fold.ffn import (
    GatedMLP,
    RowSharedDropout,
    Transition,
    make_fold_norm,
    make_pair_dropout,
    map_rows,
)
from oplm.fold.triattn import TriangleAttention
from oplm.fold.trimul import Backend, TriangleMultiplication

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from torch import Tensor

__all__ = [
    "ContractiveRecurrence",
    "GatedMLP",
    "NoRecurrence",
    "PairOnlyBlock",
    "PairStack",
    "PairUpdateBlock",
    "PairformerBlock",
    "Recurrence",
    "ResidualRecurrence",
    "RowSharedDropout",
    "SingleAttentionWithPairBias",
    "Transition",
    "cuda_bf16_autocast",
    "fp32_autocast_off",
    "make_pair_block",
    "make_recurrence",
    "map_rows",
    "pair_stack_kwargs",
    "unloaded",
]


def cuda_bf16_autocast(enabled: bool) -> contextlib.AbstractContextManager[Any]:
    """bf16 autocast on CUDA when ``enabled``; a null context otherwise (never warns on CPU)."""
    if enabled:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def fp32_autocast_off(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Disable any outer autocast for fp32-only math (coordinates, alignment, logits; spec §5.4)."""
    return torch.autocast(device_type=device.type, enabled=False)


def unloaded(p: Tensor) -> bool:
    """True unless transformers already loaded ``p`` (its ``_is_hf_initialized`` flag is set)."""
    return not getattr(p, "_is_hf_initialized", False)


def _make_pair_dropouts(dropout: float, dropout_mode: str) -> tuple[nn.Module, nn.Module]:
    """Return ``(dropout_row, dropout_col)``; line mode drops whole rows or whole columns."""
    if dropout_mode == "line":
        return (
            make_pair_dropout(dropout, "line", axis="row"),
            make_pair_dropout(dropout, "line", axis="col"),
        )
    shared = make_pair_dropout(dropout, dropout_mode, axis="row")
    return shared, shared


class PairOnlyBlock(nn.Module):
    """``z += drop(tri_out(z)); z += drop(tri_in(z)); z += transition(z)``."""

    def __init__(
        self,
        width: int,
        *,
        hidden_width: int | None = None,
        expansion: int = 4,
        ffn_type: str = "swiglu",
        norm_type: str = "layernorm",
        dropout: float = 0.0,
        dropout_mode: str = "row_shared",
        eps: float = 1e-5,
        chunk_size: int | None = 64,
        trimul_backend: Backend = "auto",
        row_chunk_size: int | None = None,
        moe_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.tri_mul_out = TriangleMultiplication(
            width,
            "outgoing",
            hidden_width=hidden_width,
            norm_type=norm_type,
            eps=eps,
            chunk_size=chunk_size,
            backend=trimul_backend,
        )
        self.tri_mul_in = TriangleMultiplication(
            width,
            "incoming",
            hidden_width=hidden_width,
            norm_type=norm_type,
            eps=eps,
            chunk_size=chunk_size,
            backend=trimul_backend,
        )
        self.pair_transition = Transition(
            width,
            expansion,
            ffn_type=ffn_type,
            norm_type=norm_type,
            eps=eps,
            row_chunk_size=row_chunk_size,
            moe_kwargs=moe_kwargs,
        )
        self.dropout = make_pair_dropout(dropout, dropout_mode, axis="row")
        self.has_moe: bool = bool(self.pair_transition.is_moe)

    def forward(
        self,
        z: Tensor,
        pair_mask: Tensor | None = None,
        *,
        mol_type: Tensor | None = None,
        asym_id: Tensor | None = None,
    ) -> Tensor:
        z = z + self.dropout(self.tri_mul_out(z, pair_mask))
        z = z + self.dropout(self.tri_mul_in(z, pair_mask))
        if getattr(self.pair_transition, "is_moe", False):
            return z + self.pair_transition(
                z, mol_type=mol_type, asym_id=asym_id, valid_mask=pair_mask
            )
        return z + self.pair_transition(z)


PairUpdateBlock = PairOnlyBlock


class SingleAttentionWithPairBias(nn.Module):
    """Pre-norm gated single-track self-attention biased by the pair representation."""

    def __init__(
        self,
        single_width: int,
        pair_width: int,
        num_heads: int,
        *,
        norm_type: str = "layernorm",
        eps: float = 1e-5,
        attention_backend: AttentionBackend = "auto",
        row_chunk_size: int | None = None,
    ) -> None:
        super().__init__()
        if single_width < 1:
            raise ValueError(f"single_width must be >= 1; got {single_width!r}")
        if pair_width < 1:
            raise ValueError(f"pair_width must be >= 1; got {pair_width!r}")
        if num_heads < 1:
            raise ValueError(f"num_heads must be >= 1; got {num_heads!r}")
        if single_width % num_heads:
            raise ValueError(
                f"single_width ({single_width}) must be divisible by num_heads ({num_heads})"
            )
        self.single_width = single_width
        self.pair_width = pair_width
        self.heads = num_heads  # read by head-wise Muon optimizer partitioning
        self.head_dim = single_width // num_heads
        self.attention_backend: AttentionBackend = attention_backend
        self.row_chunk_size = row_chunk_size

        self.s_norm = make_fold_norm(single_width, norm_type=norm_type, eps=eps)
        self.z_norm = make_fold_norm(pair_width, norm_type=norm_type, eps=eps)
        self.q_proj = nn.Linear(single_width, single_width, bias=False)
        self.k_proj = nn.Linear(single_width, single_width, bias=False)
        self.v_proj = nn.Linear(single_width, single_width, bias=False)
        self.bias_proj = nn.Linear(pair_width, num_heads, bias=False)
        self.gate_proj = nn.Linear(single_width, single_width, bias=False)
        self.gate_proj._is_sigmoid_gate = True  # ty: ignore[unresolved-attribute]  # read by optim
        self.out_proj = nn.Linear(single_width, single_width, bias=False)

    def forward(self, s: Tensor, z: Tensor, token_mask: Tensor | None = None) -> Tensor:
        b, n, _ = s.shape
        h, d = self.heads, self.head_dim
        sn = self.s_norm(s)
        q = self.q_proj(sn).view(b, n, h, d).transpose(1, 2)
        k = self.k_proj(sn).view(b, n, h, d).transpose(1, 2)
        v = self.v_proj(sn).view(b, n, h, d).transpose(1, 2)
        raw_bias = map_rows(
            lambda sl: self.bias_proj(self.z_norm(z[:, sl])),
            z.shape[1],
            self.row_chunk_size,
        )
        bias = raw_bias.permute(0, 3, 1, 2).contiguous()
        key_mask = None if token_mask is None else token_mask.to(torch.bool)
        attn = pair_biased_attention(
            q, k, v, bias, key_mask=key_mask, backend=self.attention_backend
        )
        merged = attn.transpose(1, 2).reshape(b, n, h * d)
        return self.out_proj(merged * torch.sigmoid(self.gate_proj(sn)))


class PairformerBlock(nn.Module):
    """Pairformer block: TriMul out/in, TriAttn start/end, pair transition, and single track."""

    def __init__(
        self,
        pair_width: int,
        single_width: int,
        *,
        single_heads: int,
        tri_mul_hidden_width: int | None = None,
        tri_attn_heads: int = 4,
        tri_attn_head_dim: int = 32,
        expansion: int = 4,
        pair_ffn_type: str = "swiglu",
        single_ffn_type: str = "swiglu",
        norm_type: str = "layernorm",
        eps: float = 1e-5,
        dropout: float = 0.0,
        dropout_mode: str = "row_shared",
        attention_backend: AttentionBackend = "auto",
        trimul_backend: Backend = "auto",
        chunk_size: int | None = 64,
        row_chunk_size: int | None = None,
        pair_moe_kwargs: Mapping[str, Any] | None = None,
        single_moe_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.tri_mul_out = TriangleMultiplication(
            pair_width,
            "outgoing",
            hidden_width=tri_mul_hidden_width,
            norm_type=norm_type,
            eps=eps,
            chunk_size=chunk_size,
            backend=trimul_backend,
        )
        self.tri_mul_in = TriangleMultiplication(
            pair_width,
            "incoming",
            hidden_width=tri_mul_hidden_width,
            norm_type=norm_type,
            eps=eps,
            chunk_size=chunk_size,
            backend=trimul_backend,
        )
        self.tri_attn_start = TriangleAttention(
            pair_width,
            tri_attn_head_dim,
            tri_attn_heads,
            orientation="starting",
            norm_type=norm_type,
            eps=eps,
            backend=trimul_backend,
            row_chunk_size=row_chunk_size,
        )
        self.tri_attn_end = TriangleAttention(
            pair_width,
            tri_attn_head_dim,
            tri_attn_heads,
            orientation="ending",
            norm_type=norm_type,
            eps=eps,
            backend=trimul_backend,
            row_chunk_size=row_chunk_size,
        )
        self.pair_transition = Transition(
            pair_width,
            expansion,
            ffn_type=pair_ffn_type,
            norm_type=norm_type,
            eps=eps,
            row_chunk_size=row_chunk_size,
            moe_kwargs=pair_moe_kwargs,
        )
        self.dropout_row, self.dropout_col = _make_pair_dropouts(dropout, dropout_mode)
        self.single_attn = SingleAttentionWithPairBias(
            single_width,
            pair_width,
            single_heads,
            norm_type=norm_type,
            eps=eps,
            attention_backend=attention_backend,
            row_chunk_size=row_chunk_size,
        )
        self.single_transition = Transition(
            single_width,
            expansion,
            ffn_type=single_ffn_type,
            norm_type=norm_type,
            eps=eps,
            moe_kwargs=single_moe_kwargs,
        )
        self.has_moe: bool = bool(self.pair_transition.is_moe or self.single_transition.is_moe)

    def forward(
        self,
        z: Tensor,
        s: Tensor,
        pair_mask: Tensor | None = None,
        token_mask: Tensor | None = None,
        *,
        mol_type: Tensor | None = None,
        asym_id: Tensor | None = None,
        triattn_kv_lengths: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        z = z + self.dropout_row(self.tri_mul_out(z, pair_mask))
        z = z + self.dropout_row(self.tri_mul_in(z, pair_mask))
        if triattn_kv_lengths is not None:
            z = z + self.dropout_row(
                self.tri_attn_start(z, pair_mask, kv_lengths=triattn_kv_lengths)
            )
            z = z + self.dropout_col(self.tri_attn_end(z, pair_mask, kv_lengths=triattn_kv_lengths))
        else:
            z = z + self.dropout_row(self.tri_attn_start(z, pair_mask))
            z = z + self.dropout_col(self.tri_attn_end(z, pair_mask))
        if getattr(self.pair_transition, "is_moe", False):
            z = z + self.pair_transition(
                z, mol_type=mol_type, asym_id=asym_id, valid_mask=pair_mask
            )
        else:
            z = z + self.pair_transition(z)
        s = s + self.single_attn(s, z, token_mask)
        if getattr(self.single_transition, "is_moe", False):
            s = s + self.single_transition(s, mol_type=mol_type, valid_mask=token_mask)
        else:
            s = s + self.single_transition(s)
        return z, s


def pair_stack_kwargs(config: FoldConfig, *, force_dense_ffn: bool = False) -> dict[str, Any]:
    """Block kwargs shared by every pair-only stack built from ``config``."""
    pair_ffn = (
        "swiglu" if force_dense_ffn and config.pair_ffn_type == "moe" else config.pair_ffn_type
    )
    kwargs: dict[str, Any] = {
        "hidden_width": config.resolved_trimul_hidden_width,
        "expansion": config.transition_expansion,
        "ffn_type": pair_ffn,
        "norm_type": config.norm_type,
        "dropout": config.trunk_dropout,
        "dropout_mode": config.dropout_mode,
        "eps": config.layer_norm_eps,
        "chunk_size": config.trimul_chunk_size,
        "trimul_backend": config.trimul_backend,
        "row_chunk_size": config.inference_chunk_size,
    }
    if pair_ffn == "moe":
        kwargs["moe_kwargs"] = config.moe_kwargs(num_groups=14)
    return kwargs


def _resolve_block_type(
    config: FoldConfig, *, force_pair_only: bool = False, block_type: str | None = None
) -> str:
    if force_pair_only:
        return "pair_only"
    resolved = config.trunk_block_type if block_type is None else block_type
    if resolved not in ("pair_only", "pairformer"):
        raise ValueError(f"block_type must be 'pair_only' or 'pairformer'; got {resolved!r}.")
    return resolved


def make_pair_block(
    config: FoldConfig,
    *,
    force_pair_only: bool = False,
    block_type: str | None = None,
    force_dense_ffn: bool = False,
) -> nn.Module:
    """Build one :class:`PairOnlyBlock` or :class:`PairformerBlock` from ``config``."""
    resolved = _resolve_block_type(config, force_pair_only=force_pair_only, block_type=block_type)
    if resolved == "pairformer":
        pair_ffn = (
            "swiglu" if force_dense_ffn and config.pair_ffn_type == "moe" else config.pair_ffn_type
        )
        single_ffn = (
            "swiglu"
            if force_dense_ffn and config.single_ffn_type == "moe"
            else config.single_ffn_type
        )
        return PairformerBlock(
            config.pair_width,
            config.single_width,
            single_heads=config.single_heads,
            tri_mul_hidden_width=config.resolved_trimul_hidden_width,
            tri_attn_heads=config.tri_attn_heads,
            tri_attn_head_dim=config.tri_attn_head_dim,
            expansion=config.transition_expansion,
            pair_ffn_type=pair_ffn,
            single_ffn_type=single_ffn,
            norm_type=config.norm_type,
            eps=config.layer_norm_eps,
            dropout=config.trunk_dropout,
            dropout_mode=config.dropout_mode,
            attention_backend=config.attention_backend,
            trimul_backend=config.trimul_backend,
            chunk_size=config.trimul_chunk_size,
            row_chunk_size=config.inference_chunk_size,
            pair_moe_kwargs=config.moe_kwargs(num_groups=14) if pair_ffn == "moe" else None,
            single_moe_kwargs=config.moe_kwargs(num_groups=4) if single_ffn == "moe" else None,
        )
    return PairOnlyBlock(
        config.pair_width, **pair_stack_kwargs(config, force_dense_ffn=force_dense_ffn)
    )


class PairStack(nn.Module):
    """A sequence of :class:`PairOnlyBlock` or :class:`PairformerBlock` (``layers.N``)."""

    @overload
    def __init__(
        self,
        num_blocks: int,
        width_or_config: FoldConfig,
        *,
        force_pair_only: bool = False,
        block_type: str | None = None,
        force_dense_ffn: bool = False,
    ) -> None: ...

    @overload
    def __init__(self, num_blocks: int, width_or_config: int, **block_kwargs: Any) -> None: ...

    def __init__(
        self,
        num_blocks: int,
        width_or_config: int | FoldConfig,
        *,
        force_pair_only: bool = False,
        block_type: str | None = None,
        force_dense_ffn: bool = False,
        **block_kwargs: Any,
    ) -> None:
        super().__init__()
        if isinstance(width_or_config, FoldConfig):
            if block_kwargs:
                raise TypeError(
                    "Unexpected keyword arguments when constructing PairStack from FoldConfig: "
                    f"{sorted(block_kwargs)}"
                )
            resolved = _resolve_block_type(
                width_or_config, force_pair_only=force_pair_only, block_type=block_type
            )
            self.is_pairformer = resolved == "pairformer"
            self.layers = nn.ModuleList(
                [
                    make_pair_block(
                        width_or_config,
                        force_pair_only=force_pair_only,
                        block_type=resolved,
                        force_dense_ffn=force_dense_ffn,
                    )
                    for _ in range(num_blocks)
                ]
            )
        else:
            if force_pair_only or block_type is not None or force_dense_ffn:
                raise TypeError(
                    "force_pair_only, block_type, and force_dense_ffn are only valid when "
                    "passing a FoldConfig."
                )
            self.is_pairformer = False
            self.layers = nn.ModuleList(
                [PairOnlyBlock(width_or_config, **block_kwargs) for _ in range(num_blocks)]
            )
        self.has_moe: bool = any(bool(getattr(layer, "has_moe", False)) for layer in self.layers)
        self.gradient_checkpointing = False

    @classmethod
    def from_config(
        cls,
        num_blocks: int,
        config: FoldConfig,
        *,
        force_pair_only: bool = False,
        block_type: str | None = None,
        force_dense_ffn: bool = False,
    ) -> PairStack:
        """Construct a :class:`PairStack` from a :class:`FoldConfig`."""
        return cls(
            num_blocks,
            config,
            force_pair_only=force_pair_only,
            block_type=block_type,
            force_dense_ffn=force_dense_ffn,
        )

    def forward(
        self,
        z: Tensor,
        pair_mask: Tensor | None = None,
        *,
        s: Tensor | None = None,
        token_mask: Tensor | None = None,
        mol_type: Tensor | None = None,
        asym_id: Tensor | None = None,
        triattn_kv_lengths: Tensor | None = None,
    ) -> Any:
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        ckpt_kwargs: dict[str, Any] = {}
        if use_ckpt and self.has_moe:
            from oplm.fold.moe import moe_checkpoint_context

            ckpt_kwargs["context_fn"] = moe_checkpoint_context
        if self.is_pairformer:
            if s is None:
                raise ValueError("Pairformer PairStack requires single tensor `s`.")
            for layer in self.layers:
                if use_ckpt:

                    def _pf_layer(
                        z_in: Tensor, s_in: Tensor, blk: nn.Module = layer
                    ) -> tuple[Tensor, Tensor]:
                        return blk(
                            z_in,
                            s_in,
                            pair_mask,
                            token_mask,
                            mol_type=mol_type,
                            asym_id=asym_id,
                            triattn_kv_lengths=triattn_kv_lengths,
                        )

                    z, s = checkpoint(_pf_layer, z, s, use_reentrant=False, **ckpt_kwargs)
                else:
                    z, s = layer(
                        z,
                        s,
                        pair_mask,
                        token_mask,
                        mol_type=mol_type,
                        asym_id=asym_id,
                        triattn_kv_lengths=triattn_kv_lengths,
                    )
            return z, s
        for layer in self.layers:
            if use_ckpt:

                def _po_layer(z_in: Tensor, blk: nn.Module = layer) -> Tensor:
                    return blk(z_in, pair_mask, mol_type=mol_type, asym_id=asym_id)

                z = checkpoint(_po_layer, z, use_reentrant=False, **ckpt_kwargs)
            else:
                z = layer(z, pair_mask, mol_type=mol_type, asym_id=asym_id)
        return z


def _inverse_softplus(y: float) -> float:
    return math.log(math.expm1(y))


def _validate_loop_args(num_loops: int, grad_loops: int | None) -> int:
    if num_loops < 1:
        raise ValueError(f"num_loops must be >= 1; got {num_loops!r}")
    if grad_loops is not None and grad_loops < 0:
        raise ValueError(f"grad_loops must be >= 0 or None; got {grad_loops!r}")
    return 0 if grad_loops is None else max(num_loops - grad_loops, 0)


def _resolve_initial_z(
    init_state: Callable[[Tensor], Tensor],
    inject: Callable[[int], Tensor],
    z0: Tensor | None,
    no_grad_loops: int,
) -> tuple[Tensor, Tensor | None]:
    """Return ``(z_state, cached_inj0)`` without double-evaluating ``inject(0)``."""
    if z0 is not None:
        return z0, None
    if no_grad_loops > 0:
        with torch.no_grad():
            inj0 = inject(0)
            return init_state(inj0), inj0
    inj0 = inject(0)
    return init_state(inj0), inj0


class ContractiveRecurrence(nn.Module):
    """``z_t = trunk(a ⊙ z_{t-1} + input_norm(inject_t) @ Bᵀ)`` and readout + coda.

    When ``single_width`` is set (hybrid Pairformer + contractive mode, Spec §5.4 Axis 2),
    ``z`` runs contractive ``parcae`` dynamics while ``s`` runs zero-initialized residual
    recycling ``s_init + s_recycle_proj(s_recycle_norm(s_prev))`` on every loop (including
    ``t == 0`` so recycle parameters always enter autograd under DDP).
    """

    def __init__(
        self,
        width: int,
        *,
        coda_blocks: int,
        single_width: int | None = None,
        norm_type: str = "layernorm",
        eps: float = 1e-5,
        **block_kwargs: Any,
    ) -> None:
        super().__init__()
        self.width = width
        self.single_width = single_width
        self.input_norm = make_fold_norm(width, norm_type=norm_type, eps=eps)
        self.log_delta = nn.Parameter(torch.empty(width))
        self.log_state_decay = nn.Parameter(torch.empty(width))
        self.input_matrix_continuous = nn.Parameter(torch.empty(width, width))
        self.out_proj = nn.Linear(width, width, bias=False)
        self.out_proj._init_identity = True  # ty: ignore[unresolved-attribute]  # read by _init_weights
        if single_width is not None:
            self.s_recycle_norm: nn.Module | None = make_fold_norm(
                single_width, norm_type=norm_type, eps=eps
            )
            self.s_recycle_proj: nn.Linear | None = nn.Linear(
                single_width, single_width, bias=False
            )
            self.s_recycle_proj._init_zero = True  # ty: ignore[unresolved-attribute]  # read by _init_weights
        else:
            self.s_recycle_norm = None
            self.s_recycle_proj = None
        self.output_stack = PairStack(
            coda_blocks, width, norm_type=norm_type, eps=eps, **block_kwargs
        )
        self.gradient_checkpointing = False
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Init: ``delta0 = 0.5 ln 5`` (``a = sqrt(1/5)``), ``B = delta0 I``, ``out = I``."""
        delta0 = 0.5 * math.log(5.0)
        if unloaded(self.log_delta):
            nn.init.constant_(self.log_delta, _inverse_softplus(delta0))
        if unloaded(self.log_state_decay):
            nn.init.zeros_(self.log_state_decay)
        for p in (self.input_matrix_continuous, self.out_proj.weight):
            if unloaded(p):
                with torch.no_grad():
                    p.copy_(torch.eye(self.width, device=p.device, dtype=p.dtype))
        if self.s_recycle_proj is not None and unloaded(self.s_recycle_proj.weight):
            nn.init.zeros_(self.s_recycle_proj.weight)

    def dynamics(self) -> tuple[Tensor, Tensor]:
        """``(a, B)``: the per-channel decay ``(D,)`` and the input matrix ``(D, D)``."""
        delta = F.softplus(self.log_delta)
        a = torch.exp(-delta * torch.exp(self.log_state_decay))
        return a, delta[:, None] * self.input_matrix_continuous

    def init_state(self, like: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """Truncated-normal ``z_0`` (std ``sqrt(2 / (5 D))``, clipped at 3σ), drawn in fp32."""
        std = math.sqrt(2.0 / (5.0 * like.shape[-1]))
        state = torch.empty(like.shape, dtype=torch.float32, device=like.device)
        nn.init.trunc_normal_(state, 0.0, std, -3 * std, 3 * std, generator=generator)
        return state.to(like.dtype)

    def _update_z(self, z: Tensor, inj: Tensor, a: Tensor, b_mat: Tensor) -> Tensor:
        return a * z + F.linear(self.input_norm(inj).to(z.dtype), b_mat)

    def _recycle_s(self, s_init: Tensor, s_prev: Tensor) -> Tensor:
        assert self.s_recycle_norm is not None and self.s_recycle_proj is not None
        return s_init + self.s_recycle_proj(self.s_recycle_norm(s_prev)).to(s_init.dtype)

    def run(
        self,
        trunk: PairStack,
        inject: Callable[[int], Tensor],
        *,
        z0: Tensor | None = None,
        s_init: Tensor | None = None,
        pair_mask: Tensor | None = None,
        token_mask: Tensor | None = None,
        mol_type: Tensor | None = None,
        asym_id: Tensor | None = None,
        triattn_kv_lengths: Tensor | None = None,
        num_loops: int = 1,
        grad_loops: int | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Iterate the recurrence ``num_loops`` times, returning ``(z, s)``."""
        no_grad_loops = _validate_loop_args(num_loops, grad_loops)
        pairformer = trunk.is_pairformer
        if pairformer:
            if s_init is None:
                raise ValueError("Pairformer trunk requires `s_init`.")
            if self.s_recycle_norm is None or self.s_recycle_proj is None:
                raise ValueError(
                    "Pairformer trunk requires ContractiveRecurrence with single_width set."
                )

        z, cached_inj0 = _resolve_initial_z(self.init_state, inject, z0, no_grad_loops)
        a, b_mat = self.dynamics()
        a = a.to(z.dtype).view(1, 1, 1, -1)
        b_mat = b_mat.to(z.dtype)
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        ckpt_kwargs: dict[str, Any] = {}
        if use_ckpt and getattr(trunk, "has_moe", False):
            from oplm.fold.moe import moe_checkpoint_context

            ckpt_kwargs["context_fn"] = moe_checkpoint_context
        s_prev: Tensor | None = (
            torch.zeros_like(s_init) if pairformer and s_init is not None else None
        )

        for t in range(num_loops):
            if t < no_grad_loops:
                with torch.no_grad():
                    inj_t = cached_inj0 if (t == 0 and cached_inj0 is not None) else inject(t)
                    if t == 0:
                        cached_inj0 = None
                    z = self._update_z(z, inj_t, a, b_mat)
                    if pairformer:
                        assert s_init is not None and s_prev is not None
                        s_in_t = self._recycle_s(s_init, s_prev)
                        z, s_prev = trunk(
                            z,
                            pair_mask,
                            s=s_in_t,
                            token_mask=token_mask,
                            mol_type=mol_type,
                            asym_id=asym_id,
                            triattn_kv_lengths=triattn_kv_lengths,
                        )
                    else:
                        z = trunk(z, pair_mask, mol_type=mol_type, asym_id=asym_id)
            elif use_ckpt:
                if t == no_grad_loops and no_grad_loops > 0:
                    z = z.detach()
                    if s_prev is not None:
                        s_prev = s_prev.detach()
                if t == 0 and cached_inj0 is not None:
                    inj0 = cached_inj0
                    cached_inj0 = None
                    if pairformer:
                        assert s_init is not None and s_prev is not None

                        def _step0_pf(
                            z_p: Tensor,
                            s_p: Tensor,
                            inj_in: Tensor,
                            s_0: Tensor,
                            a_in: Tensor,
                            b_in: Tensor,
                        ) -> tuple[Tensor, Tensor]:
                            z_next = self._update_z(z_p, inj_in, a_in, b_in)
                            s_in_t = self._recycle_s(s_0, s_p)
                            return trunk(
                                z_next,
                                pair_mask,
                                s=s_in_t,
                                token_mask=token_mask,
                                mol_type=mol_type,
                                asym_id=asym_id,
                                triattn_kv_lengths=triattn_kv_lengths,
                            )

                        z, s_prev = checkpoint(
                            _step0_pf,
                            z,
                            s_prev,
                            inj0,
                            s_init,
                            a,
                            b_mat,
                            use_reentrant=False,
                            **ckpt_kwargs,
                        )
                    else:

                        def _step0(
                            z_p: Tensor, inj_in: Tensor, a_in: Tensor, b_in: Tensor
                        ) -> Tensor:
                            return trunk(
                                self._update_z(z_p, inj_in, a_in, b_in),
                                pair_mask,
                                mol_type=mol_type,
                                asym_id=asym_id,
                            )

                        z = checkpoint(
                            _step0,
                            z,
                            inj0,
                            a,
                            b_mat,
                            use_reentrant=False,
                            **ckpt_kwargs,
                        )
                elif pairformer:
                    assert s_init is not None and s_prev is not None

                    def _step_pf(
                        z_p: Tensor,
                        s_p: Tensor,
                        s_0: Tensor,
                        a_in: Tensor,
                        b_in: Tensor,
                        loop_idx: int = t,
                    ) -> tuple[Tensor, Tensor]:
                        z_next = self._update_z(z_p, inject(loop_idx), a_in, b_in)
                        s_in_t = self._recycle_s(s_0, s_p)
                        return trunk(
                            z_next,
                            pair_mask,
                            s=s_in_t,
                            token_mask=token_mask,
                            mol_type=mol_type,
                            asym_id=asym_id,
                            triattn_kv_lengths=triattn_kv_lengths,
                        )

                    z, s_prev = checkpoint(
                        _step_pf,
                        z,
                        s_prev,
                        s_init,
                        a,
                        b_mat,
                        use_reentrant=False,
                        **ckpt_kwargs,
                    )
                else:

                    def _step(z_p: Tensor, a_in: Tensor, b_in: Tensor, loop_idx: int = t) -> Tensor:
                        return trunk(
                            self._update_z(z_p, inject(loop_idx), a_in, b_in),
                            pair_mask,
                            mol_type=mol_type,
                            asym_id=asym_id,
                        )

                    z = checkpoint(
                        _step,
                        z,
                        a,
                        b_mat,
                        use_reentrant=False,
                        **ckpt_kwargs,
                    )
            else:
                if t == no_grad_loops and no_grad_loops > 0:
                    z = z.detach()
                    if s_prev is not None:
                        s_prev = s_prev.detach()
                inj_t = cached_inj0 if (t == 0 and cached_inj0 is not None) else inject(t)
                if t == 0:
                    cached_inj0 = None
                z = self._update_z(z, inj_t, a, b_mat)
                if pairformer:
                    assert s_init is not None and s_prev is not None
                    s_in_t = self._recycle_s(s_init, s_prev)
                    z, s_prev = trunk(
                        z,
                        pair_mask,
                        s=s_in_t,
                        token_mask=token_mask,
                        mol_type=mol_type,
                        asym_id=asym_id,
                        triattn_kv_lengths=triattn_kv_lengths,
                    )
                else:
                    z = trunk(z, pair_mask, mol_type=mol_type, asym_id=asym_id)
        return z, s_prev

    def readout(self, z: Tensor, pair_mask: Tensor | None = None) -> Tensor:
        """``output_stack(out_proj(z))`` — the pair every head consumes."""
        return self.output_stack(self.out_proj(z), pair_mask)


Recurrence = ContractiveRecurrence


class ResidualRecurrence(nn.Module):
    """AF3/OFold-style zero-initialized residual recycling on ``z`` (and optional ``s``)."""

    def __init__(
        self,
        width: int,
        *,
        coda_blocks: int = 0,
        single_width: int | None = None,
        norm_type: str = "layernorm",
        eps: float = 1e-5,
        **block_kwargs: Any,
    ) -> None:
        super().__init__()
        self.width = width
        self.single_width = single_width
        self.z_recycle_norm = make_fold_norm(width, norm_type=norm_type, eps=eps)
        self.z_recycle_proj = nn.Linear(width, width, bias=False)
        self.z_recycle_proj._init_zero = True  # ty: ignore[unresolved-attribute]  # read by _init_weights
        if single_width is not None:
            self.s_recycle_norm: nn.Module | None = make_fold_norm(
                single_width, norm_type=norm_type, eps=eps
            )
            self.s_recycle_proj: nn.Linear | None = nn.Linear(
                single_width, single_width, bias=False
            )
            self.s_recycle_proj._init_zero = True  # ty: ignore[unresolved-attribute]  # read by _init_weights
        else:
            self.s_recycle_norm = None
            self.s_recycle_proj = None
        self.output_stack: nn.Module = (
            PairStack(coda_blocks, width, norm_type=norm_type, eps=eps, **block_kwargs)
            if coda_blocks > 0
            else nn.Identity()
        )
        self.gradient_checkpointing = False
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Zero-initialize recycle projections, skipping tensors already loaded."""
        if unloaded(self.z_recycle_proj.weight):
            nn.init.zeros_(self.z_recycle_proj.weight)
        if self.s_recycle_proj is not None and unloaded(self.s_recycle_proj.weight):
            nn.init.zeros_(self.s_recycle_proj.weight)

    def init_state(self, like: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """Zero initial pair state matching ``like``."""
        del generator
        return torch.zeros_like(like)

    def _recycle_z(self, inj: Tensor, z_prev: Tensor) -> Tensor:
        return inj + self.z_recycle_proj(self.z_recycle_norm(z_prev)).to(inj.dtype)

    def _recycle_s(self, s_init: Tensor, s_prev: Tensor) -> Tensor:
        assert self.s_recycle_norm is not None and self.s_recycle_proj is not None
        return s_init + self.s_recycle_proj(self.s_recycle_norm(s_prev)).to(s_init.dtype)

    def run(
        self,
        trunk: PairStack,
        inject: Callable[[int], Tensor],
        *,
        z0: Tensor | None = None,
        s_init: Tensor | None = None,
        pair_mask: Tensor | None = None,
        token_mask: Tensor | None = None,
        mol_type: Tensor | None = None,
        asym_id: Tensor | None = None,
        triattn_kv_lengths: Tensor | None = None,
        num_loops: int = 1,
        grad_loops: int | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Iterate residual recycling ``num_loops`` times, returning ``(z, s)``."""
        no_grad_loops = _validate_loop_args(num_loops, grad_loops)
        pairformer = trunk.is_pairformer
        if pairformer:
            if s_init is None:
                raise ValueError("Pairformer trunk requires `s_init`.")
            if self.s_recycle_norm is None or self.s_recycle_proj is None:
                raise ValueError(
                    "Pairformer trunk requires ResidualRecurrence with single_width set."
                )

        z_prev, cached_inj0 = _resolve_initial_z(self.init_state, inject, z0, no_grad_loops)
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        ckpt_kwargs: dict[str, Any] = {}
        if use_ckpt and getattr(trunk, "has_moe", False):
            from oplm.fold.moe import moe_checkpoint_context

            ckpt_kwargs["context_fn"] = moe_checkpoint_context
        s_prev: Tensor | None = (
            torch.zeros_like(s_init) if pairformer and s_init is not None else None
        )

        for t in range(num_loops):
            if t < no_grad_loops:
                with torch.no_grad():
                    inj_t = cached_inj0 if (t == 0 and cached_inj0 is not None) else inject(t)
                    if t == 0:
                        cached_inj0 = None
                    z_in_t = self._recycle_z(inj_t, z_prev)
                    if pairformer:
                        assert s_init is not None and s_prev is not None
                        s_in_t = self._recycle_s(s_init, s_prev)
                        z_prev, s_prev = trunk(
                            z_in_t,
                            pair_mask,
                            s=s_in_t,
                            token_mask=token_mask,
                            mol_type=mol_type,
                            asym_id=asym_id,
                            triattn_kv_lengths=triattn_kv_lengths,
                        )
                    else:
                        z_prev = trunk(z_in_t, pair_mask, mol_type=mol_type, asym_id=asym_id)
            elif use_ckpt:
                if t == no_grad_loops and no_grad_loops > 0:
                    z_prev = z_prev.detach()
                    if s_prev is not None:
                        s_prev = s_prev.detach()
                if t == 0 and cached_inj0 is not None:
                    inj0 = cached_inj0
                    cached_inj0 = None
                    if pairformer:
                        assert s_init is not None and s_prev is not None

                        def _step0_pf(
                            z_p: Tensor, s_p: Tensor, inj_in: Tensor, s_0: Tensor
                        ) -> tuple[Tensor, Tensor]:
                            return trunk(
                                self._recycle_z(inj_in, z_p),
                                pair_mask,
                                s=self._recycle_s(s_0, s_p),
                                token_mask=token_mask,
                                mol_type=mol_type,
                                asym_id=asym_id,
                                triattn_kv_lengths=triattn_kv_lengths,
                            )

                        z_prev, s_prev = checkpoint(
                            _step0_pf,
                            z_prev,
                            s_prev,
                            inj0,
                            s_init,
                            use_reentrant=False,
                            **ckpt_kwargs,
                        )
                    else:

                        def _step0(z_p: Tensor, inj_in: Tensor) -> Tensor:
                            return trunk(
                                self._recycle_z(inj_in, z_p),
                                pair_mask,
                                mol_type=mol_type,
                                asym_id=asym_id,
                            )

                        z_prev = checkpoint(
                            _step0,
                            z_prev,
                            inj0,
                            use_reentrant=False,
                            **ckpt_kwargs,
                        )
                elif pairformer:
                    assert s_init is not None and s_prev is not None

                    def _step_pf(
                        z_p: Tensor, s_p: Tensor, s_0: Tensor, loop_idx: int = t
                    ) -> tuple[Tensor, Tensor]:
                        return trunk(
                            self._recycle_z(inject(loop_idx), z_p),
                            pair_mask,
                            s=self._recycle_s(s_0, s_p),
                            token_mask=token_mask,
                            mol_type=mol_type,
                            asym_id=asym_id,
                            triattn_kv_lengths=triattn_kv_lengths,
                        )

                    z_prev, s_prev = checkpoint(
                        _step_pf,
                        z_prev,
                        s_prev,
                        s_init,
                        use_reentrant=False,
                        **ckpt_kwargs,
                    )
                else:

                    def _step(z_p: Tensor, loop_idx: int = t) -> Tensor:
                        return trunk(
                            self._recycle_z(inject(loop_idx), z_p),
                            pair_mask,
                            mol_type=mol_type,
                            asym_id=asym_id,
                        )

                    z_prev = checkpoint(
                        _step,
                        z_prev,
                        use_reentrant=False,
                        **ckpt_kwargs,
                    )
            else:
                if t == no_grad_loops and no_grad_loops > 0:
                    z_prev = z_prev.detach()
                    if s_prev is not None:
                        s_prev = s_prev.detach()
                inj_t = cached_inj0 if (t == 0 and cached_inj0 is not None) else inject(t)
                if t == 0:
                    cached_inj0 = None
                z_in_t = self._recycle_z(inj_t, z_prev)
                if pairformer:
                    assert s_init is not None and s_prev is not None
                    s_in_t = self._recycle_s(s_init, s_prev)
                    z_prev, s_prev = trunk(
                        z_in_t,
                        pair_mask,
                        s=s_in_t,
                        token_mask=token_mask,
                        mol_type=mol_type,
                        asym_id=asym_id,
                        triattn_kv_lengths=triattn_kv_lengths,
                    )
                else:
                    z_prev = trunk(z_in_t, pair_mask, mol_type=mol_type, asym_id=asym_id)
        return z_prev, s_prev

    def readout(self, z: Tensor, pair_mask: Tensor | None = None) -> Tensor:
        """Apply optional pair-only ``output_stack`` (identity when ``coda_blocks == 0``)."""
        if isinstance(self.output_stack, nn.Identity):
            return z
        return self.output_stack(z, pair_mask)


class NoRecurrence(nn.Module):
    """Single-pass trunk execution with no recycling state."""

    def __init__(self, width: int, *, coda_blocks: int = 0, **block_kwargs: Any) -> None:
        super().__init__()
        self.width = width
        self.output_stack: nn.Module = (
            PairStack(coda_blocks, width, **block_kwargs) if coda_blocks > 0 else nn.Identity()
        )
        self.gradient_checkpointing = False

    def init_state(self, like: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """Zero tensor matching ``like`` (unused by single-pass execution)."""
        del generator
        return torch.zeros_like(like)

    def run(
        self,
        trunk: PairStack,
        inject: Callable[[int], Tensor],
        *,
        z0: Tensor | None = None,
        s_init: Tensor | None = None,
        pair_mask: Tensor | None = None,
        token_mask: Tensor | None = None,
        mol_type: Tensor | None = None,
        asym_id: Tensor | None = None,
        triattn_kv_lengths: Tensor | None = None,
        num_loops: int = 1,
        grad_loops: int | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Run one forward pass through ``trunk`` under the caller's gradient mode."""
        del z0
        _validate_loop_args(num_loops, grad_loops)
        z_in = inject(0)
        if trunk.is_pairformer:
            if s_init is None:
                raise ValueError("Pairformer trunk requires `s_init`.")
            z_out, s_out = trunk(
                z_in,
                pair_mask,
                s=s_init,
                token_mask=token_mask,
                mol_type=mol_type,
                asym_id=asym_id,
                triattn_kv_lengths=triattn_kv_lengths,
            )
            return z_out, s_out
        return trunk(z_in, pair_mask, mol_type=mol_type, asym_id=asym_id), None

    def readout(self, z: Tensor, pair_mask: Tensor | None = None) -> Tensor:
        """Apply optional pair-only ``output_stack`` (identity when ``coda_blocks == 0``)."""
        if isinstance(self.output_stack, nn.Identity):
            return z
        return self.output_stack(z, pair_mask)


def make_recurrence(
    config: FoldConfig,
) -> ContractiveRecurrence | ResidualRecurrence | NoRecurrence:
    """Construct the recurrence module selected by ``config.recurrence_type``."""
    kw = pair_stack_kwargs(config, force_dense_ffn=True)
    single_width = config.single_width if config.trunk_block_type == "pairformer" else None
    if config.recurrence_type == "contractive":
        return ContractiveRecurrence(
            config.pair_width,
            coda_blocks=config.coda_blocks,
            single_width=single_width,
            **kw,
        )
    if config.recurrence_type == "residual":
        return ResidualRecurrence(
            config.pair_width,
            coda_blocks=config.coda_blocks,
            single_width=single_width,
            **kw,
        )
    if config.recurrence_type == "none":
        return NoRecurrence(config.pair_width, coda_blocks=config.coda_blocks, **kw)
    raise ValueError(
        f"Unknown recurrence_type {config.recurrence_type!r}; "
        "expected 'contractive', 'residual', or 'none'."
    )
