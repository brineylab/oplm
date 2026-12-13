"""Multi-head self-attention: SDPA compute path with a manual softmax for attention weights."""

from __future__ import annotations

import inspect
import math
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F

from .canon_kernel import canon_conv_qkv_kernel
from .conv import CanonConv
from .conv import _use_kernel as _use_canon_kernel
from .masking import segment_attention_mask
from .norm import OplmLayerNorm, make_norm
from .rope import RotaryEmbedding

if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import BlockMask

    from .configuration_oplm import OplmConfig

__all__ = ["OplmAttention"]


def _flash_attn_has_split_window(fwd_fn: Any) -> bool:
    """Return True when ``_flash_attn_varlen_forward`` expects ``window_size_left/right``."""
    opoverload = getattr(fwd_fn, "_opoverload", None)
    schema = getattr(opoverload, "_schema", None)
    if schema is not None:
        return any(arg.name == "window_size_left" for arg in schema.arguments)
    return "window_size_left" in inspect.signature(fwd_fn).parameters


def _detect_flash_attn_varlen() -> tuple[Any, Any, bool] | None:
    """Detect ``flash_attn`` varlen forward/backward ops and window-arg convention once."""
    try:
        from flash_attn.flash_attn_interface import (  # ty: ignore[unresolved-import]  # optional CUDA dependency
            _flash_attn_varlen_backward,
            _flash_attn_varlen_forward,
        )
    except Exception:
        return None
    return (
        _flash_attn_varlen_forward,
        _flash_attn_varlen_backward,
        _flash_attn_has_split_window(_flash_attn_varlen_forward),
    )


def _detect_torch_varlen_attn() -> Any:
    """Detect PyTorch native ``torch.nn.attention.varlen.varlen_attn`` once."""
    try:
        from torch.nn.attention.varlen import varlen_attn
    except Exception:
        return None
    return varlen_attn


_FLASH_ATTN_VARLEN_FNS: tuple[Any, Any, bool] | None = _detect_flash_attn_varlen()
_HAS_FLASH_ATTN_VARLEN: bool = _FLASH_ATTN_VARLEN_FNS is not None
_TORCH_VARLEN_ATTN: Any = _detect_torch_varlen_attn()


def _has_hooks(module: nn.Module) -> bool:
    """Return True when any forward or backward hook is attached to ``module``."""
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


@torch.library.custom_op("oplm::fa2_varlen_fwd", mutates_args=())
def _fa2_varlen_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert _FLASH_ATTN_VARLEN_FNS is not None
    fwd_fn, _, split_window = _FLASH_ATTN_VARLEN_FNS
    if split_window:
        res = fwd_fn(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p=0.0,
            softmax_scale=scale,
            causal=False,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
            block_table=None,
        )
        return res[0], res[1]
    res = fwd_fn(
        q,
        k,
        v,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        dropout_p=0.0,
        softmax_scale=scale,
        causal=False,
        window_size=(-1, -1),
        softcap=0.0,
        alibi_slopes=None,
        return_softmax=False,
        block_table=None,
    )
    lse = res[1] if len(res) == 4 else res[5]
    return res[0], lse


@_fa2_varlen_fwd_op.register_fake
def _(q, k, v, cu_seqlens, max_seqlen, scale):  # noqa: ANN001, ANN202
    total_q, heads, _ = q.shape
    return torch.empty_like(q), torch.empty((heads, total_q), dtype=torch.float32, device=q.device)


@torch.library.custom_op("oplm::fa2_varlen_bwd", mutates_args=())
def _fa2_varlen_bwd_op(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert _FLASH_ATTN_VARLEN_FNS is not None
    _, bwd_fn, split_window = _FLASH_ATTN_VARLEN_FNS
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    if split_window:
        bwd_fn(
            dout,
            q,
            k,
            v,
            out,
            lse,
            dq,
            dk,
            dv,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p=0.0,
            softmax_scale=scale,
            causal=False,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            deterministic=False,
            rng_state=None,
        )
    else:
        bwd_fn(
            dout,
            q,
            k,
            v,
            out,
            lse,
            dq,
            dk,
            dv,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p=0.0,
            softmax_scale=scale,
            causal=False,
            window_size=(-1, -1),
            softcap=0.0,
            alibi_slopes=None,
            deterministic=False,
            rng_state=None,
        )
    return dq, dk, dv


@_fa2_varlen_bwd_op.register_fake
def _(dout, q, k, v, out, lse, cu_seqlens, max_seqlen, scale):  # noqa: ANN001, ANN202
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _fa2_varlen_setup_ctx(ctx, inputs, output):  # noqa: ANN001, ANN202
    q, k, v, cu_seqlens, max_seqlen, scale = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, cu_seqlens)
    ctx.max_seqlen = max_seqlen
    ctx.scale = scale


def _fa2_varlen_backward(ctx, dout, _dlse):  # noqa: ANN001, ANN202
    q, k, v, out, lse, cu_seqlens = ctx.saved_tensors
    dq, dk, dv = _fa2_varlen_bwd_op(
        dout.contiguous(),
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens,
        ctx.max_seqlen,
        ctx.scale,
    )
    return dq, dk, dv, None, None, None


_fa2_varlen_fwd_op.register_autograd(_fa2_varlen_backward, setup_context=_fa2_varlen_setup_ctx)


class OplmAttention(nn.Module):
    """Multi-head self-attention with an SDPA compute path and a manual-softmax path.

    Both paths share one set of parameters and one set of pre-attention
    transformations (Q/K/V projections, optional QK/V norm, RoPE); only the
    attention kernel differs. The default path calls
    `torch.nn.functional.scaled_dot_product_attention` with a `(B, 1, 1, T)`
    boolean key-padding mask, dispatching to a fused FlashAttention / memory-
    efficient kernel on CUDA (and the math backend on CPU). When
    `output_attentions=True` the manual scaled-dot-product softmax runs instead,
    since SDPA does not expose the attention weights.

    Norm wiring (controlled by `config.norm_strategy`, `config.qk_norm`,
    `config.qk_norm_mode`):

    * `qk_norm=True, qk_norm_mode="channel"` (default) installs per-head
      `q_norm`/`k_norm` modules on `d_head` and uses the canonical
      `1/sqrt(d_head)` attention-kernel scale.
    * `qk_norm=True, qk_norm_mode="l2"` instead L2-normalizes Q and K over
      `d_head` in fp32 and multiplies Q by a learned per-head scale
      (`qk_l2_scale`, shape `(num_attention_heads,)`); the attention kernel then
      runs with scale `1.0` (the score scale is folded into `qk_l2_scale`).
    * `qk_norm=True, qk_norm_mode="full"` is ESM-C's QK norm: one bias-free norm
      over the full `hidden_size` (all heads jointly), with the `1/sqrt(d_head)`
      kernel scale.
    * `qk_norm=False` leaves Q and K unnormalized (Identity) with the
      `1/sqrt(d_head)` kernel scale.
    * Under `norm_strategy == "hybrid"`, an additional `v_norm` is installed on
      `d_head` — this realises the paper's "QKV-norm" main method.
    * Under every other strategy, `v_norm` is `nn.Identity()`.

    Output gating (controlled by `config.attn_output_gate`): when `"sigmoid"` or
    `"silu"`, a `gate_proj` linear computes an elementwise, head-specific gate
    from the attention input — the post-SDPA G1 multiplicative gate of "Gated
    Attention for Large Language Models" (arXiv:2505.06708) — and the merged
    attention output is multiplied by `act(gate_proj(x))` before `o_proj`.
    `gate_proj` uses the standard trunc-normal init (as in the paper), so at
    init the gate sits near `act(0)` (0.5 for sigmoid, 0.0 for SiLU) and
    attenuates the attention write. `"none"` (default) adds no parameters.

    Value residual (controlled by `config.value_residual`): the ResFormer
    cross-layer value residual of arXiv:2410.17897. Layer 0 exposes its
    post-V-norm values v1 (third element of the forward return); every later
    layer blends its own values toward them after the V projection:
    `v' = lambda * v + (1 - lambda) * v1`. Under `"learnable"`, `lambda` is a
    per-layer scalar parameter (`value_residual_lambda`, layers > 0 only)
    initialized to `config.value_residual_lambda_init`; under `"fixed"` it is a
    constant buffer. `"none"` (default) adds no parameters and keeps the
    two-element forward return.

    Canon-B (controlled by `config.canon_enabled` + `"B" in
    config.canon_positions`): the "inside attention" Canon conv of "Physics of
    Language Models 4.1" (arXiv:2512.17351), equivalent to Primer's multi-DConv-
    head attention (arXiv:2109.08668). One depthwise `CanonConv` per stream
    (`conv_b_q`/`conv_b_k`/`conv_b_v`) runs on the projected, normed Q/K/V —
    after QK/V-norm and before the value residual and RoPE. The conv output is
    added back to its stream when `canon_residual=True` (default). `"none"` (the
    default empty `canon_positions`) adds no parameters.

    The output projection (`o_proj`) is marked `_is_residual_writer = True` so
    the `OplmPreTrainedModel._init_weights` hook can apply the
    `1/sqrt(2L)` residual-stream scaling defined in §15.1 of the architecture
    doc.
    """

    def __init__(self, config: OplmConfig, layer_idx: int = 0, *, num_loop_passes: int = 1) -> None:
        super().__init__()

        hidden_size = config.hidden_size
        num_heads = config.num_attention_heads
        head_dim = config.head_dim
        if head_dim * num_heads != hidden_size:
            raise ValueError(
                f"head_dim ({head_dim}) * num_attention_heads ({num_heads}) must equal "
                f"hidden_size ({hidden_size})."
            )

        self.hidden_size = hidden_size
        self.num_attention_heads = num_heads
        self.head_dim = head_dim
        self.attention_dropout = float(config.attention_dropout)
        self.hidden_dropout = float(config.hidden_dropout)
        self.norm_strategy = config.norm_strategy
        self.qk_norm_enabled = bool(config.qk_norm)
        self.qk_norm_mode = getattr(config, "qk_norm_mode", "channel")
        # True L2 QK-norm: a learned per-head temperature replaces the channel
        # norm + fixed score scale.
        self.qk_l2 = self.qk_norm_enabled and self.qk_norm_mode == "l2"

        # Attention-kernel score scale. L2 mode folds the scale into the learned
        # per-head multiplier on Q, so the kernel runs at 1.0; every other path
        # keeps the canonical 1/sqrt(head_dim).
        self.attn_scale = 1.0 if self.qk_l2 else 1.0 / math.sqrt(head_dim)

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        # Picked up by OplmPreTrainedModel._init_weights for the 1/sqrt(2L) scaling.
        self.o_proj._is_residual_writer = True  # ty: ignore[unresolved-attribute]  # nn.Module setattr

        # Post-SDPA output gate (arXiv:2505.06708, G1): elementwise multiplicative
        # gate on the merged attention output, computed from the attention input.
        # `gate_proj` is a plain Linear (generic trunc-normal init, regular Muon
        # matrix); `o_proj` remains the sole residual writer.
        self.attn_output_gate = getattr(config, "attn_output_gate", "none")
        if self.attn_output_gate not in {"none", "sigmoid", "silu"}:
            raise ValueError(
                f"Unknown attn_output_gate {self.attn_output_gate!r}; "
                "expected one of 'none', 'sigmoid', 'silu'."
            )
        if self.attn_output_gate != "none":
            self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # ResFormer value residual (arXiv:2410.17897): layer 0 exposes its values,
        # later layers blend toward them. The mixing scalar lives only on layers
        # > 0; "none" adds no parameters or buffers. Initialized directly at
        # construction (like qk_l2_scale), not through _init_weights; 1D, so it
        # lands in the no-decay AdamW group.
        self.layer_idx = layer_idx
        self.value_residual = getattr(config, "value_residual", "none")
        if self.value_residual not in {"none", "fixed", "learnable"}:
            raise ValueError(
                f"Unknown value_residual {self.value_residual!r}; "
                "expected one of 'none', 'fixed', 'learnable'."
            )
        self.value_residual_enabled = self.value_residual != "none"
        self.loop_untie_norms = bool(getattr(config, "loop_untie_norms", False)) and (
            num_loop_passes > 1
        )
        self.value_residual_lambda_init = float(getattr(config, "value_residual_lambda_init", 0.5))
        if self.value_residual_enabled and layer_idx > 0:
            lam_init = self.value_residual_lambda_init
            if self.value_residual == "learnable":
                self.value_residual_lambda = nn.Parameter(torch.full((1,), lam_init))
                if self.loop_untie_norms:
                    lambdas = nn.ParameterList(
                        [
                            nn.Parameter(torch.full((1,), lam_init))
                            for _ in range(num_loop_passes - 1)
                        ]
                    )
                    # Tagged on the ParameterList itself (the direct owner) so HF
                    # _initialize_weights runs _init_weights when these keys are missing.
                    lambdas._init_const = lam_init  # ty: ignore[unresolved-attribute]
                    self.loop_value_residual_lambdas = lambdas
            else:  # "fixed" — persistent buffer (compile/DDP + HF fast-init safe)
                self.register_buffer(
                    "value_residual_lambda", torch.tensor(lam_init), persistent=True
                )

        # Channel-mode QK norm installs per-head norm modules, full mode one norm over
        # all heads (bias-free, as in ESM-C); L2 mode and the disabled path leave them
        # as Identity (L2 normalization is functional).
        self.qk_full = self.qk_norm_enabled and self.qk_norm_mode == "full"
        if self.qk_full:
            if config.norm_type == "layernorm":
                self.q_norm = OplmLayerNorm(hidden_size, eps=config.norm_eps, bias=False)
                self.k_norm = OplmLayerNorm(hidden_size, eps=config.norm_eps, bias=False)
            else:
                self.q_norm = make_norm(config.norm_type, hidden_size, eps=config.norm_eps)
                self.k_norm = make_norm(config.norm_type, hidden_size, eps=config.norm_eps)
        elif self.qk_norm_enabled and not self.qk_l2:
            self.q_norm: nn.Module = make_norm(config.norm_type, head_dim, eps=config.norm_eps)
            self.k_norm: nn.Module = make_norm(config.norm_type, head_dim, eps=config.norm_eps)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

        # L2 mode's learned per-head scale. Initialized directly (not through the
        # generic _init_weights hook) to qk_norm_l2_scale_init or sqrt(head_dim);
        # 1D so it lands in the no-decay AdamW group.
        if self.qk_l2:
            scale_init_cfg = getattr(config, "qk_norm_l2_scale_init", None)
            scale_init = (
                float(scale_init_cfg) if scale_init_cfg is not None else math.sqrt(head_dim)
            )
            self.qk_l2_scale = nn.Parameter(torch.full((num_heads,), scale_init))

        # Hybrid strategy ("QKV-norm") also norms V; every other strategy leaves V alone.
        if config.norm_strategy == "hybrid":
            self.v_norm: nn.Module = make_norm(config.norm_type, head_dim, eps=config.norm_eps)
        else:
            self.v_norm = nn.Identity()

        self.rotary = RotaryEmbedding(
            head_dim=head_dim,
            rope_dim=config.rope_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

        # Canon-B (Physics of LM 4.1, arXiv:2512.17351): depthwise convs on Q/K/V
        # after the norms and before RoPE, residual by default. One CanonConv per
        # stream is equivalent to a single conv over concatenated 3*hidden_size
        # channels since the conv is depthwise (no cross-channel mixing).
        # Constructed here (not in OplmBlock) because it must see projected Q/K/V.
        self.canon_b_enabled = bool(getattr(config, "canon_enabled", False)) and (
            "B" in set(config.canon_positions or [])
        )
        self.canon_residual = bool(getattr(config, "canon_residual", True))
        if self.canon_b_enabled:
            kernel_sizes = config.canon_kernel_sizes
            if not isinstance(kernel_sizes, list) or len(kernel_sizes) != config.num_hidden_layers:
                raise ValueError(
                    "config.canon_kernel_sizes must be a list of length num_hidden_layers; "
                    "resolve it via resolve_canon_kernel_sizes() before instantiating "
                    "OplmAttention."
                )
            kernel_size = kernel_sizes[layer_idx]
            activation = getattr(config, "canon_activation", "none")
            self.conv_b_q = CanonConv(hidden_size, kernel_size, activation=activation)
            self.conv_b_k = CanonConv(hidden_size, kernel_size, activation=activation)
            self.conv_b_v = CanonConv(hidden_size, kernel_size, activation=activation)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _project_qkv(
        self, x: torch.Tensor, *, bthd: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project to Q/K/V and reshape from `(B, T, D)` to BHTD or BTHD."""
        batch, seq_len, _ = x.shape
        h, d = self.num_attention_heads, self.head_dim

        if bthd:
            return (
                self.q_proj(x).view(batch, seq_len, h, d),
                self.k_proj(x).view(batch, seq_len, h, d),
                self.v_proj(x).view(batch, seq_len, h, d),
            )

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(batch, seq_len, h, d).transpose(1, 2)

        return split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))

    def _qk_norm(
        self, q: torch.Tensor, k: torch.Tensor, *, bthd: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply QK normalization for the configured mode (no-op when `qk_norm=False`).

        Channel mode uses the per-head `q_norm`/`k_norm` modules (their internals
        already cast to fp32 and return the input dtype). L2 mode dispatches to
        `_qk_l2_norm`. Full mode merges the heads, norms over `hidden_size`, and
        splits them back (zero-copy when `bthd=True`). When `qk_norm=False`, both
        norms are `nn.Identity`.
        """
        if self.qk_l2:
            return self._qk_l2_norm(q, k, bthd=bthd)
        if self.qk_full:
            if bthd:
                batch, seq_len, heads, head_dim = q.shape
                q_normed = self.q_norm(q.reshape(batch, seq_len, self.hidden_size))
                k_normed = self.k_norm(k.reshape(batch, seq_len, self.hidden_size))
                return (
                    q_normed.view(batch, seq_len, heads, head_dim),
                    k_normed.view(batch, seq_len, heads, head_dim),
                )
            batch, heads, seq_len, head_dim = q.shape

            def full(t: torch.Tensor, norm: nn.Module) -> torch.Tensor:
                merged = norm(t.transpose(1, 2).reshape(batch, seq_len, self.hidden_size))
                return merged.view(batch, seq_len, heads, head_dim).transpose(1, 2)

            return full(q, self.q_norm), full(k, self.k_norm)
        return self.q_norm(q), self.k_norm(k)

    def _qk_l2_norm(
        self, q: torch.Tensor, k: torch.Tensor, *, bthd: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """L2-normalize Q,K over `d_head` in fp32, then scale Q per head.

        Q and K are unit-normalized over the head dimension so each logit is a
        scaled cosine similarity; Q is then multiplied by the learned per-head
        scale `qk_l2_scale`. The accompanying attention kernel uses scale `1.0`.
        Computed in fp32 for stability and returned in the inputs' dtype.

        Shapes: `q, k` are `(B, H, T, d_head)` (default) or `(B, T, H, d_head)`
        when `bthd=True`; `qk_l2_scale` is `(H,)` broadcast along the head axis.
        """
        q_hat = F.normalize(q.float(), p=2.0, dim=-1)
        k_hat = F.normalize(k.float(), p=2.0, dim=-1)
        scale_shape = (1, 1, -1, 1) if bthd else (1, -1, 1, 1)
        scale = self.qk_l2_scale.to(torch.float32).view(*scale_shape)
        q_hat = q_hat * scale
        return q_hat.to(q.dtype), k_hat.to(k.dtype)

    def _apply_v_norm(self, v: torch.Tensor) -> torch.Tensor:
        return self.v_norm(v)

    def _apply_canon_b(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
        *,
        bthd: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the per-stream Canon-B depthwise conv to Q/K/V.

        When `bthd=True`, `q, k, v` are contiguous `(B, T, H, d_head)` so the
        `(B, T, D)` merge and split back are zero-copy views with no transposes.
        On CUDA with the Triton Canon kernel active and no hooks attached to
        `conv_b_q/k/v`, all three streams run in a single multi-pointer
        `oplm::canon_conv_qkv` launch.
        """
        if bthd:
            batch, seq_len, heads, head_dim = q.shape
            q_m = q.reshape(batch, seq_len, self.hidden_size)
            k_m = k.reshape(batch, seq_len, self.hidden_size)
            v_m = v.reshape(batch, seq_len, self.hidden_size)
            device_type = q_m.device.type
            if torch.is_autocast_enabled(device_type):
                out_dtype = torch.get_autocast_dtype(device_type)
                same_out_dtype = True
            else:
                out_dtype = q_m.dtype
                same_out_dtype = q_m.dtype == k_m.dtype == v_m.dtype

            if (
                same_out_dtype
                and not _has_hooks(self.conv_b_q)
                and not _has_hooks(self.conv_b_k)
                and not _has_hooks(self.conv_b_v)
            ):
                q_in = q_m.to(out_dtype)
                if _use_canon_kernel(q_in, out_dtype):
                    wq = self.conv_b_q.conv.weight.squeeze(1)
                    wk = self.conv_b_k.conv.weight.squeeze(1)
                    wv = self.conv_b_v.conv.weight.squeeze(1)
                    if wq.dtype == wk.dtype == wv.dtype:
                        k_in = k_m.to(out_dtype)
                        v_in = v_m.to(out_dtype)
                        act = self.conv_b_q._activation
                        if act is None:
                            oq, ok, ov = canon_conv_qkv_kernel(
                                q_in,
                                k_in,
                                v_in,
                                wq,
                                wk,
                                wv,
                                attention_mask,
                                segment_ids,
                                out_dtype,
                                self.canon_residual,
                            )
                        else:
                            cq, ck, cv = canon_conv_qkv_kernel(
                                q_in,
                                k_in,
                                v_in,
                                wq,
                                wk,
                                wv,
                                attention_mask,
                                segment_ids,
                                out_dtype,
                                False,
                            )
                            oq, ok, ov = act(cq), act(ck), act(cv)
                            if self.canon_residual:
                                oq, ok, ov = q_in + oq, k_in + ok, v_in + ov
                        return (
                            oq.view(batch, seq_len, heads, head_dim),
                            ok.view(batch, seq_len, heads, head_dim),
                            ov.view(batch, seq_len, heads, head_dim),
                        )

            return (
                self.conv_b_q(q_m, attention_mask, segment_ids, residual=self.canon_residual).view(
                    batch, seq_len, heads, head_dim
                ),
                self.conv_b_k(k_m, attention_mask, segment_ids, residual=self.canon_residual).view(
                    batch, seq_len, heads, head_dim
                ),
                self.conv_b_v(v_m, attention_mask, segment_ids, residual=self.canon_residual).view(
                    batch, seq_len, heads, head_dim
                ),
            )

        batch, heads, seq_len, head_dim = q.shape

        def conv(t: torch.Tensor, layer: CanonConv) -> torch.Tensor:
            # (B, H, T, d) -> (B, T, D) -> conv -> (B, H, T, d)
            merged = t.transpose(1, 2).reshape(batch, seq_len, self.hidden_size)
            merged = layer(merged, attention_mask, segment_ids, residual=self.canon_residual)
            return merged.view(batch, seq_len, heads, head_dim).transpose(1, 2)

        return conv(q, self.conv_b_q), conv(k, self.conv_b_k), conv(v, self.conv_b_v)

    def _apply_rope(
        self, q: torch.Tensor, k: torch.Tensor, *, bthd: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.rotary.apply_rotary(q, k, layout="bthd" if bthd else "bhtd")

    def _output_projection(
        self, attn_out: torch.Tensor, gate_input: torch.Tensor, *, bthd: bool = False
    ) -> torch.Tensor:
        """Reshape attention output to `(B, T, D)`, gate (optional), project.

        `gate_input` is the `(B, T, D)` attention input; with the output gate
        enabled, the merged attention output is multiplied elementwise by
        `act(gate_proj(gate_input))` before `o_proj` (head-specific G1 gating,
        since `D = H * d_head`).
        """
        if bthd:
            batch, seq_len, _, _ = attn_out.shape
            merged = attn_out.reshape(batch, seq_len, self.hidden_size)
        else:
            batch, _, seq_len, _ = attn_out.shape
            merged = attn_out.transpose(1, 2).contiguous().view(batch, seq_len, self.hidden_size)
        if self.attn_output_gate != "none":
            act = torch.sigmoid if self.attn_output_gate == "sigmoid" else F.silu
            merged = merged * act(self.gate_proj(gate_input))  # (B, T, D)
        return self.o_proj(merged)

    # ------------------------------------------------------------------
    # Attention kernels
    # ------------------------------------------------------------------

    def _sdpa_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scaled-dot-product attention via `F.scaled_dot_product_attention`.

        The `(B, T)` padding mask becomes a `(B, 1, 1, T)` boolean *key* mask
        (`True` = attend). Masking only keys keeps every query row non-empty —
        pad-query rows stay finite (and are discarded downstream) — so no row is
        all-masked and the softmax cannot produce NaNs. Dropout is applied inside
        the kernel during training only. The explicit `scale=self.attn_scale`
        matches the manual path (`1/sqrt(d_head)` in channel/disabled modes, `1.0`
        in L2 mode where the scale is folded into `qk_l2_scale`).

        A packed batch (`segment_ids` given) uses the block-diagonal `(B, 1, T, T)` mask
        from `segment_attention_mask` instead, so each token attends only within its own
        sequence.
        """
        if segment_ids is not None:
            attn_mask = segment_attention_mask(segment_ids)
        else:
            attn_mask = (attention_mask == 1)[:, None, None, :]  # (B, 1, 1, T) bool
        dropout_p = self.attention_dropout if self.training else 0.0
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, scale=self.attn_scale
        )

    def _flex_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask: BlockMask
    ) -> torch.Tensor:
        """FlexAttention over a packed batch's block mask (`segment_block_mask`).

        Channel QK-norm returns fp32 q/k while v is in the autocast dtype. torch 2.11's
        FlexAttention casts its inputs under autocast itself; older torch does not, so cast all
        three here as SDPA would and the kernel sees one dtype either way. No dropout (rejected
        by config validation).
        """
        from torch.nn.attention.flex_attention import flex_attention

        device_type = q.device.type
        if torch.is_autocast_enabled(device_type):
            dtype = torch.get_autocast_dtype(device_type)
            q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
        # Tensor-only: the union return covers return_lse / return_aux, which we don't request.
        return flex_attention(q, k, v, block_mask=block_mask, scale=self.attn_scale)  # ty: ignore[invalid-return-type]

    def _manual_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Manual scaled-dot-product attention. Returns `(out, attn_fp32)`."""
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.attn_scale  # (B, H, T, T)
        if segment_ids is not None:
            mask = ~segment_attention_mask(segment_ids)  # block-diagonal, as in the SDPA path
        else:
            # Pad positions: mask is (B, T) with 1 for real tokens; broadcast as KV mask.
            mask = (attention_mask == 0)[:, None, None, :]
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1, dtype=torch.float32)
        attn_dropped = F.dropout(attn, p=self.attention_dropout, training=self.training)
        out = torch.matmul(attn_dropped.to(v.dtype), v)  # (B, H, T, d_head)
        return out, attn

    def _varlen_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        attention_mask: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Variable-length packed attention directly on `(B, T, H, d_head)`.

        On Ampere+ CUDA GPUs (SM >= 8.0) with bf16/fp16 (autocast or native) and
        `head_dim <= 256`, prefers FlashAttention varlen (`oplm::fa2_varlen_fwd`,
        compile-safe), falling back to PyTorch native
        `torch.nn.attention.varlen.varlen_attn`, and finally to block-diagonal SDPA
        on pre-Ampere GPUs (e.g. V100/T4), CPU, or fp32 without autocast.
        """
        batch, seq_len, heads, head_dim = q.shape
        device_type = q.device.type
        if torch.is_autocast_enabled(device_type):
            dtype = torch.get_autocast_dtype(device_type)
            q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)

        if (
            q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
            and head_dim <= 256
            and torch.cuda.get_device_capability(q.device)[0] >= 8
        ):
            q_flat = q.reshape(batch * seq_len, heads, head_dim).contiguous()
            k_flat = k.reshape(batch * seq_len, heads, head_dim).contiguous()
            v_flat = v.reshape(batch * seq_len, heads, head_dim).contiguous()
            cu = cu_seqlens if cu_seqlens.dtype == torch.int32 else cu_seqlens.to(torch.int32)
            if _HAS_FLASH_ATTN_VARLEN:
                out, _ = torch.ops.oplm.fa2_varlen_fwd(
                    q_flat, k_flat, v_flat, cu, max_seqlen, self.attn_scale
                )
                return out.view(batch, seq_len, heads, head_dim)
            if _TORCH_VARLEN_ATTN is not None:
                out = _TORCH_VARLEN_ATTN(
                    q_flat,
                    k_flat,
                    v_flat,
                    cu,
                    cu,
                    max_seqlen,
                    max_seqlen,
                    scale=self.attn_scale,
                )
                return out.view(batch, seq_len, heads, head_dim)

        if segment_ids is None:
            lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
            seg_range = torch.arange(1, lengths.numel() + 1, device=cu_seqlens.device)
            segment_ids = torch.repeat_interleave(seg_range, lengths).view(batch, seq_len)
        out_bhtd = self._sdpa_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attention_mask,
            segment_ids,
        )
        return out_bhtd.transpose(1, 2)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        output_attentions: bool = False,
        value_residual: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        block_mask: BlockMask | None = None,
        return_qk: bool = False,
        pass_idx: int = 0,
        value_residual_bthd: bool = False,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
    ) -> tuple[torch.Tensor | None, ...]:
        """Run multi-head attention.

        Args:
            x: `(B, T, D)` residual-stream input.
            attention_mask: `(B, T)` tensor with `1` at real tokens, `0` at pads.
            output_attentions: When `True`, return the fp32 attention weights;
                selects the manual softmax path (SDPA exposes no weights).
            value_residual: Layer-0 values `v1` to blend into this layer's values
                (`value_residual != "none"` and `layer_idx > 0` only); shape is
                `(B, H, T, d_head)` by default, or `(B, T, H, d_head)` when
                `value_residual_bthd=True`. `None` disables the blend.
            segment_ids: `(B, T)` segment ids of a packed batch (several sequences per row:
                `1..n` per sequence, `0` at pads), or `None`. Attention and Canon-B then stay
                within each sequence.
            block_mask: FlexAttention block mask of a packed batch, built once per forward by
                OplmStack when `config.packed_attention == "flex"`; replaces the dense segment
                mask in the SDPA path.
            return_qk: When `True`, append post-RoPE `(q, k)` tensors (each `(B, H, T, d_head)`)
                to the returned tuple while leaving FlexAttention/SDPA untouched.
            pass_idx: Zero-based core loop pass index (used when `loop_untie_norms=True`).
            value_residual_bthd: When `True`, accept and return `v1` in contiguous
                `(B, T, H, d_head)` layout to avoid per-layer transposes inside `OplmStack`.
            cu_seqlens: Optional 1D `int32` cumulative segment offsets for
                `packed_attention == "varlen"`.
            max_seqlen: Upper bound on any segment's length when `cu_seqlens` is supplied;
                defaults to `x.shape[1]`.

        Returns:
            `(output, attn_weights_or_None)` when `value_residual` and `return_qk` are both off;
            otherwise appends `v1_or_None` (when `value_residual` is enabled) and/or `q, k`
            (when `return_qk=True`) as flat tuple elements.
        """
        # Stay in contiguous (B, T, H, d_head) through QKV projection, QK/V norm,
        # Canon-B, value residual, and RoPE — eliminating 6 transposes per layer.
        q, k, v = self._project_qkv(x, bthd=True)
        q, k = self._qk_norm(q, k, bthd=True)
        v = self._apply_v_norm(v)
        # Canon-B: depthwise conv on the projected, normed Q/K/V before RoPE.
        # Applied before the value residual so layer 0 exposes (and later layers
        # blend toward) the conv'd values.
        if self.canon_b_enabled:
            q, k, v = self._apply_canon_b(q, k, v, attention_mask, segment_ids, bthd=True)
        # ResFormer: physical layer 0 always bypasses mixing, including revisits.
        # Other layers blend toward its first execution's values.
        if self.layer_idx > 0 and value_residual is not None:
            if (
                pass_idx > 0
                and self.loop_untie_norms
                and hasattr(self, "loop_value_residual_lambdas")
            ):
                lam = self.loop_value_residual_lambdas[pass_idx - 1]
            else:
                lam = self.value_residual_lambda
            vr = value_residual if value_residual_bthd else value_residual.transpose(1, 2)
            # Cast the scalar lambda to v.dtype so fp32 parameter storage does not
            # silently upcast the full bf16/fp16 value tensor to fp32.
            lam_v = lam.to(v.dtype)
            v = lam_v * v + (1.0 - lam_v) * vr.to(v.dtype)
        q, k = self._apply_rope(q, k, bthd=True)

        q_bhtd: torch.Tensor | None = None
        k_bhtd: torch.Tensor | None = None
        v_bhtd: torch.Tensor | None = None

        if output_attentions:
            q_bhtd, k_bhtd, v_bhtd = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            out, attn = self._manual_attention(q_bhtd, k_bhtd, v_bhtd, attention_mask, segment_ids)
            out = self._output_projection(out, x)
        elif cu_seqlens is not None:
            out_bthd = self._varlen_attention(
                q,
                k,
                v,
                cu_seqlens,
                max_seqlen if max_seqlen is not None else x.shape[1],
                attention_mask,
                segment_ids,
            )
            attn = None
            out = self._output_projection(out_bthd, x, bthd=True)
        elif block_mask is not None:
            q_bhtd, k_bhtd, v_bhtd = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            out = self._flex_attention(q_bhtd, k_bhtd, v_bhtd, block_mask)
            attn = None
            out = self._output_projection(out, x)
        else:
            q_bhtd, k_bhtd, v_bhtd = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            out = self._sdpa_attention(q_bhtd, k_bhtd, v_bhtd, attention_mask, segment_ids)
            attn = None
            out = self._output_projection(out, x)

        out = F.dropout(out, p=self.hidden_dropout, training=self.training)
        if return_qk:
            if q_bhtd is None:
                q_bhtd = q.transpose(1, 2)
            if k_bhtd is None:
                k_bhtd = k.transpose(1, 2)
        if self.value_residual_enabled:
            if self.layer_idx == 0:
                v1 = (
                    v
                    if value_residual_bthd
                    else (v_bhtd if v_bhtd is not None else v.transpose(1, 2))
                )
            else:
                v1 = None
            if return_qk:
                return out, attn, v1, q_bhtd, k_bhtd
            return out, attn, v1
        if return_qk:
            return out, attn, q_bhtd, k_bhtd
        return out, attn
