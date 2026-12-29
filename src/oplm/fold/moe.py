"""Geometric Mixture-of-Experts with ``F.grouped_mm`` dispatch and EMA-safe router biases."""

from __future__ import annotations

import contextlib
import math
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from oplm.fold.ffn import GatedMLP
from oplm.fold.trunk import fp32_autocast_off

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from types import TracebackType
    from typing import Self

__all__ = [
    "NUM_1D_MODALITY_GROUPS",
    "NUM_2D_MODALITY_GROUPS",
    "GeometricMoE",
    "is_moe_recomputing",
    "modality_1d_groups",
    "modality_2d_groups",
    "moe_checkpoint",
    "moe_checkpoint_context",
    "sync_and_update_biases",
]

NUM_1D_MODALITY_GROUPS = 4
NUM_2D_MODALITY_GROUPS = 14

_oplm_moe_recompute: ContextVar[bool] = ContextVar("_oplm_moe_recompute", default=False)


class _RecomputeGuard:
    """Marks the recomputation pass of non-reentrant activation checkpointing."""

    def __init__(self) -> None:
        self._tokens: list[Token[bool]] = []

    def __enter__(self) -> None:
        self._tokens.append(_oplm_moe_recompute.set(True))

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        _oplm_moe_recompute.reset(self._tokens.pop())


def moe_checkpoint_context() -> tuple[AbstractContextManager[None], AbstractContextManager[None]]:
    """Return ``(forward_ctx, recompute_ctx)`` for eager ``checkpoint(..., context_fn=...)``.

    Suppresses MoE routing-stat accumulation during activation-checkpoint replay so
    each token is counted once per micro-batch rather than twice.
    """
    return (contextlib.nullcontext(), _RecomputeGuard())


def moe_checkpoint(fn: Callable[..., Any], *args: Any, has_moe: bool = True) -> Any:
    """Run non-reentrant activation checkpointing with MoE replay-count protection.

    On PyTorch builds exposing ``torch._C._current_graph_task_id`` (PyTorch 2.x),
    :func:`is_moe_recomputing` detects eager checkpoint recomputation directly without
    passing ``context_fn`` (avoiding ``TorchDispatchMode`` incompatibilities with
    ``torch.compile`` and ``flex_attention``). Falls back to ``context_fn`` only in
    eager mode if ``_current_graph_task_id`` is unavailable.
    """
    if (
        has_moe
        and not torch.compiler.is_compiling()
        and getattr(torch._C, "_current_graph_task_id", None) is None
    ):
        return checkpoint(fn, *args, use_reentrant=False, context_fn=moe_checkpoint_context)
    return checkpoint(fn, *args, use_reentrant=False)


def is_moe_recomputing() -> bool:
    """Return True during activation-checkpoint recomputation.

    Under ``torch.compile``, AOTAutograd partitions ``no_grad`` routing-stat updates into
    the forward graph only, so returning ``False`` while tracing avoids graph breaks while
    keeping counts exact. In eager execution (including eager fallback after a graph break),
    checkpoint recomputation runs inside an active autograd backward graph task
    (``torch._C._current_graph_task_id() >= 0``).
    """
    if torch.compiler.is_compiling():
        return False
    if _oplm_moe_recompute.get():
        return True
    graph_task_id = getattr(torch._C, "_current_graph_task_id", None)
    return bool(graph_task_id is not None and graph_task_id() >= 0)


def modality_1d_groups(mol_type: Tensor) -> Tensor:
    """Map per-token ``mol_type`` to 1D modality group IDs in ``0..3`` (protein/DNA/RNA/ligand)."""
    return mol_type.long().clamp(0, NUM_1D_MODALITY_GROUPS - 1)


def modality_2d_groups(
    mol_type: Tensor,
    asym_id: Tensor,
    row_slice: slice = slice(None),
) -> Tensor:
    """Compute block-local 2D pair modality group IDs in ``0..13`` without allocating ``(B, L, L)``.

    Groups ``0..3`` are intra-chain pairs (``asym_i == asym_j``) keyed by ``mol_type``;
    groups ``4..13`` bijectively index the 10 unordered inter-chain modality pairs
    ``0 <= lo <= hi <= 3`` via ``4 + lo * 4 - (lo * (lo - 1)) // 2 + (hi - lo)``.
    """
    m = mol_type.long().clamp(0, NUM_1D_MODALITY_GROUPS - 1)
    m_i = m[:, row_slice, None]
    m_j = m[:, None, :]
    a_i = asym_id[:, row_slice, None]
    a_j = asym_id[:, None, :]
    lo = torch.minimum(m_i, m_j)
    hi = torch.maximum(m_i, m_j)
    inter = 4 + lo * 4 - (lo * (lo - 1)) // 2 + (hi - lo)
    intra = m_i.expand_as(inter)
    return torch.where(a_i == a_j, intra, inter)


def _check_int(name: str, value: int, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}; got {value!r}")
    return value


def _check_float(
    name: str,
    value: float,
    *,
    min_value: float,
    strict_min: bool = False,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float; got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite; got {value!r}")
    if strict_min and val <= min_value:
        raise ValueError(f"{name} must be > {min_value}; got {value!r}")
    if not strict_min and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}; got {value!r}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}; got {value!r}")
    return val


def _pack_routed_tokens(
    x_flat: Tensor,
    top_idx: Tensor,
    num_routed: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sort token-expert assignments by expert ID and compute ``int32`` end offsets.

    Returns ``(x_sorted, perm, slot_perm, offs)`` where ``perm`` maps sorted rows back to
    source token indices in ``0..T-1``, ``slot_perm`` maps sorted rows back to flattened
    assignment indices in ``0..T*K-1``, and ``offs`` holds cumulative expert end offsets.
    """
    top_k = top_idx.shape[1]
    flat_experts = top_idx.reshape(-1)
    slot_perm = torch.argsort(flat_experts, stable=True)
    perm = slot_perm // top_k
    x_sorted = x_flat.index_select(0, perm)
    counts = torch.zeros(num_routed, dtype=torch.int32, device=flat_experts.device)
    counts.scatter_add_(0, flat_experts, torch.ones_like(flat_experts, dtype=torch.int32))
    offs = counts.cumsum(0, dtype=torch.int32)
    return x_sorted, perm, slot_perm, offs


class GeometricMoE(nn.Module):
    """Shared + top-k routed SwiGLU MoE with aux-loss-free global and per-group load balancing.

    Routing scores add persistent detached buffers ``bias_global`` and ``bias_group`` to
    sigmoid router affinities, while gating weights come from the unbiased affinities only.
    Both bias buffers are tagged via ``_ema_average_buffers`` so :mod:`oplm.training.ema`
    averages them alongside model weights and preserves those averages across buffer syncs.
    """

    bias_global: Tensor
    bias_group: Tensor
    _pending_counts_global: Tensor
    _pending_counts_group: Tensor

    def __init__(
        self,
        width: int,
        ffn_hidden: int,
        *,
        num_shared: int = 1,
        num_routed: int = 8,
        top_k: int = 2,
        expert_hidden: int | None = None,
        num_groups: int = 4,
        diversity_floor: float = 4.0,
        bias_lr_global: float = 1e-3,
        bias_lr_group: float = 1e-4,
        bias_leak: float = 0.99,
        bias_clip: float = 0.05,
    ) -> None:
        super().__init__()
        width = _check_int("width", width, min_value=1)
        ffn_hidden = _check_int("ffn_hidden", ffn_hidden, min_value=1)
        num_shared = _check_int("num_shared", num_shared, min_value=0)
        num_routed = _check_int("num_routed", num_routed, min_value=1)
        top_k = _check_int("top_k", top_k, min_value=1)
        if top_k > num_routed:
            raise ValueError(f"top_k must be <= num_routed ({num_routed}); got {top_k!r}")
        if expert_hidden is None:
            raw_exp_h = max(1, ffn_hidden // (num_shared + top_k))
            resolved_exp_h = max(8, ((raw_exp_h + 4) // 8) * 8) if ffn_hidden >= 8 else raw_exp_h
        else:
            resolved_exp_h = _check_int("expert_hidden", expert_hidden, min_value=1)
        num_groups = _check_int("num_groups", num_groups, min_value=1)
        diversity_floor = _check_float(
            "diversity_floor", diversity_floor, min_value=0.0, strict_min=True
        )
        bias_lr_global = _check_float("bias_lr_global", bias_lr_global, min_value=0.0)
        bias_lr_group = _check_float("bias_lr_group", bias_lr_group, min_value=0.0)
        bias_leak = _check_float(
            "bias_leak", bias_leak, min_value=0.0, strict_min=True, max_value=1.0
        )
        bias_clip = _check_float("bias_clip", bias_clip, min_value=0.0, strict_min=True)

        self.width = width
        self.ffn_hidden = ffn_hidden
        self.num_shared = num_shared
        self.num_routed = num_routed
        self.top_k = top_k
        self.expert_hidden = resolved_exp_h
        self.num_groups = num_groups
        self.diversity_floor = diversity_floor
        self.bias_lr_global = bias_lr_global
        self.bias_lr_group = bias_lr_group
        self.bias_leak = bias_leak
        self.bias_clip = bias_clip

        self.shared_experts = nn.ModuleList(
            [GatedMLP(width, resolved_exp_h) for _ in range(num_shared)]
        )
        self.experts = nn.ModuleList([GatedMLP(width, resolved_exp_h) for _ in range(num_routed)])
        self.router = nn.Linear(width, num_routed, bias=False)
        # Keep the router weight on AdamW even when optimizer="muon".
        setattr(self.router, "_is_output_head", True)  # noqa: B010

        self.register_buffer("bias_global", torch.zeros(num_routed, dtype=torch.float32))
        self.register_buffer("bias_group", torch.zeros(num_groups, num_routed, dtype=torch.float32))
        # Stored on the owning module so copy.deepcopy / .to(device) in AveragedModel keep it.
        self._ema_average_buffers: frozenset[str] = frozenset({"bias_global", "bias_group"})
        self.register_buffer(
            "_pending_counts_global",
            torch.zeros(num_routed, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_pending_counts_group",
            torch.zeros(num_groups, num_routed, dtype=torch.float32),
            persistent=False,
        )

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse=recurse)
        for name in (
            "bias_global",
            "bias_group",
            "_pending_counts_global",
            "_pending_counts_group",
        ):
            buf = self._buffers.get(name)
            if buf is not None and buf.dtype != torch.float32:
                self._buffers[name] = buf.to(dtype=torch.float32)
        return self

    def _dispatch_routed_grouped_mm(self, x_sorted: Tensor, offs: Tensor) -> Tensor:
        """Dispatch packed tokens through all experts via BF16 ``F.grouped_mm``."""
        experts = cast("list[GatedMLP]", list(self.experts))
        w_gate_up = (
            torch.stack([e.gate_up_proj.weight for e in experts], dim=0)
            .to(torch.bfloat16)
            .transpose(1, 2)
        )
        w_down = (
            torch.stack([e.down_proj.weight for e in experts], dim=0)
            .to(torch.bfloat16)
            .transpose(1, 2)
        )
        gate_up = F.grouped_mm(x_sorted.to(torch.bfloat16), w_gate_up, offs=offs)
        a, b = gate_up.chunk(2, dim=-1)
        hidden = F.silu(a) * b
        return F.grouped_mm(hidden, w_down, offs=offs)

    def _dispatch_routed_eager(self, x_sorted: Tensor, offs: Tensor, empty_x: Tensor) -> Tensor:
        """Loop over packed expert slices, attaching empty experts so DDP sees every grad."""
        offs_list = offs.tolist()
        pieces: list[Tensor] = []
        start = 0
        for expert, end in zip(self.experts, offs_list, strict=True):
            # Passing a (0, D) slice for empty experts runs zero FLOPs while connecting
            # both gate_up_proj and down_proj weights to autograd for DDP without unused params.
            chunk = x_sorted[start:end] if start < end else empty_x
            pieces.append(expert(chunk))
            start = end
        return torch.cat(pieces, dim=0)

    def _accumulate_routing_counts(
        self,
        top_idx: Tensor,
        g_flat: Tensor,
        valid_mask: Tensor | None,
    ) -> None:
        flat_e = top_idx.reshape(-1)
        dtype = self._pending_counts_global.dtype
        if valid_mask is not None:
            weights = (
                valid_mask.reshape(-1, 1)
                .to(dtype=torch.bool)
                .expand_as(top_idx)
                .reshape(-1)
                .to(dtype=dtype)
            )
        else:
            weights = torch.ones_like(flat_e, dtype=dtype)
        self._pending_counts_global.scatter_add_(0, flat_e, weights)
        pair_idx = g_flat.unsqueeze(1).expand_as(top_idx).reshape(-1) * self.num_routed + flat_e
        self._pending_counts_group.view(-1).scatter_add_(0, pair_idx, weights)

    def forward(
        self,
        x: Tensor,
        *,
        group_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply shared and top-k routed SwiGLU experts to ``x`` of shape ``(*batch, width)``."""
        if x.shape[-1] != self.width:
            raise ValueError(f"Expected last dimension {self.width}; got {x.shape[-1]}")
        if group_ids is not None and group_ids.shape != x.shape[:-1]:
            raise ValueError(
                f"group_ids shape {tuple(group_ids.shape)} does not match {tuple(x.shape[:-1])}"
            )
        if valid_mask is not None and valid_mask.shape != x.shape[:-1]:
            raise ValueError(
                f"valid_mask shape {tuple(valid_mask.shape)} does not match {tuple(x.shape[:-1])}"
            )

        x_flat = x.reshape(-1, self.width)
        num_tokens = x_flat.shape[0]
        if num_tokens == 0:
            with fp32_autocast_off(x.device):
                touch = F.linear(x_flat.float(), self.router.weight.float()).sum() * 0.0
            for expert in (*self.shared_experts, *self.experts):
                touch = touch + expert(x_flat).float().sum() * 0.0
            return (x_flat.float() + touch).to(x.dtype).reshape(x.shape)

        with fp32_autocast_off(x.device):
            affinities = torch.sigmoid(F.linear(x_flat.float(), self.router.weight.float()))
            if group_ids is None:
                g_flat = torch.zeros(num_tokens, dtype=torch.long, device=x.device)
            else:
                g_flat = group_ids.reshape(-1).long().clamp(0, self.num_groups - 1)
            scores = affinities + (self.bias_global.unsqueeze(0) + self.bias_group[g_flat]).detach()
            top_idx = torch.topk(scores, k=self.top_k, dim=-1).indices
            a_sel = affinities.gather(1, top_idx)
            weights = a_sel / (a_sel.sum(dim=-1, keepdim=True) + 1e-9)

        if self.training and torch.is_grad_enabled() and not is_moe_recomputing():
            with torch.no_grad():
                self._accumulate_routing_counts(top_idx, g_flat, valid_mask)

        x_sorted, perm, slot_perm, offs = _pack_routed_tokens(x_flat, top_idx, self.num_routed)
        if x_flat.is_cuda and self.width % 8 == 0 and self.expert_hidden % 8 == 0:
            routed_sorted = self._dispatch_routed_grouped_mm(x_sorted, offs)
        else:
            routed_sorted = self._dispatch_routed_eager(x_sorted, offs, x_flat[:0])

        w_sorted = weights.reshape(-1).index_select(0, slot_perm)
        routed_out = torch.zeros((num_tokens, self.width), dtype=torch.float32, device=x.device)
        routed_out.index_add_(0, perm, routed_sorted.float() * w_sorted.unsqueeze(-1))

        if self.num_shared > 0:
            shared_experts = cast("list[GatedMLP]", list(self.shared_experts))
            shared_out = shared_experts[0](x_flat)
            for expert in shared_experts[1:]:
                shared_out = shared_out + expert(x_flat)
            out = (shared_out.float() + routed_out).to(x.dtype)
        else:
            out = routed_out.to(x.dtype)
        return out.reshape(x.shape)


@torch.no_grad()
def sync_and_update_biases(model: nn.Module, *, stepped: bool = True) -> dict[str, float]:
    """All-reduce pending routing counts once across ranks and update MoE bias buffers.

    When ``stepped=False`` (e.g. a skipped fp16 GradScaler step), pending counters are
    cleared without mutating any bias buffer.
    """
    modules = [m for m in model.modules() if isinstance(m, GeometricMoE)]
    if not modules:
        return {}

    if not stepped:
        for mod in modules:
            mod._pending_counts_global.zero_()
            mod._pending_counts_group.zero_()
        return {}

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        chunks = [
            buf
            for mod in modules
            for buf in (mod._pending_counts_global, mod._pending_counts_group)
        ]
        packed = torch.cat([c.reshape(-1) for c in chunks]).contiguous()
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        offset = 0
        for target in chunks:
            numel = target.numel()
            target.copy_(packed[offset : offset + numel].view_as(target))
            offset += numel

    eff_experts_all: list[float] = []
    max_bias_abs = 0.0
    for mod in modules:
        counts_global = mod._pending_counts_global
        if float(counts_global.sum().item()) > 0.0:
            err = counts_global.mean() - counts_global
            mod.bias_global.mul_(mod.bias_leak).add_(err.sign() * mod.bias_lr_global).clamp_(
                -mod.bias_clip, mod.bias_clip
            )

        counts_group = mod._pending_counts_group
        floor = min(mod.diversity_floor, float(mod.num_routed))
        totals = counts_group.sum(dim=-1)
        for g in range(mod.num_groups):
            total_g = float(totals[g].item())
            if total_g <= 0.0:
                continue
            q = counts_group[g] / totals[g]
            entropy = -(q * q.clamp(min=1e-12).log()).sum()
            d_g = float(entropy.exp().item())
            eff_experts_all.append(d_g)
            mod.bias_group[g].mul_(mod.bias_leak)
            if d_g < floor:
                err_g = (1.0 / mod.num_routed) - q
                mod.bias_group[g].add_(err_g.sign() * mod.bias_lr_group)
            mod.bias_group[g].clamp_(-mod.bias_clip, mod.bias_clip)

        mod_max = max(
            float(mod.bias_global.abs().max().item()),
            float(mod.bias_group.abs().max().item()),
        )
        max_bias_abs = max(max_bias_abs, mod_max)
        counts_global.zero_()
        counts_group.zero_()

    metrics: dict[str, float] = {"moe_max_bias_abs": max_bias_abs}
    if eff_experts_all:
        metrics["moe_min_eff_experts"] = min(eff_experts_all)
        metrics["moe_mean_eff_experts"] = sum(eff_experts_all) / len(eff_experts_all)
    return metrics
