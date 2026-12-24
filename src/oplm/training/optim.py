"""Optimizer and learning rate scheduler construction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
from torch import nn
from torch.optim._muon import _adjust_lr
from torch.optim.lr_scheduler import LambdaLR

from oplm.model.norm import OplmLayerNorm, OplmRMSNorm
from oplm.training.mup import mup_lr_multiplier

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from oplm.config import TrainConfig
    from oplm.model.configuration_oplm import OplmConfig


@dataclass(frozen=True)
class AdamwParamGroup:
    """AdamW parameters sharing weight decay, its target, and a width/depth LR multiplier.

    ``decay_target`` is the value weight decay pulls toward (``0.0``: ordinary decay).
    """

    params: list[torch.nn.Parameter]
    weight_decay: float
    lr_mult: float
    decay_target: float = 0.0


@dataclass(frozen=True)
class MuonParamGroup:
    """Muon parameters sharing one depth LR multiplier and per-head split count.

    ``num_heads == 1`` orthogonalizes each 2-D matrix as a whole; ``num_heads > 1``
    partitions row dimension 0 into ``(num_heads, rows // num_heads, cols)`` and
    orthogonalizes each head independently (Per-Head Muon, Kimi K3 §2.5).
    """

    params: list[torch.nn.Parameter]
    lr_mult: float
    num_heads: int = 1


@dataclass(frozen=True)
class OptimizerParamGroups:
    """Partitioned model parameters for AdamW or Muon training.

    Muon params are split into one :class:`MuonParamGroup` per distinct depth
    LR multiplier. At depth exponent zero, every Muon parameter stays in one
    group with multiplier ``1.0``.

    AdamW params are split into one :class:`AdamwParamGroup` per distinct
    ``(decay knob, decay_target, composed width/depth LR multiplier)``. With μP off (or
    at the base width), depth exponent zero, and ``embedding_weight_decay`` and
    ``weight_decay_to_init`` at 0, there are at most the usual two groups (decay +
    no-decay) and the optimizer is identical to the pre-μP path.
    """

    muon_groups: list[MuonParamGroup]
    adamw_groups: list[AdamwParamGroup]

    @property
    def adamw_decay_params(self) -> list[torch.nn.Parameter]:
        """Every weight-decayed AdamW param (union across μP LR sub-groups)."""
        return [p for g in self.adamw_groups if g.weight_decay != 0.0 for p in g.params]

    @property
    def adamw_no_decay_params(self) -> list[torch.nn.Parameter]:
        """Every no-weight-decay AdamW param (by default norms, biases, gates, embeddings)."""
        return [p for g in self.adamw_groups if g.weight_decay == 0.0 for p in g.params]


# Retained for offline name-only checkpoint grouping in ``oplm.training.diagnostics``.
_UNTIED_LOOP_NORM_MARKERS = (
    ".loop_attn_norms.",
    ".loop_ffn_norms.",
    ".loop_attn_post_norms.",
    ".loop_ffn_post_norms.",
)

_NORM_TYPES = (nn.LayerNorm, nn.RMSNorm, OplmLayerNorm, OplmRMSNorm)
_PER_HEAD_MUON_NAMES = ("q_proj.weight", "k_proj.weight", "v_proj.weight")
_PER_HEAD_MUON_SUFFIXES = tuple(f".{name}" for name in _PER_HEAD_MUON_NAMES)
_PER_HEAD_MUON_QK_NAMES = ("q_proj.weight", "k_proj.weight")
_PER_HEAD_MUON_QK_SUFFIXES = tuple(f".{name}" for name in _PER_HEAD_MUON_QK_NAMES)


def _muon_num_heads(
    name: str,
    param: torch.Tensor,
    model_config: OplmConfig,
    cfg: TrainConfig,
    enclosing: nn.Module | None = None,
) -> int:
    """Return the per-head orthogonalization split count for one Muon parameter."""
    if not cfg.muon_per_head:
        return 1
    if hasattr(model_config, "num_attention_heads"):
        if name not in _PER_HEAD_MUON_NAMES and not name.endswith(_PER_HEAD_MUON_SUFFIXES):
            return 1
        num_heads = int(getattr(model_config, "num_attention_heads", 1))
        label = f"num_attention_heads={num_heads}"
    else:
        if name not in _PER_HEAD_MUON_QK_NAMES and not name.endswith(_PER_HEAD_MUON_QK_SUFFIXES):
            return 1
        num_heads = int(getattr(enclosing, "heads", None) or 1)
        label = f"heads={num_heads}"
    if num_heads <= 1:
        return 1
    if param.shape[0] % num_heads != 0:
        raise ValueError(
            f"Per-head Muon parameter {name!r} has {param.shape[0]} output rows, "
            f"not divisible by {label}"
        )
    return num_heads


def _init_value(parent: nn.Module, attr: str, model_config: OplmConfig) -> float | None:
    """The initial value ``weight_decay_to_init`` pulls a 1-D param back to (None: never)."""
    if isinstance(parent, _NORM_TYPES):
        if attr == "weight":
            return 1.0
        if attr == "bias":
            return 0.0
        return None
    if attr == "bias":
        return float(getattr(parent, "_init_bias", 0.0))
    if attr in ("attn_gate", "ffn_gate"):
        return float(getattr(model_config, "residual_gate_init", 1.0))
    return None  # value-residual lambdas, L2 QK scales, loop gates & dynamics


def _depth_lr_multiplier(name: str, model_config: OplmConfig, cfg: TrainConfig) -> float:
    """Return the repeated-block depth correction for one named parameter."""
    if not name.startswith("oplm.backbone.layers."):
        return 1.0
    return (
        cfg.mup_depth_reference_layers / model_config.num_hidden_layers
    ) ** cfg.mup_depth_lr_exponent


def _is_evo_param(name: str) -> bool:
    """Return True for evolutionary conditioning, lock embedding, FiLM, and CTMC head params."""
    return (
        name.startswith("evo_head.")
        or ".evo_conditioner." in name
        or name.startswith("evo_conditioner.")
        or name.endswith(".evo_lock_embed")
        or name == "evo_lock_embed"
        or ".evo_film." in name
    )


def partition_optimizer_params(
    model: nn.Module,
    cfg: TrainConfig,
    *,
    evo_head_lr_mult: float = 1.0,
) -> OptimizerParamGroups:
    """Split model parameters into depth-aware Muon and width/depth-aware AdamW groups.

    The AdamW path preserves the existing OPLM grouping rules. The Muon path
    follows PyTorch's recommendation to use Muon only for eligible 2D hidden
    weights and keep embeddings, biases, norms, classifier weights, and other
    non-2D parameters on AdamW. Repeated-block parameters receive the configured
    depth LR multiplier, composed with μP width scaling for AdamW parameters.
    Newly introduced ``evo_*`` parameters additionally scale their LR multiplier
    by ``evo_head_lr_mult``.

    Args:
        model: The model whose parameters should be partitioned.
        cfg: Training configuration.
        evo_head_lr_mult: LR multiplier applied to all ``evo_*`` parameters
            (``evo_head.*``, ``evo_conditioner.*``, ``evo_lock_embed``,
            ``*.evo_film.*``) across both Muon and AdamW groups.

    Returns:
        Partitioned optimizer parameter groups.

    Raises:
        ValueError: If ``cfg.optimizer="muon"`` but no eligible Muon parameters
            are found.
        RuntimeError: If the partitioning misses or duplicates parameters.
    """
    # `model.config` is the OplmConfig carrying the μP knobs; mup_lr_multiplier is
    # a no-op (returns 1.0) whenever μP is disabled, so the non-μP path is intact.
    model_config = cast("OplmConfig", model.config)

    # Map each parameter to its first owning (module, attr_name) so embeddings,
    # norms, identity-initialized matrices, and custom-init biases are classified
    # by module type and tags rather than brittle name substrings. Tied weights
    # (e.g. embed_tokens + lm_head.decoder) keep the first module visited
    # (nn.Embedding) via setdefault.
    named_mods = dict(model.named_modules())
    owner: dict[int, tuple[nn.Module, str]] = {}
    for mod in named_mods.values():
        for attr, p in mod.named_parameters(recurse=False):
            owner.setdefault(id(p), (mod, attr))

    # Preserve first-seen order of multiplier keys for determinism.
    muon_buckets: dict[tuple[float, int], list[torch.nn.Parameter]] = {}
    # Keyed by the TrainConfig field supplying the decay ("": none), not its value, so the
    # group structure (which checkpoints must match) depends only on which knobs are on.
    adamw_buckets: dict[tuple[str, float, float], list[torch.nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        parent, attr = owner[id(param)]
        depth_mult = _depth_lr_multiplier(name, model_config, cfg)
        evo_mult = evo_head_lr_mult if _is_evo_param(name) else 1.0
        source, target = "", 0.0
        if param.ndim <= 1:  # norm gains and biases, residual gates, lambdas, scales
            init = _init_value(parent, attr, model_config)
            if init is not None and cfg.weight_decay_to_init:
                source, target = "weight_decay_to_init", init
        elif isinstance(parent, nn.Embedding):
            if cfg.embedding_weight_decay:
                source = "embedding_weight_decay"
        elif getattr(parent, "_init_identity", False) or attr == "input_matrix_continuous":
            # Identity-initialized continuous-time / recurrence matrices stay on AdamW
            # with weight_decay=0.0 (never Muon, never decayed toward 0).
            pass
        elif (
            cfg.optimizer == "muon"
            and param.ndim == 2
            and min(param.shape) > 1  # keep degenerate rank-1 2D weights (e.g. (16, 1)) on AdamW
            and not name.startswith(("lm_head.", "evo_head."))
            and not getattr(parent, "_is_sigmoid_gate", False)
            and not getattr(parent, "_is_adaln", False)
            and not getattr(parent, "_is_output_head", False)
        ):
            enclosing = named_mods.get(name.rsplit(".", 2)[0]) if name.count(".") >= 2 else None
            num_heads = _muon_num_heads(name, param, model_config, cfg, enclosing=enclosing)
            muon_buckets.setdefault((depth_mult * evo_mult, num_heads), []).append(param)
            continue
        elif cfg.weight_decay:
            source = "weight_decay"

        lr_mult = mup_lr_multiplier(name, param, model_config) * depth_mult * evo_mult
        adamw_buckets.setdefault((source, target, lr_mult), []).append(param)

    muon_groups = [
        MuonParamGroup(params=params, lr_mult=mult, num_heads=num_heads)
        for (mult, num_heads), params in muon_buckets.items()
    ]
    adamw_groups = [
        AdamwParamGroup(
            params=params,
            weight_decay=getattr(cfg, source) if source else 0.0,
            lr_mult=mult,
            decay_target=target,
        )
        for (source, target, mult), params in adamw_buckets.items()
    ]

    grouped = [
        *(param for group in muon_groups for param in group.params),
        *(param for group in adamw_groups for param in group.params),
    ]
    grouped_ids = [id(param) for param in grouped]
    model_ids = [id(param) for param in model.parameters() if param.requires_grad]
    if len(grouped_ids) != len(set(grouped_ids)):
        raise RuntimeError("Optimizer parameter partition duplicated one or more parameters")
    if set(grouped_ids) != set(model_ids):
        raise RuntimeError("Optimizer parameter partition did not cover all trainable parameters")
    if cfg.optimizer == "muon" and not muon_groups:
        raise ValueError("Muon optimizer requires at least one eligible 2D hidden weight")

    return OptimizerParamGroups(muon_groups=muon_groups, adamw_groups=adamw_groups)


class AdamW(torch.optim.AdamW):
    """``torch.optim.AdamW`` whose param groups may decay toward ``decay_target``, not 0.

    Decoupled decay toward ``c`` is decay toward 0 of ``p - c``, and Adam's update reads only
    gradients and its own state. So shifting a group's params by ``-c`` around the base step
    gives exactly ``p <- c + (p - c) * (1 - lr * wd) - lr * update``.
    """

    @torch.no_grad()
    def step(self, closure=None):  # untyped like torch.optim.Adam.step (overloaded in Optimizer)
        if closure is not None:
            raise NotImplementedError("closures would see the shifted params")
        shifted = [
            (group["params"], group["decay_target"])
            for group in self.param_groups
            if group.get("decay_target", 0.0) and group["weight_decay"]
        ]
        for params, target in shifted:
            torch._foreach_sub_(params, target)
        # Peel PyTorch's in-place profile_hook_step wrapper on the base class when a plain
        # torch.optim.AdamW (e.g. AuxContactManager) has also been instantiated in the process;
        # otherwise super().step() fires step_pre_hooks/step_post_hooks a second time while
        # shifted parameters are still offset by -decay_target.
        base_step: Callable[..., object] = torch.optim.AdamW.step
        while getattr(base_step, "hooked", False) and hasattr(base_step, "__wrapped__"):
            base_step = cast("Callable[..., object]", base_step.__wrapped__)
        try:
            base_step(self)
        finally:
            for params, target in shifted:
                torch._foreach_add_(params, target)
        return None


def _adjust_muon_lr(
    lr: float, adjust_lr_fn: str | None, shape: torch.Size, num_heads: int
) -> float:
    """Compute the effective Muon step size for a whole or per-head matrix.

    For whole matrices (``num_heads == 1``), delegates directly to PyTorch's
    ``_adjust_lr``. For per-head blocks (``num_heads > 1``, block shape
    ``(head_dim, d_in)``), ``"original"`` uses unclamped spectral scaling
    ``sqrt(head_dim / d_in)`` instead of ``sqrt(max(1, head_dim / d_in))``: with
    fixed ``head_dim`` and growing ``d_in``, clamping at 1 lets ``||ΔW x||_RMS``
    grow as ``sqrt(num_heads)`` and breaks μP width transfer, while unclamped
    ``sqrt(head_dim / d_in)`` keeps Q/K/V update RMS O(1) across width and matches
    whole-matrix Muon's update scale at the base width.
    """
    if num_heads == 1:
        return _adjust_lr(lr, adjust_lr_fn, shape)
    block_shape = torch.Size((shape[0] // num_heads, shape[1]))
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        return lr * math.sqrt(block_shape[0] / block_shape[1])
    return _adjust_lr(lr, adjust_lr_fn, block_shape)


def _newton_schulz(
    x: torch.Tensor, coefficients: tuple[float, float, float], steps: int, eps: float
) -> torch.Tensor:
    """Batched form of torch's Muon Newton-Schulz over a ``(k, rows, cols)`` bf16 stack."""
    a, b, c = coefficients
    tall = x.size(1) > x.size(2)
    if tall:
        x = x.mT
    x = x / x.norm(dim=(1, 2), keepdim=True).clamp(min=eps)
    for _ in range(steps):
        gram = x @ x.mT
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, gram_update, x, beta=a)
    return x.mT if tall else x


def _orthogonalize_stack(
    stack: torch.Tensor,
    *,
    num_heads: int,
    shape: torch.Size,
    coefficients: tuple[float, float, float],
    steps: int,
    eps: float,
) -> torch.Tensor:
    """Run batched Newton-Schulz on a ``(k, rows, cols)`` bf16 stack (optionally per head)."""
    if num_heads > 1:
        head_dim = shape[0] // num_heads
        return _newton_schulz(
            stack.reshape(stack.size(0) * num_heads, head_dim, shape[1]),
            coefficients,
            steps,
            eps,
        ).reshape(stack.size(0), shape[0], shape[1])
    return _newton_schulz(stack, coefficients, steps, eps)


class Muon(torch.optim.Muon):
    """``torch.optim.Muon`` with batched Newton-Schulz, split across DDP ranks.

    Same update and same state (one ``momentum_buffer`` per parameter) as the base class,
    so checkpoints are interchangeable with it. Every rank updates every momentum buffer
    via vectorized ``_foreach`` ops, orthogonalizes only the matrices it owns
    (balanced round-robin per shape bucket with a running rank cursor across buckets so
    every shape uses all ranks and small shapes spread across ranks), and pipelines one
    async collective in flight at a time so Newton-Schulz on shape ``k`` overlaps
    communication of shape ``k - 1`` while keeping peak temporary VRAM bounded to a single
    shape buffer. Each shape picks ``all_gather`` when ``world * per_rank <= 2 * N``
    (minimum wire traffic when matrices outnumber ranks) and falls back to zero-padded
    ``all_reduce(SUM)`` otherwise (avoiding ``world / N`` VRAM and IB padding blowups on
    large multi-node runs). This relies on DDP: full, identical gradients on every rank. A
    single process owns every matrix and communicates nothing.
    """

    @torch.no_grad()
    def step(self, closure=None):  # untyped like torch.optim.Muon.step
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        world, rank = (dist.get_world_size(), dist.get_rank()) if distributed else (1, 0)
        all_gather_fn = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)

        # Keep at most one collective in flight: compute NS for shape k while shape k-1's
        # collective runs, then drain and free shape k-1's buffer before allocating shape k's.
        in_flight: (
            tuple[
                list[torch.Tensor],
                list[int],
                list[list[int]] | None,
                torch.Tensor,
                torch.Tensor | None,
                object,
                float,
                float,
                float,
            ]
            | None
        ) = None

        def _finish_pending() -> None:
            nonlocal in_flight
            if in_flight is None:
                return
            (
                p_params,
                p_indices,
                p_owned_by_rank,
                p_buf,
                _p_local_buf,
                p_work,
                p_lr,
                p_wd,
                p_adjusted_lr,
            ) = in_flight
            in_flight = None
            p_work.wait()  # ty: ignore[unresolved-attribute]  # torch.distributed.Work
            if p_owned_by_rank is None:
                updates = list(p_buf.unbind(0))
            else:
                ordered: list[torch.Tensor | None] = [None] * len(p_indices)
                for r, slots in enumerate(p_owned_by_rank):
                    for local_idx, slot in enumerate(slots):
                        ordered[slot] = p_buf[r, local_idx]
                updates = [u for u in ordered if u is not None]
            shape_params = [p_params[i] for i in p_indices]
            if p_wd != 0.0:
                torch._foreach_mul_(shape_params, 1 - p_lr * p_wd)
            torch._foreach_add_(shape_params, updates, alpha=-p_adjusted_lr)

        owner_cursor = 0
        for group in self.param_groups:
            params: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            bufs: list[torch.Tensor] = []
            self._init_group(group, params, grads, bufs)
            if not params:
                continue
            lr, momentum, wd = group["lr"], group["momentum"], group["weight_decay"]
            num_heads = int(group.get("num_heads", 1))
            if num_heads < 1:
                raise ValueError(f"Muon group num_heads must be >= 1, got {num_heads}")

            torch._foreach_lerp_(bufs, grads, 1 - momentum)
            updates_in = torch._foreach_lerp(grads, bufs, momentum) if group["nesterov"] else bufs

            by_shape: dict[torch.Size, list[int]] = {}
            for i, param in enumerate(params):
                by_shape.setdefault(param.shape, []).append(i)

            for shape, indices in by_shape.items():
                if num_heads > 1 and shape[0] % num_heads != 0:
                    raise ValueError(
                        f"Muon group num_heads={num_heads} does not divide rows={shape[0]}"
                    )
                adjusted_lr = _adjust_muon_lr(lr, group["adjust_lr_fn"], shape, num_heads)
                device = params[indices[0]].device

                if not distributed:
                    stack = torch.stack([updates_in[i] for i in indices]).bfloat16()
                    ortho = _orthogonalize_stack(
                        stack,
                        num_heads=num_heads,
                        shape=shape,
                        coefficients=group["ns_coefficients"],
                        steps=group["ns_steps"],
                        eps=group["eps"],
                    )
                    shape_params = [params[i] for i in indices]
                    if wd != 0.0:
                        torch._foreach_mul_(shape_params, 1 - lr * wd)
                    torch._foreach_add_(shape_params, list(ortho.unbind(0)), alpha=-adjusted_lr)
                    continue

                # Contiguous round-robin within each shape (advancing owner_cursor across
                # shapes) guarantees per_rank == ceil(N / world) without modulo resonance
                # (e.g. 8 Muon weights/layer pinning down_proj onto 1/8 of ranks) while
                # still spreading small shapes across different ranks.
                n_mats = len(indices)
                owned_by_rank: list[list[int]] = [[] for _ in range(world)]
                for slot in range(n_mats):
                    owned_by_rank[(owner_cursor + slot) % world].append(slot)
                owner_cursor = (owner_cursor + n_mats) % world
                per_rank = (n_mats + world - 1) // world
                owned = owned_by_rank[rank]

                ortho: torch.Tensor | None = None
                if owned:
                    stack = torch.stack([updates_in[indices[slot]] for slot in owned]).bfloat16()
                    ortho = _orthogonalize_stack(
                        stack,
                        num_heads=num_heads,
                        shape=shape,
                        coefficients=group["ns_coefficients"],
                        steps=group["ns_steps"],
                        eps=group["eps"],
                    )

                # Drain and free the previous shape's communication buffer now that this
                # shape's Newton-Schulz has overlapped with it.
                _finish_pending()

                if world * per_rank <= 2 * n_mats:
                    local_buf = torch.empty((per_rank, *shape), dtype=torch.bfloat16, device=device)
                    if ortho is not None:
                        local_buf[: len(owned)].copy_(ortho)
                    gathered = torch.empty(
                        (world, per_rank, *shape), dtype=torch.bfloat16, device=device
                    )
                    work = all_gather_fn(
                        gathered.view(world * per_rank, *shape), local_buf, async_op=True
                    )
                    in_flight = (
                        params,
                        indices,
                        owned_by_rank,
                        gathered,
                        local_buf,
                        work,
                        lr,
                        wd,
                        adjusted_lr,
                    )
                else:
                    updates = torch.zeros((n_mats, *shape), dtype=torch.bfloat16, device=device)
                    if ortho is not None:
                        if len(owned) == 1:
                            updates[owned[0]].copy_(ortho[0])
                        else:
                            updates[owned] = ortho
                    work = dist.all_reduce(updates, op=dist.ReduceOp.SUM, async_op=True)
                    in_flight = (
                        params,
                        indices,
                        None,
                        updates,
                        None,
                        work,
                        lr,
                        wd,
                        adjusted_lr,
                    )

        _finish_pending()
        return loss


def _should_use_fused_adamw(adamw_groups: Sequence[AdamwParamGroup]) -> bool:
    """Return True when every AdamW parameter is a floating-point CUDA tensor."""
    params = [p for g in adamw_groups for p in g.params]
    return bool(params) and all(p.is_cuda and p.is_floating_point() for p in params)


def _build_adamw_optimizer(
    adamw_groups: Sequence[AdamwParamGroup],
    cfg: TrainConfig,
) -> torch.optim.AdamW:
    """Build AdamW with groups keyed by weight decay and composed width/depth LR mult.

    Each group's base LR is ``cfg.lr * cfg.adamw_lr_mult * lr_mult``; with μP off,
    depth exponent zero, and ``adamw_lr_mult=1`` every multiplier is ``1.0``, so this
    reduces to the original two-group (decay/no-decay) optimizer at ``cfg.lr``.
    LambdaLR captures each group's ``initial_lr`` and scales them all by the same
    schedule λ, so the heterogeneous base LRs compose correctly. Enables the fused
    CUDA AdamW kernel automatically when all parameters are floating-point CUDA tensors.
    """
    base_lr = cfg.lr * cfg.adamw_lr_mult
    param_groups = [
        {
            "params": list(g.params),
            "weight_decay": g.weight_decay,
            "lr": base_lr * g.lr_mult,
            "decay_target": g.decay_target,
        }
        for g in adamw_groups
    ]
    return AdamW(
        param_groups,
        lr=base_lr,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        eps=cfg.adam_eps,
        fused=_should_use_fused_adamw(adamw_groups),
    )


def build_optimizer(
    model: nn.Module,
    cfg: TrainConfig,
    *,
    evo_head_lr_mult: float = 1.0,
) -> torch.optim.Optimizer:
    """Build the primary optimizer for the configured training mode.

    For ``optimizer="adamw"``, this is the single AdamW optimizer. For
    ``optimizer="muon"``, this returns the primary Muon optimizer; use
    :func:`build_optimizers` when the caller needs the complete optimizer set.

    Args:
        model: The model whose parameters to optimize.
        cfg: Training configuration.
        evo_head_lr_mult: LR multiplier applied to all ``evo_*`` parameters.

    Returns:
        The primary optimizer instance.
    """
    return build_optimizers(model, cfg, evo_head_lr_mult=evo_head_lr_mult)[0]


def build_optimizers(
    model: nn.Module,
    cfg: TrainConfig,
    *,
    evo_head_lr_mult: float = 1.0,
) -> list[torch.optim.Optimizer]:
    """Build all optimizers required by the configured training mode.

    Args:
        model: The model whose parameters to optimize.
        cfg: Training configuration.
        evo_head_lr_mult: LR multiplier applied to all ``evo_*`` parameters.

    Returns:
        A list containing one AdamW optimizer for the default path, or a Muon
        optimizer plus an auxiliary AdamW optimizer for ``optimizer="muon"``.
    """
    # μP+Muon requires the aspect-ratio-only "original" adjust-lr fn: the default
    # "match_rms_adamw" scales like √width and breaks LR transfer (see docs/mup-lr.md).
    if (
        cfg.optimizer == "muon"
        and cfg.muon_adjust_lr_fn == "match_rms_adamw"
        and getattr(model.config, "mup_enable", False)
    ):
        raise ValueError(
            "μP with Muon requires muon_adjust_lr_fn='original' (the default; got "
            "'match_rms_adamw', which scales like √width and does not transfer). Set "
            "train.muon_adjust_lr_fn=original (see docs/mup-lr.md)."
        )

    param_groups = partition_optimizer_params(model, cfg, evo_head_lr_mult=evo_head_lr_mult)
    if cfg.optimizer == "adamw":
        return [_build_adamw_optimizer(param_groups.adamw_groups, cfg)]

    if cfg.muon_per_head and cfg.parallelism == "hsdp":
        raise ValueError(
            "train.muon_per_head=true is not supported with train.parallelism='hsdp' "
            "(HSDP uses torch.optim.Muon directly)"
        )

    # The distributed step needs full, replicated matrices; HSDP shards them (#128).
    muon_cls = torch.optim.Muon if cfg.parallelism == "hsdp" else Muon
    muon_optimizer = muon_cls(
        [
            (
                {"params": list(group.params), "lr": cfg.lr * group.lr_mult}
                if group.num_heads == 1
                else {
                    "params": list(group.params),
                    "lr": cfg.lr * group.lr_mult,
                    "num_heads": group.num_heads,
                }
            )
            for group in param_groups.muon_groups
        ],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        momentum=cfg.muon_momentum,
        nesterov=cfg.muon_nesterov,
        ns_steps=cfg.muon_ns_steps,
        adjust_lr_fn=cfg.muon_adjust_lr_fn,
    )
    auxiliary_adamw = _build_adamw_optimizer(param_groups.adamw_groups, cfg)
    return [muon_optimizer, auxiliary_adamw]


@dataclass
class PowerScheduleState:
    """Live token-progress state read by token-indexed ``wsd_power`` schedulers.

    ``tokens_seen`` is updated from the rank-synced token counter before every
    ``scheduler.step()``. ``warmup_end_tokens`` latches once ``step >= warmup_steps``
    so the power-law phase starts smoothly at multiplier ``1.0`` at the end of warmup;
    ``decay_start_mult`` latches once ``step >= warmup_steps + stable_steps`` so the
    linear decay starts smoothly from the power-law multiplier at the decay boundary
    (both on uninterrupted runs and when branching off a checkpoint).
    """

    tokens_seen: int = 0
    warmup_end_tokens: int | None = None
    decay_start_mult: float | None = None


def get_schedule_fn(
    scheduler_name: str,
    warmup_steps: int,
    total_steps: int,
    min_ratio: float = 0.0,
    stable_steps: int = 0,
    *,
    wsd_power_alpha: float = 0.5,
    wsd_power_tokens: int | None = None,
    power_state: PowerScheduleState | None = None,
) -> Callable[[int], float]:
    """Return a step -> lr_multiplier function for LambdaLR.

    Most schedule variants follow a three-phase structure:
    warmup (linear 0->1) -> stable (1.0) -> decay (1.0 -> min_ratio).

    ``wsd_power`` replaces the flat stable plateau with a horizon-free power-law
    pre-decay ``(1 + elapsed / scale)**(-wsd_power_alpha)`` (Shen et al. 2024),
    indexed by cumulative tokens when ``wsd_power_tokens`` is set (via ``power_state``)
    or by steps relative to ``max(1, warmup_steps)`` when unset, followed by a
    branchable linear decay from the power-law multiplier at
    ``warmup_steps + stable_steps`` down to ``min_ratio``.

    For non-WSD schedules, the stable phase has zero length.

    Args:
        scheduler_name: One of ``warmup_linear``, ``warmup_cosine``,
            ``wsd_linear``, ``wsd_cosine``, ``wsd_sqrt``, ``wsd_power``.
        warmup_steps: Number of linear warmup steps.
        total_steps: Total training steps.
        min_ratio: Minimum LR as a fraction of peak LR (min_lr / lr).
        stable_steps: Number of plateau / power-law pre-decay steps after warmup
            (only meaningful for WSD schedules).
        wsd_power_alpha: Power-law decay exponent for ``wsd_power`` (> 0).
        wsd_power_tokens: Token half-scale ``D_0`` for token-indexed ``wsd_power``
            (``None`` falls back to step-indexed scaling by ``max(1, warmup_steps)``).
        power_state: Mutable :class:`PowerScheduleState` updated by the trainer for
            token-indexed ``wsd_power`` (allocated fresh when omitted).

    Returns:
        A callable mapping step number to LR multiplier.
    """
    is_wsd = scheduler_name.startswith("wsd_")
    is_cosine = scheduler_name.endswith("_cosine")
    is_sqrt = scheduler_name.endswith("_sqrt")
    is_power = scheduler_name == "wsd_power"

    stable_steps = stable_steps if is_wsd else 0
    decay_start_step = warmup_steps + stable_steps
    decay_steps = max(1, total_steps - decay_start_step)

    if is_power:
        state = power_state if power_state is not None else PowerScheduleState()
        step_scale = float(max(1, warmup_steps))

        def _power_mult_from_tokens() -> float:
            assert wsd_power_tokens is not None
            warmup_tokens = 0 if state.warmup_end_tokens is None else state.warmup_end_tokens
            elapsed = max(0, state.tokens_seen - warmup_tokens)
            raw = (1.0 + elapsed / wsd_power_tokens) ** (-wsd_power_alpha)
            return max(min_ratio, raw)

        def _power_mult_from_step(step: int) -> float:
            elapsed = max(0, step - warmup_steps)
            raw = (1.0 + elapsed / step_scale) ** (-wsd_power_alpha)
            return max(min_ratio, raw)

        def power_schedule_fn(current_step: int) -> float:
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)

            if wsd_power_tokens is not None:
                if current_step < decay_start_step:
                    if state.warmup_end_tokens is None:
                        state.warmup_end_tokens = state.tokens_seen
                    return _power_mult_from_tokens()
                if state.decay_start_mult is None:
                    if state.warmup_end_tokens is None:
                        state.warmup_end_tokens = 0
                    state.decay_start_mult = _power_mult_from_tokens()
                start_mult = state.decay_start_mult
            else:
                if current_step < decay_start_step:
                    return _power_mult_from_step(current_step)
                start_mult = _power_mult_from_step(decay_start_step)

            progress = min((current_step - decay_start_step) / decay_steps, 1.0)
            return min_ratio + (start_mult - min_ratio) * (1.0 - progress)

        return power_schedule_fn

    def schedule_fn(current_step: int) -> float:
        # Warmup phase: linear ramp from 0 to 1
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)

        # Stable phase (WSD only): hold at peak
        if current_step < decay_start_step:
            return 1.0

        # Decay phase
        progress = (current_step - decay_start_step) / decay_steps
        progress = min(progress, 1.0)

        if is_cosine:
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        elif is_sqrt:
            decay = 1.0 - math.sqrt(progress)
        else:
            decay = 1.0 - progress

        return min_ratio + (1.0 - min_ratio) * decay

    return schedule_fn


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    total_steps: int,
    *,
    power_state: PowerScheduleState | None = None,
) -> LambdaLR:
    """Build a learning rate scheduler from config.

    Args:
        optimizer: The optimizer to schedule.
        cfg: Training configuration.
        total_steps: Total number of training steps.
        power_state: Shared :class:`PowerScheduleState` for token-indexed ``wsd_power``.

    Returns:
        A LambdaLR scheduler.
    """
    min_ratio = cfg.min_lr / cfg.lr if cfg.lr > 0 else 0.0

    schedule_fn = get_schedule_fn(
        scheduler_name=cfg.scheduler,
        warmup_steps=cfg.warmup_steps,
        total_steps=total_steps,
        min_ratio=min_ratio,
        stable_steps=cfg.stable_steps,
        wsd_power_alpha=cfg.wsd_power_alpha,
        wsd_power_tokens=cfg.wsd_power_tokens,
        power_state=power_state,
    )

    return LambdaLR(optimizer, schedule_fn)


def build_schedulers(
    optimizers: Sequence[torch.optim.Optimizer],
    cfg: TrainConfig,
    total_steps: int,
    *,
    power_state: PowerScheduleState | None = None,
) -> list[LambdaLR]:
    """Build one scheduler per optimizer.

    Args:
        optimizers: Optimizers to schedule.
        cfg: Training configuration.
        total_steps: Total number of training steps.
        power_state: Shared :class:`PowerScheduleState` for token-indexed ``wsd_power``.

    Returns:
        A list of LambdaLR schedulers in the same order as ``optimizers``.
    """
    shared_state = power_state if power_state is not None else PowerScheduleState()
    return [
        build_scheduler(optimizer, cfg, total_steps, power_state=shared_state)
        for optimizer in optimizers
    ]
