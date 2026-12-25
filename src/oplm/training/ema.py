"""Exponential moving average of trainable weights (``train.ema_decay``; off by default)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

if TYPE_CHECKING:
    from torch import nn

__all__ = [
    "EMA_HF_DIRNAME",
    "EMA_SIDECAR_NAME",
    "build_ema",
    "sync_ema_buffers",
    "update_ema_parameters",
]

EMA_SIDECAR_NAME = "ema.pt"
EMA_HF_DIRNAME = "hf_ema"


def _ema_averaged_buffer_names(model: nn.Module) -> frozenset[str]:
    """Return full buffer names tagged via ``_ema_average_buffers`` on their owning modules."""
    names: set[str] = set()
    for prefix, mod in model.named_modules():
        for buf_name in getattr(mod, "_ema_average_buffers", ()):
            names.add(f"{prefix}.{buf_name}" if prefix else buf_name)
    return frozenset(names)


def build_ema(model: nn.Module, decay: float) -> AveragedModel:
    """Deep-copy ``model`` into an EMA tracker driven by ``update_ema_parameters``.

    The first update copies the live weights; every later call applies
    ``ema = decay * ema + (1 - decay) * live``. ``n_averaged`` counts the updates
    and is part of the tracker's ``state_dict``. Buffers are not averaged unless
    their owning module declares ``_ema_average_buffers``; see
    :func:`update_ema_parameters` and :func:`sync_ema_buffers`.

    Args:
        model: The unwrapped (no DDP/compile wrapper) live model.
        decay: EMA decay in ``(0, 1)``.
    """
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=False)
    ema.module.eval()
    return ema


def update_ema_parameters(ema: AveragedModel, model: nn.Module, decay: float) -> None:
    """Update EMA weights and any buffers declared in ``_ema_average_buffers``.

    Owning modules may set ``self._ema_average_buffers = frozenset({...})`` to opt
    specific persistent buffers into the same first-step-copy then ``lerp_(..., 1 - decay)``
    update used for trainable parameters.
    """
    avg_names = _ema_averaged_buffer_names(model)
    first_update = int(ema.n_averaged) == 0
    saved_ema_bufs: dict[str, torch.Tensor] = {}
    if avg_names and not first_update:
        with torch.no_grad():
            for name, ema_buffer in ema.module.named_buffers():
                if name in avg_names:
                    saved_ema_bufs[name] = ema_buffer.detach().clone()

    # PyTorch's AveragedModel(use_buffers=False) copies every buffer from `model` into
    # `ema.module` during update_parameters(); restore and lerp tagged buffers afterward.
    ema.update_parameters(model)
    if not avg_names:
        return
    with torch.no_grad():
        for (name, ema_buffer), (live_name, live_buffer) in zip(
            ema.module.named_buffers(), model.named_buffers(), strict=True
        ):
            assert name == live_name, f"buffer order mismatch: {name} vs {live_name}"
            if name not in avg_names:
                continue
            if first_update:
                ema_buffer.copy_(live_buffer)
            else:
                ema_buffer.copy_(saved_ema_bufs[name]).lerp_(
                    live_buffer.to(device=ema_buffer.device, dtype=ema_buffer.dtype),
                    1.0 - decay,
                )


@torch.no_grad()
def sync_ema_buffers(ema: AveragedModel, model: nn.Module) -> None:
    """Copy the live model's non-EMA-averaged buffers into the EMA copy before exporting it.

    OPLM's buffers (RoPE caches, residual ``alpha``) are constants, so this is a
    no-op in practice; it keeps an exported ``hf_ema/`` self-consistent for any
    buffer that does change during training. Buffers listed in an owning module's
    ``_ema_average_buffers`` are skipped so their EMA averages are preserved.
    """
    avg_names = _ema_averaged_buffer_names(model)
    for (name, ema_buffer), (live_name, live_buffer) in zip(
        ema.module.named_buffers(), model.named_buffers(), strict=True
    ):
        assert name == live_name, f"buffer order mismatch: {name} vs {live_name}"
        if name in avg_names:
            continue
        ema_buffer.copy_(live_buffer)
