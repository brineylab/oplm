"""DDP-safe in-training diagnostics for OPLM.evo annealing runs.

Tracks per-group gradient norms (``backbone``, ``evo_head``, ``film``), FiLM
modulation RMS across early/mid/late transformer layers, FiLM projection weight
RMS, and relative weight drift of the pretrained ``backbone`` and ``lm_head``
against their run-start CPU ``bfloat16`` snapshot.

Hook-free on the compiled training model and main-process-only under DDP /
single-GPU (zero collectives, zero GPU VRAM overhead for snapshots).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import torch

from oplm.training.callbacks import TrainerCallback

if TYPE_CHECKING:
    from torch import nn

    from oplm.training.trainer import Trainer

logger = logging.getLogger(__name__)

__all__ = ["EvoDiagnosticsCallback", "classify_evo_param"]

_FILM_MARKERS = ("evo_conditioner.", "evo_film.", "evo_modulator.", "evo_lock_embed")
_DRIFT_GROUPS = ("backbone", "lm_head")
_GRAD_GROUPS = ("backbone", "evo_head", "film")
_UNSUPPORTED_PARALLELISM = frozenset({"fsdp", "hsdp"})


def classify_evo_param(name: str) -> str:
    """Classify a named parameter into ``evo_head``, ``film``, ``lm_head``, or ``backbone``."""
    if name.startswith("evo_head.") or ".evo_head." in name:
        return "evo_head"
    if any(marker in name for marker in _FILM_MARKERS):
        return "film"
    if name.startswith("lm_head.") or ".lm_head." in name:
        return "lm_head"
    return "backbone"


def _partition_layers_thirds(num_layers: int) -> dict[str, list[int]]:
    """Partition ``range(num_layers)`` into ``early``, ``mid``, and ``late`` buckets."""
    if num_layers <= 0:
        return {}
    if num_layers == 1:
        return {"early": [0], "mid": [0], "late": [0]}
    if num_layers == 2:
        return {"early": [0], "mid": [0, 1], "late": [1]}
    b1 = num_layers // 3
    b2 = (2 * num_layers) // 3
    return {
        "early": list(range(0, b1)),
        "mid": list(range(b1, b2)),
        "late": list(range(b2, num_layers)),
    }


def _resolve_backbone(model: nn.Module) -> nn.Module | None:
    """Locate the ``OplmStack`` carrying ``evo_conditioner`` and ``layers``."""
    oplm = getattr(model, "oplm", None)
    if oplm is not None:
        backbone = getattr(oplm, "backbone", None)
        if backbone is not None:
            return backbone
    backbone = getattr(model, "backbone", None)
    if backbone is not None:
        return backbone
    if hasattr(model, "evo_conditioner") and hasattr(model, "layers"):
        return model
    return None


class EvoDiagnosticsCallback(TrainerCallback):
    """Log ``evo_diag/*`` grad norms, FiLM modulation RMS, and relative weight drift.

    Registers a ``step_pre_hook`` on the first unwrapped optimizer (capturing
    per-group gradient norms before ``zero_grad()``) and a ``step_post_hook`` on
    the last unwrapped optimizer (measuring FiLM activation/weight RMS and
    relative drift against a CPU ``bfloat16`` initial snapshot). Runs on the
    main process only with zero collectives and no forward hooks on the compiled
    training model.
    """

    def __init__(self, *, every: int = 100) -> None:
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise ValueError(f"every must be an int >= 1, got {every!r}")
        self.every = every
        self._trainer: Trainer | None = None
        self._model: nn.Module | None = None
        self._named: list[tuple[str, torch.Tensor, str]] = []
        self._init_snapshots: dict[str, torch.Tensor] = {}
        self._init_norms: dict[str, float] = {}
        self._step_grad_metrics: dict[str, float] = {}
        self._pending: dict[str, float] = {}
        self._active_due = False

    def on_train_start(self, trainer: Trainer) -> None:
        """Snapshot initial backbone/lm_head weights on CPU and register optimizer hooks."""
        if not trainer.accelerator.is_main_process:
            return
        if trainer.cfg.train.parallelism in _UNSUPPORTED_PARALLELISM:
            logger.warning(
                "EvoDiagnosticsCallback skipped under train.parallelism=%r "
                "(requires replicated DDP or single-GPU parameters).",
                trainer.cfg.train.parallelism,
            )
            return

        from oplm.training.checkpoint import _unwrap_optimizer

        self._trainer = trainer
        model = trainer.accelerator.unwrap_model(trainer.model, keep_torch_compile=False)
        self._model = model
        self._named = [
            (name, param, classify_evo_param(name))
            for name, param in model.named_parameters()
            if param.requires_grad
        ]

        self._init_snapshots = {}
        init_sq: dict[str, float] = {group: 0.0 for group in _DRIFT_GROUPS}
        for name, param, group in self._named:
            if group in _DRIFT_GROUPS:
                snap = param.detach().to(device="cpu", dtype=torch.bfloat16).clone()
                self._init_snapshots[name] = snap
                init_sq[group] += float(snap.double().pow(2).sum().item())
        self._init_norms = {group: math.sqrt(sq) for group, sq in init_sq.items()}

        inner = [_unwrap_optimizer(opt) for opt in trainer.optimizers]
        inner[0].register_step_pre_hook(self._pre_step)
        inner[-1].register_step_post_hook(self._post_step)

    def _due(self) -> bool:
        return self._trainer is not None and (self._trainer.global_step + 1) % self.every == 0

    def _pre_step(self, *_: object) -> None:
        if not self._due():
            self._active_due = False
            self._step_grad_metrics = {}
            return

        self._active_due = True
        sq: dict[str, float] = {group: 0.0 for group in _GRAD_GROUPS}
        has_grad: dict[str, bool] = {group: False for group in _GRAD_GROUPS}
        for _name, param, group in self._named:
            if group not in sq or param.grad is None:
                continue
            grad = param.grad.detach()
            sq[group] += float(grad.float().pow(2).sum().to("cpu", dtype=torch.float64).item())
            has_grad[group] = True

        grad_metrics: dict[str, float] = {}
        norms: dict[str, float] = {}
        for group in _GRAD_GROUPS:
            norm_val = math.sqrt(sq[group]) if has_grad[group] else 0.0
            norms[group] = norm_val
            if has_grad[group]:
                grad_metrics[f"evo_diag/grad_norm_{group}"] = norm_val
        if norms["backbone"] > 0.0 and (has_grad["evo_head"] or has_grad["film"]):
            evo_norm = math.hypot(norms["evo_head"], norms["film"])
            grad_metrics["evo_diag/grad_norm_ratio_evo_to_backbone"] = evo_norm / norms["backbone"]

        self._step_grad_metrics = grad_metrics

    def _compute_film_metrics(self) -> dict[str, float]:
        model = self._model
        if model is None:
            return {}
        backbone = _resolve_backbone(model)
        if backbone is None:
            return {}
        conditioner = getattr(backbone, "evo_conditioner", None)
        layers = getattr(backbone, "layers", None)
        if conditioner is None or layers is None or len(layers) == 0:
            return {}

        device = next((param.device for _, param, _ in self._named), torch.device("cpu"))
        t_probe = torch.tensor([[0.1, 0.5, 1.0]], device=device, dtype=torch.float32)

        layer_scale_sq: dict[int, float] = {}
        layer_scale_n: dict[int, int] = {}
        layer_shift_sq: dict[int, float] = {}
        layer_shift_n: dict[int, int] = {}
        proj_sq = 0.0
        proj_n = 0

        with torch.no_grad():
            evo_cond = conditioner(t_probe)
            for idx, block in enumerate(layers):
                mod = getattr(block, "evo_film", None)
                if mod is None:
                    mod = getattr(block, "evo_modulator", None)
                if mod is None:
                    continue
                scale_attn, shift_attn, scale_ffn, shift_ffn = mod(evo_cond)
                s_sq = float(
                    (scale_attn.float().pow(2).sum() + scale_ffn.float().pow(2).sum())
                    .to("cpu", dtype=torch.float64)
                    .item()
                )
                s_n = scale_attn.numel() + scale_ffn.numel()
                sh_sq = float(
                    (shift_attn.float().pow(2).sum() + shift_ffn.float().pow(2).sum())
                    .to("cpu", dtype=torch.float64)
                    .item()
                )
                sh_n = shift_attn.numel() + shift_ffn.numel()
                layer_scale_sq[idx] = s_sq
                layer_scale_n[idx] = s_n
                layer_shift_sq[idx] = sh_sq
                layer_shift_n[idx] = sh_n

                proj = getattr(mod, "proj", None)
                proj_w = getattr(proj, "weight", None)
                if isinstance(proj_w, torch.Tensor):
                    proj_sq += float(
                        proj_w.detach().float().pow(2).sum().to("cpu", dtype=torch.float64).item()
                    )
                    proj_n += proj_w.numel()

        metrics: dict[str, float] = {}
        thirds = _partition_layers_thirds(len(layers))
        for label, indices in thirds.items():
            tot_s_sq = sum(layer_scale_sq[i] for i in indices if i in layer_scale_sq)
            tot_s_n = sum(layer_scale_n[i] for i in indices if i in layer_scale_n)
            tot_sh_sq = sum(layer_shift_sq[i] for i in indices if i in layer_shift_sq)
            tot_sh_n = sum(layer_shift_n[i] for i in indices if i in layer_shift_n)
            if tot_s_n > 0:
                metrics[f"evo_diag/film_scale_rms_{label}"] = math.sqrt(tot_s_sq / tot_s_n)
            if tot_sh_n > 0:
                metrics[f"evo_diag/film_shift_rms_{label}"] = math.sqrt(tot_sh_sq / tot_sh_n)

        if proj_n > 0:
            metrics["evo_diag/film_proj_weight_rms"] = math.sqrt(proj_sq / proj_n)
        return metrics

    def _compute_drift_metrics(self) -> dict[str, float]:
        diff_sq: dict[str, float] = {group: 0.0 for group in _DRIFT_GROUPS}
        for name, param, group in self._named:
            snap = self._init_snapshots.get(name)
            if snap is None:
                continue
            cur_cpu = param.detach().to(device="cpu", dtype=torch.float32)
            diff = cur_cpu - snap.float()
            diff_sq[group] += float(diff.double().pow(2).sum().item())

        metrics: dict[str, float] = {}
        for group in _DRIFT_GROUPS:
            init_norm = self._init_norms.get(group, 0.0)
            if init_norm > 0.0:
                metrics[f"evo_diag/{group}_rel_drift"] = math.sqrt(diff_sq[group]) / init_norm
        return metrics

    def _post_step(self, *_: object) -> None:
        if not self._active_due or self._trainer is None:
            return
        self._active_due = False
        metrics = dict(self._step_grad_metrics)
        self._step_grad_metrics = {}
        metrics.update(self._compute_film_metrics())
        metrics.update(self._compute_drift_metrics())
        self._pending = metrics

    def on_log(self, trainer: Trainer, metrics: dict[str, float], step: int) -> None:
        """Emit stashed ``evo_diag/*`` metrics alongside the training-loss log."""
        if self._pending and "train/loss" in metrics:
            trainer.accelerator.log(self._pending | {"train/global_step": step}, step=step)
            self._pending = {}
