"""μP (maximal update parametrization) helpers for the training side.

The single scaling quantity of the μP recipe is the per-matrix fan-in multiplier
``m_W = fan_in / fan_in_base``, computed by :meth:`OplmConfig.mup_fanin_mult` —
the model-package single source of truth (so width-aware init stays
``trust_remote_code``-safe). This module wraps that quantity for training:

* :func:`mup_fanin_mult` / :func:`mup_lr_multiplier` — consumed by ``optim.py`` to
  scale per-group AdamW learning rates (Phase 4);
* :func:`coord_check` — the empirical correctness gate (per-activation RMS vs
  width);
* :class:`SweepMetricsCallback` — the LR-cell metric utility.

See ``docs/mup-lr.md`` ("Parameterization", "Coordinate check") for the recipe table and
the coord-check pass/fail oracle.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from oplm.training.callbacks import TrainerCallback

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import pandas as pd

    from oplm.config import TrainConfig
    from oplm.model.configuration_oplm import OplmConfig
    from oplm.training.trainer import Trainer

__all__ = [
    "CoordCheckRow",
    "CoordCheckSummary",
    "StabilityDiagnosticsCallback",
    "SweepMetricsCallback",
    "coord_check",
    "mup_fanin_mult",
    "mup_lr_multiplier",
    "summarize_coord_check",
]

# Parameter-name suffixes that identify μP readouts (width-independent LR, ×1):
# the untied LM decoder, fine-tuning classifier heads, and EvoCTMCHead readouts.
# Their `.bias` counterparts are 1-D and already covered by the ndim guard in
# `mup_lr_multiplier`. Mirrors the `_is_readout` flags consumed by width-aware
# init (Phase 2), which dispatch by module flag since init gets no name.
_READOUT_WEIGHT_SUFFIXES = (
    "lm_head.decoder.weight",
    "classifier.weight",
    "evo_head.ins_decoder.weight",
    "evo_head.sub_rate_proj.weight",
    "evo_head.del_rate_proj.weight",
    "evo_head.ins_rate_proj.weight",
)


# ----------------------------------------------------------------------------
# Per-matrix multipliers (single source of truth for init + LR scaling)
# ----------------------------------------------------------------------------


def mup_fanin_mult(module_or_param: nn.Linear | torch.Tensor, config: OplmConfig) -> float:
    """Per-matrix μP fan-in multiplier ``m_W`` for a Linear module or weight tensor.

    Training-side wrapper over :meth:`OplmConfig.mup_fanin_mult` (the model-package
    single source of truth): pulls the matrix fan-in off ``module_or_param`` and
    delegates. Returns ``1.0`` for non-2-D tensors (biases, norms, conv kernels)
    and whenever μP is disabled, so callers can divide by it unconditionally.

    Args:
        module_or_param: An ``nn.Linear`` (fan-in = ``in_features``) or a weight
            tensor (fan-in = ``shape[1]`` for a 2-D weight).
        config: The model config carrying the μP knobs.
    """
    if isinstance(module_or_param, nn.Linear):
        fan_in = module_or_param.in_features
    elif isinstance(module_or_param, torch.Tensor):
        if module_or_param.ndim != 2:
            return 1.0
        fan_in = module_or_param.shape[1]
    else:
        raise TypeError(
            f"mup_fanin_mult expects nn.Linear or torch.Tensor, got {type(module_or_param)!r}"
        )
    return config.mup_fanin_mult(fan_in)


def mup_lr_multiplier(name: str, param: torch.Tensor, config: OplmConfig) -> float:
    """Per-parameter μP learning-rate multiplier for the AdamW path.

    Hidden weight matrices take ``1 / m_W``: ``1/m`` for hidden-fan-in matrices
    (``q/k/v/o_proj``, ``gate/up_proj``, ``lm_head.dense.weight``,
    ``evo_head.ins_dense.weight``) and ``1/m_ffn`` for ``down_proj`` (fan-in =
    ``intermediate_size``). Embeddings (μP input weights), μP readouts
    (``lm_head.decoder.weight``, ``classifier.weight``, ``evo_head`` readouts),
    width-independent auxiliary linears (``evo_conditioner.*``, ``evo_film.*``),
    norms, biases, and every non-2-D parameter take ``1.0``. Returns ``1.0``
    wholesale when μP is disabled, so param-group assembly is identical to the
    non-μP path (a config without μP knobs, such as ``FoldConfig``, takes the non-μP
    path). Mirrors the role dispatch of width-aware init (Phase 2).

    Args:
        name: The parameter's dotted name from ``model.named_parameters()``.
        param: The parameter tensor (its ndim/fan-in select the role).
        config: The model config carrying the μP knobs.
    """
    if not getattr(config, "mup_enable", False):
        return 1.0
    if (
        param.ndim != 2
        or "embed" in name
        or name.endswith(_READOUT_WEIGHT_SUFFIXES)
        or name.startswith(("evo_conditioner.", "evo_film."))
        or ".evo_conditioner." in name
        or ".evo_film." in name
    ):
        return 1.0
    return 1.0 / mup_fanin_mult(param, config)


# ----------------------------------------------------------------------------
# Coordinate check
# ----------------------------------------------------------------------------

_RESIDUAL_FINAL_NAME = "oplm.backbone.residual_final"
_DEPTH_CHECKED_MODULES = frozenset(
    {
        "oplm.backbone.embed_tokens.embed_tokens",
        "oplm.backbone.layers.*",
        _RESIDUAL_FINAL_NAME,
        "oplm.backbone.final_norm",
        "lm_head.dense",
        "lm_head.decoder",
    }
)


@dataclass(frozen=True)
class CoordCheckRow:
    """One collapsed module type's scaling across the swept width or depth range."""

    module: str
    rms_lo: float
    rms_hi: float
    rms_ratio: float
    delta_lo: float
    delta_hi: float
    delta_ratio: float
    update_lo: float | None
    update_hi: float | None
    update_ratio: float | None
    checked: bool
    flagged: bool


@dataclass(frozen=True)
class CoordCheckSummary:
    """Two-sided coordinate-check oracle verdict and per-module ratios."""

    scaling: str
    axis: str
    lo: int
    hi: int
    growth_flag: float
    rows: list[CoordCheckRow]
    failures: list[str]
    passed: bool


def _collapse_layer_name(name: str) -> str:
    return re.sub(r"layers\.\d+", "layers.*", name)


def _tensor_rms(t: torch.Tensor) -> float:
    return float(t.pow(2).mean().sqrt().item())


def _safe_ratio(lo: float, hi: float) -> float:
    if lo <= 0.0 and hi <= 0.0:
        return 0.0
    if lo <= 0.0:
        return float("inf")
    return hi / lo


def _deviation_from_unity(ratio: float) -> float:
    if not math.isfinite(ratio) or ratio <= 0.0:
        return float("inf")
    return max(ratio, 1.0 / ratio)


def _resolve_coord_train_cfg(
    train_cfg: TrainConfig | None,
    *,
    optimizer: str | None,
    lr: float | None,
    steps: int,
) -> TrainConfig:
    from oplm.config import TrainConfig

    if train_cfg is None:
        resolved_opt = optimizer or "muon"
        resolved_lr = 1e-2 if lr is None else lr
        return TrainConfig(
            optimizer=resolved_opt,
            lr=resolved_lr,
            weight_decay=0.0,
            embedding_weight_decay=0.0,
            weight_decay_to_init=0.0,
            warmup_steps=0,
            max_steps=steps,
            muon_adjust_lr_fn="original",
            wandb_enabled=False,
        )
    return replace(
        train_cfg,
        optimizer=optimizer if optimizer is not None else train_cfg.optimizer,
        lr=lr if lr is not None else train_cfg.lr,
        weight_decay=0.0,
        embedding_weight_decay=0.0,
        weight_decay_to_init=0.0,
        warmup_steps=0,
        max_steps=steps,
        wandb_enabled=False,
    )


def _compute_own_update_rms(
    module: nn.Module,
    name: str,
    x0_entry: tuple[torch.Tensor, ...],
    w0: dict[str, torch.Tensor],
    delta_rms: float,
) -> float:
    """Compute a module's own-parameter update RMS on its ``t=0`` input (``||ΔW x_0||``)."""
    from oplm.model.conv import CanonConv, canon_conv_reference

    if isinstance(module, nn.Linear):
        dw = module.weight.detach().float().cpu() - w0[f"{name}.weight"]
        db = (
            module.bias.detach().float().cpu() - w0[f"{name}.bias"]
            if module.bias is not None
            else None
        )
        return _tensor_rms(F.linear(x0_entry[0], dw, db))
    if isinstance(module, nn.Embedding):
        return delta_rms
    if isinstance(module, CanonConv):
        dw = (module.conv.weight.detach().float().cpu() - w0[f"{name}.conv.weight"]).squeeze(1)
        x0 = x0_entry[0]
        mask0 = x0_entry[1]
        seg0 = x0_entry[2] if len(x0_entry) > 2 else None
        dy = canon_conv_reference(x0, dw, mask0, seg0, torch.float32, False)
        return _tensor_rms(dy)
    return float("nan")


def _run_coord_point(
    model_cfg: OplmConfig,
    train_cfg: TrainConfig,
    batch_on_device: dict[str, torch.Tensor],
    *,
    steps: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, object]]:
    """Run one width/depth point of :func:`coord_check` and return its tidy records."""
    from oplm.model import OplmForMaskedLM
    from oplm.model.conv import CanonConv
    from oplm.model.transformer import OplmBlock
    from oplm.training.optim import build_optimizers

    torch.manual_seed(seed)
    width = int(model_cfg.hidden_size)
    depth = int(model_cfg.num_hidden_layers)
    model = OplmForMaskedLM(model_cfg).to(device)
    model.train()

    optimizers = build_optimizers(model, train_cfg)
    w0 = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}
    names = {mod: name for name, mod in model.named_modules()}
    final_norm = model.oplm.backbone.final_norm

    records: list[dict[str, object]] = []
    h0_map: dict[tuple[str, int], torch.Tensor] = {}
    x0_map: dict[tuple[str, int], tuple[torch.Tensor, ...]] = {}
    step_ref = {"t": 0}
    call_counts: dict[str, int] = {}

    def _record_activation(
        mod_name: str,
        tensor: torch.Tensor,
        mod: nn.Module | None,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        t = step_ref["t"]
        idx = call_counts.get(mod_name, 0)
        call_counts[mod_name] = idx + 1
        key = (mod_name, idx)

        x_cpu = tensor.detach().float().cpu()
        rms = _tensor_rms(x_cpu)
        is_param_mod = isinstance(mod, (nn.Linear, nn.Embedding, CanonConv))
        if t == 0:
            h0_map[key] = x_cpu
            if isinstance(mod, nn.Linear) and args and isinstance(args[0], torch.Tensor):
                x0_map[key] = (args[0].detach().float().cpu(),)
            elif isinstance(mod, CanonConv) and args and isinstance(args[0], torch.Tensor):
                mask_arg = args[1] if len(args) > 1 else kwargs.get("attention_mask")
                seg_arg = args[2] if len(args) > 2 else kwargs.get("segment_ids")
                assert isinstance(mask_arg, torch.Tensor)
                entry: tuple[torch.Tensor, ...] = (
                    args[0].detach().float().cpu(),
                    mask_arg.detach().cpu(),
                )
                if isinstance(seg_arg, torch.Tensor):
                    entry = (*entry, seg_arg.detach().cpu())
                x0_map[key] = entry
            delta_rms = 0.0
            update_rms = 0.0 if is_param_mod else float("nan")
        else:
            delta_rms = _tensor_rms(x_cpu - h0_map[key])
            if mod is not None and is_param_mod:
                update_rms = _compute_own_update_rms(
                    mod, mod_name, x0_map.get(key, ()), w0, delta_rms
                )
            else:
                update_rms = float("nan")

        records.append(
            {
                "width": width,
                "depth": depth,
                "module": mod_name,
                "step": t,
                "rms": rms,
                "delta_rms": delta_rms,
                "update_rms": update_rms,
            }
        )

    def _make_hook(
        is_final_norm: bool,
    ) -> Callable[[nn.Module, tuple[object, ...], dict[str, object], object], None]:
        def hook(
            mod: nn.Module,
            args: tuple[object, ...],
            kwargs: dict[str, object],
            output: object,
        ) -> None:
            if is_final_norm and args and isinstance(args[0], torch.Tensor):
                _record_activation(_RESIDUAL_FINAL_NAME, args[0], None, (), {})
            tensor = output[0] if isinstance(output, tuple) and output else output
            if not isinstance(tensor, torch.Tensor):
                return
            _record_activation(names[mod], tensor, mod, args, kwargs)

        return hook

    handles = []
    for mod in model.modules():
        if mod is final_norm:
            handles.append(mod.register_forward_hook(_make_hook(True), with_kwargs=True))
        elif isinstance(mod, (nn.Linear, nn.Embedding, CanonConv, OplmBlock)):
            handles.append(mod.register_forward_hook(_make_hook(False), with_kwargs=True))

    try:
        for t in range(steps + 1):
            step_ref["t"] = t
            call_counts.clear()
            outputs = model(**batch_on_device)
            if t == steps:
                break
            if outputs.loss is None:
                raise ValueError("coord_check requires a batch with 'labels' to compute a loss")
            outputs.loss.backward()
            for opt in optimizers:
                opt.step()
            model.zero_grad(set_to_none=True)
    finally:
        for handle in handles:
            handle.remove()

    return records


def coord_check(
    build_cfg_fn: Callable[[int], OplmConfig],
    widths: Sequence[int],
    batch: Mapping[str, torch.Tensor],
    *,
    steps: int = 3,
    optimizer: str | None = None,
    seed: int = 0,
    lr: float | None = None,
    scaling: str = "width",
    device: torch.device | str | None = None,
    train_cfg: TrainConfig | None = None,
    depths: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Run a μP coordinate check: activation RMS, activation delta, and own-update RMS.

    For each swept width (or depth when ``scaling="depth"``), builds an
    :class:`~oplm.model.OplmForMaskedLM`, hooks every ``nn.Linear``, ``nn.Embedding``,
    :class:`~oplm.model.conv.CanonConv`, :class:`~oplm.model.transformer.OplmBlock`, and the
    backbone's ``final_norm`` (recording both its pre-norm input as
    ``oplm.backbone.residual_final`` and its normalized output), runs ``steps`` optimizer steps
    on the fixed ``batch``, and records at ``t = 0..steps``:

    * ``rms``: total output RMS ``||h_t||``;
    * ``delta_rms``: activation delta RMS ``||h_t - h_0||`` (``0.0`` at ``t=0``);
    * ``update_rms``: own-parameter update RMS ``||ΔW x_0||`` for parameterized modules
      (``nn.Linear``, ``nn.Embedding``, ``CanonConv``), ``NaN`` for composite containers.

    When ``train_cfg`` is supplied, optimizer hyperparameters — including
    ``mup_depth_lr_exponent``, ``mup_depth_reference_layers``, ``adamw_lr_mult``, ``optimizer``,
    and ``lr`` (unless explicitly overridden) — are preserved, with weight decay zeroed to
    isolate pure gradient-update scaling.

    Args:
        build_cfg_fn: Maps each swept width (or depth when ``scaling="depth"``) to an
            :class:`~oplm.model.OplmConfig`.
        widths: Hidden sizes to sweep (ignored when ``scaling="depth"``).
        batch: Fixed input batch (``input_ids``/``attention_mask``/``labels``).
        steps: Number of optimizer steps (``steps + 1`` forwards).
        optimizer: Optional override for ``"muon"`` or ``"adamw"``.
        seed: Re-seeded before each sweep point so initialization is comparable.
        lr: Optional override for the base learning rate.
        scaling: ``"width"`` (μP gate), ``"depth"`` (depth-μP gate), or ``"preset_ray"``.
        device: Torch device; defaults to CPU.
        train_cfg: Optional :class:`~oplm.config.TrainConfig` supplying production optimizer
            knobs (``mup_depth_lr_exponent``, ``adamw_lr_mult``, etc.).
        depths: Layer counts to sweep when ``scaling="depth"``.

    Returns:
        A tidy DataFrame with columns
        ``(width, depth, module, step, rms, delta_rms, update_rms)`` and ``df.attrs`` carrying
        ``scaling``, ``optimizer``, ``lr``, and ``mup_depth_lr_exponent``.
    """
    import pandas as pd

    if scaling not in ("width", "depth", "preset_ray"):
        raise ValueError(f"scaling must be 'width', 'depth', or 'preset_ray'; got {scaling!r}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1; got {steps}")

    sweep_values: list[int]
    if scaling == "depth":
        if not depths:
            raise ValueError("coord_check(..., scaling='depth') requires non-empty depths")
        sweep_values = [int(d) for d in depths]
    else:
        if not widths:
            raise ValueError("coord_check requires non-empty widths")
        sweep_values = [int(w) for w in widths]

    resolved_train_cfg = _resolve_coord_train_cfg(
        train_cfg, optimizer=optimizer, lr=lr, steps=steps
    )
    if resolved_train_cfg.optimizer not in ("muon", "adamw"):
        raise ValueError(
            f"optimizer must be 'muon' or 'adamw'; got {resolved_train_cfg.optimizer!r}"
        )

    run_device = torch.device(device) if device is not None else torch.device("cpu")
    batch_on_device = {k: v.to(run_device) for k, v in batch.items()}
    records: list[dict[str, object]] = []
    for axis_val in sweep_values:
        records.extend(
            _run_coord_point(
                build_cfg_fn(axis_val),
                resolved_train_cfg,
                batch_on_device,
                steps=steps,
                seed=seed,
                device=run_device,
            )
        )

    frame = pd.DataFrame.from_records(
        records,
        columns=["width", "depth", "module", "step", "rms", "delta_rms", "update_rms"],
    )
    frame.attrs["scaling"] = scaling
    frame.attrs["optimizer"] = resolved_train_cfg.optimizer
    frame.attrs["lr"] = resolved_train_cfg.lr
    frame.attrs["mup_depth_lr_exponent"] = resolved_train_cfg.mup_depth_lr_exponent
    return frame


def summarize_coord_check(
    df: pd.DataFrame,
    *,
    growth_flag: float = 2.0,
) -> CoordCheckSummary:
    """Evaluate the two-sided μP coordinate-check oracle on a :func:`coord_check` frame.

    At the final step ``t = steps >= 1``, compares the smallest and largest swept values
    (``width`` for ``width``/``preset_ray``, ``depth`` for ``depth``):

    * ``scaling="width"``: every module's ``delta_rms`` ratio and (for parameterized modules)
      ``update_rms`` ratio must be strictly positive and lie within
      ``[1 / growth_flag, growth_flag]``.
    * ``scaling="depth"`` / ``"preset_ray"``: per-block ``update_rms`` scales intentionally
      with ``(L_ref / L)^e``, so the oracle checks end-to-end feature-delta invariance
      (``delta_rms`` within ``[1 / growth_flag, growth_flag]`` and non-zero) on the embedding,
      block residual stream, ``residual_final``, ``final_norm``, and MLM head, while reporting
      all modules in ``rows``.
    """
    if growth_flag <= 1.0:
        raise ValueError(f"growth_flag must be > 1.0, got {growth_flag}")
    scaling = str(df.attrs.get("scaling", "width"))
    axis = "depth" if scaling == "depth" else "width"
    final_step = int(df["step"].max())
    if final_step < 1:
        raise ValueError("coord_check frame must contain at least one post-init step (step >= 1)")

    final = df[df["step"] == final_step].copy()
    final["module_type"] = final["module"].map(_collapse_layer_name)
    agg = final.groupby(["module_type", axis], as_index=False)[
        ["rms", "delta_rms", "update_rms"]
    ].mean()

    axis_vals = sorted(int(v) for v in agg[axis].unique())
    if len(axis_vals) < 2:
        raise ValueError(f"summarize_coord_check requires at least 2 distinct {axis} values")
    lo, hi = axis_vals[0], axis_vals[-1]

    lo_bound = 1.0 / growth_flag
    hi_bound = growth_flag
    rows: list[CoordCheckRow] = []
    failures: list[str] = []

    for module_type, group in agg.groupby("module_type"):
        name = str(module_type)
        by_axis = group.set_index(axis)
        rms_lo = float(by_axis.loc[lo, "rms"])
        rms_hi = float(by_axis.loc[hi, "rms"])
        rms_ratio = _safe_ratio(rms_lo, rms_hi)

        delta_lo = float(by_axis.loc[lo, "delta_rms"])
        delta_hi = float(by_axis.loc[hi, "delta_rms"])
        delta_ratio = _safe_ratio(delta_lo, delta_hi)

        upd_lo_raw = float(by_axis.loc[lo, "update_rms"])
        upd_hi_raw = float(by_axis.loc[hi, "update_rms"])
        if math.isnan(upd_lo_raw) or math.isnan(upd_hi_raw):
            update_lo: float | None = None
            update_hi: float | None = None
            update_ratio: float | None = None
        else:
            update_lo = upd_lo_raw
            update_hi = upd_hi_raw
            update_ratio = _safe_ratio(update_lo, update_hi)

        checked = scaling == "width" or name in _DEPTH_CHECKED_MODULES
        reasons: list[str] = []
        if checked:
            if delta_lo <= 0.0 or delta_hi <= 0.0:
                reasons.append(f"{name}: zero delta_rms ({delta_lo:.3g} -> {delta_hi:.3g})")
            elif not (lo_bound <= delta_ratio <= hi_bound):
                reasons.append(
                    f"{name}: delta_rms ratio {delta_ratio:.2f}× outside "
                    f"[{lo_bound:.2f}×, {hi_bound:.2f}×]"
                )
            if scaling == "width" and update_ratio is not None:
                assert update_lo is not None and update_hi is not None
                if update_lo <= 0.0 or update_hi <= 0.0:
                    reasons.append(f"{name}: zero update_rms ({update_lo:.3g} -> {update_hi:.3g})")
                elif not (lo_bound <= update_ratio <= hi_bound):
                    reasons.append(
                        f"{name}: update_rms ratio {update_ratio:.2f}× outside "
                        f"[{lo_bound:.2f}×, {hi_bound:.2f}×]"
                    )

        failures.extend(reasons)
        rows.append(
            CoordCheckRow(
                module=name,
                rms_lo=rms_lo,
                rms_hi=rms_hi,
                rms_ratio=rms_ratio,
                delta_lo=delta_lo,
                delta_hi=delta_hi,
                delta_ratio=delta_ratio,
                update_lo=update_lo,
                update_hi=update_hi,
                update_ratio=update_ratio,
                checked=checked,
                flagged=bool(reasons),
            )
        )

    def _sort_key(r: CoordCheckRow) -> tuple[bool, bool, float]:
        worst = _deviation_from_unity(r.delta_ratio)
        if scaling == "width" and r.update_ratio is not None:
            worst = max(worst, _deviation_from_unity(r.update_ratio))
        return (not r.flagged, not r.checked, -worst)

    rows.sort(key=_sort_key)
    return CoordCheckSummary(
        scaling=scaling,
        axis=axis,
        lo=lo,
        hi=hi,
        growth_flag=growth_flag,
        rows=rows,
        failures=failures,
        passed=not failures,
    )


# ----------------------------------------------------------------------------
# LR-sweep metric utilities
# ----------------------------------------------------------------------------


class SweepMetricsCallback(TrainerCallback):
    """Capture a sweep run's losses and write ``result.json`` at train end.

    ``trainer_state.json`` carries no loss, so the LR sweep relies on this
    callback. It EMA-smooths the train loss across ``on_log`` events, keeps the
    last value per ``eval/*`` key from ``on_eval_end``, and writes
    ``{final_train_loss, eval, lr, width, steps, global_batch, global_batch_unit,
    oplm_version}`` on ``on_train_end``.
    """

    def __init__(self, path: str | Path, *, ema_decay: float = 0.9) -> None:
        self.path = Path(path)
        self.ema_decay = ema_decay
        self._ema_loss: float | None = None
        self._eval: dict[str, float] = {}

    def on_log(self, trainer: Trainer, metrics: dict[str, float], step: int) -> None:
        loss = metrics.get("train/loss")
        if loss is None:
            return
        loss = float(loss)
        if self._ema_loss is None:
            self._ema_loss = loss
        else:
            self._ema_loss = self.ema_decay * self._ema_loss + (1.0 - self.ema_decay) * loss

    def on_eval_end(self, trainer: Trainer, metrics: dict[str, float], step: int) -> None:
        for key, value in metrics.items():
            if key.startswith("eval/"):
                self._eval[key] = float(value)

    def on_train_end(self, trainer: Trainer) -> None:
        # Record the global batch for provenance: μP transfers LR across width *at a
        # fixed batch*, so a sweep is only valid if every width shared one batch — this
        # makes that auditable. Sequences (batch_size × grad_accum × num_processes), or
        # tokens_per_step in token mode, where batch_size only sizes eval batches.
        global_batch = trainer._global_effective_batch_size()
        global_batch_unit = "tokens" if trainer._token_mode else "sequences"
        # Record the installed distribution version. Generated sweep scripts install oplm
        # unpinned, so this is what makes version drift across a multi-week sweep
        # detectable after the fact instead of invisible.
        try:
            oplm_version: str | None = version("oplm")
        except PackageNotFoundError:  # only from a bare (non-installed) checkout
            oplm_version = None
        payload = {
            "final_train_loss": self._ema_loss,
            "eval": dict(self._eval),
            "lr": trainer.cfg.train.lr,
            "width": trainer.cfg.model.hidden_size,
            "steps": getattr(trainer, "total_steps", trainer.cfg.train.max_steps),
            "global_batch": global_batch,
            "global_batch_unit": global_batch_unit,
            "oplm_version": oplm_version,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, indent=2))


# ----------------------------------------------------------------------------
# Training-stability diagnostics
# ----------------------------------------------------------------------------


def _rms(t: torch.Tensor) -> torch.Tensor:
    """Root-mean-square of a tensor as a detached 0-dim float tensor."""
    return t.detach().float().pow(2).mean().sqrt()


# Probe-batch caps: keep the diagnostic forward tiny so it cannot OOM even at the
# largest presets (its activations sit on top of the resident training memory).
# output_hidden_states uses the memory-efficient SDPA path, so one short sequence
# is plenty for the residual/logit RMS signal.
_PROBE_MAX_EXAMPLES = 1
_PROBE_MAX_TOKENS = 128


class StabilityDiagnosticsCallback(TrainerCallback):
    """Log training-stability signals for deep-model μP diagnosis — hook-free.

    On every training-loss log it emits the pre-clip global grad norm
    (``diag/grad_norm``, read from ``trainer._last_grad_norm``; absent when
    ``max_grad_norm <= 0``). This costs nothing and leaves the compiled training
    step untouched — the per-step tripwire for gradient spikes.

    Every ``probe_every`` training logs it additionally runs one eager diagnostic
    forward (``output_hidden_states``) on the *unwrapped* model over a small fixed
    probe batch and records, under the ``diag/`` prefix:

    * per-depth residual-stream RMS (``diag/residual_rms/{max,mean,argmax_layer,
      final_layer}``) — residual growth and the hidden-state index that drives it
      (index 0 is the post-embedding state; 1..L are block outputs);
    * output-logit RMS (``diag/logit_rms``).

    Distributed-safety (this used to hang DDP runs): the probe issues **no
    collectives**, runs **only on the main process** (weights are DDP-identical
    across ranks, so rank 0's shard is representative), uses the tested SDPA path
    (not the memory-heavy ``output_attentions`` manual path), and calls
    ``torch.cuda.synchronize()`` inside its guard so an async CUDA fault surfaces
    *there* — caught and the probe self-disabled — rather than corrupting the next
    NCCL collective and timing out the whole group. It also runs off the compiled
    training step (eager, unwrapped, ``no_grad``, ``eval`` restored afterward), so
    there are **no forward hooks** and ``torch.compile`` stays on for training.
    ``probe_every=0`` logs only the grad norm. Metrics emit through
    ``accelerator.log`` on the training-loss cadence (eval-only logs are skipped).
    """

    def __init__(self, *, probe_every: int = 25) -> None:
        if probe_every < 0:
            raise ValueError(f"probe_every must be >= 0, got {probe_every}")
        self.probe_every = probe_every
        self._probe_batch: dict[str, torch.Tensor] | None = None
        self._log_count = 0
        self._probe_disabled = False

    # -- lifecycle ----------------------------------------------------------

    def on_train_start(self, trainer: Trainer) -> None:
        # Probe on the main process only (see class docstring); other ranks skip
        # it entirely, so they never capture a batch or run the extra forward.
        if self.probe_every > 0 and trainer.accelerator.is_main_process:
            self._probe_batch = self._capture_probe_batch(trainer)

    def on_log(self, trainer: Trainer, metrics: dict[str, float], step: int) -> None:
        # Fire only on training-step logs, not eval-only emissions, so the diag
        # cadence tracks train logging.
        if "train/loss" not in metrics:
            return
        self._log_count += 1

        diag: dict[str, float] = {}
        grad_norm = getattr(trainer, "_last_grad_norm", None)
        if grad_norm is not None:
            diag["diag/grad_norm"] = float(grad_norm)

        if (
            self.probe_every > 0
            and not self._probe_disabled
            and self._log_count % self.probe_every == 0
        ):
            self._run_probe(trainer, diag)

        if diag:
            trainer.accelerator.log(diag | {"train/global_step": step}, step=step)

    # -- probe --------------------------------------------------------------

    @staticmethod
    def _capture_probe_batch(trainer: Trainer) -> dict[str, torch.Tensor] | None:
        """Grab one small fixed batch (a fresh iterator; the train iterator is untouched)."""
        try:
            batch = next(iter(trainer.dataloader))
        except (StopIteration, TypeError, KeyError):
            logger.warning("stability probe: could not capture a batch; disabling it")
            return None
        device = trainer.accelerator.device
        probe = {
            key: batch[key][:_PROBE_MAX_EXAMPLES, :_PROBE_MAX_TOKENS].to(device)
            for key in ("input_ids", "attention_mask")
            if key in batch
        }
        return probe or None

    def _run_probe(self, trainer: Trainer, diag: dict[str, float]) -> None:
        """Eager, main-process-only diagnostic forward; fill residual + logit RMS."""
        # Main process only: the extra forward has no collectives, so other ranks
        # must NOT run it (that is what previously hung DDP — an async CUDA fault
        # in the probe corrupted a rank's context and timed out the next collective).
        if not trainer.accelerator.is_main_process:
            return
        if self._probe_batch is None or "input_ids" not in self._probe_batch:
            return
        # Preserve the live compile(DDP) wrapper on this main-process-only path.
        model = trainer.accelerator.unwrap_model(trainer.model, keep_torch_compile=False)
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                outputs = model(
                    input_ids=self._probe_batch["input_ids"],
                    attention_mask=self._probe_batch.get("attention_mask"),
                    output_hidden_states=True,
                )
            # Force any async CUDA fault to surface here, inside the guard, rather
            # than at the next collective (where it would hang the whole group).
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._emit_residual(diag, getattr(outputs, "hidden_states", None))
            logits = getattr(outputs, "logits", None)
            if isinstance(logits, torch.Tensor):
                diag["diag/logit_rms"] = float(_rms(logits))
        except Exception as exc:  # noqa: BLE001 - diagnostics must never kill training
            logger.warning("stability probe failed; disabling it: %s", exc)
            self._probe_disabled = True
        finally:
            if was_training:
                model.train()

    @staticmethod
    def _emit_residual(diag: dict[str, float], hidden_states: object) -> None:
        """Reduce the (L+1)-tuple of residual states to max/mean/argmax/final RMS."""
        if not hidden_states:
            return
        values = torch.stack(
            [_rms(h) for h in hidden_states if isinstance(h, torch.Tensor)]  # ty: ignore[not-iterable]
        )
        if values.numel() == 0:
            return
        diag["diag/residual_rms/max"] = float(values.max())
        diag["diag/residual_rms/mean"] = float(values.mean())
        diag["diag/residual_rms/argmax_layer"] = float(int(values.argmax()))
        diag["diag/residual_rms/final_layer"] = float(values[-1])
