"""Evolutionary annealing TrainTask, DDP-safe anchor mixing, and distillation hooks."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch

from oplm.data.config import normalize_anchor_train, parse_anchor_train_configs
from oplm.data.sequence.loaders import build_train_dataloader
from oplm.evo.data import build_evo_dataloader
from oplm.evo.loss import compute_evo_bregman_loss
from oplm.training.contact_distill import DISTILL_AUX_SIDECAR_NAME
from oplm.training.task import (
    DistillMLMTask,
    MLMTask,
    StepResult,
    _maybe_varlen_cu_seqlens,
)

if TYPE_CHECKING:
    from accelerate import Accelerator
    from torch import nn
    from torch.utils.data import DataLoader

    from oplm.config import DistillConfig, EvoRunConfig, OplmConfig
    from oplm.data.sequence.dataset import Reshard

__all__ = ["EvoMixedDataLoader", "EvoTask"]


class _MixedDatasetProxy:
    """Dataset facade forwarding Trainer epoch/cursor hooks to the Evo and anchor streams."""

    def __init__(self, owner: EvoMixedDataLoader, evo_ds: Any, anchor_ds: Any) -> None:
        self._owner = owner
        self._evo_ds = evo_ds
        self._anchor_ds = anchor_ds

    @property
    def total_length(self) -> int:
        """Primary evolutionary pair epoch length for fractional-epoch reporting."""
        return int(getattr(self._evo_ds, "total_length", 0))

    def set_epoch(self, epoch: int) -> None:
        """Forward primary epoch to the Evo dataset (and anchor before anchor starts)."""
        evo_set = getattr(self._evo_ds, "set_epoch", None)
        if callable(evo_set):
            evo_set(epoch)
        if not self._owner._anchor_started:
            anchor_set = getattr(self._anchor_ds, "set_epoch", None)
            if callable(anchor_set):
                anchor_set(epoch)
            self._owner._anchor_epoch = epoch

    def clear_resume_skip(self) -> None:
        """Clear any armed resume skip on both underlying datasets."""
        for ds in (self._evo_ds, self._anchor_ds):
            clear = getattr(ds, "clear_resume_skip", None)
            if callable(clear):
                clear()

    def set_resume_skip(self, batches_in_epoch: int, per_rank_batch: int, num_workers: int) -> None:
        """Split a mixed-pull sequence cursor into exact per-stream resume skips."""
        evo_batches, anchor_batches = self._owner._split_mixed_pulls(batches_in_epoch)
        evo_skip = getattr(self._evo_ds, "set_resume_skip", None)
        if callable(evo_skip):
            evo_skip(evo_batches, per_rank_batch=per_rank_batch, num_workers=num_workers)
        if anchor_batches > 0:
            anchor_skip = getattr(self._anchor_ds, "set_resume_skip", None)
            if callable(anchor_skip):
                anchor_skip(anchor_batches, per_rank_batch=per_rank_batch, num_workers=num_workers)

    def set_reshards(self, reshards: Sequence[Reshard]) -> None:
        """Forward token-mode reshard events to the primary Evo dataset."""
        fn = getattr(self._evo_ds, "set_reshards", None)
        if callable(fn):
            fn(reshards)

    def set_resume_rows(self, rows_per_worker: Sequence[int]) -> None:
        """Forward token-mode per-worker row counts to the primary Evo dataset."""
        fn = getattr(self._evo_ds, "set_resume_rows", None)
        if callable(fn):
            fn(rows_per_worker)

    def set_resume_sources(self, sources: Sequence[Sequence[Sequence[int]] | None]) -> None:
        """Forward token-mode per-source positions to the primary Evo dataset."""
        fn = getattr(self._evo_ds, "set_resume_sources", None)
        if callable(fn):
            fn(sources)


class EvoMixedDataLoader:
    """DDP-safe batch scheduler mixing Layer 2 Evo pairs with ``t=None`` anchor batches.

    Guarantees that every optimizer step executes Evo on its synchronized final
    micro-batch (with ``find_unused_parameters=False``):

    - ``grad_accum == 1``: scheduled anchor steps yield one paired
      ``{"mode": "evo_plus_anchor", "evo_batch": ..., "anchor_batch": ...}`` dict.
    - ``grad_accum >= 2``: scheduled anchor steps emit ``n_anchors <= grad_accum - 1``
      ``"anchor"`` micro-batches first (under DDP ``no_sync``), followed by at least one
      ``"evo"`` micro-batch on the final synchronized pass.
    """

    def __init__(
        self,
        evo_dl: DataLoader[dict[str, Any]],
        anchor_dl: DataLoader[dict[str, Any]],
        *,
        anchor_fraction: float,
        grad_accum_fn: Callable[[], int],
    ) -> None:
        self._evo_dl = evo_dl
        self._anchor_dl = anchor_dl
        self._anchor_fraction = float(anchor_fraction)
        self._grad_accum_fn = grad_accum_fn
        self._credit = 0.0
        self._window_plan: tuple[str, ...] = ()
        self._window_idx = 0
        self._anchor_epoch = 0
        self._anchor_started = False
        self._anchor_iter: Iterator[dict[str, Any]] | None = None
        self._dataset_proxy = _MixedDatasetProxy(
            self,
            getattr(evo_dl, "dataset", None),
            getattr(anchor_dl, "dataset", None),
        )

    @property
    def dataset(self) -> _MixedDatasetProxy:
        """Return the dataset facade consumed by :class:`Trainer` and :class:`DeviceDataLoader`."""
        return self._dataset_proxy

    def _plan_window(self, grad_accum: int, credit: float) -> tuple[tuple[str, ...], float]:
        ga = max(1, int(grad_accum))
        if ga == 1:
            credit += self._anchor_fraction
            if credit + 1e-9 >= 1.0:
                return ("evo_plus_anchor",), max(0.0, credit - 1.0)
            return ("evo",), credit
        credit += ga * self._anchor_fraction
        n_anchors = min(ga - 1, int(math.floor(credit + 1e-9)))
        next_credit = max(0.0, min(credit - n_anchors, float(ga - 1)))
        plan = ("anchor",) * n_anchors + ("evo",) * (ga - n_anchors)
        return plan, next_credit

    def sync_step(self, global_step: int) -> None:
        """Align the deterministic anchor cadence to ``global_step`` on resume or branch."""
        credit = 0.0
        ga = max(1, int(self._grad_accum_fn()))
        for _ in range(max(0, int(global_step))):
            _, credit = self._plan_window(ga, credit)
        self._credit = credit
        self._window_plan = ()
        self._window_idx = 0

    def _split_mixed_pulls(self, total_pulls: int) -> tuple[int, int]:
        """Count ``(evo_batches, anchor_batches)`` consumed in ``total_pulls`` mixed pulls."""
        evo_pulls = 0
        anchor_pulls = 0
        pulls = 0
        credit = 0.0
        ga = max(1, int(self._grad_accum_fn()))
        while pulls < total_pulls:
            plan, credit = self._plan_window(ga, credit)
            for kind in plan:
                if pulls >= total_pulls:
                    break
                if kind == "evo":
                    evo_pulls += 1
                elif kind == "anchor":
                    anchor_pulls += 1
                else:
                    evo_pulls += 1
                    anchor_pulls += 1
                pulls += 1
        return evo_pulls, anchor_pulls

    def _next_anchor_batch(self) -> dict[str, Any]:
        if self._anchor_iter is None:
            self._anchor_started = True
            self._anchor_iter = iter(self._anchor_dl)
        try:
            return next(self._anchor_iter)
        except StopIteration:
            self._anchor_epoch += 1
            anchor_ds = getattr(self._anchor_dl, "dataset", None)
            clear_skip = getattr(anchor_ds, "clear_resume_skip", None)
            if callable(clear_skip):
                clear_skip()
            set_epoch = getattr(anchor_ds, "set_epoch", None)
            if callable(set_epoch):
                set_epoch(self._anchor_epoch)
            self._anchor_iter = iter(self._anchor_dl)
            try:
                return next(self._anchor_iter)
            except StopIteration as exc:
                raise RuntimeError(
                    "Anchor training stream produced no batches after epoch rollover "
                    "(check data.anchor_train size vs batch_size / batch_tokens / drop_last)."
                ) from exc

    def __iter__(self) -> Iterator[dict[str, Any]]:
        evo_iter = iter(self._evo_dl)
        while True:
            if self._window_idx >= len(self._window_plan):
                plan, self._credit = self._plan_window(self._grad_accum_fn(), self._credit)
                self._window_plan = plan
                self._window_idx = 0
            kind = self._window_plan[self._window_idx]
            if kind == "evo":
                try:
                    batch = next(evo_iter)
                except StopIteration:
                    return
                self._window_idx += 1
                yield batch
            elif kind == "anchor":
                anchor_batch = self._next_anchor_batch()
                self._window_idx += 1
                out = dict(anchor_batch)
                out["mode"] = "anchor"
                out["stream_position"] = None
                yield out
            else:  # "evo_plus_anchor"
                try:
                    evo_batch = next(evo_iter)
                except StopIteration:
                    return
                anchor_batch = self._next_anchor_batch()
                self._window_idx += 1
                anchor_clean = dict(anchor_batch)
                anchor_clean.pop("stream_position", None)
                yield {
                    "mode": "evo_plus_anchor",
                    "evo_batch": evo_batch,
                    "anchor_batch": anchor_clean,
                    "stream_position": evo_batch.get("stream_position"),
                }


class EvoTask:
    """:class:`~oplm.training.task.TrainTask` for continuous-time CTMC evolutionary annealing.

    Supports pure Evo (``anchor_mode="none"``), MLM-anchored Evo (``anchor_mode="mlm"``),
    and joint 1D+2D distillation-anchored Evo (``anchor_mode="distill"``) while keeping
    DDP ``find_unused_parameters=False`` invariant across both ``grad_accum == 1`` and
    ``grad_accum >= 2``.
    """

    def __init__(
        self,
        evo_cfg: EvoRunConfig,
        distill_cfg: DistillConfig | None = None,
    ) -> None:
        if evo_cfg.anchor_mode == "distill" and distill_cfg is None:
            raise ValueError("EvoTask with anchor_mode='distill' requires distill_cfg")
        self._evo = evo_cfg
        self._distill = distill_cfg
        self.evo_head_lr_mult = float(evo_cfg.evo_head_lr_mult)
        self._anchor_task: MLMTask | DistillMLMTask | None
        if evo_cfg.anchor_mode == "mlm":
            self._anchor_task = MLMTask()
        elif evo_cfg.anchor_mode == "distill":
            assert distill_cfg is not None
            self._anchor_task = DistillMLMTask(distill_cfg)
        else:
            self._anchor_task = None
        self._aux_ran_in_window = False
        self._grad_accum_fn: Callable[[], int] | None = None
        self._dataloader: Any = None

    def set_grad_accum_fn(self, fn: Callable[[], int]) -> None:
        """Bind a live gradient-accumulation reader (tracks ``train.batch_schedule`` ramps)."""
        self._grad_accum_fn = fn

    def build_model(self, cfg: OplmConfig, initialization_source: Path | None) -> nn.Module:
        """Build ``OplmForMaskedLM`` with ``evo_enabled=True``, loading weights if given."""
        from oplm.model import OplmForMaskedLM

        if not getattr(cfg.model, "evo_enabled", False):
            raise ValueError("EvoTask requires model.evo_enabled=true")
        gradient_checkpointing = getattr(cfg.model, "gradient_checkpointing", False)
        if initialization_source is None:
            model = OplmForMaskedLM(cfg.model)
        else:
            from oplm.training.initialization import load_initial_model

            model = load_initial_model(initialization_source, cfg.model)
            model.train()
        if gradient_checkpointing:
            model.gradient_checkpointing_enable()
        return model

    def build_dataloader(self, cfg: OplmConfig) -> DataLoader[Any]:
        """Build the Layer 2 Evo dataloader, or a mixed Evo + anchor loader when anchored."""
        evo_dl = build_evo_dataloader(cfg)
        if self._evo.anchor_mode == "none" or self._evo.anchor_fraction <= 0.0:
            self._dataloader = evo_dl
            return evo_dl

        if not parse_anchor_train_configs(cfg.data.anchor_train):
            raise ValueError("evo.anchor_fraction > 0 requires data.anchor_train to be configured")
        anchor_data_cfg = replace(cfg.data, train=normalize_anchor_train(cfg.data.anchor_train))
        anchor_distill_cfg = self._distill if self._evo.anchor_mode == "distill" else None
        anchor_cfg = replace(cfg, data=anchor_data_cfg, distill=anchor_distill_cfg)
        anchor_dl = cast("DataLoader[dict[str, Any]]", build_train_dataloader(anchor_cfg))
        grad_accum_fn = self._grad_accum_fn or (lambda: cfg.train.gradient_accumulation_steps)
        mixed = EvoMixedDataLoader(
            evo_dl,
            anchor_dl,
            anchor_fraction=self._evo.anchor_fraction,
            grad_accum_fn=grad_accum_fn,
        )
        self._dataloader = mixed
        return cast("DataLoader[Any]", mixed)

    def prepare_aux(
        self,
        model: nn.Module,
        accelerator: Accelerator,
        cfg: OplmConfig,
        total_steps: int,
    ) -> None:
        """Prepare optional 2D contact distillation head and apply optional warm-start weights."""
        self._aux_ran_in_window = False
        if not isinstance(self._anchor_task, DistillMLMTask):
            return
        self._anchor_task.prepare_aux(model, accelerator, cfg, total_steps)
        if self._evo.distill_aux_init_from is not None and self._anchor_task._aux is not None:
            src = Path(self._evo.distill_aux_init_from).expanduser().resolve()
            sidecar = src / DISTILL_AUX_SIDECAR_NAME if src.is_dir() else src
            if not sidecar.is_file():
                raise FileNotFoundError(f"evo.distill_aux_init_from file not found: {sidecar}")
            state: dict[str, Any] = torch.load(sidecar, map_location="cpu", weights_only=True)
            self._anchor_task._aux.load_head_state(state)

    def sync_aux_schedule(self, global_step: int, *, fresh_start: bool) -> None:
        """Align the auxiliary contact head and anchor mixer schedule to ``global_step``."""
        self._aux_ran_in_window = False
        if isinstance(self._anchor_task, DistillMLMTask):
            self._anchor_task.sync_aux_schedule(global_step, fresh_start=fresh_start)
        if isinstance(self._dataloader, EvoMixedDataLoader):
            self._dataloader.sync_step(global_step)

    def step_aux(self, accelerator: Accelerator, max_grad_norm: float, global_step: int) -> None:
        """Step ``AuxContactManager`` only on optimizer windows that ran a distill batch."""
        ran = self._aux_ran_in_window
        self._aux_ran_in_window = False
        if not ran:
            return
        if isinstance(self._anchor_task, DistillMLMTask):
            self._anchor_task.step_aux(accelerator, max_grad_norm, global_step)

    def aux_state_dict(self) -> dict[str, Any] | None:
        """Return auxiliary contact head/optimizer state for ``distill_aux.pt``, or ``None``."""
        if isinstance(self._anchor_task, DistillMLMTask):
            return self._anchor_task.aux_state_dict()
        return None

    def load_aux_state_dict(self, state: dict[str, Any], *, reset_hparams: bool = False) -> None:
        """Restore auxiliary contact head/optimizer state from ``distill_aux.pt``."""
        if isinstance(self._anchor_task, DistillMLMTask):
            self._anchor_task.load_aux_state_dict(state, reset_hparams=reset_hparams)

    def _step_evo(self, model: nn.Module, batch: Mapping[str, Any]) -> StepResult:
        forward_kwargs: dict[str, Any] = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "segment_ids": batch.get("segment_ids"),
            "evo_time": batch["evo_time"],
            "sub_budget": batch["sub_budget"],
            "has_sub_budget": batch["has_sub_budget"],
            "indel_budget": batch["indel_budget"],
            "has_indel_budget": batch["has_indel_budget"],
            "locked_mask": batch["locked_mask"],
            "return_evo_rates": True,
        }
        cu_seqlens = _maybe_varlen_cu_seqlens(model, batch)
        if cu_seqlens is not None:
            forward_kwargs["cu_seqlens"] = cu_seqlens

        outputs = model(**forward_kwargs)
        evo_rates = outputs["evo_rates"] if isinstance(outputs, Mapping) else outputs.evo_rates
        if evo_rates is None:
            raise RuntimeError("OplmForMaskedLM returned evo_rates=None during EvoTask step")
        breakdown = compute_evo_bregman_loss(evo_rates, batch)
        tokens = (
            int(batch["valid_tokens"])
            if "valid_tokens" in batch
            else int(batch["attention_mask"].sum().item())
        )
        samples = int(batch.get("num_sequences", len(batch["input_ids"])))
        metrics: dict[str, float] = {"evo/loss": float(breakdown.loss.detach().item())}
        for key, value in breakdown.metrics.items():
            metrics[f"evo/{key}"] = value
        return StepResult(loss=breakdown.loss, tokens=tokens, samples=samples, metrics=metrics)

    def _step_anchor(self, model: nn.Module, batch: Mapping[str, Any]) -> StepResult:
        if self._anchor_task is None:
            raise RuntimeError("EvoTask received an anchor batch while evo.anchor_mode == 'none'")
        res = self._anchor_task.step(model, batch)
        if isinstance(self._anchor_task, DistillMLMTask) and self._anchor_task.has_contact_distill:
            self._aux_ran_in_window = True
        metrics: dict[str, float] = {"anchor/loss": float(res.loss.detach().item())}
        for key, value in res.metrics.items():
            metrics[f"anchor/{key}"] = value
        return StepResult(loss=res.loss, tokens=res.tokens, samples=res.samples, metrics=metrics)

    def step(self, model: nn.Module, batch: Any) -> StepResult:
        """Run one micro-batch forward for Evo, Anchor, or paired ``evo_plus_anchor``."""
        mode = batch.get("mode") if isinstance(batch, Mapping) else None
        if mode == "evo_plus_anchor":
            evo_res = self._step_evo(model, batch["evo_batch"])
            anchor_res = self._step_anchor(model, batch["anchor_batch"])
            loss = evo_res.loss + self._evo.anchor_loss_weight * anchor_res.loss
            return StepResult(
                loss=loss,
                tokens=evo_res.tokens + anchor_res.tokens,
                samples=evo_res.samples + anchor_res.samples,
                metrics={**evo_res.metrics, **anchor_res.metrics},
            )
        if mode == "anchor" or (
            isinstance(batch, Mapping) and "evo_time" not in batch and "labels" in batch
        ):
            anchor_res = self._step_anchor(model, batch)
            loss = anchor_res.loss * self._evo.anchor_loss_weight
            return StepResult(
                loss=loss,
                tokens=anchor_res.tokens,
                samples=anchor_res.samples,
                metrics=anchor_res.metrics,
            )
        return self._step_evo(model, batch)

    def flops_per_token(self, cfg: OplmConfig) -> int | None:
        """Delegate FLOP estimation to the underlying backbone/head estimator."""
        from oplm.training.flops import estimate_flops_per_token

        return estimate_flops_per_token(cfg.model)
