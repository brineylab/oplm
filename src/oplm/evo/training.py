"""Evolutionary annealing TrainTask, DDP-safe anchor mixing, and distillation hooks."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, replace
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
    from oplm.training.optim import PowerScheduleState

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
        if (
            not self._owner._anchor_started
            and self._owner._anchor_batches_in_epoch == 0
            and not any(self._owner._anchor_worker_rows)
        ):
            anchor_set = getattr(self._anchor_ds, "set_epoch", None)
            if callable(anchor_set):
                anchor_set(epoch)
            self._owner._anchor_epoch = epoch

    def clear_resume_skip(self) -> None:
        """Clear Evo resume skip on primary epoch rollover (anchor owns its own lifecycle)."""
        clear = getattr(self._evo_ds, "clear_resume_skip", None)
        if callable(clear):
            clear()
        self._owner._evo_batches_in_epoch = 0
        self._owner._resumed_evo_batches = None

    def set_resume_skip(self, batches_in_epoch: int, per_rank_batch: int, num_workers: int) -> None:
        """Arm per-stream sequence-mode resume skips (exact when mixer state was restored)."""
        if self._owner._resumed_evo_batches is not None:
            evo_batches = self._owner._resumed_evo_batches
            anchor_batches = 0
        else:
            evo_batches, anchor_batches = self._owner._split_mixed_pulls(batches_in_epoch)
        self._owner._evo_batches_in_epoch = evo_batches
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
        self._evo_batches_in_epoch = 0
        self._resumed_evo_batches: int | None = None
        self._cadence_restored = False
        self._anchor_epoch = 0
        self._anchor_started = False
        self._anchor_batches_in_epoch = 0
        self._num_anchor_workers = max(int(getattr(anchor_dl, "num_workers", 0)), 1)
        self._anchor_worker_rows: list[int] = [0] * self._num_anchor_workers
        self._anchor_worker_sources: list[list[list[int]] | None] = [
            None
        ] * self._num_anchor_workers
        self._anchor_reshards: list[Reshard] = []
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

    @property
    def cadence_restored(self) -> bool:
        """Whether mixer cadence was already loaded directly from a checkpoint."""
        return self._cadence_restored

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
        """Align the deterministic anchor cadence to ``global_step`` on fallback resume."""
        credit = 0.0
        ga = max(1, int(self._grad_accum_fn()))
        for _ in range(max(0, int(global_step))):
            _, credit = self._plan_window(ga, credit)
        self._credit = credit
        self._window_plan = ()
        self._window_idx = 0

    def state_dict(
        self,
        accelerator: Accelerator | None = None,
        *,
        token_mode: bool = False,
        per_rank_batch: int = 0,
    ) -> dict[str, Any]:
        """Snapshot exact mixer cadence and per-rank Evo/anchor stream cursors."""
        local_rank: dict[str, Any] = {
            "anchor_epoch": int(self._anchor_epoch),
            "anchor_batches_in_epoch": int(self._anchor_batches_in_epoch),
            "anchor_worker_rows": [int(x) for x in self._anchor_worker_rows],
            "anchor_worker_sources": [
                [[int(p), int(off)] for p, off in src] if src is not None else None
                for src in self._anchor_worker_sources
            ],
        }
        world_size = int(accelerator.num_processes) if accelerator is not None else 1
        if accelerator is not None and world_size > 1:
            from accelerate.utils import gather_object

            ranks = gather_object([local_rank])
        else:
            ranks = [local_rank]
        return {
            "credit": float(self._credit),
            "window_plan": list(self._window_plan),
            "window_idx": int(self._window_idx),
            "evo_batches_in_epoch": int(self._evo_batches_in_epoch),
            "anchor_started": bool(self._anchor_started),
            "token_mode": bool(token_mode),
            "world_size": world_size,
            "num_workers": int(self._num_anchor_workers),
            "per_rank_batch": int(per_rank_batch),
            "anchor_reshards": [asdict(r) for r in self._anchor_reshards],
            "ranks": ranks,
        }

    def restore_cadence(self, state: Mapping[str, Any]) -> None:
        """Restore exact ``_credit`` and window phase without altering stream cursors."""
        self._credit = float(state.get("credit", 0.0))
        plan = tuple(str(x) for x in state.get("window_plan", ()))
        idx = int(state.get("window_idx", 0))
        if idx >= len(plan):
            self._window_plan = ()
            self._window_idx = 0
        else:
            self._window_plan = plan
            self._window_idx = idx
        self._cadence_restored = True

    def restore_cursor(
        self,
        state: Mapping[str, Any],
        *,
        rank: int,
        world_size: int,
        num_workers: int,
        per_rank_batch: int,
        token_mode: bool,
        restore_evo: bool = True,
        restore_anchor: bool = True,
    ) -> None:
        """Restore Evo batch count and arm the anchor stream at its saved position."""
        if restore_evo:
            self._resumed_evo_batches = int(state.get("evo_batches_in_epoch", 0))
        if not restore_anchor:
            return
        raw_ranks = state.get("ranks")
        if not isinstance(raw_ranks, list) or not raw_ranks:
            return
        ranks: list[dict[str, Any]] = [cast("dict[str, Any]", dict(r)) for r in raw_ranks]
        self._anchor_started = bool(state.get("anchor_started", False))
        self._anchor_iter = None
        anchor_ds = getattr(self._anchor_dl, "dataset", None)
        if anchor_ds is None:
            return

        if token_mode:
            from oplm.data import Reshard

            saved_reshards = [Reshard(**r) for r in state.get("anchor_reshards", [])]
            old_ws = int(state.get("world_size", world_size))
            old_nw = int(state.get("num_workers", num_workers))
            saved_token_mode = bool(state.get("token_mode", token_mode))
            if not saved_token_mode:
                old_prb = int(state.get("per_rank_batch", 0))
                mapped_ranks: list[dict[str, Any]] = []
                for r in ranks:
                    batches = int(r.get("anchor_batches_in_epoch", 0))
                    rows = [
                        len(range(w, batches, max(old_nw, 1))) * old_prb
                        for w in range(max(old_nw, 1))
                    ]
                    mapped_ranks.append(
                        {
                            "anchor_epoch": int(r.get("anchor_epoch", 0)),
                            "anchor_batches_in_epoch": batches,
                            "anchor_worker_rows": rows,
                            "anchor_worker_sources": [None] * len(rows),
                        }
                    )
                ranks = mapped_ranks

            if (old_ws, old_nw) == (world_size, num_workers):
                r_state = ranks[rank]
                self._anchor_epoch = int(r_state.get("anchor_epoch", 0))
                self._anchor_batches_in_epoch = int(r_state.get("anchor_batches_in_epoch", 0))
                self._anchor_worker_rows = [int(x) for x in r_state["anchor_worker_rows"]]
                self._anchor_worker_sources = list(
                    r_state.get("anchor_worker_sources", [None] * num_workers)
                )
                min_epoch = min(int(r.get("anchor_epoch", 0)) for r in ranks)
                self._anchor_reshards = [r for r in saved_reshards if max(r.epochs) >= min_epoch]
                set_epoch = getattr(anchor_ds, "set_epoch", None)
                if callable(set_epoch):
                    set_epoch(self._anchor_epoch)
                set_reshards = getattr(anchor_ds, "set_reshards", None)
                if callable(set_reshards):
                    set_reshards(self._anchor_reshards)
                set_rows = getattr(anchor_ds, "set_resume_rows", None)
                if callable(set_rows):
                    set_rows(self._anchor_worker_rows)
                if any(src is not None for src in self._anchor_worker_sources):
                    set_sources = getattr(anchor_ds, "set_resume_sources", None)
                    if callable(set_sources):
                        set_sources(self._anchor_worker_sources)
            else:
                flat_sources: list[list[list[int]] | None] | None = None
                if any(
                    src is not None for r in ranks for src in r.get("anchor_worker_sources", ())
                ):
                    flat_sources = [
                        src
                        for r in ranks
                        for src in r.get("anchor_worker_sources", [None] * old_nw)
                    ]
                saved_reshards.append(
                    Reshard(
                        stride=old_ws * old_nw,
                        epochs=[
                            int(r.get("anchor_epoch", 0)) for r in ranks for _ in range(old_nw)
                        ],
                        rows=[int(x) for r in ranks for x in r["anchor_worker_rows"]],
                        sources=flat_sources,
                    )
                )
                self._anchor_epoch = min(int(r.get("anchor_epoch", 0)) for r in ranks)
                self._anchor_batches_in_epoch = 0
                self._anchor_worker_rows = [0] * num_workers
                self._anchor_worker_sources = [None] * num_workers
                self._anchor_reshards = saved_reshards
                set_epoch = getattr(anchor_ds, "set_epoch", None)
                if callable(set_epoch):
                    set_epoch(self._anchor_epoch)
                set_reshards = getattr(anchor_ds, "set_reshards", None)
                if callable(set_reshards):
                    set_reshards(self._anchor_reshards)
            return

        r_state = ranks[min(rank, len(ranks) - 1)]
        self._anchor_epoch = int(r_state.get("anchor_epoch", 0))
        self._anchor_batches_in_epoch = int(r_state.get("anchor_batches_in_epoch", 0))
        set_epoch = getattr(anchor_ds, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(self._anchor_epoch)
        if self._anchor_batches_in_epoch > 0:
            set_skip = getattr(anchor_ds, "set_resume_skip", None)
            if callable(set_skip):
                set_skip(
                    self._anchor_batches_in_epoch,
                    per_rank_batch=per_rank_batch,
                    num_workers=num_workers,
                )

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

    def _record_anchor_position(self, batch: Mapping[str, Any]) -> None:
        self._anchor_batches_in_epoch += 1
        pos = batch.get("stream_position")
        if pos is None:
            return
        worker_id, rows_emitted, tag = pos
        worker = int(worker_id)
        if 0 <= worker < len(self._anchor_worker_rows):
            self._anchor_worker_rows[worker] = int(tag[0] if tag else rows_emitted)
            self._anchor_worker_sources[worker] = (
                [[int(pass_), int(offset)] for pass_, offset in tag[1]] if tag else None
            )

    def _next_anchor_batch(self) -> dict[str, Any]:
        if self._anchor_iter is None:
            self._anchor_started = True
            self._anchor_iter = iter(self._anchor_dl)
        try:
            batch = next(self._anchor_iter)
        except StopIteration:
            self._anchor_epoch += 1
            self._anchor_batches_in_epoch = 0
            self._anchor_worker_rows = [0] * self._num_anchor_workers
            self._anchor_worker_sources = [None] * self._num_anchor_workers
            anchor_ds = getattr(self._anchor_dl, "dataset", None)
            clear_skip = getattr(anchor_ds, "clear_resume_skip", None)
            if callable(clear_skip):
                clear_skip()
            set_epoch = getattr(anchor_ds, "set_epoch", None)
            if callable(set_epoch):
                set_epoch(self._anchor_epoch)
            self._anchor_iter = iter(self._anchor_dl)
            try:
                batch = next(self._anchor_iter)
            except StopIteration as exc:
                raise RuntimeError(
                    "Anchor training stream produced no batches after epoch rollover "
                    "(check data.anchor_train size vs batch_size / batch_tokens / drop_last)."
                ) from exc
        self._record_anchor_position(batch)
        return batch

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
                self._evo_batches_in_epoch += 1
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
                self._evo_batches_in_epoch += 1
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
        *,
        power_state: PowerScheduleState | None = None,
    ) -> None:
        """Prepare optional 2D contact distillation head and apply optional warm-start weights."""
        self._aux_ran_in_window = False
        if not isinstance(self._anchor_task, DistillMLMTask):
            return
        self._anchor_task.prepare_aux(
            model,
            accelerator,
            cfg,
            total_steps,
            power_state=power_state,
        )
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
        if (
            isinstance(self._dataloader, EvoMixedDataLoader)
            and not self._dataloader.cadence_restored
        ):
            self._dataloader.sync_step(global_step)

    def checkpoint_state(
        self,
        accelerator: Accelerator | None = None,
        *,
        token_mode: bool = False,
        per_rank_batch: int = 0,
    ) -> dict[str, Any] | None:
        """Return JSON-serializable mixer & anchor-stream state for ``trainer_state.json``."""
        if isinstance(self._dataloader, EvoMixedDataLoader):
            return self._dataloader.state_dict(
                accelerator,
                token_mode=token_mode,
                per_rank_batch=per_rank_batch,
            )
        return None

    def restore_checkpoint_cadence(self, state: Mapping[str, Any] | None) -> None:
        """Restore exact mixer ``_credit`` and window phase from ``trainer_state.json``."""
        if isinstance(state, Mapping) and isinstance(self._dataloader, EvoMixedDataLoader):
            self._dataloader.restore_cadence(state)

    def restore_checkpoint_cursor(
        self,
        state: Mapping[str, Any] | None,
        *,
        rank: int,
        world_size: int,
        num_workers: int,
        per_rank_batch: int,
        token_mode: bool,
        restore_evo: bool = True,
        restore_anchor: bool = True,
    ) -> None:
        """Restore Evo batch count and anchor stream cursor from ``trainer_state.json``."""
        if isinstance(state, Mapping) and isinstance(self._dataloader, EvoMixedDataLoader):
            self._dataloader.restore_cursor(
                state,
                rank=rank,
                world_size=world_size,
                num_workers=num_workers,
                per_rank_batch=per_rank_batch,
                token_mode=token_mode,
                restore_evo=restore_evo,
                restore_anchor=restore_anchor,
            )

    def step_aux(
        self,
        accelerator: Accelerator,
        max_grad_norm: float,
        global_step: int,
        *,
        advance_lr: bool = True,
    ) -> None:
        """Step ``AuxContactManager`` only on optimizer windows that ran a distill batch."""
        ran = self._aux_ran_in_window
        self._aux_ran_in_window = False
        if not ran:
            return
        if isinstance(self._anchor_task, DistillMLMTask):
            if self._anchor_task._aux is not None:
                self._anchor_task._aux.apply_lr_for_step(global_step)
            self._anchor_task.step_aux(
                accelerator, max_grad_norm, global_step, advance_lr=advance_lr
            )

    def step_aux_schedule(self, global_step: int) -> None:
        """Advance the auxiliary contact head's LR after post-step token counters update."""
        if isinstance(self._anchor_task, DistillMLMTask):
            self._anchor_task.step_aux_schedule(global_step)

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
        metrics: dict[str, float] = {
            f"evo/{key}": value for key, value in breakdown.metrics.items()
        }
        if "evo/loss" not in metrics:
            metrics["evo/loss"] = float(breakdown.loss.detach().item())
        return StepResult(loss=breakdown.loss, tokens=tokens, samples=samples, metrics=metrics)

    def _step_anchor(self, model: nn.Module, batch: Mapping[str, Any]) -> StepResult:
        if self._anchor_task is None:
            raise RuntimeError("EvoTask received an anchor batch while evo.anchor_mode == 'none'")
        res = self._anchor_task.step(model, batch)
        if isinstance(self._anchor_task, DistillMLMTask) and self._anchor_task.has_contact_distill:
            self._aux_ran_in_window = True
        metrics: dict[str, float] = {f"anchor/{key}": value for key, value in res.metrics.items()}
        if "anchor/loss" not in metrics:
            metrics["anchor/loss"] = float(res.loss.detach().item())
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
