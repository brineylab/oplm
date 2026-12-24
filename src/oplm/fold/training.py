"""FoldTask: the structure head's model, dataloader and step for the Trainer (spec §6.4).

The Trainer keeps acceleration, optimization, accumulation, EMA, checkpointing, resume and
eval cadence; this module supplies the three objective-specific pieces. ``build_model`` builds
the head from the ``fold:`` block (shape fields inferred from the loaded LM), attaches the frozen
LM on the process device (bf16 on CUDA) and enables block-level checkpointing; ``build_dataloader``
makes one :class:`StructureDataset` per ``data.train`` entry (every entry of a fold run is a
structure shard directory) mixed through :class:`InterleavedDataset`, seeded with the run seed so
the Trainer's ``set_epoch``/resume-skip forwarding restores the exact example stream; ``step``
runs the model's training branch and returns a :class:`StepResult`.
"""

from __future__ import annotations

import inspect
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.utils.data import DataLoader

import oplm.fold.eval  # noqa: F401  (registers the fold_monomer eval type)
from oplm.data.config import parse_train_configs
from oplm.data.sequence.dataset import InterleavedDataset
from oplm.fold.configuration_fold import FoldConfig
from oplm.fold.data.collate import FoldBatch, collate_rows
from oplm.fold.data.dataset import StructureDataset
from oplm.fold.lm_shim import lm_state_count
from oplm.fold.losses import LossWeights
from oplm.fold.modeling_fold import (
    FoldTrainOutput,
    OplmForFolding,
    TrainSettings,
    draw_num_loops,
    load_frozen_lm,
)
from oplm.training.initialization import resolve_initialization_source
from oplm.training.task import StepResult

if TYPE_CHECKING:
    from pathlib import Path

    from torch import nn

    from oplm.config import FoldRunConfig, OplmConfig

__all__ = [
    "FoldTask",
    "build_fold_config",
    "load_initial_head",
    "require_fold",
]

_LM_RUN_FIELDS = ("lm_name_or_path", "lm_revision", "lm_max_chain_length")
_STAGE_MUTABLE_FIELDS = (
    "attention_backend",
    "trimul_backend",
    "trimul_chunk_size",
    "inference_chunk_size",
    "pair_dropout",
    "trunk_dropout",
    "lm_input_mask_fraction",
    "recurrence_poisson_mean",
    "recurrence_min_loops",
    "recurrence_max_loops",
    "recurrence_grad_loops",
    "inference_num_loops",
    "inference_num_steps",
    "inference_sigma_max",
    "inference_sigma_min",
    "inference_rho",
    "inference_sigma_cap",
    "gamma_0",
    "gamma_min",
    "noise_scale",
    "step_scale",
    "inference_num_samples",
    "train_noise_log_mean",
    "train_noise_log_std",
)
_MASK32 = 0xFFFF_FFFF


def _loop_seed(seed: int, micro_step: int) -> int:
    """Rank-identical per-micro-step seed for ``draw_num_loops``."""
    mixed = ((seed * 0x9E37_79B1) ^ (micro_step * 0x85EB_CA77)) & _MASK32
    return (mixed + 0x1656_67B1) & _MASK32


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Peel DDP (``.module``) and ``torch.compile`` (``._orig_mod``) wrappers."""
    raw = model
    while True:
        inner = getattr(raw, "module", None)
        if inner is None:
            inner = getattr(raw, "_orig_mod", None)
        if inner is None or inner is raw:
            return raw
        raw = inner


def require_fold(cfg: OplmConfig) -> FoldRunConfig:
    """Return ``cfg.fold`` or raise a ``ValueError`` naming the missing block."""
    if cfg.fold is None:
        raise ValueError(
            "this is not a fold run: the config has no `fold:` block "
            "(docs/FOLD.md, *Losses and training*)"
        )
    return cfg.fold


def build_fold_config(run: FoldRunConfig, *, lm: nn.Module | None = None) -> FoldConfig:
    """``FoldConfig`` from the run block: ``run.model`` overrides, LM fields, inferred LM shape.

    Raises:
        ValueError: ``run.model`` names a key ``FoldConfig`` does not accept, or one of the
            LM fields that come from the run block itself.
    """
    overrides = dict(run.model or {})
    allowed = {
        name
        for name, p in inspect.signature(FoldConfig.__init__).parameters.items()
        if name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    }
    unknown = sorted(set(overrides) - allowed)
    if unknown:
        raise ValueError(f"unknown FoldConfig key(s) in fold.model: {unknown}")
    clash = sorted(set(overrides) & set(_LM_RUN_FIELDS))
    if clash:
        raise ValueError(
            f"fold.model may not set {clash}; "
            "use fold.lm / fold.lm_revision / fold.lm_max_chain_length"
        )
    if lm is not None:
        overrides.setdefault("lm_hidden_size", int(lm.config.hidden_size))  # ty: ignore[unresolved-attribute, invalid-argument-type]  # nn.Module attrs
        overrides.setdefault("lm_num_hidden_states", lm_state_count(lm))
    return FoldConfig(
        **overrides,
        lm_name_or_path=run.lm,
        lm_revision=run.lm_revision,
        lm_max_chain_length=run.lm_max_chain_length,
    )


def load_initial_head(source: Path | str, target: FoldConfig) -> OplmForFolding:
    """Load every head tensor from a saved ``hf/`` or ``hf_ema/`` export (``train.init_from``).

    The saved architecture must equal ``target`` field for field, except the LM identity fields
    (``lm_name_or_path``, ``lm_revision``, ``lm_max_chain_length``) and stage-mutable training/
    runtime hyperparameters (:data:`_STAGE_MUTABLE_FIELDS`), which the new stage owns and which
    are applied before constructing the model so submodule attributes (e.g. dropout, chunk size)
    reflect the new stage.

    Raises:
        ValueError: An architecture field differs, or tensors are missing or unexpected.
    """
    path = resolve_initialization_source(str(source))
    saved = FoldConfig.from_pretrained(path, local_files_only=True)
    mutable = set(_LM_RUN_FIELDS) | set(_STAGE_MUTABLE_FIELDS)
    architecture = [
        name
        for name, p in inspect.signature(FoldConfig.__init__).parameters.items()
        if p.kind == p.KEYWORD_ONLY and name not in mutable
    ]
    differences = [
        f"{k} (saved={getattr(saved, k)!r}, run={getattr(target, k)!r})"
        for k in architecture
        if getattr(saved, k) != getattr(target, k)
    ]
    if differences:
        raise ValueError(
            "init_from head does not match the run's fold.model: " + "; ".join(differences)
        )
    # Apply stage-mutable fields before construction so submodules (e.g. dropout, trimul chunking)
    # initialize with the new stage's settings.
    for name in _STAGE_MUTABLE_FIELDS:
        setattr(saved, name, getattr(target, name))
    # ``from_pretrained`` would auto-load the LM named by the saved config; the run attaches its
    # own, so clear the name (an unset name attaches nothing) and write the run's identity below.
    saved.lm_name_or_path = None
    model, info = OplmForFolding.from_pretrained(
        path, config=saved, local_files_only=True, output_loading_info=True
    )
    problems = {
        k: info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys") if info.get(k)
    }
    if problems:
        raise ValueError(f"incomplete head initialization from {path}: {problems}")
    for name in _LM_RUN_FIELDS:
        setattr(model.config, name, getattr(target, name))
    return model


class FoldTask:
    """The structure head's :class:`~oplm.training.task.TrainTask`.

    See docs/training.md, "Training tasks".
    """

    def __init__(self) -> None:
        self.settings = TrainSettings()
        self.last_batch_ids: list[str] = []
        self._seed = 0
        self._accum = 1
        self._micro_step = 0

    def sync_aux_schedule(self, global_step: int, *, fresh_start: bool = False) -> None:
        """Align the micro-step loop counter with ``global_step`` on fresh start or resume.

        ``fresh_start`` is accepted for :class:`~oplm.training.task.TrainTask` compatibility:
        ``Trainer`` passes ``fresh_start=True`` whenever no distillation-aux sidecar was restored
        (always true for ``FoldTask``), while a genuine fresh start passes ``global_step=0``.
        """
        _ = fresh_start
        self._micro_step = global_step * self._accum

    def build_model(self, cfg: OplmConfig, initialization_source: Path | None) -> nn.Module:
        """Build the head, attach the frozen LM on the process device, enable checkpointing."""
        from accelerate import PartialState

        run = require_fold(cfg)
        device = PartialState().device
        assert device is not None  # PartialState always resolves one
        dtype = torch.bfloat16 if device.type == "cuda" else None
        if run.lm is None:
            raise NotImplementedError(
                "fold.lm=None (LM-free training) is not yet wired in FoldTask.build_model"
            )
        lm = load_frozen_lm(run.lm, revision=run.lm_revision, device=device, dtype=dtype)
        fold_cfg = build_fold_config(run, lm=lm)
        model = (
            OplmForFolding(fold_cfg)
            if initialization_source is None
            else load_initial_head(initialization_source, fold_cfg)
        )
        model.attach_lm(lm, name_or_path=run.lm, revision=run.lm_revision)
        model.train()
        model.set_freeze_trunk(run.freeze_trunk)
        model.gradient_checkpointing_enable()
        self.settings = TrainSettings(
            diffusion_samples=run.diffusion_samples,
            diffusion_microbatch=run.diffusion_microbatch,
            confidence_rollout_steps=run.confidence_rollout_steps,
            weights=LossWeights(
                diffusion_mse=run.loss_diffusion_mse,
                smooth_lddt=run.loss_smooth_lddt,
                distogram=run.loss_distogram,
                confidence=run.loss_confidence,
                pae=run.loss_pae,
            ),
            min_distillation_plddt=run.min_distillation_plddt,
            freeze_trunk=run.freeze_trunk,
        )
        self._seed = cfg.train.seed
        self._accum = cfg.train.gradient_accumulation_steps
        self._micro_step = 0
        # Decorrelate the in-model draws (sigma, noise, augmentation, dropout, LM masking) across
        # ranks; loop counts use a separate rank-identical CPU generator seeded by (_seed,
        # _micro_step) in ``step`` so DDP ranks stay lock-stepped in trunk work. This comes after
        # construction so every rank initialises the head identically (DDP's parameter broadcast
        # stays a no-op); a resume restores each rank's RNG from its own sidecar afterwards. Seeds
        # CUDA too; the data stream has its own explicit epoch_seed generators.
        torch.manual_seed(cfg.train.seed + PartialState().process_index)
        return model

    def build_dataloader(self, cfg: OplmConfig) -> DataLoader[Any]:
        """One ``StructureDataset`` per ``data.train`` entry, mixed by fraction, run-seeded."""
        run = require_fold(cfg)
        entries = parse_train_configs(cfg.data.train)
        if not entries:
            raise ValueError("cfg.data.train resolved to no datasets; nothing to train on")
        sources = [
            StructureDataset(
                entry.path,
                crop_size=run.crop_size,
                contiguous_prob=run.contiguous_prob,
                max_chain_length=run.lm_max_chain_length,
                seed=cfg.train.seed,
                shuffle_shards=cfg.data.shuffle_shards,
                shuffle_rows=cfg.data.shuffle_rows,
                drop_remainder=cfg.data.drop_last,
            )
            for entry in entries
        ]
        dataset: Any = (
            InterleavedDataset(
                sources,
                [e.fraction for e in entries],
                seed=cfg.train.seed,
                reshuffle_on_refill=cfg.data.reshuffle_on_refill,
                drop_remainder=cfg.data.drop_last,
            )
            if len(sources) > 1
            else sources[0]
        )
        atom_pad_multiple = int(
            (run.model or {}).get("atom_pad_multiple", FoldConfig().atom_pad_multiple)
        )
        collate = partial(
            collate_rows,
            crop_size=run.crop_size,
            atoms_per_token_budget=run.atoms_per_token_budget,
            atom_pad_multiple=atom_pad_multiple,
        )
        from oplm.training.straggler import enable_worker_gc

        num_workers = cfg.data.num_workers
        return DataLoader(
            dataset,
            batch_size=cfg.train.batch_size,
            drop_last=cfg.data.drop_last,
            collate_fn=collate,
            num_workers=num_workers,
            pin_memory=cfg.data.pin_memory,
            prefetch_factor=cfg.data.prefetch_factor if num_workers > 0 else None,
            worker_init_fn=enable_worker_gc if num_workers > 0 else None,
        )

    def step(self, model: nn.Module, batch: Any) -> StepResult:
        """Run the training branch on one ``FoldBatch`` and return its loss and counts."""
        assert isinstance(batch, FoldBatch), type(batch)
        raw = _unwrap_model(model)
        num_loops: int | None = None
        if raw.training:
            fold_cfg = cast("FoldConfig", raw.config)
            gen = torch.Generator().manual_seed(_loop_seed(self._seed, self._micro_step))
            num_loops = draw_num_loops(
                fold_cfg.recurrence_poisson_mean,
                fold_cfg.recurrence_min_loops,
                fold_cfg.recurrence_max_loops,
                generator=gen,
            )
            self._micro_step += 1
        out = model(batch.features, targets=batch.targets, train=self.settings, num_loops=num_loops)
        assert isinstance(out, FoldTrainOutput)
        self.last_batch_ids = list(batch.ids)
        return StepResult(loss=out.loss, tokens=out.tokens, samples=out.chains, metrics=out.metrics)

    def flops_per_token(self, cfg: OplmConfig) -> int | None:
        """No honest estimate: cost depends on crop, loops and samples."""
        return None
