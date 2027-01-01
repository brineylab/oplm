"""FoldTask through the real Trainer on CPU: config building, gradients, overfit, resume, EMA."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from oplm.config import FoldRunConfig
from oplm.fold.configuration_fold import FoldConfig
from oplm.fold.data.complex import ChainInfo, MolecularComplex, complex_to_row, rows_to_table
from oplm.fold.data.vocab import RNA_RES_TYPES, UNK_RES_TYPE, MolType, encode_atom_name
from oplm.fold.modeling_fold import OplmForFolding
from oplm.fold.training import FoldTask, build_fold_config, load_initial_head, require_fold
from oplm.training.task import StepResult
from tests.fold.helpers import TINY_FOLD_MODEL, tiny_fold_run_cfg, tiny_lm
from tests.training.conftest import FullRecordingCallback, configure_accelerator_device

if TYPE_CHECKING:
    from pathlib import Path

    from oplm.fold.data.collate import FoldBatch


@pytest.fixture(scope="module")
def lm_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("lm") / "tiny"
    tiny_lm().save_pretrained(path)
    return path


class _Recording(FoldTask):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[list[str]] = []

    def step(self, model, batch) -> StepResult:
        result = super().step(model, batch)
        self.ids.append(list(batch.ids))
        return result


class _FixedBatchTask(FoldTask):
    """Trains on one repeated batch and scores it under a fixed seed, so progress is measurable."""

    def __init__(self) -> None:
        super().__init__()
        self.fixed: FoldBatch | None = None

    def step(self, model, batch) -> StepResult:
        return super().step(model, self.fixed)

    def score(self, model, seeds: tuple[int, ...] = tuple(range(123, 131))) -> float:
        """Mean train-mode loss of the fixed batch over fixed seeds (noise, masks, loops repeat)."""
        model.train()
        rng_state = torch.random.get_rng_state()
        saved_step = self._micro_step
        try:
            losses: list[float] = []
            with torch.no_grad():
                for idx, s in enumerate(seeds):
                    self._micro_step = idx
                    torch.manual_seed(s)
                    losses.append(float(super().step(model, self.fixed).loss))
            return sum(losses) / len(losses)
        finally:
            self._micro_step = saved_step
            torch.random.set_rng_state(rng_state)


def test_build_fold_config_infers_lm_shape_and_rejects_bad_keys() -> None:
    run = FoldRunConfig(lm="x", model=dict(TINY_FOLD_MODEL))
    cfg = build_fold_config(run, lm=tiny_lm())
    assert isinstance(cfg, FoldConfig)
    assert cfg.lm_hidden_size == 32 and cfg.lm_num_hidden_states == 3 and cfg.pair_width == 32
    assert cfg.lm_name_or_path == "x" and cfg.lm_max_chain_length == 1024
    with pytest.raises(ValueError, match="unknown FoldConfig key"):
        build_fold_config(FoldRunConfig(model={"pair_widht": 32}), lm=tiny_lm())
    with pytest.raises(ValueError, match="lm_name_or_path"):
        build_fold_config(FoldRunConfig(model={"lm_name_or_path": "y"}), lm=tiny_lm())
    explicit = build_fold_config(FoldRunConfig(model={"lm_hidden_size": 16}))
    assert explicit.lm_hidden_size == 16


def test_require_fold_names_the_missing_block(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path
) -> None:
    cfg = tiny_fold_run_cfg(tmp_path, fixture_dataset, lm_dir)
    assert require_fold(cfg) is cfg.fold
    cfg.fold = None
    with pytest.raises(ValueError, match="fold:"):
        require_fold(cfg)


def test_step_returns_accounting_and_gradients_stay_in_the_head(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from accelerate import PartialState

    configure_accelerator_device("cpu", monkeypatch)
    # build_model places the LM on PartialState().device. The Trainer creates its Accelerator
    # (which honours ACCELERATE_USE_CPU) first; without one, a fresh PartialState would pick a
    # visible GPU and put the LM there while the head stays on the CPU.
    PartialState(cpu=True)
    cfg = tiny_fold_run_cfg(tmp_path, fixture_dataset, lm_dir)
    task = FoldTask()
    model = task.build_model(cfg, None)
    assert model.training and model.lm is not None and not model.lm.training
    assert next(model.lm.parameters()).device.type == "cpu"
    assert model.folding_trunk.gradient_checkpointing
    loader = task.build_dataloader(cfg)
    batch = next(iter(loader))
    result = task.step(model, batch)
    assert isinstance(result, StepResult) and result.samples == 2
    assert result.tokens == int(batch.features.token_mask.sum())
    assert {"diffusion_mse", "distogram", "confidence", "loops"} <= set(result.metrics)
    assert task.last_batch_ids == batch.ids and task.flops_per_token(cfg) is None
    result.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(p.grad is None for p in model.lm.parameters())


def test_dataloader_mixes_sources_with_the_run_seed(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path
) -> None:
    from oplm.data.sequence.dataset import InterleavedDataset
    from oplm.fold.data.dataset import StructureDataset

    cfg = tiny_fold_run_cfg(tmp_path, fixture_dataset, lm_dir, seed=11)
    cfg.data.train = {
        "a": {"path": str(fixture_dataset), "fraction": 0.5},
        "b": str(fixture_dataset),
    }
    cfg.fold.model["atom_pad_multiple"] = 64
    loader = FoldTask().build_dataloader(cfg)
    dataset = loader.dataset
    assert isinstance(dataset, InterleavedDataset)
    sources = dataset._datasets
    assert all(
        isinstance(s, StructureDataset) and s._seed == 11 and s._atom_pad_multiple == 64
        for s in sources
    )
    assert len(dataset) == sum(len(s) for s in sources)


@pytest.mark.slow
def test_trainer_overfits_one_chain(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)
    cfg = tiny_fold_run_cfg(
        tmp_path / "run", fixture_dataset, lm_dir, max_steps=80, batch_size=1, lr=2e-3
    )
    cfg.data.train = str(fixture_dataset)
    cfg.train.scheduler, cfg.train.stable_steps = "wsd_linear", 80  # constant lr: no decay
    task = _FixedBatchTask()
    task.fixed = next(iter(task.build_dataloader(cfg)))
    callback = FullRecordingCallback()
    trainer = Trainer(cfg, task=task, callbacks=[callback])
    before = task.score(trainer.model)
    trainer.train()
    after = task.score(trainer.model)
    losses = [m["train/loss"] for _, m in callback.train_logs]
    assert len(losses) == 80 and all(torch.isfinite(torch.tensor(losses)).tolist())
    assert after < 0.9 * before, (before, after)
    assert "train/distogram" in callback.train_logs[0][1]


@pytest.mark.slow
def test_resume_restores_step_cursor_and_ema(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)
    full = _Recording()
    Trainer(
        tiny_fold_run_cfg(tmp_path / "full", fixture_dataset, lm_dir, max_steps=6, ema_decay=0.5),
        task=full,
    ).train()
    first = _Recording()
    Trainer(
        tiny_fold_run_cfg(
            tmp_path / "split", fixture_dataset, lm_dir, max_steps=3, save_every=3, ema_decay=0.5
        ),
        task=first,
    ).train()
    ckpt = tmp_path / "split" / "checkpoint-3"
    state = json.loads((ckpt / "trainer_state.json").read_text())
    assert state["ema"]["n_averaged"] == 3 and (ckpt / "hf_ema" / "config.json").is_file()
    assert '"model_type": "oplm_fold"' in (ckpt / "hf" / "config.json").read_text()
    second = _Recording()
    resumed = Trainer(
        tiny_fold_run_cfg(
            tmp_path / "split",
            fixture_dataset,
            lm_dir,
            max_steps=6,
            save_every=3,
            ema_decay=0.5,
            resume_from=str(ckpt),
        ),
        task=second,
    )
    assert resumed.global_step == 3 and int(resumed._ema.n_averaged) == 3
    resumed.train()
    assert first.ids + second.ids == full.ids
    assert int(resumed._ema.n_averaged) == 6


def test_init_from_loads_a_head_and_checks_its_architecture(tmp_path: Path) -> None:
    source = OplmForFolding(
        build_fold_config(FoldRunConfig(model=dict(TINY_FOLD_MODEL)), lm=tiny_lm())
    )
    source.save_pretrained(tmp_path / "hf")
    target = build_fold_config(FoldRunConfig(lm="other", model=dict(TINY_FOLD_MODEL)), lm=tiny_lm())
    loaded = load_initial_head(tmp_path / "hf", target)
    assert loaded.config.lm_name_or_path == "other"
    for k, v in source.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), k
    wider = build_fold_config(
        FoldRunConfig(model={**TINY_FOLD_MODEL, "pair_width": 64}), lm=tiny_lm()
    )
    with pytest.raises(ValueError, match="pair_width"):
        load_initial_head(tmp_path / "hf", wider)


def test_trainer_auto_selects_fold_task_when_cfg_fold_set(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)
    cfg = tiny_fold_run_cfg(tmp_path / "run", fixture_dataset, lm_dir, max_steps=1, save_every=1)
    trainer = Trainer(cfg)
    assert isinstance(trainer.task, FoldTask)
    trainer.train()
    assert (tmp_path / "run" / "checkpoint-1" / "hf" / "config.json").is_file()


def test_load_config_decouples_fold_adamw_from_muon_defaults_and_validates_compat(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path
) -> None:
    from oplm.config import load_config, validate_fold_compat

    yaml_path = tmp_path / "fold.yaml"
    yaml_path.write_text(
        f"fold:\n  lm: {lm_dir}\n"
        "train:\n  optimizer: adamw\n  lr: 1.0e-3\n"
        f"data:\n  train: {fixture_dataset}\n"
    )
    cfg = load_config(["--config", str(yaml_path)])
    assert cfg.train.adamw_lr_mult == 1.0
    assert cfg.train.weight_decay_to_init == 0.0
    assert cfg.train.embedding_weight_decay == 0.0

    # Explicit overrides are preserved.
    overridden = load_config(
        [
            "--config",
            str(yaml_path),
            "train.adamw_lr_mult=0.5",
            "train.weight_decay_to_init=0.05",
            "train.embedding_weight_decay=0.02",
        ]
    )
    assert overridden.train.adamw_lr_mult == 0.5
    assert overridden.train.weight_decay_to_init == 0.05
    assert overridden.train.embedding_weight_decay == 0.02

    # Muon is allowed on fold runs; token mode still fails fast in load_config and compat check.
    muon_cfg = load_config(["--config", str(yaml_path), "train.optimizer=muon"])
    assert muon_cfg.train.optimizer == "muon"
    bad = tiny_fold_run_cfg(tmp_path / "bad", fixture_dataset, lm_dir)
    bad.train.optimizer = "muon"
    validate_fold_compat(bad)
    bad.train.optimizer = "sgd"
    with pytest.raises(ValueError, match="optimizer"):
        validate_fold_compat(bad)
    bad.train.optimizer = "adamw"
    bad.train.batch_tokens = 1024
    with pytest.raises(ValueError, match="batch_tokens"):
        validate_fold_compat(bad)


def test_build_dataloader_wires_drop_last_and_reshuffle_on_refill(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path
) -> None:
    from oplm.data.sequence.dataset import InterleavedDataset
    from oplm.fold.data.dataset import StructureDataset

    # Single source: 6 eligible rows with batch_size=4 + drop_last=True -> 1 batch of 4.
    cfg = tiny_fold_run_cfg(tmp_path / "single", fixture_dataset, lm_dir, batch_size=4)
    cfg.data.drop_last = True
    loader = FoldTask().build_dataloader(cfg)
    assert loader.drop_last is True
    assert isinstance(loader.dataset, StructureDataset)
    assert loader.dataset._drop_remainder is True
    assert [len(b.ids) for b in loader] == [4]

    # Multi-source: wires drop_remainder and reshuffle_on_refill onto InterleavedDataset & sources.
    cfg_multi = tiny_fold_run_cfg(tmp_path / "multi", fixture_dataset, lm_dir, batch_size=4)
    cfg_multi.data.drop_last = True
    cfg_multi.data.reshuffle_on_refill = True
    cfg_multi.data.train = {
        "a": {"path": str(fixture_dataset), "fraction": 0.5},
        "b": str(fixture_dataset),
    }
    loader_multi = FoldTask().build_dataloader(cfg_multi)
    assert loader_multi.drop_last is True
    assert isinstance(loader_multi.dataset, InterleavedDataset)
    assert loader_multi.dataset._drop_remainder is True
    assert loader_multi.dataset._reshuffle_on_refill is True
    assert all(s._drop_remainder is True for s in loader_multi.dataset._datasets)


def test_step_draws_rank_identical_loops_and_resumes_across_accumulation(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from accelerate import PartialState

    configure_accelerator_device("cpu", monkeypatch)
    PartialState(cpu=True)

    cfg = tiny_fold_run_cfg(tmp_path / "sync", fixture_dataset, lm_dir, seed=7, batch_size=1)
    cfg.train.gradient_accumulation_steps = 2
    assert cfg.fold is not None and cfg.fold.model is not None
    cfg.fold.model = {
        **cfg.fold.model,
        "recurrence_poisson_mean": 3.0,
        "recurrence_min_loops": 1,
        "recurrence_max_loops": 6,
    }
    task0 = FoldTask()
    model0 = task0.build_model(cfg, None)
    task1 = FoldTask()
    model1 = task1.build_model(cfg, None)
    batch = next(iter(task0.build_dataloader(cfg)))

    loops0: list[float] = []
    loops1: list[float] = []
    sigmas0: list[float] = []
    sigmas1: list[float] = []
    with torch.no_grad():
        for i in range(16):
            torch.manual_seed(100 + i)
            r0 = task0.step(model0, batch)
            torch.manual_seed(999 + i)
            r1 = task1.step(model1, batch)
            loops0.append(r0.metrics["loops"])
            loops1.append(r1.metrics["loops"])
            sigmas0.append(r0.metrics["sigma_mean"])
            sigmas1.append(r1.metrics["sigma_mean"])

    assert loops0 == loops1
    assert len(set(loops0)) > 1
    assert sigmas0 != sigmas1

    # Resume at global_step=3 with gradient_accumulation_steps=2 -> micro_step=6, even when
    # fresh_start=True (Trainer passes fresh_start=True on fold resumes because FoldTask has no
    # distillation aux sidecar).
    for fresh_flag in (False, True):
        task1.sync_aux_schedule(global_step=3, fresh_start=fresh_flag)
        resumed_loops: list[float] = []
        with torch.no_grad():
            for i in range(6):
                torch.manual_seed(500 + i)
                resumed_loops.append(task1.step(model1, batch).metrics["loops"])
        assert resumed_loops == loops0[6:12]

    # Genuine fresh start passes global_step=0 -> resets micro_step to 0.
    task1.sync_aux_schedule(global_step=0, fresh_start=True)
    fresh_loops: list[float] = []
    with torch.no_grad():
        for i in range(4):
            torch.manual_seed(700 + i)
            fresh_loops.append(task1.step(model1, batch).metrics["loops"])
    assert fresh_loops == loops0[:4]


def test_trainer_resume_preserves_loop_draws_across_gradient_accumulation(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real Trainer checkpoint+resume preserves rank-synced loop draws with accum > 1."""
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)

    class _LoopRecordingTask(FoldTask):
        def __init__(self) -> None:
            super().__init__()
            self.loops: list[float] = []

        def step(self, model, batch) -> StepResult:
            res = super().step(model, batch)
            self.loops.append(res.metrics["loops"])
            return res

    def make_cfg(out_dir: Path, *, max_steps: int, resume_from: str | None = None):
        cfg = tiny_fold_run_cfg(
            out_dir,
            fixture_dataset,
            lm_dir,
            max_steps=max_steps,
            batch_size=1,
            save_every=2,
            seed=7,
            resume_from=resume_from,
        )
        cfg.train.gradient_accumulation_steps = 2
        assert cfg.fold is not None and cfg.fold.model is not None
        cfg.fold.diffusion_samples = 1
        cfg.fold.confidence_rollout_steps = 1
        cfg.fold.model = {
            **cfg.fold.model,
            "recurrence_poisson_mean": 3.0,
            "recurrence_min_loops": 1,
            "recurrence_max_loops": 6,
        }
        return cfg

    full_task = _LoopRecordingTask()
    Trainer(make_cfg(tmp_path / "full", max_steps=3), task=full_task).train()
    assert len(full_task.loops) == 6

    first_task = _LoopRecordingTask()
    Trainer(make_cfg(tmp_path / "split", max_steps=2), task=first_task).train()
    assert len(first_task.loops) == 4

    second_task = _LoopRecordingTask()
    Trainer(
        make_cfg(
            tmp_path / "split",
            max_steps=3,
            resume_from=str(tmp_path / "split" / "checkpoint-2"),
        ),
        task=second_task,
    ).train()
    assert len(second_task.loops) == 2
    assert first_task.loops + second_task.loops == full_task.loops


def test_init_from_permits_stage_mutable_overrides_and_rejects_arch_changes(tmp_path: Path) -> None:
    source = OplmForFolding(
        build_fold_config(FoldRunConfig(model=dict(TINY_FOLD_MODEL)), lm=tiny_lm())
    )
    source.save_pretrained(tmp_path / "hf")
    target = build_fold_config(
        FoldRunConfig(
            model={
                **TINY_FOLD_MODEL,
                "pair_dropout": 0.1,
                "trunk_dropout": 0.15,
                "recurrence_max_loops": 8,
                "inference_num_steps": 50,
                "trimul_backend": "reference",
                "trimul_chunk_size": 32,
                "inference_chunk_size": 16,
                "inference_sigma_max": 200.0,
                "inference_sigma_min": 1e-3,
                "inference_rho": 5.0,
                "inference_sigma_cap": 300.0,
                "gamma_0": 0.5,
                "gamma_min": 2.0,
                "noise_scale": 1.01,
                "step_scale": 1.2,
                "lm_input_mask_fraction": 0.05,
            }
        ),
        lm=tiny_lm(),
    )
    loaded = load_initial_head(tmp_path / "hf", target)
    assert loaded.config.pair_dropout == 0.1
    assert loaded.config.trunk_dropout == 0.15
    assert loaded.folding_trunk.layers[0].dropout.p == 0.15
    assert loaded.config.recurrence_max_loops == 8
    assert loaded.config.inference_num_steps == 50
    assert loaded.config.trimul_backend == "reference"
    assert loaded.config.trimul_chunk_size == 32
    assert loaded.folding_trunk.layers[0].tri_mul_out.chunk_size == 32
    assert loaded.config.inference_chunk_size == 16
    assert loaded.folding_trunk.layers[0].pair_transition.row_chunk_size == 16
    assert loaded.config.gamma_0 == 0.5 and loaded.config.step_scale == 1.2
    assert loaded.config.lm_input_mask_fraction == 0.05
    for k, v in source.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), k

    deeper = build_fold_config(
        FoldRunConfig(model={**TINY_FOLD_MODEL, "trunk_blocks": 3}), lm=tiny_lm()
    )
    with pytest.raises(ValueError, match="trunk_blocks"):
        load_initial_head(tmp_path / "hf", deeper)


def test_freeze_trunk_trains_only_confidence_head_and_skips_diffusion_training(
    tmp_path: Path,
    fixture_dataset: Path,
    fixture_eval_valid: Path,
    lm_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from oplm.fold.eval.tasks import FoldMonomerTask
    from oplm.training.trainer import Trainer

    with pytest.raises(ValueError, match="loss_confidence"):
        FoldRunConfig(freeze_trunk=True, loss_confidence=0.0)
    with pytest.raises(ValueError, match="freeze_trunk"):
        FoldRunConfig(freeze_trunk="yes")  # type: ignore[arg-type]

    configure_accelerator_device("cpu", monkeypatch)
    cfg = tiny_fold_run_cfg(
        tmp_path / "freeze", fixture_dataset, lm_dir, max_steps=2, batch_size=1, lr=1e-2
    )
    assert cfg.fold is not None
    cfg.fold.freeze_trunk = True
    cfg.fold.loss_confidence = 1.0
    cfg.fold.diffusion_samples = 4
    cfg.fold.confidence_rollout_steps = 2
    cfg.data.eval = {
        "valid": {
            "path": str(fixture_eval_valid),
            "type": "fold_monomer",
            "every": {"steps": 1, "at_start": False},
        }
    }

    eval_modes: list[tuple[bool, bool]] = []

    def fake_evaluate(self: FoldMonomerTask, m: torch.nn.Module, acc: object) -> dict[str, float]:
        assert isinstance(m, OplmForFolding)
        eval_modes.append((m.folding_trunk.training, m.confidence_head.training))
        return {"tm_score": 0.5, "targets": 1.0, "failed": 0.0}

    monkeypatch.setattr(FoldMonomerTask, "evaluate", fake_evaluate)

    callback = FullRecordingCallback()
    trainer = Trainer(cfg, callbacks=[callback])
    model = trainer._unwrapped_model
    assert isinstance(model, OplmForFolding)

    for name, p in model.named_parameters():
        assert p.requires_grad is name.startswith("confidence_head."), name

    # model.train() must keep frozen trunk/structure modules in eval mode.
    model.train()
    assert model.confidence_head.training is True
    assert model.folding_trunk.training is False
    assert model.lm_encoder.training is False
    assert model.structure_head.training is False
    assert model.parcae.training is False

    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    denoise_grad_flags: list[bool] = []
    orig_denoise = model.structure_head.denoise

    def spy_denoise(*args, **kwargs):
        denoise_grad_flags.append(torch.is_grad_enabled())
        return orig_denoise(*args, **kwargs)

    monkeypatch.setattr(model.structure_head, "denoise", spy_denoise)
    trainer.train()

    # In-loop eval ran twice (both modules in eval) and restored only confidence_head to train.
    assert eval_modes == [(False, False), (False, False)]
    assert model.confidence_head.training is True
    assert model.folding_trunk.training is False
    assert model.structure_head.training is False

    # Only confidence_head weights update; all other head params stay bit-identical.
    changed_conf = False
    for name, p in model.named_parameters():
        if name.startswith("confidence_head."):
            if not torch.equal(before[name], p.detach()):
                changed_conf = True
        else:
            assert torch.equal(before[name], p.detach()), name
    assert changed_conf

    # Denoiser runs only for no-grad confidence rollouts (2 steps * 2 rollout steps), never w/ grad.
    assert len(denoise_grad_flags) == 4
    assert not any(denoise_grad_flags)
    assert [m["train/diffusion_mse"] for _, m in callback.train_logs] == [0.0, 0.0]


def test_load_initial_head_additive_stage2_and_strict_mismatch(tmp_path: Path) -> None:
    """Stage-1 -> Stage-2 allows edr/confidence False->True and rejects all other mismatches."""
    from safetensors.torch import load_file, save_file

    stage1_dir = tmp_path / "stage1"
    stage1_cfg = build_fold_config(
        FoldRunConfig(model={**TINY_FOLD_MODEL, "edr_enabled": False, "confidence_enabled": False}),
        lm=tiny_lm(),
    )
    source = OplmForFolding(stage1_cfg)
    source.save_pretrained(stage1_dir)
    assert source.structure_head.edr_proj is None and source.confidence_head is None

    stage2_cfg = build_fold_config(
        FoldRunConfig(
            model={
                **TINY_FOLD_MODEL,
                "edr_enabled": True,
                "edr_eval_passes": 3,
                "edr_train_max_passes": 6,
                "edr_sigma_threshold": 12.0,
                "recurrence_distribution": "uniform",
                "confidence_enabled": True,
            }
        ),
        lm=tiny_lm(),
    )
    loaded = load_initial_head(stage1_dir, stage2_cfg)
    assert loaded.config.edr_enabled is True and loaded.config.confidence_enabled is True
    assert loaded.config.edr_eval_passes == 3
    assert loaded.config.recurrence_distribution == "uniform"
    assert loaded.structure_head.edr_proj is not None
    assert loaded.structure_head.edr_norm is not None
    assert torch.equal(
        loaded.structure_head.edr_proj.weight,
        torch.zeros_like(loaded.structure_head.edr_proj.weight),
    )
    assert torch.equal(
        loaded.structure_head.edr_norm.weight,
        torch.ones_like(loaded.structure_head.edr_norm.weight),
    )
    assert loaded.confidence_head is not None
    assert torch.equal(
        loaded.confidence_head.plddt_weight,
        torch.zeros_like(loaded.confidence_head.plddt_weight),
    )
    for k, v in source.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), k

    # Architecture mismatch still raises ValueError.
    diff_trimul = build_fold_config(
        FoldRunConfig(
            model={
                **TINY_FOLD_MODEL,
                "edr_enabled": True,
                "confidence_enabled": True,
                "trimul_hidden_width": 16,
            }
        ),
        lm=tiny_lm(),
    )
    with pytest.raises(ValueError, match="trimul_hidden_width"):
        load_initial_head(stage1_dir, diff_trimul)

    # Disabling previously enabled features (True -> False) is rejected.
    stage2_dir = tmp_path / "stage2"
    loaded.save_pretrained(stage2_dir)
    with pytest.raises(ValueError, match="edr_enabled"):
        load_initial_head(stage2_dir, stage1_cfg)

    # False -> True confidence allows Stage-2 confidence-only overrides (e.g. pairformer, blocks=2).
    stage2_pf_cfg = build_fold_config(
        FoldRunConfig(
            model={
                **TINY_FOLD_MODEL,
                "edr_enabled": True,
                "confidence_enabled": True,
                "confidence_block_type": "pairformer",
                "confidence_blocks": 2,
            }
        ),
        lm=tiny_lm(),
    )
    loaded_pf = load_initial_head(stage1_dir, stage2_pf_cfg)
    assert loaded_pf.config.confidence_block_type == "pairformer"
    assert loaded_pf.confidence_head is not None
    assert loaded_pf.confidence_head.is_pairformer is True
    assert len(loaded_pf.confidence_head.folding_trunk.layers) == 2
    for k, v in source.state_dict().items():
        assert torch.equal(v, loaded_pf.state_dict()[k]), k

    # True -> True confidence still rejects changing confidence_blocks.
    stage2_more_conf_cfg = build_fold_config(
        FoldRunConfig(
            model={
                **TINY_FOLD_MODEL,
                "edr_enabled": True,
                "confidence_enabled": True,
                "confidence_blocks": 2,
            }
        ),
        lm=tiny_lm(),
    )
    with pytest.raises(ValueError, match="confidence_blocks"):
        load_initial_head(stage2_dir, stage2_more_conf_cfg)

    # Unexpected key is rejected.
    extra_dir = tmp_path / "extra"
    stage2_tensors = load_file(str(stage2_dir / "model.safetensors"))
    extra_dir.mkdir()
    (extra_dir / "config.json").write_text((stage2_dir / "config.json").read_text())
    save_file(
        {**stage2_tensors, "bogus.weight": torch.zeros(1)},
        str(extra_dir / "model.safetensors"),
    )
    with pytest.raises(ValueError, match="unexpected_keys"):
        load_initial_head(extra_dir, stage2_cfg)

    # Missing non-allowed key is rejected even when additive transitions are active.
    missing_dir = tmp_path / "missing"
    stage1_tensors = load_file(str(stage1_dir / "model.safetensors"))
    missing_dir.mkdir()
    (missing_dir / "config.json").write_text((stage1_dir / "config.json").read_text())
    save_file(
        {k: v for k, v in stage1_tensors.items() if k != "distogram_head.weight"},
        str(missing_dir / "model.safetensors"),
    )
    with pytest.raises(ValueError, match="distogram_head.weight"):
        load_initial_head(missing_dir, stage2_cfg)

    # Shape mismatch is rejected with ValueError before loading.
    bad_shape_dir = tmp_path / "bad_shape"
    bad_shape_dir.mkdir()
    (bad_shape_dir / "config.json").write_text((stage1_dir / "config.json").read_text())
    save_file(
        {**stage1_tensors, "distogram_head.weight": torch.zeros(2, 2)},
        str(bad_shape_dir / "model.safetensors"),
    )
    with pytest.raises(ValueError, match="shape"):
        load_initial_head(bad_shape_dir, stage2_cfg)


def test_build_fold_config_no_lm_validation() -> None:
    """fold.lm=None sets use_lm=False and rejects conflicting explicit use_lm flags."""
    cfg_no_lm = build_fold_config(FoldRunConfig(lm=None, model=dict(TINY_FOLD_MODEL)))
    assert cfg_no_lm.use_lm is False and cfg_no_lm.lm_name_or_path is None
    cfg_no_lm_false = build_fold_config(
        FoldRunConfig(lm=None, model={**TINY_FOLD_MODEL, "use_lm": False})
    )
    assert cfg_no_lm_false.use_lm is False
    with pytest.raises(ValueError, match="use_lm"):
        build_fold_config(FoldRunConfig(lm=None, model={**TINY_FOLD_MODEL, "use_lm": True}))
    with pytest.raises(ValueError, match="use_lm"):
        build_fold_config(FoldRunConfig(lm=None, model={**TINY_FOLD_MODEL, "use_lm": "true"}))
    with pytest.raises(ValueError, match="use_lm"):
        build_fold_config(FoldRunConfig(lm="x", model={**TINY_FOLD_MODEL, "use_lm": False}))


def test_build_model_no_lm_and_stage1_confidence_freeze(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run.lm=None skips LM loading; loss_confidence=0.0 freezes confidence_head for DDP."""
    from accelerate import PartialState

    configure_accelerator_device("cpu", monkeypatch)
    PartialState(cpu=True)

    cfg = tiny_fold_run_cfg(tmp_path / "nolm", fixture_dataset, lm_dir, batch_size=1)
    assert cfg.fold is not None
    cfg.fold.lm = None
    cfg.fold.loss_confidence = 0.0
    cfg.fold.crop_size = 10
    cfg.fold.atom_bucket_multiple = 64

    task = FoldTask()
    model = task.build_model(cfg, None)
    assert isinstance(model, OplmForFolding)
    assert model.config.use_lm is False
    assert model.lm is None and model.language_model is None and model.lm_encoder is None
    assert model.confidence_head is not None
    assert all(not p.requires_grad for p in model.confidence_head.parameters())
    assert model.confidence_head.training is False

    # Default pad_tokens_to_multiple=None after CPU build_model stays at 1 (no forced 128 pad).
    loader = task.build_dataloader(cfg)
    batch = next(iter(loader))
    assert batch.features.token_mask.shape[1] == 10
    assert batch.features.atom_mask.shape[1] % 64 == 0
    assert batch.features.atom_mask.shape[1] < 10 * 24

    res = task.step(model, batch)
    assert torch.isfinite(res.loss)
    res.loss.backward()
    assert all(p.grad is None for p in model.confidence_head.parameters())
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )


def test_build_dataloader_explicit_pad_tokens_to_multiple(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path
) -> None:
    """Explicit pad_tokens_to_multiple and atom_bucket_multiple flow into collate_rows."""
    cfg = tiny_fold_run_cfg(tmp_path / "bucket", fixture_dataset, lm_dir, batch_size=1)
    assert cfg.fold is not None
    cfg.fold.crop_size = 10
    cfg.fold.atom_bucket_multiple = 64

    cfg.fold.pad_tokens_to_multiple = 16
    batch = next(iter(FoldTask().build_dataloader(cfg)))
    assert batch.features.token_mask.shape[1] == 16
    assert batch.features.atom_mask.shape[1] % 64 == 0


def test_init_from_permits_moe_bias_overrides_and_rejects_moe_shape_changes(
    tmp_path: Path,
) -> None:
    base_model = {
        **TINY_FOLD_MODEL,
        "trunk_block_type": "pairformer",
        "pair_ffn_type": "moe",
        "single_ffn_type": "moe",
        "diffusion_ffn_type": "moe",
        "moe_num_routed": 4,
        "moe_top_k": 2,
    }
    source = OplmForFolding(build_fold_config(FoldRunConfig(model=base_model), lm=tiny_lm()))
    source.save_pretrained(tmp_path / "hf")

    target = build_fold_config(
        FoldRunConfig(
            model={
                **base_model,
                "moe_diversity_floor": 2.5,
                "moe_bias_lr_global": 5e-3,
                "moe_bias_lr_group": 2e-4,
                "moe_bias_leak": 0.95,
                "moe_bias_clip": 0.1,
            }
        ),
        lm=tiny_lm(),
    )
    loaded = load_initial_head(tmp_path / "hf", target)
    assert loaded.config.moe_diversity_floor == 2.5
    assert loaded.config.moe_bias_lr_global == 5e-3
    assert loaded.config.moe_bias_lr_group == 2e-4
    assert loaded.config.moe_bias_leak == 0.95
    assert loaded.config.moe_bias_clip == 0.1
    assert loaded.folding_trunk.layers[0].pair_transition.mlp.bias_lr_global == 5e-3
    assert loaded.folding_trunk.layers[0].pair_transition.mlp.diversity_floor == 2.5
    for k, v in source.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), k

    changed_routed = build_fold_config(
        FoldRunConfig(model={**base_model, "moe_num_routed": 6}), lm=tiny_lm()
    )
    with pytest.raises(ValueError, match="moe_num_routed"):
        load_initial_head(tmp_path / "hf", changed_routed)


def test_fold_run_config_interaction_validation() -> None:
    cfg = FoldRunConfig(
        loss_interaction_site=0.5,
        loss_interaction_contact=0.25,
        interaction_none_prob=0.4,
        interaction_single_site_prob=0.3,
        interaction_random_site_prob=0.2,
        interaction_contact_prob=0.1,
    )
    assert cfg.loss_interaction_site == 0.5
    assert cfg.loss_interaction_contact == 0.25
    with pytest.raises(ValueError, match="loss_interaction_site"):
        FoldRunConfig(loss_interaction_site=-0.1)
    with pytest.raises(ValueError, match="loss_interaction_contact"):
        FoldRunConfig(loss_interaction_contact=float("nan"))
    with pytest.raises(ValueError, match="interaction_none_prob"):
        FoldRunConfig(interaction_none_prob=-0.1)
    with pytest.raises(ValueError, match="sum to 1"):
        FoldRunConfig(
            interaction_none_prob=0.5,
            interaction_single_site_prob=0.2,
            interaction_random_site_prob=0.2,
            interaction_contact_prob=0.2,
        )


def test_trainer_two_steps_with_interaction_constraints_enabled(
    tmp_path: Path, parsed, lm_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)
    shard_dir = tmp_path / "ic_shards"
    shard_dir.mkdir()
    mc = _make_all_atom_multimer(
        parsed("1crn").select_tokens(np.arange(6)), entry_id="ic_demo", n_rna=2
    )
    pq.write_table(
        rows_to_table([complex_to_row(mc)]),
        shard_dir / "shard-00000.parquet",
        row_group_size=1,
    )
    cfg = tiny_fold_run_cfg(
        tmp_path / "ic_run", shard_dir, lm_dir, max_steps=2, batch_size=1, lr=1e-3
    )
    assert cfg.fold is not None and cfg.fold.model is not None
    cfg.fold.crop_size = 32
    cfg.fold.diffusion_samples = 2
    cfg.fold.confidence_rollout_steps = 1
    cfg.fold.loss_interaction_site = 0.5
    cfg.fold.loss_interaction_contact = 0.5
    cfg.fold.interaction_none_prob = 0.0
    cfg.fold.interaction_single_site_prob = 0.5
    cfg.fold.interaction_random_site_prob = 0.0
    cfg.fold.interaction_contact_prob = 0.5
    cfg.fold.model = {**cfg.fold.model, "interaction_constraints_enabled": True}

    cb = FullRecordingCallback()
    Trainer(cfg, callbacks=[cb]).train()
    assert len(cb.train_logs) == 2
    for _, metrics in cb.train_logs:
        assert math.isfinite(metrics["train/loss"])
        assert "train/interaction_site" in metrics
        assert "train/interaction_contact" in metrics


def test_step_draws_rank_identical_edr_passes_and_uniform_loops(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EDR passes and uniform loop counts stay rank-identical and resume cleanly."""
    from accelerate import PartialState

    configure_accelerator_device("cpu", monkeypatch)
    PartialState(cpu=True)

    cfg = tiny_fold_run_cfg(tmp_path / "edr", fixture_dataset, lm_dir, seed=13, batch_size=1)
    cfg.train.gradient_accumulation_steps = 2
    assert cfg.fold is not None and cfg.fold.model is not None
    cfg.fold.lm = None
    cfg.fold.loss_confidence = 0.0
    cfg.fold.model = {
        **cfg.fold.model,
        "edr_enabled": True,
        "edr_train_max_passes": 5,
        "recurrence_distribution": "uniform",
        "recurrence_min_loops": 2,
        "recurrence_max_loops": 5,
    }
    task0 = FoldTask()
    model0 = task0.build_model(cfg, None)
    task1 = FoldTask()
    model1 = task1.build_model(cfg, None)
    batch = next(iter(task0.build_dataloader(cfg)))

    def spy(model: OplmForFolding) -> list[tuple[int | None, int | None]]:
        seen: list[tuple[int | None, int | None]] = []
        orig = model.forward

        def wrapped(*args, **kwargs):
            seen.append((kwargs.get("num_loops"), kwargs.get("edr_passes")))
            return orig(*args, **kwargs)

        monkeypatch.setattr(model, "forward", wrapped)
        return seen

    seen0 = spy(model0)
    seen1 = spy(model1)
    with torch.no_grad():
        for i in range(16):
            torch.manual_seed(10 + i)
            task0.step(model0, batch)
            torch.manual_seed(900 + i)
            task1.step(model1, batch)

    assert seen0 == seen1
    assert all(loops is not None and 2 <= loops <= 5 for loops, _ in seen0)
    assert all(passes is not None and 1 <= passes <= 5 for _, passes in seen0)
    assert len({loops for loops, _ in seen0}) > 1
    assert len({passes for _, passes in seen0}) > 1

    # Resume at global_step=3 with accum=2 -> micro_step=6.
    task1.sync_aux_schedule(global_step=3, fresh_start=True)
    seen1.clear()
    with torch.no_grad():
        for i in range(4):
            torch.manual_seed(300 + i)
            task1.step(model1, batch)
    assert seen1 == seen0[6:10]


def _make_all_atom_multimer(
    prot: MolecularComplex, *, entry_id: str, n_rna: int = 2
) -> MolecularComplex:
    """Extend a real protein with a homodimer copy, RNA, symmetric ligand, glycan, bonds, ion."""
    p_tok = prot.num_tokens
    p_atom = prot.num_atoms
    next_uid = int(prot.atom_ref_space_uid.max()) + 1 if p_atom > 0 else 0
    next_ent = int(prot.token_entity_id.max()) + 1 if p_tok > 0 else 0

    tok_res_type = list(prot.token_res_type.tolist())
    tok_mol_type = list(prot.token_mol_type.tolist())
    tok_asym_id = list(prot.token_asym_id.tolist())
    tok_entity_id = list(prot.token_entity_id.tolist())
    tok_sym_id = list(prot.token_sym_id.tolist())
    tok_residue_idx = list(prot.token_residue_index.tolist())
    tok_center = list(prot.token_center_atom.tolist())
    tok_rep = list(prot.token_rep_atom.tolist())
    tok_start = list(prot.token_atom_start.tolist())
    tok_count = list(prot.token_atom_count.tolist())
    tok_frame = prot.token_frame_atoms.tolist()
    tok_frame_valid = list(prot.token_frame_valid.tolist())
    tok_lm_pos = list(prot.token_lm_pos.tolist())
    chains = list(prot.chains)

    atom_coords = prot.atom_coords.tolist()
    atom_resolved = list(prot.atom_resolved.tolist())
    atom_plddt = list(prot.atom_plddt.tolist())
    atom_element = list(prot.atom_element.tolist())
    atom_charge = list(prot.atom_charge.tolist())
    atom_names = prot.atom_name_chars.tolist()
    atom_ref_pos = prot.atom_ref_pos.tolist()
    atom_uid = list(prot.atom_ref_space_uid.tolist())
    tb_src: list[int] = list(prot.token_bonds_src.tolist())
    tb_dst: list[int] = list(prot.token_bonds_dst.tolist())
    ab_src: list[int] = list(prot.atom_bonds_src.tolist())
    ab_dst: list[int] = list(prot.atom_bonds_dst.tolist())

    shift = np.asarray([10.0, -2.0, 1.5], dtype=np.float32)
    b_asym = len(chains)
    chains.append(ChainInfo("B", int(MolType.PROTEIN), prot.chains[0].protein_sequence))
    for i in range(p_tok):
        s = int(prot.token_atom_start[i])
        cnt = int(prot.token_atom_count[i])
        base = len(atom_coords)
        tok_res_type.append(int(prot.token_res_type[i]))
        tok_mol_type.append(int(prot.token_mol_type[i]))
        tok_asym_id.append(b_asym)
        tok_entity_id.append(int(prot.token_entity_id[i]))
        tok_sym_id.append(1)
        tok_residue_idx.append(int(prot.token_residue_index[i]))
        tok_center.append(base + int(prot.token_center_atom[i]) - s)
        tok_rep.append(base + int(prot.token_rep_atom[i]) - s)
        tok_start.append(base)
        tok_count.append(cnt)
        f_row = prot.token_frame_atoms[i]
        tok_frame.append([base + int(f_row[k]) - s for k in range(3)])
        tok_frame_valid.append(bool(prot.token_frame_valid[i]))
        tok_lm_pos.append(int(prot.token_lm_pos[i]))
        for j in range(cnt):
            a_src = s + j
            atom_coords.append((prot.atom_coords[a_src] + shift).tolist())
            atom_resolved.append(bool(prot.atom_resolved[a_src]))
            atom_plddt.append(float(prot.atom_plddt[a_src]))
            atom_element.append(int(prot.atom_element[a_src]))
            atom_charge.append(int(prot.atom_charge[a_src]))
            atom_names.append(prot.atom_name_chars[a_src].tolist())
            atom_ref_pos.append(prot.atom_ref_pos[a_src].tolist())
            atom_uid.append(next_uid)
        next_uid += 1

    rna_asym = len(chains)
    rna_ent = next_ent
    next_ent += 1
    chains.append(ChainInfo("R", int(MolType.RNA), ""))
    rna_codes = (RNA_RES_TYPES["A"], RNA_RES_TYPES["G"], RNA_RES_TYPES["C"])
    for r_idx in range(n_rna):
        base = len(atom_coords)
        base_xyz = np.array([float(r_idx) * 4.5, 4.0, 0.5], dtype=np.float32)
        offsets = np.array(
            [[(j % 5) * 1.2, ((j // 5) % 5) * 1.2, (j // 25) * 1.2] for j in range(23)],
            dtype=np.float32,
        )
        offsets[1] = np.array([1.4, 0.0, 0.0], dtype=np.float32)
        offsets[2] = np.array([0.0, 1.5, 0.0], dtype=np.float32)
        centered = offsets - offsets.mean(axis=0, keepdims=True)
        tok_res_type.append(rna_codes[r_idx % len(rna_codes)])
        tok_mol_type.append(int(MolType.RNA))
        tok_asym_id.append(rna_asym)
        tok_entity_id.append(rna_ent)
        tok_sym_id.append(0)
        tok_residue_idx.append(r_idx)
        tok_center.append(base)
        tok_rep.append(base + 1)
        tok_start.append(base)
        tok_count.append(23)
        tok_frame.append([base, base + 1, base + 2])
        tok_frame_valid.append(True)
        tok_lm_pos.append(-1)
        for j in range(23):
            atom_coords.append((base_xyz + offsets[j]).tolist())
            atom_resolved.append(True)
            atom_plddt.append(1.0)
            atom_element.append(7 if j % 4 == 0 else (8 if j % 4 == 1 else 6))
            atom_charge.append(0)
            atom_names.append(list(encode_atom_name(f"N{j:02d}" if j % 2 == 0 else f"C{j:02d}")))
            atom_ref_pos.append(centered[j].tolist())
            atom_uid.append(next_uid)
        next_uid += 1

    lig_asym = len(chains)
    lig_ent = next_ent
    next_ent += 1
    chains.append(ChainInfo("L", int(MolType.LIGAND), ""))
    lig_uid = next_uid
    next_uid += 1
    lig_tok_start = len(tok_res_type)
    lig_atom_start = len(atom_coords)
    lig_xyz = np.array(
        [[2.0, 2.0, 0.0], [2.0, 4.4, 0.0], [3.4, 2.0, 0.5], [3.4, 4.4, 0.5]], dtype=np.float32
    )
    lig_ref = lig_xyz - lig_xyz.mean(axis=0, keepdims=True)
    for j, (name, elem) in enumerate((("C1", 6), ("C2", 6), ("O1", 8), ("O2", 8))):
        a_idx = len(atom_coords)
        tok_res_type.append(UNK_RES_TYPE)
        tok_mol_type.append(int(MolType.LIGAND))
        tok_asym_id.append(lig_asym)
        tok_entity_id.append(lig_ent)
        tok_sym_id.append(0)
        tok_residue_idx.append(0)
        tok_center.append(a_idx)
        tok_rep.append(a_idx)
        tok_start.append(a_idx)
        tok_count.append(1)
        tok_frame.append([lig_atom_start, lig_atom_start + 1, lig_atom_start + 2])
        tok_frame_valid.append(True)
        tok_lm_pos.append(-1)
        atom_coords.append(lig_xyz[j].tolist())
        atom_resolved.append(True)
        atom_plddt.append(1.0)
        atom_element.append(elem)
        atom_charge.append(0)
        atom_names.append(list(encode_atom_name(name)))
        atom_ref_pos.append(lig_ref[j].tolist())
        atom_uid.append(lig_uid)
    for u, v in ((0, 1), (0, 2), (1, 3)):
        tb_src.append(lig_tok_start + u)
        tb_dst.append(lig_tok_start + v)
        ab_src.append(lig_atom_start + u)
        ab_dst.append(lig_atom_start + v)
    tb_src.append(0)
    tb_dst.append(lig_tok_start)
    ab_src.append(int(prot.token_center_atom[0]))
    ab_dst.append(lig_atom_start)
    a0, a1, a2, a3 = (lig_atom_start + k for k in range(4))
    sym_groups = np.asarray([a0, a1, a2, a3, a1, a0, a3, a2], dtype=np.int32)
    sym_offsets = np.asarray([0, 4, 2], dtype=np.int32)

    gly_asym = len(chains)
    gly_ent = next_ent
    next_ent += 1
    chains.append(ChainInfo("G", int(MolType.LIGAND), ""))
    gly_uid = next_uid
    next_uid += 1
    gly_tok_start = len(tok_res_type)
    gly_atom_start = len(atom_coords)
    gly_xyz = np.array([[5.0, 2.0, 3.0], [6.4, 2.0, 3.2]], dtype=np.float32)
    gly_ref = gly_xyz - gly_xyz.mean(axis=0, keepdims=True)
    for j, (name, elem) in enumerate((("C1", 6), ("O1", 8))):
        a_idx = len(atom_coords)
        tok_res_type.append(UNK_RES_TYPE)
        tok_mol_type.append(int(MolType.LIGAND))
        tok_asym_id.append(gly_asym)
        tok_entity_id.append(gly_ent)
        tok_sym_id.append(0)
        tok_residue_idx.append(0)
        tok_center.append(a_idx)
        tok_rep.append(a_idx)
        tok_start.append(a_idx)
        tok_count.append(1)
        tok_frame.append([a_idx, a_idx, a_idx])
        tok_frame_valid.append(False)
        tok_lm_pos.append(-1)
        atom_coords.append(gly_xyz[j].tolist())
        atom_resolved.append(True)
        atom_plddt.append(1.0)
        atom_element.append(elem)
        atom_charge.append(0)
        atom_names.append(list(encode_atom_name(name)))
        atom_ref_pos.append(gly_ref[j].tolist())
        atom_uid.append(gly_uid)
    tb_src.extend([gly_tok_start, 1])
    tb_dst.extend([gly_tok_start + 1, gly_tok_start])
    ab_src.extend([gly_atom_start, int(prot.token_center_atom[1])])
    ab_dst.extend([gly_atom_start + 1, gly_atom_start])

    ion_asym = len(chains)
    ion_ent = next_ent
    chains.append(ChainInfo("Z", int(MolType.LIGAND), ""))
    ion_atom = len(atom_coords)
    tok_res_type.append(UNK_RES_TYPE)
    tok_mol_type.append(int(MolType.LIGAND))
    tok_asym_id.append(ion_asym)
    tok_entity_id.append(ion_ent)
    tok_sym_id.append(0)
    tok_residue_idx.append(0)
    tok_center.append(ion_atom)
    tok_rep.append(ion_atom)
    tok_start.append(ion_atom)
    tok_count.append(1)
    tok_frame.append([ion_atom, ion_atom, ion_atom])
    tok_frame_valid.append(False)
    tok_lm_pos.append(-1)
    atom_coords.append([1.0, 3.0, 2.0])
    atom_resolved.append(True)
    atom_plddt.append(1.0)
    atom_element.append(30)
    atom_charge.append(2)
    atom_names.append(list(encode_atom_name("ZN")))
    atom_ref_pos.append([0.0, 0.0, 0.0])
    atom_uid.append(next_uid)

    return MolecularComplex(
        id=entry_id,
        is_distillation=False,
        token_res_type=np.asarray(tok_res_type, dtype=np.int8),
        token_mol_type=np.asarray(tok_mol_type, dtype=np.int8),
        token_asym_id=np.asarray(tok_asym_id, dtype=np.int32),
        token_entity_id=np.asarray(tok_entity_id, dtype=np.int32),
        token_sym_id=np.asarray(tok_sym_id, dtype=np.int32),
        token_residue_index=np.asarray(tok_residue_idx, dtype=np.int32),
        token_center_atom=np.asarray(tok_center, dtype=np.int32),
        token_rep_atom=np.asarray(tok_rep, dtype=np.int32),
        token_atom_start=np.asarray(tok_start, dtype=np.int32),
        token_atom_count=np.asarray(tok_count, dtype=np.int32),
        token_frame_atoms=np.asarray(tok_frame, dtype=np.int32),
        token_frame_valid=np.asarray(tok_frame_valid, dtype=np.bool_),
        token_lm_pos=np.asarray(tok_lm_pos, dtype=np.int32),
        atom_coords=np.asarray(atom_coords, dtype=np.float32),
        atom_resolved=np.asarray(atom_resolved, dtype=np.bool_),
        atom_plddt=np.asarray(atom_plddt, dtype=np.float32),
        atom_element=np.asarray(atom_element, dtype=np.uint8),
        atom_charge=np.asarray(atom_charge, dtype=np.int8),
        atom_name_chars=np.asarray(atom_names, dtype=np.uint8),
        atom_ref_pos=np.asarray(atom_ref_pos, dtype=np.float32),
        atom_ref_space_uid=np.asarray(atom_uid, dtype=np.int32),
        token_bonds_src=np.asarray(tb_src, dtype=np.int32),
        token_bonds_dst=np.asarray(tb_dst, dtype=np.int32),
        atom_bonds_src=np.asarray(ab_src, dtype=np.int32),
        atom_bonds_dst=np.asarray(ab_dst, dtype=np.int32),
        chains=chains,
        sym_atom_groups=sym_groups,
        sym_group_offsets=sym_offsets,
    )


def test_trainer_all_atom_multimer_overfit_and_resume(
    tmp_path: Path, parsed, lm_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v2 shard with protein+RNA+ligand+glycan+bonds+ion+homodimer trains and resumes cleanly."""
    from oplm.fold.data.dataset import StructureDataset
    from oplm.training.trainer import Trainer

    configure_accelerator_device("cpu", monkeypatch)
    shard_dir = tmp_path / "all_atom_shards"
    shard_dir.mkdir()
    small = _make_all_atom_multimer(
        parsed("1crn").select_tokens(np.arange(6)), entry_id="aa_small", n_rna=2
    )
    large = _make_all_atom_multimer(
        parsed("1crn").select_tokens(np.arange(18)), entry_id="aa_large", n_rna=4
    )
    pq.write_table(
        rows_to_table([complex_to_row(small), complex_to_row(large)]),
        shard_dir / "shard-00000.parquet",
        row_group_size=1,
    )

    def make_cfg(out_dir: Path, *, max_steps: int, resume_from: str | None = None):
        cfg = tiny_fold_run_cfg(
            out_dir,
            shard_dir,
            lm_dir,
            max_steps=max_steps,
            batch_size=1,
            save_every=2,
            seed=5,
            ema_decay=0.5,
            resume_from=resume_from,
        )
        assert cfg.fold is not None
        cfg.fold.crop_size = 32
        cfg.fold.contiguous_prob = 0.25
        cfg.fold.spatial_prob = 0.35
        cfg.fold.interface_prob = 0.40
        cfg.fold.atoms_per_token_budget = 24
        cfg.fold.loss_bond = 1.0
        cfg.fold.interface_mse_weight = 0.5
        cfg.fold.protein_mse_weight = 1.0
        cfg.fold.dna_mse_weight = 4.0
        cfg.fold.rna_mse_weight = 6.0
        cfg.fold.ligand_mse_weight = 8.0
        cfg.fold.diffusion_samples = 2
        cfg.fold.diffusion_microbatch = 1
        cfg.fold.confidence_rollout_steps = 1
        return cfg

    # Verify FoldTask forwards cropping/budget knobs into StructureDataset and weights into model.
    probe_task = FoldTask()
    probe_cfg = make_cfg(tmp_path / "probe", max_steps=1)
    probe_task.build_model(probe_cfg, None)
    assert probe_task.settings.weights.bond == 1.0
    assert probe_task.settings.weights.interface_mse == 0.5
    assert probe_task.settings.weights.protein_mse == 1.0
    assert probe_task.settings.weights.dna_mse == 4.0
    assert probe_task.settings.weights.rna_mse == 6.0
    assert probe_task.settings.weights.ligand_mse == 8.0
    probe_loader = probe_task.build_dataloader(probe_cfg)
    assert isinstance(probe_loader.dataset, StructureDataset)
    assert probe_loader.dataset._contiguous_prob == 0.25
    assert probe_loader.dataset._spatial_prob == 0.35
    assert probe_loader.dataset._interface_prob == 0.40
    assert probe_loader.dataset._atoms_per_token_budget == 24

    full_task = _Recording()
    full_cb = FullRecordingCallback()
    Trainer(make_cfg(tmp_path / "full", max_steps=4), task=full_task, callbacks=[full_cb]).train()
    assert len(full_cb.train_logs) == 4
    for _, metrics in full_cb.train_logs:
        assert math.isfinite(metrics["train/loss"])
        assert "train/bond" in metrics and math.isfinite(metrics["train/bond"])

    first_task = _Recording()
    Trainer(make_cfg(tmp_path / "split", max_steps=2), task=first_task).train()
    ckpt = tmp_path / "split" / "checkpoint-2"
    second_task = _Recording()
    resumed = Trainer(
        make_cfg(tmp_path / "split", max_steps=4, resume_from=str(ckpt)), task=second_task
    )
    assert resumed.global_step == 2
    resumed.train()
    assert first_task.ids + second_task.ids == full_task.ids
    assert int(resumed._ema.n_averaged) == 4


def test_fold_task_wires_clash_settings_and_stage2_init_from(
    tmp_path: Path, fixture_dataset: Path, lm_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FoldTask propagates clash knobs and Stage-2 init_from loads a Stage-1 head cleanly."""
    from accelerate import PartialState

    configure_accelerator_device("cpu", monkeypatch)
    PartialState(cpu=True)

    stage1_cfg = tiny_fold_run_cfg(tmp_path / "stage1", fixture_dataset, lm_dir, batch_size=1)
    assert stage1_cfg.fold is not None
    assert stage1_cfg.fold.loss_clash == 0.0
    assert stage1_cfg.fold.clash_sigma_threshold == 1.5
    assert stage1_cfg.fold.clash_overlap_tolerance == 1.2

    stage1_task = FoldTask()
    stage1_model = stage1_task.build_model(stage1_cfg, None)
    assert stage1_task.settings.weights.clash == 0.0
    assert stage1_task.settings.clash_sigma_threshold == 1.5
    assert stage1_task.settings.clash_overlap_tolerance == 1.2

    stage1_dir = tmp_path / "stage1_hf"
    stage1_model.save_pretrained(stage1_dir)

    stage2_cfg = tiny_fold_run_cfg(tmp_path / "stage2", fixture_dataset, lm_dir, batch_size=1)
    assert stage2_cfg.fold is not None
    stage2_cfg.fold.loss_clash = 1.0
    stage2_cfg.fold.clash_sigma_threshold = 2.0
    stage2_cfg.fold.clash_overlap_tolerance = 1.0
    stage2_cfg.fold.diffusion_samples = 2
    stage2_cfg.fold.confidence_rollout_steps = 1

    stage2_task = FoldTask()
    stage2_model = stage2_task.build_model(stage2_cfg, stage1_dir)
    assert stage2_task.settings.weights.clash == 1.0
    assert stage2_task.settings.clash_sigma_threshold == 2.0
    assert stage2_task.settings.clash_overlap_tolerance == 1.0
    for key, tensor in stage1_model.state_dict().items():
        assert torch.equal(tensor, stage2_model.state_dict()[key]), key

    batch = next(iter(stage2_task.build_dataloader(stage2_cfg)))
    result = stage2_task.step(stage2_model, batch)
    assert torch.isfinite(result.loss)
    assert "clash" in result.metrics
    assert math.isfinite(result.metrics["clash"]) and result.metrics["clash"] >= 0.0
    result.loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in stage2_model.parameters()
        if p.requires_grad
    )
