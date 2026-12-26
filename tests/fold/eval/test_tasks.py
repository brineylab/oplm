"""fold_monomer: registration, config, CPU evaluate, failures, rank sharding, Trainer run."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq
import pytest
import torch
from accelerate import Accelerator

import oplm.fold.eval  # noqa: F401  (registers fold_monomer)
from oplm.config import EvalDatasetEntry, OplmConfig, ScheduleSpec
from oplm.eval.registry import get_eval_task_class
from oplm.fold.eval import tasks
from oplm.fold.eval.complex_eval import COMPLEX_METRICS
from oplm.fold.eval.monomer import METRICS, TargetScore
from oplm.fold.eval.tasks import (
    FoldComplexTask,
    FoldComplexTaskConfig,
    FoldMonomerTask,
    FoldMonomerTaskConfig,
)
from oplm.training import TrainerCallback
from tests.fold.data.conftest import STRUCTURES_PARQUET
from tests.fold.helpers import tiny_fold_run_cfg, tiny_folder, tiny_lm

if TYPE_CHECKING:
    from pathlib import Path


def _task(path: Path, *, name: str = "valid", **extra: Any) -> FoldMonomerTask:
    entry = EvalDatasetEntry(
        name=name,
        path=str(path),
        type="fold_monomer",
        schedule=ScheduleSpec("steps", 1),
        extra=extra,
    )
    return FoldMonomerTask(entry, OplmConfig())


def test_fold_monomer_registers_on_import() -> None:
    assert get_eval_task_class("fold_monomer") is FoldMonomerTask


def test_mlm_eval_tooling_never_imports_fold_code() -> None:
    code = (
        "import sys, oplm.eval, oplm.eval.tasks; "
        "bad = sorted(m for m in sys.modules if m.startswith('oplm.fold')); "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_task_config_rejects_bad_options() -> None:
    assert FoldMonomerTaskConfig.from_extra({}).num_samples == 1
    with pytest.raises(ValueError, match="unknown fold_monomer option"):
        FoldMonomerTaskConfig.from_extra({"target_set": "valid"})
    with pytest.raises(ValueError, match="num_samples"):
        FoldMonomerTaskConfig.from_extra({"num_samples": 0})
    with pytest.raises(ValueError, match="seed"):
        FoldMonomerTaskConfig.from_extra({"seed": "0"})
    entry = EvalDatasetEntry(
        name="v",
        path="x",
        type="fold_monomer",
        schedule=ScheduleSpec("steps", 1),
        metrics=["tm_score", "gdt_ts"],
    )
    with pytest.raises(ValueError, match="gdt_ts"):
        FoldMonomerTask(entry, OplmConfig())


def test_evaluate_scores_the_valid_set_on_cpu(fixture_eval_valid: Path) -> None:
    metrics = _task(fixture_eval_valid).evaluate(tiny_folder(), Accelerator(cpu=True))
    assert set(metrics) == {*METRICS, "clash_rate", "targets", "failed"}
    assert metrics["targets"] == 1.0 and metrics["failed"] == 0.0
    assert 0.0 <= metrics["tm_score"] <= 1.0
    assert 0.0 <= metrics["clash_rate"] <= 1.0


def test_task_allows_requesting_clash_rate() -> None:
    entry = EvalDatasetEntry(
        name="v",
        path="x",
        type="fold_monomer",
        schedule=ScheduleSpec("steps", 1),
        metrics=["tm_score", "clash_rate"],
    )
    task = FoldMonomerTask(entry, OplmConfig())
    assert task.metrics == ["tm_score", "clash_rate"]


def test_evaluate_counts_a_failed_target(
    fixture_eval_valid: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr("oplm.fold.eval.monomer.fold", boom)
    metrics = _task(fixture_eval_valid).evaluate(tiny_folder(), Accelerator(cpu=True))
    assert metrics["targets"] == 0.0 and metrics["failed"] == 1.0


def test_evaluate_logs_each_failed_target_on_rank_zero(
    fixture_eval_valid: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("trunk exploded")

    monkeypatch.setattr("oplm.fold.eval.monomer.fold", boom)
    with caplog.at_level("WARNING", logger="oplm.fold.eval.tasks"):
        _task(fixture_eval_valid).evaluate(tiny_folder(), Accelerator(cpu=True))
    messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(messages) == 1
    assert "valid" in messages[0] and "2ds7_A" in messages[0] and "trunk exploded" in messages[0]
    failed_row = TargetScore("valid", "2ds7", "A", 1, 1, status="failed", error="trunk exploded")
    monkeypatch.setattr(tasks, "gather_objects", lambda local, acc: [failed_row])
    caplog.clear()
    with caplog.at_level("WARNING", logger="oplm.fold.eval.tasks"):
        _task(fixture_eval_valid).evaluate(
            tiny_folder(), SimpleNamespace(process_index=1, num_processes=2)
        )
    assert not caplog.records


def _ok_row(entry: str) -> TargetScore:
    return TargetScore(
        target_set="three",
        entry_id=entry,
        chain_id="A",
        length=1,
        resolved_residues=1,
        status="ok",
        tm_score=0.5,
        lddt_ca=0.5,
        lddt=0.5,
        plddt=0.5,
        ptm=0.5,
    )


def test_evaluate_shards_targets_across_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three single-chain entries: 1crn (0), 1ejg (1), 1l2y (3)
    table = pq.read_table(STRUCTURES_PARQUET).take([0, 1, 3])
    eval_path = tmp_path / "three.parquet"
    pq.write_table(table, eval_path)
    scored: list[str] = []

    def fake_score(model: object, target: Any, settings: object) -> TargetScore:
        scored.append(target.key)
        return _ok_row(target.entry_id)

    monkeypatch.setattr(tasks, "score_target", fake_score)
    monkeypatch.setattr(
        tasks, "gather_objects", lambda local, acc: [_ok_row("1crn"), *local, _ok_row("1l2y")]
    )
    metrics = _task(eval_path, name="three").evaluate(
        tiny_folder(), SimpleNamespace(process_index=1, num_processes=2)
    )
    assert scored == ["1ejg_A"] and metrics["targets"] == 3.0
    scored.clear()
    reached: list[int] = []
    monkeypatch.setattr(
        tasks, "gather_objects", lambda local, acc: reached.append(len(local)) or local
    )
    metrics = _task(eval_path, name="three").evaluate(
        tiny_folder(), SimpleNamespace(process_index=5, num_processes=8)
    )
    assert scored == [] and reached == [0] and metrics["targets"] == 0.0


class _EvalRecorder(TrainerCallback):
    def __init__(self) -> None:
        self.calls: list[dict[str, float]] = []

    def on_eval_end(self, trainer: Any, metrics: dict[str, float], step: int) -> None:
        self.calls.append(dict(metrics))


@pytest.mark.slow
def test_trainer_runs_fold_monomer_eval(
    tmp_path: Path,
    fixture_dataset: Path,
    fixture_eval_valid: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from oplm.fold.training import FoldTask
    from oplm.training.trainer import Trainer
    from tests.training.conftest import configure_accelerator_device

    configure_accelerator_device("cpu", monkeypatch)
    lm_dir = tmp_path / "lm"
    tiny_lm().save_pretrained(lm_dir)
    cfg = tiny_fold_run_cfg(tmp_path / "run", fixture_dataset, lm_dir, max_steps=2)
    cfg.data.eval = {
        "valid": {
            "path": str(fixture_eval_valid),
            "type": "fold_monomer",
            "every": {"steps": 2},
        }
    }
    recorder = _EvalRecorder()
    Trainer(cfg, task=FoldTask(), callbacks=[recorder]).train()
    keys = {k for call in recorder.calls for k in call}
    assert "eval/valid/tm_score" in keys and "eval/valid/targets" in keys
    assert all(0.0 <= call["eval/valid/tm_score"] <= 1.0 for call in recorder.calls)


def test_trainer_in_loop_eval_uses_ema_model_and_preserves_modes(
    tmp_path: Path,
    fixture_dataset: Path,
    fixture_eval_valid: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from oplm.fold.training import FoldTask
    from oplm.training.trainer import Trainer
    from tests.training.conftest import configure_accelerator_device

    configure_accelerator_device("cpu", monkeypatch)
    lm_dir = tmp_path / "lm"
    tiny_lm().save_pretrained(lm_dir)
    cfg = tiny_fold_run_cfg(
        tmp_path / "run", fixture_dataset, lm_dir, max_steps=2, batch_size=1, ema_decay=0.5
    )
    cfg.data.eval = {
        "valid": {
            "path": str(fixture_eval_valid),
            "type": "fold_monomer",
            "every": {"steps": 2, "at_start": False},
        }
    }

    seen: list[tuple[object, bool]] = []

    def fake_evaluate(self: FoldMonomerTask, model: torch.nn.Module, acc: Any) -> dict[str, float]:
        seen.append((model, model.training))
        return {"tm_score": 0.5, "targets": 1.0, "failed": 0.0}

    monkeypatch.setattr(FoldMonomerTask, "evaluate", fake_evaluate)
    trainer = Trainer(cfg, task=FoldTask())
    assert trainer._ema is not None
    assert trainer._ema.module.training is False

    trainer.train()
    assert len(seen) == 1
    assert seen[0][0] is trainer._ema.module
    assert seen[0][1] is False
    assert trainer._ema.module.training is False
    assert trainer._unwrapped_model.training is True


def test_fold_complex_registers_and_validates_config() -> None:
    assert get_eval_task_class("fold_complex") is FoldComplexTask
    assert FoldComplexTaskConfig.from_extra({}).num_samples == 1
    assert FoldComplexTaskConfig.from_extra({"compute_dockq": False}).compute_dockq is False
    with pytest.raises(ValueError, match="unknown fold_complex option"):
        FoldComplexTaskConfig.from_extra({"target_set": "val"})
    with pytest.raises(ValueError, match="num_samples"):
        FoldComplexTaskConfig.from_extra({"num_samples": 0})
    with pytest.raises(ValueError, match="compute_dockq"):
        FoldComplexTaskConfig.from_extra({"compute_dockq": "yes"})
    with pytest.raises(ValueError, match="seed"):
        FoldComplexTaskConfig.from_extra({"seed": "0"})
    entry = EvalDatasetEntry(
        name="c",
        path="x",
        type="fold_complex",
        schedule=ScheduleSpec("steps", 1),
        metrics=["bisy_rmsd", "not_a_metric"],
    )
    with pytest.raises(ValueError, match="not_a_metric"):
        FoldComplexTask(entry, OplmConfig())


def test_fold_complex_evaluate_runs_end_to_end_and_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from oplm.fold.data.complex import complex_to_row, rows_to_table
    from oplm.fold.eval.complex_eval import ComplexScore
    from tests.fold.eval.test_complex_eval import _make_protein_ligand_complex

    c1 = _make_protein_ligand_complex("cplx_a", protein_seq="AC")
    c2 = _make_protein_ligand_complex("cplx_b", protein_seq="AC")
    cplx_path = tmp_path / "complexes.parquet"
    pq.write_table(rows_to_table([complex_to_row(c1), complex_to_row(c2)]), cplx_path)

    entry = EvalDatasetEntry(
        name="cplx_val",
        path=str(cplx_path),
        type="fold_complex",
        schedule=ScheduleSpec("steps", 1),
        extra={"num_samples": 1, "compute_dockq": False},
    )
    task = FoldComplexTask(entry, OplmConfig())
    metrics = task.evaluate(tiny_folder(), Accelerator(cpu=True))
    assert set(metrics) == {*COMPLEX_METRICS, "targets", "failed"}
    assert metrics["targets"] == 2.0 and metrics["failed"] == 0.0
    assert 0.0 <= metrics["clash_rate"] <= 1.0
    assert torch.isfinite(torch.tensor(metrics["bisy_rmsd"]))
    assert torch.isfinite(torch.tensor(metrics["lddt_pli"]))
    assert 0.0 <= metrics["ligand_success"] <= 1.0

    # Sharding across ranks forwards only this rank's share to score_complex_target.
    scored: list[str] = []

    def fake_score(model: object, target: Any, settings: object) -> ComplexScore:
        scored.append(target.entry_id)
        return ComplexScore(target_set="cplx_val", entry_id=target.entry_id, status="ok")

    monkeypatch.setattr(tasks, "score_complex_target", fake_score)
    monkeypatch.setattr(
        tasks,
        "gather_objects",
        lambda local, acc: [ComplexScore("cplx_val", "cplx_a", "ok"), *local],
    )
    sharded = task.evaluate(tiny_folder(), SimpleNamespace(process_index=1, num_processes=2))
    assert scored == ["cplx_b"] and sharded["targets"] == 2.0
