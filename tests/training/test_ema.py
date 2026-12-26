"""EMA tracker semantics and config validation.

See docs/training.md, "Fault tolerance", for `train.ema_decay`.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from oplm.config import TrainConfig
from oplm.training.ema import (
    EMA_HF_DIRNAME,
    EMA_SIDECAR_NAME,
    build_ema,
    sync_ema_buffers,
    update_ema_parameters,
)


def test_build_ema_first_update_copies_then_lerps() -> None:
    torch.manual_seed(0)
    live = torch.nn.Linear(4, 2)
    ema = build_ema(live, decay=0.5)
    assert int(ema.n_averaged) == 0

    ema.update_parameters(live)
    assert int(ema.n_averaged) == 1
    assert torch.equal(ema.module.weight, live.weight)
    assert ema.module.weight.data_ptr() != live.weight.data_ptr()  # independent copy

    with torch.no_grad():
        live.weight.add_(1.0)
    ema.update_parameters(live)
    assert int(ema.n_averaged) == 2
    assert torch.allclose(ema.module.weight, live.weight - 0.5)

    assert set(ema.state_dict()) == {"n_averaged", "module.weight", "module.bias"}
    assert (EMA_SIDECAR_NAME, EMA_HF_DIRNAME) == ("ema.pt", "hf_ema")


def test_sync_ema_buffers_copies_live_buffers() -> None:
    live = torch.nn.BatchNorm1d(3)
    ema = build_ema(live, decay=0.9)
    with torch.no_grad():
        live.running_mean.fill_(7.0)
    sync_ema_buffers(ema, live)
    assert torch.equal(ema.module.running_mean, live.running_mean)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_ema_decay_must_be_in_open_unit_interval(bad: float) -> None:
    with pytest.raises(ValueError, match="ema_decay"):
        TrainConfig(ema_decay=bad)


def test_ema_refused_under_hsdp() -> None:
    with pytest.raises(ValueError, match="hsdp"):
        TrainConfig(parallelism="hsdp", ema_decay=0.999)
    TrainConfig(ema_decay=0.999)  # ddp default: accepted


def test_update_ema_parameters_averages_tagged_buffers_and_sync_preserves_them() -> None:
    class _TaggedModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))
            self.register_buffer("avg_buf", torch.zeros(2))
            self.register_buffer("const_buf", torch.tensor([10.0]))
            self._ema_average_buffers: frozenset[str] = frozenset({"avg_buf"})

    live = _TaggedModule()
    ema = build_ema(live, decay=0.8)
    ema.module.to("cpu")
    assert ema.module._ema_average_buffers == frozenset({"avg_buf"})

    with torch.no_grad():
        live.avg_buf.copy_(torch.tensor([1.0, 2.0]))
    update_ema_parameters(ema, live, decay=0.8)
    assert int(ema.n_averaged) == 1
    torch.testing.assert_close(ema.module.avg_buf, torch.tensor([1.0, 2.0]))

    with torch.no_grad():
        live.avg_buf.copy_(torch.tensor([6.0, 12.0]))
        live.const_buf.fill_(20.0)
    update_ema_parameters(ema, live, decay=0.8)
    assert int(ema.n_averaged) == 2
    expected_avg = 0.8 * torch.tensor([1.0, 2.0]) + 0.2 * torch.tensor([6.0, 12.0])
    torch.testing.assert_close(ema.module.avg_buf, expected_avg)

    # sync_ema_buffers must preserve EMA-averaged buffers while copying untagged buffers.
    with torch.no_grad():
        live.const_buf.fill_(30.0)
    sync_ema_buffers(ema, live)
    torch.testing.assert_close(ema.module.avg_buf, expected_avg)
    torch.testing.assert_close(ema.module.const_buf, torch.tensor([30.0]))


def test_ema_and_trainer_have_no_fold_moe_or_eager_fold_imports() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ema_tree = ast.parse((repo_root / "src/oplm/training/ema.py").read_text())
    for node in ast.walk(ema_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("oplm.fold"), f"ema.py imports {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith("oplm.fold"), f"ema.py imports from {node.module}"

    # trainer.py only keeps the pre-existing lazy `from oplm.fold.training import FoldTask`
    # inside Trainer.__init__; it must never eagerly import oplm.fold or import oplm.fold.moe.
    trainer_tree = ast.parse((repo_root / "src/oplm/training/trainer.py").read_text())
    for node in trainer_tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("oplm.fold"), (
                    f"trainer.py top-level imports {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith("oplm.fold"), (
                f"trainer.py top-level imports from {node.module}"
            )
    lazy_fold_imports = [
        node.module
        for node in ast.walk(trainer_tree)
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.startswith("oplm.fold")
    ]
    assert lazy_fold_imports == ["oplm.fold.training"]
