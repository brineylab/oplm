"""Tests for DDP-safe EvoDiagnosticsCallback and parameter classification."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from oplm.config import EvoRunConfig
from oplm.evo.diagnostics import (
    EvoDiagnosticsCallback,
    _partition_layers_thirds,
    classify_evo_param,
)
from oplm.model import OplmConfig as OplmModelConfig
from oplm.model import OplmForMaskedLM
from oplm.training.trainer import Trainer
from tests.training.conftest import configure_accelerator_device, tiny_train_cfg

if TYPE_CHECKING:
    from pathlib import Path


def _write_pair_shard(path: Path, n_rows: int = 16) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs = [
        ("LAGVSERTIDPKQNFY", "LAGWSERTIDPKQNFY", "3=1X12=", 0.12),
        ("PKQNFYMHWCLAGVSE", "AAAPKQNFYHWCLAGVSE", "3I6=1D9=", 0.45),
        ("CWHMYFNQKPDITRES", "CWHMYGAQKPDITRVS", "5=2X7=1X1=", 0.85),
        ("MKTAYIAKQRQISFVK", "MKTAYIAKQRQISLVK", "13=1X2=", 0.18),
    ]
    rows = [
        {
            "pair_id": f"p_{i}",
            "seq_a": pairs[i % len(pairs)][0],
            "seq_b": pairs[i % len(pairs)][1],
            "cigar": pairs[i % len(pairs)][2],
            "distance_t": pairs[i % len(pairs)][3],
        }
        for i in range(n_rows)
    ]
    schema = pa.schema(
        [
            ("pair_id", pa.string()),
            ("seq_a", pa.string()),
            ("seq_b", pa.string()),
            ("cigar", pa.string()),
            ("distance_t", pa.float32()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    return path


def test_classify_evo_param_covers_all_model_parameters() -> None:
    """Every parameter on OplmForMaskedLM(evo_enabled=True) lands in its expected group."""
    model = OplmForMaskedLM(
        OplmModelConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_hidden_layers=3,
            max_position_embeddings=64,
            norm_strategy="pre",
            evo_enabled=True,
        )
    )
    grouped = {name: classify_evo_param(name) for name, _ in model.named_parameters()}
    assert set(grouped.values()) == {"backbone", "lm_head", "evo_head", "film"}
    assert grouped["evo_head.sub_rate_proj.weight"] == "evo_head"
    assert grouped["evo_head.ins_decoder.weight"] == "evo_head"
    assert grouped["oplm.backbone.evo_conditioner.fc1.weight"] == "film"
    assert grouped["oplm.backbone.evo_conditioner.null_sub_embed"] == "film"
    assert grouped["oplm.backbone.evo_lock_embed"] == "film"
    assert grouped["oplm.backbone.layers.0.evo_film.proj.weight"] == "film"
    assert grouped["lm_head.dense.weight"] == "lm_head"
    assert grouped["lm_head.decoder.weight"] == "lm_head"
    assert grouped["oplm.backbone.embed_tokens.embed_tokens.weight"] == "backbone"
    assert grouped["oplm.backbone.layers.0.attention.q_proj.weight"] == "backbone"
    # Synthetic aliases also classify consistently.
    assert classify_evo_param("module.evo_head.sub_rate_proj.weight") == "evo_head"
    assert classify_evo_param("oplm.backbone.layers.0.evo_modulator.proj.weight") == "film"
    assert classify_evo_param("module.lm_head.decoder.weight") == "lm_head"


def test_partition_layers_thirds_handles_small_and_large_depths() -> None:
    """Layer third partitioning handles 1, 2, 3, and 24 layers without empty buckets."""
    assert _partition_layers_thirds(0) == {}
    assert _partition_layers_thirds(1) == {"early": [0], "mid": [0], "late": [0]}
    assert _partition_layers_thirds(2) == {"early": [0], "mid": [0, 1], "late": [1]}
    assert _partition_layers_thirds(3) == {"early": [0], "mid": [1], "late": [2]}
    p24 = _partition_layers_thirds(24)
    assert p24["early"] == list(range(0, 8))
    assert p24["mid"] == list(range(8, 16))
    assert p24["late"] == list(range(16, 24))


def test_evo_diagnostics_callback_validation_and_hsdp_skip(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Validate every >= 1 and graceful skip on non-main ranks or HSDP/FSDP."""
    with pytest.raises(ValueError, match="every"):
        EvoDiagnosticsCallback(every=0)
    with pytest.raises(ValueError, match="every"):
        EvoDiagnosticsCallback(every=True)

    class _FakeAcc:
        def __init__(self, is_main: bool) -> None:
            self.is_main_process = is_main

    class _FakeTrainCfg:
        def __init__(self, parallelism: str) -> None:
            self.parallelism = parallelism

    class _FakeCfg:
        def __init__(self, parallelism: str) -> None:
            self.train = _FakeTrainCfg(parallelism)

    class _FakeTrainer:
        def __init__(self, is_main: bool, parallelism: str) -> None:
            self.accelerator = _FakeAcc(is_main)
            self.cfg = _FakeCfg(parallelism)

    cb_worker = EvoDiagnosticsCallback(every=2)
    cb_worker.on_train_start(_FakeTrainer(is_main=False, parallelism="ddp"))  # type: ignore[arg-type]
    assert cb_worker._trainer is None

    cb_hsdp = EvoDiagnosticsCallback(every=2)
    with caplog.at_level(logging.WARNING, logger="oplm.evo.diagnostics"):
        cb_hsdp.on_train_start(_FakeTrainer(is_main=True, parallelism="hsdp"))  # type: ignore[arg-type]
    assert cb_hsdp._trainer is None
    assert "hsdp" in caplog.text


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_evo_diagnostics_callback_end_to_end_with_trainer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    optimizer: str,
) -> None:
    """Trainer wires EvoDiagnosticsCallback and emits finite evo_diag/* at every diag_every."""
    configure_accelerator_device("cpu", monkeypatch)
    pair_shard = _write_pair_shard(tmp_path / "pairs.parquet", n_rows=16)

    cfg = tiny_train_cfg(
        tmp_path / f"run_{optimizer}",
        pair_shard,
        max_steps=4,
        batch_size=2,
        log_every=1,
        save_final=False,
        pack_sequences=True,
        drop_last=False,
        optimizer=optimizer,
        lr=1e-2,
    )
    cfg.model = OplmModelConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        vocab_size=33,
        max_position_embeddings=64,
        norm_strategy="pre",
        evo_enabled=True,
    )
    cfg.evo = EvoRunConfig(diag_every=2)

    trainer = Trainer(cfg)
    assert any(isinstance(cb, EvoDiagnosticsCallback) for cb in trainer.callbacks)

    logged: list[dict[str, Any]] = []
    trainer.accelerator.log = lambda values, **_kw: logged.append(dict(values))  # type: ignore[method-assign]
    trainer.train()

    diag_logs = [m for m in logged if "evo_diag/backbone_rel_drift" in m]
    assert [m["train/global_step"] for m in diag_logs] == [2, 4]

    expected_keys = (
        "evo_diag/grad_norm_backbone",
        "evo_diag/grad_norm_evo_head",
        "evo_diag/grad_norm_film",
        "evo_diag/grad_norm_ratio_evo_to_backbone",
        "evo_diag/film_scale_rms_early",
        "evo_diag/film_scale_rms_mid",
        "evo_diag/film_scale_rms_late",
        "evo_diag/film_shift_rms_early",
        "evo_diag/film_shift_rms_mid",
        "evo_diag/film_shift_rms_late",
        "evo_diag/film_proj_weight_rms",
        "evo_diag/backbone_rel_drift",
        "evo_diag/lm_head_rel_drift",
    )
    for entry in diag_logs:
        for key in expected_keys:
            assert key in entry, f"missing {key!r}"
            assert math.isfinite(entry[key]), f"non-finite {key!r}: {entry[key]}"
        assert entry["evo_diag/grad_norm_backbone"] > 0.0
        assert entry["evo_diag/grad_norm_evo_head"] > 0.0
        assert entry["evo_diag/grad_norm_film"] >= 0.0
        assert entry["evo_diag/grad_norm_ratio_evo_to_backbone"] > 0.0
        assert entry["evo_diag/film_proj_weight_rms"] > 0.0
        assert entry["evo_diag/backbone_rel_drift"] > 0.0
        assert entry["evo_diag/lm_head_rel_drift"] > 0.0

    # diag_every=0 disables the callback completely.
    cfg_off = tiny_train_cfg(
        tmp_path / f"run_off_{optimizer}",
        pair_shard,
        max_steps=2,
        batch_size=2,
        log_every=1,
        save_final=False,
        pack_sequences=True,
        drop_last=False,
        optimizer=optimizer,
        lr=1e-2,
    )
    cfg_off.model = cfg.model
    cfg_off.evo = EvoRunConfig(diag_every=0)
    trainer_off = Trainer(cfg_off)
    assert not any(isinstance(cb, EvoDiagnosticsCallback) for cb in trainer_off.callbacks)
    logged_off: list[dict[str, Any]] = []
    trainer_off.accelerator.log = lambda values, **_kw: logged_off.append(dict(values))  # type: ignore[method-assign]
    trainer_off.train()
    assert not any(any(k.startswith("evo_diag/") for k in m) for m in logged_off)


def test_adamw_decay_target_step_hooks_fire_once_on_unshifted_weights() -> None:
    """Plain torch.optim.AdamW must not make oplm AdamW fire hooks on shifted weights."""
    import torch

    from oplm.training.optim import AdamW

    # Simulate AuxContactManager (or any other component) instantiating plain torch.optim.AdamW,
    # which patches torch.optim.AdamW.step in-place with PyTorch's profile_hook_step wrapper.
    aux_param = torch.nn.Parameter(torch.ones(2))
    _ = torch.optim.AdamW([aux_param], lr=1e-3)

    norm_gain = torch.nn.Parameter(torch.ones(4))
    norm_gain.grad = torch.zeros(4)
    opt = AdamW([{"params": [norm_gain], "weight_decay": 0.1, "decay_target": 1.0}], lr=1e-3)

    pre_seen: list[list[float]] = []
    post_seen: list[list[float]] = []
    opt.register_step_pre_hook(lambda *_args: pre_seen.append(norm_gain.detach().tolist()))
    opt.register_step_post_hook(lambda *_args: post_seen.append(norm_gain.detach().tolist()))

    opt.step()

    assert len(pre_seen) == 1
    assert len(post_seen) == 1
    assert pre_seen[0] == pytest.approx([1.0, 1.0, 1.0, 1.0])
    assert post_seen[0] == pytest.approx([1.0, 1.0, 1.0, 1.0])
    assert norm_gain.detach().tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])
