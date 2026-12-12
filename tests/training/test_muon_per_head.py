"""Tests for Per-Head Muon orthogonalization (``train.muon_per_head``)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch

from oplm.config import TrainConfig, load_config, serialize_config
from oplm.model import OplmConfig as OplmModelConfig
from oplm.model import OplmForMaskedLM
from oplm.training.mup import coord_check, summarize_coord_check
from oplm.training.optim import (
    Muon,
    _adjust_muon_lr,
    _newton_schulz,
    build_optimizers,
    partition_optimizer_params,
)
from tests.training.conftest import FullRecordingCallback, tiny_train_cfg

if TYPE_CHECKING:
    from pathlib import Path


def _model(*, hidden_size: int = 128, num_heads: int = 4, layers: int = 2) -> OplmForMaskedLM:
    return OplmForMaskedLM(
        OplmModelConfig(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_hidden_layers=layers,
            max_position_embeddings=64,
            attn_output_gate="sigmoid",
            mup_enable=True,
            mup_base_width=128,
        )
    )


def test_muon_per_head_config_validation_and_roundtrip(tmp_path: Path) -> None:
    assert TrainConfig().muon_per_head is False
    assert load_config([]).train.muon_per_head is False

    # Rejected under Muon + HSDP.
    with pytest.raises(ValueError, match="muon_per_head"):
        TrainConfig(optimizer="muon", parallelism="hsdp", muon_per_head=True)

    # Allowed (inert) under AdamW + HSDP.
    assert TrainConfig(optimizer="adamw", parallelism="hsdp", muon_per_head=True).muon_per_head

    cfg = load_config(["train.muon_per_head=true"])
    assert cfg.train.muon_per_head is True
    dumped = tmp_path / "run.yaml"
    dumped.write_text(serialize_config(cfg))
    assert load_config(["--config", str(dumped)]).train.muon_per_head is True


def test_muon_per_head_partition_splits_only_qkv() -> None:
    model = _model(hidden_size=128, num_heads=4, layers=2)
    id_to_name = {id(p): n for n, p in model.named_parameters()}

    # Default (off): single Muon group with num_heads == 1 and no num_heads param-group key.
    off_cfg = TrainConfig(optimizer="muon", muon_adjust_lr_fn="original", muon_per_head=False)
    off_groups = partition_optimizer_params(model, off_cfg)
    assert len(off_groups.muon_groups) == 1
    assert off_groups.muon_groups[0].num_heads == 1
    muon_off, _ = build_optimizers(model, off_cfg)
    assert all("num_heads" not in g for g in muon_off.param_groups)

    # On: Q/K/V go to num_heads=4, while o_proj, gate_proj, and FFN stay at num_heads=1.
    on_cfg = TrainConfig(optimizer="muon", muon_adjust_lr_fn="original", muon_per_head=True)
    on_groups = partition_optimizer_params(model, on_cfg)
    assert len(on_groups.muon_groups) == 2

    by_heads = {g.num_heads: {id_to_name[id(p)] for p in g.params} for g in on_groups.muon_groups}
    expected_qkv = {
        f"oplm.backbone.layers.{layer}.attention.{proj}.weight"
        for layer in range(2)
        for proj in ("q_proj", "k_proj", "v_proj")
    }
    assert by_heads[4] == expected_qkv
    assert "oplm.backbone.layers.0.attention.o_proj.weight" in by_heads[1]
    assert "oplm.backbone.layers.0.attention.gate_proj.weight" in by_heads[1]
    assert "oplm.backbone.layers.0.ffn.up_proj.weight" in by_heads[1]
    assert "oplm.backbone.layers.0.ffn.down_proj.weight" in by_heads[1]

    muon_on, _ = build_optimizers(model, on_cfg)
    assert sorted(g.get("num_heads", 1) for g in muon_on.param_groups) == [1, 4]


def test_muon_per_head_single_head_stays_whole() -> None:
    model = _model(hidden_size=64, num_heads=1, layers=1)
    cfg = TrainConfig(optimizer="muon", muon_adjust_lr_fn="original", muon_per_head=True)
    groups = partition_optimizer_params(model, cfg)
    assert len(groups.muon_groups) == 1
    assert groups.muon_groups[0].num_heads == 1


@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("adjust_lr_fn", ["original", "match_rms_adamw"])
def test_muon_per_head_matches_independent_head_newton_schulz(
    nesterov: bool, adjust_lr_fn: str
) -> None:
    """``Muon`` with ``num_heads=H`` matches running NS independently on each ``(d_h, d_in)``."""
    torch.manual_seed(7)
    num_heads, head_dim, d_in = 4, 16, 64
    lr, momentum, weight_decay, ns_steps = 0.02, 0.9, 0.01, 5

    w_per_head = torch.nn.Parameter(torch.randn(num_heads * head_dim, d_in))
    w_ref = w_per_head.detach().clone()
    buf_ref = torch.zeros_like(w_ref)

    opt = Muon(
        [{"params": [w_per_head], "num_heads": num_heads}],
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        nesterov=nesterov,
        ns_steps=ns_steps,
        adjust_lr_fn=adjust_lr_fn,
    )
    ns_coeffs = opt.param_groups[0]["ns_coefficients"]
    eps = opt.param_groups[0]["eps"]
    expected_lr = (
        lr * math.sqrt(head_dim / d_in)
        if adjust_lr_fn == "original"
        else lr * 0.2 * math.sqrt(max(head_dim, d_in))
    )
    assert _adjust_muon_lr(lr, adjust_lr_fn, w_ref.shape, num_heads) == pytest.approx(expected_lr)

    for _ in range(3):
        grad = torch.randn_like(w_ref)
        w_per_head.grad = grad.clone()
        opt.step()

        # Reference: exact same momentum update, independent NS per head slice.
        buf_ref.lerp_(grad, 1.0 - momentum)
        raw = grad.lerp(buf_ref, momentum) if nesterov else buf_ref
        head_updates = [
            _newton_schulz(
                raw[h * head_dim : (h + 1) * head_dim].bfloat16().unsqueeze(0),
                ns_coeffs,
                ns_steps,
                eps,
            ).squeeze(0)
            for h in range(num_heads)
        ]
        update_ref = torch.cat(head_updates, dim=0)
        w_ref.mul_(1.0 - lr * weight_decay)
        w_ref.add_(update_ref, alpha=-expected_lr)

        torch.testing.assert_close(w_per_head.detach(), w_ref, atol=1e-6, rtol=1e-6)


def test_muon_per_head_equalizes_head_update_norms_under_skewed_gradients() -> None:
    """A dominant head sharing the same input subspace no longer starves quiet heads."""
    torch.manual_seed(11)
    num_heads, head_dim, d_in = 4, 16, 64
    w0 = torch.randn(num_heads * head_dim, d_in)
    # Realistic backprop gradient G = delta @ X^T where all heads read the same input X,
    # and head 0 has 100x larger gradient magnitude than heads 1..3.
    x = torch.randn(d_in, head_dim)
    delta = torch.randn(num_heads * head_dim, head_dim)
    delta[:head_dim] *= 100.0
    grad = delta @ x.T

    w_whole = torch.nn.Parameter(w0.clone())
    w_whole.grad = grad.clone()
    Muon([w_whole], lr=0.01, weight_decay=0.0, adjust_lr_fn="original").step()
    delta_whole = (w0 - w_whole.detach()).reshape(num_heads, head_dim, d_in)
    whole_norms = delta_whole.flatten(1).norm(dim=1)
    # Whole-matrix Muon concentrates the update into head 0 (starving quiet heads).
    assert whole_norms[0] > 5.0 * whole_norms[1]

    w_ph = torch.nn.Parameter(w0.clone())
    w_ph.grad = grad.clone()
    Muon(
        [{"params": [w_ph], "num_heads": num_heads}],
        lr=0.01,
        weight_decay=0.0,
        adjust_lr_fn="original",
    ).step()
    delta_ph = (w0 - w_ph.detach()).reshape(num_heads, head_dim, d_in)
    ph_norms = delta_ph.flatten(1).norm(dim=1)
    # Per-Head Muon gives every head equalized Frobenius update norm.
    assert (ph_norms.max() / ph_norms.min()).item() < 1.15


def test_muon_per_head_passes_mup_width_coord_check() -> None:
    """μP width-transfer oracle holds for Per-Head Muon (Q/K/V update_rms stays O(1))."""
    torch.manual_seed(0)
    batch = {
        "input_ids": torch.randint(4, 24, (4, 32)),
        "attention_mask": torch.ones(4, 32, dtype=torch.long),
        "labels": torch.randint(4, 24, (4, 32)),
    }

    def build_cfg(width: int) -> OplmModelConfig:
        return OplmModelConfig(
            hidden_size=width,
            num_attention_heads=width // 64,
            head_dim=64,
            num_hidden_layers=2,
            max_position_embeddings=64,
            mup_enable=True,
            mup_base_width=128,
            norm_strategy="sandwich",
            attn_output_gate="sigmoid",
            value_residual="learnable",
        )

    train_cfg = TrainConfig(
        optimizer="muon",
        lr=0.0063,
        muon_adjust_lr_fn="original",
        muon_per_head=True,
        adamw_lr_mult=0.333,
    )
    df = coord_check(
        build_cfg,
        [128, 256, 512],
        batch,
        steps=3,
        seed=0,
        scaling="width",
        device="cpu",
        train_cfg=train_cfg,
    )
    summary = summarize_coord_check(df, growth_flag=2.0)
    assert summary.passed, summary.failures
    for row in summary.rows:
        if row.module.endswith(("q_proj", "k_proj", "v_proj")):
            assert 0.75 <= row.update_ratio <= 1.35, (row.module, row.update_ratio)


@pytest.mark.slow
def test_muon_per_head_e2e_train_and_resume(training_parquet: Path, tmp_path: Path) -> None:
    from oplm.training.trainer import Trainer

    cfg1 = tiny_train_cfg(
        tmp_path / "run",
        training_parquet,
        max_steps=4,
        optimizer="muon",
        lr=1e-2,
        save_every=2,
        log_every=1,
    )
    cfg1.train = replace(cfg1.train, muon_adjust_lr_fn="original", muon_per_head=True)
    cb1 = FullRecordingCallback()
    Trainer(cfg1, callbacks=[cb1]).train()
    assert len(cb1.train_logs) == 4
    assert all(math.isfinite(m["train/loss"]) for _, m in cb1.train_logs)

    # Resume from checkpoint-2 finishes steps 3..4 cleanly.
    cfg2 = tiny_train_cfg(
        tmp_path / "resumed",
        training_parquet,
        max_steps=4,
        optimizer="muon",
        lr=1e-2,
        log_every=1,
        resume_from=str(tmp_path / "run" / "checkpoint-2"),
    )
    cfg2.train = replace(cfg2.train, muon_adjust_lr_fn="original", muon_per_head=True)
    cb2 = FullRecordingCallback()
    Trainer(cfg2, callbacks=[cb2]).train()
    assert [step for step, _ in cb2.train_logs] == [3, 4]
    assert all(math.isfinite(m["train/loss"]) for _, m in cb2.train_logs)
