"""Tests for oplm.inference helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from oplm.config import OplmConfig, load_config
from oplm.inference import load_model_for_inference
from oplm.model import OplmConfig as ModelConfig
from oplm.model import OplmForMaskedLM

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _save_tiny_hf_model(tmp_path: Path) -> tuple[Path, OplmConfig]:
    cfg = load_config([])
    cfg.model = ModelConfig(
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        num_hidden_layers=2,
        max_position_embeddings=64,
        value_residual="learnable",
    )
    model = OplmForMaskedLM(cfg.model).eval()
    hf_dir = tmp_path / "hf"
    model.save_pretrained(hf_dir)
    return hf_dir, cfg


def test_load_model_for_inference_dtype_and_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_model_for_inference supports optional dtype casting (e.g. bf16) and torch.compile."""
    import oplm.inference as inference_mod

    hf_dir, cfg = _save_tiny_hf_model(tmp_path)

    model_bf16 = load_model_for_inference(hf_dir, cfg, device="cpu", dtype=torch.bfloat16)
    assert next(model_bf16.parameters()).dtype == torch.bfloat16
    x = torch.tensor([[0, 5, 6, 7, 2]], dtype=torch.long)
    mask = torch.ones_like(x)
    with torch.no_grad():
        logits = model_bf16(input_ids=x, attention_mask=mask).logits
    assert torch.isfinite(logits).all()

    compile_calls: list[dict[str, object]] = []

    def _fake_compile(mod, **kwargs):
        compile_calls.append(kwargs)
        return mod

    monkeypatch.setattr(inference_mod.torch, "compile", _fake_compile)
    load_model_for_inference(hf_dir, cfg, device="cpu", dtype=torch.bfloat16, compile=True)
    assert compile_calls == [{"dynamic": True}]
