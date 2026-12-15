"""Integration tests for dual-mode OPLM.evo model wiring, init_from, and optimizer routing."""

from __future__ import annotations

import math
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers.modeling_outputs import MaskedLMOutput

import oplm  # noqa: F401
from oplm.config import TrainConfig
from oplm.model import OplmConfig, OplmForMaskedLM
from oplm.model.evo_modules import EVO_AA_TOKEN_IDS, EvoRateOutputs, inverse_softplus
from oplm.model.modeling_oplm import OplmEvoOutput, OplmMaskedLMOutput
from oplm.model.tokenization_oplm import OplmTokenizerFast
from oplm.training.initialization import (
    _allowed_new_evo_keys,
    load_initial_model,
    validate_initialization_config,
)
from oplm.training.mup import mup_lr_multiplier
from oplm.training.optim import build_optimizers, partition_optimizer_params

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_dual_mode_bit_exact_when_evo_time_none_and_zero_shock_on_init_from(
    tmp_path: Path, tie_word_embeddings: bool
) -> None:
    torch.manual_seed(0)
    base_cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        norm_strategy="pre",
        tie_word_embeddings=tie_word_embeddings,
    )
    base = OplmForMaskedLM(base_cfg).eval()
    base.save_pretrained(tmp_path / "base")

    evo_cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        norm_strategy="pre",
        tie_word_embeddings=tie_word_embeddings,
        evo_enabled=True,
    )
    evo = load_initial_model(tmp_path / "base", evo_cfg).eval()
    assert (evo.get_input_embeddings().weight is evo.get_output_embeddings().weight) == (
        tie_word_embeddings
    )

    ids = torch.tensor([[0, 4, 5, 6, 7, 8, 2]])
    mask = torch.ones_like(ids)
    with torch.no_grad():
        base_out = base(input_ids=ids, attention_mask=mask)
        evo_none_out = evo(input_ids=ids, attention_mask=mask)
        evo_qk_out = evo(input_ids=ids, attention_mask=mask, return_qk_layers=(0, 1))
        evo_rates_only = evo(input_ids=ids, attention_mask=mask, return_evo_rates=True)
        evo_t_out = evo(
            input_ids=ids,
            attention_mask=mask,
            evo_time=torch.full((1, 7), 0.5),
            locked_mask=torch.tensor([[0, 1, 0, 0, 0, 0, 0]]),
            return_qk_layers=(0, 1),
        )

    assert type(evo_none_out) is MaskedLMOutput
    assert type(evo_qk_out) is OplmMaskedLMOutput
    assert type(evo_rates_only) is OplmEvoOutput
    assert type(evo_t_out) is OplmEvoOutput
    assert isinstance(evo_t_out, OplmMaskedLMOutput)
    assert isinstance(evo_t_out, MaskedLMOutput)
    assert torch.equal(base_out.logits, evo_none_out.logits)
    assert torch.equal(base_out.logits, evo_qk_out.logits)
    assert torch.equal(base_out.logits, evo_rates_only.logits)
    assert torch.allclose(base_out.logits, evo_t_out.logits, atol=1e-6)
    assert evo_t_out.qk_states is not None and len(evo_t_out.qk_states) == 2
    assert isinstance(evo_t_out.evo_rates, EvoRateOutputs)
    assert isinstance(evo_rates_only.evo_rates, EvoRateOutputs)
    assert torch.allclose(evo_t_out.evo_rates.sub_rate, torch.full((1, 7), 0.5), atol=1e-4)
    assert torch.allclose(evo_t_out.evo_rates.del_rate, torch.full((1, 7), 0.05), atol=1e-4)
    assert torch.allclose(evo_t_out.evo_rates.ins_rate, torch.full((1, 7), 0.05), atol=1e-4)

    aa_idx = torch.tensor(EVO_AA_TOKEN_IDS, dtype=torch.long)
    expected_ins_log_probs = F.log_softmax(base_out.logits[..., aa_idx].float(), dim=-1)
    torch.testing.assert_close(
        evo_t_out.evo_rates.ins_log_probs, expected_ins_log_probs, atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("packed_attention", ["sdpa", "varlen"])
def test_packed_varlen_evo_matches_unpacked_per_segment(packed_attention: str) -> None:
    torch.manual_seed(3)
    cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        norm_strategy="pre",
        evo_enabled=True,
        packed_attention=packed_attention,
    )
    model = OplmForMaskedLM(cfg).eval()
    with torch.no_grad():
        for layer in model.oplm.backbone.layers:
            layer.evo_film.proj.weight.normal_(0.0, 0.05)
            layer.evo_film.proj.bias.normal_(0.0, 0.02)
        model.oplm.backbone.evo_lock_embed.normal_(0.0, 0.1)
        model.evo_head.sub_rate_proj.weight.normal_(0.0, 0.05)
        model.evo_head.ins_rate_proj.weight.normal_(0.0, 0.05)

    seqs = [
        torch.tensor([0, 4, 5, 6, 2]),
        torch.tensor([0, 7, 8, 9, 10, 2]),
        torch.tensor([0, 11, 12, 2]),
    ]
    times = [0.05, 0.45, 1.80]
    sub_budgets = [0.2, 0.0, 0.5]
    has_sub = [1.0, 0.0, 1.0]
    indel_budgets = [0.0, 0.0, 0.3]
    has_indel = [1.0, 0.0, 1.0]
    locks = [
        torch.tensor([0, 1, 0, 0, 0]),
        torch.tensor([0, 0, 1, 1, 0, 0]),
        torch.tensor([0, 0, 0, 0]),
    ]

    unpacked_sub_rates: list[torch.Tensor] = []
    unpacked_ins_rates: list[torch.Tensor] = []
    unpacked_sub_lp: list[torch.Tensor] = []
    with torch.no_grad():
        for seg_idx, seq in enumerate(seqs):
            n = seq.numel()
            out = model(
                input_ids=seq[None],
                attention_mask=torch.ones(1, n, dtype=torch.long),
                evo_time=torch.full((1, n), times[seg_idx]),
                sub_budget=torch.full((1, n), sub_budgets[seg_idx]),
                has_sub_budget=torch.full((1, n), has_sub[seg_idx]),
                indel_budget=torch.full((1, n), indel_budgets[seg_idx]),
                has_indel_budget=torch.full((1, n), has_indel[seg_idx]),
                locked_mask=locks[seg_idx][None],
            )
            assert out.evo_rates is not None
            unpacked_sub_rates.append(out.evo_rates.sub_rate[0])
            unpacked_ins_rates.append(out.evo_rates.ins_rate[0])
            unpacked_sub_lp.append(out.evo_rates.sub_log_probs[0])

        pad = 2
        total = sum(s.numel() for s in seqs)
        packed_ids = torch.cat([*seqs, torch.ones(pad, dtype=torch.long)])[None]
        packed_mask = torch.cat([torch.ones(total), torch.zeros(pad)]).long()[None]
        segment_ids = torch.cat(
            [torch.full((s.numel(),), i + 1) for i, s in enumerate(seqs)]
            + [torch.zeros(pad, dtype=torch.long)]
        )[None]
        packed_time = torch.cat(
            [torch.full((s.numel(),), times[i]) for i, s in enumerate(seqs)] + [torch.ones(pad)]
        )[None]
        packed_sub_b = torch.cat(
            [torch.full((s.numel(),), sub_budgets[i]) for i, s in enumerate(seqs)]
            + [torch.zeros(pad)]
        )[None]
        packed_has_sub = torch.cat(
            [torch.full((s.numel(),), has_sub[i]) for i, s in enumerate(seqs)] + [torch.zeros(pad)]
        )[None]
        packed_indel_b = torch.cat(
            [torch.full((s.numel(),), indel_budgets[i]) for i, s in enumerate(seqs)]
            + [torch.zeros(pad)]
        )[None]
        packed_has_indel = torch.cat(
            [torch.full((s.numel(),), has_indel[i]) for i, s in enumerate(seqs)]
            + [torch.zeros(pad)]
        )[None]
        packed_locks = torch.cat([*locks, torch.zeros(pad, dtype=torch.long)])[None]

        packed_out = model(
            input_ids=packed_ids,
            attention_mask=packed_mask,
            segment_ids=segment_ids,
            evo_time=packed_time,
            sub_budget=packed_sub_b,
            has_sub_budget=packed_has_sub,
            indel_budget=packed_indel_b,
            has_indel_budget=packed_has_indel,
            locked_mask=packed_locks,
        )

    assert packed_out.evo_rates is not None
    packed_sub_rate = packed_out.evo_rates.sub_rate[0, :total]
    packed_ins_rate = packed_out.evo_rates.ins_rate[0, :total]
    packed_sub_lp = packed_out.evo_rates.sub_log_probs[0, :total]
    unpacked_sub_rate = torch.cat(unpacked_sub_rates)
    unpacked_ins_rate = torch.cat(unpacked_ins_rates)
    unpacked_sub_log_probs = torch.cat(unpacked_sub_lp)

    assert torch.allclose(packed_sub_rate, unpacked_sub_rate, atol=1e-5)
    assert torch.allclose(packed_ins_rate, unpacked_ins_rate, atol=1e-5)
    assert torch.allclose(packed_sub_lp, unpacked_sub_log_probs, atol=1e-5)


@pytest.mark.parametrize("norm_strategy", ["pre", "sandwich", "post_sdpa", "hybrid"])
@pytest.mark.parametrize("ckpt_mode", [None, "full", "selective"])
def test_norm_strategies_and_gradient_checkpointing(
    norm_strategy: str, ckpt_mode: str | None
) -> None:
    torch.manual_seed(5)
    base_cfg = OplmConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        norm_strategy=norm_strategy,
        evo_enabled=True,
    )
    ref_model = OplmForMaskedLM(base_cfg).train()
    with torch.no_grad():
        for layer in ref_model.oplm.backbone.layers:
            layer.evo_film.proj.weight.normal_(0.0, 0.05)
            layer.evo_film.proj.bias.normal_(0.0, 0.02)
        ref_model.oplm.backbone.evo_lock_embed.normal_(0.0, 0.1)

    ckpt_model = OplmForMaskedLM(base_cfg).train()
    ckpt_model.load_state_dict(ref_model.state_dict())
    if ckpt_mode is not None:
        ckpt_model.gradient_checkpointing_enable({"mode": ckpt_mode})

    ids = torch.tensor([[0, 4, 5, 6, 7, 2], [0, 8, 9, 10, 2, 1]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]])
    evo_time = torch.full((2, 6), 0.35)
    locked = torch.tensor([[0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]])

    # Verify t=None parity even when FiLM is non-zero (FiLM bypassed completely).
    with torch.no_grad():
        plain_cfg = OplmConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            vocab_size=33,
            norm_strategy=norm_strategy,
            evo_enabled=False,
        )
        plain = OplmForMaskedLM(plain_cfg).eval()
        plain_sd = plain.state_dict()
        plain.load_state_dict({k: v for k, v in ref_model.state_dict().items() if k in plain_sd})
        ref_model.eval()
        assert torch.equal(
            plain(input_ids=ids, attention_mask=mask).logits,
            ref_model(input_ids=ids, attention_mask=mask).logits,
        )
        ref_model.train()

    def _run(m: OplmForMaskedLM) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        m.zero_grad(set_to_none=True)
        out = m(
            input_ids=ids,
            attention_mask=mask,
            evo_time=evo_time,
            sub_budget=torch.full((2, 6), 0.25),
            has_sub_budget=torch.ones(2, 6),
            locked_mask=locked,
        )
        assert out.evo_rates is not None
        loss = (
            out.logits.pow(2).mean()
            + out.evo_rates.sub_rate.mean()
            + out.evo_rates.del_rate.mean()
            + out.evo_rates.ins_rate.mean()
            - out.evo_rates.ins_log_probs.mean()
        )
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
        return out.logits.detach().clone(), out.evo_rates.sub_rate.detach().clone(), grads

    ref_logits, ref_rates, ref_grads = _run(ref_model)
    got_logits, got_rates, got_grads = _run(ckpt_model)

    torch.testing.assert_close(got_logits, ref_logits, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(got_rates, ref_rates, atol=1e-5, rtol=1e-4)
    assert got_grads.keys() == ref_grads.keys()
    for name in ref_grads:
        assert torch.isfinite(got_grads[name]).all(), f"non-finite grad on {name}"
        torch.testing.assert_close(got_grads[name], ref_grads[name], atol=1e-5, rtol=1e-4, msg=name)

    for key in (
        "oplm.backbone.evo_conditioner.fc1.weight",
        "oplm.backbone.evo_lock_embed",
        "oplm.backbone.layers.0.evo_film.down.weight",
        "oplm.backbone.layers.0.evo_film.proj.weight",
        "evo_head.sub_rate_proj.weight",
        "evo_head.ins_decoder.weight",
    ):
        assert got_grads[key].abs().sum().item() > 0.0, f"zero grad on {key}"


def test_evo_save_pretrained_roundtrip_and_optimizer_routing(tmp_path: Path) -> None:
    torch.manual_seed(9)
    cfg = OplmConfig(
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        evo_enabled=True,
        mup_enable=True,
        mup_base_width=512,
    )
    model = OplmForMaskedLM(cfg).eval()
    with torch.no_grad():
        for layer in model.oplm.backbone.layers:
            layer.evo_film.proj.weight.normal_(0.0, 0.05)
        model.oplm.backbone.evo_lock_embed.normal_(0.0, 0.1)

    model.save_pretrained(tmp_path / "evo_hf")
    assert (tmp_path / "evo_hf" / "evo_modules.py").is_file()

    reloaded = OplmForMaskedLM.from_pretrained(tmp_path / "evo_hf", local_files_only=True).eval()
    assert reloaded.config.evo_enabled is True
    for key, val in model.state_dict().items():
        assert torch.equal(val, reloaded.state_dict()[key]), key

    ids = torch.tensor([[0, 4, 5, 6, 7, 2]])
    mask = torch.ones_like(ids)
    t = torch.full((1, 6), 0.4)
    lock = torch.tensor([[0, 1, 0, 0, 0, 0]])
    with torch.no_grad():
        orig_out = model(input_ids=ids, attention_mask=mask, evo_time=t, locked_mask=lock)
        reload_out = reloaded(input_ids=ids, attention_mask=mask, evo_time=t, locked_mask=lock)
    assert orig_out.evo_rates is not None and reload_out.evo_rates is not None
    torch.testing.assert_close(orig_out.logits, reload_out.logits, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        orig_out.evo_rates.sub_rate, reload_out.evo_rates.sub_rate, atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        orig_out.evo_rates.sub_log_probs, reload_out.evo_rates.sub_log_probs, atol=1e-6, rtol=1e-6
    )

    # Prior biases preserved by post_init().
    assert math.isclose(
        model.evo_head.sub_rate_proj.bias.item(),
        inverse_softplus(cfg.evo_prior_sub_rate),
        rel_tol=1e-6,
    )
    assert math.isclose(
        model.evo_head.del_rate_proj.bias.item(),
        inverse_softplus(cfg.evo_prior_indel_rate),
        rel_tol=1e-6,
    )
    assert math.isclose(
        model.evo_head.ins_rate_proj.bias.item(),
        inverse_softplus(cfg.evo_prior_indel_rate),
        rel_tol=1e-6,
    )

    # μP readout suffixes, fixed-width evo_* exemptions & mup_lr_multiplier.
    m = cfg.mup_width_mult()
    assert m == 0.5
    params = dict(model.named_parameters())
    for readout_name in (
        "evo_head.ins_decoder.weight",
        "evo_head.sub_rate_proj.weight",
        "evo_head.del_rate_proj.weight",
        "evo_head.ins_rate_proj.weight",
        "oplm.backbone.evo_conditioner.sub_proj.weight",
        "oplm.backbone.evo_conditioner.indel_proj.weight",
        "oplm.backbone.evo_conditioner.fc1.weight",
        "oplm.backbone.evo_conditioner.fc2.weight",
        "oplm.backbone.layers.0.evo_film.down.weight",
        "oplm.backbone.layers.0.evo_film.proj.weight",
    ):
        assert mup_lr_multiplier(readout_name, params[readout_name], cfg) == 1.0, readout_name
    assert mup_lr_multiplier(
        "evo_head.ins_dense.weight", params["evo_head.ins_dense.weight"], cfg
    ) == pytest.approx(1.0 / m)

    # Lookup buffers are persistent so checkpoints carry them and init_from allows them.
    sd_keys = set(model.state_dict().keys())
    assert "evo_head._aa_token_ids" in sd_keys
    assert "evo_head._token_to_aa_idx" in sd_keys
    non_evo_cfg = OplmConfig(
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        evo_enabled=False,
        mup_enable=True,
        mup_base_width=512,
    )
    allowed_keys = _allowed_new_evo_keys(non_evo_cfg, cfg, model)
    assert "evo_head._aa_token_ids" in allowed_keys
    assert "evo_head._token_to_aa_idx" in allowed_keys

    # Optimizer routing: all evo_head.* and rank-1 (16, 1) budget projections stay on AdamW,
    # rate biases decay toward _init_bias, and evo_head_lr_mult scales all evo_* groups.
    train_cfg = TrainConfig(
        optimizer="muon",
        muon_adjust_lr_fn="original",
        lr=1e-2,
        weight_decay=0.01,
        weight_decay_to_init=0.1,
    )
    evo_mult = 2.0
    groups = partition_optimizer_params(model, train_cfg, evo_head_lr_mult=evo_mult)
    muon_ids = {id(p) for g in groups.muon_groups for p in g.params}
    for p in model.evo_head.parameters():
        assert id(p) not in muon_ids
    for proj_name in (
        "oplm.backbone.evo_conditioner.sub_proj.weight",
        "oplm.backbone.evo_conditioner.indel_proj.weight",
    ):
        assert id(params[proj_name]) not in muon_ids, proj_name

    adamw_by_id = {id(p): g for g in groups.adamw_groups for p in g.params}
    muon_by_id = {id(p): g for g in groups.muon_groups for p in g.params}

    for proj_name in (
        "oplm.backbone.evo_conditioner.sub_proj.weight",
        "oplm.backbone.evo_conditioner.indel_proj.weight",
    ):
        grp = adamw_by_id[id(params[proj_name])]
        assert grp.weight_decay == pytest.approx(train_cfg.weight_decay), proj_name
        assert grp.lr_mult == pytest.approx(1.0 * evo_mult), proj_name

    assert adamw_by_id[id(params["evo_head.sub_rate_proj.bias"])].decay_target == pytest.approx(
        inverse_softplus(cfg.evo_prior_sub_rate)
    )
    assert adamw_by_id[id(params["evo_head.del_rate_proj.bias"])].decay_target == pytest.approx(
        inverse_softplus(cfg.evo_prior_indel_rate)
    )
    assert adamw_by_id[id(params["evo_head.ins_rate_proj.bias"])].decay_target == pytest.approx(
        inverse_softplus(cfg.evo_prior_indel_rate)
    )
    assert adamw_by_id[id(params["evo_head.ins_decoder.weight"])].lr_mult == pytest.approx(
        1.0 * evo_mult
    )
    assert adamw_by_id[id(params["evo_head.ins_dense.weight"])].lr_mult == pytest.approx(
        (1.0 / m) * evo_mult
    )
    assert adamw_by_id[id(params["oplm.backbone.evo_lock_embed"])].lr_mult == pytest.approx(
        1.0 * evo_mult
    )
    assert adamw_by_id[id(params["oplm.backbone.evo_conditioner.fc1.bias"])].lr_mult == (
        pytest.approx(1.0 * evo_mult)
    )
    assert muon_by_id[id(params["oplm.backbone.layers.0.evo_film.proj.weight"])].lr_mult == (
        pytest.approx(1.0 * evo_mult)
    )
    assert muon_by_id[id(params["oplm.backbone.evo_conditioner.fc1.weight"])].lr_mult == (
        pytest.approx(1.0 * evo_mult)
    )
    assert muon_by_id[id(params["oplm.backbone.layers.0.attention.q_proj.weight"])].lr_mult == (
        pytest.approx(1.0)
    )
    assert adamw_by_id[id(params["lm_head.decoder.weight"])].lr_mult == pytest.approx(1.0)

    opts = build_optimizers(model, train_cfg, evo_head_lr_mult=evo_mult)
    assert len(opts) == 2

    def _opt_lr(param: torch.nn.Parameter) -> float:
        for opt in opts:
            for grp in opt.param_groups:
                if any(p is param for p in grp["params"]):
                    return float(grp["lr"])
        raise AssertionError("Parameter missing from optimizers")

    assert _opt_lr(params["evo_head.ins_decoder.weight"]) == pytest.approx(train_cfg.lr * evo_mult)
    assert _opt_lr(params["evo_head.ins_dense.weight"]) == pytest.approx(
        train_cfg.lr * evo_mult / m
    )
    assert _opt_lr(params["oplm.backbone.evo_conditioner.sub_proj.weight"]) == pytest.approx(
        train_cfg.lr * evo_mult
    )
    assert _opt_lr(params["oplm.backbone.evo_conditioner.indel_proj.weight"]) == pytest.approx(
        train_cfg.lr * evo_mult
    )
    assert _opt_lr(params["oplm.backbone.layers.0.evo_film.proj.weight"]) == pytest.approx(
        train_cfg.lr * evo_mult
    )
    assert _opt_lr(params["oplm.backbone.layers.0.attention.q_proj.weight"]) == pytest.approx(
        train_cfg.lr
    )

    # AdamW-only mode also applies evo_head_lr_mult across all evo_* params.
    adamw_cfg = TrainConfig(optimizer="adamw", lr=1e-2, weight_decay=0.01)
    (adamw_only,) = build_optimizers(model, adamw_cfg, evo_head_lr_mult=evo_mult)

    def _adamw_lr(param: torch.nn.Parameter) -> float:
        for grp in adamw_only.param_groups:
            if any(p is param for p in grp["params"]):
                return float(grp["lr"])
        raise AssertionError("Parameter missing from AdamW")

    assert _adamw_lr(params["evo_head.ins_decoder.weight"]) == pytest.approx(
        adamw_cfg.lr * evo_mult
    )
    assert _adamw_lr(params["evo_head.ins_dense.weight"]) == pytest.approx(
        adamw_cfg.lr * evo_mult / m
    )
    assert _adamw_lr(params["oplm.backbone.layers.0.evo_film.proj.weight"]) == pytest.approx(
        adamw_cfg.lr * evo_mult
    )
    for fixed_name in (
        "oplm.backbone.evo_conditioner.sub_proj.weight",
        "oplm.backbone.evo_conditioner.indel_proj.weight",
        "oplm.backbone.evo_conditioner.fc1.weight",
        "oplm.backbone.evo_conditioner.fc2.weight",
        "oplm.backbone.layers.0.evo_film.down.weight",
    ):
        assert _adamw_lr(params[fixed_name]) == pytest.approx(adamw_cfg.lr * evo_mult), fixed_name
    assert _adamw_lr(params["oplm.backbone.layers.0.attention.q_proj.weight"]) == pytest.approx(
        adamw_cfg.lr / m
    )


def test_evo_mup_fixed_width_init_and_base_width_noop() -> None:
    """Fixed-width evo_conditioner/evo_film linears keep std=initializer_range under μP."""

    def _build(hidden_size: int, mup_enable: bool) -> OplmForMaskedLM:
        torch.manual_seed(42)
        return OplmForMaskedLM(
            OplmConfig(
                hidden_size=hidden_size,
                num_hidden_layers=2,
                num_attention_heads=4,
                vocab_size=33,
                evo_enabled=True,
                mup_enable=mup_enable,
                mup_base_width=512,
            )
        )

    # At width 256 (m = 0.5), fixed-width evo_conditioner/evo_film weights equal μP-off weights
    # bit-for-bit, whereas hidden-fan-in ins_dense scales by 1/sqrt(m).
    mup_on = _build(256, True)
    mup_off = _build(256, False)
    on_p = dict(mup_on.named_parameters())
    off_p = dict(mup_off.named_parameters())
    for name in (
        "oplm.backbone.evo_conditioner.sub_proj.weight",
        "oplm.backbone.evo_conditioner.indel_proj.weight",
        "oplm.backbone.evo_conditioner.fc1.weight",
        "oplm.backbone.evo_conditioner.fc2.weight",
        "oplm.backbone.layers.0.evo_film.down.weight",
        "oplm.backbone.layers.0.evo_film.proj.weight",
        "evo_head.ins_decoder.weight",
    ):
        assert torch.equal(on_p[name], off_p[name]), name
    torch.testing.assert_close(
        on_p["evo_head.ins_dense.weight"],
        off_p["evo_head.ins_dense.weight"] / math.sqrt(0.5),
        rtol=1e-5,
        atol=1e-7,
    )

    # At base width 512 (m = 1.0), every parameter is bit-identical between μP on and off.
    base_on = _build(512, True)
    base_off = _build(512, False)
    for (n1, p1), (n2, p2) in zip(
        base_on.named_parameters(), base_off.named_parameters(), strict=True
    ):
        assert n1 == n2
        assert torch.equal(p1, p2), n1


def test_init_from_rejects_evo_true_to_false_and_cond_dim_change(tmp_path: Path) -> None:
    evo_cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        evo_enabled=True,
        evo_cond_dim=128,
    )
    evo = OplmForMaskedLM(evo_cfg)
    evo.save_pretrained(tmp_path / "evo")

    non_evo_cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        evo_enabled=False,
    )
    with pytest.raises(ValueError, match="evo_enabled"):
        validate_initialization_config(evo_cfg, non_evo_cfg)
    with pytest.raises(ValueError, match="evo_enabled"):
        load_initial_model(tmp_path / "evo", non_evo_cfg)

    changed_dim_cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        evo_enabled=True,
        evo_cond_dim=64,
    )
    with pytest.raises(ValueError, match="evo_cond_dim"):
        validate_initialization_config(evo_cfg, changed_dim_cfg)

    # Inactive evo fields ignored when both configs have evo_enabled=False.
    plain_a = OplmConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, evo_t_min=0.01)
    plain_b = OplmConfig(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=4, evo_cond_dim=256, evo_t_max=5.0
    )
    validate_initialization_config(plain_a, plain_b)


def test_direct_from_pretrained_non_evo_to_evo_and_missing_base_key_rejection(
    tmp_path: Path,
) -> None:
    torch.manual_seed(13)
    base_cfg = OplmConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4)
    base = OplmForMaskedLM(base_cfg).eval()
    base.save_pretrained(tmp_path / "base")

    evo_cfg = OplmConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, evo_enabled=True
    )
    direct = OplmForMaskedLM.from_pretrained(
        tmp_path / "base", config=evo_cfg, local_files_only=True
    ).eval()
    for name, p in direct.named_parameters():
        assert torch.isfinite(p).all(), f"non-finite param {name}"
    assert torch.equal(
        direct.oplm.backbone.evo_lock_embed,
        torch.zeros_like(direct.oplm.backbone.evo_lock_embed),
    )
    assert math.isclose(
        direct.evo_head.sub_rate_proj.bias.item(),
        inverse_softplus(evo_cfg.evo_prior_sub_rate),
        rel_tol=1e-6,
    )
    ids = torch.tensor([[0, 4, 5, 6, 2]])
    mask = torch.ones_like(ids)
    with torch.no_grad():
        out = direct(
            input_ids=ids,
            attention_mask=mask,
            evo_time=torch.full((1, 5), 0.3),
            locked_mask=torch.tensor([[0, 1, 0, 0, 0]]),
        )
        tuple_out = direct(
            input_ids=ids,
            attention_mask=mask,
            evo_time=torch.full((1, 5), 0.3),
            return_dict=False,
        )
    assert out.evo_rates is not None
    assert torch.isfinite(out.evo_rates.sub_rate).all()
    assert isinstance(tuple_out, tuple)
    assert isinstance(tuple_out[-1], EvoRateOutputs)

    # Corrupt base checkpoint (missing backbone key) must still fail even when evo_enabled=True.
    path = tmp_path / "base" / "model.safetensors"
    tensors = load_file(path)
    del tensors["oplm.backbone.layers.1.ffn.down_proj.weight"]
    save_file(tensors, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match=r"down_proj\.weight"):
        load_initial_model(tmp_path / "base", evo_cfg)


def test_evo_disabled_rejects_evo_forward_args() -> None:
    cfg = OplmConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, evo_enabled=False)
    model = OplmForMaskedLM(cfg).eval()
    ids = torch.tensor([[0, 4, 5, 2]])
    mask = torch.ones_like(ids)
    with pytest.raises(ValueError, match="evo_enabled"):
        model(input_ids=ids, attention_mask=mask, evo_time=torch.full((1, 4), 0.5))
    with pytest.raises(ValueError, match="evo_enabled"):
        model(input_ids=ids, attention_mask=mask, return_evo_rates=True)
    with pytest.raises(ValueError, match="evo_enabled"):
        model(input_ids=ids, attention_mask=mask, locked_mask=torch.zeros_like(ids))


def test_evo_remote_code_reload_in_subprocess(tmp_path: Path) -> None:
    torch.manual_seed(17)
    cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        evo_enabled=True,
    )
    model = OplmForMaskedLM(cfg).eval()
    tok = OplmTokenizerFast()
    model.save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    assert (tmp_path / "evo_modules.py").is_file()

    batch = tok("MEEPQ", return_tensors="pt")
    t = torch.full_like(batch["input_ids"], 0.4, dtype=torch.float32)
    with torch.no_grad():
        expected = model(**batch, evo_time=t)
    assert expected.evo_rates is not None
    torch.save(
        {
            "logits": expected.logits,
            "sub_rate": expected.evo_rates.sub_rate,
            "sub_log_probs": expected.evo_rates.sub_log_probs,
        },
        tmp_path / "expected.pt",
    )

    script = "\n".join(
        [
            "import sys, torch",
            "from transformers import AutoModelForMaskedLM, AutoTokenizer",
            "assert 'oplm' not in sys.modules",
            f"m = AutoModelForMaskedLM.from_pretrained({str(tmp_path)!r}, "
            "trust_remote_code=True).eval()",
            f"t = AutoTokenizer.from_pretrained({str(tmp_path)!r}, trust_remote_code=True)",
            "assert 'oplm' not in sys.modules",
            "b = t('MEEPQ', return_tensors='pt')",
            "evo_t = torch.full_like(b['input_ids'], 0.4, dtype=torch.float32)",
            "with torch.no_grad(): out = m(**b, evo_time=evo_t)",
            f"exp = torch.load({str(tmp_path / 'expected.pt')!r}, weights_only=True)",
            "torch.testing.assert_close(out.logits, exp['logits'], rtol=0, atol=0)",
            "torch.testing.assert_close(out.evo_rates.sub_rate, exp['sub_rate'], rtol=0, atol=0)",
            "torch.testing.assert_close("
            "out.evo_rates.sub_log_probs, exp['sub_log_probs'], rtol=0, atol=0)",
        ]
    )
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
