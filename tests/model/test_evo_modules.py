"""Unit tests for OPLM.evo config fields, conditioning modules, and CTMC rate head."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from oplm.model import OplmConfig, OplmModel
from oplm.model.evo_modules import (
    EVO_AA_ORDER,
    EVO_AA_TO_INDEX,
    EVO_AA_TOKEN_IDS,
    EvoBlockModulator,
    EvoConditioner,
    EvoCTMCHead,
    EvoRateOutputs,
    inverse_softplus,
)
from oplm.model.modeling_oplm import OplmMLMHead
from oplm.model.tokenization_oplm import VOCAB


def test_oplm_config_evo_defaults_and_validation() -> None:
    cfg = OplmConfig()
    assert cfg.evo_enabled is False
    assert cfg.evo_cond_dim == 128
    assert cfg.evo_t_min == 0.005
    assert cfg.evo_t_max == 2.5
    assert cfg.evo_prior_sub_rate == 0.5
    assert cfg.evo_prior_indel_rate == 0.05
    assert cfg.evo_max_rate == 500.0

    # Serialization round-trip preserves evo fields.
    cfg_evo = OplmConfig(
        evo_enabled=True,
        evo_cond_dim=64,
        evo_t_min=0.01,
        evo_t_max=3.0,
        evo_prior_sub_rate=0.4,
        evo_prior_indel_rate=0.02,
        evo_max_rate=250.0,
    )
    restored = OplmConfig.from_dict(cfg_evo.to_dict())
    assert restored.evo_enabled is True
    assert restored.evo_cond_dim == 64
    assert restored.evo_t_min == 0.01
    assert restored.evo_t_max == 3.0
    assert restored.evo_prior_sub_rate == 0.4
    assert restored.evo_prior_indel_rate == 0.02
    assert restored.evo_max_rate == 250.0

    with pytest.raises(ValueError):
        OplmConfig(evo_enabled=True, evo_cond_dim=0)
    with pytest.raises(ValueError):
        OplmConfig(evo_enabled=True, evo_t_min=0.0)
    with pytest.raises(ValueError):
        OplmConfig(evo_enabled=True, evo_t_min=1.0, evo_t_max=0.5)
    with pytest.raises(ValueError):
        OplmConfig(evo_enabled=True, evo_t_min=1.0, evo_t_max=1.0)
    with pytest.raises(ValueError):
        OplmConfig(evo_enabled=True, evo_prior_sub_rate=0.0)
    with pytest.raises(ValueError):
        OplmConfig(evo_enabled=True, evo_prior_indel_rate=-0.1)
    with pytest.raises(ValueError):
        OplmConfig(evo_enabled=True, evo_max_rate=0.0)
    with pytest.raises(ValueError):
        OplmConfig(evo_enabled=True, evo_max_rate=float("inf"))


def test_evo_aa_constants_match_tokenizer_vocab() -> None:
    assert EVO_AA_ORDER == "LAGVSERTIDPKQNFYMHWC"
    assert len(EVO_AA_ORDER) == 20
    assert tuple(range(4, 24)) == EVO_AA_TOKEN_IDS
    assert {aa: idx for idx, aa in enumerate(EVO_AA_ORDER)} == EVO_AA_TO_INDEX
    for idx, aa in enumerate(EVO_AA_ORDER):
        assert VOCAB[aa] == EVO_AA_TOKEN_IDS[idx]


@pytest.mark.parametrize("y", [0.005, 0.05, 0.5, 5.0, 40.0])
def test_inverse_softplus_roundtrip(y: float) -> None:
    x = inverse_softplus(y)
    recovered = F.softplus(torch.tensor(x, dtype=torch.float64)).item()
    assert math.isclose(recovered, y, rel_tol=1e-6, abs_tol=1e-6)


def test_inverse_softplus_rejects_nonpositive() -> None:
    with pytest.raises(ValueError):
        inverse_softplus(0.0)
    with pytest.raises(ValueError):
        inverse_softplus(-1.0)


def test_evo_block_modulator_is_exact_identity_at_init() -> None:
    mod = EvoBlockModulator(cond_dim=128, hidden_size=64)
    assert mod.down.in_features == 128
    assert mod.down.out_features == 64
    assert mod.down.bias is None
    assert mod.proj.in_features == 64
    assert mod.proj.out_features == 4 * 64
    assert mod.proj.bias is not None
    assert getattr(mod.proj, "_init_zero", False) is True

    cond = torch.randn(2, 10, 128)
    s_a, b_a, s_f, b_f = mod(cond)
    assert all(torch.equal(t, torch.zeros(2, 10, 64)) for t in (s_a, b_a, s_f, b_f))


def test_evo_block_modulator_param_overhead_at_170m() -> None:
    cfg = OplmConfig(hidden_size=768, num_attention_heads=12, num_hidden_layers=24)
    base_model = OplmModel(cfg)
    base_params = sum(p.numel() for p in base_model.parameters())

    mod = EvoBlockModulator(cond_dim=cfg.evo_cond_dim, hidden_size=cfg.hidden_size, rank=64)
    mod_params_all_layers = cfg.num_hidden_layers * sum(p.numel() for p in mod.parameters())
    assert mod_params_all_layers / base_params < 0.03


def test_evo_conditioner_distinguishes_null_budget_from_zero_indel_budget() -> None:
    cond_mod = EvoConditioner(cond_dim=128)
    t = torch.full((1, 8), 0.3)
    c_null = cond_mod(t, indel_budget=torch.zeros(1, 8), has_indel_budget=torch.zeros(1, 8))
    c_zero = cond_mod(t, indel_budget=torch.zeros(1, 8), has_indel_budget=torch.ones(1, 8))
    assert c_null.shape == (1, 8, 128)
    assert not torch.allclose(c_null, c_zero)

    # Default omitted budgets match explicit has_*_budget=0.
    c_omitted = cond_mod(t)
    assert torch.allclose(c_omitted, c_null)

    # Distinct times produce distinct conditioning vectors even outside [t_min, t_max] clamping.
    c_short = cond_mod(torch.full((1, 8), 0.01))
    c_deep = cond_mod(torch.full((1, 8), 2.0))
    assert not torch.allclose(c_short, c_deep)

    # Backward pass populates gradients on both null embeddings.
    loss = (cond_mod(t) + cond_mod(t, sub_budget=torch.ones(1, 8))).sum()
    loss.backward()
    assert cond_mod.null_sub_embed.grad is not None
    assert cond_mod.null_indel_embed.grad is not None


def test_evo_ctmc_head_prior_biases_self_masking_and_rate_clamps() -> None:
    cfg = OplmConfig(hidden_size=64, num_attention_heads=4, vocab_size=33, evo_enabled=True)
    head = EvoCTMCHead(cfg)
    assert head.aa_token_ids == EVO_AA_TOKEN_IDS

    # Zero hidden states -> rates equal exact priors (0.5 sub, 0.05 del/ins).
    h = torch.zeros(1, 6, 64)
    logits = torch.zeros(1, 6, 33)
    ids = torch.tensor([[0, 4, 5, 6, 24, 2]])  # <cls>, L, A, G, X, <eos>
    out = head(h, logits, ids)
    assert isinstance(out, EvoRateOutputs)
    assert out.sub_rate.dtype == torch.float32
    assert out.del_rate.dtype == torch.float32
    assert out.ins_rate.dtype == torch.float32
    assert out.sub_log_probs.dtype == torch.float32
    assert out.ins_log_probs.dtype == torch.float32
    assert out.sub_rate.shape == (1, 6)
    assert out.sub_log_probs.shape == (1, 6, 20)
    assert out.ins_log_probs.shape == (1, 6, 20)

    assert torch.allclose(out.sub_rate, torch.full((1, 6), 0.5), atol=1e-4)
    assert torch.allclose(out.del_rate, torch.full((1, 6), 0.05), atol=1e-4)
    assert torch.allclose(out.ins_rate, torch.full((1, 6), 0.05), atol=1e-4)

    # Self-substitution at residue position 1 (token id 4 -> aa index 0) is masked out (-inf).
    assert math.isinf(out.sub_log_probs[0, 1, 0].item()) and out.sub_log_probs[0, 1, 0].item() < 0
    assert torch.allclose(out.sub_log_probs[0, 1].exp().sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(out.ins_log_probs[0, 1].exp().sum(), torch.tensor(1.0), atol=1e-5)

    # Non-AA tokens (<cls>=0, X=24, <eos>=2) have no masked AA and remain finite.
    assert torch.isfinite(out.sub_log_probs[0, 0]).all()
    assert torch.isfinite(out.sub_log_probs[0, 4]).all()
    assert torch.isfinite(out.sub_log_probs[0, 5]).all()

    # Extreme projection weights/inputs stay clamped within [1e-5, 500.0].
    with torch.no_grad():
        head.sub_rate_proj.weight.fill_(10.0)
        head.del_rate_proj.weight.fill_(-10.0)
    out_hi = head(torch.full((1, 6, 64), 1e2), logits, ids)
    assert (out_hi.sub_rate <= 500.0).all() and (out_hi.sub_rate >= 1e-5).all()
    assert (out_hi.del_rate <= 500.0).all() and (out_hi.del_rate >= 1e-5).all()
    assert torch.allclose(out_hi.sub_rate, torch.full((1, 6), 500.0))
    assert torch.allclose(out_hi.del_rate, torch.full((1, 6), 1e-5))


def test_evo_ctmc_head_warm_start_reset_biases_and_tags() -> None:
    torch.manual_seed(7)
    cfg = OplmConfig(
        hidden_size=64,
        num_attention_heads=4,
        vocab_size=33,
        evo_enabled=True,
        mup_enable=True,
        mup_base_width=32,
        mup_output_mult=1.5,
    )
    lm_head = OplmMLMHead(cfg)
    with torch.no_grad():
        lm_head.dense.weight.normal_(std=0.1)
        lm_head.dense.bias.normal_(std=0.1)
        lm_head.norm.weight.uniform_(0.5, 1.5)
        lm_head.norm.bias.normal_(std=0.1)
        lm_head.decoder.weight.normal_(std=0.1)
        lm_head.decoder.bias.normal_(std=0.1)

    head = EvoCTMCHead(cfg)
    for proj, expected_prior in (
        (head.sub_rate_proj, cfg.evo_prior_sub_rate),
        (head.del_rate_proj, cfg.evo_prior_indel_rate),
        (head.ins_rate_proj, cfg.evo_prior_indel_rate),
    ):
        assert getattr(proj, "_init_zero", False) is True
        assert getattr(proj, "_is_readout", False) is True
        assert math.isclose(proj._init_bias, inverse_softplus(expected_prior))
    assert getattr(head.ins_decoder, "_is_readout", False) is True

    head.warm_start_from_mlm_head(lm_head)
    aa_idx = torch.tensor(EVO_AA_TOKEN_IDS, dtype=torch.long)
    assert torch.equal(head.ins_dense.weight, lm_head.dense.weight)
    assert torch.equal(head.ins_dense.bias, lm_head.dense.bias)
    assert torch.equal(head.ins_norm.weight, lm_head.norm.weight)
    assert torch.equal(head.ins_norm.bias, lm_head.norm.bias)
    assert torch.equal(head.ins_decoder.weight, lm_head.decoder.weight[aa_idx])
    assert torch.equal(head.ins_decoder.bias, lm_head.decoder.bias[aa_idx])

    # Warm-started insertion distribution matches lm_head logits restricted to canonical AAs.
    h = torch.randn(2, 5, 64)
    lm_logits = lm_head(h)
    ids = torch.full((2, 5), 4, dtype=torch.long)
    out = head(h, lm_logits, ids)
    expected_ins_log_probs = F.log_softmax(lm_logits[..., aa_idx].float(), dim=-1)
    torch.testing.assert_close(out.ins_log_probs, expected_ins_log_probs, atol=1e-5, rtol=1e-5)

    # Simulating post_init zeroing biases then calling reset_rate_biases() restores priors.
    with torch.no_grad():
        head.sub_rate_proj.bias.zero_()
        head.del_rate_proj.bias.zero_()
        head.ins_rate_proj.bias.zero_()
    head.reset_rate_biases()
    out_reset = head(torch.zeros(1, 3, 64), torch.zeros(1, 3, 33), torch.full((1, 3), 4))
    assert torch.allclose(out_reset.sub_rate, torch.full((1, 3), 0.5), atol=1e-4)
    assert torch.allclose(out_reset.del_rate, torch.full((1, 3), 0.05), atol=1e-4)
    assert torch.allclose(out_reset.ins_rate, torch.full((1, 3), 0.05), atol=1e-4)


def test_evo_modules_bfloat16_and_rmsnorm_warm_start() -> None:
    cfg = OplmConfig(
        hidden_size=64,
        num_attention_heads=4,
        norm_type="rmsnorm",
        mlm_head_activation="silu",
        evo_enabled=True,
    )
    cond_mod = EvoConditioner(
        cond_dim=cfg.evo_cond_dim,
        norm_type=cfg.norm_type,
        norm_eps=cfg.norm_eps,
    ).to(dtype=torch.bfloat16)
    mod = EvoBlockModulator(cond_dim=cfg.evo_cond_dim, hidden_size=cfg.hidden_size).to(
        dtype=torch.bfloat16
    )
    lm_head = OplmMLMHead(cfg).to(dtype=torch.bfloat16)
    head = EvoCTMCHead(cfg).to(dtype=torch.bfloat16)
    head.warm_start_from_mlm_head(lm_head)

    t = torch.full((2, 6), 0.25)
    cond = cond_mod(t)
    assert cond.dtype == torch.bfloat16
    s_a, b_a, s_f, b_f = mod(cond)
    assert all(x.dtype == torch.bfloat16 for x in (s_a, b_a, s_f, b_f))

    h = torch.randn(2, 6, 64, dtype=torch.bfloat16)
    lm_logits = lm_head(h)
    ids = torch.full((2, 6), 5, dtype=torch.long)
    out = head(h, lm_logits, ids)
    assert out.sub_rate.dtype == torch.float32
    assert out.sub_log_probs.dtype == torch.float32
    assert out.del_rate.dtype == torch.float32
    assert out.ins_rate.dtype == torch.float32
    assert out.ins_log_probs.dtype == torch.float32


def test_evo_ctmc_head_rejects_invalid_aa_token_ids() -> None:
    cfg = OplmConfig(hidden_size=64, num_attention_heads=4, vocab_size=33, evo_enabled=True)
    with pytest.raises(ValueError):
        EvoCTMCHead(cfg, aa_token_ids=(4, 5, 6))
    with pytest.raises(ValueError):
        EvoCTMCHead(cfg, aa_token_ids=(4,) * 20)
    with pytest.raises(ValueError):
        EvoCTMCHead(cfg, aa_token_ids=tuple(range(20, 40)))


def test_evo_ctmc_head_meta_to_empty_rebuilds_lookup_tables() -> None:
    cfg = OplmConfig(hidden_size=32, num_attention_heads=4, vocab_size=33, evo_enabled=True)
    ref = EvoCTMCHead(cfg)
    assert ref._tables_initialized is True
    assert ref.state_dict()["_aa_token_ids"].dtype == torch.long
    assert ref.state_dict()["_token_to_aa_idx"].dtype == torch.long

    with torch.device("meta"):
        meta_head = EvoCTMCHead(cfg)
    assert meta_head._aa_token_ids.is_meta
    assert meta_head._tables_initialized is False

    meta_head.to_empty(device="cpu")
    assert meta_head._tables_initialized is False
    # Simulate uninitialized memory left by to_empty() on both buffers.
    with torch.no_grad():
        meta_head._aa_token_ids.fill_(999999)
        meta_head._token_to_aa_idx.fill_(999999)
        for name, param in meta_head.named_parameters():
            if "weight" in name:
                param.fill_(1.0 if "norm" in name else 0.0)
            else:
                param.zero_()
    meta_head.reset_rate_biases()

    h = torch.randn(2, 5, 32)
    lm_logits = torch.randn(2, 5, 33)
    ids = torch.tensor([[0, 4, 5, 24, 2], [0, 10, 11, 12, 2]])

    with torch.no_grad():
        for name, param in ref.named_parameters():
            if "weight" in name:
                param.fill_(1.0 if "norm" in name else 0.0)
            else:
                param.zero_()
        ref.reset_rate_biases()

        got = meta_head(h, lm_logits, ids)
        expected = ref(h, lm_logits, ids)

    assert meta_head._tables_initialized is True
    assert torch.equal(meta_head._aa_token_ids, ref._aa_token_ids)
    assert torch.equal(meta_head._token_to_aa_idx, ref._token_to_aa_idx)
    torch.testing.assert_close(got.sub_rate, expected.sub_rate)
    torch.testing.assert_close(got.sub_log_probs, expected.sub_log_probs)
    torch.testing.assert_close(got.ins_log_probs, expected.ins_log_probs)

    # warm_start_from_mlm_head on a freshly to_empty() module also rebuilds lookup tables safely.
    with torch.device("meta"):
        warm_head = EvoCTMCHead(cfg)
    warm_head.to_empty(device="cpu")
    with torch.no_grad():
        warm_head._aa_token_ids.fill_(999999)
        warm_head._token_to_aa_idx.fill_(999999)
    lm_head = OplmMLMHead(cfg)
    warm_head.warm_start_from_mlm_head(lm_head)
    assert warm_head._tables_initialized is True
    assert torch.equal(warm_head._aa_token_ids, ref._aa_token_ids)
    assert torch.equal(warm_head.ins_decoder.weight, lm_head.decoder.weight[ref._aa_token_ids])
