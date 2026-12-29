"""FoldConfig: ESMFold2-Fast defaults, derived widths, validation and save/load round-trip."""

from __future__ import annotations

import pytest

from oplm.fold.configuration_fold import FoldConfig


def test_defaults_match_the_released_fast_checkpoint() -> None:
    cfg = FoldConfig()
    assert (cfg.pair_width, cfg.token_width, cfg.atom_width) == (256, 768, 128)
    assert cfg.inputs_token_width == 384
    assert cfg.resolved_inputs_token_width == 384
    assert cfg.single_inputs_width == 417
    assert cfg.max_atoms_per_token == 24
    assert cfg.atom_feature_dim == 389
    assert cfg.relpos_feature_dim == 139
    assert (cfg.trunk_blocks, cfg.lm_encoder_blocks, cfg.coda_blocks) == (24, 4, 2)
    assert (cfg.diffusion_blocks, cfg.diffusion_heads, cfg.sigma_data) == (12, 16, 16.0)
    assert (cfg.distogram_bins, cfg.plddt_bins, cfg.pae_bins, cfg.pde_bins) == (64, 50, 64, 64)
    assert (cfg.confidence_dist_bins, cfg.confidence_min_dist, cfg.confidence_max_dist) == (
        39,
        3.25,
        50.75,
    )
    assert (cfg.inference_num_steps, cfg.inference_sigma_cap, cfg.gamma_0) == (14, 256.0, 0.8)
    assert (cfg.gamma_min, cfg.noise_scale, cfg.step_scale) == (1.0, 1.003, 1.5)
    assert (cfg.lm_hidden_size, cfg.lm_num_hidden_states) == (768, 25)
    assert cfg.model_type == "oplm_fold"
    # Modular v1 defaults
    assert cfg.trimul_hidden_width is None and cfg.resolved_trimul_hidden_width == 256
    assert cfg.trunk_block_type == "pair_only"
    assert (cfg.single_width, cfg.single_heads) == (384, 16)
    assert (cfg.tri_attn_heads, cfg.tri_attn_head_dim) == (4, 32)
    assert cfg.norm_type == "layernorm"
    assert cfg.dropout_mode == "row_shared"
    assert (cfg.pair_ffn_type, cfg.single_ffn_type, cfg.diffusion_ffn_type) == (
        "swiglu",
        "swiglu",
        "swiglu",
    )
    assert (cfg.recurrence_type, cfg.recurrence_distribution) == ("contractive", "poisson")
    assert cfg.use_lm is True and cfg.lm_mix_type == "static_softmax"
    assert cfg.input_atom_width is None and cfg.resolved_input_atom_width == 128
    assert cfg.input_atom_heads is None and cfg.resolved_input_atom_heads == 4
    assert cfg.diffusion_atom_width is None and cfg.resolved_diffusion_atom_width == 128
    assert cfg.atom_ffn_hidden_size is None and cfg.atom_attn_dtype == "bf16"
    assert cfg.edr_enabled is False
    assert (cfg.edr_sigma_threshold, cfg.edr_train_max_passes, cfg.edr_eval_passes) == (
        16.0,
        10,
        2,
    )
    assert cfg.confidence_enabled is True
    assert cfg.confidence_block_type == "pair_only"
    assert cfg.confidence_single_residual is True


def test_fold_config_decouples_atom_widths_heads_and_trimul_hidden() -> None:
    cfg = FoldConfig(
        pair_width=512,
        trimul_hidden_width=128,
        input_atom_width=128,
        input_atom_heads=4,
        diffusion_atom_width=512,
        diffusion_atom_heads=8,
        inputs_token_width=256,
        trunk_block_type="pairformer",
        recurrence_type="residual",
        edr_enabled=True,
    )
    assert cfg.resolved_trimul_hidden_width == 128
    assert cfg.resolved_input_atom_width == 128
    assert cfg.resolved_input_atom_heads == 4
    assert cfg.resolved_diffusion_atom_width == 512
    assert cfg.diffusion_atom_heads == 8
    assert cfg.inputs_token_width == 256
    assert cfg.resolved_inputs_token_width == 256
    assert cfg.single_inputs_width == 256 + 33
    assert cfg.max_atoms_per_token == 24


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("pair_width", 100, "multiple of 32"),
        ("token_width", 770, "divisible by diffusion_heads"),
        ("atom_width", 130, "divisible by atom_encoder_heads"),
        ("inputs_token_width", 0, "inputs_token_width"),
        ("trimul_hidden_width", 0, "trimul_hidden_width"),
        ("input_atom_width", 130, "divisible by"),
        ("input_atom_width", 64, "spatial_rope_pairs_per_axis"),
        ("diffusion_atom_width", 130, "divisible by"),
        ("diffusion_atom_width", 64, "spatial_rope_pairs_per_axis"),
        ("single_width", 0, "single_width"),
        ("single_heads", 0, "single_heads"),
        ("single_width", 385, "single_width"),
        ("tri_attn_heads", 0, "tri_attn_heads"),
        ("tri_attn_head_dim", 0, "tri_attn_head_dim"),
        ("atom_ffn_hidden_size", 0, "atom_ffn_hidden_size"),
        ("edr_sigma_threshold", 0.0, "edr_sigma_threshold"),
        ("edr_train_max_passes", 0, "edr_train_max_passes"),
        ("edr_eval_passes", 0, "edr_eval_passes"),
        ("trunk_block_type", "transformer", "trunk_block_type"),
        ("confidence_block_type", "transformer", "confidence_block_type"),
        ("norm_type", "groupnorm", "norm_type"),
        ("dropout_mode", "elementwise", "dropout_mode"),
        ("pair_ffn_type", "gelu", "pair_ffn_type"),
        ("single_ffn_type", "gelu", "single_ffn_type"),
        ("diffusion_ffn_type", "gelu", "diffusion_ffn_type"),
        ("moe_num_shared", -1, "moe_num_shared"),
        ("moe_num_shared", True, "moe_num_shared"),
        ("moe_num_shared", 1.5, "moe_num_shared"),
        ("moe_num_routed", 0, "moe_num_routed"),
        ("moe_num_routed", False, "moe_num_routed"),
        ("moe_top_k", 0, "moe_top_k"),
        ("moe_top_k", 9, "moe_top_k"),
        ("moe_top_k", True, "moe_top_k"),
        ("moe_expert_hidden_size", 0, "moe_expert_hidden_size"),
        ("moe_expert_hidden_size", True, "moe_expert_hidden_size"),
        ("moe_diversity_floor", 0.0, "moe_diversity_floor"),
        ("moe_diversity_floor", float("nan"), "moe_diversity_floor"),
        ("moe_diversity_floor", True, "moe_diversity_floor"),
        ("moe_bias_lr_global", -1e-3, "moe_bias_lr_global"),
        ("moe_bias_lr_global", float("inf"), "moe_bias_lr_global"),
        ("moe_bias_lr_global", False, "moe_bias_lr_global"),
        ("moe_bias_lr_group", -1e-4, "moe_bias_lr_group"),
        ("moe_bias_lr_group", float("nan"), "moe_bias_lr_group"),
        ("moe_bias_leak", 0.0, "moe_bias_leak"),
        ("moe_bias_leak", 1.01, "moe_bias_leak"),
        ("moe_bias_leak", float("inf"), "moe_bias_leak"),
        ("moe_bias_clip", 0.0, "moe_bias_clip"),
        ("moe_bias_clip", float("nan"), "moe_bias_clip"),
        ("moe_bias_clip", True, "moe_bias_clip"),
        ("recurrence_type", "loop", "recurrence_type"),
        ("recurrence_distribution", "normal", "recurrence_distribution"),
        ("lm_mix_type", "mean", "lm_mix_type"),
        ("atom_attn_dtype", "fp16", "atom_attn_dtype"),
        ("use_lm", "yes", "use_lm"),
        ("edr_enabled", "yes", "edr_enabled"),
        ("confidence_enabled", "yes", "confidence_enabled"),
        ("confidence_single_residual", "yes", "confidence_single_residual"),
        ("recurrence_grad_loops", 0, "recurrence_grad_loops"),
        ("recurrence_max_loops", 0, "recurrence_max_loops"),
        ("inference_num_loops", 0, "inference_num_loops"),
        ("lm_num_hidden_states", 0, "lm_num_hidden_states"),
        ("trimul_backend", "triton", "trimul_backend"),
        ("trimul_backend", "fused", "trimul_backend"),
        ("trimul_backend", "fused_forward_reference_backward", "trimul_backend"),
        ("attention_backend", "sdpa", "attention_backend"),
        ("confidence_min_dist", 60.0, "confidence_min_dist"),
        ("distogram_max_dist", 1.0, "distogram_min_dist"),
        ("noise_scale", -1.0, "noise_scale"),
        ("trimul_chunk_size", 0, "trimul_chunk_size"),
        ("inference_chunk_size", 0, "inference_chunk_size"),
    ],
)
def test_validation(field: str, value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        FoldConfig(**{field: value})


def test_round_trip_through_save_and_load(tmp_path) -> None:  # noqa: ANN001 - pytest fixture
    cfg = FoldConfig(
        trunk_blocks=2,
        lm_name_or_path="brineylab/oplm-170M",
        lm_revision="abc",
        trimul_hidden_width=128,
        input_atom_width=128,
        input_atom_heads=4,
        diffusion_atom_width=512,
        diffusion_atom_heads=8,
        inputs_token_width=256,
        atom_ffn_hidden_size=512,
        trunk_block_type="pairformer",
        confidence_block_type="pairformer",
        confidence_single_residual=False,
        norm_type="rmsnorm",
        dropout_mode="line",
        pair_ffn_type="relu2",
        single_ffn_type="geglu",
        diffusion_ffn_type="relu2",
        recurrence_type="residual",
        recurrence_distribution="uniform",
        use_lm=False,
        lm_mix_type="input_gated",
        atom_attn_dtype="fp32",
        edr_enabled=True,
        edr_sigma_threshold=8.0,
        edr_train_max_passes=6,
        edr_eval_passes=3,
    )
    cfg.save_pretrained(tmp_path)
    loaded = FoldConfig.from_pretrained(tmp_path)
    for key, value in cfg.to_dict().items():
        if key != "_name_or_path":  # from_pretrained records the load path there
            assert loaded.to_dict()[key] == value, key
    assert loaded.trunk_blocks == 2 and loaded.lm_revision == "abc"
    assert loaded.resolved_trimul_hidden_width == 128
    assert loaded.resolved_diffusion_atom_width == 512
    assert loaded.resolved_inputs_token_width == 256


def test_moe_config_defaults_helper_and_round_trip(tmp_path) -> None:  # noqa: ANN001 - pytest fixture
    cfg = FoldConfig(
        pair_ffn_type="moe",
        single_ffn_type="moe",
        diffusion_ffn_type="moe",
    )
    assert cfg.moe_num_shared == 1
    assert cfg.moe_num_routed == 8
    assert cfg.moe_top_k == 2
    assert cfg.moe_expert_hidden_size is None
    assert cfg.moe_diversity_floor == 4.0
    assert cfg.moe_bias_lr_global == 1e-3
    assert cfg.moe_bias_lr_group == 1e-4
    assert cfg.moe_bias_leak == 0.99
    assert cfg.moe_bias_clip == 0.05
    assert cfg.moe_kwargs(num_groups=14) == {
        "num_shared": 1,
        "num_routed": 8,
        "top_k": 2,
        "expert_hidden": None,
        "num_groups": 14,
        "diversity_floor": 4.0,
        "bias_lr_global": 1e-3,
        "bias_lr_group": 1e-4,
        "bias_leak": 0.99,
        "bias_clip": 0.05,
    }
    custom = FoldConfig(
        pair_ffn_type="moe",
        single_ffn_type="moe",
        diffusion_ffn_type="moe",
        moe_num_shared=2,
        moe_num_routed=4,
        moe_top_k=1,
        moe_expert_hidden_size=32,
        moe_diversity_floor=3.0,
        moe_bias_lr_global=2e-3,
        moe_bias_lr_group=5e-4,
        moe_bias_leak=0.95,
        moe_bias_clip=0.1,
    )
    custom.save_pretrained(tmp_path)
    loaded = FoldConfig.from_pretrained(tmp_path)
    assert loaded.moe_kwargs(num_groups=4) == {
        "num_shared": 2,
        "num_routed": 4,
        "top_k": 1,
        "expert_hidden": 32,
        "num_groups": 4,
        "diversity_floor": 3.0,
        "bias_lr_global": 2e-3,
        "bias_lr_group": 5e-4,
        "bias_leak": 0.95,
        "bias_clip": 0.1,
    }


def test_coda_blocks_allows_zero_and_rejects_negative_or_bool() -> None:
    cfg = FoldConfig(recurrence_type="residual", coda_blocks=0)
    assert cfg.coda_blocks == 0
    for bad in (-1, False, True):
        with pytest.raises(ValueError, match="coda_blocks"):
            FoldConfig(coda_blocks=bad)
