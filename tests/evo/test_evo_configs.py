"""Tests for alava 170M Stage 1-2 OPLM.evo annealing configs."""

from __future__ import annotations

from pathlib import Path

import pytest

from oplm.config import (
    ScheduleSpec,
    load_config,
    resolve_batch_schedule,
    validate_distill_compat,
    validate_evo_compat,
    validate_fold_compat,
    validate_parallelism_compat,
    validate_token_batching,
)
from oplm.data.config import parse_anchor_train_configs, parse_eval_configs, parse_train_configs
from oplm.eval import Evaluator
from oplm.model import OplmConfig as OplmModelConfig
from oplm.training.initialization import validate_initialization_config

REPO = Path(__file__).resolve().parents[2]
EVO_CONFIG_DIR = REPO / "configs" / "evo"

EXPECTED_EVO_CONFIGS = (
    "170m_stage1_base.yaml",
    "170m_b1_pure_evo.yaml",
    "170m_b2_mlm_anchor.yaml",
    "170m_b3_distill_anchor.yaml",
    "170m_c2_wsd_power.yaml",
    "170m_c3_batch_ramp.yaml",
    "170m_gate2_mix.yaml",
    "170m_full_uniref50.yaml",
)


def test_expected_evo_configs_exist() -> None:
    present = {p.name for p in EVO_CONFIG_DIR.glob("*.yaml")}
    assert present == set(EXPECTED_EVO_CONFIGS)


@pytest.mark.parametrize("cfg_name", EXPECTED_EVO_CONFIGS)
def test_evo_configs_load_and_validate(cfg_name: str, tmp_path: Path) -> None:
    cfg_path = EVO_CONFIG_DIR / cfg_name
    cfg = load_config(["--config", str(cfg_path)])

    # Shared alava 170M architecture invariants
    assert cfg.model.hidden_size == 768
    assert cfg.model.num_hidden_layers == 24
    assert cfg.model.num_attention_heads == 12
    assert cfg.model.evo_enabled is True
    assert cfg.model.norm_strategy == "sandwich"
    assert cfg.model.max_position_embeddings == 2048
    assert cfg.model.packed_attention == "flex"
    assert cfg.model.mup_enable is True

    # Must pass strict weights-only init validation against the real alava 170M checkpoint geometry.
    alava_170m_source = OplmModelConfig(
        hidden_size=768,
        num_hidden_layers=24,
        num_attention_heads=12,
        intermediate_size=2048,
        max_position_embeddings=2048,
        norm_strategy="sandwich",
        norm_type="layernorm",
        norm_eps=1e-6,
        qk_norm=True,
        qk_norm_mode="channel",
        attn_output_gate="sigmoid",
        value_residual="learnable",
        residual_gate="none",
        residual_scaling="sqrt_num_layers",
        canon_enabled=True,
        canon_positions=["A", "B", "C", "D"],
        canon_kernel_sizes=7,
        canon_residual=True,
        ffn_activation="swiglu",
        ffn_bias=False,
        mup_enable=True,
        mup_base_width=768,
        packed_attention="flex",
        evo_enabled=False,
    )
    validate_initialization_config(alava_170m_source, cfg.model)

    # Shared optimizer / EMA / token-mode invariants
    assert cfg.train.optimizer == "muon"
    assert cfg.train.muon_adjust_lr_fn == "original"
    expected_lr = 0.0012 if cfg_name == "170m_full_uniref50.yaml" else 0.002
    assert cfg.train.lr == pytest.approx(expected_lr)
    assert cfg.train.adam_eps == pytest.approx(1e-15)
    assert cfg.train.ema_decay == pytest.approx(0.999)
    assert cfg.data.pack_sequences is True
    assert cfg.train.batch_tokens is not None
    assert cfg.train.tokens_per_step is not None
    assert cfg.train.batch_tokens % cfg.model.max_position_embeddings == 0
    assert cfg.train.tokens_per_step % cfg.train.batch_tokens == 0
    assert cfg.train.warmup_steps + cfg.train.stable_steps < cfg.train.max_steps

    assert cfg.evo is not None
    assert cfg.evo.evo_head_lr_mult == pytest.approx(2.0)

    # Cross-section validators & multi-node batch resolution (1-node and 4-node 8x B200)
    validate_evo_compat(cfg)
    validate_distill_compat(cfg)
    validate_fold_compat(cfg)
    validate_parallelism_compat(cfg)
    validate_token_batching(cfg)
    resolve_batch_schedule(cfg.train, world_size=8)
    resolve_batch_schedule(cfg.train, world_size=32)

    # Tier-1 eval blocks construct cleanly (stub coevolution manifest locally since
    # StructureEvalTask eagerly checks manifest.parquet on disk during __init__).
    entries = parse_eval_configs(cfg.data.eval, ScheduleSpec("steps", 1))
    eval_types = {e.type for e in entries}
    assert {"evo_bridge", "proteingym_indels", "proteingym", "structure", "sequence"}.issubset(
        eval_types
    )
    stub_coev = tmp_path / "coevolution"
    stub_coev.mkdir()
    (stub_coev / "manifest.parquet").write_bytes(b"")
    for name in ("pdb40", "cameo"):
        assert cfg.data.eval[name]["coevolution"] == (
            "/mnt/data/briney/oplm-data/hf/oplm-structure-evals/2026-10-12/coevolution"
        )
        cfg.data.eval[name]["coevolution"] = str(stub_coev)
    evaluator = Evaluator(cfg)
    assert len(evaluator.tasks) == len(entries)


def test_stage1_trrosetta_weights_and_schedule() -> None:
    for cfg_name in (
        "170m_stage1_base.yaml",
        "170m_b1_pure_evo.yaml",
        "170m_b2_mlm_anchor.yaml",
        "170m_b3_distill_anchor.yaml",
    ):
        cfg = load_config(["--config", str(EVO_CONFIG_DIR / cfg_name)])
        entries = {e.name: e for e in parse_train_configs(cfg.data.train)}
        assert len(entries) == 3
        for bin_name, expected_frac in (("short", 0.30), ("medium", 0.40), ("deep", 0.30)):
            key = f"trrosetta_{bin_name}"
            assert (
                entries[key].path
                == f"/mnt/data/briney/oplm-data/oplm-evo-data/pairs/trrosetta_peint/{bin_name}"
            )
            assert entries[key].fraction == pytest.approx(expected_frac)

        assert cfg.train.scheduler == "wsd_linear"
        assert cfg.train.warmup_steps / cfg.train.max_steps == pytest.approx(0.05)
        assert cfg.train.stable_steps / cfg.train.max_steps == pytest.approx(0.65)
        total_tokens = cfg.train.max_steps * cfg.train.tokens_per_step
        assert 30_000_000_000 <= total_tokens <= 31_000_000_000


def test_b1_pure_evo_settings() -> None:
    cfg = load_config(["--config", str(EVO_CONFIG_DIR / "170m_b1_pure_evo.yaml")])
    assert cfg.evo is not None
    assert cfg.evo.anchor_mode == "none"
    assert cfg.evo.anchor_fraction == 0.0
    assert cfg.distill is None


def test_b2_mlm_anchor_and_init_from_override() -> None:
    cfg = load_config(
        [
            "--config",
            str(EVO_CONFIG_DIR / "170m_b2_mlm_anchor.yaml"),
            "train.init_from=/mnt/data/checkpoints/alava-170m-a1/hf",
        ]
    )
    assert cfg.evo is not None
    assert cfg.evo.anchor_mode == "mlm"
    assert cfg.evo.anchor_fraction == pytest.approx(0.10)
    assert cfg.evo.anchor_loss_weight == pytest.approx(1.0)
    assert cfg.train.init_from == "/mnt/data/checkpoints/alava-170m-a1/hf"
    anchors = parse_anchor_train_configs(cfg.data.anchor_train)
    assert len(anchors) >= 1
    assert any("uniref" in a.path for a in anchors)


def test_b3_distill_anchor_settings() -> None:
    cfg = load_config(["--config", str(EVO_CONFIG_DIR / "170m_b3_distill_anchor.yaml")])
    assert cfg.evo is not None
    assert cfg.evo.anchor_mode == "distill"
    assert cfg.evo.anchor_fraction == pytest.approx(0.20)
    assert cfg.evo.anchor_loss_weight == pytest.approx(1.0)
    anchors = parse_anchor_train_configs(cfg.data.anchor_train)
    assert [a.path for a in anchors] == ["/mnt/data/briney/oplm-data/uniref-distillation/train"]
    assert cfg.distill is not None
    assert cfg.distill.contact_head == "attention"
    assert cfg.distill.contact_weight == pytest.approx(4.0)
    assert cfg.distill.temperature == pytest.approx(1.0)
    assert cfg.distill.alpha == pytest.approx(0.5)


def test_c2_wsd_power_schedule() -> None:
    cfg = load_config(["--config", str(EVO_CONFIG_DIR / "170m_c2_wsd_power.yaml")])
    assert cfg.train.scheduler == "wsd_power"
    assert cfg.train.warmup_steps / cfg.train.max_steps == pytest.approx(0.05)
    assert cfg.train.stable_steps / cfg.train.max_steps == pytest.approx(0.75)


def test_c3_batch_ramp_schedule() -> None:
    cfg = load_config(["--config", str(EVO_CONFIG_DIR / "170m_c3_batch_ramp.yaml")])
    assert cfg.train.scheduler == "wsd_linear"
    assert cfg.train.batch_schedule is not None
    assert len(cfg.train.batch_schedule) == 2
    assert cfg.train.tokens_per_step == 4_194_304
    assert cfg.train.batch_schedule[0]["tokens_per_step"] == 8_388_608
    assert cfg.train.batch_schedule[1]["tokens_per_step"] == 16_777_216
    for stage in cfg.train.batch_schedule:
        assert stage["tokens_per_step"] % cfg.train.batch_tokens == 0

    cooldown_start_step = cfg.train.warmup_steps + cfg.train.stable_steps
    assert cooldown_start_step == 5_040
    milestone_1_tokens = cooldown_start_step * cfg.train.tokens_per_step
    milestone_2_tokens = milestone_1_tokens + 540 * 8_388_608
    assert cfg.train.batch_schedule[0]["tokens"] == milestone_1_tokens == 21_139_292_160
    assert cfg.train.batch_schedule[1]["tokens"] == milestone_2_tokens == 25_669_140_480
    remaining_decay_steps = cfg.train.max_steps - cooldown_start_step - 540
    assert remaining_decay_steps == 270
    assert milestone_2_tokens + remaining_decay_steps * 16_777_216 == 30_198_988_800


def test_gate2_mix_50b_sources() -> None:
    cfg = load_config(["--config", str(EVO_CONFIG_DIR / "170m_gate2_mix.yaml")])
    entries = parse_train_configs(cfg.data.train)
    paths = [e.path for e in entries]
    for source in ("trrosetta_peint", "openproteinset", "uniref50_pilot"):
        for bin_name in ("short", "medium", "deep"):
            assert f"/mnt/data/briney/oplm-data/oplm-evo-data/pairs/{source}/{bin_name}" in paths
    total_tokens = cfg.train.max_steps * cfg.train.tokens_per_step
    assert total_tokens >= 50_000_000_000


def test_full_uniref50_production_config() -> None:
    cfg = load_config(["--config", str(EVO_CONFIG_DIR / "170m_full_uniref50.yaml")])
    assert cfg.evo is not None
    assert cfg.evo.anchor_mode == "distill"
    assert cfg.evo.anchor_fraction == pytest.approx(0.20)
    assert cfg.evo.p_sub_only_budget == pytest.approx(0.10)
    assert cfg.evo.diag_every == 100
    assert cfg.distill is not None
    assert cfg.distill.contact_head == "attention"
    assert cfg.distill.contact_weight == pytest.approx(4.0)

    assert cfg.train.scheduler == "wsd_power"
    assert cfg.train.lr == pytest.approx(0.0012)
    assert cfg.train.max_steps == 24_000
    assert cfg.train.warmup_steps / cfg.train.max_steps == pytest.approx(0.05)
    assert cfg.train.stable_steps / cfg.train.max_steps == pytest.approx(0.75)
    total_tokens = cfg.train.max_steps * cfg.train.tokens_per_step
    assert total_tokens >= 100_000_000_000

    train_entries = {e.name: e for e in parse_train_configs(cfg.data.train)}
    assert len(train_entries) == 3
    for bin_name, frac in (("short", 0.30), ("medium", 0.40), ("deep", 0.30)):
        entry = train_entries[f"uniref50_full_{bin_name}"]
        assert (
            entry.path == f"/mnt/data/briney/oplm-data/oplm-evo-data/pairs/uniref50_full/{bin_name}"
        )
        assert entry.fraction == pytest.approx(frac)

    eval_entries = {e.name: e for e in parse_eval_configs(cfg.data.eval, ScheduleSpec("steps", 1))}
    expected_evals = {
        "evo_bridge_val",
        "proteingym_indels",
        "proteingym_subs",
        "proteingym_subs_ctmc",
        "proteingym_clinical_subs",
        "proteingym_clinical_indels",
        "pdb40",
        "cameo",
        "uniref",
    }
    assert set(eval_entries) == expected_evals
    assert eval_entries["evo_bridge_val"].extra["rollout_num_sequences"] == 64
    assert eval_entries["proteingym_subs"].extra["scoring"] == "wt_marginals"
    assert eval_entries["proteingym_subs_ctmc"].extra["scoring"] == "ctmc"
    assert eval_entries["proteingym_clinical_subs"].type == "proteingym_clinical"
    assert eval_entries["proteingym_clinical_subs"].extra["scoring"] == "ctmc"
    assert eval_entries["proteingym_clinical_indels"].type == "proteingym_indels"
    assert eval_entries["proteingym_clinical_indels"].extra["clinical"] is True
