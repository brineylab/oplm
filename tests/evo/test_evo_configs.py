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
)


def test_expected_evo_configs_exist() -> None:
    present = {p.name for p in EVO_CONFIG_DIR.glob("*.yaml")}
    assert present == set(EXPECTED_EVO_CONFIGS)


@pytest.mark.parametrize("cfg_name", EXPECTED_EVO_CONFIGS)
def test_evo_configs_load_and_validate(cfg_name: str) -> None:
    cfg_path = EVO_CONFIG_DIR / cfg_name
    cfg = load_config(["--config", str(cfg_path)])

    # Shared alava 170M architecture invariants
    assert cfg.model.hidden_size == 768
    assert cfg.model.num_hidden_layers == 24
    assert cfg.model.num_attention_heads == 12
    assert cfg.model.evo_enabled is True
    assert cfg.model.norm_strategy == "pre"
    assert cfg.model.max_position_embeddings == 2049
    assert cfg.model.packed_attention == "varlen"
    assert cfg.model.mup_enable is True

    # Shared optimizer / EMA / token-mode invariants
    assert cfg.train.optimizer == "muon"
    assert cfg.train.muon_adjust_lr_fn == "original"
    assert cfg.train.lr == pytest.approx(0.002)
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

    # Tier-1 eval blocks construct cleanly without touching disk
    evaluator = Evaluator(cfg)
    entries = parse_eval_configs(cfg.data.eval, ScheduleSpec("steps", 1))
    eval_types = {e.type for e in entries}
    assert {"evo_bridge", "proteingym_indels", "proteingym", "structure"}.issubset(eval_types)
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
            assert entries[key].path == f"/mnt/data/oplm-evo-data/pairs/trrosetta/{bin_name}"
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
    assert any("uniref50" in a.path for a in anchors)


def test_b3_distill_anchor_settings() -> None:
    cfg = load_config(["--config", str(EVO_CONFIG_DIR / "170m_b3_distill_anchor.yaml")])
    assert cfg.evo is not None
    assert cfg.evo.anchor_mode == "distill"
    assert cfg.evo.anchor_fraction == pytest.approx(0.20)
    assert cfg.evo.anchor_loss_weight == pytest.approx(1.0)
    anchors = parse_anchor_train_configs(cfg.data.anchor_train)
    assert [a.path for a in anchors] == ["/mnt/data/briney/oplm-data/uniref-distillation/"]
    assert cfg.distill is not None
    assert cfg.distill.contact_head == "attention"
    assert cfg.distill.contact_weight == pytest.approx(0.25)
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
    assert cfg.train.tokens_per_step == 4_196_352
    assert cfg.train.batch_schedule[0]["tokens_per_step"] == 8_392_704
    assert cfg.train.batch_schedule[1]["tokens_per_step"] == 16_785_408
    for stage in cfg.train.batch_schedule:
        assert stage["tokens_per_step"] % cfg.train.batch_tokens == 0

    cooldown_start_step = cfg.train.warmup_steps + cfg.train.stable_steps
    assert cooldown_start_step == 5_040
    milestone_1_tokens = cooldown_start_step * cfg.train.tokens_per_step
    milestone_2_tokens = milestone_1_tokens + 540 * 8_392_704
    assert cfg.train.batch_schedule[0]["tokens"] == milestone_1_tokens == 21_149_614_080
    assert cfg.train.batch_schedule[1]["tokens"] == milestone_2_tokens == 25_681_674_240
    remaining_decay_steps = cfg.train.max_steps - cooldown_start_step - 540
    assert remaining_decay_steps == 270
    assert milestone_2_tokens + remaining_decay_steps * 16_785_408 == 30_213_734_400


def test_gate2_mix_50b_sources() -> None:
    cfg = load_config(["--config", str(EVO_CONFIG_DIR / "170m_gate2_mix.yaml")])
    entries = parse_train_configs(cfg.data.train)
    paths = [e.path for e in entries]
    for source in ("trrosetta", "openproteinset", "uniref50_pilot"):
        for bin_name in ("short", "medium", "deep"):
            assert f"/mnt/data/oplm-evo-data/pairs/{source}/{bin_name}" in paths
    total_tokens = cfg.train.max_steps * cfg.train.tokens_per_step
    assert total_tokens >= 50_000_000_000
