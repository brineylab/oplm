"""Tests for EvoRunConfig, EvoTask (pure, MLM-anchored, distill-anchored), and Trainer wiring."""

from __future__ import annotations

import contextlib
import json
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist

from oplm.config import (
    DistillConfig,
    EvoRunConfig,
    FoldRunConfig,
    OplmConfig,
    load_config,
    serialize_config,
    validate_evo_compat,
)
from oplm.data.sequence.collate import encode_teacher_contacts
from oplm.evo.training import EvoTask
from oplm.model import OplmConfig as OplmModelConfig
from oplm.model import OplmForMaskedLM
from oplm.training.contact_distill import DISTILL_AUX_SIDECAR_NAME, AuxContactManager
from oplm.training.trainer import Trainer
from tests.training.conftest import (
    FullRecordingCallback,
    configure_accelerator_device,
    tiny_train_cfg,
)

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
    rows = []
    for i in range(n_rows):
        seq_a, seq_b, cigar, dist_t = pairs[i % len(pairs)]
        rows.append(
            {
                "pair_id": f"p_{i}",
                "seq_a": seq_a,
                "seq_b": seq_b,
                "cigar": cigar,
                "distance_t": dist_t,
                "source": "trrosetta",
                "family_id": f"fam_{i % 4}",
                "c30_cluster_id": f"c30_{i % 4}",
                "db_source": "trrosetta",
            }
        )
    schema = pa.schema(
        [
            ("pair_id", pa.string()),
            ("seq_a", pa.string()),
            ("seq_b", pa.string()),
            ("cigar", pa.string()),
            ("distance_t", pa.float32()),
            ("source", pa.string()),
            ("family_id", pa.string()),
            ("c30_cluster_id", pa.string()),
            ("db_source", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    return path


def _write_mlm_shard(path: Path, n_rows: int = 16) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    seqs = [
        "ACDEFGHIKLMNPQRSTVWY",
        "MKTAYIAKQRQISFVKSHFSRQ",
        "GIVEQCCTSICSLYQLENYCN",
        "FVNQHLCGSHLVEALYLVCGER",
    ]
    rows = [{"sequence_id": f"s_{i}", "sequence": seqs[i % len(seqs)]} for i in range(n_rows)]
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def _write_distill_shard(path: Path, n_rows: int = 16, *, seed: int = 7) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    seqs = [
        "ACDEFGHIKLMNPQRSTVWY",
        "MKTAYIAKQRQISFVKSHFSRQ",
        "GIVEQCCTSICSLYQLENYCN",
        "FVNQHLCGSHLVEALYLVCGER",
    ]
    seq_ids: list[str] = []
    seq_vals: list[str] = []
    logits_vals: list[bytes] = []
    contact_vals: list[bytes] = []
    neff_sqrt_l: list[float] = []
    for i in range(n_rows):
        s = seqs[i % len(seqs)]
        seq_ids.append(f"d_{i}")
        seq_vals.append(s)
        logits_vals.append(rng.normal(size=(len(s), 20)).astype("<f2").tobytes())
        mat = rng.uniform(0.0, 1.0, (len(s), len(s))).astype(np.float32)
        contact_vals.append(encode_teacher_contacts(0.5 * (mat + mat.T), min_sep=6))
        neff_sqrt_l.append(5.0)
    pq.write_table(
        pa.table(
            {
                "sequence_id": seq_ids,
                "sequence": seq_vals,
                "teacher_logits": pa.array(logits_vals, type=pa.binary()),
                "teacher_contacts": pa.array(contact_vals, type=pa.large_binary()),
                "teacher_neff_sqrt_l": pa.array(neff_sqrt_l, type=pa.float32()),
            }
        ),
        path,
    )
    return path


def _save_base_hf_export(export_dir: Path) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = OplmModelConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        vocab_size=33,
        max_position_embeddings=64,
        norm_strategy="pre",
        evo_enabled=False,
    )
    model = OplmForMaskedLM(base_cfg)
    model.save_pretrained(export_dir)
    return export_dir


def _is_evo_param_name(name: str) -> bool:
    return (
        "evo_head." in name
        or "evo_conditioner." in name
        or "evo_lock_embed" in name
        or ".evo_film." in name
    )


def _evo_tiny_cfg(
    output_dir: Path,
    pair_shard: Path,
    *,
    init_from: Path | None = None,
    anchor_train: Any = None,
    evo: EvoRunConfig | None = None,
    distill: DistillConfig | None = None,
    max_steps: int = 4,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 1,
    tokens_per_step: int | None = None,
    batch_tokens: int | None = None,
    pack_sequences: bool = True,
    auto_resume: bool = False,
) -> OplmConfig:
    cfg = tiny_train_cfg(
        output_dir,
        pair_shard,
        max_steps=max_steps,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        tokens_per_step=tokens_per_step,
        batch_tokens=batch_tokens,
        log_every=1,
        save_final=True,
        init_from=str(init_from) if init_from is not None else None,
        auto_resume=auto_resume,
        pack_sequences=pack_sequences,
        drop_last=False,
        mask_prob=0.5,
        lr=1e-3,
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
    cfg.data.anchor_train = anchor_train
    cfg.evo = evo if evo is not None else EvoRunConfig()
    cfg.distill = distill
    return cfg


def test_evo_run_config_validation_and_roundtrip(tmp_path: Path) -> None:
    defaults = EvoRunConfig()
    assert defaults.anchor_mode == "none"
    assert defaults.anchor_fraction == 0.0
    assert defaults.anchor_loss_weight == 1.0
    assert defaults.evo_head_lr_mult == 2.0
    assert defaults.distill_aux_init_from is None
    assert defaults.p_flip == 0.5
    assert defaults.p_drop_budget == 0.50
    assert defaults.p_indel_only_budget == 0.15
    assert defaults.p_sub_only_budget == 0.10
    assert defaults.p_lock == 0.50
    assert defaults.t_min == 0.005
    assert defaults.eps_u == 0.02
    assert defaults.diag_every == 100

    invalid_cases: list[dict[str, Any]] = [
        {"anchor_mode": "unknown"},
        {"anchor_fraction": -0.1},
        {"anchor_fraction": 1.0},
        {"anchor_fraction": float("nan")},
        {"anchor_fraction": True},
        {"anchor_loss_weight": -0.01},
        {"anchor_loss_weight": float("inf")},
        {"anchor_loss_weight": False},
        {"evo_head_lr_mult": 0.0},
        {"evo_head_lr_mult": -1.0},
        {"evo_head_lr_mult": True},
        {"distill_aux_init_from": "   "},
        {"p_flip": -0.1},
        {"p_flip": 1.1},
        {"p_drop_budget": -0.1},
        {"p_indel_only_budget": 1.1},
        {"p_sub_only_budget": -0.1},
        {"p_sub_only_budget": 1.1},
        {"p_sub_only_budget": True},
        {"p_drop_budget": 0.7, "p_indel_only_budget": 0.4},
        {"p_drop_budget": 0.5, "p_indel_only_budget": 0.3, "p_sub_only_budget": 0.3},
        {"p_lock": -0.1},
        {"p_lock": True},
        {"t_min": 0.0},
        {"t_min": -0.01},
        {"eps_u": 0.0},
        {"eps_u": 1.0},
        {"eps_u": -0.1},
        {"diag_every": -1},
        {"diag_every": True},
        {"diag_every": 1.5},
    ]
    for kwargs in invalid_cases:
        with pytest.raises(ValueError):
            EvoRunConfig(**kwargs)

    # Round-trip through serialize_config / load_config with list[dict] anchor_train
    mlm_path = str(tmp_path / "mlm.parquet")
    cfg = load_config(
        [
            "model.evo_enabled=true",
            "evo.anchor_mode=mlm",
            "evo.anchor_fraction=0.25",
            "evo.anchor_loss_weight=1.5",
            "evo.evo_head_lr_mult=3.0",
            f"data.anchor_train={mlm_path}",
        ]
    )
    cfg.data.anchor_train = [{"path": mlm_path, "fraction": 1.0}]
    validate_evo_compat(cfg)

    yaml_path = tmp_path / "evo_run.yaml"
    yaml_path.write_text(serialize_config(cfg))
    assert "evo:" in yaml_path.read_text()
    reloaded = load_config(["--config", str(yaml_path)])
    assert reloaded.evo == cfg.evo
    assert reloaded.data.anchor_train == cfg.data.anchor_train


def test_validate_evo_compat_rejects_misconfigurations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_accelerator_device("cpu", monkeypatch)
    pair_shard = _write_pair_shard(tmp_path / "pairs.parquet", n_rows=4)
    mlm_shard = _write_mlm_shard(tmp_path / "mlm.parquet", n_rows=4)

    # 1. evo + fold
    cfg_fold = _evo_tiny_cfg(tmp_path / "r1", pair_shard)
    cfg_fold.fold = FoldRunConfig()
    with pytest.raises(ValueError, match="fold"):
        validate_evo_compat(cfg_fold)
    with pytest.raises(ValueError, match="fold"):
        Trainer(cfg_fold)

    # 2. evo without model.evo_enabled=True
    cfg_no_evo_model = _evo_tiny_cfg(tmp_path / "r2", pair_shard)
    cfg_no_evo_model.model.evo_enabled = False
    with pytest.raises(ValueError, match="evo_enabled"):
        validate_evo_compat(cfg_no_evo_model)
    with pytest.raises(ValueError, match="evo_enabled"):
        Trainer(cfg_no_evo_model)

    # 3. anchor_fraction > 0 without data.anchor_train
    cfg_no_anchor_data = _evo_tiny_cfg(
        tmp_path / "r3",
        pair_shard,
        evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.5),
        anchor_train=None,
    )
    with pytest.raises(ValueError, match="anchor_train"):
        validate_evo_compat(cfg_no_anchor_data)
    with pytest.raises(ValueError, match="anchor_train"):
        Trainer(cfg_no_anchor_data)

    # 4. anchor_mode="distill" without cfg.distill
    cfg_no_distill = _evo_tiny_cfg(
        tmp_path / "r4",
        pair_shard,
        evo=EvoRunConfig(anchor_mode="distill", anchor_fraction=0.5),
        anchor_train=str(mlm_shard),
        distill=None,
    )
    with pytest.raises(ValueError, match="distill"):
        validate_evo_compat(cfg_no_distill)
    with pytest.raises(ValueError, match="distill"):
        Trainer(cfg_no_distill)

    # 5. anchor_mode != "none" with anchor_fraction == 0, and anchor_mode == "none" with > 0
    cfg_zero_frac = _evo_tiny_cfg(
        tmp_path / "r5",
        pair_shard,
        evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.0),
        anchor_train=str(mlm_shard),
    )
    with pytest.raises(ValueError, match="anchor_fraction"):
        validate_evo_compat(cfg_zero_frac)

    cfg_none_mode = _evo_tiny_cfg(
        tmp_path / "r6",
        pair_shard,
        evo=EvoRunConfig(anchor_mode="none", anchor_fraction=0.5),
        anchor_train=str(mlm_shard),
    )
    with pytest.raises(ValueError, match="anchor_mode"):
        validate_evo_compat(cfg_none_mode)

    # Also verified via load_config
    with pytest.raises(ValueError, match="evo_enabled"):
        load_config(["evo.anchor_mode=none", "model.evo_enabled=false"])


def test_evo_task_pure_and_mlm_anchor_grad_accum_1_and_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_accelerator_device("cpu", monkeypatch)
    base_export = _save_base_hf_export(tmp_path / "base_hf")
    pair_shard = _write_pair_shard(tmp_path / "pairs.parquet", n_rows=16)
    mlm_shard = _write_mlm_shard(tmp_path / "mlm.parquet", n_rows=16)

    # (1) Pure Evo (anchor_mode="none")
    pure_cfg = _evo_tiny_cfg(
        tmp_path / "pure_evo",
        pair_shard,
        init_from=base_export,
        evo=EvoRunConfig(anchor_mode="none", anchor_fraction=0.0, evo_head_lr_mult=2.5),
        max_steps=4,
    )
    cb_pure = FullRecordingCallback()
    trainer_pure = Trainer(pure_cfg, callbacks=[cb_pure])
    assert isinstance(trainer_pure.task, EvoTask)
    # Check evo_head_lr_mult was wired into optimizer param groups
    lrs = {round(g["lr"], 8) for g in trainer_pure.optimizer.param_groups}
    assert any(math.isclose(lr, 2.5e-3, rel_tol=1e-6) for lr in lrs)
    trainer_pure.train()
    assert cb_pure.train_log_steps == [1, 2, 3, 4]
    for _, m in cb_pure.train_logs:
        assert math.isfinite(m["train/evo/loss"])
        assert "train/anchor/loss" not in m
    assert (tmp_path / "pure_evo" / "checkpoint-4" / "hf" / "config.json").is_file()

    # (2) MLM anchor with grad_accum=1 (list[dict] anchor_train):
    # Verify EVERY evo_* param has non-None finite grad on EVERY optimizer step (incl. anchor!).
    mlm_ga1_cfg = _evo_tiny_cfg(
        tmp_path / "mlm_ga1",
        pair_shard,
        init_from=base_export,
        anchor_train=[{"name": "mlm_anchor", "path": str(mlm_shard), "fraction": 1.0}],
        evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.5, anchor_loss_weight=0.75),
        max_steps=4,
        gradient_accumulation_steps=1,
    )
    cb_ga1 = FullRecordingCallback()
    trainer_ga1 = Trainer(mlm_ga1_cfg, callbacks=[cb_ga1])
    evo_params = [
        (name, p)
        for name, p in trainer_ga1._unwrapped_model.named_parameters()
        if _is_evo_param_name(name)
    ]
    assert len(evo_params) > 0

    grad_snapshots: list[dict[str, bool]] = []
    orig_step = trainer_ga1.optimizer.step

    def _recording_step(*args: Any, **kwargs: Any) -> Any:
        snap = {}
        for name, p in evo_params:
            assert p.grad is not None, f"Missing grad on {name} at step {len(grad_snapshots)}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
            snap[name] = bool(p.grad.abs().sum().item() > 0.0)
        grad_snapshots.append(snap)
        return orig_step(*args, **kwargs)

    trainer_ga1.optimizer.step = _recording_step  # type: ignore[method-assign]
    trainer_ga1.train()

    assert len(grad_snapshots) == 4
    assert cb_ga1.train_log_steps == [1, 2, 3, 4]
    # Steps 1 and 3 (0-indexed: 1, 3 -> log steps 2, 4) ran paired evo_plus_anchor
    anchor_logs = [m for _, m in cb_ga1.train_logs if "train/anchor/loss" in m]
    assert len(anchor_logs) == 2
    assert all(math.isfinite(m["train/evo/loss"]) for _, m in cb_ga1.train_logs)

    # (3) MLM anchor with grad_accum=2 -> checkpoint save & resume cleanly
    ga2_dir = tmp_path / "mlm_ga2"
    mlm_ga2_cfg = _evo_tiny_cfg(
        ga2_dir,
        pair_shard,
        init_from=base_export,
        anchor_train=str(mlm_shard),
        evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.5),
        max_steps=2,
        gradient_accumulation_steps=2,
    )
    cb_ga2 = FullRecordingCallback()
    trainer_ga2 = Trainer(mlm_ga2_cfg, callbacks=[cb_ga2])
    ga2_evo_params = [
        (name, p)
        for name, p in trainer_ga2._unwrapped_model.named_parameters()
        if _is_evo_param_name(name)
    ]
    orig_ga2_step = trainer_ga2.optimizer.step
    ga2_steps = 0

    def _ga2_step(*args: Any, **kwargs: Any) -> Any:
        nonlocal ga2_steps
        if trainer_ga2.accelerator.sync_gradients:
            for name, p in ga2_evo_params:
                assert p.grad is not None, (
                    f"Missing grad on {name} at grad_accum=2 step {ga2_steps}"
                )
                assert torch.isfinite(p.grad).all()
            ga2_steps += 1
        return orig_ga2_step(*args, **kwargs)

    trainer_ga2.optimizer.step = _ga2_step  # type: ignore[method-assign]
    trainer_ga2.train()
    assert ga2_steps == 2
    assert (ga2_dir / "checkpoint-2").is_dir()

    # Resume to step 4
    resumed_cfg = _evo_tiny_cfg(
        ga2_dir,
        pair_shard,
        init_from=base_export,
        anchor_train=str(mlm_shard),
        evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.5),
        max_steps=4,
        gradient_accumulation_steps=2,
        auto_resume=True,
    )
    cb_resume = FullRecordingCallback()
    trainer_resume = Trainer(resumed_cfg, callbacks=[cb_resume])
    assert trainer_resume.global_step == 2
    trainer_resume.train()
    assert cb_resume.train_log_steps == [3, 4]
    assert (ga2_dir / "checkpoint-4").is_dir()


def test_evo_task_distill_anchor_gates_aux_contact_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_accelerator_device("cpu", monkeypatch)
    base_export = _save_base_hf_export(tmp_path / "base_hf")
    pair_shard = _write_pair_shard(tmp_path / "pairs.parquet", n_rows=16)
    distill_shard = _write_distill_shard(tmp_path / "distill.parquet", n_rows=16)

    # (A) grad_accum=1, anchor_fraction=0.5 -> steps 0, 2 Evo-only; steps 1, 3 Evo+Distill
    run_a_dir = tmp_path / "distill_ga1"
    cfg_a = _evo_tiny_cfg(
        run_a_dir,
        pair_shard,
        init_from=base_export,
        anchor_train=str(distill_shard),
        evo=EvoRunConfig(anchor_mode="distill", anchor_fraction=0.5),
        distill=DistillConfig(
            alpha=0.5,
            temperature=1.5,
            contact_weight=0.25,
            contact_head="attention",
            contact_layers=2,
            contact_min_sep=6,
            contact_head_warmup_steps=2,
            min_neff_sqrt_l=2.0,
        ),
        max_steps=4,
        gradient_accumulation_steps=1,
    )

    aux_step_calls: list[int] = []
    orig_aux_step = AuxContactManager.step

    def _spy_aux_step(
        self: AuxContactManager,
        accelerator: Any,
        max_grad_norm: float,
        global_step: int,
        *,
        advance_lr: bool = True,
    ) -> None:
        aux_step_calls.append(global_step)
        orig_aux_step(self, accelerator, max_grad_norm, global_step, advance_lr=advance_lr)

    monkeypatch.setattr(AuxContactManager, "step", _spy_aux_step)

    cb_a = FullRecordingCallback()
    trainer_a = Trainer(cfg_a, callbacks=[cb_a])
    assert isinstance(trainer_a.task, EvoTask)
    assert trainer_a.task.aux_state_dict() is not None
    trainer_a.train()

    # Only steps 1 and 3 had a distillation batch; steps 0 and 2 were Evo-only!
    assert aux_step_calls == [1, 3]
    ckpt_a = run_a_dir / "checkpoint-4"
    assert (ckpt_a / DISTILL_AUX_SIDECAR_NAME).is_file()

    # (B) grad_accum=2, anchor_fraction=0.25 -> steps 0, 2 Evo-only; steps 1, 3 distill-anchored
    aux_step_calls.clear()
    run_b_dir = tmp_path / "distill_ga2"
    cfg_b = _evo_tiny_cfg(
        run_b_dir,
        pair_shard,
        init_from=base_export,
        anchor_train=str(distill_shard),
        evo=EvoRunConfig(anchor_mode="distill", anchor_fraction=0.25),
        distill=DistillConfig(
            alpha=0.5,
            temperature=1.5,
            contact_weight=0.25,
            contact_head="pair",
            contact_layers=2,
            contact_min_sep=6,
            contact_pair_dim=16,
            min_neff_sqrt_l=2.0,
        ),
        max_steps=4,
        gradient_accumulation_steps=2,
    )
    trainer_b = Trainer(cfg_b)
    trainer_b.train()
    assert aux_step_calls == [1, 3]

    # (C) Optional distill_aux_init_from warm-start loads head weights with fresh optimizer state,
    # and auto_resume overrides it with checkpoint's distill_aux.pt
    warm_src_path = tmp_path / "a3_distill_aux.pt"
    saved_aux = torch.load(ckpt_a / DISTILL_AUX_SIDECAR_NAME, map_location="cpu", weights_only=True)
    # Give saved_aux a distinctive sentinel weight and non-zero aux_start_step
    for k, v in saved_aux["head"].items():
        saved_aux["head"][k] = torch.full_like(v, 0.375)
    saved_aux["aux_start_step"] = 99
    torch.save(saved_aux, warm_src_path)

    run_c_dir = tmp_path / "distill_warm"
    cfg_c = _evo_tiny_cfg(
        run_c_dir,
        pair_shard,
        init_from=base_export,
        anchor_train=str(distill_shard),
        evo=EvoRunConfig(
            anchor_mode="distill",
            anchor_fraction=0.5,
            distill_aux_init_from=str(warm_src_path),
        ),
        distill=DistillConfig(
            alpha=0.5,
            temperature=1.5,
            contact_weight=0.25,
            contact_head="attention",
            contact_layers=2,
            contact_min_sep=6,
            contact_head_warmup_steps=4,
            min_neff_sqrt_l=2.0,
        ),
        max_steps=2,
        gradient_accumulation_steps=1,
    )
    trainer_c = Trainer(cfg_c)
    assert isinstance(trainer_c.task, EvoTask)
    aux_state_c = trainer_c.task.aux_state_dict()
    assert aux_state_c is not None
    assert aux_state_c["aux_start_step"] == 0
    assert aux_state_c["optimizer"]["state"] == {}
    for k, v in aux_state_c["head"].items():
        assert torch.allclose(v, torch.full_like(v, 0.375)), f"head weight {k} not warm-started"

    trainer_c.train()
    ckpt_c2 = run_c_dir / "checkpoint-2"
    assert (ckpt_c2 / DISTILL_AUX_SIDECAR_NAME).is_file()
    trained_aux_c2 = torch.load(
        ckpt_c2 / DISTILL_AUX_SIDECAR_NAME, map_location="cpu", weights_only=True
    )
    # Step 1 ran distill, so optimizer state is now non-empty and weights moved away from 0.375
    assert trained_aux_c2["optimizer"]["state"] != {}

    # Resume from checkpoint-2 even though distill_aux_init_from is still set -> checkpoint wins!
    cfg_c_resume = _evo_tiny_cfg(
        run_c_dir,
        pair_shard,
        init_from=base_export,
        anchor_train=str(distill_shard),
        evo=EvoRunConfig(
            anchor_mode="distill",
            anchor_fraction=0.5,
            distill_aux_init_from=str(warm_src_path),
        ),
        distill=cfg_c.distill,
        max_steps=4,
        gradient_accumulation_steps=1,
        auto_resume=True,
    )
    trainer_c_resume = Trainer(cfg_c_resume)
    assert isinstance(trainer_c_resume.task, EvoTask)
    resumed_aux = trainer_c_resume.task.aux_state_dict()
    assert resumed_aux is not None
    assert resumed_aux["optimizer"]["state"] != {}
    for k, v in resumed_aux["head"].items():
        assert torch.allclose(v, trained_aux_c2["head"][k])
    trainer_c_resume.train()


def test_evo_task_real_ddp_find_unused_parameters_false(tmp_path: Path) -> None:
    from torch.nn.parallel import DistributedDataParallel as DDP

    pair_shard = _write_pair_shard(tmp_path / "pairs.parquet", n_rows=24)
    mlm_shard = _write_mlm_shard(tmp_path / "mlm.parquet", n_rows=24)
    store = dist.FileStore(str(tmp_path / "ddp_store"), 1)
    dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    try:
        for grad_accum in (1, 2):
            cfg = _evo_tiny_cfg(
                tmp_path / f"ddp_ga{grad_accum}",
                pair_shard,
                anchor_train=str(mlm_shard),
                evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.5),
                max_steps=4,
                gradient_accumulation_steps=grad_accum,
                tokens_per_step=64 * grad_accum,
                batch_tokens=64,
            )
            task = EvoTask(cfg.evo)  # type: ignore[arg-type]
            task.set_grad_accum_fn(lambda ga=grad_accum: ga)
            model = DDP(
                task.build_model(cfg, None),
                find_unused_parameters=False,
                broadcast_buffers=False,
            )
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            it = iter(task.build_dataloader(cfg))
            for _step in range(4):
                for micro in range(grad_accum):
                    batch = next(it)
                    ctx = model.no_sync() if micro < grad_accum - 1 else contextlib.nullcontext()
                    with ctx:
                        res = task.step(model, batch)
                        (res.loss / grad_accum).backward()
                for name, p in model.module.named_parameters():
                    assert p.grad is not None, f"grad_accum={grad_accum} missing grad on {name}"
                    assert torch.isfinite(p.grad).all()
                opt.step()
                opt.zero_grad()
    finally:
        dist.destroy_process_group()


def test_evo_task_token_mode_batch_schedule_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_accelerator_device("cpu", monkeypatch)
    base_export = _save_base_hf_export(tmp_path / "base_hf")
    pair_shard = _write_pair_shard(tmp_path / "pairs.parquet", n_rows=24)
    mlm_shard = _write_mlm_shard(tmp_path / "mlm.parquet", n_rows=24)

    out_dir = tmp_path / "token_ramp"
    cfg = _evo_tiny_cfg(
        out_dir,
        pair_shard,
        init_from=base_export,
        anchor_train=str(mlm_shard),
        evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.5),
        max_steps=3,
        tokens_per_step=64,
        batch_tokens=64,
        pack_sequences=True,
    )
    # Ramp tokens_per_step 64 -> 128 (grad_accum 1 -> 2) once tokens_seen >= 20 (after step 1)
    cfg.train.batch_schedule = [{"tokens": 20, "tokens_per_step": 128}]
    cfg.train.__post_init__()

    cb = FullRecordingCallback()
    trainer = Trainer(cfg, callbacks=[cb])
    assert trainer._active_grad_accum == 1
    trainer.train()
    # After step 1 (>= 20 tokens), batch_schedule ramped grad_accum from 1 to 2 for steps 2 & 3
    assert trainer._active_grad_accum == 2
    assert cb.train_log_steps == [1, 2, 3]
    assert (out_dir / "checkpoint-3").is_dir()

    # Resume in token mode for 2 more steps
    resumed_cfg = _evo_tiny_cfg(
        out_dir,
        pair_shard,
        init_from=base_export,
        anchor_train=str(mlm_shard),
        evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.5),
        max_steps=5,
        tokens_per_step=64,
        batch_tokens=64,
        pack_sequences=True,
        auto_resume=True,
    )
    resumed_cfg.train.batch_schedule = [{"tokens": 20, "tokens_per_step": 128}]
    resumed_cfg.train.__post_init__()
    cb_resume = FullRecordingCallback()
    trainer_resume = Trainer(resumed_cfg, callbacks=[cb_resume])
    assert trainer_resume.global_step == 3
    assert trainer_resume._active_grad_accum == 2
    trainer_resume.train()
    assert cb_resume.train_log_steps == [4, 5]


def test_evo_mixed_epoch_rollovers_and_canon_self_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_accelerator_device("cpu", monkeypatch)
    pair_shard = _write_pair_shard(tmp_path / "pairs.parquet", n_rows=4)
    mlm_shard = _write_mlm_shard(tmp_path / "mlm.parquet", n_rows=2)

    # Small datasets force multiple anchor and evo epoch rollovers across 5 steps
    cfg = _evo_tiny_cfg(
        tmp_path / "rollover",
        pair_shard,
        anchor_train=str(mlm_shard),
        evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.5),
        max_steps=5,
        batch_size=2,
        gradient_accumulation_steps=2,
    )
    cb = FullRecordingCallback()
    Trainer(cfg, callbacks=[cb]).train()
    assert cb.train_log_steps == [1, 2, 3, 4, 5]

    # Exercise Trainer._canon_self_check on rows > 4 Evo batch and evo_plus_anchor batch
    canon_cfg = _evo_tiny_cfg(
        tmp_path / "canon_check",
        _write_pair_shard(tmp_path / "pairs_large.parquet", n_rows=8),
        anchor_train=str(_write_mlm_shard(tmp_path / "mlm_large.parquet", n_rows=8)),
        evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.5),
        max_steps=1,
        batch_size=6,
        gradient_accumulation_steps=1,
        pack_sequences=False,
    )
    canon_cfg.model = OplmModelConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        vocab_size=33,
        max_position_embeddings=64,
        norm_strategy="pre",
        canon_enabled=True,
        canon_positions=["A", "B", "C", "D"],
        canon_kernel_sizes=[4, 4],
        evo_enabled=True,
    )
    trainer = Trainer(canon_cfg)
    it = iter(trainer.dataloader)
    raw_batch = next(it)
    assert raw_batch["input_ids"].shape[0] == 6
    paired_batch = next(it)
    assert paired_batch["mode"] == "evo_plus_anchor"

    # Run real canon_self_check hooks on CPU by passing canon_conv_reference as the kernel.
    from oplm.model.canon_kernel import canon_self_check as real_canon_self_check
    from oplm.model.conv import canon_conv_reference

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "oplm.model.canon_kernel.canon_self_check",
            lambda model, fn: real_canon_self_check(model, fn, kernel=canon_conv_reference),
        )
        trainer._canon_self_check(raw_batch)
        trainer._canon_self_check(paired_batch)


def test_evo_distill_warmup_steps_applies_live_lr_on_first_distill_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_accelerator_device("cpu", monkeypatch)
    base_export = _save_base_hf_export(tmp_path / "base_hf")
    pair_shard = _write_pair_shard(tmp_path / "pairs.parquet", n_rows=16)
    distill_shard = _write_distill_shard(tmp_path / "distill.parquet", n_rows=16)

    cfg = _evo_tiny_cfg(
        tmp_path / "warmup_distill",
        pair_shard,
        init_from=base_export,
        anchor_train=str(distill_shard),
        evo=EvoRunConfig(anchor_mode="distill", anchor_fraction=0.5),
        distill=DistillConfig(
            alpha=0.5,
            temperature=1.5,
            contact_weight=0.25,
            contact_head="attention",
            contact_layers=2,
            contact_min_sep=6,
            contact_head_warmup_steps=4,
            contact_head_lr=1e-2,
            min_neff_sqrt_l=2.0,
        ),
        max_steps=4,
        gradient_accumulation_steps=1,
    )
    cfg.train.warmup_steps = 4
    cfg.train.__post_init__()

    recorded: list[tuple[int, float, float, float]] = []
    orig_step = AuxContactManager.step

    def _spy_step(
        self: AuxContactManager,
        accelerator: Any,
        max_grad_norm: float,
        global_step: int,
        *,
        advance_lr: bool = True,
    ) -> None:
        lr_before_opt = self.current_lr
        expected_lr = self.lr_for_step(global_step)
        before_weights = {k: v.detach().clone() for k, v in self.head.state_dict().items()}
        orig_step(self, accelerator, max_grad_norm, global_step, advance_lr=advance_lr)
        after_weights = self.head.state_dict()
        max_delta = max(
            float((after_weights[k] - before_weights[k]).abs().max().item()) for k in before_weights
        )
        recorded.append((global_step, lr_before_opt, expected_lr, max_delta))

    monkeypatch.setattr(AuxContactManager, "step", _spy_step)

    trainer = Trainer(cfg)
    assert isinstance(trainer.task, EvoTask)
    assert trainer.task._anchor_task is not None
    aux = getattr(trainer.task._anchor_task, "_aux", None)
    assert aux is not None
    # Initial sync_schedule(0) sets lr == 0.0 when train.warmup_steps > 0.
    assert aux.current_lr == 0.0

    trainer.train()

    # Step 0 & step 2 were Evo-only; steps 1 & 3 ran distill at live step LR (> 0).
    assert [step for step, _, _, _ in recorded] == [1, 3]
    for step, lr_used, expected_lr, max_delta in recorded:
        assert lr_used > 0.0, f"step {step} stepped aux head with zero LR"
        assert lr_used == pytest.approx(expected_lr), f"step {step} LR lagged"
        assert max_delta > 0.0, f"step {step} did not update contact head weights"


def test_evo_mixed_resume_preserves_credit_across_batch_schedule_and_anchor_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_accelerator_device("cpu", monkeypatch)
    base_export = _save_base_hf_export(tmp_path / "base_hf")
    pair_shard = _write_pair_shard(tmp_path / "pairs.parquet", n_rows=24)

    # Distinct-length sequences let us verify exact anchor row positions after resume.
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    seq_rows_a = [
        {"sequence_id": f"a_{i}", "sequence": alphabet[:12] + (alphabet[i % 20] * (i % 10))}
        for i in range(16)
    ]
    seq_rows_b = [
        {"sequence_id": f"b_{i}", "sequence": alphabet[4:16] + (alphabet[(i + 5) % 20] * (i % 8))}
        for i in range(16)
    ]
    anchor_a = tmp_path / "anchor_a.parquet"
    anchor_b = tmp_path / "anchor_b.parquet"
    pq.write_table(pa.Table.from_pylist(seq_rows_a), anchor_a)
    pq.write_table(pa.Table.from_pylist(seq_rows_b), anchor_b)
    anchor_mix = [
        {"name": "anchor_a", "path": str(anchor_a), "fraction": 0.6},
        {"name": "anchor_b", "path": str(anchor_b), "fraction": 0.4},
    ]

    # (A) Token mode + batch_schedule ramp (ga 1 -> 2 after step 0) + 2-source anchor mix.
    # Step 0 (ga=1): credit=0.25 -> evo (~50 tokens >= 30 triggers ga 1 -> 2)
    # Step 1 (ga=2): credit=0.75 -> (evo, evo)
    # Step 2 (ga=2): credit=1.25 -> (anchor, evo), leftover credit=0.25
    # A naive sync_step(3) with ga=2 would wrongly recompute credit=0.50 -> anchor at step 3!
    unint_dir = tmp_path / "unint_tok"
    unint_anchor_steps: list[int] = []
    seen_tok_batches: list[tuple[list[Any], list[Any]]] = []
    from oplm.evo.training import EvoMixedDataLoader

    orig_next_anchor = EvoMixedDataLoader._next_anchor_batch

    def _capture_tok_anchor(loader: EvoMixedDataLoader) -> dict[str, Any]:
        batch = orig_next_anchor(loader)
        seen_tok_batches.append((batch["segment_ids"].tolist(), batch["attention_mask"].tolist()))
        return batch

    def _make_tok_cfg(out_dir: Path, max_steps: int, *, auto_resume: bool = False) -> OplmConfig:
        c = _evo_tiny_cfg(
            out_dir,
            pair_shard,
            init_from=base_export,
            anchor_train=anchor_mix,
            evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.25),
            max_steps=max_steps,
            tokens_per_step=64,
            batch_tokens=64,
            pack_sequences=True,
            auto_resume=auto_resume,
        )
        c.train.batch_schedule = [{"tokens": 30, "tokens_per_step": 128}]
        c.train.__post_init__()
        return c

    cb_unint = FullRecordingCallback()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(EvoMixedDataLoader, "_next_anchor_batch", _capture_tok_anchor)
        Trainer(_make_tok_cfg(unint_dir, 5), callbacks=[cb_unint]).train()
    for step, m in cb_unint.train_logs:
        if "train/anchor/loss" in m:
            unint_anchor_steps.append(step)
    assert unint_anchor_steps == [3, 5]
    unint_tok_batches = list(seen_tok_batches)
    assert len(unint_tok_batches) == 2

    split_dir = tmp_path / "split_tok"
    seen_tok_batches.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(EvoMixedDataLoader, "_next_anchor_batch", _capture_tok_anchor)
        Trainer(_make_tok_cfg(split_dir, 3)).train()
    split_tok_part1 = list(seen_tok_batches)
    assert split_tok_part1 == [unint_tok_batches[0]]

    saved_state = json.loads((split_dir / "checkpoint-3" / "trainer_state.json").read_text())
    task_state = saved_state["task_state"]
    assert task_state["credit"] == pytest.approx(0.25)
    assert task_state["ranks"][0]["anchor_worker_rows"][0] > 0
    assert task_state["ranks"][0]["anchor_worker_sources"][0] is not None

    cb_res = FullRecordingCallback()
    seen_tok_batches.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(EvoMixedDataLoader, "_next_anchor_batch", _capture_tok_anchor)
        resumed_trainer = Trainer(_make_tok_cfg(split_dir, 5, auto_resume=True), callbacks=[cb_res])
        assert isinstance(resumed_trainer.dataloader.dataset._owner, EvoMixedDataLoader)
        assert resumed_trainer.dataloader.dataset._owner._credit == pytest.approx(0.25)
        resumed_trainer.train()

    res_anchor_steps = [s for s, m in cb_res.train_logs if "train/anchor/loss" in m]
    assert res_anchor_steps == [5]
    assert seen_tok_batches == [unint_tok_batches[1]]
    assert seen_tok_batches[0] != unint_tok_batches[0]

    # (B) Sequence mode resume preserves exact anchor stream skip rather than restarting at row 0.
    seq_lens_shard = tmp_path / "seq_distinct_lens.parquet"
    distinct_rows = [{"sequence_id": f"len_{i}", "sequence": alphabet[: 8 + i]} for i in range(12)]
    pq.write_table(pa.Table.from_pylist(distinct_rows), seq_lens_shard)

    seen_anchor_lengths: list[list[int]] = []

    def _capture_anchor(loader: EvoMixedDataLoader) -> dict[str, Any]:
        batch = orig_next_anchor(loader)
        lengths = [int(x) for x in batch["attention_mask"].sum(dim=1).tolist()]
        seen_anchor_lengths.append(lengths)
        return batch

    seq_unint_dir = tmp_path / "seq_unint"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(EvoMixedDataLoader, "_next_anchor_batch", _capture_anchor)
        Trainer(
            _evo_tiny_cfg(
                seq_unint_dir,
                pair_shard,
                init_from=base_export,
                anchor_train=str(seq_lens_shard),
                evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.5),
                max_steps=4,
                batch_size=2,
                gradient_accumulation_steps=1,
                pack_sequences=False,
            )
        ).train()
    unint_seq_batches = list(seen_anchor_lengths)
    assert len(unint_seq_batches) == 2

    seen_anchor_lengths.clear()
    seq_split_dir = tmp_path / "seq_split"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(EvoMixedDataLoader, "_next_anchor_batch", _capture_anchor)
        Trainer(
            _evo_tiny_cfg(
                seq_split_dir,
                pair_shard,
                init_from=base_export,
                anchor_train=str(seq_lens_shard),
                evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.5),
                max_steps=2,
                batch_size=2,
                gradient_accumulation_steps=1,
                pack_sequences=False,
            )
        ).train()
        assert len(seen_anchor_lengths) == 1
        assert seen_anchor_lengths[0] == unint_seq_batches[0]

        seq_state = json.loads((seq_split_dir / "checkpoint-2" / "trainer_state.json").read_text())
        assert seq_state["task_state"]["evo_batches_in_epoch"] == 2
        assert seq_state["task_state"]["ranks"][0]["anchor_batches_in_epoch"] == 1

        seen_anchor_lengths.clear()
        Trainer(
            _evo_tiny_cfg(
                seq_split_dir,
                pair_shard,
                init_from=base_export,
                anchor_train=str(seq_lens_shard),
                evo=EvoRunConfig(anchor_mode="mlm", anchor_fraction=0.5),
                max_steps=4,
                batch_size=2,
                gradient_accumulation_steps=1,
                pack_sequences=False,
                auto_resume=True,
            )
        ).train()
        assert seen_anchor_lengths == [unint_seq_batches[1]]
        assert seen_anchor_lengths[0] != unint_seq_batches[0]
