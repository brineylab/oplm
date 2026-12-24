"""Tests for Tier-1 OPLM.evo in-training evaluation tasks and indel variant loader."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from oplm.config import (
    DataConfig,
    EvalDatasetEntry,
    OplmConfig,
    ScheduleSpec,
    TrainConfig,
)
from oplm.data.tokenizer import get_tokenizer
from oplm.data.variant.loader import IndelVariantAssay, load_indel_variant_assays
from oplm.eval import Evaluator
from oplm.eval.registry import get_eval_task_class
from oplm.eval.tasks.base import EvalTask
from oplm.eval.tasks.evo_bridge import EvoBridgeTaskConfig
from oplm.eval.tasks.proteingym import ProteinGymEvalTask, ProteinGymTaskConfig
from oplm.eval.tasks.proteingym_clinical import (
    ProteinGymClinicalEvalTask,
    ProteinGymClinicalTaskConfig,
)
from oplm.eval.tasks.proteingym_indels import ProteinGymIndelTaskConfig
from oplm.evo.bridge import sample_evo_bridge
from oplm.evo.data import collate_evo_batch
from oplm.evo.loss import compute_evo_bregman_loss
from oplm.model import OplmConfig as OplmModelConfig
from oplm.model import OplmForMaskedLM
from oplm.model.evo_modules import EVO_AA_ORDER, EVO_AA_TOKEN_IDS, EvoRateOutputs
from oplm.model.modeling_oplm import OplmEvoOutput

if TYPE_CHECKING:
    from pathlib import Path

_WT_SHORT = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"  # 40 aa
_WT_ALT = "GIVEQCCTSICSLYQLENYCNFVNQHLCGSHLVEALYLVCGERGFFYTPK"  # 50 aa


def _make_evo_model(
    *,
    evo_enabled: bool = True,
    max_position_embeddings: int = 128,
    seed: int = 0,
) -> OplmForMaskedLM:
    torch.manual_seed(seed)
    cfg = OplmModelConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        max_position_embeddings=max_position_embeddings,
        norm_strategy="pre",
        evo_enabled=evo_enabled,
        evo_prior_sub_rate=0.6,
        evo_prior_indel_rate=0.1,
    )
    return OplmForMaskedLM(cfg).eval()


def _make_run_cfg(*, max_position_embeddings: int = 128) -> OplmConfig:
    return OplmConfig(
        model=OplmModelConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            vocab_size=33,
            max_position_embeddings=max_position_embeddings,
            norm_strategy="pre",
            evo_enabled=True,
        ),
        train=TrainConfig(wandb_enabled=False, seed=42),
        data=DataConfig(num_workers=0, pin_memory=False),
    )


def _write_pair_shard(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _build_nested_layer2_dir(root: Path) -> Path:
    short_rows = [
        {
            "pair_id": "short_0",
            "seq_a": "LAGVSERTIDPKQNFYMHWC",
            "seq_b": "LAGWSERTIDPKQNFYMHWC",
            "cigar": "3=1X16=",
            "distance_t": 0.12,
            "source": "trrosetta",
            "family_id": "fam_s0",
            "c30_cluster_id": "c30_s0",
            "db_source": "trrosetta",
        },
        {
            "pair_id": "short_1",
            "seq_a": "MKTAYIAKQRQISFVKSHFS",
            "seq_b": "MKTAYIAKQRISFVKSHFS",
            "cigar": "10=1D9=",
            "distance_t": 0.18,
            "source": "trrosetta",
            "family_id": "fam_s1",
            "c30_cluster_id": "c30_s1",
            "db_source": "trrosetta",
        },
    ]
    medium_rows = [
        {
            "pair_id": "med_0",
            "seq_a": "PKQNFYMHWCLAGVSERTID",
            "seq_b": "AAAPKQNFYHWCLAGVSERTID",
            "cigar": "3I6=1D13=",
            "distance_t": 0.42,
            "source": "trrosetta",
            "family_id": "fam_m0",
            "c30_cluster_id": "c30_m0",
            "db_source": "trrosetta",
        },
        {
            "pair_id": "med_1",
            "seq_a": "GIVEQCCTSICSLYQLENYC",
            "seq_b": "GIVEQAATSICSLYQLENYGG",
            "cigar": "5=2X12=1D2I",
            "distance_t": 0.65,
            "source": "trrosetta",
            "family_id": "fam_m1",
            "c30_cluster_id": "c30_m1",
            "db_source": "trrosetta",
        },
    ]
    deep_rows = [
        {
            "pair_id": "deep_0",
            "seq_a": "CWHMYFNQKPDITRESLAGV",
            "seq_b": "WHMYGAQKPDITRVSLAGVPP",
            "cigar": "1D4=2X7=1X5=2I",
            "distance_t": 1.15,
            "source": "trrosetta",
            "family_id": "fam_d0",
            "c30_cluster_id": "c30_d0",
            "db_source": "trrosetta",
        },
        {
            "pair_id": "deep_1",
            "seq_a": "ACDEFGHIKLMNPQRSTVWY",
            "seq_b": "GGACDEFGHLMNPQRSTVWD",
            "cigar": "2I7=2D10=1X",
            "distance_t": 1.85,
            "source": "trrosetta",
            "family_id": "fam_d1",
            "c30_cluster_id": "c30_d1",
            "db_source": "trrosetta",
        },
    ]
    _write_pair_shard(root / "short" / "shard-000.parquet", short_rows)
    _write_pair_shard(root / "medium" / "shard-000.parquet", medium_rows)
    _write_pair_shard(root / "deep" / "shard-000.parquet", deep_rows)
    return root


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


@dataclass
class _FakeRankAccelerator:
    process_index: int
    num_processes: int
    device: torch.device = torch.device("cpu")


# --------------------------------------------------------------------------- #
# Task 6.1: load_indel_variant_assays
# --------------------------------------------------------------------------- #


def test_load_indel_variant_assays_wt_resolution_and_reference_skipping(tmp_path: Path) -> None:
    """Resolve WT across column, companion reference CSV, FASTA, and consensus fallback."""
    # 1. Companion reference CSV (DMS_indels.csv) should be skipped as an assay,
    #    and provide WT for assay_ref.csv.
    _write_csv(
        tmp_path / "DMS_indels.csv",
        ["DMS_id", "DMS_filename", "target_seq"],
        [["assay_ref", "assay_ref.csv", _WT_SHORT]],
    )
    # 2. Companion per-assay FASTA for assay_fasta.csv.
    (tmp_path / "assay_fasta.fasta").write_text(f">assay_fasta\n{_WT_ALT[:30]}\n{_WT_ALT[30:]}\n")
    # 3. Shared wildtypes.fasta for assay_shared_fa.csv.
    (tmp_path / "wildtypes.fasta").write_text(f">assay_shared_fa protein\n{_WT_SHORT}\n")

    # assay_col.csv: explicit target_seq column + DMS_score_bin
    _write_csv(
        tmp_path / "assay_col.csv",
        ["mutated_sequence", "DMS_score", "DMS_score_bin", "target_seq"],
        [
            [_WT_SHORT[2:], -1.2, 0, _WT_SHORT],  # N-term del
            ["GG" + _WT_SHORT, 0.4, 1, _WT_SHORT],  # N-term ins
            [_WT_SHORT[:-3], 0.9, 1, _WT_SHORT],  # C-term del
        ],
    )
    # assay_ref.csv: no WT column, resolved via DMS_indels.csv; no DMS_score_bin
    _write_csv(
        tmp_path / "assay_ref.csv",
        ["mutated_sequence", "DMS_score"],
        [
            [_WT_SHORT + "PPP", 0.5],  # C-term ins
            [_WT_SHORT[:10] + _WT_SHORT[13:], -0.8],  # internal del
        ],
    )
    # assay_fasta.csv: resolved via assay_fasta.fasta
    _write_csv(
        tmp_path / "assay_fasta.csv",
        ["mutated_sequence", "DMS_score"],
        [
            [_WT_ALT[:10] + "W" + _WT_ALT[11:], 0.3],
            [_WT_ALT[:5] + _WT_ALT[8:], -0.4],
        ],
    )
    # assay_shared_fa.csv: resolved via wildtypes.fasta
    _write_csv(
        tmp_path / "assay_shared_fa.csv",
        ["mutated_sequence", "DMS_score"],
        [
            [_WT_SHORT[:4] + "AAA" + _WT_SHORT[4:], 0.1],
            [_WT_SHORT[:15] + _WT_SHORT[17:], -0.3],
        ],
    )
    # z_consensus.csv: no explicit WT anywhere -> fallback consensus WT detection
    _write_csv(
        tmp_path / "z_consensus.csv",
        ["mutated_sequence", "DMS_score"],
        [
            ["W" + _WT_SHORT[1:], -0.1],
            [_WT_SHORT[:5] + "G" + _WT_SHORT[6:], 0.2],
            [_WT_SHORT[:12] + "A" + _WT_SHORT[13:], 0.6],
            [_WT_SHORT[:15] + _WT_SHORT[17:], -0.9],
        ],
    )

    assays = load_indel_variant_assays(tmp_path)
    assert [a.name for a in assays] == [
        "assay_col",
        "assay_fasta",
        "assay_ref",
        "assay_shared_fa",
        "z_consensus",
    ]
    by_name = {a.name: a for a in assays}

    assert isinstance(by_name["assay_col"], IndelVariantAssay)
    assert by_name["assay_col"].wildtype == _WT_SHORT
    assert isinstance(by_name["assay_col"].labels, np.ndarray)
    assert by_name["assay_col"].bin_labels is not None
    assert by_name["assay_col"].bin_labels.tolist() == pytest.approx([0.0, 1.0, 1.0])

    assert by_name["assay_ref"].wildtype == _WT_SHORT
    assert by_name["assay_ref"].bin_labels is None
    assert by_name["assay_fasta"].wildtype == _WT_ALT
    assert by_name["assay_shared_fa"].wildtype == _WT_SHORT
    assert by_name["z_consensus"].wildtype == _WT_SHORT

    # max_assays applies AFTER skipping DMS_indels.csv, and single CSV path works cleanly.
    capped = load_indel_variant_assays(tmp_path, max_assays=2)
    assert [a.name for a in capped] == ["assay_col", "assay_fasta"]

    single = load_indel_variant_assays(tmp_path / "assay_ref.csv")
    assert len(single) == 1 and single[0].wildtype == _WT_SHORT


def test_load_indel_variant_assays_clinical_formats(tmp_path: Path) -> None:
    """Clinical indel loader parses PATHOGENIC/BENIGN and 0/1 and validates required columns."""
    _write_csv(
        tmp_path / "clin_text.csv",
        ["mutated_sequence", "protein_sequence", "DMS_bin_score"],
        [
            [_WT_SHORT[2:], _WT_SHORT, "PATHOGENIC"],
            ["GG" + _WT_SHORT, _WT_SHORT, "benign"],
            [_WT_SHORT[:-2], _WT_SHORT, "Pathogenic"],
        ],
    )
    _write_csv(
        tmp_path / "clin_num.csv",
        ["mutated_sequence", "protein_sequence", "DMS_bin_score"],
        [
            [_WT_SHORT[:10] + _WT_SHORT[12:], _WT_SHORT, 1],
            [_WT_SHORT[:10] + "A" + _WT_SHORT[10:], _WT_SHORT, 0],
        ],
    )

    assays = load_indel_variant_assays(tmp_path, clinical=True)
    assert [a.name for a in assays] == ["clin_num", "clin_text"]
    assert assays[0].labels.tolist() == pytest.approx([1.0, 0.0])
    assert assays[1].labels.tolist() == pytest.approx([1.0, 0.0, 1.0])

    bad_dir = tmp_path / "bad"
    _write_csv(
        bad_dir / "bad_label.csv",
        ["mutated_sequence", "protein_sequence", "DMS_bin_score"],
        [[_WT_SHORT[1:], _WT_SHORT, "VUS"]],
    )
    with pytest.raises(ValueError, match="clinical"):
        load_indel_variant_assays(bad_dir, clinical=True)


# --------------------------------------------------------------------------- #
# Task 6.2: EvoBridgeEvalTask (@register_eval_task("evo_bridge"))
# --------------------------------------------------------------------------- #


def test_evo_bridge_eval_task_reports_all_metrics_and_ck(tmp_path: Path) -> None:
    """Nested short/medium/deep Parquet tree yields all 12 deterministic finite metrics."""
    from accelerate import Accelerator

    import oplm.eval.tasks  # noqa: F401

    task_cls = get_eval_task_class("evo_bridge")
    data_dir = _build_nested_layer2_dir(tmp_path / "pairs")
    cfg = _make_run_cfg(max_position_embeddings=128)
    model = _make_evo_model(evo_enabled=True, max_position_embeddings=128)
    entry = EvalDatasetEntry(
        name="evo_val",
        path=str(data_dir),
        type="evo_bridge",
        schedule=ScheduleSpec("steps", 1),
        extra={"seed": 42, "batch_size": 2, "ck_num_sequences": 4},
    )
    task = task_cls(entry, cfg)
    accelerator = Accelerator(cpu=True)

    results_a = task.evaluate(model, accelerator)
    results_b = task.evaluate(model, accelerator)

    expected_keys = (
        "loss",
        "loss_short",
        "loss_medium",
        "loss_deep",
        "loss_sub",
        "loss_del",
        "loss_ins",
        "loss_mode1a",
        "loss_mode1b",
        "ins_del_ratio",
        "rate_calibration_ratio",
        "rate_cal_sub",
        "rate_cal_del",
        "rate_cal_ins",
        "rate_cal_short",
        "rate_cal_medium",
        "rate_cal_deep",
        "sub_aa_entropy",
        "ins_aa_entropy",
        "mode1a_budget_mae",
        "ck_consistency_jsd",
        "ck_rate_error",
        "rollout_len_ratio_t03",
        "rollout_len_ratio_t06",
        "rollout_seq_id_t03",
        "rollout_seq_id_t06",
        "rollout_blosum62_t03",
        "rollout_aa_jsd_t03",
        "rollout_mode1a_id_mae",
        "rollout_lock_preserved",
    )
    for key in expected_keys:
        assert key in results_a, f"missing metric {key!r}"
        assert math.isfinite(results_a[key]), f"non-finite metric {key!r}: {results_a[key]}"
        assert results_a[key] == pytest.approx(results_b[key], abs=1e-7)

    assert "mini_tree_jsd" not in results_a
    assert "mini_tree_site_rate_spearman" not in results_a
    assert results_a["ins_del_ratio"] > 0.0
    assert results_a["rate_calibration_ratio"] > 0.0
    assert results_a["sub_aa_entropy"] > 0.0
    assert results_a["ins_aa_entropy"] > 0.0
    assert results_a["mode1a_budget_mae"] >= 0.0
    assert results_a["ck_consistency_jsd"] >= 0.0
    assert results_a["ck_rate_error"] >= 0.0
    assert results_a["rollout_len_ratio_t03"] > 0.0
    assert results_a["rollout_len_ratio_t06"] > 0.0
    assert 0.0 <= results_a["rollout_seq_id_t03"] <= 1.0
    assert 0.0 <= results_a["rollout_seq_id_t06"] <= 1.0
    assert results_a["rollout_aa_jsd_t03"] >= 0.0
    assert results_a["rollout_mode1a_id_mae"] >= 0.0
    assert results_a["rollout_lock_preserved"] == pytest.approx(1.0)

    # Also check single-file Parquet path and Mode 1a fallback on a 1-pair slice
    # where random dropout drops budgets (seed=42 has r_budget < 0.50 on index 0).
    single_file = data_dir / "short" / "shard-000.parquet"
    entry_tiny = EvalDatasetEntry(
        name="evo_tiny",
        path=str(single_file),
        type="evo_bridge",
        schedule=ScheduleSpec("steps", 1),
        extra={"seed": 42, "max_pairs": 1, "batch_size": 1, "ck_num_sequences": 1},
    )
    tiny_res = task_cls(entry_tiny, cfg).evaluate(model, accelerator)
    assert math.isfinite(tiny_res["mode1a_budget_mae"]) and tiny_res["mode1a_budget_mae"] >= 0.0
    assert math.isfinite(tiny_res["ck_consistency_jsd"]) and tiny_res["ck_consistency_jsd"] >= 0.0
    assert math.isfinite(tiny_res["ck_rate_error"]) and tiny_res["ck_rate_error"] >= 0.0

    # Non-evo model must be rejected cleanly.
    non_evo = _make_evo_model(evo_enabled=False, max_position_embeddings=128)
    with pytest.raises(ValueError, match="evo_enabled"):
        task.evaluate(non_evo, accelerator)


def test_evo_bridge_distributed_global_aggregation_exactness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sharding unevenly across 2 ranks produces identical global aggregates to 1 rank."""
    from accelerate import Accelerator

    import oplm.eval.tasks  # noqa: F401
    import oplm.eval.tasks.evo_bridge as evo_bridge_mod

    task_cls = get_eval_task_class("evo_bridge")
    # Write 5 pairs (2 short, 2 medium, 1 deep) so 2-rank striping gets 3 vs 2 rows.
    rows = [
        {
            "pair_id": "p0",
            "seq_a": "LAGVSERTIDPKQNFYMHWC",
            "seq_b": "LAGWSERTIDPKQNFYMHWC",
            "cigar": "3=1X16=",
            "distance_t": 0.12,
        },
        {
            "pair_id": "p1",
            "seq_a": "MKTAYIAKQRQISFVKSHFS",
            "seq_b": "MKTAYIAKQRISFVKSHFS",
            "cigar": "10=1D9=",
            "distance_t": 0.18,
        },
        {
            "pair_id": "p2",
            "seq_a": "PKQNFYMHWCLAGVSERTID",
            "seq_b": "AAAPKQNFYHWCLAGVSERTID",
            "cigar": "3I6=1D13=",
            "distance_t": 0.42,
        },
        {
            "pair_id": "p3",
            "seq_a": "GIVEQCCTSICSLYQLENYC",
            "seq_b": "GIVEQAATSICSLYQLENYGG",
            "cigar": "5=2X12=1D2I",
            "distance_t": 0.65,
        },
        {
            "pair_id": "p4",
            "seq_a": "CWHMYFNQKPDITRESLAGV",
            "seq_b": "WHMYGAQKPDITRVSLAGVPP",
            "cigar": "1D4=2X7=1X5=2I",
            "distance_t": 1.15,
        },
    ]
    shard = tmp_path / "val.parquet"
    pq.write_table(pa.Table.from_pylist(rows), shard)

    cfg = _make_run_cfg(max_position_embeddings=128)
    model = _make_evo_model(evo_enabled=True, max_position_embeddings=128)
    entry = EvalDatasetEntry(
        name="evo_dist",
        path=str(shard),
        type="evo_bridge",
        schedule=ScheduleSpec("steps", 1),
        extra={"seed": 42, "batch_size": 2, "ck_num_sequences": 5},
        metrics=[
            "loss",
            "loss_short",
            "loss_medium",
            "loss_deep",
            "loss_sub",
            "loss_del",
            "loss_ins",
            "loss_mode1a",
            "loss_mode1b",
            "ins_del_ratio",
            "rate_calibration_ratio",
            "rate_cal_sub",
            "rate_cal_del",
            "rate_cal_ins",
            "rate_cal_short",
            "rate_cal_medium",
            "rate_cal_deep",
            "sub_aa_entropy",
            "ins_aa_entropy",
            "mode1a_budget_mae",
        ],
    )
    ref = task_cls(entry, cfg).evaluate(model, Accelerator(cpu=True))

    captured: list[Any] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            evo_bridge_mod,
            "gather_objects",
            lambda local, acc: captured.extend(local) or list(captured),
        )
        for rank in (0, 1):
            t = task_cls(entry, cfg)
            out = t.evaluate(
                model,
                _FakeRankAccelerator(process_index=rank, num_processes=2),  # type: ignore[arg-type]
            )
            if rank == 1:
                for k, v in ref.items():
                    assert out[k] == pytest.approx(v, abs=1e-6)


# --------------------------------------------------------------------------- #
# Task 6.3: ProteinGymIndelEvalTask (@register_eval_task("proteingym_indels"))
# --------------------------------------------------------------------------- #


def test_proteingym_indels_eval_task_dms_and_clinical(tmp_path: Path) -> None:
    """Verify proteingym_indels registers and scores DMS + clinical + compound indels cleanly."""
    from accelerate import Accelerator

    import oplm.eval.tasks  # noqa: F401

    task_cls = get_eval_task_class("proteingym_indels")
    cfg = _make_run_cfg(max_position_embeddings=128)
    model = _make_evo_model(evo_enabled=True, max_position_embeddings=128)
    accelerator = Accelerator(cpu=True)

    # DMS indel directory: one assay with DMS_score_bin (both classes),
    # one assay without DMS_score_bin, and one assay with single-class DMS_score_bin.
    dms_dir = tmp_path / "dms_indels"
    _write_csv(
        dms_dir / "assay_full.csv",
        ["mutated_sequence", "DMS_score", "DMS_score_bin", "wildtype"],
        [
            [_WT_SHORT[3:], -1.5, 0, _WT_SHORT],  # N-term del
            [_WT_SHORT[:-4], -1.1, 0, _WT_SHORT],  # C-term del
            ["GG" + _WT_SHORT, 0.2, 1, _WT_SHORT],  # N-term ins
            [_WT_SHORT + "PPP", 0.5, 1, _WT_SHORT],  # C-term ins
            [
                _WT_SHORT[:5] + "A" + _WT_SHORT[6:15] + "SS" + _WT_SHORT[15:25] + _WT_SHORT[28:],
                0.8,
                1,
                _WT_SHORT,
            ],  # compound sub + ins + del
        ],
    )
    _write_csv(
        dms_dir / "assay_nobin.csv",
        ["mutated_sequence", "DMS_score", "wildtype"],
        [
            [_WT_ALT[2:], -0.7, _WT_ALT],
            [_WT_ALT[:10] + "GG" + _WT_ALT[10:], 0.3, _WT_ALT],
            [_WT_ALT[:-2], 0.9, _WT_ALT],
        ],
    )
    _write_csv(
        dms_dir / "assay_oneclass.csv",
        ["mutated_sequence", "DMS_score", "DMS_score_bin", "wildtype"],
        [
            [_WT_SHORT[1:], 0.1, 1, _WT_SHORT],
            [_WT_SHORT + "AA", 0.6, 1, _WT_SHORT],
        ],
    )

    dms_entry = EvalDatasetEntry(
        name="pg_indels",
        path=str(dms_dir),
        type="proteingym_indels",
        schedule=ScheduleSpec("steps", 1),
        extra={"t_vep": 0.05, "batch_size": 2},
    )
    dms_metrics = task_cls(dms_entry, cfg).evaluate(model, accelerator)
    for key in ("spearman", "auroc", "top_k_precision"):
        assert key in dms_metrics
        assert math.isfinite(dms_metrics[key])
    assert -1.0 <= dms_metrics["spearman"] <= 1.0
    assert 0.0 <= dms_metrics["auroc"] <= 1.0
    assert 0.0 <= dms_metrics["top_k_precision"] <= 1.0

    # Clinical indel directory
    clin_dir = tmp_path / "clin_indels"
    _write_csv(
        clin_dir / "clin_a.csv",
        ["mutated_sequence", "protein_sequence", "DMS_bin_score"],
        [
            [_WT_SHORT[2:], _WT_SHORT, "PATHOGENIC"],
            [_WT_SHORT[:-2], _WT_SHORT, "BENIGN"],
            ["GG" + _WT_SHORT, _WT_SHORT, "Pathogenic"],
            [_WT_SHORT + "AA", _WT_SHORT, "Benign"],
        ],
    )
    clin_entry = EvalDatasetEntry(
        name="pg_clin_indels",
        path=str(clin_dir),
        type="proteingym_indels",
        schedule=ScheduleSpec("steps", 1),
        extra={"clinical": True, "t_vep": 0.05, "batch_size": 2},
    )
    clin_metrics = task_cls(clin_entry, cfg).evaluate(model, accelerator)
    for key in ("spearman", "auroc", "pooled_auroc", "top_k_precision"):
        assert key in clin_metrics
        assert math.isfinite(clin_metrics[key])
    assert 0.0 <= clin_metrics["auroc"] <= 1.0
    assert clin_metrics["pooled_auroc"] == pytest.approx(clin_metrics["auroc"], abs=1e-6)

    # length_normalize defaults to True, validates strict bool, and runs before clinical negation.
    assert ProteinGymIndelTaskConfig.from_extra({}).length_normalize is True
    assert (
        ProteinGymIndelTaskConfig.from_extra({"length_normalize": False}).length_normalize is False
    )
    with pytest.raises(ValueError, match="length_normalize"):
        ProteinGymIndelTaskConfig.from_extra({"length_normalize": "true"})

    # Construct a mixed deletion/insertion clinical assay where raw vs length-normalized CTMC LLR
    # produces measurably different scores (and verifies length_normalize applies before negation).
    from oplm.evo.vep import score_variants_ctmc

    clin_muts = [_WT_SHORT[2:], _WT_SHORT[:-2], "GG" + _WT_SHORT, _WT_SHORT + "AA"]
    raw_llrs = score_variants_ctmc(
        _WT_SHORT, clin_muts, model, get_tokenizer(), torch.device("cpu"), t_vep=0.05
    )
    norm_llrs = score_variants_ctmc(
        _WT_SHORT,
        clin_muts,
        model,
        get_tokenizer(),
        torch.device("cpu"),
        t_vep=0.05,
        length_normalize=True,
    )
    assert not np.allclose(raw_llrs, norm_llrs)
    clin_raw_entry = EvalDatasetEntry(
        name="pg_clin_indels_raw",
        path=str(clin_dir),
        type="proteingym_indels",
        schedule=ScheduleSpec("steps", 1),
        extra={"clinical": True, "t_vep": 0.05, "batch_size": 2, "length_normalize": False},
    )
    clin_raw_metrics = task_cls(clin_raw_entry, cfg).evaluate(model, accelerator)
    assert math.isfinite(clin_raw_metrics["auroc"]) and 0.0 <= clin_raw_metrics["auroc"] <= 1.0

    # Non-evo model must fail cleanly.
    non_evo = _make_evo_model(evo_enabled=False, max_position_embeddings=128)
    with pytest.raises(ValueError, match="evo_enabled"):
        task_cls(dms_entry, cfg).evaluate(non_evo, accelerator)


# --------------------------------------------------------------------------- #
# Task 6.4: ProteinGymEvalTask(scoring="ctmc")
# --------------------------------------------------------------------------- #


def test_proteingym_ctmc_scoring_option(tmp_path: Path) -> None:
    """ProteinGymEvalTask and ProteinGymClinicalEvalTask accept scoring='ctmc'."""
    from accelerate import Accelerator

    assert "ctmc" in ProteinGymTaskConfig.from_extra({"scoring": "ctmc", "t_vep": 0.05}).scoring
    assert ProteinGymTaskConfig.from_extra(
        {"scoring": "ctmc", "t_vep": 0.1}
    ).t_vep == pytest.approx(0.1)
    assert ProteinGymClinicalTaskConfig.from_extra({"scoring": "ctmc"}).scoring == "ctmc"
    with pytest.raises(ValueError, match="t_vep"):
        ProteinGymTaskConfig.from_extra({"scoring": "ctmc", "t_vep": 0.0})

    dms_dir = tmp_path / "pg_sub"
    _write_csv(
        dms_dir / "ubq_sub.csv",
        ["mutant", "DMS_score", "DMS_score_bin", "wildtype"],
        [
            ["M1A", -0.8, 0, _WT_SHORT],
            ["K2R", 0.3, 1, _WT_SHORT],
            ["T3S:A4G", 0.9, 1, _WT_SHORT],
            ["Y5F", -0.2, 0, _WT_SHORT],
        ],
    )
    cfg = _make_run_cfg(max_position_embeddings=128)
    model = _make_evo_model(evo_enabled=True, max_position_embeddings=128)
    accelerator = Accelerator(cpu=True)

    entry = EvalDatasetEntry(
        name="pg_ctmc",
        path=str(dms_dir),
        type="proteingym",
        schedule=ScheduleSpec("steps", 1),
        extra={"scoring": "ctmc", "t_vep": 0.05, "mask_batch_size": 2},
    )
    task = ProteinGymEvalTask(entry, cfg)
    metrics = task.evaluate(model, accelerator)
    for key in ("spearman", "auroc", "top_k_precision"):
        assert key in metrics and math.isfinite(metrics[key])

    # Clinical substitution with scoring="ctmc"
    clin_dir = tmp_path / "pg_clin_sub"
    _write_csv(
        clin_dir / "clin_sub.csv",
        ["mutant", "protein_sequence", "DMS_bin_score"],
        [
            ["M1A", _WT_SHORT, "Pathogenic"],
            ["K2R", _WT_SHORT, "Benign"],
            ["Y5F", _WT_SHORT, "Pathogenic"],
            ["I6L", _WT_SHORT, "Benign"],
        ],
    )
    clin_entry = EvalDatasetEntry(
        name="pg_clin_ctmc",
        path=str(clin_dir),
        type="proteingym_clinical",
        schedule=ScheduleSpec("steps", 1),
        extra={"scoring": "ctmc", "t_vep": 0.05},
    )
    clin_metrics = ProteinGymClinicalEvalTask(clin_entry, cfg).evaluate(model, accelerator)
    assert math.isfinite(clin_metrics["auroc"]) and 0.0 <= clin_metrics["auroc"] <= 1.0

    # Non-evo model must fail cleanly under scoring="ctmc".
    non_evo = _make_evo_model(evo_enabled=False, max_position_embeddings=128)
    with pytest.raises(ValueError, match="evo_enabled"):
        task.evaluate(non_evo, accelerator)


def test_load_indel_variant_assays_edge_cases(tmp_path: Path) -> None:
    """Validate error paths, WT marker consensus, .fa files, and max_assays=0."""
    with pytest.raises(FileNotFoundError):
        load_indel_variant_assays(tmp_path / "missing")
    with pytest.raises(ValueError, match="max_assays"):
        load_indel_variant_assays(tmp_path, max_assays=-1)

    # Empty dir returns []
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    assert load_indel_variant_assays(empty_dir) == []

    # Reference CSV alone returns []
    ref_only = tmp_path / "ref_only"
    _write_csv(ref_only / "reference.csv", ["DMS_id", "wildtype"], [["x", _WT_SHORT]])
    assert load_indel_variant_assays(ref_only) == []
    assert load_indel_variant_assays(ref_only, max_assays=0) == []

    # WT marker row in mutant column recovers exact WT; .fa companion works
    edge_dir = tmp_path / "edge"
    _write_csv(
        edge_dir / "wt_marker.csv",
        ["mutant", "mutated_sequence", "DMS_score"],
        [
            ["WT", _WT_SHORT, 0.0],
            ["del_1", _WT_SHORT[1:], -0.5],
        ],
    )
    (edge_dir / "fa_assay.fa").write_text(f">fa_assay\n{_WT_ALT}\n")
    _write_csv(
        edge_dir / "fa_assay.csv",
        ["mutated_sequence", "DMS_score"],
        [[_WT_ALT + "AA", 0.3]],
    )
    loaded = {a.name: a for a in load_indel_variant_assays(edge_dir)}
    assert loaded["wt_marker"].wildtype == _WT_SHORT
    assert loaded["fa_assay"].wildtype == _WT_ALT

    # Non-constant WT column raises
    bad_wt = tmp_path / "bad_wt"
    _write_csv(
        bad_wt / "varying.csv",
        ["mutated_sequence", "DMS_score", "wildtype"],
        [[_WT_SHORT[1:], 0.1, _WT_SHORT], [_WT_SHORT[:-1], 0.2, _WT_ALT]],
    )
    with pytest.raises(ValueError, match="single constant sequence"):
        load_indel_variant_assays(bad_wt)

    # Missing required column raises
    bad_col = tmp_path / "bad_col"
    _write_csv(bad_col / "missing.csv", ["mutated_sequence"], [[_WT_SHORT]])
    with pytest.raises(ValueError, match="missing required column"):
        load_indel_variant_assays(bad_col)


class _ConstantRateStubModel:
    """Constant-rate CTMC stub verifying exact Bregman parity and CK consistency."""

    def __init__(
        self, *, sub_rate: float = 0.4, del_rate: float = 0.05, ins_rate: float = 0.05
    ) -> None:
        self.config = OplmModelConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            vocab_size=33,
            max_position_embeddings=128,
            evo_enabled=True,
        )
        self.sub_rate = sub_rate
        self.del_rate = del_rate
        self.ins_rate = ins_rate
        self._param = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def parameters(self) -> Any:
        return iter((self._param,))

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        evo_time: torch.Tensor | None = None,
        sub_budget: torch.Tensor | None = None,
        has_sub_budget: torch.Tensor | None = None,
        indel_budget: torch.Tensor | None = None,
        has_indel_budget: torch.Tensor | None = None,
        locked_mask: torch.Tensor | None = None,
        return_evo_rates: bool = False,
    ) -> OplmEvoOutput:
        _ = (
            attention_mask,
            evo_time,
            sub_budget,
            has_sub_budget,
            indel_budget,
            has_indel_budget,
            locked_mask,
            return_evo_rates,
        )
        bsz, width = input_ids.shape
        device = input_ids.device
        aa_ids = torch.tensor(EVO_AA_TOKEN_IDS, dtype=torch.long, device=device)
        is_self = input_ids.unsqueeze(-1) == aa_ids.view(1, 1, -1)
        sub_logits = torch.zeros(
            (bsz, width, len(EVO_AA_ORDER)), dtype=torch.float32, device=device
        )
        sub_lp = torch.log_softmax(sub_logits.masked_fill(is_self, float("-inf")), dim=-1)
        ins_lp = torch.full(
            (bsz, width, len(EVO_AA_ORDER)),
            -math.log(len(EVO_AA_ORDER)),
            dtype=torch.float32,
            device=device,
        )
        rates = EvoRateOutputs(
            sub_rate=torch.full((bsz, width), self.sub_rate, dtype=torch.float32, device=device),
            sub_log_probs=sub_lp,
            del_rate=torch.full((bsz, width), self.del_rate, dtype=torch.float32, device=device),
            ins_rate=torch.full((bsz, width), self.ins_rate, dtype=torch.float32, device=device),
            ins_log_probs=ins_lp,
        )
        return OplmEvoOutput(
            loss=None,
            logits=torch.zeros((bsz, width, 33), dtype=torch.float32, device=device),
            evo_rates=rates,
        )


def test_evo_bridge_bregman_parity_and_constant_rate_ck_consistency(tmp_path: Path) -> None:
    """Verify evo_bridge matches compute_evo_bregman_loss and passes constant-rate CK check."""
    from accelerate import Accelerator

    import oplm.eval.tasks  # noqa: F401

    # Generate 48 distinct seq_a rows across short/medium/deep so CK Monte Carlo noise is low.
    aa_cycle = "LAGVSERTIDPKQNFYMHWC"
    rows: list[dict[str, Any]] = []
    for i in range(48):
        rot = aa_cycle[i % 20 :] + aa_cycle[: i % 20]
        seq_a = (rot * 2)[:32]
        seq_b = "W" + seq_a[1:16] + "G" + seq_a[17:]
        cigar = "1X15=1X15="
        dist_t = (0.12, 0.45, 1.10)[i % 3]
        rows.append(
            {
                "pair_id": f"p_{i}",
                "seq_a": seq_a,
                "seq_b": seq_b,
                "cigar": cigar,
                "distance_t": dist_t,
            }
        )
    shard = tmp_path / "pairs.parquet"
    pq.write_table(pa.Table.from_pylist(rows), shard)

    cfg = _make_run_cfg(max_position_embeddings=128)
    model = _make_evo_model(evo_enabled=True, max_position_embeddings=128)
    tok = get_tokenizer()
    accelerator = Accelerator(cpu=True)

    # 1. Exact parity against compute_evo_bregman_loss on the full batch
    task_cls = get_eval_task_class("evo_bridge")
    assert issubclass(task_cls, EvalTask)
    entry = EvalDatasetEntry(
        name="evo_parity",
        path=str(shard),
        type="evo_bridge",
        schedule=ScheduleSpec("steps", 1),
        extra={"seed": 42, "batch_size": 7, "ck_num_sequences": 0},
    )
    bridge_res = task_cls(entry, cfg).evaluate(model, accelerator)

    samples = [
        sample_evo_bridge(
            r["seq_a"],
            r["seq_b"],
            r["cigar"],
            r["distance_t"],
            rng=np.random.default_rng(np.random.SeedSequence([42, 0, idx])),
            max_seq_len=126,
            t_min=float(model.config.evo_t_min),
        )
        for idx, r in enumerate(rows)
    ]
    full_batch = collate_evo_batch(samples, tok, max_len=128, pack=False)
    with torch.inference_mode():
        out = model(
            input_ids=full_batch["input_ids"],
            attention_mask=full_batch["attention_mask"],
            evo_time=full_batch["evo_time"],
            sub_budget=full_batch["sub_budget"],
            has_sub_budget=full_batch["has_sub_budget"],
            indel_budget=full_batch["indel_budget"],
            has_indel_budget=full_batch["has_indel_budget"],
            locked_mask=full_batch["locked_mask"],
            return_evo_rates=True,
        )
        assert out.evo_rates is not None
        expected = compute_evo_bregman_loss(out.evo_rates, full_batch)

    assert bridge_res["loss"] == pytest.approx(float(expected.loss.item()), abs=1e-5)
    for k in (
        "loss_short",
        "loss_medium",
        "loss_deep",
        "loss_sub",
        "loss_del",
        "loss_ins",
        "ins_del_ratio",
        "rate_calibration_ratio",
        "rate_cal_sub",
        "rate_cal_short",
        "rate_cal_medium",
        "rate_cal_deep",
        "sub_aa_entropy",
        "ins_aa_entropy",
    ):
        assert bridge_res[k] == pytest.approx(expected.metrics[k], abs=1e-5)

    # 2. Constant-rate oracle CK check: ck_rate_error < 0.05 and ck_consistency_jsd < 0.05
    oracle = _ConstantRateStubModel(sub_rate=0.4, del_rate=0.05, ins_rate=0.05)
    ck_entry = EvalDatasetEntry(
        name="evo_ck_oracle",
        path=str(shard),
        type="evo_bridge",
        schedule=ScheduleSpec("steps", 1),
        extra={"seed": 42, "batch_size": 16, "ck_num_sequences": 48},
    )
    ck_res = task_cls(ck_entry, cfg).evaluate(oracle, accelerator)  # type: ignore[arg-type]
    assert ck_res["ck_rate_error"] < 0.05
    assert ck_res["ck_consistency_jsd"] < 0.05
    assert 0.95 <= ck_res["ins_del_ratio"] <= 1.20

    # 3. Zero pairs (max_pairs=0) yields finite zeros
    zero_entry = EvalDatasetEntry(
        name="evo_zero",
        path=str(shard),
        type="evo_bridge",
        schedule=ScheduleSpec("steps", 1),
        extra={"max_pairs": 0},
    )
    zero_res = task_cls(zero_entry, cfg).evaluate(model, accelerator)
    assert all(v == 0.0 for v in zero_res.values())


def test_proteingym_indels_edge_cases_sharding_and_evaluator_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check config errors, uneven rank sharding, context skips, and Evaluator integration."""
    from accelerate import Accelerator

    import oplm.eval.tasks.proteingym_indels as pg_indels_mod

    # Config validation
    with pytest.raises(ValueError, match="seed"):
        EvoBridgeTaskConfig.from_extra({"seed": -1})
    with pytest.raises(ValueError, match="batch_size"):
        EvoBridgeTaskConfig.from_extra({"batch_size": True})
    with pytest.raises(ValueError, match="clinical"):
        ProteinGymIndelTaskConfig.from_extra({"clinical": "true"})
    with pytest.raises(ValueError, match="t_vep"):
        ProteinGymIndelTaskConfig.from_extra({"t_vep": -0.1})

    task_cls = get_eval_task_class("proteingym_indels")
    assert issubclass(task_cls, EvalTask)

    # Build 3 assays + 1 oversized assay that must be skipped under max_position_embeddings=64
    indel_dir = tmp_path / "indels"
    for idx, wt in enumerate((_WT_SHORT, _WT_ALT, _WT_SHORT)):
        _write_csv(
            indel_dir / f"a_{idx}.csv",
            ["mutated_sequence", "DMS_score", "DMS_score_bin", "wildtype"],
            [
                [wt[2:], -1.0 - idx * 0.2, 0, wt],
                ["GG" + wt, 0.2 + idx * 0.1, 1, wt],
                [wt[:-2], 0.8 + idx * 0.1, 1, wt],
            ],
        )
    long_wt = "A" * 70
    _write_csv(
        indel_dir / "z_too_long.csv",
        ["mutated_sequence", "DMS_score", "wildtype"],
        [[long_wt[1:], 0.5, long_wt], [long_wt + "G", 0.1, long_wt]],
    )

    cfg = _make_run_cfg(max_position_embeddings=64)
    model = _make_evo_model(evo_enabled=True, max_position_embeddings=64)
    entry = EvalDatasetEntry(
        name="indels",
        path=str(indel_dir),
        type="proteingym_indels",
        schedule=ScheduleSpec("steps", 1),
        extra={"t_vep": 0.05, "batch_size": 2},
    )
    ref = task_cls(entry, cfg).evaluate(model, Accelerator(cpu=True))
    assert all(math.isfinite(v) for v in ref.values())

    # 2-rank uneven sharding (4 assays -> 2 vs 2, 3 scorable -> 2 vs 1) matches 1-rank result
    captured: list[Any] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            pg_indels_mod,
            "gather_objects",
            lambda local, acc: captured.extend(local) or list(captured),
        )
        for rank in (0, 1):
            out = task_cls(entry, cfg).evaluate(
                model,
                _FakeRankAccelerator(process_index=rank, num_processes=2),  # type: ignore[arg-type]
            )
            if rank == 1:
                for k, v in ref.items():
                    assert out[k] == pytest.approx(v, abs=1e-6)

    # Single-class clinical indels yield finite 0.0 (never NaN)
    clin_single = tmp_path / "clin_single"
    _write_csv(
        clin_single / "one_class.csv",
        ["mutated_sequence", "protein_sequence", "DMS_bin_score"],
        [[_WT_SHORT[1:], _WT_SHORT, "BENIGN"], [_WT_SHORT + "G", _WT_SHORT, "BENIGN"]],
    )
    clin_entry = EvalDatasetEntry(
        name="clin_one",
        path=str(clin_single),
        type="proteingym_indels",
        schedule=ScheduleSpec("steps", 1),
        extra={"clinical": True},
    )
    clin_one_res = task_cls(clin_entry, cfg).evaluate(model, Accelerator(cpu=True))
    assert all(math.isfinite(v) for v in clin_one_res.values())
    assert clin_one_res["auroc"] == 0.0

    # End-to-end Evaluator wiring with evo_bridge + proteingym_indels + proteingym(ctmc)
    pair_dir = _build_nested_layer2_dir(tmp_path / "evo_pairs")
    sub_dir = tmp_path / "pg_sub"
    _write_csv(
        sub_dir / "s.csv",
        ["mutant", "DMS_score", "DMS_score_bin", "wildtype"],
        [["M1A", -0.5, 0, _WT_SHORT], ["K2R", 0.5, 1, _WT_SHORT]],
    )
    eval_cfg = OplmConfig(
        model=OplmModelConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            vocab_size=33,
            max_position_embeddings=64,
            norm_strategy="pre",
            evo_enabled=True,
        ),
        train=TrainConfig(wandb_enabled=False, seed=42),
        data=DataConfig(
            num_workers=0,
            pin_memory=False,
            eval={
                "bridge": {
                    "path": str(pair_dir),
                    "type": "evo_bridge",
                    "every": {"steps": 1},
                    "ck_num_sequences": 2,
                    "batch_size": 2,
                },
                "indels": {
                    "path": str(indel_dir),
                    "type": "proteingym_indels",
                    "every": {"steps": 1},
                },
                "subs": {
                    "path": str(sub_dir),
                    "type": "proteingym",
                    "every": {"steps": 1},
                    "scoring": "ctmc",
                },
            },
        ),
    )
    evaluator = Evaluator(eval_cfg)
    model.train()
    from oplm.eval import EvalContext

    ctx = EvalContext(
        global_step=1,
        epoch=0,
        tokens_seen=100,
        steps_delta=1,
        tokens_delta=100,
        epoch_delta=0,
        is_final=False,
    )
    ev_out = evaluator.run_due(ctx, model, Accelerator(cpu=True))
    assert model.training is True
    assert "eval/bridge/loss" in ev_out and math.isfinite(ev_out["eval/bridge/loss"])
    assert "eval/bridge/ck_consistency_jsd" in ev_out
    assert "eval/indels/spearman" in ev_out and math.isfinite(ev_out["eval/indels/spearman"])
    assert "eval/subs/spearman" in ev_out and math.isfinite(ev_out["eval/subs/spearman"])


def test_evo_bridge_load_pair_rows_filters_invalid_distance_t_and_ck_skips_gotoh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _load_pair_rows skips null/NaN/inf/negative distance_t and CK skips Gotoh."""
    from accelerate import Accelerator

    import oplm.evo.vep as vep_mod
    from oplm.eval.tasks.evo_bridge import _load_pair_rows

    shard = tmp_path / "mixed_pairs.parquet"
    _write_pair_shard(
        shard,
        [
            {
                "pair_id": "ok_zero",
                "seq_a": "LAGVSERTID",
                "seq_b": "LAGWSERTID",
                "cigar": "3=1X6=",
                "distance_t": 0.0,
                "source": "trrosetta",
                "family_id": "f0",
                "c30_cluster_id": "c0",
                "db_source": "trrosetta",
            },
            {
                "pair_id": "bad_none",
                "seq_a": "LAGVSERTID",
                "seq_b": "LAGWSERTID",
                "cigar": "3=1X6=",
                "distance_t": None,
                "source": "trrosetta",
                "family_id": "f1",
                "c30_cluster_id": "c1",
                "db_source": "trrosetta",
            },
            {
                "pair_id": "bad_nan",
                "seq_a": "LAGVSERTID",
                "seq_b": "LAGWSERTID",
                "cigar": "3=1X6=",
                "distance_t": float("nan"),
                "source": "trrosetta",
                "family_id": "f2",
                "c30_cluster_id": "c2",
                "db_source": "trrosetta",
            },
            {
                "pair_id": "bad_pos_inf",
                "seq_a": "LAGVSERTID",
                "seq_b": "LAGWSERTID",
                "cigar": "3=1X6=",
                "distance_t": float("inf"),
                "source": "trrosetta",
                "family_id": "f3",
                "c30_cluster_id": "c3",
                "db_source": "trrosetta",
            },
            {
                "pair_id": "bad_neg_inf",
                "seq_a": "LAGVSERTID",
                "seq_b": "LAGWSERTID",
                "cigar": "3=1X6=",
                "distance_t": float("-inf"),
                "source": "trrosetta",
                "family_id": "f4",
                "c30_cluster_id": "c4",
                "db_source": "trrosetta",
            },
            {
                "pair_id": "bad_neg",
                "seq_a": "LAGVSERTID",
                "seq_b": "LAGWSERTID",
                "cigar": "3=1X6=",
                "distance_t": -0.25,
                "source": "trrosetta",
                "family_id": "f5",
                "c30_cluster_id": "c5",
                "db_source": "trrosetta",
            },
            {
                "pair_id": "ok_pos",
                "seq_a": "PKQNFYMHWC",
                "seq_b": "PKQNFYAHWC",
                "cigar": "6=1X3=",
                "distance_t": 0.5,
                "source": "trrosetta",
                "family_id": "f6",
                "c30_cluster_id": "c6",
                "db_source": "trrosetta",
            },
        ],
    )
    loaded = _load_pair_rows(shard, max_pairs=None, seed=42)
    assert len(loaded) == 2
    assert loaded[0][3] == pytest.approx(0.0)
    assert loaded[1][3] == pytest.approx(0.5)

    def _forbid_gotoh(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("extract_variant_edits must not run during evo_bridge CK rollout")

    monkeypatch.setattr(vep_mod, "extract_variant_edits", _forbid_gotoh)

    task_cls = get_eval_task_class("evo_bridge")
    cfg = _make_run_cfg(max_position_embeddings=64)
    model = _make_evo_model(evo_enabled=True, max_position_embeddings=64)
    entry = EvalDatasetEntry(
        name="evo_no_gotoh",
        path=str(shard),
        type="evo_bridge",
        schedule=ScheduleSpec("steps", 1),
        extra={"seed": 42, "batch_size": 2, "ck_num_sequences": 2},
    )
    res = task_cls(entry, cfg).evaluate(model, Accelerator(cpu=True))
    assert math.isfinite(res["ck_consistency_jsd"])
    assert math.isfinite(res["ck_rate_error"])


def test_load_indel_variant_assays_parent_reference_files_layout(tmp_path: Path) -> None:
    """Resolve WT from ProteinGym's ../../reference_files/{DMS,clinical}_indels.csv layout."""
    indels_dir = tmp_path / "ProteinGym" / "DMS" / "indels"
    ref_dir = tmp_path / "ProteinGym" / "reference_files"
    _write_csv(
        ref_dir / "DMS_indels.csv",
        ["DMS_id", "DMS_filename", "target_seq"],
        [["CAPSD_TEST", "CAPSD_TEST.csv", _WT_SHORT]],
    )
    _write_csv(
        indels_dir / "CAPSD_TEST.csv",
        ["mutated_sequence", "DMS_score", "DMS_score_bin"],
        [
            [_WT_SHORT[2:], -1.2, 0],
            ["GG" + _WT_SHORT, 0.7, 1],
            [_WT_SHORT[:10] + _WT_SHORT[12:], -0.5, 0],
        ],
    )
    assays = load_indel_variant_assays(indels_dir)
    assert len(assays) == 1
    assert assays[0].name == "CAPSD_TEST"
    assert assays[0].wildtype == _WT_SHORT


def test_clinical_indels_official_proteingym_schemas_and_pooled_auroc(tmp_path: Path) -> None:
    """Support official ProteinGym clinical/indels schemas and pooled AUROC across 1-class genes."""
    from accelerate import Accelerator

    import oplm.eval.tasks  # noqa: F401

    clin_dir = tmp_path / "ProteinGym" / "clinical" / "indels"
    ref_dir = tmp_path / "ProteinGym" / "reference_files"
    _write_csv(
        ref_dir / "clinical_indels.csv",
        ["DMS_id", "DMS_filename", "target_seq", "mutated_sequence_column", "dataset"],
        [
            ["NP_000007.1", "NP_000007.1.csv", _WT_SHORT, "mutated_sequence", "ClinVar"],
            ["NP_001077072.1", "NP_001077072.1.csv", _WT_SHORT, "mutated_sequence", "ClinVar"],
            ["UPI0000001", "UPI0000001.csv", _WT_ALT, "mutated_sequence", "gnomAD"],
        ],
    )
    # Standard ClinVar clinical/indels schema (DMS_score_bin + protein_sequence), Pathogenic-only
    _write_csv(
        clin_dir / "NP_000007.1.csv",
        ["protein_sequence", "mutated_sequence", "DMS_score_bin"],
        [
            [_WT_SHORT, _WT_SHORT[3:], "Pathogenic"],
            [_WT_SHORT, _WT_SHORT[:10] + _WT_SHORT[13:], "Pathogenic"],
        ],
    )
    # ClinVar edge-case schema with protein_sequence_mutated + DMS_score_bin
    _write_csv(
        clin_dir / "NP_001077072.1.csv",
        ["protein_sequence", "protein_sequence_mutated", "DMS_score_bin"],
        [
            [_WT_SHORT, "GG" + _WT_SHORT, "Pathogenic"],
        ],
    )
    # gnomAD UPI schema (no protein_sequence column, label "0" benign; WT from clinical_indels.csv)
    _write_csv(
        clin_dir / "UPI0000001.csv",
        ["mutated_sequence", "DMS_score_bin"],
        [
            [_WT_ALT[:-2], "0"],
            [_WT_ALT + "AA", "0"],
        ],
    )

    loaded = {a.name: a for a in load_indel_variant_assays(clin_dir, clinical=True)}
    assert sorted(loaded) == ["NP_000007.1", "NP_001077072.1", "UPI0000001"]
    assert loaded["NP_000007.1"].labels.tolist() == pytest.approx([1.0, 1.0])
    assert loaded["NP_001077072.1"].wildtype == _WT_SHORT
    assert loaded["NP_001077072.1"].mutated_sequences == ["GG" + _WT_SHORT]
    assert loaded["UPI0000001"].wildtype == _WT_ALT
    assert loaded["UPI0000001"].labels.tolist() == pytest.approx([0.0, 0.0])

    # Every individual file is single-class, so per-gene auroc is 0.0, while pooled_auroc
    # scores all 5 ClinVar Pathogenic + gnomAD Benign variants together cleanly.
    task_cls = get_eval_task_class("proteingym_indels")
    cfg = _make_run_cfg(max_position_embeddings=128)
    model = _make_evo_model(evo_enabled=True, max_position_embeddings=128)
    entry = EvalDatasetEntry(
        name="pg_clin_official",
        path=str(clin_dir),
        type="proteingym_indels",
        schedule=ScheduleSpec("steps", 1),
        extra={"clinical": True, "t_vep": 0.05, "batch_size": 2},
    )
    res = task_cls(entry, cfg).evaluate(model, Accelerator(cpu=True))
    assert res["auroc"] == 0.0
    assert math.isfinite(res["pooled_auroc"]) and 0.0 <= res["pooled_auroc"] <= 1.0


def test_proteingym_indels_distributed_large_assay_sharding_exactness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cooperative mutant sharding of large indel assays matches 1-rank scores exactly."""
    from accelerate import Accelerator

    import oplm.eval.tasks  # noqa: F401
    import oplm.eval.tasks.proteingym_indels as indels_mod

    dms_dir = tmp_path / "dms_indels"
    _write_csv(
        dms_dir / "big_assay.csv",
        ["mutated_sequence", "DMS_score", "DMS_score_bin", "wildtype"],
        [
            [_WT_SHORT[1:], -1.4, 0, _WT_SHORT],
            [_WT_SHORT[3:], -0.9, 0, _WT_SHORT],
            ["AA" + _WT_SHORT, 0.2, 1, _WT_SHORT],
            [_WT_SHORT + "PP", 0.6, 1, _WT_SHORT],
            [_WT_SHORT[:8] + _WT_SHORT[10:], -0.3, 0, _WT_SHORT],
        ],
    )
    _write_csv(
        dms_dir / "small_assay.csv",
        ["mutated_sequence", "DMS_score", "wildtype"],
        [
            [_WT_ALT[2:], -0.7, _WT_ALT],
            [_WT_ALT + "GG", 0.8, _WT_ALT],
        ],
    )

    cfg = _make_run_cfg(max_position_embeddings=128)
    model = _make_evo_model(evo_enabled=True, max_position_embeddings=128)
    entry = EvalDatasetEntry(
        name="pg_indels_dist",
        path=str(dms_dir),
        type="proteingym_indels",
        schedule=ScheduleSpec("steps", 1),
        extra={"t_vep": 0.05, "batch_size": 2},
    )
    task_cls = get_eval_task_class("proteingym_indels")
    ref = task_cls(entry, cfg).evaluate(model, Accelerator(cpu=True))

    # Simulate 2-rank execution with a 2-phase barrier gather matching dist.all_gather_object.
    with monkeypatch.context() as mp:
        mp.setattr(indels_mod, "_SHARD_MUTANTS_THRESHOLD", 3)
        phase_buffers: dict[int, list[Any]] = {}
        call_counts = {0: 0, 1: 0}

        # Run rank 0 and rank 1 sequentially by precomputing each rank's large-assay shard first.
        tasks = [task_cls(entry, cfg) for _ in (0, 1)]
        for t in tasks:
            t._assays = load_indel_variant_assays(dms_dir)
            t._tokenizer = get_tokenizer()
        big = next(a for a in tasks[0]._assays if a.name == "big_assay")
        small = next(a for a in tasks[0]._assays if a.name == "small_assay")

        # Verify large-assay mutant gather reproduces exact 1-rank metrics.
        shard_items: list[tuple[int, bool, Any]] = []
        for rank in (0, 1):
            local_muts = big.mutated_sequences[rank::2]
            from oplm.evo.vep import score_variants_ctmc

            local_llr = score_variants_ctmc(
                big.wildtype,
                local_muts,
                model,
                tasks[rank]._tokenizer,
                torch.device("cpu"),
                t_vep=0.05,
                batch_size=2,
                length_normalize=True,
            )
            shard_items.append((rank, True, local_llr))

        def _fake_gather(local: list[Any], acc: Any) -> list[Any]:
            idx = call_counts[acc.process_index]
            call_counts[acc.process_index] = idx + 1
            if idx == 0:
                return list(shard_items)
            phase_buffers.setdefault(idx, []).extend(local)
            return list(phase_buffers[idx])

        mp.setattr(indels_mod, "gather_objects", _fake_gather)
        out = {}
        for rank in (0, 1):
            out = tasks[rank].evaluate(
                model,
                _FakeRankAccelerator(process_index=rank, num_processes=2),  # type: ignore[arg-type]
            )
        assert small.name == "small_assay"
        for k, v in ref.items():
            assert out[k] == pytest.approx(v, abs=1e-6)


def test_ema_buffer_sync_survives_inference_mode_lazy_cache_rebuild() -> None:
    """Lazy RoPE/EvoCTMCHead buffer rebuilds under inference_mode must not break EMA sync."""
    from oplm.training.ema import build_ema, sync_ema_buffers

    model = _make_evo_model(evo_enabled=True, max_position_embeddings=64)
    # Simulate HF meta-device fast-init where lazy caches rebuild on first real forward.
    for block in model.oplm.backbone.layers:
        block.attention.rotary._cache_initialized = False
    assert model.evo_head is not None
    model.evo_head._tables_initialized = False

    ema = build_ema(model, decay=0.999)
    input_ids = torch.tensor([[0, 4, 5, 6, 7, 2]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    evo_time = torch.full_like(input_ids, 0.5, dtype=torch.float32)

    with torch.inference_mode():
        _ = ema.module(
            input_ids=input_ids,
            attention_mask=attention_mask,
            evo_time=evo_time,
            return_evo_rates=True,
        )
    # Must succeed outside inference_mode (previously raised RuntimeError on inference tensors).
    sync_ema_buffers(ema, model)


def test_evo_bridge_rollout_disable_config_validation_and_mini_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify rollout_num_sequences=0 disabling, new config checks, and opt-in mini-trees."""
    from accelerate import Accelerator

    import oplm.eval.tasks  # noqa: F401
    import oplm.eval.tasks.evo_bridge as evo_bridge_mod

    task_cls = get_eval_task_class("evo_bridge")
    data_dir = _build_nested_layer2_dir(tmp_path / "pairs")
    cfg = _make_run_cfg(max_position_embeddings=128)
    model = _make_evo_model(evo_enabled=True, max_position_embeddings=128)
    accelerator = Accelerator(cpu=True)

    # 1. Config validation for new fields
    with pytest.raises(ValueError, match="rollout_num_sequences"):
        EvoBridgeTaskConfig.from_extra({"rollout_num_sequences": -1})
    with pytest.raises(ValueError, match="rollout_num_sequences"):
        EvoBridgeTaskConfig.from_extra({"rollout_num_sequences": True})
    with pytest.raises(ValueError, match="tree_max_families"):
        EvoBridgeTaskConfig.from_extra({"tree_max_families": 0})
    with pytest.raises(ValueError, match="tree_max_leaves"):
        EvoBridgeTaskConfig.from_extra({"tree_max_leaves": 1})
    with pytest.raises(ValueError, match="trees_dir"):
        EvoBridgeTaskConfig.from_extra({"trees_dir": "   "})

    # Requesting mini-tree metrics without trees_dir fails at task construction.
    bad_tree_entry = EvalDatasetEntry(
        name="evo_bad_tree",
        path=str(data_dir),
        type="evo_bridge",
        schedule=ScheduleSpec("steps", 1),
        metrics=["loss", "mini_tree_jsd"],
    )
    with pytest.raises(ValueError, match="trees_dir"):
        task_cls(bad_tree_entry, cfg)

    # 2. rollout_num_sequences=0 skips all rollout probes and emits no rollout_* keys.
    no_roll_entry = EvalDatasetEntry(
        name="evo_no_roll",
        path=str(data_dir),
        type="evo_bridge",
        schedule=ScheduleSpec("steps", 1),
        extra={"seed": 42, "batch_size": 2, "ck_num_sequences": 0, "rollout_num_sequences": 0},
    )

    def _forbid_evolve(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("evolve_batch must not run when ck=0 and rollout=0")

    with monkeypatch.context() as mp:
        mp.setattr(evo_bridge_mod, "evolve_batch", _forbid_evolve)
        no_roll_res = task_cls(no_roll_entry, cfg).evaluate(model, accelerator)
    assert not any(k.startswith("rollout_") for k in no_roll_res)
    assert "loss_mode1a" in no_roll_res and "loss_mode1b" in no_roll_res

    # 3. Synthetic PEINT trees_dir with .a3m (with lowercase insertions + > tree_max_leaves)
    #    and .fasta family -> opt-in mini_tree_jsd and mini_tree_site_rate_spearman.
    trees_dir = tmp_path / "peint_trees"
    trees_dir.mkdir()
    # Family A (.nwk with 5 leaves > tree_max_leaves=3, + .a3m with lowercase inserts)
    (trees_dir / "fam_a.nwk").write_text(
        "(((leaf1:0.10,leaf2:0.12):0.08,leaf3:0.15):0.05,(leaf4:0.14,leaf5:0.16):0.09);\n",
        encoding="utf-8",
    )
    # Conserved first 6 cols, increasingly variable trailing cols
    (trees_dir / "fam_a.a3m").write_text(
        ">query\n"
        "LAGVSEACDEFGHIKLMNPQ\n"
        ">leaf1\n"
        "LAGVSEaaACDEFGHIKLWPYQ\n"
        ">leaf2\n"
        "LAGVSEACDEFGYRKVMWCD\n"
        ">leaf3\n"
        "LAGVSEACDEFGHTQILKWE\n"
        ">leaf4\n"
        "LAGVSEACDEFGVNSRYMHF\n",
        encoding="utf-8",
    )
    # Family B (.nwk + .fasta)
    (trees_dir / "fam_b.nwk").write_text(
        "(b1:0.12,(b2:0.08,b3:0.11):0.07);\n",
        encoding="utf-8",
    )
    (trees_dir / "fam_b.fasta").write_text(
        ">b1\nMKTAYIAKQRQISFVKSHFS\n>b2\nMKTAYIAKQRQISWVMGHFY\n>b3\nMKTAYIAKQRQISLVNAHFD\n",
        encoding="utf-8",
    )

    tree_entry = EvalDatasetEntry(
        name="evo_trees",
        path=str(data_dir),
        type="evo_bridge",
        schedule=ScheduleSpec("steps", 1),
        extra={
            "seed": 42,
            "batch_size": 2,
            "ck_num_sequences": 0,
            "rollout_num_sequences": 0,
            "trees_dir": str(trees_dir),
            "tree_max_families": 4,
            "tree_max_leaves": 3,
        },
    )
    tree_task = task_cls(tree_entry, cfg)
    assert "mini_tree_jsd" in tree_task.metrics
    assert "mini_tree_site_rate_spearman" in tree_task.metrics
    tree_res_1 = tree_task.evaluate(model, accelerator)
    tree_res_2 = tree_task.evaluate(model, accelerator)
    assert 0.0 <= tree_res_1["mini_tree_jsd"] <= 1.0
    assert -1.0 <= tree_res_1["mini_tree_site_rate_spearman"] <= 1.0
    assert tree_res_1["mini_tree_jsd"] == pytest.approx(tree_res_2["mini_tree_jsd"], abs=1e-7)
    assert tree_res_1["mini_tree_site_rate_spearman"] == pytest.approx(
        tree_res_2["mini_tree_site_rate_spearman"], abs=1e-7
    )

    # Verify site-rate Spearman equals +1.0 when predicted sub_rate increases strictly with position
    # on a family whose column entropy increases strictly with position.
    mono_dir = tmp_path / "mono_trees"
    mono_dir.mkdir()
    (mono_dir / "mono.nwk").write_text("(l1:0.1,l2:0.1);\n", encoding="utf-8")
    # 4 columns with entropies: col0=0 (all A), col1=log(2) (2 AAs), col2=log(3), col3=log(4)
    (mono_dir / "mono.fasta").write_text(
        ">s1\nAAAA\n>s2\nAAAC\n>s3\nAACG\n>s4\nACGT\n",
        encoding="utf-8",
    )

    class _MonotonicRateStub(_ConstantRateStubModel):
        def __call__(self, input_ids: torch.Tensor, **kwargs: Any) -> OplmEvoOutput:
            out = super().__call__(input_ids, **kwargs)
            assert out.evo_rates is not None
            _, width = input_ids.shape
            ramp = torch.arange(1, width + 1, dtype=torch.float32, device=input_ids.device) * 0.1
            out.evo_rates.sub_rate = ramp.unsqueeze(0).expand_as(out.evo_rates.sub_rate)
            return out

    mono_entry = EvalDatasetEntry(
        name="evo_mono",
        path=str(data_dir),
        type="evo_bridge",
        schedule=ScheduleSpec("steps", 1),
        metrics=["mini_tree_site_rate_spearman"],
        extra={"trees_dir": str(mono_dir), "tree_max_families": 2, "tree_max_leaves": 2},
    )
    mono_res = task_cls(mono_entry, cfg).evaluate(_MonotonicRateStub(), accelerator)  # type: ignore[arg-type]
    assert mono_res["mini_tree_site_rate_spearman"] == pytest.approx(1.0, abs=1e-6)
