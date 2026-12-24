"""Tests for MuseDrift-style identity-controlled manifold sweep and oracle parsers."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import pytest
import torch
from tools.evo_eval.manifold import (
    DEFAULT_TARGET_IDENTITIES,
    ManifoldTarget,
    _build_manifold_config,
    main,
    parse_clean_ec_predictions,
    parse_fold_stability_metrics,
    parse_hmmer_tblout,
    run_identity_manifold_sweep,
)

from oplm.data.tokenizer import get_tokenizer
from oplm.model import OplmConfig, OplmForMaskedLM

if TYPE_CHECKING:
    from pathlib import Path


def _make_tiny_evo_model() -> OplmForMaskedLM:
    cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        max_position_embeddings=128,
        evo_enabled=True,
        evo_prior_sub_rate=2.5,
        evo_prior_indel_rate=1.5,
    )
    return OplmForMaskedLM(cfg).eval()


def test_identity_manifold_sweep_locks_modes_and_exports(tmp_path: Path) -> None:
    model = _make_tiny_evo_model()
    tokenizer = get_tokenizer()
    targets = [
        ManifoldTarget(
            target_id="enz_1",
            sequence="MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV",
            locked_positions=(2, 10, 11, 12, 25),
            pfam_id="PF00069.28",
            ec_number="2.7.11.1",
            category="enzyme",
        ),
        ManifoldTarget(
            target_id="ab_1",
            sequence="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQA",
            locked_positions=(0, 1, 15, 16, 17, 30),
            pfam_id="PF07686.24",
            ec_number=None,
            category="antibody",
        ),
    ]

    out_dir = tmp_path / "manifold_out"
    report = run_identity_manifold_sweep(
        model,
        tokenizer,
        targets,
        target_identities=(0.90, 0.60, 0.30),
        samples_per_target=3,
        out_dir=out_dir,
        seed=17,
        device=torch.device("cpu"),
    )

    assert DEFAULT_TARGET_IDENTITIES == (0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30)
    assert set(report["modes"].keys()) == {
        "mode1a_sub_only",
        "mode1a_sub_and_indel",
        "mode1b_calibrated",
    }

    for locked_mode in ("mode1a_sub_only", "mode1a_sub_and_indel"):
        mode_rep = report["modes"][locked_mode]
        assert mode_rep["locks_enforced"] is True
        assert mode_rep["lock_violation_rate"] == 0.0
        for pct_key in ("90", "60", "30"):
            cell = mode_rep["by_identity"][pct_key]
            assert cell["locks_enforced"] is True
            assert cell["lock_violation_rate"] == 0.0
            assert math.isfinite(cell["identity_mae"])
            assert 0.0 <= cell["mean_achieved_identity"] <= 1.0
            assert cell["mean_blosum62"] is None or math.isfinite(cell["mean_blosum62"])
            assert 0.0 <= cell["aa_composition_jsd"] <= 1.0
            assert cell["length_ratio_mean"] > 0.0 and math.isfinite(cell["length_ratio_mean"])
            assert 0.0 <= cell["intra_library_diversity"] <= 1.0

    assert report["modes"]["mode1a_sub_only"]["total_indels"] == 0
    for pct_key in ("90", "60", "30"):
        assert report["modes"]["mode1a_sub_only"]["by_identity"][pct_key]["length_ratio_mean"] == (
            pytest.approx(1.0)
        )

    m1b = report["modes"]["mode1b_calibrated"]
    assert m1b["locks_enforced"] is False
    assert m1b["lock_violation_rate"] is None
    for pct_key in ("90", "60", "30"):
        cell = m1b["by_identity"][pct_key]
        assert cell["locks_enforced"] is False
        assert cell["lock_violation_rate"] is None
        assert math.isfinite(cell["identity_mae"])
        assert math.isfinite(cell["mean_blosum62"])
        assert 0.0 <= cell["aa_composition_jsd"] <= 1.0
        assert math.isfinite(cell["length_ratio_mean"])
        assert 0.0 <= cell["intra_library_diversity"] <= 1.0

    # At least one cell should have finite mean_blosum62 across modes.
    assert math.isfinite(report["modes"]["mode1a_sub_only"]["mean_blosum62"])
    assert math.isfinite(report["modes"]["mode1a_sub_and_indel"]["mean_blosum62"])
    assert math.isfinite(m1b["mean_blosum62"])

    # Verify exported FASTAs, manifest, and summary JSON.
    wt_fasta = out_dir / "fastas" / "wildtypes.fasta"
    assert wt_fasta.exists()
    wt_text = wt_fasta.read_text(encoding="utf-8")
    assert ">enz_1\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV\n" in wt_text
    assert ">ab_1\nEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQA\n" in wt_text

    for mode in ("mode1a_sub_only", "mode1a_sub_and_indel", "mode1b_calibrated"):
        for pct in (90, 60, 30):
            cell_fasta = out_dir / "fastas" / f"{mode}_id{pct}.fasta"
            assert cell_fasta.exists(), f"Missing {cell_fasta}"
            headers = [
                line
                for line in cell_fasta.read_text(encoding="utf-8").splitlines()
                if line.startswith(">")
            ]
            assert len(headers) == 6  # 2 targets * 3 samples
            assert f">enz_1|mode={mode}|target_id_pct={pct}|sample=0" in headers
            assert f">ab_1|mode={mode}|target_id_pct={pct}|sample=2" in headers

    manifest_path = out_dir / "manifold_manifest.json"
    summary_path = out_dir / "manifold_summary.json"
    assert manifest_path.exists()
    assert summary_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["expected_counts"]["mode1a_sub_only"]["90"] == 6
    assert manifest["expected_counts"]["mode1a_sub_and_indel"]["60"] == 6
    assert manifest["expected_counts"]["mode1b_calibrated"]["30"] == 6
    assert manifest["targets"][0]["pfam_id"] == "PF00069.28"
    assert manifest["targets"][0]["ec_number"] == "2.7.11.1"
    assert manifest["targets"][0]["wt_seq_len"] == 40
    assert manifest["targets"][1]["pfam_id"] == "PF07686.24"
    assert manifest["targets"][1]["ec_number"] is None

    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded_summary["modes"]["mode1a_sub_only"]["total_indels"] == 0
    assert loaded_summary["modes"]["mode1b_calibrated"]["lock_violation_rate"] is None


def test_parse_hmmer_tblout_manifest_denominators_pfam_version_and_wt_scores(
    tmp_path: Path,
) -> None:
    # 4 expected variants in (mode1a_sub_only, 60):
    # - sample=0: matches PF00069.28 (bitscore 160.0 -> ratio 0.8) and PF99999.1 (higher bitscore
    #   220.0, must be ignored because target_pfams filters to PF00069)
    # - sample=1: matches PF00069.27 (different version suffix, still matches PF00069; ratio 0.6)
    # - sample=2: hits only wrong domain PF99999.1 (counts as miss)
    # - sample=3: omitted (no hit)
    # - Also include a weak PF00069.28 hit above evalue_threshold (1e-2) that must be ignored.
    tblout_path = tmp_path / "hits.tblout"
    tblout_path.write_text(
        "\n".join(
            [
                "# target name  accession  query name  accession  E-value  score  bias  desc",
                "Pkinase PF00069.28 enz_1 - 1.0e-80 200.0 0.1 -",
                "WrongDom PF99999.1 "
                "enz_1|mode=mode1a_sub_only|target_id_pct=60|sample=0 - 1e-90 220.0 0.0 -",
                "Pkinase PF00069.28 "
                "enz_1|mode=mode1a_sub_only|target_id_pct=60|sample=0 - 1e-50 160.0 0.0 -",
                "Pkinase PF00069.27 "
                "enz_1|mode=mode1a_sub_only|target_id_pct=60|sample=1 - 1e-35 120.0 0.0 -",
                "WrongDom PF99999.1 "
                "enz_1|mode=mode1a_sub_only|target_id_pct=60|sample=2 - 1e-25 90.0 0.0 -",
                "Pkinase PF00069.28 "
                "enz_1|mode=mode1a_sub_only|target_id_pct=60|sample=3 - 1e-2 40.0 0.0 -",
                "# end of file",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    parsed = parse_hmmer_tblout(
        tblout_path,
        expected_counts={
            ("mode1a_sub_only", 60): 4,
            ("mode1a_sub_only", 30): 2,  # zero-hit cell must still appear
        },
        target_pfams={"enz_1": "PF00069.99"},
        evalue_threshold=1e-5,
    )

    assert parsed["denominator_source"] == "manifest"
    cell_60 = parsed["by_mode"]["mode1a_sub_only"]["60"]
    assert cell_60["denominator_source"] == "manifest"
    assert cell_60["n_expected"] == 4
    assert cell_60["n_hits"] == 2
    assert cell_60["hmmer_hit_rate"] == pytest.approx(0.5)
    assert cell_60["hmmer_bitscore_ratio_hits"] == pytest.approx(0.7)
    assert cell_60["hmmer_bitscore_ratio_all"] == pytest.approx(0.35)

    cell_30 = parsed["by_mode"]["mode1a_sub_only"]["30"]
    assert cell_30["n_expected"] == 2
    assert cell_30["n_hits"] == 0
    assert cell_30["hmmer_hit_rate"] == pytest.approx(0.0)
    assert cell_30["hmmer_bitscore_ratio_hits"] is None
    assert cell_30["hmmer_bitscore_ratio_all"] == pytest.approx(0.0)

    # Without expected_counts, falls back to observed_hits denominator.
    parsed_obs = parse_hmmer_tblout(
        tblout_path,
        target_pfams={"enz_1": "PF00069"},
        evalue_threshold=1e-5,
    )
    assert parsed_obs["denominator_source"] == "observed_hits"
    assert parsed_obs["by_mode"]["mode1a_sub_only"]["60"]["hmmer_hit_rate"] == pytest.approx(1.0)


def test_parse_hmmer_tblout_hmmsearch_column_order(tmp_path: Path) -> None:
    # hmmsearch --tblout puts protein sequence ID in col 0 and HMM name/acc in cols 2-3.
    tblout_path = tmp_path / "hmmsearch.tblout"
    tblout_path.write_text(
        "\n".join(
            [
                "# target name  accession  query name  accession  E-value  score  bias  desc",
                "enz_1 - Pkinase PF00069.28 1.0e-80 200.0 0.1 -",
                "enz_1|mode=mode1a_sub_only|target_id_pct=60|sample=0 - "
                "WrongDom PF99999.1 1e-90 220.0 0.0 -",
                "enz_1|mode=mode1a_sub_only|target_id_pct=60|sample=0 - "
                "Pkinase PF00069.28 1e-50 160.0 0.0 -",
                "enz_1|mode=mode1a_sub_only|target_id_pct=60|sample=1 - "
                "Pkinase PF00069.27 1e-35 120.0 0.0 -",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed = parse_hmmer_tblout(
        tblout_path,
        expected_counts={("mode1a_sub_only", 60): 4},
        target_pfams={"enz_1": "PF00069"},
        evalue_threshold=1e-5,
    )
    cell = parsed["by_mode"]["mode1a_sub_only"]["60"]
    assert cell["n_hits"] == 2
    assert cell["hmmer_hit_rate"] == pytest.approx(0.5)
    assert cell["hmmer_bitscore_ratio_hits"] == pytest.approx(0.7)
    assert cell["hmmer_bitscore_ratio_all"] == pytest.approx(0.35)


def test_parse_clean_ec_predictions_both_formats_and_missing_denominator(tmp_path: Path) -> None:
    target_ecs = {"enz_1": "1.2.3.4"}
    expected = {("mode1a_sub_only", 70): 4}

    # 1. Upstream CLEAN headerless variable-width format:
    # - sample=0: top-1 exact EC4 match (1.2.3.4)
    # - sample=1: top-1 EC3 match only (1.2.3.5), exact EC4 at rank 2 (1.2.3.4)
    # - sample=2: completely wrong EC (9.9.9.9)
    # - sample=3: missing from CSV (counts as miss against expected_counts=4)
    clean_raw = tmp_path / "clean_raw.csv"
    clean_raw.write_text(
        "\n".join(
            [
                "enz_1|mode=mode1a_sub_only|target_id_pct=70|sample=0,EC:1.2.3.4/0.12,EC:1.2.3.5/0.30",
                "enz_1|mode=mode1a_sub_only|target_id_pct=70|sample=1,EC:1.2.3.5/0.15,EC:1.2.3.4/0.25",
                "enz_1|mode=mode1a_sub_only|target_id_pct=70|sample=2,EC:9.9.9.9/0.40",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_raw = parse_clean_ec_predictions(clean_raw, target_ecs=target_ecs, expected_counts=expected)
    assert res_raw["denominator_source"] == "manifest"
    cell_raw = res_raw["by_mode"]["mode1a_sub_only"]["70"]
    assert cell_raw["n_expected"] == 4
    assert cell_raw["clean_ec4_top1_retention"] == pytest.approx(0.25)
    assert cell_raw["clean_ec3_top1_retention"] == pytest.approx(0.50)
    assert cell_raw["clean_ec4_any_retention"] == pytest.approx(0.50)

    # 2. Headered tabular CSV format with unsorted multi-prediction rows / semicolon lists:
    clean_hdr = tmp_path / "clean_hdr.csv"
    clean_hdr.write_text(
        "\n".join(
            [
                "seq_id,ec_number",
                "enz_1|mode=mode1a_sub_only|target_id_pct=70|sample=0,1.2.3.4",
                "enz_1|mode=mode1a_sub_only|target_id_pct=70|sample=1,1.2.3.9;EC:1.2.3.4/0.2",
                "enz_1|mode=mode1a_sub_only|target_id_pct=70|sample=2,4.5.6.7",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_hdr = parse_clean_ec_predictions(clean_hdr, target_ecs=target_ecs, expected_counts=expected)
    cell_hdr = res_hdr["by_mode"]["mode1a_sub_only"]["70"]
    assert cell_hdr["clean_ec4_top1_retention"] == pytest.approx(0.25)
    assert cell_hdr["clean_ec3_top1_retention"] == pytest.approx(0.50)
    assert cell_hdr["clean_ec4_any_retention"] == pytest.approx(0.50)

    # 3. Unsorted distances in both headerless single-row and headered multi-row inputs:
    # sample=0 (headerless) has EC:1.2.3.5/0.30 before EC:1.2.3.4/0.12 -> 1.2.3.4 must be top-1.
    clean_unsorted_raw = tmp_path / "clean_unsorted_raw.csv"
    clean_unsorted_raw.write_text(
        "enz_1|mode=mode1a_sub_only|target_id_pct=70|sample=0,"
        "EC:1.2.3.5/0.30,EC:1.2.3.4/0.12,EC:1.2.3.4/0.20\n",
        encoding="utf-8",
    )
    res_ur = parse_clean_ec_predictions(
        clean_unsorted_raw,
        target_ecs=target_ecs,
        expected_counts={("mode1a_sub_only", 70): 1},
    )
    cell_ur = res_ur["by_mode"]["mode1a_sub_only"]["70"]
    assert cell_ur["clean_ec4_top1_retention"] == pytest.approx(1.0)
    assert cell_ur["clean_ec3_top1_retention"] == pytest.approx(1.0)
    assert cell_ur["clean_ec4_any_retention"] == pytest.approx(1.0)

    # Headered multi-row with inline /distance AND separate distance column:
    clean_unsorted_hdr = tmp_path / "clean_unsorted_hdr.csv"
    clean_unsorted_hdr.write_text(
        "\n".join(
            [
                "seq_id,ec_number,distance",
                "enz_1|mode=mode1a_sub_only|target_id_pct=70|sample=0,EC:1.2.3.5/0.30,",
                "enz_1|mode=mode1a_sub_only|target_id_pct=70|sample=0,EC:1.2.3.4/0.12,",
                "enz_1|mode=mode1a_sub_only|target_id_pct=70|sample=1,1.2.3.5,0.25",
                "enz_1|mode=mode1a_sub_only|target_id_pct=70|sample=1,1.2.3.4,0.10",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_uh = parse_clean_ec_predictions(
        clean_unsorted_hdr,
        target_ecs=target_ecs,
        expected_counts={("mode1a_sub_only", 70): 2},
    )
    cell_uh = res_uh["by_mode"]["mode1a_sub_only"]["70"]
    assert cell_uh["clean_ec4_top1_retention"] == pytest.approx(1.0)
    assert cell_uh["clean_ec3_top1_retention"] == pytest.approx(1.0)
    assert cell_uh["clean_ec4_any_retention"] == pytest.approx(1.0)


def test_parse_fold_stability_metrics_json_and_csv(tmp_path: Path) -> None:
    expected = {("mode1a_sub_and_indel", 60): 4}

    # 1. Per-sequence JSON list format:
    # - sample=0: plddt=80, tm=0.80, ddg=-1.0 -> foldable
    # - sample=1: plddt=85, tm=0.60, ddg=0.5  -> NOT foldable (tm < 0.7)
    # - sample=2: plddt=60, tm=0.90, ddg=2.0  -> NOT foldable (plddt < 70)
    # - sample=3: missing -> counts as non-foldable against expected_counts=4
    fold_json = tmp_path / "fold.json"
    fold_json.write_text(
        json.dumps(
            {
                "sequences": [
                    {
                        "id": "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=0",
                        "plddt": 80.0,
                        "tm_score": 0.80,
                        "ddg": -1.0,
                    },
                    {
                        "id": "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=1",
                        "plddt": 85.0,
                        "tm_score": 0.60,
                        "ddg": 0.5,
                    },
                    {
                        "id": "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=2",
                        "plddt": 60.0,
                        "tm_score": 0.90,
                        "ddg": 2.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    res_json = parse_fold_stability_metrics(
        fold_json, expected_counts=expected, plddt_threshold=70.0, tm_threshold=0.7
    )
    cell_j = res_json["by_mode"]["mode1a_sub_and_indel"]["60"]
    assert cell_j["n_expected"] == 4
    assert cell_j["n_observed"] == 3
    assert cell_j["mean_plddt"] == pytest.approx(75.0)
    assert cell_j["mean_tm_score"] == pytest.approx((0.80 + 0.60 + 0.90) / 3.0)
    assert cell_j["mean_ddg"] == pytest.approx(0.5)
    assert cell_j["foldability_rate"] == pytest.approx(0.25)

    # 2. Dict-keyed JSON format (no tm_score, with foldx_ddg and null ddg fallback):
    fold_dict_json = tmp_path / "fold_dict.json"
    fold_dict_json.write_text(
        json.dumps(
            {
                "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=0": {
                    "plddt": 90.0,
                    "ddg": None,
                    "foldx_ddg": -2.0,
                }
            }
        ),
        encoding="utf-8",
    )
    res_dict = parse_fold_stability_metrics(fold_dict_json, expected_counts=expected)
    cell_d = res_dict["by_mode"]["mode1a_sub_and_indel"]["60"]
    assert cell_d["mean_plddt"] == pytest.approx(90.0)
    assert cell_d["mean_tm_score"] is None
    assert cell_d["mean_ddg"] == pytest.approx(-2.0)
    assert cell_d["foldability_rate"] == pytest.approx(0.25)

    # Per-sequence JSON list format with explicit `"ddg": null` also falls back to `foldx_ddg`.
    fold_null_list_json = tmp_path / "fold_null_list.json"
    fold_null_list_json.write_text(
        json.dumps(
            {
                "sequences": [
                    {
                        "id": "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=0",
                        "plddt": 90.0,
                        "ddg": None,
                        "foldx_ddg": -1.5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_null_list = parse_fold_stability_metrics(fold_null_list_json, expected_counts=expected)
    assert res_null_list["by_mode"]["mode1a_sub_and_indel"]["60"]["mean_ddg"] == pytest.approx(-1.5)

    # 3. CSV format:
    fold_csv = tmp_path / "fold.csv"
    fold_csv.write_text(
        "\n".join(
            [
                "seq_id,plddt,tm_score,foldx_ddg",
                "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=0,80.0,0.80,-1.0",
                "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=1,85.0,0.60,0.5",
                "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=2,60.0,0.90,2.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_csv = parse_fold_stability_metrics(fold_csv, expected_counts=expected)
    assert res_csv["by_mode"]["mode1a_sub_and_indel"]["60"] == cell_j

    # Duplicate seq_id rows deduplicate (last-wins) instead of double-counting.
    fold_dup_csv = tmp_path / "fold_dup.csv"
    fold_dup_csv.write_text(
        "\n".join(
            [
                "seq_id,plddt,tm_score,foldx_ddg",
                "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=0,50.0,0.40,3.0",
                "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=0,80.0,0.80,-1.0",
                "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=1,85.0,0.60,0.5",
                "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=2,60.0,0.90,2.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_dup = parse_fold_stability_metrics(fold_dup_csv, expected_counts=expected)
    assert res_dup["by_mode"]["mode1a_sub_and_indel"]["60"] == cell_j

    # 4. CLI `parse-oracles` combining manifest with mixed enzyme + non-enzyme targets.
    manifest_path = tmp_path / "manifold_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "samples_per_target": 4,
                "expected_counts": {"mode1a_sub_and_indel": {"60": 8}},
                "targets": [
                    {
                        "target_id": "enz_1",
                        "pfam_id": "PF00069.28",
                        "ec_number": "1.2.3.4",
                        "wt_seq_len": 40,
                    },
                    {
                        "target_id": "ab_1",
                        "pfam_id": "PF07686.24",
                        "ec_number": None,
                        "wt_seq_len": 40,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    tblout_path = tmp_path / "hits.tblout"
    tblout_path.write_text(
        "\n".join(
            [
                "Pkinase PF00069.28 enz_1 - 1e-80 200.0 0.0 -",
                "Pkinase PF00069.28 "
                "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=0 - 1e-50 150.0 0.0 -",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    clean_csv = tmp_path / "clean.csv"
    clean_csv.write_text(
        "enz_1|mode=mode1a_sub_and_indel|target_id_pct=60|sample=0,EC:1.2.3.4/0.1\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "oracle_metrics.json"
    rc = main(
        [
            "parse-oracles",
            "--manifest",
            str(manifest_path),
            "--hmmer-tblout",
            str(tblout_path),
            "--clean-csv",
            str(clean_csv),
            "--fold-metrics",
            str(fold_json),
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    combined = json.loads(out_json.read_text(encoding="utf-8"))
    # HMMER divides by full expected_counts (8), CLEAN divides by enzyme-only expected_counts (4).
    assert combined["hmmer"]["by_mode"]["mode1a_sub_and_indel"]["60"]["hmmer_hit_rate"] == (
        pytest.approx(1 / 8)
    )
    assert combined["clean"]["by_mode"]["mode1a_sub_and_indel"]["60"][
        "clean_ec4_top1_retention"
    ] == pytest.approx(0.25)
    assert combined["fold_stability"]["by_mode"]["mode1a_sub_and_indel"]["60"]["mean_plddt"] == (
        pytest.approx(75.0)
    )


def test_manifold_sweep_cli_and_validation(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    _make_tiny_evo_model().save_pretrained(ckpt_dir)

    targets_path = tmp_path / "targets.json"
    targets_path.write_text(
        json.dumps(
            [
                {
                    "target_id": "t1",
                    "sequence": "MKTAYIAKQRQISFVKSHFS",
                    "locked_positions": [0, 5],
                    "pfam_id": "PF00001.1",
                    "ec_number": "1.1.1.1",
                }
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "sweep_out"
    rc = main(
        [
            "sweep",
            "--checkpoint",
            str(ckpt_dir),
            "--targets-json",
            str(targets_path),
            "--out-dir",
            str(out_dir),
            "--target-identities",
            "0.80,0.50",
            "--samples-per-target",
            "2",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert (out_dir / "manifold_manifest.json").exists()
    assert (out_dir / "manifold_summary.json").exists()

    with pytest.raises(ValueError, match="out of bounds"):
        ManifoldTarget(target_id="bad", sequence="ACDE", locked_positions=(4,))

    with pytest.raises(ValueError, match="whitespace"):
        ManifoldTarget(target_id="bad id", sequence="ACDE")

    # Duplicate target_ids and duplicate modes raise ValueError.
    model = _make_tiny_evo_model()
    tok = get_tokenizer()
    with pytest.raises(ValueError, match="Duplicate target_id"):
        run_identity_manifold_sweep(
            model,
            tok,
            [
                ManifoldTarget(target_id="dup", sequence="MKTAYIAKQR"),
                ManifoldTarget(target_id="dup", sequence="EVQLVESGGG"),
            ],
            target_identities=(0.80,),
            samples_per_target=1,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="Duplicate mode"):
        run_identity_manifold_sweep(
            model,
            tok,
            [ManifoldTarget(target_id="t1", sequence="MKTAYIAKQR")],
            target_identities=(0.80,),
            modes=("mode1a_sub_only", "mode1a_sub_only"),
            samples_per_target=1,
            device=torch.device("cpu"),
        )

    # Exceeding expected_counts raises ValueError instead of reporting >1.0 hit rate.
    tbl_over = tmp_path / "over.tblout"
    tbl_over.write_text(
        "\n".join(
            [
                "Pkinase PF00069.28 "
                "enz_1|mode=mode1a_sub_only|target_id_pct=60|sample=0 - 1e-50 150.0 0.0 -",
                "Pkinase PF00069.28 "
                "enz_1|mode=mode1a_sub_only|target_id_pct=60|sample=1 - 1e-50 150.0 0.0 -",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exceed"):
        parse_hmmer_tblout(tbl_over, expected_counts={("mode1a_sub_only", 60): 1})

    # Duplicate integer pct collision raises ValueError.
    with pytest.raises(ValueError, match="Duplicate"):
        run_identity_manifold_sweep(
            model,
            tok,
            [ManifoldTarget(target_id="t1", sequence="MKTAYIAKQR")],
            target_identities=(0.901, 0.904),
            samples_per_target=1,
            device=torch.device("cpu"),
        )

    # mode1a_sub_and_indel passes an explicit joint Mode 1a budget summing to divergence = 1 - id.
    cfg_sub_only = _build_manifold_config(
        "mode1a_sub_only", 0.70, temperature=1.0, min_len=10, max_len=100, seed=1
    )
    assert cfg_sub_only.sub_budget == pytest.approx(0.30)
    assert cfg_sub_only.indel_budget == pytest.approx(0.0)

    cfg_joint = _build_manifold_config(
        "mode1a_sub_and_indel",
        0.70,
        temperature=1.0,
        min_len=10,
        max_len=100,
        seed=1,
        indel_fraction=0.20,
    )
    assert cfg_joint.sub_budget == pytest.approx(0.24)
    assert cfg_joint.indel_budget == pytest.approx(0.06)
    assert (cfg_joint.sub_budget + cfg_joint.indel_budget) == pytest.approx(0.30)

    cfg_m1b = _build_manifold_config(
        "mode1b_calibrated", 0.70, temperature=1.0, min_len=10, max_len=100, seed=1
    )
    assert cfg_m1b.sub_budget is None and cfg_m1b.indel_budget is None

    for bad_frac in (0.0, 1.0, -0.1, float("nan"), True):
        with pytest.raises(ValueError, match="indel_fraction"):
            run_identity_manifold_sweep(
                model,
                tok,
                [ManifoldTarget(target_id="t1", sequence="MKTAYIAKQR")],
                target_identities=(0.80,),
                samples_per_target=1,
                indel_fraction=bad_frac,  # type: ignore[arg-type]
                device=torch.device("cpu"),
            )
