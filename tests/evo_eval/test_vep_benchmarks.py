"""Tests for external VEP, epistasis, and indel benchmarks (`tools/evo_eval/vep_benchmarks.py`)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch
from tools.evo_eval.vep_benchmarks import (
    BenchmarkAssay,
    BenchmarkVariant,
    compute_epistasis_metrics,
    evaluate_vep_benchmark,
    load_domainome_assays,
    load_indelome_assays,
    load_tsuboyama_megascale_assays,
    score_benchmark_assay,
)
from tools.evo_eval.vep_benchmarks import main as vep_main

from oplm.data.tokenizer import get_tokenizer
from oplm.model import OplmConfig, OplmForMaskedLM
from oplm.model.evo_modules import EvoRateOutputs

if TYPE_CHECKING:
    from pathlib import Path


class _ConstantRateEvoModel:
    """Stub Evo model returning constant substitution/indel rates and uniform log-probs."""

    def __init__(
        self,
        *,
        sub_rate: float = 0.4,
        del_rate: float = 0.05,
        ins_rate: float = 0.05,
        max_position_embeddings: int = 128,
    ) -> None:
        self.config = SimpleNamespace(
            evo_enabled=True,
            evo_t_min=0.005,
            max_position_embeddings=max_position_embeddings,
        )
        self._sub_rate = sub_rate
        self._del_rate = del_rate
        self._ins_rate = ins_rate

    def parameters(self) -> Any:
        return iter(())

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        evo_time: torch.Tensor | None = None,
        return_evo_rates: bool = False,
        **_: Any,
    ) -> dict[str, Any]:
        del attention_mask, evo_time
        assert return_evo_rates
        bsz, width = input_ids.shape
        rates = EvoRateOutputs(
            sub_rate=torch.full((bsz, width), self._sub_rate, dtype=torch.float32),
            del_rate=torch.full((bsz, width), self._del_rate, dtype=torch.float32),
            ins_rate=torch.full((bsz, width), self._ins_rate, dtype=torch.float32),
            sub_log_probs=torch.full((bsz, width, 20), -math.log(20.0), dtype=torch.float32),
            ins_log_probs=torch.full((bsz, width, 20), -math.log(20.0), dtype=torch.float32),
        )
        return {"evo_rates": rates}


def _tiny_evo_model(*, seed: int = 7, max_position_embeddings: int = 128) -> OplmForMaskedLM:
    torch.manual_seed(seed)
    cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        max_position_embeddings=max_position_embeddings,
        evo_enabled=True,
        evo_prior_sub_rate=2.0,
        evo_prior_indel_rate=0.5,
    )
    return OplmForMaskedLM(cfg).eval()


def test_loaders_indelome_domainome_and_tsuboyama_quirks(tmp_path: Path) -> None:
    wt = "MKTAYIAKQR"

    # 1. Indelome: del / ins / delins classification + score precedence + invert_scores
    indelome_csv = tmp_path / "indelome.csv"
    indelome_csv.write_text(
        "\n".join(
            [
                "domain_id,wt_seq,mut_seq,fitness,DMS_score,score,ddg_score,indel_type,category",
                f"domA,{wt},MKAYIAKQR,-1.5,99.0,88.0,77.0,del,loop",
                f"domA,{wt},MKGTAYIAKQR,0.8,99.0,88.0,77.0,ins,helix",
                f"domA,{wt},MKGAYIAKQR,-0.2,99.0,88.0,77.0,delins,loop",
                f"domA,{wt},MKGAYIAKQR,-,99.0,88.0,77.0,delins,loop",
            ]
        ),
        encoding="utf-8",
    )
    indel_assays = load_indelome_assays(indelome_csv)
    assert len(indel_assays) == 1
    ia = indel_assays[0]
    assert ia.assay_id == "domA"
    assert ia.benchmark == "indelome"
    assert ia.wildtype == wt
    assert ia.score_column == "fitness"
    assert ia.negated is False
    assert [v.variant_type for v in ia.variants] == ["del", "ins", "delins"]
    assert [v.score for v in ia.variants] == pytest.approx([-1.5, 0.8, -0.2])
    assert [v.category for v in ia.variants] == ["loop", "helix", "loop"]

    indel_inverted = load_indelome_assays(indelome_csv, invert_scores=True)
    assert indel_inverted[0].negated is True
    assert [v.score for v in indel_inverted[0].variants] == pytest.approx([1.5, -0.8, 0.2])

    # Indelome TSV without indel_type falls back to edit decomposition
    indelome_tsv = tmp_path / "indelome_no_type.tsv"
    indelome_tsv.write_text(
        "\n".join(
            [
                "protein\twildtype\tmutated_sequence\tddg_score",
                f"p1\t{wt}\tMKTAYAKQR\t-1.2",
                f"p1\t{wt}\tMKTAYIAAKQR\t0.5",
                f"p1\t{wt}\tMRTAYIAKQR\t0.1",
            ]
        ),
        encoding="utf-8",
    )
    indel_tsv_assays = load_indelome_assays(indelome_tsv)
    assert indel_tsv_assays[0].score_column == "ddg_score"
    assert indel_tsv_assays[0].negated is False
    assert [v.variant_type for v in indel_tsv_assays[0].variants] == [
        "del",
        "ins",
        "sub_single",
    ]

    # 2. Domainome: ddG auto-negates, scaled_fitness takes precedence without negation
    dom_ddg_csv = tmp_path / "domainome_ddg.csv"
    dom_ddg_csv.write_text(
        "\n".join(
            [
                "dom_ID,wt_seq,mut_code,ddG,core_surface",
                f"D1,{wt},K2R,2.4,core",
                f"D1,{wt},T3A,-0.6,surface",
                f"D1,{wt},K2R:T3A,3.1,core",
            ]
        ),
        encoding="utf-8",
    )
    dom_ddg = load_domainome_assays(dom_ddg_csv)
    assert len(dom_ddg) == 1
    assert dom_ddg[0].score_column == "ddG"
    assert dom_ddg[0].negated is True
    assert [v.score for v in dom_ddg[0].variants] == pytest.approx([-2.4, 0.6, -3.1])
    assert [v.category for v in dom_ddg[0].variants] == ["core", "surface", "core"]
    assert [v.variant_type for v in dom_ddg[0].variants] == [
        "sub_single",
        "sub_single",
        "sub_multi",
    ]
    assert dom_ddg[0].variants[0].mutated_sequence == "MRTAYIAKQR"
    assert dom_ddg[0].variants[2].mutated_sequence == "MRAAYIAKQR"

    dom_ddg_unneg = load_domainome_assays(dom_ddg_csv, invert_scores=True)
    assert dom_ddg_unneg[0].negated is False
    assert [v.score for v in dom_ddg_unneg[0].variants] == pytest.approx([2.4, -0.6, 3.1])

    dom_fit_csv = tmp_path / "domainome_fit.csv"
    dom_fit_csv.write_text(
        "\n".join(
            [
                "domain_id,wildtype,aa_seq,scaled_fitness,ddG,category",
                f"D2,{wt},MRTAYIAKQR,-0.4,5.0,core",
                f"D2,{wt},MKAAYIAKQR,0.9,-1.0,surface",
            ]
        ),
        encoding="utf-8",
    )
    dom_fit = load_domainome_assays(dom_fit_csv)
    assert dom_fit[0].score_column == "scaled_fitness"
    assert dom_fit[0].negated is False
    assert [v.score for v in dom_fit[0].variants] == pytest.approx([-0.4, 0.9])
    assert [v.mutation_code for v in dom_fit[0].variants] == ["K2R", "T3A"]
    assert [v.category for v in dom_fit[0].variants] == ["core", "surface"]

    # 3. Tsuboyama Mega-scale: no wt_seq column, wt row, "-" skipped, replicate avg, indels, double
    tsu_csv = tmp_path / "tsuboyama.csv"
    tsu_csv.write_text(
        "\n".join(
            [
                "WT_name,mut_type,aa_seq,ddG_ML,deltaG_ML",
                f"T1,wt,{wt},3.2,9.0",
                "T1,K2R,MRTAYIAKQR,2.0,7.0",
                "T1,K2R,MRTAYIAKQR,1.0,6.0",  # replicate -> avg 1.5
                "T1,T3A,MKAAYIAKQR,2.2,7.2",
                "T1,K2R:T3A,MRAAYIAKQR,0.1,4.0",
                "T1,insG2,MGKTAYIAKQR,0.7,5.0",
                "T1,delK2,MTAYIAKQR,-0.3,3.0",
                "T1,A4V,MKTVYIAKQR,-,5.0",  # placeholder skipped
            ]
        ),
        encoding="utf-8",
    )
    tsu_assays = load_tsuboyama_megascale_assays(tsu_csv)
    assert len(tsu_assays) == 1
    ta = tsu_assays[0]
    assert ta.assay_id == "T1"
    assert ta.benchmark == "tsuboyama"
    assert ta.wildtype == wt
    assert ta.wt_score == pytest.approx(3.2)
    assert ta.score_column == "ddG_ML"
    assert ta.negated is False

    by_id = {v.mutant_id: v for v in ta.variants}
    assert set(by_id) == {"K2R", "T3A", "K2R:T3A", "insG2", "delK2"}
    assert by_id["K2R"].score == pytest.approx(1.5)
    assert by_id["K2R"].variant_type == "sub_single"
    assert by_id["K2R"].mutation_code == "K2R"
    assert by_id["K2R:T3A"].variant_type == "sub_multi"
    assert by_id["K2R:T3A"].mutation_code == "K2R:T3A"
    assert by_id["insG2"].variant_type == "ins"
    assert by_id["delK2"].variant_type == "del"


def test_indelome_generic_indel_label_decomposes_via_edits(tmp_path: Path) -> None:
    wt = "MKTAYIAKQR"
    indelome_csv = tmp_path / "indelome_generic.csv"
    indelome_csv.write_text(
        "\n".join(
            [
                "domain_id,wt_seq,mut_seq,fitness,indel_type",
                f"domG,{wt},MKAYIAKQR,-1.1,indel",
                f"domG,{wt},MKGTAYIAKQR,0.4,indel",
                f"domG,{wt},MKGGAYIAKQR,-0.5,indel",
            ]
        ),
        encoding="utf-8",
    )
    assays = load_indelome_assays(indelome_csv)
    assert len(assays) == 1
    assert [v.variant_type for v in assays[0].variants] == ["del", "ins", "delins"]


def test_ctmc_len_norm_cancels_constant_rate_indel_cardinality_bias() -> None:
    model = _ConstantRateEvoModel(sub_rate=0.4, del_rate=0.05, ins_rate=0.05)
    tokenizer = get_tokenizer()
    device = torch.device("cpu")
    wt = "MKTAYIAKQR"
    assay = BenchmarkAssay(
        assay_id="indel_bias",
        benchmark="indelome",
        wildtype=wt,
        variants=(
            BenchmarkVariant("del1", "MKAYIAKQR", -1.0, "del"),
            BenchmarkVariant("ins1", "MKGTAYIAKQR", -1.0, "ins"),
            BenchmarkVariant("del2", "MKYIAKQR", -2.0, "del"),
            BenchmarkVariant("ins2", "MKGGTAYIAKQR", -2.0, "ins"),
        ),
    )

    raw_scores, raw_valid = score_benchmark_assay(
        assay,
        model,  # type: ignore[arg-type]
        tokenizer,
        device,
        scorer="ctmc",
        t_vep=0.05,
        batch_size=4,
    )
    norm_scores, norm_valid = score_benchmark_assay(
        assay,
        model,  # type: ignore[arg-type]
        tokenizer,
        device,
        scorer="ctmc_len_norm",
        t_vep=0.05,
        batch_size=4,
    )

    ln20 = math.log(20.0)
    assert raw_valid.all() and norm_valid.all()
    assert raw_scores[0] == pytest.approx(ln20, abs=1e-5)
    assert raw_scores[1] == pytest.approx(-ln20, abs=1e-5)
    assert raw_scores[2] == pytest.approx(2.0 * ln20, abs=1e-5)
    assert raw_scores[3] == pytest.approx(-2.0 * ln20, abs=1e-5)
    assert np.allclose(norm_scores, 0.0, atol=1e-5)


def test_epistasis_metrics_additive_wt_marginals_vs_nonadditive_ctmc() -> None:
    wt = "MKTAYIAKQR"
    assay = BenchmarkAssay(
        assay_id="epi_1",
        benchmark="tsuboyama",
        wildtype=wt,
        wt_score=1.0,
        variants=(
            BenchmarkVariant("K2R", "MRTAYIAKQR", 0.5, "sub_single", mutation_code="K2R"),
            BenchmarkVariant("T3A", "MKAAYIAKQR", 0.2, "sub_single", mutation_code="T3A"),
            BenchmarkVariant("A4V", "MKTVYIAKQR", 0.4, "sub_single", mutation_code="A4V"),
            # E_obs(K2R,T3A) = 0.7 - (0.5 + 0.2 - 1.0) = +1.0
            BenchmarkVariant("K2R:T3A", "MRAAYIAKQR", 0.7, "sub_multi", mutation_code="K2R:T3A"),
            # Reversed order lookup: E_obs(A4V,K2R) = -1.1 - (0.4 + 0.5 - 1.0) = -1.0
            BenchmarkVariant("A4V:K2R", "MRTVYIAKQR", -1.1, "sub_multi", mutation_code="A4V:K2R"),
            # E_obs(T3A,A4V) = -0.3 - (0.2 + 0.4 - 1.0) = +0.1
            BenchmarkVariant("T3A:A4V", "MKAVYIAKQR", -0.3, "sub_multi", mutation_code="T3A:A4V"),
            # Unmatched double mutant (missing Y5F single) ignored
            BenchmarkVariant("K2R:Y5F", "MRTAFIAKQR", 0.0, "sub_multi", mutation_code="K2R:Y5F"),
        ),
    )

    # Exact oracle scores: E_pred matches E_obs linearly (1.0, -1.0, 0.1)
    oracle_scores = np.array([0.2, -0.1, 0.3, 1.1, -0.5, 0.3, 0.0], dtype=np.float64)
    valid_all = np.ones(len(assay.variants), dtype=bool)
    oracle_epi = compute_epistasis_metrics(assay, oracle_scores, valid_all)
    assert oracle_epi is not None
    assert oracle_epi["n_epistasis_pairs"] == 3
    assert oracle_epi["epistasis_spearman"] == pytest.approx(1.0, abs=1e-9)
    assert oracle_epi["epistasis_pearson"] == pytest.approx(1.0, abs=1e-9)
    assert oracle_epi["epistasis_sign_auroc"] == pytest.approx(1.0, abs=1e-9)

    # No matched double mutants -> None
    singles_only = BenchmarkAssay("s", "tsuboyama", wt, assay.variants[:2], wt_score=1.0)
    assert compute_epistasis_metrics(singles_only, oracle_scores[:2], valid_all[:2]) is None

    # Real OplmForMaskedLM: wt_marginals is strictly additive (E_pred == 0), ctmc is non-additive
    model = _tiny_evo_model()
    tokenizer = get_tokenizer()
    device = torch.device("cpu")

    wtm_scores, wtm_valid = score_benchmark_assay(
        assay, model, tokenizer, device, scorer="wt_marginals", batch_size=4
    )
    assert wtm_valid.all()
    e_pred_wtm = [
        wtm_scores[3] - (wtm_scores[0] + wtm_scores[1]),
        wtm_scores[4] - (wtm_scores[2] + wtm_scores[0]),
        wtm_scores[5] - (wtm_scores[1] + wtm_scores[2]),
    ]
    assert np.allclose(e_pred_wtm, 0.0, atol=1e-6)
    wtm_epi = compute_epistasis_metrics(assay, wtm_scores, wtm_valid)
    assert wtm_epi is not None
    assert wtm_epi["n_epistasis_pairs"] == 3
    assert wtm_epi["epistasis_spearman"] is None
    assert wtm_epi["epistasis_pearson"] is None
    assert wtm_epi["epistasis_sign_auroc"] == pytest.approx(0.5, abs=1e-9)

    ctmc_scores, ctmc_valid = score_benchmark_assay(
        assay, model, tokenizer, device, scorer="ctmc", t_vep=0.05, batch_size=4
    )
    assert ctmc_valid.all()
    e_pred_ctmc = np.array(
        [
            ctmc_scores[3] - (ctmc_scores[0] + ctmc_scores[1]),
            ctmc_scores[4] - (ctmc_scores[2] + ctmc_scores[0]),
            ctmc_scores[5] - (ctmc_scores[1] + ctmc_scores[2]),
        ]
    )
    assert np.any(np.abs(e_pred_ctmc) > 1e-6)
    ctmc_epi = compute_epistasis_metrics(assay, ctmc_scores, ctmc_valid)
    assert ctmc_epi is not None
    assert ctmc_epi["n_epistasis_pairs"] == 3
    assert ctmc_epi["epistasis_spearman"] is not None and math.isfinite(
        ctmc_epi["epistasis_spearman"]
    )
    assert ctmc_epi["epistasis_pearson"] is not None and math.isfinite(
        ctmc_epi["epistasis_pearson"]
    )
    assert ctmc_epi["epistasis_sign_auroc"] is not None and math.isfinite(
        ctmc_epi["epistasis_sign_auroc"]
    )


def test_evaluate_vep_benchmark_and_cli(tmp_path: Path) -> None:
    model = _tiny_evo_model()
    tokenizer = get_tokenizer()
    wt = "MKTAYIAKQR"
    assay = BenchmarkAssay(
        assay_id="mix_1",
        benchmark="tsuboyama",
        wildtype=wt,
        wt_score=2.0,
        score_column="ddG_ML",
        negated=False,
        variants=(
            BenchmarkVariant(
                "K2R", "MRTAYIAKQR", 1.5, "sub_single", "K2R", bin_label=1.0, category="core"
            ),
            BenchmarkVariant(
                "T3A", "MKAAYIAKQR", 0.5, "sub_single", "T3A", bin_label=0.0, category="surface"
            ),
            BenchmarkVariant(
                "A4V", "MKTVYIAKQR", 1.1, "sub_single", "A4V", bin_label=1.0, category="core"
            ),
            BenchmarkVariant(
                "K2R:T3A", "MRAAYIAKQR", 0.2, "sub_multi", "K2R:T3A", bin_label=0.0, category="core"
            ),
            BenchmarkVariant(
                "T3A:A4V",
                "MKAVYIAKQR",
                -0.1,
                "sub_multi",
                "T3A:A4V",
                bin_label=0.0,
                category="surface",
            ),
            BenchmarkVariant("delK2", "MTAYIAKQR", -0.8, "del", bin_label=0.0, category="core"),
            BenchmarkVariant(
                "insG2", "MGKTAYIAKQR", -0.4, "ins", bin_label=0.0, category="surface"
            ),
        ),
    )

    report = evaluate_vep_benchmark(
        [assay],
        model,
        tokenizer,
        scorers=("ctmc", "ctmc_len_norm", "wt_marginals", "masked_marginals"),
        t_vep=0.05,
        batch_size=4,
        top_k_fraction=0.4,
        device=torch.device("cpu"),
    )

    assert report["benchmark"] == "tsuboyama"
    assert report["n_assays"] == 1
    assert report["score_column"] == "ddG_ML"
    assert report["negated"] is False
    assert set(report["scorers"]) == {"ctmc", "ctmc_len_norm", "wt_marginals", "masked_marginals"}

    ctmc_res = report["scorers"]["ctmc"]
    assert ctmc_res["n_unscorable_indels"] == 0
    assert ctmc_res["n_variants_scored"] == 7
    assert ctmc_res["overall"]["spearman"] is not None
    assert ctmc_res["overall"]["pearson"] is not None
    assert ctmc_res["overall"]["top_k_precision"] is not None
    assert ctmc_res["overall"]["auroc"] is not None
    assert set(ctmc_res["by_variant_type"]) == {
        "sub_single",
        "sub_multi",
        "del",
        "ins",
        "all_indels",
    }
    assert set(ctmc_res["by_category"]) == {"core", "surface"}
    assert ctmc_res["epistasis"] is not None
    assert ctmc_res["epistasis"]["n_epistasis_pairs"] == 2

    wtm_res = report["scorers"]["wt_marginals"]
    assert wtm_res["n_unscorable_indels"] == 2
    assert wtm_res["n_variants_scored"] == 5
    assert "all_indels" not in wtm_res["by_variant_type"]
    assert wtm_res["epistasis"]["epistasis_spearman"] is None

    mm_res = report["scorers"]["masked_marginals"]
    assert mm_res["n_unscorable_indels"] == 2
    assert mm_res["n_variants_scored"] == 5

    # CLI round-trip with saved tiny HF checkpoint
    ckpt_dir = tmp_path / "ckpt"
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    data_csv = tmp_path / "tsu.csv"
    data_csv.write_text(
        "\n".join(
            [
                "WT_name,mut_type,aa_seq,ddG_ML",
                f"T1,wt,{wt},2.0",
                "T1,K2R,MRTAYIAKQR,1.5",
                "T1,T3A,MKAAYIAKQR,0.5",
                "T1,K2R:T3A,MRAAYIAKQR,0.2",
                "T1,insG2,MGKTAYIAKQR,-0.4",
                "T1,delK2,MTAYIAKQR,-0.8",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "cli_out"
    rc = vep_main(
        [
            "--checkpoint",
            str(ckpt_dir),
            "--benchmark",
            "tsuboyama",
            "--data-path",
            str(data_csv),
            "--scorers",
            "ctmc,ctmc_len_norm,wt_marginals",
            "--out-dir",
            str(out_dir),
            "--t-vep",
            "0.05",
            "--batch-size",
            "4",
            "--top-k-fraction",
            "0.4",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    summary_path = out_dir / "vep_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["benchmark"] == "tsuboyama"
    assert summary["scorers"]["wt_marginals"]["n_unscorable_indels"] == 2
    assert summary["scorers"]["ctmc"]["n_unscorable_indels"] == 0
    assert summary["scorers"]["ctmc"]["epistasis"]["n_epistasis_pairs"] == 1


def test_loader_and_scorer_error_handling(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_indelome_assays(tmp_path / "missing.csv")

    bad_tsu = tmp_path / "bad_tsu.csv"
    bad_tsu.write_text(
        "WT_name,mut_type,aa_seq,ddG_ML\nT1,K2R,MRTAYIAKQR,1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="wild-type"):
        load_tsuboyama_megascale_assays(bad_tsu)

    bad_dom = tmp_path / "bad_dom.csv"
    bad_dom.write_text("dom_ID,wt_seq,ddG\nD1,MKTAY,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mutated"):
        load_domainome_assays(bad_dom)

    tokenizer = get_tokenizer()
    short_model = _tiny_evo_model(max_position_embeddings=10)
    wt = "MKTAYIAK"  # len 8 == max_position_embeddings - 2
    assay = BenchmarkAssay(
        assay_id="len_check",
        benchmark="indelome",
        wildtype=wt,
        variants=(
            BenchmarkVariant("ok_sub", "MRTAYIAK", 0.5, "sub_single", mutation_code="K2R"),
            BenchmarkVariant("too_long", "MKTAYIAKGG", -0.5, "ins"),
        ),
    )
    report = evaluate_vep_benchmark(
        [assay],
        short_model,
        tokenizer,
        scorers=("ctmc",),
        device=torch.device("cpu"),
    )
    assert report["scorers"]["ctmc"]["n_skipped_too_long"] == 1
    assert report["scorers"]["ctmc"]["n_variants_scored"] == 1

    with pytest.raises(ValueError, match="scorer"):
        score_benchmark_assay(assay, short_model, tokenizer, torch.device("cpu"), scorer="bogus")

    mlm_only = OplmForMaskedLM(
        OplmConfig(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=33,
            max_position_embeddings=32,
            evo_enabled=False,
        )
    ).eval()
    with pytest.raises(ValueError, match="evo_enabled"):
        score_benchmark_assay(assay, mlm_only, tokenizer, torch.device("cpu"), scorer="ctmc")


def test_tsuboyama_wt_row_with_missing_score_and_mut_type_edge_cases(tmp_path: Path) -> None:
    wt = "MKTAYIAKQR"

    # Relative ddG_ML with WT score "-" preserves WT sequence and marks wt_score_known=True.
    tsu_ddg = tmp_path / "tsu_wt_dash_ddg.csv"
    tsu_ddg.write_text(
        "\n".join(
            [
                "WT_name,mut_type,aa_seq,ddG_ML",
                f"T1,wt,{wt},-",
                "T1,K2R,MRTAYIAKQR,1.2",
                "T1,delinsK2_T3,MGAYIAKQR,-0.5",
                "T1,delinsK2:K5R,MGTARIARQR,-0.8",
                "T1,scrambled,MKAAYIAKQR,-0.2",
            ]
        ),
        encoding="utf-8",
    )
    ddg_assays = load_tsuboyama_megascale_assays(tsu_ddg)
    assert len(ddg_assays) == 1
    assert ddg_assays[0].wildtype == wt
    assert ddg_assays[0].wt_score == pytest.approx(0.0)
    assert ddg_assays[0].wt_score_known is True
    by_id = {v.mutant_id: v for v in ddg_assays[0].variants}
    assert by_id["delinsK2_T3"].variant_type == "delins"
    assert by_id["delinsK2:K5R"].variant_type == "delins"
    assert by_id["scrambled"].variant_type == "sub_single"
    assert by_id["scrambled"].mutation_code == "T3A"

    # Absolute deltaG_ML with WT score "-" preserves WT sequence and marks wt_score_known=False.
    tsu_dg = tmp_path / "tsu_wt_dash_dg.csv"
    tsu_dg.write_text(
        "\n".join(
            [
                "WT_name,mut_type,aa_seq,deltaG_ML",
                f"T2,wt,{wt},-",
                "T2,K2R,MRTAYIAKQR,4.5",
                "T2,T3A,MKAAYIAKQR,4.2",
                "T2,K2R:T3A,MRAAYIAKQR,2.9",
                "T2,A4V,MKTVYIAKQR,4.4",
                "T2,T3A:A4V,MKAVYIAKQR,2.1",
            ]
        ),
        encoding="utf-8",
    )
    dg_assays = load_tsuboyama_megascale_assays(tsu_dg)
    assert len(dg_assays) == 1
    assert dg_assays[0].wildtype == wt
    assert dg_assays[0].wt_score == pytest.approx(0.0)
    assert dg_assays[0].wt_score_known is False

    # Malformed substitution code with digits still fails loudly.
    bad_sub = tmp_path / "tsu_bad_sub.csv"
    bad_sub.write_text(
        "\n".join(
            [
                "WT_name,mut_type,aa_seq,ddG_ML",
                f"T3,wt,{wt},0.0",
                "T3,G2R,MRTAYIAKQR,1.0",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expects wild-type"):
        load_tsuboyama_megascale_assays(bad_sub)


def test_epistasis_wt_score_known_and_nonfinite_guards(tmp_path: Path) -> None:
    wt = "MKTAYIAKQR"

    # Domainome scaled_fitness without WT row -> wt_score_known=False; ddG -> True.
    dom_fit = tmp_path / "dom_fit.csv"
    dom_fit.write_text(
        f"dom_ID,wt_seq,mut_code,scaled_fitness\nD1,{wt},K2R,1.0\n",
        encoding="utf-8",
    )
    assert load_domainome_assays(dom_fit)[0].wt_score_known is False

    dom_ddg = tmp_path / "dom_ddg.csv"
    dom_ddg.write_text(
        f"dom_ID,wt_seq,mut_code,ddG\nD2,{wt},K2R,1.0\n",
        encoding="utf-8",
    )
    assert load_domainome_assays(dom_ddg)[0].wt_score_known is True

    # Unknown WT baseline keeps shift-invariant correlations, suppresses epistasis_sign_auroc.
    variants = (
        BenchmarkVariant("K2R", "MRTAYIAKQR", 0.5, "sub_single", mutation_code="K2R"),
        BenchmarkVariant("T3A", "MKAAYIAKQR", 0.2, "sub_single", mutation_code="T3A"),
        BenchmarkVariant("A4V", "MKTVYIAKQR", 0.4, "sub_single", mutation_code="A4V"),
        BenchmarkVariant("K2R:T3A", "MRAAYIAKQR", 0.7, "sub_multi", mutation_code="K2R:T3A"),
        BenchmarkVariant("A4V:K2R", "MRTVYIAKQR", -1.1, "sub_multi", mutation_code="A4V:K2R"),
        BenchmarkVariant("T3A:A4V", "MKAVYIAKQR", -0.3, "sub_multi", mutation_code="T3A:A4V"),
    )
    oracle_scores = np.array([0.2, -0.1, 0.3, 1.1, -0.5, 0.3], dtype=np.float64)
    valid_all = np.ones(len(variants), dtype=bool)

    unknown_wt_assay = BenchmarkAssay(
        "unk", "tsuboyama", wt, variants, wt_score=0.0, wt_score_known=False
    )
    epi_unk = compute_epistasis_metrics(unknown_wt_assay, oracle_scores, valid_all)
    assert epi_unk is not None
    assert epi_unk["epistasis_spearman"] == pytest.approx(1.0, abs=1e-9)
    assert epi_unk["epistasis_pearson"] == pytest.approx(1.0, abs=1e-9)
    assert epi_unk["epistasis_sign_auroc"] is None

    nan_wt_assay = BenchmarkAssay("nan", "tsuboyama", wt, variants, wt_score=float("nan"))
    assert compute_epistasis_metrics(nan_wt_assay, oracle_scores, valid_all) is None

    inf_wt_assay = BenchmarkAssay("inf", "tsuboyama", wt, variants, wt_score=float("inf"))
    assert compute_epistasis_metrics(inf_wt_assay, oracle_scores, valid_all) is None


def test_evaluate_vep_benchmark_caches_ctmc_for_len_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    import tools.evo_eval.vep_benchmarks as vep_mod

    model = _ConstantRateEvoModel(sub_rate=0.4, del_rate=0.05, ins_rate=0.05)
    tokenizer = get_tokenizer()
    wt = "MKTAYIAKQR"
    assay = BenchmarkAssay(
        assay_id="cache_test",
        benchmark="indelome",
        wildtype=wt,
        variants=(
            BenchmarkVariant("del1", "MKAYIAKQR", -1.0, "del"),
            BenchmarkVariant("ins1", "MKGTAYIAKQR", 1.0, "ins"),
        ),
    )

    for order in (("ctmc", "ctmc_len_norm"), ("ctmc_len_norm", "ctmc")):
        calls = 0

        def _spy(*args: Any, **kwargs: Any) -> np.ndarray:
            nonlocal calls
            calls += 1
            return np.array([math.log(20.0), -math.log(20.0)], dtype=np.float64)

        monkeypatch.setattr(vep_mod, "score_variants_ctmc", _spy)
        report = evaluate_vep_benchmark(
            [assay],
            model,  # type: ignore[arg-type]
            tokenizer,
            scorers=order,
            device=torch.device("cpu"),
        )
        assert calls == 1
        assert report["scorers"]["ctmc"]["overall"]["spearman"] == pytest.approx(-1.0, abs=1e-9)
        # Exact length-entropy cancellation yields [0.0, 0.0] -> undefined spearman (None).
        assert report["scorers"]["ctmc_len_norm"]["overall"]["spearman"] is None
