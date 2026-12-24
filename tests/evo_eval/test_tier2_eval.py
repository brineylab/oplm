"""Tests for Tier-2 offline evolutionary evaluation suite (`tools/evo_eval/`)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import torch
from tools.evo_eval.cluster_eval import (
    aggregate_tier2_results,
    build_tier2_eval_cmds,
)
from tools.evo_eval.cluster_eval import main as cluster_main
from tools.evo_eval.engineering import EngineeringTarget, run_engineering_pareto
from tools.evo_eval.engineering import main as engineering_main
from tools.evo_eval.trees import (
    TreeNode,
    _align_leaves_to_root,
    _load_novel_pfam_ids,
    compute_indel_length_histogram,
    compute_site_conservation_jsd,
    evaluate_peint_trees,
    parse_newick,
    simulate_tree_leaves,
)
from tools.evo_eval.trees import main as trees_main

from oplm.data.tokenizer import get_tokenizer
from oplm.evo.sampler import EvolveResult
from oplm.model import OplmConfig, OplmForMaskedLM


def test_parse_newick_valid_variants() -> None:
    tree = parse_newick("((A:0.1,B:0.2):0.3,C:0.4);")
    assert isinstance(tree, TreeNode)
    assert len(tree.children) == 2
    left, right = tree.children
    assert left.branch_length == pytest.approx(0.3)
    assert [c.name for c in left.children] == ["A", "B"]
    assert left.children[0].branch_length == pytest.approx(0.1)
    assert left.children[1].branch_length == pytest.approx(0.2)
    assert right.name == "C"
    assert right.branch_length == pytest.approx(0.4)

    # Quoted labels (escaped single quotes, colons, spaces), internal labels,
    # scientific notation, zero/missing branch lengths, and multiline whitespace.
    complex_newick = """
    (
      'seq A:1':1e-4,
      (
        'it''s_B':2.5E-2,
        D
      )Anc_1:0.0
    )Root:0;
    """
    parsed = parse_newick(complex_newick)
    assert parsed.name == "Root"
    assert parsed.branch_length == pytest.approx(0.0)
    assert parsed.children[0].name == "seq A:1"
    assert parsed.children[0].branch_length == pytest.approx(1e-4)
    anc = parsed.children[1]
    assert anc.name == "Anc_1"
    assert anc.branch_length == pytest.approx(0.0)
    assert anc.children[0].name == "it's_B"
    assert anc.children[0].branch_length == pytest.approx(0.025)
    assert anc.children[1].name == "D"
    assert anc.children[1].branch_length == pytest.approx(0.0)


@pytest.mark.parametrize(
    "bad_newick",
    [
        "",
        "   ",
        ";",
        "(A:0.1,B:0.2)",
        "((A:0.1,B:0.2);",
        "(A:0.1,B:0.2));",
        "();",
        "(A:0.1,);",
        "(,B:0.2);",
        "(A:0.1,,B:0.2);",
        "(A:0.1,B:0.2); extra",
        "('A:0.1,B:0.2);",
        "(A:,B:0.2);",
        "(A:abc,B:0.2);",
        "(A:-0.1,B:0.2);",
        "(A:nan,B:0.2);",
        "(A:inf,B:0.2);",
        "(A:0.1:0.2,B:0.3);",
    ],
)
def test_parse_newick_rejects_malformed(bad_newick: str) -> None:
    with pytest.raises(ValueError):
        parse_newick(bad_newick)


def test_simulate_tree_leaves_top_down_and_zero_branch_skip() -> None:
    tree = parse_newick("((A:0.1,B:0.0):0.3,C:0.4);")
    calls: list[tuple[str, float]] = []

    def evolve_fn(seq: str, t: float) -> str:
        calls.append((seq, t))
        return f"{seq}->{t:.1f}"

    root_seq = "ACDE"
    leaves = simulate_tree_leaves(root_seq, tree, evolve_fn)
    assert set(leaves.keys()) == {"A", "B", "C"}
    # Internal node evolved once by 0.3, then A by 0.1, B skipped (0.0), C by 0.4 from root.
    assert leaves["A"] == "ACDE->0.3->0.1"
    assert leaves["B"] == "ACDE->0.3"
    assert leaves["C"] == "ACDE->0.4"
    assert calls == [("ACDE", 0.3), ("ACDE->0.3", 0.1), ("ACDE", 0.4)]

    with pytest.raises(ValueError):
        simulate_tree_leaves("", tree, evolve_fn)
    with pytest.raises(ValueError):
        simulate_tree_leaves("ACDE", parse_newick("(A:0.1,A:0.2);"), evolve_fn)


def test_site_conservation_jsd_and_indel_histogram() -> None:
    assert compute_site_conservation_jsd(["ACDE", "ACDE"], ["ACDE", "ACDE"]) == pytest.approx(
        0.0, abs=1e-6
    )
    assert compute_site_conservation_jsd(["AAAA", "AAAA"], ["CCCC", "CCCC"]) == pytest.approx(
        1.0, abs=1e-6
    )
    # Handles uneven sequence lengths and '.' gaps cleanly within [0, 1].
    jsd_uneven = compute_site_conservation_jsd(["AC.E", "ACDE"], ["ACDE", "ACD"])
    assert 0.0 <= jsd_uneven <= 1.0

    with pytest.raises(ValueError):
        compute_site_conservation_jsd([], ["ACDE"])
    with pytest.raises(ValueError):
        compute_site_conservation_jsd(["ACDE"], [])

    root = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"  # len 40
    leaf_ins1 = "A" + root  # ins len 1
    leaf_ins3 = root[:10] + "GGG" + root[10:]  # ins len 3
    leaf_ins22 = root + ("A" * 22)  # ins len 22 (>20)
    leaf_del1 = root[1:]  # del len 1
    leaf_del8 = root[:10] + root[18:]  # del len 8 (6..20)
    leaf_del21 = root[:19]  # del len 21 (>20)
    hist = compute_indel_length_histogram(
        root,
        {
            "l1": leaf_ins1,
            "l2": leaf_ins3,
            "l3": leaf_ins22,
            "l4": leaf_del1,
            "l5": leaf_del8,
            "l6": leaf_del21,
        },
    )
    assert hist["ins_1"] == 1
    assert hist["ins_2_5"] == 1
    assert hist["ins_6_20"] == 0
    assert hist["ins_gt20"] == 1
    assert hist["del_1"] == 1
    assert hist["del_2_5"] == 0
    assert hist["del_6_20"] == 1
    assert hist["del_gt20"] == 1
    assert hist["total_ins"] == 3
    assert hist["total_del"] == 3

    # Also accepts Sequence[str].
    hist_seq = compute_indel_length_histogram(root, [leaf_ins1, leaf_del1])
    assert hist_seq["total_ins"] == 1
    assert hist_seq["total_del"] == 1


def test_evaluate_peint_trees_breakdowns_and_fastas(tmp_path: Path) -> None:
    short_root = "ACDEFGHIKLMNPQRSTVWY"
    long_root = "A" * 1025
    families = [
        {
            "family_id": "fam_in_dist",
            "root_seq": short_root,
            "newick": "(A:0.1,B:0.2);",
            "real_msa": [short_root, short_root],
        },
        {
            "family_id": "fam_novel_ood",
            "root_seq": short_root,
            "newick": "(C:0.1,D:0.2);",
            "real_msa": [short_root, short_root],
        },
        {
            "family_id": "fam_long",
            "root_seq": long_root,
            "newick": "(E:0.1,F:0.2);",
            "real_msa": [long_root, long_root],
        },
    ]

    def identity_with_one_ins_for_ood(seq: str, t: float) -> str:
        _ = t
        if seq == short_root:
            return "W" + seq
        return seq

    fasta_dir = tmp_path / "fastas"
    report = evaluate_peint_trees(
        families,
        identity_with_one_ins_for_ood,
        novel_pfam_ids={"fam_novel_ood"},
        long_threshold=1022,
        fasta_out_dir=fasta_dir,
    )
    assert report["overall"]["n_families"] == 3
    assert report["overall"]["n_leaves"] == 6
    assert report["overall"]["mean_conservation_jsd"] == pytest.approx(0.0, abs=1e-6)
    assert report["overall"]["indel_histogram"]["total_ins"] == 4
    assert report["novel_pfam_ood"]["n_families"] == 1
    assert report["novel_pfam_ood"]["n_leaves"] == 2
    assert report["novel_pfam_ood"]["mean_conservation_jsd"] == pytest.approx(0.0, abs=1e-6)
    assert report["long_proteins"]["n_families"] == 1
    assert report["long_proteins"]["n_leaves"] == 2

    fam_fasta = fasta_dir / "fam_in_dist.fasta"
    assert fam_fasta.exists()
    fasta_text = fam_fasta.read_text(encoding="utf-8")
    assert ">A\n" in fasta_text and ">B\n" in fasta_text


def test_engineering_pareto_zero_lock_violations_and_sub_only(tmp_path: Path) -> None:
    model_cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        max_position_embeddings=128,
        evo_enabled=True,
        evo_prior_sub_rate=2.5,
        evo_prior_indel_rate=1.5,
    )
    model = OplmForMaskedLM(model_cfg).eval()
    tokenizer = get_tokenizer()

    targets = [
        EngineeringTarget(
            target_id="enz_1",
            sequence="MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV",
            locked_positions=(2, 10, 11, 12, 25),
            category="enzyme",
        ),
        EngineeringTarget(
            target_id="ab_1",
            sequence="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQA",
            locked_positions=(0, 1, 15, 16, 17, 30),
            category="antibody",
        ),
    ]

    report = run_engineering_pareto(
        model,
        tokenizer,
        targets,
        divergences=(0.10, 0.25),
        samples_per_target=4,
        out_dir=tmp_path / "eng_out",
        seed=123,
        device=torch.device("cpu"),
    )

    assert set(report["modes"].keys()) == {
        "mode1b_autonomous",
        "mode1a_sub_only",
        "mode1a_locked",
    }
    assert report["modes"]["mode1a_locked"]["lock_violation_rate"] == 0.0
    assert report["modes"]["mode1a_sub_only"]["total_indels"] == 0
    assert report["modes"]["mode1b_autonomous"]["budget_mae"] >= 0.0
    assert 0.0 <= report["modes"]["mode1a_sub_only"]["mean_pairwise_diversity"] <= 1.0

    summary_path = tmp_path / "eng_out" / "pareto_summary.json"
    assert summary_path.exists()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "modes" in loaded and loaded["modes"]["mode1a_locked"]["lock_violation_rate"] == 0.0
    assert loaded["modes"]["mode1a_sub_only"]["total_indels"] == 0
    fasta_files = list((tmp_path / "eng_out" / "fastas").glob("*.fasta"))
    assert len(fasta_files) == 6  # 3 modes x 2 divergences


def test_evaluate_peint_trees_aligns_indels_and_gapped_real_msa() -> None:
    root_seq = "MKTAYIAKQRQISFVK"
    # N-term insertion + internal insertion + deletion + sub must keep root columns aligned.
    leaf_ins = "GG" + root_seq[:6] + "WWW" + root_seq[6:]
    leaf_del = root_seq[:4] + root_seq[6:]
    leaf_sub = root_seq[:2] + "E" + root_seq[3:]
    aligned = _align_leaves_to_root(root_seq, [leaf_ins, leaf_del, leaf_sub])
    assert aligned == [
        root_seq,
        root_seq[:4] + "--" + root_seq[6:],
        root_seq[:2] + "E" + root_seq[3:],
    ]

    # Gapped real_msa with insertion columns relative to root_seq aligns onto root columns too.
    families = [
        {
            "family_id": "fam_gapped",
            "root_seq": root_seq,
            "newick": "(L1:0.1,L2:0.1);",
            "real_msa": [
                "--" + root_seq[:6] + "---" + root_seq[6:],
                "WW" + root_seq[:6] + "AAA" + root_seq[6:],
            ],
        }
    ]
    report = evaluate_peint_trees(
        families,
        lambda seq, _t: "ZZ" + seq[:6] + "PPP" + seq[6:],
    )
    assert report["overall"]["mean_conservation_jsd"] == pytest.approx(0.0, abs=1e-6)
    assert report["overall"]["indel_histogram"]["total_ins"] == 4


def test_engineering_pareto_mode1a_locked_ignores_autonomous_indels_in_budget_mae(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tools.evo_eval.engineering as eng_mod

    model_cfg = OplmConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, evo_enabled=True
    )
    model = OplmForMaskedLM(model_cfg).eval()
    tokenizer = get_tokenizer()
    wt = "MKTAYIAKQR"  # len 10
    target = EngineeringTarget(target_id="t1", sequence=wt, locked_positions=(0, 1))

    def _fake_evolve_batch(
        _model: object,
        _tok: object,
        seqs: list[str],
        cfg: object,
        **_kwargs: object,
    ) -> list[EvolveResult]:
        _ = cfg
        # 1 sub (1/10 = 0.10 == div) + 2 ins + 1 del => total_div = 0.40, sub_frac = 0.10
        mut = "MKAAYIAKGGQR"[:-1]  # keep locked 0,1 ('M','K') valid and distinct length
        return [
            EvolveResult(
                sequence=mut,
                n_sub=1,
                n_ins=2,
                n_del=1,
                n_steps=4,
                locked_positions=(0, 1),
            )
            for _ in seqs
        ]

    monkeypatch.setattr(eng_mod, "evolve_batch", _fake_evolve_batch)
    report = run_engineering_pareto(
        model,
        tokenizer,
        [target],
        divergences=(0.10,),
        samples_per_target=2,
        device=torch.device("cpu"),
    )
    locked_mode = report["modes"]["mode1a_locked"]
    assert locked_mode["lock_violation_rate"] == 0.0
    assert locked_mode["total_indels"] == 6
    assert locked_mode["budget_mae"] == pytest.approx(0.0, abs=1e-12)
    assert locked_mode["mean_total_divergence"] == pytest.approx(0.40, abs=1e-12)
    # mode1b_autonomous still includes indels in achieved divergence (|0.40 - 0.10| = 0.30).
    assert report["modes"]["mode1b_autonomous"]["budget_mae"] == pytest.approx(0.30, abs=1e-12)
    assert report["modes"]["mode1b_autonomous"]["mean_total_divergence"] == pytest.approx(
        0.40, abs=1e-12
    )


def test_build_tier2_eval_cmds_uses_flyloft_and_toolshed_images(tmp_path: Path) -> None:
    ckpt = Path("/mnt/data/ckpt with spaces/model")
    out_dir = Path("/mnt/data/eval out")
    cmds = build_tier2_eval_cmds(ckpt, out_dir, cluster="coreweave-barcelona")

    expected_keys = {
        "simulate_trees",
        "engineering_pareto",
        "fold_esmfold",
        "fold_boltz2",
        "score_esmif",
        "aggregate_summary",
    }
    assert set(cmds.keys()) == expected_keys
    repo_stages = {"simulate_trees", "engineering_pareto", "aggregate_summary"}
    binary_stages = {"fold_esmfold", "fold_boltz2", "score_esmif"}
    for key, argv in cmds.items():
        assert argv[:5] == ["flyloft", "job", "submit", "--cluster", "coreweave-barcelona"], key
        script = argv[-1]
        assert "set -euo pipefail" in script, key
        if key in repo_stages:
            assert "tools/evo_eval" in script, key
        else:
            assert key in binary_stages
            assert "tools/evo_eval" not in script, key
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)

    assert "--image" not in cmds["simulate_trees"]
    assert "--image" not in cmds["engineering_pareto"]
    cmds_with_img = build_tier2_eval_cmds(
        ckpt, out_dir, cluster="coreweave-barcelona", train_image="oplm-train:2026.12"
    )
    assert "--image" in cmds_with_img["simulate_trees"]
    assert "oplm-train:2026.12" in cmds_with_img["simulate_trees"]
    assert "--image" in cmds_with_img["engineering_pareto"]
    assert "oplm-train:2026.12" in cmds_with_img["engineering_pareto"]

    assert "esmfold2-fast@1.0.0" in cmds["fold_esmfold"]
    assert "boltz-2@1.0.2" in cmds["fold_boltz2"]
    assert "esm-if1@1.0.0" in cmds["score_esmif"]
    assert "datascience@1.2.0" in cmds["aggregate_summary"]
    assert "--train-families-json" in cmds["simulate_trees"][-1]
    assert "14k5_fam.json" in cmds["simulate_trees"][-1]

    cmds_boltz = build_tier2_eval_cmds(ckpt, out_dir, use_boltz2=True)
    assert "boltz2" in cmds_boltz["score_esmif"][-1]
    assert "boltz2" in cmds_boltz["aggregate_summary"][-1]

    # Exercise aggregate_tier2_results on synthetic Tier-2 outputs.
    (tmp_path / "trees_summary.json").write_text(
        json.dumps({"overall": {"n_families": 2, "mean_conservation_jsd": 0.12}}),
        encoding="utf-8",
    )
    (tmp_path / "pareto_summary.json").write_text(
        json.dumps({"modes": {"mode1a_locked": {"lock_violation_rate": 0.0}}}),
        encoding="utf-8",
    )
    (tmp_path / "fold_metrics.json").write_text(
        json.dumps({"mean_plddt": 82.5, "mean_tm_score": 0.84, "foldable_fraction": 0.78}),
        encoding="utf-8",
    )
    (tmp_path / "esmif_metrics.json").write_text(
        json.dumps({"mean_log_likelihood": -1.45, "recovery": 0.51}),
        encoding="utf-8",
    )
    agg = aggregate_tier2_results(tmp_path)
    assert agg["trees"]["overall"]["mean_conservation_jsd"] == pytest.approx(0.12)
    assert agg["foldability"]["mean_plddt"] == pytest.approx(82.5)
    assert agg["esmif"]["recovery"] == pytest.approx(0.51)
    assert (tmp_path / "tier2_summary.json").exists()


def test_tier2_cli_entrypoints(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt_dir = tmp_path / "ckpt"
    model_cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        max_position_embeddings=128,
        evo_enabled=True,
    )
    OplmForMaskedLM(model_cfg).save_pretrained(ckpt_dir)

    families_path = tmp_path / "families.json"
    families_path.write_text(
        json.dumps(
            [
                {
                    "family_id": "fam_cli",
                    "root_seq": "MKTAYIAKQRQISFVK",
                    "newick": "(A:0.05,B:0.05);",
                }
            ]
        ),
        encoding="utf-8",
    )
    trees_out = tmp_path / "trees_out"
    assert (
        trees_main(
            [
                "--checkpoint",
                str(ckpt_dir),
                "--families-json",
                str(families_path),
                "--out-dir",
                str(trees_out),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert (trees_out / "trees_summary.json").exists()

    targets_path = tmp_path / "targets.json"
    targets_path.write_text(
        json.dumps(
            [
                {
                    "target_id": "t1",
                    "sequence": "MKTAYIAKQRQISFVK",
                    "locked_positions": [0, 5],
                }
            ]
        ),
        encoding="utf-8",
    )
    eng_out = tmp_path / "eng_out"
    assert (
        engineering_main(
            [
                "--checkpoint",
                str(ckpt_dir),
                "--targets-json",
                str(targets_path),
                "--out-dir",
                str(eng_out),
                "--divergences",
                "0.05",
                "--samples-per-target",
                "2",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert (eng_out / "pareto_summary.json").exists()

    capsys.readouterr()
    assert (
        cluster_main(
            [
                "plan",
                "--checkpoint",
                str(ckpt_dir),
                "--out-dir",
                str(tmp_path / "eval_out"),
            ]
        )
        == 0
    )
    plan_payload = json.loads(capsys.readouterr().out)
    assert plan_payload["execution_order"] == [
        ["simulate_trees", "engineering_pareto"],
        ["fold_esmfold"],
        ["score_esmif"],
        ["aggregate_summary"],
    ]
    assert "fold_esmfold" in plan_payload["commands"]

    assert (
        cluster_main(
            [
                "plan",
                "--checkpoint",
                str(ckpt_dir),
                "--out-dir",
                str(tmp_path / "eval_out"),
                "--use-boltz2",
                "--train-image",
                "oplm-train:test",
            ]
        )
        == 0
    )
    boltz_payload = json.loads(capsys.readouterr().out)
    assert boltz_payload["execution_order"][1] == ["fold_boltz2"]
    assert "oplm-train:test" in boltz_payload["commands"]["simulate_trees"]
    assert "oplm-train:test" in boltz_payload["commands"]["engineering_pareto"]

    with pytest.raises(SystemExit):
        cluster_main(
            [
                "plan",
                "--checkpoint",
                str(ckpt_dir),
                "--out-dir",
                str(tmp_path / "eval_out"),
                "--execute",
            ]
        )

    assert cluster_main(["aggregate", "--out-dir", str(tmp_path / "agg_out")]) == 0
    assert (tmp_path / "agg_out" / "tier2_summary.json").exists()


def test_load_novel_pfam_ids_formats_and_domain_mapping(tmp_path: Path) -> None:
    assert _load_novel_pfam_ids(None) == set()
    assert _load_novel_pfam_ids(tmp_path / "missing.json") == set()

    # 1. list[str]
    list_path = tmp_path / "list.json"
    list_path.write_text(json.dumps(["fam_a", "fam_b"]), encoding="utf-8")
    assert _load_novel_pfam_ids(list_path) == {"fam_a", "fam_b"}

    # 2. dict with explicit novel_pfam_ids / ood_families / families list
    for key in ("novel_pfam_ids", "ood_families", "families"):
        dict_list_path = tmp_path / f"{key}.json"
        dict_list_path.write_text(json.dumps({key: ["fam_x", "fam_y"]}), encoding="utf-8")
        assert _load_novel_pfam_ids(dict_list_path) == {"fam_x", "fam_y"}

    # 3. dict with strictly boolean values
    bool_path = tmp_path / "bools.json"
    bool_path.write_text(
        json.dumps({"fam_1": True, "fam_2": False, "fam_3": True}),
        encoding="utf-8",
    )
    assert _load_novel_pfam_ids(bool_path) == {"fam_1", "fam_3"}

    # 4. dict mapping family_id -> list[str] | str (Pfam domain annotations)
    domain_map_path = tmp_path / "pfam_domains.json"
    domain_map_path.write_text(
        json.dumps(
            {
                "train_fam": ["PF00001", "PF00002"],
                "seen_domain_test_fam": ["PF00002", "PF99999"],
                "novel_ood_fam_list": ["PF00099"],
                "novel_ood_fam_str": "PF00100",
                "empty_domain_fam": [],
            }
        ),
        encoding="utf-8",
    )

    # Without train_families_json, domain-mapping JSON must fail loudly.
    with pytest.raises(ValueError, match="train-families-json"):
        _load_novel_pfam_ids(domain_map_path)

    # With train_families_json (list or {"families": [...]}), compute disjoint OOD set.
    train_list_path = tmp_path / "train_list.json"
    train_list_path.write_text(json.dumps(["train_fam"]), encoding="utf-8")
    assert _load_novel_pfam_ids(domain_map_path, train_families_json=train_list_path) == {
        "novel_ood_fam_list",
        "novel_ood_fam_str",
    }

    train_dict_path = tmp_path / "train_dict.json"
    train_dict_path.write_text(json.dumps({"families": ["train_fam"]}), encoding="utf-8")
    assert _load_novel_pfam_ids(domain_map_path, train_families_json=train_dict_path) == {
        "novel_ood_fam_list",
        "novel_ood_fam_str",
    }


def test_cluster_eval_pr1_opt_in_coevolution_and_phylogeny_stages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt = Path("/mnt/data/ckpt with spaces/model")
    out_dir = Path("/mnt/data/eval out")
    structures_dir = Path("/mnt/data/structures dir")
    branches_path = Path("/mnt/data/phylo branches")
    trees_path = Path("/mnt/data/phylo trees")

    # 1. Default invocation preserves the exact original 6 stage keys.
    default_cmds = build_tier2_eval_cmds(ckpt, out_dir)
    assert set(default_cmds.keys()) == {
        "simulate_trees",
        "engineering_pareto",
        "fold_esmfold",
        "fold_boltz2",
        "score_esmif",
        "aggregate_summary",
    }
    assert "--compute-coevolution" not in default_cmds["simulate_trees"][-1]
    assert "--structures-dir" not in default_cmds["simulate_trees"][-1]

    # 2. Opt-in flags extend simulate_trees and emit phylogeny_branches / phylogeny_trees.
    cmds = build_tier2_eval_cmds(
        ckpt,
        out_dir,
        cluster="coreweave-barcelona",
        train_image="oplm-train:2026.12",
        compute_coevolution=True,
        structures_dir=structures_dir,
        phylogeny_branches_path=branches_path,
        phylogeny_trees_path=trees_path,
    )
    assert set(cmds.keys()) == {
        "simulate_trees",
        "engineering_pareto",
        "phylogeny_branches",
        "phylogeny_trees",
        "fold_esmfold",
        "fold_boltz2",
        "score_esmif",
        "aggregate_summary",
    }
    sim_script = cmds["simulate_trees"][-1]
    assert "--compute-coevolution" in sim_script
    assert "--structures-dir '/mnt/data/structures dir'" in sim_script
    subprocess.run(["bash", "-n"], input=sim_script, text=True, check=True)

    branches_argv = cmds["phylogeny_branches"]
    assert branches_argv[:5] == ["flyloft", "job", "submit", "--cluster", "coreweave-barcelona"]
    assert "--image" in branches_argv and "oplm-train:2026.12" in branches_argv
    branches_script = branches_argv[-1]
    assert "tools/evo_eval" in branches_script
    assert "python -m tools.evo_eval.phylogeny branches" in branches_script
    assert "--transitions-path '/mnt/data/phylo branches'" in branches_script
    assert "--out-dir '/mnt/data/eval out/phylogeny'" in branches_script
    subprocess.run(["bash", "-n"], input=branches_script, text=True, check=True)

    trees_argv = cmds["phylogeny_trees"]
    assert trees_argv[:5] == ["flyloft", "job", "submit", "--cluster", "coreweave-barcelona"]
    assert "--image" in trees_argv and "oplm-train:2026.12" in trees_argv
    trees_script = trees_argv[-1]
    assert "tools/evo_eval" in trees_script
    assert "python -m tools.evo_eval.phylogeny trees" in trees_script
    assert "--trees-path '/mnt/data/phylo trees'" in trees_script
    assert "--out-dir '/mnt/data/eval out/phylogeny'" in trees_script
    subprocess.run(["bash", "-n"], input=trees_script, text=True, check=True)

    # 3. CLI `plan` places phylogeny stages in Tier 1 of execution_order.
    capsys.readouterr()
    assert (
        cluster_main(
            [
                "plan",
                "--checkpoint",
                str(ckpt),
                "--out-dir",
                str(out_dir),
                "--compute-coevolution",
                "--structures-dir",
                str(structures_dir),
                "--phylogeny-branches-path",
                str(branches_path),
                "--phylogeny-trees-path",
                str(trees_path),
            ]
        )
        == 0
    )
    plan_payload = json.loads(capsys.readouterr().out)
    assert plan_payload["execution_order"] == [
        ["simulate_trees", "engineering_pareto", "phylogeny_branches", "phylogeny_trees"],
        ["fold_esmfold"],
        ["score_esmif"],
        ["aggregate_summary"],
    ]
    assert "--compute-coevolution" in plan_payload["commands"]["simulate_trees"][-1]
    assert "phylogeny_branches" in plan_payload["commands"]
    assert "phylogeny_trees" in plan_payload["commands"]

    # 4. aggregate_tier2_results sets phylogeny=None when absent and merges when present.
    agg_absent = aggregate_tier2_results(tmp_path / "agg_absent")
    assert agg_absent["phylogeny"] is None

    agg_partial_dir = tmp_path / "agg_partial"
    (agg_partial_dir / "phylogeny").mkdir(parents=True)
    (agg_partial_dir / "phylogeny" / "branches_summary.json").write_text(
        json.dumps({"scoring": "ctmc", "next_sub_auroc": 0.77}),
        encoding="utf-8",
    )
    agg_partial = aggregate_tier2_results(agg_partial_dir)
    assert agg_partial["phylogeny"] == {
        "branches": {"scoring": "ctmc", "next_sub_auroc": 0.77},
        "trees": None,
    }

    agg_full_dir = tmp_path / "agg_full"
    (agg_full_dir / "phylogeny").mkdir(parents=True)
    (agg_full_dir / "phylogeny" / "branches_summary.json").write_text(
        json.dumps({"scoring": "ctmc", "next_sub_auroc": 0.81}),
        encoding="utf-8",
    )
    (agg_full_dir / "phylogeny" / "trees_summary.json").write_text(
        json.dumps({"methods": {"ctmc_divergence": {"normalized_rf": 0.15}}}),
        encoding="utf-8",
    )
    agg_full = aggregate_tier2_results(agg_full_dir)
    assert agg_full["phylogeny"] == {
        "branches": {"scoring": "ctmc", "next_sub_auroc": 0.81},
        "trees": {"methods": {"ctmc_divergence": {"normalized_rf": 0.15}}},
    }
    persisted = json.loads((agg_full_dir / "tier2_summary.json").read_text(encoding="utf-8"))
    assert persisted["phylogeny"] == agg_full["phylogeny"]


def test_cluster_eval_pr2_opt_in_manifold_oracles_and_vep_stages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tools.evo_eval.vep_benchmarks import SUPPORTED_BENCHMARKS

    ckpt = Path("/mnt/data/ckpt with spaces/model")
    out_dir = Path("/mnt/data/eval out")
    manifold_targets = Path("/mnt/data/manifold targets/targets.json")
    indelome_path = Path("/mnt/data/vep data/indelome.csv")
    tsuboyama_path = Path("/mnt/data/vep data/tsuboyama dir")
    hmmer_db = Path("/mnt/data/pfam db/Pfam-A.hmm")
    clean_tmpl = "clean-infer --fasta-dir {fasta_dir} --out {out_csv} --work {out_dir}"

    # 1. Default invocation remains unchanged (6 original stages, no manifold/fastas).
    default_cmds = build_tier2_eval_cmds(ckpt, out_dir)
    assert set(default_cmds.keys()) == {
        "simulate_trees",
        "engineering_pareto",
        "fold_esmfold",
        "fold_boltz2",
        "score_esmif",
        "aggregate_summary",
    }
    assert "manifold/fastas" not in default_cmds["fold_esmfold"][-1]
    assert "manifold/fastas" not in default_cmds["fold_boltz2"][-1]

    # 2. Validation guards for invalid benchmark names and orphan oracle options.
    with pytest.raises(ValueError, match="Unknown VEP benchmark"):
        build_tier2_eval_cmds(ckpt, out_dir, vep_benchmarks={"unknown": indelome_path})
    with pytest.raises(ValueError, match="manifold_targets_json"):
        build_tier2_eval_cmds(ckpt, out_dir, hmmer_db=hmmer_db)
    with pytest.raises(ValueError, match="manifold_targets_json"):
        build_tier2_eval_cmds(ckpt, out_dir, clean_cmd_template=clean_tmpl)
    with pytest.raises(ValueError, match="clean_cmd_template"):
        build_tier2_eval_cmds(
            ckpt, out_dir, manifold_targets_json=manifold_targets, clean_cmd_template="   "
        )

    # 3. Full PR 2 opt-in flags wire manifold, VEP, HMMER, CLEAN, and parse-oracles.
    cmds = build_tier2_eval_cmds(
        ckpt,
        out_dir,
        cluster="coreweave-barcelona",
        train_image="oplm-train:2026.12",
        manifold_targets_json=manifold_targets,
        vep_benchmarks={"tsuboyama": tsuboyama_path, "indelome": indelome_path},
        hmmer_db=hmmer_db,
        hmmer_image="hmmer:3.4",
        clean_cmd_template=clean_tmpl,
        clean_image=None,
    )
    assert set(cmds.keys()) == {
        "simulate_trees",
        "engineering_pareto",
        "manifold_sweep",
        "vep_indelome",
        "vep_tsuboyama",
        "fold_esmfold",
        "fold_boltz2",
        "hmmer_search",
        "clean_predict",
        "score_esmif",
        "manifold_parse_oracles",
        "aggregate_summary",
    }
    repo_stages = {
        "simulate_trees",
        "engineering_pareto",
        "manifold_sweep",
        "vep_indelome",
        "vep_tsuboyama",
        "manifold_parse_oracles",
        "aggregate_summary",
    }
    for key, argv in cmds.items():
        assert argv[:5] == ["flyloft", "job", "submit", "--cluster", "coreweave-barcelona"], key
        script = argv[-1]
        assert "set -euo pipefail" in script, key
        if key in repo_stages:
            assert "tools/evo_eval" in script, key
        else:
            assert "tools/evo_eval" not in script, key
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)

    # manifold_sweep + folding feed
    sweep_argv = cmds["manifold_sweep"]
    assert "--image" in sweep_argv and "oplm-train:2026.12" in sweep_argv
    assert "python -m tools.evo_eval.manifold sweep" in sweep_argv[-1]
    assert "--targets-json '/mnt/data/manifold targets/targets.json'" in sweep_argv[-1]
    assert "--out-dir '/mnt/data/eval out/manifold'" in sweep_argv[-1]
    assert "--fasta-dir '/mnt/data/eval out/manifold/fastas'" in cmds["fold_esmfold"][-1]
    assert "--fasta-dir '/mnt/data/eval out/manifold/fastas'" in cmds["fold_boltz2"][-1]

    # VEP benchmark stages
    for bench_name, bench_path in (
        ("indelome", indelome_path),
        ("tsuboyama", tsuboyama_path),
    ):
        assert bench_name in SUPPORTED_BENCHMARKS
        vep_argv = cmds[f"vep_{bench_name}"]
        assert "--image" in vep_argv and "oplm-train:2026.12" in vep_argv
        vep_script = vep_argv[-1]
        assert "python -m tools.evo_eval.vep_benchmarks" in vep_script
        assert f"--benchmark {bench_name}" in vep_script
        assert f"--data-path '{bench_path}'" in vep_script
        assert f"--out-dir '/mnt/data/eval out/vep_benchmarks/{bench_name}'" in vep_script

    # HMMER & CLEAN stages (no hardcoded CLEAN container tag)
    hmmer_argv = cmds["hmmer_search"]
    assert "--image" in hmmer_argv and "hmmer:3.4" in hmmer_argv
    hmmer_script = hmmer_argv[-1]
    assert "shopt -s nullglob" in hmmer_script
    assert "hmmsearch --tblout '/mnt/data/eval out/manifold/hmmer.tblout' --noali -E 1e-5" in (
        hmmer_script
    )
    assert "'/mnt/data/pfam db/Pfam-A.hmm'" in hmmer_script
    assert "'/mnt/data/eval out/manifold/all_sequences.fasta'" in hmmer_script

    clean_argv = cmds["clean_predict"]
    assert "--image" not in clean_argv
    clean_script = clean_argv[-1]
    assert "--fasta-dir '/mnt/data/eval out/manifold/fastas'" in clean_script
    assert "--out '/mnt/data/eval out/manifold/clean_predictions.csv'" in clean_script
    assert "--work '/mnt/data/eval out/manifold'" in clean_script

    # manifold_parse_oracles consumes manifest, active fold metrics, hmmer tblout, and clean csv
    parse_argv = cmds["manifold_parse_oracles"]
    assert "--gpus" not in parse_argv
    assert "--image" in parse_argv and "oplm-train:2026.12" in parse_argv
    parse_script = parse_argv[-1]
    assert "python -m tools.evo_eval.manifold parse-oracles" in parse_script
    assert "--manifest '/mnt/data/eval out/manifold/manifold_manifest.json'" in parse_script
    assert "--out-json '/mnt/data/eval out/manifold/oracle_metrics.json'" in parse_script
    assert "--fold-metrics '/mnt/data/eval out/fold_esmfold/fold_metrics.json'" in parse_script
    assert "--hmmer-tblout '/mnt/data/eval out/manifold/hmmer.tblout'" in parse_script
    assert "--clean-csv '/mnt/data/eval out/manifold/clean_predictions.csv'" in parse_script

    # Without hmmer/clean and with use_boltz2=True, parse-oracles omits optional flags
    # and reads fold_boltz2/fold_metrics.json.
    cmds_boltz = build_tier2_eval_cmds(
        ckpt,
        out_dir,
        use_boltz2=True,
        manifold_targets_json=manifold_targets,
    )
    assert "hmmer_search" not in cmds_boltz
    assert "clean_predict" not in cmds_boltz
    boltz_parse = cmds_boltz["manifold_parse_oracles"][-1]
    assert "--fold-metrics '/mnt/data/eval out/fold_boltz2/fold_metrics.json'" in boltz_parse
    assert "--hmmer-tblout" not in boltz_parse
    assert "--clean-csv" not in boltz_parse

    # 4. CLI `plan` places PR 2 stages in the exact 4-tier execution_order.
    capsys.readouterr()
    assert (
        cluster_main(
            [
                "plan",
                "--checkpoint",
                str(ckpt),
                "--out-dir",
                str(out_dir),
                "--manifold-targets-json",
                str(manifold_targets),
                "--vep-benchmark",
                f"tsuboyama={tsuboyama_path}",
                "--vep-benchmark",
                f"indelome={indelome_path}",
                "--hmmer-db",
                str(hmmer_db),
                "--hmmer-image",
                "hmmer:3.4",
                "--clean-cmd-template",
                clean_tmpl,
                "--clean-image",
                "clean:custom",
            ]
        )
        == 0
    )
    plan_payload = json.loads(capsys.readouterr().out)
    assert plan_payload["execution_order"] == [
        [
            "simulate_trees",
            "engineering_pareto",
            "manifold_sweep",
            "vep_indelome",
            "vep_tsuboyama",
        ],
        ["fold_esmfold", "hmmer_search", "clean_predict"],
        ["score_esmif", "manifold_parse_oracles"],
        ["aggregate_summary"],
    ]
    assert "clean:custom" in plan_payload["commands"]["clean_predict"]

    with pytest.raises(ValueError, match="NAME=PATH"):
        cluster_main(
            [
                "plan",
                "--checkpoint",
                str(ckpt),
                "--out-dir",
                str(out_dir),
                "--vep-benchmark",
                "missing_equals",
            ]
        )
    with pytest.raises(ValueError, match="Duplicate VEP benchmark"):
        cluster_main(
            [
                "plan",
                "--checkpoint",
                str(ckpt),
                "--out-dir",
                str(out_dir),
                "--vep-benchmark",
                f"indelome={indelome_path}",
                "--vep-benchmark",
                f"indelome={tsuboyama_path}",
            ]
        )

    # 5. aggregate_tier2_results sets PR 2 keys to None when absent and merges when present.
    agg_absent = aggregate_tier2_results(tmp_path / "pr2_agg_absent")
    assert agg_absent["manifold"] is None
    assert agg_absent["manifold_oracles"] is None
    assert agg_absent["vep_benchmarks"] is None

    agg_full_dir = tmp_path / "pr2_agg_full"
    (agg_full_dir / "manifold").mkdir(parents=True)
    (agg_full_dir / "manifold" / "manifold_summary.json").write_text(
        json.dumps({"n_targets": 2, "modes": {"mode1a_sub_only": {"identity_mae": 0.03}}}),
        encoding="utf-8",
    )
    (agg_full_dir / "manifold" / "oracle_metrics.json").write_text(
        json.dumps({"hmmer": {"overall": {"hmmer_hit_rate": 0.92}}}),
        encoding="utf-8",
    )
    for bench_name, spearman in (("indelome", 0.61), ("tsuboyama", 0.74)):
        bench_dir = agg_full_dir / "vep_benchmarks" / bench_name
        bench_dir.mkdir(parents=True)
        (bench_dir / "vep_summary.json").write_text(
            json.dumps({"benchmark": bench_name, "scorers": {"ctmc": {"spearman": spearman}}}),
            encoding="utf-8",
        )
    agg_full = aggregate_tier2_results(agg_full_dir)
    assert agg_full["manifold"] == {
        "n_targets": 2,
        "modes": {"mode1a_sub_only": {"identity_mae": 0.03}},
    }
    assert agg_full["manifold_oracles"] == {"hmmer": {"overall": {"hmmer_hit_rate": 0.92}}}
    assert agg_full["vep_benchmarks"] == {
        "indelome": {"benchmark": "indelome", "scorers": {"ctmc": {"spearman": 0.61}}},
        "tsuboyama": {"benchmark": "tsuboyama", "scorers": {"ctmc": {"spearman": 0.74}}},
    }
    persisted = json.loads((agg_full_dir / "tier2_summary.json").read_text(encoding="utf-8"))
    assert persisted["manifold"] == agg_full["manifold"]
    assert persisted["manifold_oracles"] == agg_full["manifold_oracles"]
    assert persisted["vep_benchmarks"] == agg_full["vep_benchmarks"]
