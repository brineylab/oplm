"""Tests for Pinion-style branch substitution and PHYLA-style tree recovery evaluations."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from tools.evo_eval.phylogeny import (
    BranchTransition,
    _aligned_pair_edits,
    _ctmc_distance_matrix,
    _directional_log_rate,
    _hamming_jc_distance_matrix,
    _prune_tree_to_leaves,
    _reverse_edits,
    evaluate_branch_substitutions,
    evaluate_tree_recovery,
    load_branch_transitions,
    load_tree_recovery_families,
    neighbor_joining,
    normalized_rf_distance,
    patristic_distance_matrix,
    tree_bipartitions,
)
from tools.evo_eval.phylogeny import main as phylogeny_main
from tools.evo_eval.trees import parse_newick

from oplm.data.tokenizer import get_tokenizer
from oplm.model import OplmConfig, OplmForMaskedLM
from oplm.model.evo_modules import EVO_AA_TO_INDEX, EvoRateOutputs

if TYPE_CHECKING:
    from pathlib import Path


class _OracleBranchModel:
    """Stub Evo model assigning peak sub_rate and sub_log_probs to target edits."""

    def __init__(
        self,
        targets: dict[str, tuple[int, str]],
        *,
        t_min: float = 0.005,
        max_position_embeddings: int = 128,
        target_sub_rate: float = 5.0,
        bg_sub_rate: float = 0.05,
    ) -> None:
        self.config = SimpleNamespace(
            evo_enabled=True,
            evo_t_min=t_min,
            max_position_embeddings=max_position_embeddings,
        )
        self._targets = targets
        self._target_sub_rate = target_sub_rate
        self._bg_sub_rate = bg_sub_rate
        self.tokenizer = get_tokenizer()
        self.id_to_aa = {
            idx: aa for idx, aa in enumerate(self.tokenizer.convert_ids_to_tokens(list(range(33))))
        }
        self.seen_evo_times: list[float] = []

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
        assert return_evo_rates
        assert evo_time is not None
        bsz, width = input_ids.shape
        sub_rate = torch.full((bsz, width), self._bg_sub_rate, dtype=torch.float32)
        del_rate = torch.full((bsz, width), 1e-4, dtype=torch.float32)
        ins_rate = torch.full((bsz, width), 1e-4, dtype=torch.float32)
        sub_log_probs = torch.full((bsz, width, 20), math.log(1.0 / 19.0), dtype=torch.float32)
        ins_log_probs = torch.full((bsz, width, 20), math.log(1.0 / 20.0), dtype=torch.float32)

        for row in range(bsz):
            seq_len = int(attention_mask[row].sum().item()) - 2
            chars = [
                self.id_to_aa[int(input_ids[row, pos].item())] for pos in range(1, seq_len + 1)
            ]
            seq = "".join(chars)
            self.seen_evo_times.append(float(evo_time[row, 1].item()))
            for pos in range(seq_len):
                wt_idx = EVO_AA_TO_INDEX[chars[pos]]
                sub_log_probs[row, pos + 1, wt_idx] = float("-inf")
            if seq in self._targets:
                mut_pos, mut_aa = self._targets[seq]
                wt_idx = EVO_AA_TO_INDEX[chars[mut_pos]]
                mut_idx = EVO_AA_TO_INDEX[mut_aa]
                sub_rate[row, mut_pos + 1] = self._target_sub_rate
                probs = torch.full((20,), 1e-3 / 18.0, dtype=torch.float32)
                probs[wt_idx] = 0.0
                probs[mut_idx] = 1.0 - 1e-3
                sub_log_probs[row, mut_pos + 1] = torch.where(
                    probs > 0, torch.log(probs), torch.full_like(probs, float("-inf"))
                )

        return {
            "evo_rates": EvoRateOutputs(
                sub_rate=sub_rate,
                del_rate=del_rate,
                ins_rate=ins_rate,
                sub_log_probs=sub_log_probs,
                ins_log_probs=ins_log_probs,
            )
        }


def test_load_branch_transitions_peint_txt_and_jsonl_parquet(tmp_path: Path) -> None:
    # 1. Single PEINT zenodo_meta .txt file (header + 3-token rows).
    txt_dir = tmp_path / "peint_txt"
    txt_dir.mkdir()
    peint_file = txt_dir / "peint__local_data__unaligned__test_transitions_dir__PF00001.txt"
    peint_file.write_text(
        "2 transitions\nACDEFG ACDEFA 0.125\nMKTLVG MKTLVA 0.0\n",
        encoding="utf-8",
    )
    parsed_single = load_branch_transitions(peint_file)
    assert len(parsed_single) == 2
    assert parsed_single[0].parent_seq == "ACDEFG"
    assert parsed_single[0].child_seq == "ACDEFA"
    assert parsed_single[0].branch_length == pytest.approx(0.125)
    assert parsed_single[0].family_id == "PF00001"
    assert parsed_single[1].branch_length == pytest.approx(0.0)
    assert parsed_single[1].family_id == "PF00001"

    # Directory of PEINT .txt files with max_branches cap.
    second_file = txt_dir / "peint__local_data__PF00002.txt"
    second_file.write_text("GGGGAA GGGGAC 0.5\n", encoding="utf-8")
    parsed_dir = load_branch_transitions(txt_dir)
    # Files are traversed in sorted path order: "PF00002" precedes "unaligned__...PF00001".
    assert [t.family_id for t in parsed_dir] == ["PF00002", "PF00001", "PF00001"]
    assert len(load_branch_transitions(txt_dir, max_branches=2)) == 2

    # 2. JSONL manifest.
    jsonl_path = tmp_path / "branches.jsonl"
    rows = [
        {
            "branch_id": "b1",
            "parent_seq": "ACDEFG",
            "child_seq": "ACDEFA",
            "branch_length": 0.2,
            "family_id": "famA",
        },
        {
            "parent_seq": "MKTLVG",
            "child_seq": "MKTLAG",
            "branch_length": 0.4,
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    parsed_jsonl = load_branch_transitions(jsonl_path)
    assert len(parsed_jsonl) == 2
    assert parsed_jsonl[0].branch_id == "b1"
    assert parsed_jsonl[0].family_id == "famA"
    assert parsed_jsonl[1].family_id == ""

    # 3. Parquet manifest.
    pq_path = tmp_path / "branches.parquet"
    table = pa.table(
        {
            "branch_id": ["p1", "p2"],
            "parent_seq": ["ACDEFG", "MKTLVG"],
            "child_seq": ["ACDEFA", "MKTLVA"],
            "branch_length": [0.1, 0.3],
            "family_id": ["famP", "famP"],
        }
    )
    pq.write_table(table, pq_path)
    parsed_pq = load_branch_transitions(pq_path)
    assert len(parsed_pq) == 2
    assert parsed_pq[0] == BranchTransition("p1", "ACDEFG", "ACDEFA", 0.1, "famP")
    assert parsed_pq[1].branch_length == pytest.approx(0.3)

    # 4. Missing path and malformed text raise explicit errors.
    with pytest.raises(FileNotFoundError):
        load_branch_transitions(tmp_path / "missing.txt")
    bad_txt = tmp_path / "bad.txt"
    bad_txt.write_text("ACDEFG ACDEFA\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_branch_transitions(bad_txt)


def test_evaluate_branch_substitutions_oracle_and_edge_cases() -> None:
    tokenizer = get_tokenizer()
    seq_a = "ACDEFGHIKLMNPQRSTVWY"  # len 20
    mut_a = "ACDEFGHIKLMNPQRSTVWA"  # pos 19: Y -> A
    seq_b = "MKTAYIAKQRQISFVKSHFS"  # len 20
    mut_b = "MKTAYIAKWRQISFVKSHFS"  # pos 8: Q -> W

    stub = _OracleBranchModel(
        targets={seq_a: (19, "A"), seq_b: (8, "W")},
        t_min=0.01,
        max_position_embeddings=32,  # max_seq_len = 30
        target_sub_rate=5.0,
        bg_sub_rate=0.05,
    )
    transitions = [
        # Valid, normal branch length.
        BranchTransition("t_ok_1", seq_a, mut_a, 0.2, "f1"),
        # Valid, branch_length=0.0 -> clamped to t_min=0.01.
        BranchTransition("t_ok_zero", seq_b, mut_b, 0.0, "f2"),
        # Valid, equal-length with shared gap column -> collapsed cleanly to seq_a -> mut_a.
        BranchTransition(
            "t_shared_gap", "AC-DEFGHIKLMNPQRSTVWY", "AC-DEFGHIKLMNPQRSTVWA", 0.2, "f1"
        ),
        # Skipped: indel (length mismatch).
        BranchTransition("t_indel_len", seq_a, seq_a[:-1], 0.1, "f1"),
        # Skipped: single-sided aligned gap (indel).
        BranchTransition(
            "t_indel_gap", "AC-DEFGHIKLMNPQRSTVWY", "ACADEFGHIKLMNPQRSTVWY", 0.1, "f1"
        ),
        # Skipped: identical.
        BranchTransition("t_ident", seq_a, seq_a, 0.1, "f1"),
        # Skipped: non-canonical AA 'X'.
        BranchTransition("t_noncanon", "XCDEFGHIKLMNPQRSTVWY", "XCDEFGHIKLMNPQRSTVWA", 0.1, "f1"),
        # Skipped: too long (> max_position_embeddings - 2 = 30).
        BranchTransition("t_long", "A" * 31, "C" + "A" * 30, 0.1, "f1"),
    ]

    report = evaluate_branch_substitutions(
        stub,  # type: ignore[arg-type]
        tokenizer,
        transitions,
        scoring="ctmc",
        batch_size=2,
        device=torch.device("cpu"),
    )
    assert report["scoring"] == "ctmc"
    assert report["n_total"] == len(transitions)
    assert report["n_scored"] == 3
    assert report["n_skipped_indel_or_identical"] == 3
    assert report["n_skipped_non_canonical"] == 1
    assert report["n_skipped_too_long"] == 1
    assert report["n_clamped_branch_length"] == 1
    assert report["site_mutation_auroc"] == pytest.approx(1.0)
    assert report["next_sub_auroc"] == pytest.approx(1.0)
    assert report["next_sub_mrr"] == pytest.approx(1.0)
    assert report["top_10_recall"] == pytest.approx(1.0)
    assert report["top_50_recall"] == pytest.approx(1.0)
    assert report["aa_given_site_top1_acc"] == pytest.approx(1.0)
    assert math.isfinite(report["aa_given_site_nll"])
    assert report["expected_vs_observed_rate_ratio"] > 0.0
    # Verify t=0.0 was clamped to t_min=0.01 (never passed 0.0 to model).
    assert any(math.isclose(t, 0.01, rel_tol=1e-6) for t in stub.seen_evo_times)
    assert all(t >= 0.01 - 1e-8 for t in stub.seen_evo_times)

    # Verify expected_vs_observed_rate_ratio formula on branch t_ok_1:
    # t=0.2, sum(sub_rate) = 5.0 + 19 * 0.05 = 5.95, n_obs = 1 -> 0.2 * 5.95 = 1.19.
    # For t_ok_zero: t_eff=0.01, sum = 5.95 -> 0.0595.
    expected_ratio = (1.19 + 0.0595 + 1.19) / 3.0
    assert report["expected_vs_observed_rate_ratio"] == pytest.approx(expected_ratio, rel=1e-5)

    # Verify wt_marginals scoring on a tiny OplmForMaskedLM(evo_enabled=True).
    tiny_cfg = OplmConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        max_position_embeddings=64,
        evo_enabled=True,
    )
    tiny_model = OplmForMaskedLM(tiny_cfg).eval()
    wt_report = evaluate_branch_substitutions(
        tiny_model,
        tokenizer,
        transitions[:2],
        scoring="wt_marginals",
        batch_size=2,
        device=torch.device("cpu"),
    )
    assert wt_report["scoring"] == "wt_marginals"
    assert wt_report["n_scored"] == 2
    assert wt_report["expected_vs_observed_rate_ratio"] is None
    for key in (
        "site_mutation_auroc",
        "next_sub_auroc",
        "next_sub_mrr",
        "top_10_recall",
        "top_50_recall",
        "aa_given_site_top1_acc",
        "aa_given_site_nll",
    ):
        assert math.isfinite(wt_report[key])

    with pytest.raises(ValueError, match="scoring"):
        evaluate_branch_substitutions(tiny_model, tokenizer, transitions[:1], scoring="bogus")


def test_patristic_neighbor_joining_and_normalized_rf_exactness() -> None:
    newick = "(((A:0.1,B:0.2):0.3,(C:0.15,D:0.25):0.35):0.4,(E:0.5,F:0.6):0.2);"
    tree = parse_newick(newick)
    leaves = ["A", "B", "C", "D", "E", "F"]

    dist = patristic_distance_matrix(tree, leaves)
    assert dist.shape == (6, 6)
    assert np.allclose(dist, dist.T)
    assert np.allclose(np.diag(dist), 0.0)
    # Check specific shortest paths.
    assert dist[0, 1] == pytest.approx(0.3)  # A-B
    assert dist[0, 2] == pytest.approx(0.1 + 0.3 + 0.35 + 0.15)  # A-C = 0.90
    assert dist[0, 4] == pytest.approx(0.1 + 0.3 + 0.4 + 0.2 + 0.5)  # A-E = 1.50

    reconstructed = neighbor_joining(dist, leaves)
    assert len(tree_bipartitions(tree)) == 3  # 6 - 3 non-trivial splits
    assert tree_bipartitions(reconstructed) == tree_bipartitions(tree)
    assert normalized_rf_distance(tree, reconstructed) == pytest.approx(0.0)

    # Reconstructed tree preserves exact additive patristic distances.
    recon_dist = patristic_distance_matrix(reconstructed, leaves)
    assert np.allclose(recon_dist, dist, atol=1e-10)

    # Swapping two leaves across clades exchanges 2 of 3 splits -> nRF == 4/6 == 2/3.
    swapped = parse_newick("(((A:0.1,E:0.2):0.3,(C:0.15,D:0.25):0.35):0.4,(B:0.5,F:0.6):0.2);")
    nrf_swapped = normalized_rf_distance(tree, swapped)
    assert nrf_swapped == pytest.approx(2.0 / 3.0)

    # Mismatched leaf sets raise ValueError.
    with pytest.raises(ValueError):
        normalized_rf_distance(tree, parse_newick("((A:0.1,B:0.2):0.3,G:0.4);"))

    # 3-leaf tree has no non-trivial bipartitions -> nRF == 0.0.
    t3_a = parse_newick("((A:0.1,B:0.2):0.3,C:0.4);")
    t3_b = parse_newick("(A:0.5,(B:0.2,C:0.1):0.3);")
    assert tree_bipartitions(t3_a) == set()
    assert normalized_rf_distance(t3_a, t3_b) == pytest.approx(0.0)


def test_load_tree_recovery_families_dir_and_json_and_om_forwards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    newick = "(((s1:0.1,s2:0.1):0.2,s3:0.3):0.2,(s4:0.15,s5:0.15):0.25);"
    seqs = {
        "s1": "ACDEFGHIKLMNPQRSTVWY",
        "s2": "ACDEFGHIKLMNPQRSTVWA",
        "s3": "ACDEFGHIKLMNPQRTTVWA",
        "s4": "MCDEFWYIKLMNPQRSTVWY",
        "s5": "MCDEFWYIKLMNPQRSTVWA",
    }

    # 1. Directory with .nwk + .a3m (including lowercase insertions and path-like header).
    trees_dir = tmp_path / "trees_dir"
    trees_dir.mkdir()
    (trees_dir / "fam1.nwk").write_text(newick + "\n", encoding="utf-8")
    a3m_lines = [
        ">s1 description\nACDEFaaGHIKLMNPQRSTVWY",
        f">dir/s2.fa\n{seqs['s2']}",
        f">s3\n{seqs['s3'][:5]}zzz{seqs['s3'][5:]}",
        f">s4\n{seqs['s4']}",
        f">s5\n{seqs['s5']}",
    ]
    (trees_dir / "fam1.a3m").write_text("\n".join(a3m_lines) + "\n", encoding="utf-8")

    loaded_dir = load_tree_recovery_families(trees_dir)
    assert len(loaded_dir) == 1
    assert loaded_dir[0]["family_id"] == "fam1"
    assert loaded_dir[0]["leaf_sequences"] == seqs

    # 2. JSON manifest.
    json_path = tmp_path / "families.json"
    json_path.write_text(
        json.dumps(
            {
                "families": [
                    {
                        "family_id": "fam1",
                        "newick": newick,
                        "leaf_sequences": seqs,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded_json = load_tree_recovery_families(json_path)
    assert len(loaded_json) == 1
    assert loaded_json[0]["leaf_sequences"] == seqs
    assert len(load_tree_recovery_families(json_path, max_families=1)) == 1

    # 3. Verify evaluate_tree_recovery runs all 4 methods with strictly O(M) forwards per mode.
    tiny_cfg = OplmConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        max_position_embeddings=64,
        evo_enabled=True,
    )
    model = OplmForMaskedLM(tiny_cfg).eval()
    tokenizer = get_tokenizer()

    orig_forward = model.forward
    mode_counts = {"ctmc_or_evo_emb": 0, "mlm_emb": 0}

    def _counting_forward(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("evo_time") is not None or kwargs.get("return_evo_rates"):
            mode_counts["ctmc_or_evo_emb"] += 1
        else:
            mode_counts["mlm_emb"] += 1
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward", _counting_forward)

    report = evaluate_tree_recovery(
        model,
        tokenizer,
        loaded_json,
        methods=("ctmc_divergence", "embedding_evo_cosine", "embedding_mlm_cosine", "hamming_jc"),
        t_probe=0.3,
        batch_size=2,
        device=torch.device("cpu"),
    )
    # 5 leaves, batch_size=2 -> ceil(5/2) = 3 forwards per model mode (never C(5,2)=10).
    # Two evo modes (ctmc_divergence + embedding_evo_cosine) -> 2 * 3 = 6 <= 2 * 5.
    # One mlm mode (embedding_mlm_cosine) -> 3 <= 5.
    # hamming_jc -> 0 forwards.
    assert mode_counts["ctmc_or_evo_emb"] == 6
    assert mode_counts["mlm_emb"] == 3

    for method in (
        "ctmc_divergence",
        "embedding_evo_cosine",
        "embedding_mlm_cosine",
        "hamming_jc",
    ):
        stats = report["methods"][method]
        assert stats["n_families"] == 1
        assert math.isfinite(stats["patristic_spearman"])
        assert math.isfinite(stats["patristic_pearson"])
        assert 0.0 <= stats["normalized_rf"] <= 1.0
        assert stats["split_recovery"] == pytest.approx(1.0 - stats["normalized_rf"])


def test_phylogeny_cli_branches_and_trees(tmp_path: Path) -> None:
    tiny_cfg = OplmConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        max_position_embeddings=64,
        evo_enabled=True,
    )
    model = OplmForMaskedLM(tiny_cfg).eval()
    ckpt_dir = tmp_path / "ckpt"
    model.save_pretrained(ckpt_dir)

    # Branch transitions CLI.
    transitions_path = tmp_path / "transitions.txt"
    transitions_path.write_text(
        "2 transitions\nACDEFGHIKL ACDEFGHIKA 0.15\nMKTAYIAKQR MKTAYIAKQW 0.25\n",
        encoding="utf-8",
    )
    branches_out = tmp_path / "branches_out"
    rc_b = phylogeny_main(
        [
            "branches",
            "--checkpoint",
            str(ckpt_dir),
            "--transitions-path",
            str(transitions_path),
            "--out-dir",
            str(branches_out),
            "--scoring",
            "ctmc",
            "--batch-size",
            "2",
            "--device",
            "cpu",
        ]
    )
    assert rc_b == 0
    branches_summary = json.loads(
        (branches_out / "branches_summary.json").read_text(encoding="utf-8")
    )
    assert branches_summary["n_scored"] == 2
    assert branches_summary["scoring"] == "ctmc"
    assert math.isfinite(branches_summary["next_sub_mrr"])

    # Tree recovery CLI.
    trees_path = tmp_path / "trees.json"
    trees_path.write_text(
        json.dumps(
            {
                "families": [
                    {
                        "family_id": "fam_cli",
                        "newick": "((a:0.1,b:0.2):0.3,(c:0.15,d:0.25):0.2);",
                        "leaf_sequences": {
                            "a": "ACDEFGHIKL",
                            "b": "ACDEFGHIKA",
                            "c": "MCDEFWYIKL",
                            "d": "MCDEFWYIKA",
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    trees_out = tmp_path / "trees_out"
    rc_t = phylogeny_main(
        [
            "trees",
            "--checkpoint",
            str(ckpt_dir),
            "--trees-path",
            str(trees_path),
            "--out-dir",
            str(trees_out),
            "--methods",
            "ctmc_divergence,hamming_jc",
            "--batch-size",
            "2",
            "--device",
            "cpu",
        ]
    )
    assert rc_t == 0
    trees_summary = json.loads((trees_out / "trees_summary.json").read_text(encoding="utf-8"))
    assert trees_summary["n_families_scored"] == 1
    assert set(trees_summary["methods"].keys()) == {"ctmc_divergence", "hamming_jc"}


def test_tree_topology_polytomy_tiebreak_and_nj_validation() -> None:
    # 4-leaf bifurcating tree: equal-size split tie-breaking & root-split deduplication.
    bif_a = parse_newick("((A:0.1,B:0.1):0.2,(C:0.1,D:0.1):0.2);")
    bif_reroot = parse_newick("((C:0.1,D:0.1):0.2,(A:0.1,B:0.1):0.2);")
    bif_unrooted = parse_newick("(A:0.1,B:0.1,(C:0.1,D:0.1):0.2);")
    expected_split = {frozenset({"A", "B"})}
    assert tree_bipartitions(bif_a) == expected_split
    assert tree_bipartitions(bif_reroot) == expected_split
    assert tree_bipartitions(bif_unrooted) == expected_split
    assert normalized_rf_distance(bif_a, bif_reroot) == pytest.approx(0.0)
    assert normalized_rf_distance(bif_a, bif_unrooted) == pytest.approx(0.0)

    # Polytomy (star) has no non-trivial splits -> nRF 1.0 vs bifurcating, 0.0 vs star.
    star = parse_newick("(A:0.1,B:0.1,C:0.1,D:0.1);")
    assert tree_bipartitions(star) == set()
    assert normalized_rf_distance(star, bif_a) == pytest.approx(1.0)
    assert normalized_rf_distance(star, star) == pytest.approx(0.0)

    # Partial-overlap pruning preserves exact pairwise patristic distances.
    full_tree = parse_newick("(((A:0.1,B:0.2):0.3,(C:0.15,D:0.25):0.35):0.4,(E:0.5,F:0.6):0.2);")
    keep = ["A", "C", "E", "F"]
    pruned = _prune_tree_to_leaves(full_tree, set(keep))
    assert np.allclose(
        patristic_distance_matrix(pruned, keep),
        patristic_distance_matrix(full_tree, keep),
        atol=1e-12,
    )

    # neighbor_joining rejects malformed inputs.
    valid_d = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="square"):
        neighbor_joining(np.zeros((2, 3)), ["A", "B"])
    with pytest.raises(ValueError, match="square"):
        neighbor_joining(np.zeros((2,)), ["A", "B"])
    with pytest.raises(ValueError, match="at least 2"):
        neighbor_joining(np.zeros((1, 1)), ["A"])
    with pytest.raises(ValueError, match="length"):
        neighbor_joining(valid_d, ["A", "B", "C"])
    with pytest.raises(ValueError, match="symmetric"):
        neighbor_joining(np.array([[0.0, 1.0], [2.0, 0.0]]), ["A", "B"])
    with pytest.raises(ValueError, match="finite"):
        neighbor_joining(np.array([[0.0, np.nan], [np.nan, 0.0]]), ["A", "B"])
    with pytest.raises(ValueError, match="finite"):
        neighbor_joining(np.array([[0.0, np.inf], [np.inf, 0.0]]), ["A", "B"])
    with pytest.raises(ValueError, match="duplicates"):
        neighbor_joining(valid_d, ["A", "A"])
    with pytest.raises(ValueError, match="empty"):
        neighbor_joining(valid_d, ["A", ""])


def test_tree_recovery_three_leaf_indels_unaligned_and_noncanonical() -> None:
    tiny_cfg = OplmConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        max_position_embeddings=64,
        evo_enabled=True,
    )
    model = OplmForMaskedLM(tiny_cfg).eval()
    tokenizer = get_tokenizer()

    # 1. 3-leaf family returns None for normalized_rf / split_recovery (no vacuous 0.0 / 1.0).
    fam_3 = {
        "family_id": "fam3",
        "newick": "((a:0.1,b:0.2):0.3,c:0.5);",
        "leaf_sequences": {
            "a": "ACDEFGHIKL",
            "b": "ACDEFGHIKA",
            "c": "MCDEFWYIKA",
        },
    }
    rep_3 = evaluate_tree_recovery(
        model,
        tokenizer,
        [fam_3],
        methods=("hamming_jc",),
        device=torch.device("cpu"),
    )
    assert rep_3["n_families_scored"] == 1
    assert rep_3["methods"]["hamming_jc"]["patristic_spearman"] is not None
    assert rep_3["methods"]["hamming_jc"]["patristic_pearson"] is not None
    assert rep_3["methods"]["hamming_jc"]["normalized_rf"] is None
    assert rep_3["methods"]["hamming_jc"]["split_recovery"] is None
    assert rep_3["families"][0]["methods"]["hamming_jc"]["normalized_rf"] is None
    assert rep_3["families"][0]["methods"]["hamming_jc"]["split_recovery"] is None

    # Mixing a 3-leaf and 4-leaf family averages RF only over the 4-leaf family.
    fam_4 = {
        "family_id": "fam4",
        "newick": "((a:0.1,b:0.1):0.4,(c:0.1,d:0.1):0.4);",
        "leaf_sequences": {
            "a": "ACDEFGHIKL",
            "b": "ACDEFGHIKA",
            "c": "WWWWWWWWWW",
            "d": "WWWWWWWWWC",
        },
    }
    rep_mix = evaluate_tree_recovery(
        model,
        tokenizer,
        [fam_3, fam_4],
        methods=("hamming_jc",),
        device=torch.device("cpu"),
    )
    fam4_nrf = rep_mix["families"][1]["methods"]["hamming_jc"]["normalized_rf"]
    assert fam4_nrf == pytest.approx(0.0)
    assert rep_mix["methods"]["hamming_jc"]["normalized_rf"] == pytest.approx(fam4_nrf)
    assert rep_mix["methods"]["hamming_jc"]["split_recovery"] == pytest.approx(1.0)

    # 2. Direct aligned indel edit decomposition (shared gap inside del + adjacent del+ins).
    edits_shared_del = _aligned_pair_edits("ACD-EF", "AC---F")
    assert edits_shared_del.subs == []
    assert edits_shared_del.ins == []
    assert edits_shared_del.dels == [(2, 2, "DE")]

    edits_adj = _aligned_pair_edits("ACDE--FG", "AC---AFG")
    assert edits_adj.subs == []
    assert edits_adj.dels == [(2, 2, "DE")]
    assert edits_adj.ins == [(4, 2, "A")]

    # Verify _reverse_edits and _directional_log_rate / _ctmc_distance_matrix exactness.
    from oplm.evo.vep import _CachedRateLogArrays

    def _const_rates(length: int, log_r: float, sub_lp: float, ins_lp: float) -> Any:
        return _CachedRateLogArrays(
            log_sub_rate=np.full(length, log_r, dtype=np.float64),
            log_del_rate=np.full(length, log_r, dtype=np.float64),
            log_ins_rate=np.full(length + 1, log_r, dtype=np.float64),
            sub_log_probs=np.full((length, 20), sub_lp, dtype=np.float64),
            ins_log_probs=np.full((length + 1, 20), ins_lp, dtype=np.float64),
        )

    rates_u = _const_rates(6, -1.0, -2.0, -3.0)  # "ACDEFG"
    rates_v = _const_rates(5, -1.0, -2.0, -3.0)  # "ACAFG"
    # Forward: del "DE" (2 * -1.0) + ins "A" (-1.0 + -3.0) = -6.0.
    assert _directional_log_rate(edits_adj, rates_u) == pytest.approx(-6.0)
    # Reverse: del "A" (-1.0) + ins "DE" (2 * (-1.0 + -3.0)) = -9.0.
    assert _directional_log_rate(_reverse_edits(edits_adj), rates_v) == pytest.approx(-9.0)
    ctmc_d = _ctmc_distance_matrix(
        ["ACDE--FG", "AC---AFG"],
        ["ACDEFG", "ACAFG"],
        [rates_u, rates_v],
        is_aligned=True,
    )
    assert ctmc_d[0, 1] == pytest.approx(0.5 * 15.0 / 5.5)
    assert ctmc_d[1, 0] == pytest.approx(ctmc_d[0, 1])
    assert ctmc_d[0, 0] == 0.0

    # Verify aligned Hamming/JC skips both-gap columns and penalizes single-sided gaps.
    jc_aligned = _hamming_jc_distance_matrix(
        ["ACDE--FG", "AC---AFG"],
        ["ACDEFG", "ACAFG"],
        is_aligned=True,
    )
    # Non-both-gap columns: 0(A=A),1(C=C),2(D/-),3(E/-),5(-/A),6(F=F),7(G=G) -> 4/7 matches.
    assert jc_aligned[0, 1] == pytest.approx(-math.log(4.0 / 7.0))

    # 3. Aligned-with-indels and unequal-length unaligned families via evaluate_tree_recovery.
    fam_aligned_indel = {
        "family_id": "fam_aln_indel",
        "newick": "((a:0.1,b:0.1):0.2,(c:0.1,d:0.1):0.2);",
        "leaf_sequences": {
            "a": "ACDE--FGHI",
            "b": "AC---AFGHI",
            "c": "AC--EFGHIK",
            "d": "AC----GHLK",
        },
    }
    fam_unaligned = {
        "family_id": "fam_unaligned",
        "newick": "((a:0.1,b:0.1):0.2,(c:0.1,d:0.1):0.2);",
        "leaf_sequences": {
            "a": "ACDEFGHIKL",
            "b": "ACDEFGHIKLMM",
            "c": "MCDEFWYIK",
            "d": "MCDEFWYIKLMN",
        },
    }
    rep_indels = evaluate_tree_recovery(
        model,
        tokenizer,
        [fam_aligned_indel, fam_unaligned],
        methods=("ctmc_divergence", "hamming_jc"),
        batch_size=2,
        device=torch.device("cpu"),
    )
    assert rep_indels["n_families_scored"] == 2
    for method in ("ctmc_divergence", "hamming_jc"):
        assert rep_indels["methods"][method]["n_families"] == 2
        assert math.isfinite(rep_indels["methods"][method]["normalized_rf"])

    # 4. Partial-overlap leaves + non-canonical 'X' skips only ctmc_divergence.
    fam_partial_x = {
        "family_id": "fam_x",
        "newick": "(((a:0.1,b:0.2):0.3,(c:0.15,d:0.25):0.35):0.4,(e:0.5,f:0.6):0.2);",
        "leaf_sequences": {
            "a": "ACDEFXHIKL",
            "b": "ACDEFGHIKA",
            "c": "MCDEFWYIKL",
            "e": "MCDEFWYIKA",
        },
    }
    rep_x = evaluate_tree_recovery(
        model,
        tokenizer,
        [fam_partial_x],
        methods=(
            "ctmc_divergence",
            "embedding_evo_cosine",
            "embedding_mlm_cosine",
            "hamming_jc",
        ),
        device=torch.device("cpu"),
    )
    assert rep_x["n_families_scored"] == 1
    assert rep_x["methods"]["ctmc_divergence"]["n_families"] == 0
    assert rep_x["methods"]["ctmc_divergence"]["n_skipped_non_canonical"] == 1
    assert rep_x["methods"]["ctmc_divergence"]["normalized_rf"] is None
    for method in ("embedding_evo_cosine", "embedding_mlm_cosine", "hamming_jc"):
        assert rep_x["methods"][method]["n_families"] == 1
        assert rep_x["methods"][method]["n_skipped_non_canonical"] == 0
        assert math.isfinite(rep_x["methods"][method]["normalized_rf"])


def test_branch_edge_cases_ties_multi_mut_all_skipped_and_loaders(tmp_path: Path) -> None:
    tokenizer = get_tokenizer()

    # 1. JSON manifests (list and {"transitions": [...]}), negative/NaN lengths, missing Parquet.
    list_json = tmp_path / "list.json"
    list_json.write_text(
        json.dumps([{"parent_seq": "ACDE", "child_seq": "ACDA", "branch_length": 0.1}]),
        encoding="utf-8",
    )
    assert len(load_branch_transitions(list_json)) == 1

    wrapped_json = tmp_path / "wrapped.json"
    wrapped_json.write_text(
        json.dumps(
            {
                "transitions": [
                    {
                        "parent_seq": "ACDE",
                        "child_seq": "ACDA",
                        "branch_length": 0.2,
                        "family_id": "f1",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded_wrapped = load_branch_transitions(wrapped_json)
    assert len(loaded_wrapped) == 1
    assert loaded_wrapped[0].family_id == "f1"

    for bad_len in (-0.1, "nan"):
        bad_json = tmp_path / f"bad_{bad_len}.json"
        bad_json.write_text(
            json.dumps([{"parent_seq": "ACDE", "child_seq": "ACDA", "branch_length": bad_len}]),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="branch_length"):
            load_branch_transitions(bad_json)

    bad_pq = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"parent_seq": ["ACDE"], "child_seq": ["ACDA"]}), bad_pq)
    with pytest.raises(ValueError, match="missing required columns"):
        load_branch_transitions(bad_pq)

    # 2. All-skipped evaluate_branch_substitutions -> None metrics (no NaN).
    dummy_stub = _OracleBranchModel(targets={})
    all_skipped = evaluate_branch_substitutions(
        dummy_stub,  # type: ignore[arg-type]
        tokenizer,
        [BranchTransition("id1", "ACDE", "ACDE", 0.1, "f1")],
        scoring="ctmc",
        device=torch.device("cpu"),
    )
    assert all_skipped["n_scored"] == 0
    assert all_skipped["n_skipped_indel_or_identical"] == 1
    for key in (
        "site_mutation_auroc",
        "next_sub_auroc",
        "next_sub_mrr",
        "top_10_recall",
        "top_50_recall",
        "aa_given_site_top1_acc",
        "aa_given_site_nll",
        "expected_vs_observed_rate_ratio",
    ):
        assert all_skipped[key] is None

    # 3. Tie-handling in next_sub_mrr: all 19*L candidates share identical score.
    seq = "ACDE"  # L=4, 19*L=76 candidates -> 1 observed, 75 tied negatives -> rank = 1 + 0 + 37.5.
    mut_one = "ACDA"
    tie_stub = _OracleBranchModel(targets={}, target_sub_rate=1.0, bg_sub_rate=1.0)
    tie_report = evaluate_branch_substitutions(
        tie_stub,  # type: ignore[arg-type]
        tokenizer,
        [BranchTransition("tie", seq, mut_one, 0.1, "f1")],
        scoring="ctmc",
        device=torch.device("cpu"),
    )
    assert tie_report["next_sub_mrr"] == pytest.approx(1.0 / (1.0 + 0.5 * 75))
    assert tie_report["site_mutation_auroc"] == pytest.approx(0.5)
    assert tie_report["next_sub_auroc"] == pytest.approx(0.5)

    # 4. Multi-mutation branch (n_obs = 2) with exact rate ratio divided by n_obs.
    class _TwoMutStub(_OracleBranchModel):
        def __call__(
            self,
            *,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            evo_time: torch.Tensor | None = None,
            return_evo_rates: bool = False,
            **_: Any,
        ) -> dict[str, Any]:
            out = super().__call__(
                input_ids=input_ids,
                attention_mask=attention_mask,
                evo_time=evo_time,
                return_evo_rates=return_evo_rates,
            )
            rates = out["evo_rates"]
            # Boost site 0 -> 'W' alongside _targets entry (site 3 -> 'A').
            wt_idx = EVO_AA_TO_INDEX["A"]
            mut_idx = EVO_AA_TO_INDEX["W"]
            rates.sub_rate[0, 1] = self._target_sub_rate
            probs = torch.full((20,), 1e-3 / 18.0, dtype=torch.float32)
            probs[wt_idx] = 0.0
            probs[mut_idx] = 1.0 - 1e-3
            rates.sub_log_probs[0, 1] = torch.where(
                probs > 0, torch.log(probs), torch.full_like(probs, float("-inf"))
            )
            return out

    two_mut_stub = _TwoMutStub(targets={seq: (3, "A")}, target_sub_rate=4.0, bg_sub_rate=0.5)
    multi_report = evaluate_branch_substitutions(
        two_mut_stub,  # type: ignore[arg-type]
        tokenizer,
        [BranchTransition("multi", seq, "WCDA", 0.5, "f1")],
        scoring="ctmc",
        device=torch.device("cpu"),
    )
    assert multi_report["n_scored"] == 1
    assert multi_report["site_mutation_auroc"] == pytest.approx(1.0)
    assert multi_report["next_sub_auroc"] == pytest.approx(1.0)
    assert multi_report["next_sub_mrr"] == pytest.approx(1.0)
    assert multi_report["top_10_recall"] == pytest.approx(1.0)
    assert multi_report["top_50_recall"] == pytest.approx(1.0)
    assert multi_report["aa_given_site_top1_acc"] == pytest.approx(1.0)
    # t=0.5, sum(sub_rate) = 2*4.0 + 2*0.5 = 9.0, n_obs = 2 -> 0.5 * 9.0 / 2 = 2.25.
    assert multi_report["expected_vs_observed_rate_ratio"] == pytest.approx(2.25)
