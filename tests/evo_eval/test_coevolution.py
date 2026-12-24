"""Tests for simulated-MSA coevolution and contact recovery (`tools/evo_eval/coevolution.py`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from tools.evo_eval.coevolution import (
    compute_mfdca_apc,
    compute_mi_apc,
    compute_sequence_weights,
    evaluate_msa_coevolution,
    load_contact_truth,
    score_contact_recovery,
)
from tools.evo_eval.coevolution import main as coevolution_main
from tools.evo_eval.trees import evaluate_peint_trees

from oplm.model.evo_modules import EVO_AA_ORDER


def _encode_seqs(seqs: list[str]) -> np.ndarray:
    aa_to_idx = {aa: i for i, aa in enumerate(EVO_AA_ORDER)}
    return np.array([[aa_to_idx.get(ch, 20) for ch in s] for s in seqs], dtype=np.int8)


def _make_coupled_msa(
    *,
    length: int = 30,
    n_seqs: int = 600,
    seed: int = 7,
) -> tuple[list[str], np.ndarray]:
    """Generate a synthetic MSA with direct pairs and a Markov chain 10-20-28."""
    rng = np.random.default_rng(seed)
    msa = rng.integers(0, 20, size=(n_seqs, length), dtype=np.int64)

    direct_pairs = [(2, 27), (5, 29), (1, 24), (3, 25)]
    for i, j in direct_pairs:
        a = rng.integers(0, 4, size=n_seqs)
        mutate = rng.random(n_seqs) > 0.92
        b = np.where(mutate, (a + rng.integers(1, 4, size=n_seqs)) % 4, a)
        msa[:, i] = a
        msa[:, j] = b

    # Markov chain 10 -> 20 -> 28: (10, 20) and (20, 28) are direct; (10, 28) is transitive.
    s10 = rng.integers(0, 4, size=n_seqs)
    mut20 = rng.random(n_seqs) > 0.88
    s20 = np.where(mut20, (s10 + rng.integers(1, 4, size=n_seqs)) % 4, s10)
    mut28 = rng.random(n_seqs) > 0.88
    s28 = np.where(mut28, (s20 + rng.integers(1, 4, size=n_seqs)) % 4, s20)
    msa[:, 10] = s10
    msa[:, 20] = s20
    msa[:, 28] = s28

    contact_map = np.zeros((length, length), dtype=np.float32)
    for i, j in [*direct_pairs, (10, 20), (20, 28)]:
        contact_map[i, j] = 1.0
        contact_map[j, i] = 1.0

    seqs = ["".join(EVO_AA_ORDER[idx] for idx in row) for row in msa]
    return seqs, contact_map


def test_sequence_weights_reweights_duplicate_clusters() -> None:
    cluster_seq = "ACDEFGHIKLMNPQRSTVWY"
    distinct_seq = "WWWWWWWWWWWWWWWWWWWW"
    msa_int = _encode_seqs([cluster_seq] * 10 + [distinct_seq])

    weights, meff = compute_sequence_weights(msa_int, theta=0.8)
    assert weights.shape == (11,)
    assert meff == pytest.approx(2.0)
    assert np.allclose(weights[:10], 0.1)
    assert weights[10] == pytest.approx(1.0)


def test_mi_apc_and_mfdca_recover_direct_couplings_and_suppress_transitive() -> None:
    seqs, contact_map = _make_coupled_msa(length=30, n_seqs=600, seed=7)

    mi_scores, mi_meff = compute_mi_apc(seqs, theta=0.8, pseudocount=1.0)
    dca_scores, dca_meff = compute_mfdca_apc(
        seqs,
        theta=0.8,
        pseudocount_ratio=0.5,
        device=torch.device("cpu"),
    )

    assert mi_scores.shape == (30, 30)
    assert dca_scores.shape == (30, 30)
    assert np.allclose(mi_scores, mi_scores.T)
    assert np.allclose(dca_scores, dca_scores.T)
    assert mi_meff == pytest.approx(dca_meff)

    mi_rec = score_contact_recovery(mi_scores, contact_map=contact_map, min_seq_sep=6)
    dca_rec = score_contact_recovery(dca_scores, contact_map=contact_map, min_seq_sep=6)
    assert mi_rec["p_at_L_5"] == pytest.approx(1.0)
    assert dca_rec["p_at_L_5"] == pytest.approx(1.0)

    # mfDCA must rank direct edges (10, 20) and (20, 28) strictly above transitive (10, 28).
    assert dca_scores[10, 20] > dca_scores[10, 28]
    assert dca_scores[20, 28] > dca_scores[10, 28]


def test_degenerate_msas_and_dca_max_len_guard() -> None:
    # Single-sequence MSA.
    res_single = evaluate_msa_coevolution(["ACDEFGHIKLMNPQRSTVWY"], min_seq_sep=6)
    assert res_single["dca_skipped_long"] is False
    for val in res_single.values():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            assert math.isfinite(val)

    # All-gap column MSA.
    all_gap_msa = ["ACDE---G--LMNPQRSTVW"] * 10
    res_gap = evaluate_msa_coevolution(all_gap_msa, min_seq_sep=6)
    assert res_gap["dca_skipped_long"] is False
    for val in res_gap.values():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            assert math.isfinite(val)

    # Length > dca_max_len skips DCA cleanly while still computing MI+APC.
    long_msa = ["ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWA", "GCDEFGHIKLMNPQRSTVWY"]
    res_capped = evaluate_msa_coevolution(
        long_msa,
        real_msa=long_msa,
        min_seq_sep=6,
        dca_max_len=12,
    )
    assert res_capped["dca_skipped_long"] is True
    assert res_capped["dca_p_at_L"] is None
    assert res_capped["dca_vs_real_spearman"] is None
    assert math.isfinite(res_capped["neff_sim"])
    assert math.isfinite(res_capped["neff_real"])


def test_load_contact_truth_and_nan_masking(tmp_path: Path) -> None:
    length = 10
    cmap = np.zeros((length, length), dtype=np.float32)
    cmap[1, 9] = 1.0
    cmap[9, 1] = 1.0

    npy_path = tmp_path / "contacts.npy"
    np.save(npy_path, cmap)
    loaded_cmap, loaded_valid = load_contact_truth(npy_path, expected_seq="A" * length)
    assert np.array_equal(loaded_cmap, cmap)
    assert loaded_valid.shape == (length,) and bool(loaded_valid.all())

    npz_cmap_path = tmp_path / "cmap.npz"
    np.savez(npz_cmap_path, contact_map=cmap)
    c2, v2 = load_contact_truth(npz_cmap_path, expected_seq="A" * length)
    assert np.array_equal(c2, cmap) and bool(v2.all())

    dist_map = np.full((length, length), 20.0, dtype=np.float32)
    dist_map[1, 9] = 6.5
    dist_map[9, 1] = 6.5
    dist_map[0, :] = np.nan
    dist_map[:, 0] = np.nan
    dist_map[2, 9] = np.nan
    dist_map[9, 2] = np.nan
    dist_map[3, 9] = np.inf
    dist_map[9, 3] = np.inf
    npz_dist_path = tmp_path / "dist.npz"
    np.savez(npz_dist_path, dist_map=dist_map)
    c3, v3 = load_contact_truth(
        npz_dist_path,
        expected_seq="A" * length,
        contact_threshold=8.0,
    )
    assert c3[1, 9] == pytest.approx(1.0)
    assert c3[2, 8] == pytest.approx(0.0)
    assert np.isnan(c3[0, 1])
    assert np.isnan(c3[2, 9])
    assert np.isnan(c3[3, 9])
    assert not bool(v3[0])
    assert bool(v3[1:].all())

    # High-scoring pairs involving invalid residue 0 or partial NaN/Inf entries must be dropped.
    # With l_valid = 9, k = max(1, 9 // 5) = 1, so unmasked scoring would give 0.0.
    scores = np.zeros((length, length), dtype=np.float64)
    scores[0, 9] = 1e6
    scores[9, 0] = 1e6
    scores[2, 9] = 1e5
    scores[9, 2] = 1e5
    scores[3, 9] = 1e5
    scores[9, 3] = 1e5
    scores[1, 9] = 5.0
    scores[9, 1] = 5.0
    rec_masked = score_contact_recovery(scores, contact_map=c3, valid_mask=v3, min_seq_sep=6)
    assert rec_masked["p_at_L_5"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="length"):
        load_contact_truth(npy_path, expected_seq="A" * (length + 1))

    # Minimal PDB with SEQRES (length 4) where residue 1 is unmodeled (NaN row).
    pdb_lines = [
        "SEQRES   1 A    4  ALA ALA ALA ALA",
        "ATOM      1  N   ALA A   2       0.000   0.000   0.000  1.00 20.00           N",
        "ATOM      2  CA  ALA A   2       1.458   0.000   0.000  1.00 20.00           C",
        "ATOM      3  C   ALA A   2       2.009   1.420   0.000  1.00 20.00           C",
        "ATOM      4  N   ALA A   3      20.000   0.000   0.000  1.00 20.00           N",
        "ATOM      5  CA  ALA A   3      21.458   0.000   0.000  1.00 20.00           C",
        "ATOM      6  C   ALA A   3      22.009   1.420   0.000  1.00 20.00           C",
        "ATOM      7  N   ALA A   4       2.500   0.000   0.000  1.00 20.00           N",
        "ATOM      8  CA  ALA A   4       3.958   0.000   0.000  1.00 20.00           C",
        "ATOM      9  C   ALA A   4       4.509   1.420   0.000  1.00 20.00           C",
        "END",
    ]
    pdb_path = tmp_path / "mini.pdb"
    pdb_path.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")
    c_pdb, v_pdb = load_contact_truth(pdb_path, expected_seq="AAAA", contact_threshold=8.0)
    assert c_pdb.shape == (4, 4)
    assert not bool(v_pdb[0])
    assert bool(v_pdb[1:].all())
    assert c_pdb[1, 3] == pytest.approx(1.0)
    assert c_pdb[1, 2] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="length"):
        load_contact_truth(pdb_path, expected_seq="AAA")


def test_trees_opt_in_coevolution_and_cli(tmp_path: Path) -> None:
    seqs_raw, contact_map = _make_coupled_msa(length=30, n_seqs=80, seed=11)
    # Keep non-coupled background positions anchored to root_seq (10% sub rate) so
    # sequence-alignment projection onto root_seq introduces no spurious indels.
    rng = np.random.default_rng(19)
    coupled_cols = {1, 2, 3, 5, 10, 20, 24, 25, 27, 28, 29}
    root_chars = list(seqs_raw[0])
    seqs: list[str] = [seqs_raw[0]]
    for raw in seqs_raw[1:]:
        row = list(root_chars)
        for col in range(30):
            if col in coupled_cols:
                row[col] = raw[col]
            elif rng.random() < 0.1:
                row[col] = EVO_AA_ORDER[int(rng.integers(0, 20))]
        seqs.append("".join(row))
    root_seq = seqs[0]
    struct_dir = tmp_path / "structs"
    struct_dir.mkdir()
    np.savez(struct_dir / "fam_a.npz", contact_map=contact_map)
    np.savez(struct_dir / "fam_mismatch.npz", contact_map=np.zeros((10, 10), dtype=np.float32))

    leaf_names = [f"L{i}" for i in range(len(seqs))]
    newick = "(" + ",".join(f"{name}:0.1" for name in leaf_names) + ");"
    families = [
        {
            "family_id": "fam_a",
            "root_seq": root_seq,
            "newick": newick,
            "real_msa": seqs,
        },
        {
            "family_id": "fam_mismatch",
            "root_seq": root_seq,
            "newick": newick,
            "real_msa": seqs,
        },
    ]
    call_idx = 0

    def _replay_evolve(_seq: str, _t: float) -> str:
        nonlocal call_idx
        out = seqs[call_idx % len(seqs)]
        call_idx += 1
        return out

    # Default compute_coevolution=False leaves output schema unchanged.
    report_off = evaluate_peint_trees(families, _replay_evolve)
    assert "coevolution" not in report_off["families"][0]
    assert "coevolution" not in report_off["overall"]

    # Opt-in compute_coevolution=True populates per-family and slice summaries.
    call_idx = 0
    report_on = evaluate_peint_trees(
        families,
        _replay_evolve,
        compute_coevolution=True,
        structures_dir=struct_dir,
        min_seq_sep=6,
        device=torch.device("cpu"),
    )
    fam_coev = report_on["families"][0]["coevolution"]
    assert fam_coev["dca_skipped_long"] is False
    assert fam_coev["dca_vs_real_spearman"] == pytest.approx(1.0)
    assert fam_coev["dca_p_at_L_5"] == pytest.approx(fam_coev["real_dca_p_at_L_5"])
    mismatch_coev = report_on["families"][1]["coevolution"]
    assert mismatch_coev["contact_truth_mismatch"] is True
    assert mismatch_coev["dca_p_at_L_5"] is None
    assert report_on["overall"]["coevolution"]["n_contact_truth_mismatch"] == 1
    assert report_on["overall"]["coevolution"]["mean_dca_vs_real_spearman"] == pytest.approx(1.0)
    assert report_on["overall"]["coevolution"]["mean_dca_p_at_L_5"] == pytest.approx(
        fam_coev["dca_p_at_L_5"]
    )
    assert report_on["novel_pfam_ood"]["coevolution"]["n_families"] == 0

    # Standalone CLI writes finite coevolution_summary.json.
    sim_dir = tmp_path / "sim"
    real_dir = tmp_path / "real"
    out_dir = tmp_path / "out"
    sim_dir.mkdir()
    real_dir.mkdir()
    fasta_text = "".join(f">s{i}\n{seq}\n" for i, seq in enumerate(seqs))
    (sim_dir / "fam_a.fasta").write_text(fasta_text, encoding="utf-8")
    (real_dir / "fam_a.a3m").write_text(fasta_text, encoding="utf-8")

    rc = coevolution_main(
        [
            "--sim-dir",
            str(sim_dir),
            "--real-dir",
            str(real_dir),
            "--structures-dir",
            str(struct_dir),
            "--out-dir",
            str(out_dir),
            "--min-seq-sep",
            "6",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    summary_path = out_dir / "coevolution_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["overall"]["n_families"] == 1
    assert math.isfinite(summary["overall"]["mean_mi_vs_real_spearman"])
    assert math.isfinite(summary["overall"]["mean_dca_p_at_L_5"])


def test_on_demand_contact_loading_skips_unrelated_and_uses_sorted_stem(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tools.evo_eval.coevolution as coev_mod

    # Partial NaN/Inf in a binary contact map .npy also stays NaN rather than 0.0.
    bin_cmap = np.zeros((10, 10), dtype=np.float32)
    bin_cmap[1, 9] = 1.0
    bin_cmap[9, 1] = 1.0
    bin_cmap[2, 9] = np.nan
    bin_cmap[9, 2] = np.nan
    bin_cmap[3, 9] = -np.inf
    bin_cmap[9, 3] = -np.inf
    bin_path = tmp_path / "binary_partial.npy"
    np.save(bin_path, bin_cmap)
    loaded_bin, loaded_bin_valid = load_contact_truth(bin_path, expected_seq="A" * 10)
    assert loaded_bin[1, 9] == pytest.approx(1.0)
    assert np.isnan(loaded_bin[2, 9])
    assert np.isnan(loaded_bin[3, 9])
    assert bool(loaded_bin_valid.all())

    # On-demand loading never parses unrelated PDBs and prefers first sorted file per stem.
    struct_dir = tmp_path / "structs"
    struct_dir.mkdir()
    (struct_dir / "unrelated.pdb").write_text("NOT A VALID PDB", encoding="utf-8")
    (struct_dir / "fam_dup.pdb").write_text("NOT A VALID PDB", encoding="utf-8")
    fam_cmap = np.zeros((10, 10), dtype=np.float32)
    fam_cmap[1, 9] = 1.0
    fam_cmap[9, 1] = 1.0
    np.save(struct_dir / "fam_dup.npy", fam_cmap)

    sim_dir = tmp_path / "sim"
    sim_dir.mkdir()
    seq = "ACDEFGHIKL"
    (sim_dir / "fam_dup.fasta").write_text(f">s0\n{seq}\n>s1\n{seq}\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    called_dirs: list[Path] = []
    real_load_structures = coev_mod.load_structures

    def _spy_load_structures(
        directory: str | Path, max_structures: int | None = None
    ) -> list[object]:
        called_dirs.append(Path(directory))
        return real_load_structures(directory, max_structures=max_structures)

    monkeypatch.setattr(coev_mod, "load_structures", _spy_load_structures)
    rc = coev_mod.main(
        [
            "--sim-dir",
            str(sim_dir),
            "--structures-dir",
            str(struct_dir),
            "--out-dir",
            str(out_dir),
            "--min-seq-sep",
            "6",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    # fam_dup.npy sorts before fam_dup.pdb, so load_structures must never be called at all.
    assert called_dirs == []
    summary = json.loads((out_dir / "coevolution_summary.json").read_text(encoding="utf-8"))
    assert summary["overall"]["n_families"] == 1
    assert summary["overall"]["n_contact_truth_mismatch"] == 0
