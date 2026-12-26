"""fold(): ranking, result layout, mmCIF round trip through gemmi; chain-argument parsing."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest
import torch

from oplm.fold import ChainSpec, OplmForFolding, featurize
from oplm.fold.predict import (
    FoldResult,
    fold,
    parse_chain_arg,
    prefer_expandable_segments,
    rank_samples,
    write_mmcif,
)
from tests.fold.helpers import tiny_fold_config, tiny_lm

if TYPE_CHECKING:
    from pathlib import Path

gemmi = pytest.importorskip("gemmi")


def _model() -> OplmForFolding:
    torch.manual_seed(0)
    cfg = tiny_fold_config(
        plddt_bins=10,
        pae_bins=8,
        pde_bins=8,
        confidence_dist_bins=5,
        distogram_bins=8,
        inference_num_steps=2,
        inference_num_loops=1,
        lm_hidden_size=32,
        lm_num_hidden_states=3,
    )
    model = OplmForFolding(cfg).eval()
    model.attach_lm(tiny_lm())
    return model


def test_parse_chain_arg() -> None:
    assert parse_chain_arg("MKV", "A") == ChainSpec("MKV", "A")
    assert parse_chain_arg("B:GG", "A") == ChainSpec("GG", "B")
    assert parse_chain_arg("B:GG*3", "A") == ChainSpec("GG", "B", copies=3)
    with pytest.raises(ValueError, match="copies"):
        parse_chain_arg("GG*0", "A")


def test_rank_samples_uses_clash_penalized_composite_and_ptm() -> None:
    model = _model()
    f = featurize([ChainSpec("MKV", "A"), ChainSpec("GG", "B")])
    with torch.no_grad():
        out = model(f, num_samples=3, generator=torch.Generator().manual_seed(0))
    out.confidence.iptm = torch.tensor([0.1, 0.9, 0.5])
    out.confidence.ptm = torch.tensor([0.9, 0.1, 0.5])
    out.confidence.has_clash = torch.tensor([False, False, False])
    # Complex: 0.8*iptm + 0.2*ptm -> [0.26, 0.74, 0.50]
    assert rank_samples(out, num_chains=2).tolist() == [1, 2, 0]
    # Monomer: ptm -> [0.9, 0.1, 0.5]
    assert rank_samples(out, num_chains=1).tolist() == [0, 2, 1]
    # Clash penalty (-100) pushes sample 1 behind all clash-free samples.
    out.confidence.has_clash = torch.tensor([False, True, False])
    assert rank_samples(out, num_chains=2).tolist() == [2, 0, 1]
    # Monomer clash penalty pushes sample 0 behind clash-free samples.
    out.confidence.has_clash = torch.tensor([True, False, False])
    assert rank_samples(out, num_chains=1).tolist() == [2, 1, 0]


def test_fold_ranks_using_total_chain_count_not_protein_chain_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model()
    seen: list[int] = []
    from oplm.fold import predict as predict_mod

    real_scores = predict_mod._ranking_scores

    def spy_scores(conf: object, num_chains: int) -> torch.Tensor:
        seen.append(num_chains)
        return real_scores(conf, num_chains)  # type: ignore[arg-type]

    monkeypatch.setattr(predict_mod, "_ranking_scores", spy_scores)
    real_featurize = featurize

    def fake_featurize(*args: object, **kwargs: object) -> object:
        feat = real_featurize(*args, **kwargs)  # type: ignore[arg-type]
        # Simulate 1 protein chain + 1 non-protein chain (len(chain_ids)=2, num_chains=1).
        feat.lm_input_ids = feat.lm_input_ids[:1]
        feat.lm_attention_mask = feat.lm_attention_mask[:1]
        feat.lm_rows = torch.zeros_like(feat.lm_rows)
        feat.lm_positions = torch.where(feat.asym_id == 0, feat.lm_positions, 0)
        assert feat.num_chains == 1 and len(feat.chain_ids) == 2
        return feat

    monkeypatch.setattr(predict_mod, "featurize", fake_featurize)
    fold(model, [ChainSpec("MKV", "A"), ChainSpec("GG", "B")], num_samples=2, seed=0)
    assert seen == [2]


def test_fold_result_layout_and_determinism() -> None:
    model = _model()
    chains = [ChainSpec("MKV", "A"), ChainSpec("GG", "B", copies=2)]
    a = fold(model, chains, num_samples=2, seed=1)
    b = fold(model, chains, num_samples=2, seed=1)
    assert isinstance(a, FoldResult) and a.chain_ids == ["A", "B", "B_2"]
    assert a.coords.shape == (24 + 2 * 8, 3)  # MKV: 8+9+7 atoms; each GG copy: 2 x 4
    assert a.plddt_per_atom.shape == (40,) and a.plddt.shape == (7,)
    assert a.atom_names[:5] == ["N", "CA", "C", "O", "CB"]
    assert a.residue_names[:3] == ["MET", "LYS", "VAL"]
    assert a.atom_chain_index.tolist() == [0] * 24 + [1] * 8 + [2] * 8
    assert 0.0 <= a.ptm <= 1.0 and 0.0 <= a.iptm <= 1.0 and a.pae.shape == (7, 7)
    assert a.best_sample in (0, 1) and a.output.coords.shape[0] == 2
    assert isinstance(a.has_clash, bool)
    assert isinstance(a.complex_iplddt, float)
    assert isinstance(a.ranking_score, float)
    expected_score = 0.8 * a.iptm + 0.2 * a.ptm - (100.0 if a.has_clash else 0.0)
    assert a.ranking_score == pytest.approx(expected_score)
    assert a.output.distogram_logits is None and a.output.pair is None
    assert a.output.confidence.pae_logits is None and a.output.confidence.pde_logits is None
    torch.testing.assert_close(a.coords, b.coords)


def test_write_mmcif_round_trips_through_gemmi(tmp_path: Path) -> None:
    model = _model()
    result = fold(model, [ChainSpec("MKV", "A"), ChainSpec("GG", "B")], seed=0)
    path = write_mmcif(result, tmp_path / "pred.cif", name="unit")
    st = gemmi.read_structure(str(path))
    assert st.name.lower() == "unit" and len(st) == 1
    chains = {ch.name: ch for ch in st[0]}
    assert set(chains) == {"A", "B"}
    assert [r.name for r in chains["A"]] == ["MET", "LYS", "VAL"] and len(chains["B"]) == 2
    atoms = [a for ch in st[0] for r in ch for a in r]
    assert len(atoms) == 24 + 8
    assert all(0.0 <= a.b_iso <= 100.0 for a in atoms)
    assert atoms[0].name == "N" and atoms[0].element.name == "N"
    assert chains["A"][0].seqid.num == 1 and chains["B"][1].seqid.num == 2
    assert atoms[0].b_iso == pytest.approx(100 * float(result.plddt_per_atom[0]), abs=1e-3)


def test_fold_unpads_padded_tokens() -> None:
    model = _model()
    result = fold(model, [ChainSpec("MKV", "A"), ChainSpec("GG", "B")], pad_to_multiple=8, seed=0)
    assert result.features.num_tokens == 8
    assert result.coords.shape == (32, 3) and result.plddt_per_atom.shape == (32,)
    assert result.plddt.shape == (5,) and result.pae.shape == (5, 5)
    assert result.residue_names == ["MET", "LYS", "VAL", "GLY", "GLY"]


def test_fold_rejects_duplicate_chain_ids() -> None:
    with pytest.raises(ValueError, match="duplicate chain id"):
        fold(_model(), [ChainSpec("MKV", "B"), ChainSpec("GG", "B")])


def test_fold_requires_eval_mode() -> None:
    with pytest.raises(ValueError, match="eval-mode"):
        fold(_model().train(), [ChainSpec("MKV", "A")])


def test_prefer_expandable_segments_defaults_but_never_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    prefer_expandable_segments()
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    prefer_expandable_segments()
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128"


def test_fold_no_lm_and_no_confidence() -> None:
    torch.manual_seed(0)
    cfg = tiny_fold_config(
        use_lm=False,
        confidence_enabled=False,
        distogram_bins=8,
        inference_num_steps=2,
        inference_num_loops=1,
    )
    model = OplmForFolding(cfg).eval()
    result = fold(model, [ChainSpec("MKV", "A"), ChainSpec("GG", "B")], num_samples=2, seed=0)
    assert result.best_sample == 0
    assert result.ptm == 0.0 and result.iptm == 0.0
    assert result.has_clash is False and result.complex_iplddt == 0.0
    assert result.ranking_score == 0.0
    assert torch.equal(result.plddt, torch.zeros(5))
    assert torch.equal(result.plddt_per_atom, torch.zeros(32))
    assert torch.equal(result.pae, torch.zeros(5, 5))
    assert result.output.confidence is None
    assert torch.isfinite(result.coords).all()


def test_cli_load_folder_no_lm_does_not_require_lm_flag(tmp_path: Path) -> None:
    from oplm.fold.cli import _load_folder

    cfg = tiny_fold_config(
        use_lm=False,
        confidence_enabled=False,
        distogram_bins=8,
        inference_num_steps=2,
        inference_num_loops=1,
    )
    OplmForFolding(cfg).save_pretrained(tmp_path)
    folder, dev = _load_folder(tmp_path, lm=None, device="cpu")
    assert folder.lm is None and not folder.config.use_lm and dev == torch.device("cpu")


def test_fold_populates_all_atom_metadata_defaults() -> None:
    model = _model()
    result = fold(model, [ChainSpec("MK", "A")], seed=0)
    assert len(result.atom_residue_names) == result.coords.shape[0]
    assert result.atom_residue_names[:8] == ["MET"] * 8
    assert result.atom_is_hetatm == [False] * result.coords.shape[0]
    assert result.chain_mol_types == [0]
    assert result.explicit_bonds == []


def test_fold_complex_padding_matches_unpadded_atom_count(tmp_path: Path) -> None:
    from oplm.fold.data.inference_featurize import ComplexSpec, PolymerSpec
    from oplm.fold.predict import fold_complex

    model = _model()
    spec = ComplexSpec(
        polymers=(
            PolymerSpec(chain_id="A", mol_type="protein", sequence="MKV"),
            PolymerSpec(chain_id="B", mol_type="dna", sequence="AC"),
        )
    )
    result = fold_complex(model, spec, pad_to_multiple=8, seed=0)
    assert result.features.num_tokens == 8
    assert result.plddt.shape == (5,)
    assert result.pae.shape == (5, 5)
    assert result.residue_names == ["MET", "LYS", "VAL", "DA", "DC"]
    assert result.chain_mol_types == [0, 1]
    out_cif = write_mmcif(result, tmp_path / "prot_dna.cif")
    st = gemmi.read_structure(str(out_cif))
    assert {ch.name for ch in st[0]} == {"A", "B"}
    assert [r.name for r in st[0][1]] == ["DA", "DC"]
    assert "P" in {a.element.name for r in st[0][1] for a in r}
