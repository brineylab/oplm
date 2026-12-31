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
    assert [r.subchain for r in chains["A"]] == ["A", "A", "A"]
    assert [r.label_seq for r in chains["A"]] == [1, 2, 3]
    assert [r.subchain for r in chains["B"]] == ["B", "B"]
    assert [r.label_seq for r in chains["B"]] == [1, 2]
    assert [(e.name, list(e.subchains), list(e.full_sequence)) for e in st.entities] == [
        ("1", ["A"], ["MET", "LYS", "VAL"]),
        ("2", ["B"], ["GLY", "GLY"]),
    ]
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


def test_write_mmcif_all_atom_homo_oligomer_round_trips_through_mmcif_parser(
    tmp_path: Path,
) -> None:
    from tools.fold_data.ccd_index import build_ccd_index, load_ccd_index
    from tools.fold_data.mmcif_parser import ParsedAssembly, parse_mmcif_entry

    from oplm.fold.data.inference_featurize import (
        BondSpec,
        ComplexSpec,
        LigandSpec,
        ModificationSpec,
        PolymerSpec,
    )
    from oplm.fold.data.vocab import RES_TYPE_TO_CODE
    from oplm.fold.predict import fold_complex

    ccd_cif = """data_SEP
_chem_comp.id SEP
_chem_comp.type "L-PEPTIDE LINKING"
_chem_comp.one_letter_code S
_chem_comp.mon_nstd_parent_comp_id SER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
SEP N  N 0 N 0.0 0.0 0.0
SEP CA C 0 N 1.4 0.0 0.0
SEP C  C 0 N 2.1 1.3 0.0
SEP O  O 0 N 1.5 2.4 0.0
SEP CB C 0 N 2.0 -1.2 0.0
SEP OG O 0 N 3.4 -1.1 0.0
SEP P  P 0 N 4.2 -2.5 0.0
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
SEP N CA SING
SEP CA C SING
SEP C O DOUB
SEP CA CB SING
SEP CB OG SING
SEP OG P SING

data_LIG
_chem_comp.id LIG
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
LIG C1 C 0 N 0.0 0.0 0.0
LIG C2 C 0 N 1.5 0.0 0.0
LIG O1 O 0 N 2.2 1.2 0.0
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
LIG C1 C2 SING
LIG C2 O1 SING
"""
    ccd_path = tmp_path / "ccd.cif"
    ccd_path.write_text(ccd_cif)
    ccd_pq = tmp_path / "ccd.parquet"
    build_ccd_index(ccd_path, ccd_pq, workers=1)
    ccd_lookup = load_ccd_index(ccd_pq)

    model = _model()
    spec = ComplexSpec(
        polymers=(
            PolymerSpec(
                chain_id="A",
                mol_type="protein",
                sequence="MSKVG",
                copies=2,
                modifications=(ModificationSpec(position=1, ccd="SEP"),),
            ),
            PolymerSpec(chain_id="B", mol_type="dna", sequence="ACGT"),
        ),
        ligands=(LigandSpec(chain_id="L", ccd="LIG", copies=2),),
        bonds=(BondSpec(chain_a="A", res_a=2, atom_a="NZ", chain_b="L", res_b=0, atom_b="C1"),),
    )
    result = fold_complex(model, spec, ccd_path=ccd_path, seed=0)

    # Assign clash-free 3D coordinates from ref_pos, keeping A:LYS:NZ - L:LIG:C1 within bond cutoff.
    n_atoms = result.coords.shape[0]
    ref_pos = result.features.ref_pos[0, :n_atoms].clone()
    coords = torch.zeros_like(result.coords)
    for i in range(n_atoms):
        c_idx = int(result.atom_chain_index[i])
        r_idx = int(result.atom_residue_index[i])
        coords[i] = ref_pos[i] + torch.tensor([r_idx * 10.0, c_idx * 20.0, 0.0])
    # Position ligand L adjacent to A:LYS:NZ (1.5 Å bond) while keeping L_2 isolated.
    nz_idx = next(
        i
        for i in range(n_atoms)
        if result.chain_ids[int(result.atom_chain_index[i])] == "A"
        and int(result.atom_residue_index[i]) == 2
        and result.atom_names[i] == "NZ"
    )
    lig_l_indices = [
        i for i in range(n_atoms) if result.chain_ids[int(result.atom_chain_index[i])] == "L"
    ]
    l_c1_idx = next(i for i in lig_l_indices if result.atom_names[i] == "C1")
    shift_l = coords[nz_idx] + torch.tensor([0.0, 0.0, 1.5]) - coords[l_c1_idx]
    for i in lig_l_indices:
        coords[i] = coords[i] + shift_l
    result.coords.copy_(coords)

    cif_path = write_mmcif(result, tmp_path / "1abc.cif", name="1abc")

    # 1. Verify raw mmCIF tags and gemmi structure representation.
    doc = gemmi.cif.read_file(str(cif_path))
    block = doc.sole_block()
    label_asyms = {gemmi.cif.as_string(v) for v in block.find_values("_atom_site.label_asym_id")}
    assert label_asyms == {"A", "A_2", "B", "L", "L_2"}
    poly_seq_rows = [
        (gemmi.cif.as_string(r[0]), int(r[1]), gemmi.cif.as_string(r[2]))
        for r in block.find("_entity_poly_seq.", ["entity_id", "num", "mon_id"])
    ]
    assert poly_seq_rows == [
        ("1", 1, "MET"),
        ("1", 2, "SEP"),
        ("1", 3, "LYS"),
        ("1", 4, "VAL"),
        ("1", 5, "GLY"),
        ("2", 1, "DA"),
        ("2", 2, "DC"),
        ("2", 3, "DG"),
        ("2", 4, "DT"),
    ]

    st = gemmi.read_structure(str(cif_path))
    assert [
        (e.name, e.entity_type, list(e.subchains), list(e.full_sequence)) for e in st.entities
    ] == [
        ("1", gemmi.EntityType.Polymer, ["A", "A_2"], ["MET", "SEP", "LYS", "VAL", "GLY"]),
        ("2", gemmi.EntityType.Polymer, ["B"], ["DA", "DC", "DG", "DT"]),
        ("3", gemmi.EntityType.NonPolymer, ["L", "L_2"], []),
    ]
    by_chain = {ch.name: ch for ch in st[0]}
    assert [r.label_seq for r in by_chain["A"]] == [1, 2, 3, 4, 5]
    assert [r.label_seq for r in by_chain["A_2"]] == [1, 2, 3, 4, 5]
    assert [r.label_seq for r in by_chain["B"]] == [1, 2, 3, 4]
    assert [r.label_seq for r in by_chain["L"]] == [None]
    assert [r.label_seq for r in by_chain["L_2"]] == [None]

    # 2. Verify full round-trip through tools.fold_data.mmcif_parser.parse_mmcif_entry.
    block.set_pair("_exptl.method", gemmi.cif.quote("X-RAY DIFFRACTION"))
    block.set_pair("_refine.ls_d_res_high", "1.5")
    block.set_pair("_pdbx_database_status.recvd_initial_deposition_date", "2024-01-01")
    exp_cif = tmp_path / "1abc_exp.cif"
    doc.write_file(str(exp_cif))

    parsed = parse_mmcif_entry(exp_cif, ccd_lookup)
    assert isinstance(parsed, ParsedAssembly), f"unexpected filter reason: {parsed!r}"
    comp = parsed.complex
    assert [c.chain_id for c in comp.chains] == ["A", "A_2", "B", "L", "L_2"]
    assert comp.chains[0].protein_sequence == "MSKVG"
    assert comp.chains[1].protein_sequence == "MSKVG"
    assert [RES_TYPE_TO_CODE[int(rt)] for rt in comp.token_res_type[comp.chain_tokens(2)]] == [
        "DA",
        "DC",
        "DG",
        "DT",
    ]

    tok_a = comp.chain_tokens(0)
    tok_a2 = comp.chain_tokens(1)
    assert int(comp.token_entity_id[tok_a[0]]) == int(comp.token_entity_id[tok_a2[0]])
    assert int(comp.token_sym_id[tok_a[0]]) != int(comp.token_sym_id[tok_a2[0]])
    assert comp.num_atoms == n_atoms
    torch.testing.assert_close(torch.from_numpy(comp.atom_coords), result.coords, atol=1e-2, rtol=0)

    # Verify the explicit cross-chain covalent bond A:LYS:NZ <-> L:LIG:C1 survived round-trip.
    bond_pairs = {
        (int(s), int(d))
        for s, d in zip(comp.atom_bonds_src.tolist(), comp.atom_bonds_dst.tolist(), strict=True)
    }
    assert (nz_idx, l_c1_idx) in bond_pairs or (l_c1_idx, nz_idx) in bond_pairs


@pytest.mark.parametrize(
    ("device_type", "expected_atom_mult"),
    [("cpu", 32), ("cuda", 512)],
)
def test_fold_and_fold_complex_bucket_atoms_on_cuda_only(
    monkeypatch: pytest.MonkeyPatch,
    device_type: str,
    expected_atom_mult: int,
) -> None:
    from types import SimpleNamespace

    from oplm.fold import predict as predict_mod
    from oplm.fold.data.inference_featurize import ComplexSpec, PolymerSpec
    from oplm.fold.predict import fold_complex

    class _Stop(RuntimeError):
        pass

    seen_fold: list[int] = []
    seen_complex: list[int] = []

    def _spy_featurize(*args: object, **kwargs: object) -> object:
        seen_fold.append(int(kwargs["atom_pad_multiple"]))  # type: ignore[arg-type]
        raise _Stop

    def _spy_featurize_complex(*args: object, **kwargs: object) -> object:
        seen_complex.append(int(kwargs["atom_pad_multiple"]))  # type: ignore[arg-type]
        raise _Stop

    monkeypatch.setattr(predict_mod, "featurize", _spy_featurize)
    monkeypatch.setattr(predict_mod, "featurize_inference_complex", _spy_featurize_complex)

    fake_model = SimpleNamespace(
        training=False,
        device=torch.device(device_type),
        config=SimpleNamespace(atom_pad_multiple=32, interaction_constraints_enabled=False),
    )

    with pytest.raises(_Stop):
        fold(fake_model, [ChainSpec("MKV", "A")])  # type: ignore[arg-type]
    with pytest.raises(_Stop):
        fold_complex(
            fake_model,  # type: ignore[arg-type]
            ComplexSpec(polymers=(PolymerSpec(chain_id="A", mol_type="protein", sequence="MKV"),)),
        )

    assert seen_fold == [expected_atom_mult]
    assert seen_complex == [expected_atom_mult]
