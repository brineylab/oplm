"""All-atom inference featurizer, CCD/SMILES resolution, fold_complex, and mmCIF round-trip."""

from __future__ import annotations

import builtins
import json
import sys
import types
from typing import TYPE_CHECKING, Any

import pytest
import torch
import yaml

from oplm.fold import OplmForFolding
from oplm.fold.data.inference_featurize import (
    BondSpec,
    ComplexSpec,
    ContactSpec,
    LigandSpec,
    ModificationSpec,
    PolymerSpec,
    SiteSpec,
    featurize_inference_complex,
    load_complex_spec,
)
from oplm.fold.data.vocab import (
    DNA_RES_TYPES,
    PROTEIN_RES_TYPES,
    RNA_RES_TYPES,
    UNK_RES_TYPE,
    MolType,
)
from oplm.fold.predict import fold_complex, write_mmcif
from tests.fold.helpers import tiny_fold_config, tiny_lm

if TYPE_CHECKING:
    from pathlib import Path

gemmi = pytest.importorskip("gemmi")

_MINIMAL_CCD = """data_NAG
#
_chem_comp.id NAG
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
NAG C1 C 0  0.000  0.000  0.000
NAG C2 C 0  1.520  0.000  0.000
NAG O5 O 0 -0.700  1.200  0.000
NAG H1 H 0  0.000 -1.000  0.000
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
NAG C1 C2
NAG C1 O5
NAG C1 H1
#
data_ZN
#
_chem_comp.id ZN
_chem_comp_atom.comp_id ZN
_chem_comp_atom.atom_id ZN
_chem_comp_atom.type_symbol ZN
_chem_comp_atom.charge 2
_chem_comp_atom.pdbx_model_Cartn_x_ideal 1.000
_chem_comp_atom.pdbx_model_Cartn_y_ideal 2.000
_chem_comp_atom.pdbx_model_Cartn_z_ideal 3.000
#
data_SEP
#
_chem_comp.id SEP
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
SEP N  N 0 -1.400  0.000  0.000
SEP CA C 0  0.000  0.000  0.000
SEP C  C 0  0.700  1.300  0.000
SEP O  O 0  1.900  1.300  0.000
SEP CB C 0  0.700 -1.300  0.000
SEP OG O 0  2.100 -1.300  0.000
SEP P  P 0  2.900 -2.600  0.000
SEP O1P O 0 4.300 -2.600  0.000
SEP H  H 0 -1.900  0.800  0.000
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
SEP N CA
SEP CA C
SEP C O
SEP CA CB
SEP CB OG
SEP OG P
SEP P O1P
SEP N H
#
data_NOC
#
_chem_comp.id NOC
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
NOC C1 C 0 ? ? ?
NOC O1 O 0 ? ? ?
_pdbx_chem_comp_descriptor.comp_id NOC
_pdbx_chem_comp_descriptor.type SMILES_CANONICAL
_pdbx_chem_comp_descriptor.descriptor CO
#
"""


def _write_ccd(tmp_path: Path) -> Path:
    path = tmp_path / "ccd.cif"
    path.write_text(_MINIMAL_CCD)
    return path


def _block_rdkit(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "rdkit" or name.startswith("rdkit."):
            raise ModuleNotFoundError("No module named 'rdkit'", name="rdkit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    for mod_name in list(sys.modules):
        if mod_name == "rdkit" or mod_name.startswith("rdkit."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)


def _install_fake_rdkit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a minimal fake ``rdkit`` package covering ethanol ``CCO``."""
    rdkit_mod = types.ModuleType("rdkit")
    chem_mod = types.ModuleType("rdkit.Chem")
    allchem_mod = types.ModuleType("rdkit.Chem.AllChem")

    class _FakePos:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x, self.y, self.z = x, y, z

    class _FakeConf:
        def __init__(self, coords: list[tuple[float, float, float]]) -> None:
            self._coords = coords

        def GetAtomPosition(self, idx: int) -> _FakePos:
            return _FakePos(*self._coords[idx])

    class _FakeAtom:
        def __init__(self, atomic_num: int, symbol: str, charge: int = 0) -> None:
            self._z = atomic_num
            self._sym = symbol
            self._charge = charge

        def GetAtomicNum(self) -> int:
            return self._z

        def GetSymbol(self) -> str:
            return self._sym

        def GetFormalCharge(self) -> int:
            return self._charge

    class _FakeBond:
        def __init__(self, u: int, v: int) -> None:
            self._u, self._v = u, v

        def GetBeginAtomIdx(self) -> int:
            return self._u

        def GetEndAtomIdx(self) -> int:
            return self._v

    class _FakeMol:
        def __init__(self, atoms: list[_FakeAtom], bonds: list[_FakeBond]) -> None:
            self._atoms = atoms
            self._bonds = bonds
            self._conf = _FakeConf([(float(i) * 1.5, float(i % 2), 0.0) for i in range(len(atoms))])

        def GetAtoms(self) -> list[_FakeAtom]:
            return self._atoms

        def GetBonds(self) -> list[_FakeBond]:
            return self._bonds

        def GetConformer(self) -> _FakeConf:
            return self._conf

    def mol_from_smiles(smiles: str) -> _FakeMol | None:
        if smiles == "INVALID":
            return None
        if smiles == "CCO":
            return _FakeMol(
                [_FakeAtom(6, "C"), _FakeAtom(6, "C"), _FakeAtom(8, "O")],
                [_FakeBond(0, 1), _FakeBond(1, 2)],
            )
        return _FakeMol(
            [_FakeAtom(6, "C"), _FakeAtom(8, "O")],
            [_FakeBond(0, 1)],
        )

    class _FakeParams:
        randomSeed = 0
        useRandomCoords = False

    chem_mod.MolFromSmiles = mol_from_smiles  # type: ignore[attr-defined]
    chem_mod.AddHs = lambda mol: mol  # type: ignore[attr-defined]
    chem_mod.RemoveHs = lambda mol: mol  # type: ignore[attr-defined]
    allchem_mod.ETKDGv3 = _FakeParams  # type: ignore[attr-defined]
    allchem_mod.EmbedMolecule = lambda mol, params=None: 0  # type: ignore[attr-defined]
    allchem_mod.MMFFHasAllMoleculeParams = lambda mol: True  # type: ignore[attr-defined]
    allchem_mod.MMFFOptimizeMolecule = lambda mol: 0  # type: ignore[attr-defined]
    allchem_mod.UFFOptimizeMolecule = lambda mol: 0  # type: ignore[attr-defined]
    chem_mod.AllChem = allchem_mod  # type: ignore[attr-defined]
    rdkit_mod.Chem = chem_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "rdkit", rdkit_mod)
    monkeypatch.setitem(sys.modules, "rdkit.Chem", chem_mod)
    monkeypatch.setitem(sys.modules, "rdkit.Chem.AllChem", allchem_mod)


def _tiny_model(*, use_lm: bool = True) -> OplmForFolding:
    torch.manual_seed(0)
    cfg = tiny_fold_config(
        use_lm=use_lm,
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
    if use_lm:
        model.attach_lm(tiny_lm())
    return model


def test_protein_dna_rna_recipe_without_rdkit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_rdkit(monkeypatch)
    raw = {
        "polymers": [
            {"chain_id": "A", "mol_type": "protein", "sequence": "MKN"},
            {"chain_id": "B", "mol_type": "dna", "sequence": "ACGT"},
            {"chain_id": "C", "mol_type": "rna", "sequence": "AUG"},
        ]
    }
    yaml_path = tmp_path / "recipe.yaml"
    json_path = tmp_path / "recipe.json"
    yaml_path.write_text(yaml.safe_dump(raw))
    json_path.write_text(json.dumps(raw))

    spec_yaml = load_complex_spec(yaml_path)
    spec_json = load_complex_spec(json_path)
    assert spec_yaml == spec_json

    ic = featurize_inference_complex(spec_yaml)
    f = ic.features
    assert ic.chain_ids == ["A", "B", "C"]
    assert ic.chain_mol_types == [int(MolType.PROTEIN), int(MolType.DNA), int(MolType.RNA)]
    assert f.num_tokens == 3 + 4 + 3
    assert f.mol_type[0].tolist() == [0] * 3 + [1] * 4 + [2] * 3
    assert f.res_type[0, :3].tolist() == [
        PROTEIN_RES_TYPES["MET"],
        PROTEIN_RES_TYPES["LYS"],
        PROTEIN_RES_TYPES["ASN"],
    ]
    assert f.res_type[0, 3:7].tolist() == [
        DNA_RES_TYPES["DA"],
        DNA_RES_TYPES["DC"],
        DNA_RES_TYPES["DG"],
        DNA_RES_TYPES["DT"],
    ]
    assert f.res_type[0, 7:].tolist() == [
        RNA_RES_TYPES["A"],
        RNA_RES_TYPES["U"],
        RNA_RES_TYPES["G"],
    ]
    assert f.lm_input_ids.shape == (1, 5)  # BOS + MKN + EOS
    assert f.lm_positions[0, :3].tolist() == [1, 2, 3]
    assert f.lm_positions[0, 3:].tolist() == [0, 0, 0, 0, 0, 0, 0]
    assert all(not flag for flag in ic.atom_is_hetatm)


def test_smiles_without_rdkit_raises_clear_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_rdkit(monkeypatch)
    spec = ComplexSpec(ligands=(LigandSpec(chain_id="L", smiles="CCO"),))
    with pytest.raises(ImportError, match=r"oplm\[fold-chem\]"):
        featurize_inference_complex(spec)


def test_ccd_missing_coords_without_rdkit_raises_clear_import_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_rdkit(monkeypatch)
    ccd = _write_ccd(tmp_path)
    spec = ComplexSpec(ligands=(LigandSpec(chain_id="L", ccd="NOC"),))
    with pytest.raises(ImportError, match=r"oplm\[fold-chem\]"):
        featurize_inference_complex(spec, ccd_path=ccd)


def test_ccd_without_path_raises_value_error() -> None:
    spec = ComplexSpec(ligands=(LigandSpec(chain_id="L", ccd="NAG"),))
    with pytest.raises(ValueError, match="--ccd"):
        featurize_inference_complex(spec)


def test_smiles_with_mocked_rdkit_builds_centered_atom_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_rdkit(monkeypatch)
    spec = ComplexSpec(ligands=(LigandSpec(chain_id="L", smiles="CCO"),))
    ic = featurize_inference_complex(spec)
    f = ic.features
    assert f.num_tokens == 3
    assert int(f.atom_mask.sum()) == 3
    assert f.mol_type[0].tolist() == [int(MolType.LIGAND)] * 3
    assert f.res_type[0].tolist() == [UNK_RES_TYPE] * 3
    assert f.ref_space_uid[0, :3].tolist() == [0, 0, 0]
    assert f.ref_element[0, :3].tolist() == [6, 6, 8]
    torch.testing.assert_close(f.ref_pos[0, :3].mean(dim=0), torch.zeros(3), atol=1e-5, rtol=0)
    edges = set(
        zip(
            f.token_bonds_src[0].tolist(),
            f.token_bonds_dst[0].tolist(),
            strict=True,
        )
    )
    assert edges == {(0, 1), (1, 2)}
    assert ic.atom_names == ["C1", "C2", "O1"]
    assert ic.atom_residue_names == ["LIG", "LIG", "LIG"]
    assert ic.atom_is_hetatm == [True, True, True]


def test_ccd_directory_and_glycoprotein_ion_modified_residue_cyclic(tmp_path: Path) -> None:
    ccd_dir = tmp_path / "ccd_dir"
    ccd_dir.mkdir()
    for code in ("NAG", "ZN", "SEP"):
        block = gemmi.cif.read_string(_MINIMAL_CCD).find_block(code)
        doc = gemmi.cif.Document()
        doc.add_copied_block(block)
        doc.write_file(str(ccd_dir / f"{code}.cif"))

    spec = ComplexSpec(
        polymers=(
            PolymerSpec(
                chain_id="A",
                mol_type="protein",
                sequence="ANSG",
                modifications=(ModificationSpec(position=2, ccd="SEP"),),
            ),
        ),
        ligands=(
            LigandSpec(chain_id="G", ccd="NAG"),
            LigandSpec(chain_id="Z", ccd="ZN"),
        ),
        bonds=(
            BondSpec("A", 1, "ND2", "G", 0, "C1"),  # N-linked glycan
            BondSpec("A", 3, "C", "A", 0, "N"),  # head-to-tail cyclic peptide
        ),
    )
    ic = featurize_inference_complex(spec, ccd_path=ccd_dir)
    f = ic.features
    # A: ALA(1) + ASN(1) + SEP(8 heavy atoms) + GLY(1) = 11; G: NAG(3); Z: ZN(1)
    assert f.num_tokens == 15
    assert ic.chain_ids == ["A", "G", "Z"]
    sep_toks = [2, 3, 4, 5, 6, 7, 8, 9]
    assert f.mol_type[0, sep_toks].tolist() == [int(MolType.PROTEIN)] * 8
    assert f.res_type[0, sep_toks].tolist() == [UNK_RES_TYPE] * 8
    assert f.residue_index[0, sep_toks].tolist() == [2] * 8
    assert f.lm_positions[0, sep_toks].tolist() == [3] * 8  # 1-based after BOS
    sep_atom_idx = [i for i, name in enumerate(ic.atom_residue_names) if name == "SEP"]
    assert len(sep_atom_idx) == 8
    assert len(set(f.ref_space_uid[0, sep_atom_idx].tolist())) == 1
    assert all(ic.atom_is_hetatm[i] for i in sep_atom_idx)
    assert 15 in ic.atom_elements  # P in SEP
    assert 30 in ic.atom_elements  # Zn in ZN

    # Explicit bonds: ASN.ND2-NAG.C1, GLY.C-ALA.N, plus neighbor links ASN.C-SEP.N, SEP.C-GLY.N.
    assert len(ic.explicit_bonds) == 4
    tok_edges = {
        (min(u, v), max(u, v))
        for u, v in zip(
            f.token_bonds_src[0].tolist(),
            f.token_bonds_dst[0].tolist(),
            strict=True,
        )
    }
    assert (1, 11) in tok_edges  # ASN -> NAG C1
    assert (10, 0) not in tok_edges and (0, 10) in tok_edges  # ALA(0) - GLY(10) cyclic
    assert (1, 2) in tok_edges  # ASN.C - SEP.N
    assert (4, 10) in tok_edges  # SEP.C - GLY.N


def test_homomer_copies_share_entity_id_and_increment_sym_id(tmp_path: Path) -> None:
    ccd = _write_ccd(tmp_path)
    spec = ComplexSpec(
        polymers=(
            PolymerSpec(chain_id="A", mol_type="protein", sequence="MKV", copies=2),
            PolymerSpec(chain_id="B", mol_type="protein", sequence="MKV", copies=1),
        ),
        ligands=(LigandSpec(chain_id="Z", ccd="ZN", copies=2),),
    )
    ic = featurize_inference_complex(spec, ccd_path=ccd)
    f = ic.features
    assert ic.chain_ids == ["A", "A_2", "B", "Z", "Z_2"]
    assert f.entity_id[0].tolist() == [0] * 9 + [1] * 2
    assert f.sym_id[0].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 1]
    assert f.asym_id[0].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 4]


@pytest.mark.parametrize("use_lm", [True, False])
def test_zero_protein_rna_ligand_runs_through_model(tmp_path: Path, use_lm: bool) -> None:
    ccd = _write_ccd(tmp_path)
    spec = ComplexSpec(
        polymers=(PolymerSpec(chain_id="R", mol_type="rna", sequence="AUG"),),
        ligands=(LigandSpec(chain_id="L", ccd="NAG"),),
    )
    model = _tiny_model(use_lm=use_lm)
    result = fold_complex(model, spec, ccd_path=ccd, num_samples=2, seed=0)
    assert result.coords.shape[0] == len(result.atom_names)
    assert torch.isfinite(result.coords).all()
    assert result.features.lm_input_ids.shape == (0, 0)
    assert result.chain_ids == ["R", "L"]


def test_fold_complex_and_write_mmcif_round_trip(tmp_path: Path) -> None:
    ccd = _write_ccd(tmp_path)
    spec = ComplexSpec(
        polymers=(
            PolymerSpec(
                chain_id="A",
                mol_type="protein",
                sequence="ANSG",
                modifications=(ModificationSpec(position=2, ccd="SEP"),),
            ),
        ),
        ligands=(
            LigandSpec(chain_id="G", ccd="NAG"),
            LigandSpec(chain_id="Z", ccd="ZN"),
        ),
        bonds=(
            BondSpec("A", 1, "ND2", "G", 0, "C1"),
            BondSpec("A", 3, "C", "A", 0, "N"),
        ),
    )
    model = _tiny_model(use_lm=True)
    result = fold_complex(model, spec, ccd_path=ccd, num_samples=2, seed=0)
    out_cif = write_mmcif(result, tmp_path / "complex.cif", name="glyco")
    st = gemmi.read_structure(str(out_cif))
    assert len(st) == 1
    chains = {ch.name: ch for ch in st[0]}
    assert set(chains) == {"A", "G", "Z"}
    res_a = list(chains["A"])
    assert [r.name for r in res_a] == ["ALA", "ASN", "SEP", "GLY"]
    assert [r.het_flag for r in res_a] == ["A", "A", "H", "A"]
    assert chains["G"][0].name == "NAG" and chains["G"][0].het_flag == "H"
    assert chains["Z"][0].name == "ZN" and chains["Z"][0].het_flag == "H"

    elements = {a.element.name for ch in st[0] for r in ch for a in r}
    assert "P" in elements and "Zn" in elements

    assert len(st.connections) == len(result.explicit_bonds)
    pairs = {
        frozenset(
            (
                (c.partner1.chain_name, c.partner1.res_id.seqid.num, c.partner1.atom_name),
                (c.partner2.chain_name, c.partner2.res_id.seqid.num, c.partner2.atom_name),
            )
        )
        for c in st.connections
    }
    assert frozenset((("A", 2, "ND2"), ("G", 1, "C1"))) in pairs
    assert frozenset((("A", 4, "C"), ("A", 1, "N"))) in pairs
    assert frozenset((("A", 2, "C"), ("A", 3, "N"))) in pairs
    assert frozenset((("A", 3, "C"), ("A", 4, "N"))) in pairs


def test_load_complex_spec_validation(tmp_path: Path) -> None:
    bad_cases = [
        ("empty.json", "{}"),
        ("unknown.json", json.dumps({"polymers": [], "bogus": 1})),
        (
            "bad_lig.json",
            json.dumps({"ligands": [{"chain_id": "L", "smiles": "CC", "ccd": "NAG"}]}),
        ),
        (
            "dup_chain.json",
            json.dumps(
                {
                    "polymers": [
                        {"chain_id": "A", "mol_type": "protein", "sequence": "MK", "copies": 2}
                    ],
                    "ligands": [{"chain_id": "A_2", "ccd": "ZN"}],
                }
            ),
        ),
    ]
    for name, content in bad_cases:
        p = tmp_path / name
        p.write_text(content)
        with pytest.raises(ValueError):
            load_complex_spec(p)

    bad_ext = tmp_path / "recipe.txt"
    bad_ext.write_text("{}")
    with pytest.raises(ValueError, match="extension"):
        load_complex_spec(bad_ext)


def test_sites_and_contacts_recipe_and_fold_complex(tmp_path: Path) -> None:
    ccd = _write_ccd(tmp_path)
    raw = {
        "polymers": [
            {"chain_id": "A", "mol_type": "protein", "sequence": "MKN"},
            {"chain_id": "B", "mol_type": "protein", "sequence": "GVA"},
        ],
        "ligands": [{"chain_id": "L", "ccd": "NAG"}],
        "sites": [
            {"chain": "A", "partner_chain": "B", "residue": 1},
            {"chain": "L", "partner_chain": "A"},
        ],
        "contacts": [
            {"chain_a": "A", "res_a": 0, "chain_b": "B", "res_b": 2},
            {"chain_a": "L", "res_a": 0, "atom_a": "C1", "chain_b": "A", "res_b": 2},
        ],
    }
    yaml_path = tmp_path / "ic.yaml"
    json_path = tmp_path / "ic.json"
    yaml_path.write_text(yaml.safe_dump(raw))
    json_path.write_text(json.dumps(raw))
    spec_yaml = load_complex_spec(yaml_path)
    spec_json = load_complex_spec(json_path)
    assert spec_yaml == spec_json
    assert spec_yaml.sites == (
        SiteSpec(chain="A", partner_chain="B", residue=1),
        SiteSpec(chain="L", partner_chain="A"),
    )
    assert spec_yaml.contacts == (
        ContactSpec(chain_a="A", res_a=0, chain_b="B", res_b=2),
        ContactSpec(chain_a="L", res_a=0, atom_a="C1", chain_b="A", res_b=2),
    )

    # Nested interaction_constraints form is equivalent, mixing both raises ValueError.
    nested_raw = {
        "polymers": raw["polymers"],
        "ligands": raw["ligands"],
        "interaction_constraints": {"sites": raw["sites"], "contacts": raw["contacts"]},
    }
    nested_path = tmp_path / "ic_nested.yaml"
    nested_path.write_text(yaml.safe_dump(nested_raw))
    assert load_complex_spec(nested_path) == spec_yaml

    both_path = tmp_path / "ic_both.json"
    both_path.write_text(json.dumps({**raw, "interaction_constraints": {"sites": []}}))
    with pytest.raises(ValueError, match="interaction_constraints"):
        load_complex_spec(both_path)

    # Featurize and check exact token indices, partner asym_id, and group_id.
    # A: tokens 0,1,2 (asym 0); B: tokens 3,4,5 (asym 1); L: NAG 3 atoms tokens 6,7,8 (asym 2).
    ic = featurize_inference_complex(spec_yaml, ccd_path=ccd)
    constraints = ic.features.interactions
    assert constraints is not None
    assert constraints.site_src_tokens[0].tolist() == [1, 6, 7, 8]
    assert constraints.site_partner_asym[0].tolist() == [1, 0, 0, 0]
    assert constraints.site_group_id[0].tolist() == [0, 1, 1, 1]
    assert constraints.site_mask[0].tolist() == [True, True, True, True]
    assert constraints.contact_tok_a[0].tolist() == [0, 6]
    assert constraints.contact_tok_b[0].tolist() == [5, 2]
    assert constraints.contact_mask[0].tolist() == [True, True]

    # Run end-to-end through fold_complex with interaction_constraints_enabled=True & padding.
    torch.manual_seed(0)
    cfg = tiny_fold_config(
        use_lm=True,
        interaction_constraints_enabled=True,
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
    res = fold_complex(model, yaml_path, ccd_path=ccd, num_samples=1, seed=0, pad_to_multiple=16)
    assert res.features.token_mask.shape[1] == 16
    assert res.features.interactions is not None
    assert torch.isfinite(res.coords).all()

    # Non-constraint checkpoint must fail fast instead of silently ignoring sites/contacts.
    disabled_model = _tiny_model(use_lm=True)
    with pytest.raises(ValueError, match="interaction_constraints_enabled"):
        fold_complex(disabled_model, yaml_path, ccd_path=ccd, num_samples=1, seed=0)

    # Invalid references raise ValueError.
    with pytest.raises(ValueError, match="must differ"):
        SiteSpec(chain="A", partner_chain="A", residue=0)
    for bad_spec in (
        ComplexSpec(
            polymers=spec_yaml.polymers,
            sites=(SiteSpec(chain="Z", partner_chain="B", residue=0),),
        ),
        ComplexSpec(
            polymers=spec_yaml.polymers,
            sites=(SiteSpec(chain="A", partner_chain="B", residue=99),),
        ),
        ComplexSpec(
            polymers=spec_yaml.polymers,
            ligands=spec_yaml.ligands,
            contacts=(ContactSpec(chain_a="L", res_a=0, atom_a="NOPE", chain_b="A", res_b=0),),
        ),
        ComplexSpec(
            polymers=spec_yaml.polymers,
            ligands=spec_yaml.ligands,
            contacts=(ContactSpec(chain_a="L", res_a=0, chain_b="A", res_b=0),),
        ),
    ):
        with pytest.raises(ValueError):
            featurize_inference_complex(bad_spec, ccd_path=ccd)
