"""Residue vocabulary, atom-name encoding and the reference conformer table."""

from __future__ import annotations

import pytest
import torch

from oplm.fold.data import ccd
from oplm.fold.data.ccd import (
    LM_UNKNOWN_ID,
    NUM_RES_TYPES,
    PROTEIN_1TO3,
    PROTEIN_3TO1,
    PROTEIN_RES_TYPES,
    RES_TYPE_TO_CODE,
    UNK_RES_TYPE,
    ReferenceConformers,
    ResidueTemplate,
    encode_atom_name,
)
from oplm.fold.data.vocab import (
    DNA_RES_TYPES,
    RNA_RES_TYPES,
    SYMMETRIC_SWAP_PAIRS,
    UNK_DNA_RES_TYPE,
    UNK_RNA_RES_TYPE,
    MolType,
)
from oplm.fold.losses import token_frames
from oplm.model.tokenization_oplm import VOCAB


def test_res_type_ids_are_alphabetical_three_letter_codes_from_two() -> None:
    assert PROTEIN_RES_TYPES["ALA"] == 2 and PROTEIN_RES_TYPES["VAL"] == 21
    assert PROTEIN_RES_TYPES["UNK"] == UNK_RES_TYPE == 22
    assert RNA_RES_TYPES == {"A": 23, "G": 24, "C": 25, "U": 26, "UNK_RNA": 27}
    assert UNK_RNA_RES_TYPE == 27
    assert DNA_RES_TYPES == {"DA": 28, "DG": 29, "DC": 30, "DT": 31, "UNK_DNA": 32}
    assert UNK_DNA_RES_TYPE == 32
    assert len(PROTEIN_RES_TYPES) == 21 and NUM_RES_TYPES == 33
    assert PROTEIN_1TO3["M"] == "MET" and PROTEIN_1TO3["X"] == "UNK"
    assert VOCAB["X"] == LM_UNKNOWN_ID == 24
    assert (MolType.PROTEIN, MolType.DNA, MolType.RNA, MolType.LIGAND) == (0, 1, 2, 3)


def test_ccd_reexports_vocab_symbols() -> None:
    assert ccd.PROTEIN_RES_TYPES is PROTEIN_RES_TYPES
    assert ccd.RES_TYPE_TO_CODE is RES_TYPE_TO_CODE
    assert ccd.SYMMETRIC_SWAP_PAIRS is SYMMETRIC_SWAP_PAIRS
    assert ccd.encode_atom_name is encode_atom_name


@pytest.mark.parametrize(
    ("name", "codes"),
    [
        ("CA", (35, 33, 0, 0)),
        ("N", (46, 0, 0, 0)),
        ("OXT", (47, 56, 52, 0)),
        ("CD1", (35, 36, 17, 0)),
    ],
)
def test_encode_atom_name_is_left_aligned_ord_minus_32(name: str, codes: tuple[int, ...]) -> None:
    assert encode_atom_name(name) == codes


def test_reference_conformers_table() -> None:
    table = ReferenceConformers.load()
    assert set(table.codes) == set(PROTEIN_RES_TYPES) | set(RNA_RES_TYPES) | set(DNA_RES_TYPES)
    assert len(table.codes) == 31
    assert sum(table[c].num_atoms for c in PROTEIN_RES_TYPES) == 171
    assert sum(table[c].num_atoms for c in table.codes) == 361
    trp = table["TRP"]
    assert trp.atoms[:5] == ("N", "CA", "C", "O", "CB") and trp.num_atoms == 14
    assert trp.center_atom == 1
    assert tuple(trp.atoms[i] for i in trp.frame_atoms) == ("N", "CA", "C")
    assert trp.positions.shape == (14, 3) and trp.positions.dtype == torch.float32
    assert trp.elements[:5] == (7, 6, 6, 8, 6)
    assert table["GLY"].representative_atom == 1  # CA when there is no CB
    assert table["ALA"].representative_atom == 4  # CB
    assert table["LYS"].charges[table["LYS"].atoms.index("NZ")] == 1
    assert table["ARG"].charges[table["ARG"].atoms.index("NH2")] == 1
    assert table["HIS"].charges[table["HIS"].atoms.index("ND1")] == 1
    assert table["UNK"].atoms == ("N", "CA", "C", "O")
    assert tuple(table["UNK"].atoms[i] for i in table["UNK"].frame_atoms) == ("N", "CA", "C")
    assert table.source.startswith("esm 3.4.1.post1 get_idealized_atom_pos")
    assert torch.isfinite(table["UNK"].positions).all()


_ELEMENT_BY_FIRST_CHAR = {"P": 15, "O": 8, "C": 6, "N": 7}

_RNA_BACKBONE = (
    "P",
    "OP1",
    "OP2",
    "O5'",
    "C5'",
    "C4'",
    "O4'",
    "C3'",
    "O3'",
    "C2'",
    "O2'",
    "C1'",
)
_DNA_BACKBONE = ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'")
_PURINE_A_BASE = ("N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4")
_PURINE_G_BASE = ("N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4")
_PYRIMIDINE_C_BASE = ("N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6")
_PYRIMIDINE_U_BASE = ("N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6")
_PYRIMIDINE_T_BASE = ("N1", "C2", "O2", "N3", "C4", "O4", "C5", "C7", "C6")

_EXPECTED_NA_ATOMS: dict[str, tuple[str, ...]] = {
    "A": _RNA_BACKBONE + _PURINE_A_BASE,
    "G": _RNA_BACKBONE + _PURINE_G_BASE,
    "C": _RNA_BACKBONE + _PYRIMIDINE_C_BASE,
    "U": _RNA_BACKBONE + _PYRIMIDINE_U_BASE,
    "UNK_RNA": _RNA_BACKBONE,
    "DA": _DNA_BACKBONE + _PURINE_A_BASE,
    "DG": _DNA_BACKBONE + _PURINE_G_BASE,
    "DC": _DNA_BACKBONE + _PYRIMIDINE_C_BASE,
    "DT": _DNA_BACKBONE + _PYRIMIDINE_T_BASE,
    "UNK_DNA": _DNA_BACKBONE,
}


def _na_bonds(code: str) -> list[tuple[str, str]]:
    bonds = [
        ("P", "OP1"),
        ("P", "OP2"),
        ("P", "O5'"),
        ("O5'", "C5'"),
        ("C5'", "C4'"),
        ("C4'", "O4'"),
        ("C4'", "C3'"),
        ("C3'", "O3'"),
        ("C3'", "C2'"),
        ("C2'", "C1'"),
        ("O4'", "C1'"),
    ]
    if code in RNA_RES_TYPES:
        bonds.append(("C2'", "O2'"))
    if code in {"A", "G", "DA", "DG"}:
        bonds.extend(
            [
                ("C1'", "N9"),
                ("N9", "C8"),
                ("C8", "N7"),
                ("N7", "C5"),
                ("C5", "C4"),
                ("C4", "N9"),
                ("C5", "C6"),
                ("C6", "N1"),
                ("N1", "C2"),
                ("C2", "N3"),
                ("N3", "C4"),
            ]
        )
        bonds.append(("C6", "N6") if code in {"A", "DA"} else ("C6", "O6"))
        if code in {"G", "DG"}:
            bonds.append(("C2", "N2"))
    elif code in {"C", "U", "DC", "DT"}:
        bonds.extend(
            [
                ("C1'", "N1"),
                ("N1", "C2"),
                ("C2", "O2"),
                ("C2", "N3"),
                ("N3", "C4"),
                ("C4", "C5"),
                ("C5", "C6"),
                ("C6", "N1"),
            ]
        )
        bonds.append(("C4", "N4") if code in {"C", "DC"} else ("C4", "O4"))
        if code == "DT":
            bonds.append(("C5", "C7"))
    return bonds


def test_reference_conformers_include_rna_dna_with_valid_frames() -> None:
    table = ReferenceConformers.load()
    expected_na = {
        "A": (22, "C1'", "C4"),
        "G": (23, "C1'", "C4"),
        "C": (20, "C1'", "C2"),
        "U": (20, "C1'", "C2"),
        "UNK_RNA": (12, "C1'", "C1'"),
        "DA": (21, "C1'", "C4"),
        "DG": (22, "C1'", "C4"),
        "DC": (19, "C1'", "C2"),
        "DT": (20, "C1'", "C2"),
        "UNK_DNA": (11, "C1'", "C1'"),
    }
    for code, (n_atoms, center_name, rep_name) in expected_na.items():
        tmpl = table[code]
        assert tmpl.num_atoms == n_atoms <= 24
        assert tmpl.atoms == _EXPECTED_NA_ATOMS[code]
        assert tmpl.elements == tuple(_ELEMENT_BY_FIRST_CHAR[a[0]] for a in tmpl.atoms)
        assert tmpl.charges == (0,) * n_atoms
        assert tmpl.atoms[tmpl.center_atom] == center_name
        assert tmpl.atoms[tmpl.representative_atom] == rep_name
        assert tuple(tmpl.atoms[i] for i in tmpl.frame_atoms) == ("C1'", "C3'", "C4'")
        assert tmpl.positions.shape == (n_atoms, 3) and tmpl.positions.dtype == torch.float32
        assert torch.isfinite(tmpl.positions).all()
        torch.testing.assert_close(tmpl.positions.mean(dim=0), torch.zeros(3), atol=1e-5, rtol=0)
        fidx = torch.tensor([[list(tmpl.frame_atoms)]], dtype=torch.long)
        frames, centers, ok = token_frames(
            tmpl.positions.unsqueeze(0),
            fidx,
            torch.ones((1, n_atoms), dtype=torch.bool),
            torch.ones((1, 1), dtype=torch.bool),
        )
        assert bool(ok.item())
        torch.testing.assert_close(centers[0, 0], tmpl.positions[tmpl.frame_atoms[1]])
        rot = frames[0, 0]
        torch.testing.assert_close(rot @ rot.T, torch.eye(3), atol=1e-4, rtol=0)
        torch.testing.assert_close(torch.linalg.det(rot), torch.tensor(1.0), atol=1e-4, rtol=0)


def test_nucleic_acid_geometry_is_chemically_realistic() -> None:
    table = ReferenceConformers.load()
    for code in _EXPECTED_NA_ATOMS:
        tmpl = table[code]
        idx = {name: i for i, name in enumerate(tmpl.atoms)}
        pos = tmpl.positions
        bonds = _na_bonds(code)
        bonded_pairs = {tuple(sorted((idx[a], idx[b]))) for a, b in bonds}

        for a, b in bonds:
            dist = float((pos[idx[a]] - pos[idx[b]]).norm().item())
            if {a, b} & {"OP1", "OP2"}:
                assert 1.44 <= dist <= 1.54, f"{code} {a}-{b}: {dist:.3f}"
            elif "P" in {a, b}:
                assert 1.55 <= dist <= 1.65, f"{code} {a}-{b}: {dist:.3f}"
            else:
                assert 1.22 <= dist <= 1.58, f"{code} {a}-{b}: {dist:.3f}"

        # No steric clashes between non-bonded heavy atoms
        n = tmpl.num_atoms
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in bonded_pairs:
                    continue
                dist = float((pos[i] - pos[j]).norm().item())
                assert dist >= 2.0, f"{code} clash {tmpl.atoms[i]}-{tmpl.atoms[j]}: {dist:.3f}"

        # Non-planar puckered furanose ring (C3'-endo or C2'-endo)
        ring_4 = torch.stack([pos[idx[a]] for a in ("C1'", "O4'", "C4'", "C2'")])
        ring_4c = ring_4 - ring_4.mean(dim=0)
        normal = torch.linalg.svd(ring_4c).Vh[-1]
        c3_oop = float((pos[idx["C3'"]] - ring_4.mean(dim=0)).dot(normal).abs().item())
        c2_oop = float((pos[idx["C2'"]] - ring_4.mean(dim=0)).dot(normal).abs().item())
        assert max(c3_oop, c2_oop) >= 0.20, (
            f"{code} sugar ring too flat: {c3_oop:.3f}, {c2_oop:.3f}"
        )

        # Planar aromatic nucleobase ring (and direct substituents)
        base_atoms = [a for a in tmpl.atoms if not a.startswith(("P", "OP")) and "'" not in a]
        if base_atoms:
            base_pos = torch.stack([pos[idx[a]] for a in base_atoms])
            base_c = base_pos - base_pos.mean(dim=0)
            plane_normal = torch.linalg.svd(base_c).Vh[-1]
            max_oop = float((base_c @ plane_normal).abs().max().item())
            assert max_oop <= 1e-3, f"{code} base non-planar: {max_oop:.5f}"


def test_residue_template_properties_and_errors() -> None:
    zero = torch.zeros((2, 3), dtype=torch.float32)
    no_center = ResidueTemplate("LIG", ("C1", "C2"), (6, 6), (0, 0), zero)
    with pytest.raises(ValueError, match="center atom"):
        _ = no_center.center_atom
    with pytest.raises(ValueError, match="frame atoms"):
        _ = no_center.frame_atoms

    partial_frame = ResidueTemplate("UNK_RNA", ("C1'", "C2'"), (6, 6), (0, 0), zero)
    assert partial_frame.center_atom == 0
    assert partial_frame.representative_atom == 0
    with pytest.raises(ValueError, match="frame atoms"):
        _ = partial_frame.frame_atoms

    three = torch.zeros((3, 3), dtype=torch.float32)
    purine_like = ResidueTemplate("A", ("C1'", "C2", "C4"), (6, 6, 6), (0, 0, 0), three)
    assert purine_like.representative_atom == 2  # C4 for purines
    pyr_like = ResidueTemplate("C", ("C1'", "C2", "C4"), (6, 6, 6), (0, 0, 0), three)
    assert pyr_like.representative_atom == 1  # C2 for pyrimidines
    missing_rep = ResidueTemplate("A", ("C1'", "N9", "C8"), (6, 7, 6), (0, 0, 0), three)
    assert missing_rep.representative_atom == 0  # fallback to C1'


def test_inverse_tables() -> None:
    assert PROTEIN_3TO1["MET"] == "M" and PROTEIN_3TO1["UNK"] == "X" and len(PROTEIN_3TO1) == 21
    assert (
        RES_TYPE_TO_CODE[2] == "ALA"
        and RES_TYPE_TO_CODE[22] == "UNK"
        and RES_TYPE_TO_CODE[23] == "A"
        and RES_TYPE_TO_CODE[27] == "UNK_RNA"
        and RES_TYPE_TO_CODE[28] == "DA"
        and RES_TYPE_TO_CODE[32] == "UNK_DNA"
        and len(RES_TYPE_TO_CODE) == 31
    )


def test_reference_conformers_are_centered_on_load() -> None:
    table = ReferenceConformers.load()
    for code in table.codes:
        centroid = table[code].positions.mean(dim=0)
        torch.testing.assert_close(centroid, torch.zeros(3), atol=1e-6, rtol=0, msg=code)
