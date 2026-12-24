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
    assert set(table.codes) == set(PROTEIN_RES_TYPES)
    assert sum(table[c].num_atoms for c in table.codes) == 171
    trp = table["TRP"]
    assert trp.atoms[:5] == ("N", "CA", "C", "O", "CB") and trp.num_atoms == 14
    assert trp.center_atom == 1
    assert trp.positions.shape == (14, 3) and trp.positions.dtype == torch.float32
    assert trp.elements[:5] == (7, 6, 6, 8, 6)
    assert table["GLY"].representative_atom == 1  # CA when there is no CB
    assert table["ALA"].representative_atom == 4  # CB
    assert table["LYS"].charges[table["LYS"].atoms.index("NZ")] == 1
    assert table["ARG"].charges[table["ARG"].atoms.index("NH2")] == 1
    assert table["HIS"].charges[table["HIS"].atoms.index("ND1")] == 1
    assert table["UNK"].atoms == ("N", "CA", "C", "O")
    assert table.source.startswith("esm 3.4.1.post1 get_idealized_atom_pos")
    assert torch.isfinite(table["UNK"].positions).all()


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
