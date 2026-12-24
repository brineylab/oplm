"""Pre-tokenized all-atom MolecularComplex and STRUCTURE_SCHEMA v2 contract."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.complex import (
    STRUCTURE_SCHEMA,
    ChainInfo,
    MolecularComplex,
    complex_to_row,
    protein_complex_from_sequences,
    row_to_complex,
    rows_to_table,
    table_row_to_complex,
)
from oplm.fold.data.vocab import (
    DNA_RES_TYPES,
    PROTEIN_RES_TYPES,
    RES_TYPE_TO_CODE,
    RNA_RES_TYPES,
    UNK_RES_TYPE,
    MolType,
    encode_atom_name,
)
from tests.fold.data.conftest import FIXTURE_IDS, STRUCTURES_PARQUET

if TYPE_CHECKING:
    from pathlib import Path


def assert_complexes_equal(a: MolecularComplex, b: MolecularComplex) -> None:
    for f in dataclasses.fields(MolecularComplex):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if x is None or y is None:
            assert x is None and y is None, f.name
        elif isinstance(x, np.ndarray):
            assert x.dtype == y.dtype, f.name
            assert np.array_equal(x, y), f.name
        else:
            assert x == y, f.name


def two_chain_protein_complex(
    *, is_distillation: bool = False, atom_plddt: np.ndarray | None = None
) -> MolecularComplex:
    """Chain A: GLY (4 atoms), ALA (5 atoms); chain B: GLY (4 atoms). 13 atoms, 3 tokens."""
    return protein_complex_from_sequences(
        id="test",
        chain_ids=["A", "B"],
        sequences=["GA", "G"],
        atom_coords=np.arange(39, dtype=np.float32).reshape(13, 3),
        atom_resolved=np.array([True] * 8 + [False] + [True] * 4),
        entity_ids=[0, 1],
        sym_ids=[0, 0],
        atom_plddt=atom_plddt,
        is_distillation=is_distillation,
    )


def mixed_all_atom_complex() -> MolecularComplex:
    """6 tokens / 14 atoms: ALA(5), GLY(4), SEP-atom(1), RNA A(2), LIG-0(1), LIG-1(1).

    Tokens:
      0: chain A, protein ALA (atoms 0..4, ref_space_uid=0, lm_pos=1)
      1: chain A, protein GLY (atoms 5..8, ref_space_uid=1, lm_pos=2)
      2: chain A, modified SEP atom-token (atom 9, mol=PROTEIN, res=UNK, ref_space_uid=2, lm_pos=3)
      3: chain B, RNA A (atoms 10..11, mol=RNA, res=A, ref_space_uid=3, lm_pos=-1)
      4: chain C, ligand atom 0 (atom 12, mol=LIGAND, res=UNK, ref_space_uid=4, lm_pos=-1)
      5: chain C, ligand atom 1 (atom 13, mol=LIGAND, res=UNK, ref_space_uid=4, lm_pos=-1)
    Bonds:
      token_bonds: (3, 4) polymer-ligand, (4, 5) internal ligand
      atom_bonds: (11, 12) polymer-ligand, (12, 13) internal ligand
    Symmetry group: ligand atoms [12, 13] with 2 permutations (identity + swap).
    """
    n_atoms = 14
    atom_names = [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "N",
        "CA",
        "C",
        "O",
        "P",
        "C1'",
        "N9",
        "C1",
        "C2",
    ]
    name_chars = np.asarray([encode_atom_name(n) for n in atom_names], dtype=np.uint8)
    ref_pos = np.linspace(-1.0, 1.0, n_atoms * 3, dtype=np.float32).reshape(n_atoms, 3)
    return MolecularComplex(
        id="all_atom_mix",
        is_distillation=True,
        token_res_type=np.asarray(
            [
                PROTEIN_RES_TYPES["ALA"],
                PROTEIN_RES_TYPES["GLY"],
                UNK_RES_TYPE,
                RNA_RES_TYPES["A"],
                UNK_RES_TYPE,
                UNK_RES_TYPE,
            ],
            dtype=np.int8,
        ),
        token_mol_type=np.asarray(
            [
                MolType.PROTEIN,
                MolType.PROTEIN,
                MolType.PROTEIN,
                MolType.RNA,
                MolType.LIGAND,
                MolType.LIGAND,
            ],
            dtype=np.int8,
        ),
        token_asym_id=np.asarray([0, 0, 0, 1, 2, 2], dtype=np.int32),
        token_entity_id=np.asarray([0, 0, 0, 1, 2, 2], dtype=np.int32),
        token_sym_id=np.asarray([0, 0, 0, 0, 0, 0], dtype=np.int32),
        token_residue_index=np.asarray([0, 1, 2, 0, 0, 0], dtype=np.int32),
        token_center_atom=np.asarray([1, 6, 9, 10, 12, 13], dtype=np.int32),
        token_rep_atom=np.asarray([4, 6, 9, 11, 12, 13], dtype=np.int32),
        token_atom_start=np.asarray([0, 5, 9, 10, 12, 13], dtype=np.int32),
        token_atom_count=np.asarray([5, 4, 1, 2, 1, 1], dtype=np.int32),
        token_frame_atoms=np.asarray(
            [
                [0, 1, 2],
                [5, 6, 7],
                [0, 0, 0],
                [10, 11, 10],
                [12, 13, 12],
                [13, 12, 13],
            ],
            dtype=np.int32,
        ),
        token_frame_valid=np.asarray([True, True, False, True, True, False], dtype=np.bool_),
        token_lm_pos=np.asarray([1, 2, 3, -1, -1, -1], dtype=np.int32),
        atom_coords=np.arange(n_atoms * 3, dtype=np.float32).reshape(n_atoms, 3),
        atom_resolved=np.asarray([True] * 13 + [False], dtype=np.bool_),
        atom_plddt=np.linspace(0.5, 1.0, n_atoms, dtype=np.float32),
        atom_element=np.asarray([7, 6, 6, 8, 6, 7, 6, 6, 8, 15, 6, 7, 6, 6], dtype=np.uint8),
        atom_charge=np.asarray([0] * 13 + [-1], dtype=np.int8),
        atom_name_chars=name_chars,
        atom_ref_pos=ref_pos,
        atom_ref_space_uid=np.asarray([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 3, 3, 4, 4], dtype=np.int32),
        token_bonds_src=np.asarray([3, 4], dtype=np.int32),
        token_bonds_dst=np.asarray([4, 5], dtype=np.int32),
        atom_bonds_src=np.asarray([11, 12], dtype=np.int32),
        atom_bonds_dst=np.asarray([12, 13], dtype=np.int32),
        sym_atom_groups=np.asarray([12, 13, 13, 12], dtype=np.int32),
        sym_group_offsets=np.asarray([0, 2, 2], dtype=np.int32),
        chains=[
            ChainInfo("A", int(MolType.PROTEIN), "AGX"),
            ChainInfo("B", int(MolType.RNA), ""),
            ChainInfo("C", int(MolType.LIGAND), ""),
        ],
    )


def test_structure_schema_v2_has_all_32_columns() -> None:
    expected = [
        ("id", pa.string()),
        ("is_distillation", pa.bool_()),
        ("chain_ids", pa.list_(pa.string())),
        ("chain_mol_types", pa.list_(pa.int8())),
        ("protein_sequences", pa.list_(pa.string())),
        ("token_res_type", pa.list_(pa.int8())),
        ("token_mol_type", pa.list_(pa.int8())),
        ("token_asym_id", pa.list_(pa.int32())),
        ("token_entity_id", pa.list_(pa.int32())),
        ("token_sym_id", pa.list_(pa.int32())),
        ("token_residue_index", pa.list_(pa.int32())),
        ("token_center_atom", pa.list_(pa.int32())),
        ("token_rep_atom", pa.list_(pa.int32())),
        ("token_atom_start", pa.list_(pa.int32())),
        ("token_atom_count", pa.list_(pa.int32())),
        ("token_frame_atoms", pa.list_(pa.int32())),
        ("token_frame_valid", pa.list_(pa.bool_())),
        ("token_lm_pos", pa.list_(pa.int32())),
        ("atom_coords", pa.list_(pa.float32())),
        ("atom_resolved", pa.list_(pa.bool_())),
        ("atom_plddt", pa.list_(pa.float32())),
        ("atom_element", pa.list_(pa.uint8())),
        ("atom_charge", pa.list_(pa.int8())),
        ("atom_name_chars", pa.list_(pa.uint8())),
        ("atom_ref_pos", pa.list_(pa.float32())),
        ("atom_ref_space_uid", pa.list_(pa.int32())),
        ("token_bonds_src", pa.list_(pa.int32())),
        ("token_bonds_dst", pa.list_(pa.int32())),
        ("atom_bonds_src", pa.list_(pa.int32())),
        ("atom_bonds_dst", pa.list_(pa.int32())),
        ("sym_atom_groups", pa.list_(pa.int32())),
        ("sym_group_offsets", pa.list_(pa.int32())),
    ]
    assert len(STRUCTURE_SCHEMA) == 32
    assert [(f.name, f.type) for f in STRUCTURE_SCHEMA] == expected


def test_structure_schema_v2_round_trips_all_atom_complex_with_bonds_and_select_tokens(
    tmp_path: Path,
) -> None:
    c = mixed_all_atom_complex()
    table = rows_to_table([complex_to_row(c)])
    assert table.schema.equals(STRUCTURE_SCHEMA)

    pq.write_table(table, tmp_path / "mix.parquet", row_group_size=1)
    loaded = pq.read_table(tmp_path / "mix.parquet")
    rebuilt = table_row_to_complex(loaded, 0)
    assert_complexes_equal(rebuilt, c)
    assert_complexes_equal(row_to_complex(loaded.to_pylist()[0]), c)
    assert np.array_equal(rebuilt.token_mol_type, c.token_mol_type)
    assert np.array_equal(rebuilt.token_lm_pos, c.token_lm_pos)
    assert np.array_equal(rebuilt.atom_ref_space_uid, c.atom_ref_space_uid)
    assert np.array_equal(rebuilt.token_bonds_src, c.token_bonds_src)
    assert np.array_equal(rebuilt.atom_bonds_dst, c.atom_bonds_dst)

    # select_tokens keeps only bonds whose both endpoints survive and remaps indices densely.
    sub = rebuilt.select_tokens(np.array([0, 3, 4]))
    assert sub.token_bonds_src.tolist() == [1] and sub.token_bonds_dst.tolist() == [2]
    assert sub.atom_bonds_src.tolist() == [6] and sub.atom_bonds_dst.tolist() == [7]
    # Atom 13 (ligand atom 1) was dropped, so its frame (referencing 13) becomes invalid and the
    # partial symmetry group is dropped.
    assert sub.token_frame_valid.tolist() == [True, True, False]
    assert sub.sym_atom_groups is None and sub.sym_group_offsets is None

    # Keeping both ligand atoms preserves internal bond and remaps symmetry group atom indices.
    with_lig = rebuilt.select_tokens(np.array([5, 0, 4]))  # unsorted input
    assert with_lig.token_bonds_src.tolist() == [1] and with_lig.token_bonds_dst.tolist() == [2]
    assert with_lig.atom_bonds_src.tolist() == [5] and with_lig.atom_bonds_dst.tolist() == [6]
    assert with_lig.sym_group_offsets is not None
    assert with_lig.sym_group_offsets.tolist() == [0, 2, 2]
    assert with_lig.sym_atom_groups is not None
    assert with_lig.sym_atom_groups.tolist() == [5, 6, 6, 5]


def test_table_row_to_complex_avoids_to_pylist_and_defaults_nulls() -> None:
    c1 = two_chain_protein_complex()
    c2 = mixed_all_atom_complex()
    row1 = complex_to_row(c1)
    row1["atom_plddt"] = None
    row1["sym_atom_groups"] = None
    row1["sym_group_offsets"] = None
    table = pa.concat_tables(
        [rows_to_table([row1]), rows_to_table([complex_to_row(c2)])]
    )  # 2 chunks

    class _NoPyListTable:
        schema = table.schema

        def column(self, name: str) -> pa.ChunkedArray:
            return table.column(name)

        def to_pylist(self) -> list[dict[str, object]]:
            raise AssertionError("table_row_to_complex must not call to_pylist()")

    proxy = cast("pa.Table", _NoPyListTable())
    out1 = table_row_to_complex(proxy, 0)
    out2 = table_row_to_complex(proxy, 1)
    assert_complexes_equal(out1, c1)
    assert_complexes_equal(out2, c2)


def test_protein_complex_from_sequences_derives_v2_fields() -> None:
    c = two_chain_protein_complex()
    assert c.num_atoms == 13 and c.num_tokens == 3
    assert c.chain_tokens(0).tolist() == [0, 1] and c.chain_tokens(1).tolist() == [2]
    assert c.token_atom_start.tolist() == [0, 4, 9]
    assert c.token_atom_count.tolist() == [4, 5, 4]
    assert c.token_center_atom.tolist() == [1, 5, 10]
    assert c.token_rep_atom.tolist() == [1, 8, 10]
    assert c.token_res_type.tolist() == [9, 2, 9]
    assert c.token_mol_type.tolist() == [MolType.PROTEIN] * 3
    assert c.token_lm_pos.tolist() == [1, 2, 1]
    assert c.token_frame_atoms.tolist() == [[0, 1, 2], [4, 5, 6], [9, 10, 11]]
    assert c.token_frame_valid.tolist() == [True, True, True]
    assert c.atom_ref_space_uid.tolist() == [0] * 4 + [1] * 5 + [2] * 4
    assert c.token_bonds_src.size == 0 and c.token_bonds_dst.size == 0
    assert c.atom_bonds_src.size == 0 and c.atom_bonds_dst.size == 0
    assert c.atom_names() == [
        "N",
        "CA",
        "C",
        "O",
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "N",
        "CA",
        "C",
        "O",
    ]
    assert np.array_equal(c.atom_plddt, c.atom_resolved.astype(np.float32))


def test_select_tokens_empty_and_chain_compaction() -> None:
    plddt = np.linspace(0.1, 1.0, 13, dtype=np.float32)
    c = two_chain_protein_complex(is_distillation=True, atom_plddt=plddt)
    empty = c.select_tokens(np.array([], dtype=np.int64))
    assert empty.num_tokens == 0 and empty.num_atoms == 0 and empty.chains == []
    assert empty.atom_coords.shape == (0, 3) and empty.atom_ref_pos.shape == (0, 3)
    assert empty.atom_name_chars.shape == (0, 4) and empty.token_frame_atoms.shape == (0, 3)
    assert empty.sym_atom_groups is None and empty.sym_group_offsets is None

    sub = c.select_tokens(np.array([2, 1]))
    assert sub.num_tokens == 2 and sub.num_atoms == 9
    assert sub.token_atom_start.tolist() == [0, 5] and sub.token_atom_count.tolist() == [5, 4]
    assert np.array_equal(sub.atom_coords, c.atom_coords[4:13])
    assert np.array_equal(sub.atom_plddt, plddt[4:13])
    assert sub.token_center_atom.tolist() == [1, 6] and sub.token_rep_atom.tolist() == [4, 6]
    assert sub.token_frame_atoms.tolist() == [[0, 1, 2], [5, 6, 7]]
    assert sub.token_asym_id.tolist() == [0, 1]
    assert sub.token_residue_index.tolist() == [1, 0]
    only_b = c.select_tokens(np.array([2]))
    assert only_b.token_asym_id.tolist() == [0] and [ch.chain_id for ch in only_b.chains] == ["B"]
    assert only_b.token_entity_id.tolist() == [1] and only_b.chains[0].protein_sequence == "G"


def test_row_to_complex_defaults_optional_columns() -> None:
    c = two_chain_protein_complex()
    row = complex_to_row(c)
    row["is_distillation"] = None
    row["atom_plddt"] = None
    row["sym_atom_groups"] = None
    row["sym_group_offsets"] = None
    parsed = row_to_complex(row)
    assert parsed.is_distillation is False
    assert np.array_equal(parsed.atom_plddt, parsed.atom_resolved.astype(np.float32))
    assert parsed.sym_atom_groups is None and parsed.sym_group_offsets is None


@pytest.mark.parametrize("key", ["id", "chain_ids", "token_res_type", "atom_coords"])
@pytest.mark.parametrize("mode", ["missing", "none"])
def test_row_to_complex_rejects_missing_or_null_required_fields(key: str, mode: str) -> None:
    row = complex_to_row(two_chain_protein_complex())
    if mode == "missing":
        del row[key]
    else:
        row[key] = None
    with pytest.raises(ValueError, match=key):
        row_to_complex(row)


def test_row_to_complex_rejects_mismatched_lengths() -> None:
    row = complex_to_row(two_chain_protein_complex())
    row["atom_coords"] = np.zeros(30, dtype=np.float32)
    with pytest.raises(ValueError, match="atom_coords"):
        row_to_complex(row)

    row2 = complex_to_row(two_chain_protein_complex())
    row2["token_bonds_src"] = np.array([0], dtype=np.int32)
    with pytest.raises(ValueError, match="token_bonds"):
        row_to_complex(row2)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("token_mol_type", np.zeros(2, dtype=np.int8)),
        ("token_asym_id", np.zeros(4, dtype=np.int32)),
        ("token_entity_id", np.zeros(2, dtype=np.int32)),
        ("token_sym_id", np.zeros(2, dtype=np.int32)),
        ("token_residue_index", np.zeros(2, dtype=np.int32)),
        ("token_center_atom", np.zeros(2, dtype=np.int32)),
        ("token_rep_atom", np.zeros(2, dtype=np.int32)),
        ("token_atom_start", np.zeros(2, dtype=np.int32)),
        ("token_atom_count", np.zeros(2, dtype=np.int32)),
        ("token_frame_valid", np.ones(2, dtype=np.bool_)),
        ("token_lm_pos", np.zeros(2, dtype=np.int32)),
        ("atom_plddt", np.ones(12, dtype=np.float32)),
        ("atom_element", np.ones(14, dtype=np.uint8)),
        ("atom_charge", np.zeros(12, dtype=np.int8)),
        ("atom_ref_space_uid", np.zeros(12, dtype=np.int32)),
    ],
)
def test_row_to_complex_rejects_mismatched_secondary_1d_lengths(
    key: str, value: np.ndarray
) -> None:
    row = complex_to_row(two_chain_protein_complex())
    row[key] = value
    with pytest.raises(ValueError, match=key):
        row_to_complex(row)


def test_dna_token_round_trip() -> None:
    c = mixed_all_atom_complex()
    c.token_res_type[3] = DNA_RES_TYPES["DT"]
    c.token_mol_type[3] = MolType.DNA
    c.chains[1] = ChainInfo("B", int(MolType.DNA), "")
    rebuilt = table_row_to_complex(rows_to_table([complex_to_row(c)]), 0)
    assert rebuilt.token_res_type[3] == DNA_RES_TYPES["DT"]
    assert rebuilt.token_mol_type[3] == MolType.DNA


def test_migrated_structures_parquet_fixture() -> None:
    table = pq.read_table(STRUCTURES_PARQUET)
    assert table.schema.equals(STRUCTURE_SCHEMA)
    assert table.num_rows == len(FIXTURE_IDS)
    conformers = ReferenceConformers.load()
    seen_ids = []
    for i in range(table.num_rows):
        c = table_row_to_complex(table, i)
        seen_ids.append(c.id)
        assert c.token_mol_type.tolist() == [int(MolType.PROTEIN)] * c.num_tokens
        assert np.array_equal(c.token_lm_pos, c.token_residue_index + 1)
        assert c.token_frame_valid.all()
        assert c.token_bonds_src.size == 0 and c.token_bonds_dst.size == 0
        assert c.atom_bonds_src.size == 0 and c.atom_bonds_dst.size == 0
        assert np.array_equal(c.atom_plddt, c.atom_resolved.astype(np.float32))
        names = c.atom_names()
        for t in range(c.num_tokens):
            n_i, ca_i, c_i = c.token_frame_atoms[t]
            assert (names[n_i], names[ca_i], names[c_i]) == ("N", "CA", "C")
            s, cnt = int(c.token_atom_start[t]), int(c.token_atom_count[t])
            assert np.all(c.atom_ref_space_uid[s : s + cnt] == t)
            ref_mean = c.atom_ref_pos[s : s + cnt].mean(axis=0)
            np.testing.assert_allclose(ref_mean, np.zeros(3), atol=1e-6)
            expected_atoms = list(conformers[RES_TYPE_TO_CODE[int(c.token_res_type[t])]].atoms)
            assert names[s : s + cnt] == expected_atoms
    assert tuple(seen_ids) == FIXTURE_IDS


def test_table_row_to_complex_validates_schema_and_defaults_optional_columns() -> None:
    wrong = pa.table({"sequence": ["ACDEFG"]})
    with pytest.raises(ValueError, match="missing required STRUCTURE_SCHEMA columns"):
        table_row_to_complex(wrong, 0)

    full = rows_to_table([complex_to_row(two_chain_protein_complex())])
    minimal = full.drop(["is_distillation", "atom_plddt", "sym_atom_groups", "sym_group_offsets"])
    rebuilt = table_row_to_complex(minimal, 0)
    assert not rebuilt.is_distillation
    assert np.array_equal(rebuilt.atom_plddt, rebuilt.atom_resolved.astype(np.float32))
    assert rebuilt.sym_atom_groups is None and rebuilt.sym_group_offsets is None

    sym_table = rows_to_table([complex_to_row(mixed_all_atom_complex())])
    half_sym = sym_table.drop(["sym_group_offsets"])
    with pytest.raises(ValueError, match="sym_atom_groups and sym_group_offsets"):
        table_row_to_complex(half_sym, 0)


def test_compact_sym_groups_rejects_out_of_bounds_or_invalid_offsets() -> None:
    base = mixed_all_atom_complex()
    for bad_offsets in (
        np.asarray([-1, 2, 2], dtype=np.int32),
        np.asarray([0, 0, 2], dtype=np.int32),
        np.asarray([0, 2, 0], dtype=np.int32),
        np.asarray([2, 2, 2], dtype=np.int32),  # ends at 6 > 4
        np.asarray([0, 2], dtype=np.int32),  # not divisible by 3
    ):
        bad = dataclasses.replace(base, sym_group_offsets=bad_offsets)
        with pytest.raises(ValueError, match="sym_group_offsets"):
            bad.select_tokens(np.array([4, 5]))


def test_table_row_to_complex_rejects_null_required_list_column() -> None:
    row = complex_to_row(two_chain_protein_complex())
    row["atom_coords"] = None
    table = rows_to_table([row])
    with pytest.raises(ValueError, match="atom_coords.*null"):
        table_row_to_complex(table, 0)
