"""The flat all-atom representation and its self-contained Parquet row (STRUCTURE_SCHEMA)."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.parquet as pq
import pytest

from oplm.fold.data.complex import (
    STRUCTURE_SCHEMA,
    ChainInfo,
    MolecularComplex,
    complex_to_row,
    from_chains_and_atoms,
    row_to_complex,
    rows_to_table,
)

if TYPE_CHECKING:
    from pathlib import Path


def two_chain_complex(
    *, is_distillation: bool = False, atom_plddt: np.ndarray | None = None
) -> MolecularComplex:
    """Chain A: GLY (4 atoms), ALA (5 atoms); chain B: GLY (4 atoms). 13 atoms, 3 tokens."""
    return from_chains_and_atoms(
        id="test",
        chains=[
            ChainInfo("A", 0, 0, "GA"),
            ChainInfo("B", 1, 0, "G"),
        ],
        atom_coords=np.arange(39, dtype=np.float32).reshape(13, 3),
        atom_resolved=np.array([True] * 8 + [False] + [True] * 4),
        atom_plddt=atom_plddt,
        is_distillation=is_distillation,
    )


def assert_complexes_equal(a: MolecularComplex, b: MolecularComplex) -> None:
    for f in dataclasses.fields(MolecularComplex):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert x.dtype == y.dtype, f.name
            assert np.array_equal(x, y), f.name
        else:
            assert x == y, f.name


def test_from_chains_and_atoms_derives_template_indices() -> None:
    c = two_chain_complex()
    assert c.num_atoms == 13 and c.num_tokens == 3
    assert c.chain_tokens(0).tolist() == [0, 1] and c.chain_tokens(1).tolist() == [2]
    assert c.token_atom_start.tolist() == [0, 4, 9]
    assert c.token_atom_count.tolist() == [4, 5, 4]
    assert c.token_center_atom.tolist() == [1, 5, 10]
    assert c.token_rep_atom.tolist() == [1, 8, 10]
    assert c.token_res_type.tolist() == [9, 2, 9]
    assert c.atom_to_token.tolist() == [0] * 4 + [1] * 5 + [2] * 4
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


def test_select_tokens_remaps_atoms_and_compacts_chains() -> None:
    plddt = np.linspace(0.1, 1.0, 13, dtype=np.float32)
    c = two_chain_complex(is_distillation=True, atom_plddt=plddt)
    sub = c.select_tokens(np.array([2, 1]))  # unsorted input: result is in token order
    assert sub.num_tokens == 2 and sub.num_atoms == 9
    assert sub.id == "test" and sub.is_distillation is True
    assert sub.token_atom_start.tolist() == [0, 5] and sub.token_atom_count.tolist() == [5, 4]
    assert np.array_equal(sub.atom_coords, c.atom_coords[4:13])
    assert np.array_equal(sub.atom_plddt, plddt[4:13])
    assert sub.token_center_atom.tolist() == [1, 6] and sub.token_rep_atom.tolist() == [4, 6]
    assert sub.token_asym_id.tolist() == [0, 1]
    assert sub.token_residue_index.tolist() == [1, 0]
    only_b = c.select_tokens(np.array([2]))
    assert only_b.token_asym_id.tolist() == [0] and [ch.chain_id for ch in only_b.chains] == ["B"]
    assert only_b.token_entity_id.tolist() == [1] and only_b.chains[0].entity_id == 1


def test_arrow_row_round_trip(tmp_path: Path) -> None:
    c = two_chain_complex()
    plddt = np.linspace(0.5, 0.95, 13, dtype=np.float32)
    distill = two_chain_complex(is_distillation=True, atom_plddt=plddt)
    table = rows_to_table([complex_to_row(c), complex_to_row(distill)])
    assert table.schema.equals(STRUCTURE_SCHEMA) and table.num_rows == 2
    pq.write_table(table, tmp_path / "shard.parquet", row_group_size=1)
    back = pq.read_table(tmp_path / "shard.parquet").to_pylist()
    assert_complexes_equal(row_to_complex(back[0]), c)
    assert_complexes_equal(row_to_complex(back[1]), distill)


def test_row_to_complex_defaults_optional_columns() -> None:
    c = two_chain_complex()
    minimal_row = {
        "id": "minimal",
        "chain_ids": ["A", "B", "C"],
        "sequences": ["GA", "G", "GA"],
        "atom_coords": np.zeros((4 + 5 + 4 + 4 + 5) * 3, dtype=np.float32),
        "atom_resolved": np.array([True] * 20 + [False] * 2, dtype=np.bool_),
        "is_distillation": None,
        "entity_ids": None,
        "sym_ids": None,
        "atom_plddt": None,
    }
    parsed = row_to_complex(minimal_row)
    assert parsed.id == "minimal" and parsed.is_distillation is False
    assert [(ch.chain_id, ch.entity_id, ch.sym_id) for ch in parsed.chains] == [
        ("A", 0, 0),
        ("B", 1, 0),
        ("C", 0, 1),
    ]
    assert np.array_equal(parsed.atom_plddt, parsed.atom_resolved.astype(np.float32))
    assert c.num_atoms == 13


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"atom_coords": np.zeros(30, dtype=np.float32)}, "atom_coords"),
        ({"atom_resolved": np.ones(10, dtype=np.bool_)}, "atom_resolved"),
        ({"atom_plddt": np.ones(10, dtype=np.float32)}, "atom_plddt"),
        ({"chain_ids": ["A"]}, "chain"),
    ],
)
def test_row_to_complex_rejects_mismatched_lengths(
    overrides: dict[str, object], match: str
) -> None:
    row = complex_to_row(two_chain_complex())
    row.update(overrides)
    with pytest.raises(ValueError, match=match):
        row_to_complex(row)


def test_select_tokens_empty_selection() -> None:
    c = two_chain_complex()
    empty = c.select_tokens(np.array([], dtype=np.int64))
    assert empty.num_tokens == 0 and empty.num_atoms == 0 and empty.chains == []
    assert empty.atom_coords.shape == (0, 3) and empty.atom_plddt.shape == (0,)


@pytest.mark.parametrize("key", ["id", "chain_ids", "sequences", "atom_coords", "atom_resolved"])
@pytest.mark.parametrize("mode", ["missing", "none"])
def test_row_to_complex_rejects_missing_or_null_required_fields(key: str, mode: str) -> None:
    row = complex_to_row(two_chain_complex())
    if mode == "missing":
        del row[key]
    else:
        row[key] = None
    with pytest.raises(ValueError, match=key):
        row_to_complex(row)
