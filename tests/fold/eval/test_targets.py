"""Target loading from self-contained Parquet files and shard directories."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow.parquet as pq
import pytest

from oplm.fold.data.complex import (
    ChainInfo,
    MolecularComplex,
    complex_to_row,
    protein_complex_from_sequences,
    rows_to_table,
)
from oplm.fold.data.vocab import MolType
from oplm.fold.eval.targets import load_targets

if TYPE_CHECKING:
    from pathlib import Path


def test_load_targets_single_file_and_default_name(fixture_eval_cameo: Path) -> None:
    targets, coverage = load_targets(fixture_eval_cameo)
    assert [t.key for t in targets] == ["1crn_A"]
    t = targets[0]
    assert t.target_set == "cameo" and len(t.sequence) == 46
    assert t.coords.shape == (len(t.atom_names), 3) and t.coords.dtype == np.float32
    assert [t.atom_names[i] for i in t.ca_index] == ["CA"] * 46
    assert t.resolved.all() and int(t.residue_index[-1]) == 45
    assert (coverage.listed, coverage.selected, coverage.skipped) == (1, 1, {})


def test_load_targets_keeps_unresolved_residues(fixture_eval_valid: Path) -> None:
    targets, coverage = load_targets(fixture_eval_valid, target_set="val_set")
    (t,) = targets
    assert t.target_set == "val_set" and t.key == "2ds7_A"
    assert len(t.sequence) == 51 and len(t.ca_index) == 51
    assert int(t.resolved[t.ca_index].sum()) == 40
    assert np.all(t.coords[~t.resolved] == 0.0)
    assert coverage.listed == 1 and coverage.selected == 1


def test_load_targets_sharded_dir_max_length_and_limit(fixture_dataset: Path) -> None:
    # 1crn(A:46), 1ejg(A:46), 1jb6(A:33,B:33), 1l2y(A:20), 2ds7(A:51), 4hhb(A:141,B:146,C:141,D:146)
    targets, coverage = load_targets(fixture_dataset, target_set="all", max_length=100)
    assert [t.key for t in targets] == [
        "1crn_A",
        "1ejg_A",
        "1jb6_A",
        "1jb6_B",
        "1l2y_A",
        "2ds7_A",
    ]
    assert coverage.listed == 10 and coverage.selected == 6
    assert coverage.skipped == {
        "4hhb_A": "length 141 > max_length 100",
        "4hhb_B": "length 146 > max_length 100",
        "4hhb_C": "length 141 > max_length 100",
        "4hhb_D": "length 146 > max_length 100",
    }
    limited, lim_cov = load_targets(fixture_dataset, target_set="all", max_length=100, limit=2)
    assert [t.key for t in limited] == ["1crn_A", "1ejg_A"] and lim_cov.selected == 2


def test_load_targets_skips_fewer_than_three_resolved_ca(tmp_path: Path) -> None:
    short = protein_complex_from_sequences(
        id="tiny",
        chain_ids=["A"],
        sequences=["GG"],
        atom_coords=np.zeros((8, 3), dtype=np.float32),
        atom_resolved=np.ones(8, dtype=np.bool_),
    )
    path = tmp_path / "tiny.parquet"
    pq.write_table(rows_to_table([complex_to_row(short)]), path)
    targets, coverage = load_targets(path)
    assert targets == [] and coverage.listed == 1 and coverage.selected == 0
    assert coverage.skipped == {"tiny_A": "fewer than 3 resolved CA atoms"}


def test_load_targets_streams_row_groups_without_read_table(
    fixture_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("load_targets must stream row groups, not call pq.read_table")

    monkeypatch.setattr(pq, "read_table", _boom)
    targets, coverage = load_targets(fixture_dataset, max_length=100)
    assert len(targets) == 6 and coverage.selected == 6


def test_load_targets_skips_non_protein_chains(tmp_path: Path) -> None:
    lig = MolecularComplex(
        id="lig_only",
        is_distillation=False,
        token_res_type=np.asarray([22], dtype=np.int8),
        token_mol_type=np.asarray([MolType.LIGAND], dtype=np.int8),
        token_asym_id=np.asarray([0], dtype=np.int32),
        token_entity_id=np.asarray([0], dtype=np.int32),
        token_sym_id=np.asarray([0], dtype=np.int32),
        token_residue_index=np.asarray([0], dtype=np.int32),
        token_center_atom=np.asarray([0], dtype=np.int32),
        token_rep_atom=np.asarray([0], dtype=np.int32),
        token_atom_start=np.asarray([0], dtype=np.int32),
        token_atom_count=np.asarray([1], dtype=np.int32),
        token_frame_atoms=np.zeros((1, 3), dtype=np.int32),
        token_frame_valid=np.zeros(1, dtype=np.bool_),
        token_lm_pos=np.asarray([-1], dtype=np.int32),
        atom_coords=np.zeros((1, 3), dtype=np.float32),
        atom_resolved=np.ones(1, dtype=np.bool_),
        atom_plddt=np.ones(1, dtype=np.float32),
        atom_element=np.asarray([6], dtype=np.uint8),
        atom_charge=np.zeros(1, dtype=np.int8),
        atom_name_chars=np.zeros((1, 4), dtype=np.uint8),
        atom_ref_pos=np.zeros((1, 3), dtype=np.float32),
        atom_ref_space_uid=np.zeros(1, dtype=np.int32),
        token_bonds_src=np.zeros(0, dtype=np.int32),
        token_bonds_dst=np.zeros(0, dtype=np.int32),
        atom_bonds_src=np.zeros(0, dtype=np.int32),
        atom_bonds_dst=np.zeros(0, dtype=np.int32),
        chains=[ChainInfo("L", int(MolType.LIGAND), "")],
    )
    path = tmp_path / "lig.parquet"
    pq.write_table(rows_to_table([complex_to_row(lig)]), path)
    targets, coverage = load_targets(path)
    assert targets == [] and coverage.listed == 0 and coverage.selected == 0


def test_load_targets_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_targets(tmp_path / "missing.parquet")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"limit": 0}, "limit"),
        ({"limit": -1}, "limit"),
        ({"max_length": 0}, "max_length"),
        ({"max_length": -5}, "max_length"),
    ],
)
def test_load_targets_rejects_nonpositive_bounds(
    fixture_dataset: Path, kwargs: dict[str, int], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        load_targets(fixture_dataset, **kwargs)
