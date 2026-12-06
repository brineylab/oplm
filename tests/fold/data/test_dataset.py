"""StructureDataset over self-contained Parquet files and shard directories."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader

from oplm.data import train_data_fingerprint
from oplm.data.sequence.dataset import InterleavedDataset
from oplm.fold.data.collate import collate_rows
from oplm.fold.data.complex import rows_to_table
from oplm.fold.data.dataset import StructureDataset
from tests.fold.data.conftest import STRUCTURES_PARQUET

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def single_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)


def stream(ds: StructureDataset | InterleavedDataset) -> list[tuple[str, list[int], int]]:
    """(id, crop residue indices, conformer hash) per row, so rotations are compared too."""
    return [
        (
            str(r["id"]),
            r["example"].features.residue_index[0].tolist(),
            hash(r["example"].features.ref_pos.numpy().tobytes()),
        )
        for r in ds
    ]


def test_single_file_and_sharded_dir_and_eligibility(
    fixture_dataset: Path, single_process: None
) -> None:
    # Fixtures: 1crn (46), 1ejg (46), 1jb6 (33,33), 1l2y (20), 2ds7 (51; 40 res), 4hhb (141/146)
    single = StructureDataset(STRUCTURES_PARQUET, crop_size=16)
    sharded = StructureDataset(fixture_dataset, crop_size=16)
    assert len(single) == 6 and single.total_length == 6
    assert len(sharded) == 6 and sharded.total_length == 6
    assert len(StructureDataset(fixture_dataset, max_chain_length=50)) == 4  # drops 2ds7, 4hhb
    assert len(StructureDataset(fixture_dataset, min_resolved_residues=45)) == 3  # 1crn, 1ejg, 4hhb
    assert len(StructureDataset(fixture_dataset, max_chain_length=10)) == 0
    assert list(StructureDataset(fixture_dataset, max_chain_length=10)) == []
    assert train_data_fingerprint(str(fixture_dataset))


def test_iterate_and_resume_across_empty_intermediate_row_groups(
    fixture_dataset: Path, single_process: None
) -> None:
    # min_resolved_residues=45 keeps 1crn, 1ejg (shard 0 RG 0) and 4hhb (shard 1 RG 1),
    # leaving shard 0 RG 1 and shard 1 RG 0 empty.
    ds = StructureDataset(fixture_dataset, min_resolved_residues=45, crop_size=16, seed=0)
    assert len(ds) == 3 and ds.total_length == 3
    ds.set_epoch(0)
    full = stream(ds)
    assert len(full) == 3
    for skip in (1, 2):
        resumed = StructureDataset(fixture_dataset, min_resolved_residues=45, crop_size=16, seed=0)
        resumed.set_epoch(0)
        resumed.set_resume_skip(batches_in_epoch=skip, per_rank_batch=1, num_workers=1)
        assert stream(resumed) == full[skip:]


@pytest.mark.parametrize("resolved", [[True, True, True], [True] * 20])
def test_dataset_rejects_malformed_atom_resolved_with_context(
    tmp_path: Path, resolved: list[bool]
) -> None:
    # "GA" expects 4 + 5 = 9 heavy atoms; truncated (3) and over-long (20) both raise ValueError.
    row = {
        "id": "bad",
        "is_distillation": False,
        "chain_ids": ["A"],
        "entity_ids": [0],
        "sym_ids": [0],
        "sequences": ["GA"],
        "atom_coords": [0.0] * (9 * 3),
        "atom_resolved": resolved,
        "atom_plddt": None,
    }
    bad_path = tmp_path / "bad_shard.parquet"
    pq.write_table(rows_to_table([row]), bad_path)
    with pytest.raises(ValueError, match="bad_shard.parquet"):
        StructureDataset(bad_path, crop_size=16)


def test_examples_are_seeded_single_chain_crops(
    fixture_dataset: Path, single_process: None
) -> None:
    ds = StructureDataset(fixture_dataset, crop_size=16, seed=0)
    ds.set_epoch(0)
    rows = list(ds)
    assert len(rows) == 6
    assert sorted(str(r["id"]).split("_")[0] for r in rows) == [
        "1crn",
        "1ejg",
        "1jb6",
        "1l2y",
        "2ds7",
        "4hhb",
    ]
    by_id = {
        str(r["id"]): dict(zip(r["chain_ids"], r["sequences"], strict=True))
        for r in pq.read_table(STRUCTURES_PARQUET).to_pylist()
    }
    for r in rows:
        ex = r["example"]
        f = ex.features
        entry, chain_id = ex.id.split("_")
        sequence = by_id[entry][chain_id]
        assert f.num_tokens <= 16 and f.num_chains == 1 and f.asym_id.eq(0).all()
        assert f.lm_input_ids.shape[1] == len(sequence) + 2  # LM row is the full chain
        assert ex.targets.coords.shape[1] == f.num_atoms
        starts = f.atom_to_token[0, f.atom_mask[0]]
        for token in range(f.num_tokens):  # rotated, centered conformers
            atoms = f.ref_pos[0, f.atom_mask[0]][starts == token]
            assert torch.allclose(atoms.mean(0), torch.zeros(3), atol=1e-4)
    hhb = next(r for r in rows if str(r["id"]).startswith("4hhb"))
    assert hhb["example"].features.lm_input_ids.shape[1] in (143, 148)
    again = StructureDataset(fixture_dataset, crop_size=16, seed=0)
    again.set_epoch(0)
    assert stream(again) == stream(ds)
    ds.set_epoch(1)
    assert stream(ds) != stream(again)
    other = StructureDataset(fixture_dataset, crop_size=16, seed=1)
    other.set_epoch(0)
    assert stream(other) != stream(again)


@pytest.mark.parametrize("skip", [0, 1, 2, 5])
def test_resumed_stream_is_baseline_suffix(
    fixture_dataset: Path, single_process: None, skip: int
) -> None:
    baseline = StructureDataset(fixture_dataset, crop_size=16, seed=3)
    baseline.set_epoch(2)
    expected = stream(baseline)
    assert len(expected) == 6
    resumed = StructureDataset(fixture_dataset, crop_size=16, seed=3)
    resumed.set_epoch(2)
    resumed.set_resume_skip(batches_in_epoch=skip, per_rank_batch=1, num_workers=1)
    assert stream(resumed) == expected[skip:]
    resumed.clear_resume_skip()
    assert stream(resumed) == expected


def test_drop_remainder_forwards_to_base_class(
    fixture_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 5 eligible rows across 2 ranks -> drop_remainder gives 2 rows per rank (4 total)
    ds = StructureDataset(fixture_dataset, max_chain_length=100, drop_remainder=True, crop_size=16)
    assert len(ds) == 5
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    r0 = [r["id"] for r in ds]
    monkeypatch.setenv("RANK", "1")
    r1 = [r["id"] for r in ds]
    assert len(r0) == 2 and len(r1) == 2 and set(r0).isdisjoint(r1)


def test_resume_with_two_dataloader_workers_matches_batch_suffix(fixture_dataset: Path) -> None:
    collate = partial(collate_rows, crop_size=16)

    def loader(ds: StructureDataset) -> DataLoader:
        return DataLoader(
            ds, batch_size=1, collate_fn=collate, num_workers=2, persistent_workers=False
        )

    def batches(ds: StructureDataset) -> list[tuple[list[str], list[int]]]:
        return [(b.ids, b.features.residue_index[0].tolist()) for b in loader(ds)]

    baseline = StructureDataset(fixture_dataset, crop_size=16, seed=0)
    baseline.set_epoch(0)
    expected = batches(baseline)
    assert len(expected) == 6
    k = 2
    resumed = StructureDataset(fixture_dataset, crop_size=16, seed=0)
    resumed.set_epoch(0)
    resumed.set_resume_skip(batches_in_epoch=k, per_rank_batch=1, num_workers=2)
    assert batches(resumed) == expected[k:]


def test_interleaved_sources_resume(
    fixture_dataset: Path, fixture_eval_cameo: Path, single_process: None
) -> None:
    def mix() -> InterleavedDataset:
        a = StructureDataset(fixture_dataset, crop_size=16, seed=0)
        b = StructureDataset(fixture_eval_cameo, crop_size=16, seed=0)
        return InterleavedDataset([a, b], [0.7, 0.3], num_samples=8, seed=0)

    baseline = mix()
    baseline.set_epoch(0)
    expected = stream(baseline)
    assert len(expected) == 8
    resumed = mix()
    resumed.set_epoch(0)
    resumed.set_resume_skip(batches_in_epoch=3, per_rank_batch=1, num_workers=1)
    assert stream(resumed) == expected[3:]


def test_empty_directory_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no parquet shards"):
        StructureDataset(empty)


def test_refill_epoch_seed_produces_distinct_crops_and_rotations(
    tmp_path: Path, single_process: None
) -> None:
    """Refilling a small StructureDataset under InterleavedDataset varies crop/rotation per pass."""
    # Single 4hhb row (2 chains, 141/146 residues -> many distinct 16-res crops and rotations).
    rows = [r for r in pq.read_table(STRUCTURES_PARQUET).to_pylist() if r["id"] == "4hhb"]
    one_row_path = tmp_path / "one.parquet"
    pq.write_table(rows_to_table(rows), one_row_path)

    def make_mix() -> InterleavedDataset:
        src = StructureDataset(one_row_path, crop_size=16, seed=0)
        return InterleavedDataset([src], [1.0], num_samples=8, seed=0, reshuffle_on_refill=True)

    mixed = make_mix()
    mixed.set_epoch(0)
    full = [(row_id, tuple(res_idx), h) for row_id, res_idx, h in stream(mixed)]
    assert len(full) == 8
    # Each refill pass gets a distinct epoch_seed, so crops/rotations must not all repeat.
    assert len(set(full)) == 8

    resumed = make_mix()
    resumed.set_epoch(0)
    resumed.set_resume_skip(batches_in_epoch=3, per_rank_batch=1, num_workers=1)
    suffix = [(row_id, tuple(res_idx), h) for row_id, res_idx, h in stream(resumed)]
    assert suffix == full[3:]
