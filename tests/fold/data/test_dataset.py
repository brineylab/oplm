"""StructureDataset over self-contained Parquet files and shard directories."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader

from oplm.config import FoldRunConfig
from oplm.data import train_data_fingerprint
from oplm.data.sequence.dataset import InterleavedDataset
from oplm.fold.data.collate import collate_rows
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


def test_structure_dataset_init_reads_footers_only(
    fixture_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("StructureDataset.__init__ must not read row groups")

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", _boom)
    ds = StructureDataset(fixture_dataset, crop_size=128)
    assert len(ds) == 6 and ds.total_length == 6


def test_single_file_and_sharded_dir(fixture_dataset: Path, single_process: None) -> None:
    # Fixtures: 1crn (46), 1ejg (46), 1jb6 (33,33), 1l2y (20), 2ds7 (51; 40 res), 4hhb (141/146)
    single = StructureDataset(STRUCTURES_PARQUET, crop_size=16)
    sharded = StructureDataset(fixture_dataset, crop_size=16)
    assert len(single) == 6 and single.total_length == 6
    assert len(sharded) == 6 and sharded.total_length == 6
    assert train_data_fingerprint(str(fixture_dataset))


def test_long_chains_windowed_not_dropped(fixture_dataset: Path, single_process: None) -> None:
    # max_chain_length=50 keeps all 6 entries and windows LM rows on 2ds7 (51) and 4hhb (141/146).
    # Contiguous crops span <= 16 <= 50 residues per chain, so every protein token maps in-window.
    ds = StructureDataset(
        fixture_dataset,
        crop_size=16,
        contiguous_prob=1.0,
        spatial_prob=0.0,
        interface_prob=0.0,
        max_chain_length=50,
        seed=0,
    )
    assert len(ds) == 6 and ds.total_length == 6
    ds.set_epoch(0)
    rows = list(ds)
    assert len(rows) == 6
    for r in rows:
        f = r["example"].features
        assert f.lm_input_ids.shape[1] <= 52  # BOS + 50 + EOS
        valid = f.token_mask & (f.mol_type == 0)
        assert (f.lm_positions[valid] >= 1).all()
        assert (f.lm_positions[valid] <= f.lm_input_ids.shape[1] - 2).all()

    # Spatial crops can span > max_chain_length on a folded chain; out-of-window tokens map to 0.
    ds_spatial = StructureDataset(fixture_dataset, crop_size=16, max_chain_length=50, seed=0)
    ds_spatial.set_epoch(0)
    for r in ds_spatial:
        f = r["example"].features
        assert f.lm_input_ids.shape[1] <= 52
        valid = f.token_mask & (f.mol_type == 0)
        assert (f.lm_positions[valid] >= 0).all()
        assert (f.lm_positions[valid] <= f.lm_input_ids.shape[1] - 2).all()


def test_examples_are_seeded_complex_crops(fixture_dataset: Path, single_process: None) -> None:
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
        str(r["id"]): dict(zip(r["chain_ids"], r["protein_sequences"], strict=True))
        for r in pq.read_table(STRUCTURES_PARQUET).to_pylist()
    }
    for r in rows:
        ex = r["example"]
        f = ex.features
        parts = ex.id.split("_")
        entry, chain_ids = parts[0], parts[1:]
        assert f.chain_ids == chain_ids
        assert f.num_tokens <= 16 and f.num_chains == len(chain_ids)
        assert f.lm_input_ids.shape[1] == max(len(by_id[entry][cid]) for cid in chain_ids) + 2
        assert ex.targets.coords.shape[1] == f.num_atoms
        starts = f.atom_to_token[0, f.atom_mask[0]]
        for token in range(f.num_tokens):  # rotated, centered conformers
            atoms = f.ref_pos[0, f.atom_mask[0]][starts == token]
            assert torch.allclose(atoms.mean(0), torch.zeros(3), atol=1e-4)
        if entry in ("1crn", "1ejg", "1l2y", "2ds7"):
            assert f.num_chains == 1 and f.asym_id.eq(0).all()
            assert ex.targets.homomer_refs == [None]
        elif entry in ("1jb6", "4hhb"):
            assert ex.targets.homomer_refs[0] is not None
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


def test_structure_dataset_interface_crops_multichain_and_enforces_atom_budget(
    tmp_path: Path, single_process: None
) -> None:
    table = pq.read_table(STRUCTURES_PARQUET)
    hhb_path = tmp_path / "hhb.parquet"
    pq.write_table(table.slice(5, 1), hhb_path)
    ds = StructureDataset(
        hhb_path,
        crop_size=64,
        contiguous_prob=0.0,
        spatial_prob=0.0,
        interface_prob=1.0,
        atoms_per_token_budget=12,
        seed=0,
    )
    ds.set_epoch(0)
    row = next(iter(ds))
    ex = row["example"]
    f = ex.features
    assert f.num_tokens <= 64
    assert int(f.atom_mask.sum()) <= -(-12 * 64 // 32) * 32
    assert f.num_chains >= 2
    assert ex.targets.homomer_refs[0] is not None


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
    # 6 rows across 4 ranks -> drop_remainder gives 1 row per rank (4 total, 2 dropped).
    ds = StructureDataset(fixture_dataset, drop_remainder=True, crop_size=16)
    assert len(ds) == 6
    monkeypatch.setenv("WORLD_SIZE", "4")
    seen: list[str] = []
    for rank in range(4):
        monkeypatch.setenv("RANK", str(rank))
        part = [str(r["id"]) for r in ds]
        assert len(part) == 1
        seen.extend(part)
    assert len(set(seen)) == 4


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


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"crop_size": 0}, "crop_size"),
        ({"crop_size": -4}, "crop_size"),
        ({"crop_size": True}, "crop_size"),
        ({"atoms_per_token_budget": 0}, "atoms_per_token_budget"),
        ({"atoms_per_token_budget": False}, "atoms_per_token_budget"),
        ({"atom_pad_multiple": 0}, "atom_pad_multiple"),
        ({"atom_pad_multiple": True}, "atom_pad_multiple"),
        ({"max_chain_length": 0}, "max_chain_length"),
        ({"max_chain_length": -1}, "max_chain_length"),
        ({"max_chain_length": True}, "max_chain_length"),
        ({"contiguous_prob": -0.1}, "contiguous_prob"),
        ({"contiguous_prob": 1.1}, "contiguous_prob"),
        ({"contiguous_prob": float("nan")}, "contiguous_prob"),
        ({"contiguous_prob": float("inf")}, "contiguous_prob"),
        ({"contiguous_prob": True}, "contiguous_prob"),
        ({"spatial_prob": -0.1}, "spatial_prob"),
        ({"spatial_prob": 1.1}, "spatial_prob"),
        ({"interface_prob": -0.1}, "interface_prob"),
        ({"interface_prob": 1.1}, "interface_prob"),
        (
            {"contiguous_prob": 0.0, "spatial_prob": 0.0, "interface_prob": 0.0},
            "sum to > 0",
        ),
    ],
)
def test_structure_dataset_validates_args_eagerly(
    tmp_path: Path, kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        StructureDataset(tmp_path, **kwargs)  # ty: ignore[invalid-argument-type]


def test_refill_epoch_seed_produces_distinct_crops_and_rotations(
    tmp_path: Path, single_process: None
) -> None:
    """Refilling a small StructureDataset under InterleavedDataset varies crop/rotation per pass."""
    # Single 4hhb row (4 chains, 141/146 residues -> many distinct 16-res crops and rotations).
    table = pq.read_table(STRUCTURES_PARQUET)
    one_row_path = tmp_path / "one.parquet"
    pq.write_table(table.slice(5, 1), one_row_path)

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


def _repeat_row_table(base_row: pa.Table, count: int) -> pa.Table:
    """Build a ``count``-row table repeating ``base_row`` with distinct underscore-free IDs."""
    cols: dict[str, pa.Array] = {}
    for name in base_row.schema.names:
        if name == "id":
            cols[name] = pa.array([f"row{i:02d}" for i in range(count)], type=pa.string())
        else:
            vals = base_row.column(name).to_pylist() * count
            cols[name] = pa.array(vals, type=base_row.schema.field(name).type)
    return pa.table(cols, schema=base_row.schema)


def test_column_projection_skips_extra_provenance_columns(
    tmp_path: Path, single_process: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = pq.read_table(STRUCTURES_PARQUET)
    table = table.append_column(
        "provenance_blob", pa.array(["extra"] * table.num_rows, type=pa.string())
    )
    shard = tmp_path / "with_prov.parquet"
    pq.write_table(table, shard, row_group_size=3)

    requested_columns: list[object] = []
    orig_read_rg = pq.ParquetFile.read_row_group

    def _spy(self: pq.ParquetFile, *args: object, **kwargs: object) -> pa.Table:
        requested_columns.append(kwargs.get("columns"))
        return orig_read_rg(self, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", _spy)
    ds = StructureDataset(shard, crop_size=16, seed=0)
    ds.set_epoch(0)
    rows = list(ds)
    assert len(rows) == 6
    assert requested_columns
    for cols in requested_columns:
        assert cols is not None
        assert "provenance_blob" not in cols  # ty: ignore[unsupported-operator]
    for r in rows:
        assert r["example"].features.num_tokens > 0


def test_sampling_weight_exact_marginal_resume_and_decorrelation(
    tmp_path: Path, single_process: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = pq.read_table(STRUCTURES_PARQUET).slice(5, 1)  # 4hhb (4 chains, many distinct crops)
    table = _repeat_row_table(base, 16)
    weights = [1.0] + [0.05] * 15
    table = table.append_column("sampling_weight", pa.array(weights, type=pa.float64()))
    shard = tmp_path / "weighted.parquet"
    pq.write_table(table, shard, row_group_size=16)

    ds = StructureDataset(shard, crop_size=16, seed=7)
    row0_draws = 0
    total_draws = 0
    saw_multi_row0 = False
    for epoch in range(40):
        ds.set_epoch(epoch)
        epoch_rows = stream(ds)
        assert len(epoch_rows) == 16
        row0_variants = [
            (tuple(res_idx), conf_hash)
            for rid, res_idx, conf_hash in epoch_rows
            if rid.startswith("row00_")
        ]
        row0_draws += len(row0_variants)
        total_draws += len(epoch_rows)
        if len(row0_variants) >= 2:
            saw_multi_row0 = True
            assert len(set(row0_variants)) == len(row0_variants)

    expected_share = 1.0 / sum(weights)  # 1.0 / 1.75 ≈ 0.5714
    assert saw_multi_row0
    assert abs((row0_draws / total_draws) - expected_share) <= 0.05

    # drop_remainder=True across 2 simulated ranks yields identical counts (8 each).
    ds_drop = StructureDataset(shard, crop_size=16, seed=7, drop_remainder=True)
    ds_drop.set_epoch(0)
    monkeypatch.setenv("WORLD_SIZE", "2")
    rank_counts: list[int] = []
    for rank in range(2):
        monkeypatch.setenv("RANK", str(rank))
        rank_counts.append(len(list(ds_drop)))
    assert rank_counts == [8, 8]
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    # set_resume_skip(batches_in_epoch=2, per_rank_batch=2, num_workers=1) == stream[4:].
    baseline = StructureDataset(shard, crop_size=16, seed=7)
    baseline.set_epoch(3)
    expected = stream(baseline)
    resumed = StructureDataset(shard, crop_size=16, seed=7)
    resumed.set_epoch(3)
    resumed.set_resume_skip(batches_in_epoch=2, per_rank_batch=2, num_workers=1)
    assert stream(resumed) == expected[4:]

    # use_sampling_weights=False reverts to exact 1-each uniform sampling.
    ds_unif = StructureDataset(shard, crop_size=16, seed=7, use_sampling_weights=False)
    ds_unif.set_epoch(0)
    unif_ids = sorted(rid.split("_")[0] for rid, _, _ in stream(ds_unif))
    assert unif_ids == [f"row{i:02d}" for i in range(16)]


def test_sampling_weight_degenerate_all_zero_and_nan_falls_back_uniform(
    tmp_path: Path, single_process: None
) -> None:
    table = pq.read_table(STRUCTURES_PARQUET)
    bad_weights = [0.0, float("nan"), -1.0, 0.0, 0.0, 0.0]
    table = table.append_column("sampling_weight", pa.array(bad_weights, type=pa.float64()))
    shard = tmp_path / "degenerate.parquet"
    pq.write_table(table, shard, row_group_size=6)

    ds = StructureDataset(shard, crop_size=16, seed=0)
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


def test_fold_run_config_validates_use_sampling_weights() -> None:
    assert FoldRunConfig().use_sampling_weights is True
    assert FoldRunConfig(use_sampling_weights=False).use_sampling_weights is False
    with pytest.raises(ValueError, match="use_sampling_weights"):
        FoldRunConfig(use_sampling_weights=1)  # ty: ignore[invalid-argument-type]
