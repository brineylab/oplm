"""Tests for zero-copy ``structure_view_v1`` sidecar views and ``StructureDataset`` view mode."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from torch.utils.data import DataLoader

from oplm.data import train_data_fingerprint
from oplm.data.sequence.dataset import InterleavedDataset
from oplm.fold.data.ccd import PROTEIN_1TO3, ReferenceConformers
from oplm.fold.data.collate import collate_rows
from oplm.fold.data.complex import rows_to_table
from oplm.fold.data.dataset import StructureDataset
from oplm.fold.data.views import (
    compute_shards_fingerprint,
    is_view_parquet,
    materialize_view_flat,
    resolve_view_shards,
    write_view,
)
from tests.fold.data.conftest import STRUCTURES_PARQUET

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def single_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)


def _row_chain_stats(
    row: dict[str, Any], atom_counts: dict[str, int], unk_atoms: int
) -> tuple[list[int], list[int]]:
    resolved = np.asarray(row["atom_resolved"], dtype=np.bool_)
    lengths: list[int] = []
    res_counts: list[int] = []
    offset = 0
    for seq in row["sequences"]:
        counts = np.fromiter(
            (atom_counts.get(ch, unk_atoms) for ch in seq), dtype=np.int64, count=len(seq)
        )
        n_atoms = int(counts.sum())
        starts = np.cumsum(counts) - counts
        n_res = int(
            (np.add.reduceat(resolved[offset : offset + n_atoms].astype(np.int8), starts) > 0).sum()
        )
        lengths.append(len(seq))
        res_counts.append(n_res)
        offset += n_atoms
    return lengths, res_counts


def _build_corpus(tmp_path: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Create a 2-shard corpus dir with 2 row groups total plus an extra provenance col."""
    raw = pq.read_table(STRUCTURES_PARQUET).to_pylist()
    shards_dir = tmp_path / "corpus" / "shards"
    shards_dir.mkdir(parents=True)
    # Shard 0: 4 rows (1crn, 1ejg, 1jb6, 1l2y); Shard 1: 2 rows (2ds7, 4hhb).
    for shard_idx, chunk in enumerate((raw[:4], raw[4:])):
        tbl = rows_to_table(chunk)
        prov = pa.array([f"p{shard_idx}_{i}" for i in range(len(chunk))])
        tbl = tbl.append_column("extra_prov", prov)
        pq.write_table(tbl, shards_dir / f"shard-{shard_idx:05d}.parquet", row_group_size=4)
    return shards_dir, raw


def _stream(ds: StructureDataset | InterleavedDataset) -> list[tuple[str, list[int], int]]:
    return [
        (
            str(r["id"]),
            r["example"].features.residue_index[0].tolist(),
            hash(r["example"].features.ref_pos.numpy().tobytes()),
        )
        for r in ds
    ]


def test_is_view_parquet_and_flat_matches_direct(tmp_path: Path, single_process: None) -> None:
    shards_dir, raw = _build_corpus(tmp_path)
    table = ReferenceConformers.load()
    atom_counts = {letter: table[code].num_atoms for letter, code in PROTEIN_1TO3.items()}
    unk_atoms = table["UNK"].num_atoms

    assert not is_view_parquet(STRUCTURES_PARQUET)
    assert not is_view_parquet(shards_dir)

    units = []
    for shard_idx, chunk in enumerate((raw[:4], raw[4:])):
        stats = [_row_chain_stats(r, atom_counts, unk_atoms) for r in chunk]
        units.append(
            {
                "shard_idx": shard_idx,
                "rg_idx": 0,
                "rg_offset": 0,
                "local_rows": list(range(len(chunk))),
                "chain_lengths": [s[0] for s in stats],
                "chain_resolved": [s[1] for s in stats],
                "cluster_offsets": list(range(len(chunk) + 1)),
            }
        )
    view_path = tmp_path / "corpus" / "views" / "flat.parquet"
    write_view(units, view_path, shards_dir=shards_dir, extra_metadata={"view_name": "flat"})

    assert is_view_parquet(view_path)
    assert len(resolve_view_shards(view_path, verify_fingerprint=True)) == 2

    direct = StructureDataset(shards_dir, crop_size=16, seed=7)
    via_view = StructureDataset(view_path, crop_size=16, seed=7)
    assert len(via_view) == len(direct) == 6
    direct.set_epoch(2)
    via_view.set_epoch(2)
    assert _stream(via_view) == _stream(direct)


def test_uniform_and_nested_cluster_views_redraw_and_resume(
    tmp_path: Path, single_process: None
) -> None:
    shards_dir, raw = _build_corpus(tmp_path)
    table = ReferenceConformers.load()
    atom_counts = {letter: table[code].num_atoms for letter, code in PROTEIN_1TO3.items()}
    unk_atoms = table["UNK"].num_atoms

    stats0 = [_row_chain_stats(r, atom_counts, unk_atoms) for r in raw[:4]]
    stats1 = [_row_chain_stats(r, atom_counts, unk_atoms) for r in raw[4:]]

    # Shard 0 has 1 cluster of 4 members split into 2 subclusters ([0, 1], [2, 3]).
    # Shard 1 has 1 cluster of 2 members in 2 subclusters ([0], [1]).
    nested_units = [
        {
            "shard_idx": 0,
            "rg_idx": 0,
            "rg_offset": 0,
            "local_rows": [0, 1, 2, 3],
            "chain_lengths": [s[0] for s in stats0],
            "chain_resolved": [s[1] for s in stats0],
            "cluster_offsets": [0, 4],
            "cluster_sub_offsets": [0, 2],
            "subcluster_offsets": [0, 2, 4],
        },
        {
            "shard_idx": 1,
            "rg_idx": 0,
            "rg_offset": 0,
            "local_rows": [0, 1],
            "chain_lengths": [s[0] for s in stats1],
            "chain_resolved": [s[1] for s in stats1],
            "cluster_offsets": [0, 2],
            "cluster_sub_offsets": [0, 1, 2][:2] if False else [0, 2],
            "subcluster_offsets": [0, 1, 2],
        },
    ]
    nested_view = tmp_path / "corpus" / "views" / "nested.parquet"
    write_view(nested_units, nested_view, shards_dir=shards_dir)

    ds = StructureDataset(nested_view, crop_size=16, seed=0)
    assert len(ds) == 2  # 1 logical cluster draw per shard

    seen_entries: set[str] = set()
    for ep in range(25):
        ds.set_epoch(ep)
        rows = list(ds)
        assert len(rows) == 2
        seen_entries.update(str(r["id"]).split("_")[0] for r in rows)
    # Across 25 epochs, nested redraws must visit multiple members of both clusters.
    assert len(seen_entries) >= 5

    # Exact resume on single worker and 2 DataLoader workers.
    baseline = StructureDataset(nested_view, crop_size=16, seed=5)
    baseline.set_epoch(3)
    expected = _stream(baseline)
    resumed = StructureDataset(nested_view, crop_size=16, seed=5)
    resumed.set_epoch(3)
    resumed.set_resume_skip(batches_in_epoch=1, per_rank_batch=1, num_workers=1)
    assert _stream(resumed) == expected[1:]

    collate = partial(collate_rows, crop_size=16)
    dl_base = DataLoader(
        StructureDataset(nested_view, crop_size=16, seed=5),
        batch_size=1,
        collate_fn=collate,
        num_workers=2,
        persistent_workers=False,
    )
    base_ids = [b.ids for b in dl_base]
    ds_res = StructureDataset(nested_view, crop_size=16, seed=5)
    ds_res.set_resume_skip(batches_in_epoch=1, per_rank_batch=1, num_workers=2)
    dl_res = DataLoader(
        ds_res, batch_size=1, collate_fn=collate, num_workers=2, persistent_workers=False
    )
    assert [b.ids for b in dl_res] == base_ids[1:]

    # InterleavedDataset refill redraws distinct members/crops across refill passes.
    mixed = InterleavedDataset(
        [StructureDataset(nested_view, crop_size=16, seed=0)],
        [1.0],
        num_samples=10,
        seed=0,
        reshuffle_on_refill=True,
    )
    mixed.set_epoch(0)
    refill_ids = [str(r["id"]).split("_")[0] for r in mixed]
    assert len(refill_ids) == 10 and len(set(refill_ids)) >= 3


def test_dynamic_chain_length_pruning_and_multi_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shards_dir, raw = _build_corpus(tmp_path)
    table = ReferenceConformers.load()
    atom_counts = {letter: table[code].num_atoms for letter, code in PROTEIN_1TO3.items()}
    unk_atoms = table["UNK"].num_atoms
    stats0 = [_row_chain_stats(r, atom_counts, unk_atoms) for r in raw[:4]]
    stats1 = [_row_chain_stats(r, atom_counts, unk_atoms) for r in raw[4:]]

    # Shard 1 has 2ds7 (51 aa) and 4hhb (141/146 aa): max_chain_length=50 drops the entire cluster!
    units = [
        {
            "shard_idx": 0,
            "rg_idx": 0,
            "rg_offset": 0,
            "local_rows": [0, 1, 2, 3],
            "chain_lengths": [s[0] for s in stats0],
            "chain_resolved": [s[1] for s in stats0],
            "cluster_offsets": [0, 2, 4],
            "cluster_sub_offsets": [0, 1, 2],
            "subcluster_offsets": [0, 2, 4],
        },
        {
            "shard_idx": 1,
            "rg_idx": 0,
            "rg_offset": 0,
            "local_rows": [0, 1],
            "chain_lengths": [s[0] for s in stats1],
            "chain_resolved": [s[1] for s in stats1],
            "cluster_offsets": [0, 2],
            "cluster_sub_offsets": [0, 2],
            "subcluster_offsets": [0, 1, 2],
        },
    ]
    view_path = tmp_path / "corpus" / "views" / "pruned.parquet"
    write_view(units, view_path, shards_dir=shards_dir)

    ds = StructureDataset(view_path, max_chain_length=50, crop_size=16, drop_remainder=True)
    assert len(ds) == 2  # Shard 1 cluster dropped; 2 clusters survive in Shard 0

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    r0 = [r["id"] for r in ds]
    monkeypatch.setenv("RANK", "1")
    r1 = [r["id"] for r in ds]
    assert len(r0) == 1 and len(r1) == 1 and set(r0).isdisjoint(r1)


def test_fingerprint_sensitivity_and_materialize_roundtrip(
    tmp_path: Path, single_process: None
) -> None:
    shards_dir, raw = _build_corpus(tmp_path)
    table = ReferenceConformers.load()
    atom_counts = {letter: table[code].num_atoms for letter, code in PROTEIN_1TO3.items()}
    unk_atoms = table["UNK"].num_atoms
    stats0 = [_row_chain_stats(r, atom_counts, unk_atoms) for r in raw[:4]]

    units = [
        {
            "shard_idx": 0,
            "rg_idx": 0,
            "rg_offset": 0,
            "local_rows": [0, 2],
            "chain_lengths": [stats0[0][0], stats0[2][0]],
            "chain_resolved": [stats0[0][1], stats0[2][1]],
            "cluster_offsets": [0, 1, 2],
        }
    ]
    view_a = tmp_path / "corpus" / "views" / "a.parquet"
    view_b = tmp_path / "corpus" / "views" / "b.parquet"
    write_view(units, view_a, shards_dir=shards_dir, extra_metadata={"view": "a"})
    write_view(units, view_b, shards_dir=shards_dir, extra_metadata={"view": "b"})
    assert train_data_fingerprint(str(view_a)) != train_data_fingerprint(str(view_b))

    mat_dir = tmp_path / "materialized"
    summary = materialize_view_flat(view_a, mat_dir, rows_per_shard=1, row_group_size=1)
    assert summary == {"rows": 2, "shards": 2, "units": 1}
    mat_ds = StructureDataset(mat_dir, crop_size=16, seed=0)
    assert len(mat_ds) == 2
    assert sorted(str(r["id"]).split("_")[0] for r in mat_ds) == ["1crn", "1jb6"]

    # Mutating a shard invalidates verify_fingerprint=True.
    shards = sorted(shards_dir.glob("*.parquet"))
    fp_before = compute_shards_fingerprint(shards)
    pq.write_table(rows_to_table(raw[:3]), shards[0], row_group_size=3)
    assert compute_shards_fingerprint(shards) != fp_before
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        resolve_view_shards(view_a, verify_fingerprint=True)
