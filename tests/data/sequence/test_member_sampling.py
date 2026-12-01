"""Tests for phase-2 member sampling in :class:`ShardedProteinDataset`.

With ``sample_members`` each served cluster row yields one member, chosen by a pure hash of
``(pass seed, shard index, row index)``, so cursors, reshards and topologies are untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import oplm.data.sequence.dataset as dataset_mod
from oplm.data.sequence.dataset import (
    MEMBER_IDS_COLUMN,
    MEMBER_SEQUENCES_COLUMN,
    SUBCLUSTER_OFFSETS_COLUMN,
    SUBCLUSTER_REP_IDS_COLUMN,
    SUBCLUSTER_REP_SEQUENCES_COLUMN,
    Reshard,
    ShardedProteinDataset,
    _member_index,
)

if TYPE_CHECKING:
    from pathlib import Path

# Two shards of clusters with 1, 3 and 5 members; the representative is member 0.
_SIZES = [[1, 3, 5], [5, 3, 1]]


def _write(tmp_path: Path) -> Path:
    d = tmp_path / "clusters"
    d.mkdir()
    for s, sizes in enumerate(_SIZES):
        reps, seqs, mids, mseqs = [], [], [], []
        for c, n in enumerate(sizes):
            ids = [f"s{s}c{c}m{j}" for j in range(n)]
            ms = ["ACDEFGHIKL"[: 3 + j] + "A" * c for j in range(n)]
            reps.append(ids[0])
            seqs.append(ms[0])
            mids.append(ids)
            mseqs.append(ms)
        table = pa.table(
            {
                "sequence_id": reps,
                "sequence": seqs,
                MEMBER_IDS_COLUMN: mids,
                MEMBER_SEQUENCES_COLUMN: mseqs,
            }
        )
        pq.write_table(table, d / f"shard-{s}.parquet")
    return d


def _rows(
    ds: ShardedProteinDataset, rank: int = 0, world: int = 1, pass_index: int = 0
) -> list[dict[str, object]]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dataset_mod, "_resolve_distributed_context", lambda: (rank, world, 0, 1))
        return list(ds._iter_pass(pass_index))


def _by_cluster(rows: list[dict[str, object]]) -> dict[str, str]:
    """Physical row (cluster) -> served member id."""
    return {str(r["sequence_id"]).rsplit("m", 1)[0]: str(r["sequence_id"]) for r in rows}


def test_flag_off_is_unchanged(tmp_path: Path) -> None:
    d = _write(tmp_path)
    rows = _rows(ShardedProteinDataset(d, seed=3))
    assert len(rows) == 6
    assert all(set(r) == {"sequence_id", "sequence"} for r in rows)
    assert all(str(r["sequence_id"]).endswith("m0") for r in rows)


def test_member_rows_come_from_their_cluster(tmp_path: Path) -> None:
    d = _write(tmp_path)
    for row in _rows(ShardedProteinDataset(d, seed=3, sample_members=True)):
        cluster = str(row["sequence_id"]).rsplit("m", 1)[0]
        n = _SIZES[int(cluster[1])][int(cluster[3])]
        j = int(str(row["sequence_id"]).rsplit("m", 1)[1])
        assert j < n
        assert row["sequence"] == "ACDEFGHIKL"[: 3 + j] + "A" * int(cluster[3])


def test_singleton_yields_representative(tmp_path: Path) -> None:
    d = _write(tmp_path)
    rows = _rows(ShardedProteinDataset(d, sample_members=True))
    singles = [r for r in rows if str(r["sequence_id"]).startswith(("s0c0", "s1c2"))]
    assert len(singles) == 2
    assert all(str(r["sequence_id"]).endswith("m0") for r in singles)


def _served(ds: ShardedProteinDataset, world: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for rank in range(world):
        for r in _rows(ds, rank, world):
            sid = str(r["sequence_id"])
            out[sid.rsplit("m", 1)[0]] = sid
    return out


def test_same_member_across_topologies(tmp_path: Path) -> None:
    d = _write(tmp_path)
    ds = ShardedProteinDataset(d, seed=5, sample_members=True)
    one = _served(ds, 1)
    assert len(one) == 6
    assert _served(ds, 2) == one
    assert _served(ds, 3) == one


def test_members_change_across_epochs(tmp_path: Path) -> None:
    d = _write(tmp_path)
    ds = ShardedProteinDataset(d, sample_members=True)
    seen = set()
    for epoch in range(10):
        ds.set_epoch(epoch)
        seen |= {
            str(r["sequence_id"]) for r in _rows(ds) if str(r["sequence_id"]).startswith("s0c2")
        }
    assert len(seen) > 1


def test_resume_and_reshard_serve_the_same_member(tmp_path: Path) -> None:
    d = _write(tmp_path)
    ds = ShardedProteinDataset(d, seed=7, sample_members=True)
    fresh = _rows(ds)
    ds.set_resume_rows([2])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dataset_mod, "_resolve_distributed_context", lambda: (0, 1, 0, 1))
        resumed = list(ds)
    assert resumed == fresh[2:]
    ds.clear_resume_skip()
    ds.set_reshards([Reshard(stride=2, epochs=[0, 0], rows=[1, 2])])
    layered = _by_cluster(_rows(ds))
    assert 0 < len(layered) < len(fresh)
    full = _by_cluster(fresh)
    assert all(full[c] == m for c, m in layered.items())


def test_refill_pass_redraws_members(tmp_path: Path) -> None:
    d = _write(tmp_path)
    ds = ShardedProteinDataset(d, sample_members=True)
    seen = {_by_cluster(_rows(ds, pass_index=p))["s0c2"] for p in range(10)}
    assert len(seen) > 1


def test_member_choice_is_uniform() -> None:
    counts = [0, 0, 0]
    for shard in range(300):
        for row in range(100):
            counts[_member_index(12345, shard, row, 3)] += 1
    assert all(abs(c - 10_000) < 300 for c in counts)


def test_missing_member_columns_raise(tmp_path: Path) -> None:
    pq.write_table(pa.table({"sequence_id": ["a"], "sequence": ["AC"]}), tmp_path / "x.parquet")
    with pytest.raises(ValueError, match=MEMBER_IDS_COLUMN):
        ShardedProteinDataset(tmp_path, sample_members=True)


def test_masking_weights_with_members_raise(tmp_path: Path) -> None:
    d = _write(tmp_path)
    with pytest.raises(ValueError, match="masking"):
        ShardedProteinDataset(d, sample_members=True, load_masking_weights=True)


@pytest.mark.parametrize(
    ("ids", "seqs"),
    [(["a", "b"], ["AC", "AD", "AE"]), ([], []), (["a"], None)],
    ids=["mismatch", "empty", "null-seqs"],
)
def test_mismatched_member_lists_raise(
    tmp_path: Path, ids: list[str], seqs: list[str] | None
) -> None:
    table = pa.table(
        {
            "sequence_id": ["r0", "r1"],
            "sequence": ["AC", "AC"],
            MEMBER_IDS_COLUMN: pa.array([["r0"], ids], type=pa.list_(pa.string())),
            MEMBER_SEQUENCES_COLUMN: pa.array([["AC"], seqs], type=pa.list_(pa.string())),
        }
    )
    path = tmp_path / "bad.parquet"
    pq.write_table(table, path)
    ds = ShardedProteinDataset(path, shuffle_rows=False, sample_members=True)
    with pytest.raises(ValueError, match=r"bad\.parquet.*row 1"):
        _rows(ds)


# One 50% cluster: subcluster 0 has 1 member, subcluster 1 has 9 (offsets [0, 1, 10]).
_SUB_IDS = [f"k{0 if j == 0 else 1}m{j}" for j in range(10)]


def _write_subclusters(tmp_path: Path, offsets: list[list[int]] | None = None) -> Path:
    d = tmp_path / "sub"
    d.mkdir()
    n_rows = 400
    table = pa.table(
        {
            "sequence_id": [f"r{i}" for i in range(n_rows)],
            "sequence": ["AC"] * n_rows,
            MEMBER_IDS_COLUMN: [_SUB_IDS] * n_rows,
            MEMBER_SEQUENCES_COLUMN: [["AC" * (j + 1) for j in range(10)]] * n_rows,
            SUBCLUSTER_OFFSETS_COLUMN: offsets or [[0, 1, 10]] * n_rows,
        }
    )
    pq.write_table(table, d / "shard-0.parquet")
    return d


def test_subcluster_mode_is_uniform_over_subclusters(tmp_path: Path) -> None:
    rows = _rows(ShardedProteinDataset(_write_subclusters(tmp_path), sample_members="subcluster"))
    assert len(rows) == 400
    singleton = sum(r["sequence_id"] == "k0m0" for r in rows)
    assert 160 < singleton < 240  # ~1/2, vs ~1/10 under uniform member sampling
    big = {r["sequence_id"] for r in rows} - {"k0m0"}
    assert len(big) == 9  # every member of the big subcluster gets drawn
    for r in rows:
        j = _SUB_IDS.index(str(r["sequence_id"]))
        assert r["sequence"] == "AC" * (j + 1)


def test_true_and_uniform_are_the_same_mode(tmp_path: Path) -> None:
    d = _write(tmp_path)
    assert _rows(ShardedProteinDataset(d, seed=2, sample_members=True)) == _rows(
        ShardedProteinDataset(d, seed=2, sample_members="uniform")
    )


def test_subcluster_same_member_across_topologies(tmp_path: Path) -> None:
    ds = ShardedProteinDataset(_write_subclusters(tmp_path), seed=9, sample_members="subcluster")
    one = sorted((str(r["sequence_id"]), str(r["sequence"])) for r in _rows(ds))
    for world in (2, 3):
        multi = sorted(
            (str(r["sequence_id"]), str(r["sequence"]))
            for rank in range(world)
            for r in _rows(ds, rank, world)
        )
        assert multi == one


def test_subcluster_draws_are_jointly_uniform() -> None:
    counts = [[0] * 3 for _ in range(2)]
    for shard in range(200):
        for row in range(120):
            k = _member_index(777, shard, row, 2)
            counts[k][_member_index(777, shard, row, 3, dataset_mod._SUBCLUSTER_FOLD)] += 1
    assert all(abs(c - 4_000) < 250 for block in counts for c in block)


def test_subcluster_needs_offsets_column(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=SUBCLUSTER_OFFSETS_COLUMN):
        ShardedProteinDataset(_write(tmp_path), sample_members="subcluster")


def test_unknown_mode_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sample_members"):
        ShardedProteinDataset(_write(tmp_path), sample_members="subclusters")


@pytest.mark.parametrize(
    "bad",
    [[0, 1, 9], [1, 10], [0, 1, 1, 10], [0], []],
    ids=["short", "nonzero", "empty", "k0", "none"],
)
def test_bad_offsets_raise(tmp_path: Path, bad: list[int]) -> None:
    d = _write_subclusters(tmp_path, [[0, 1, 10]] + [bad] * 399)
    ds = ShardedProteinDataset(d, shuffle_rows=False, sample_members="subcluster")
    with pytest.raises(ValueError, match=r"row 1: subcluster_offsets"):
        _rows(ds)


@pytest.mark.parametrize(
    "bad_offsets",
    [[0, None, 2], None],
    ids=["null-elem", "null-list"],
)
def test_null_offsets_raise(tmp_path: Path, bad_offsets: list[int | None] | None) -> None:
    d = tmp_path / "null_off"
    d.mkdir()
    table = pa.table(
        {
            "sequence_id": ["r0", "r1"],
            "sequence": ["AC", "AC"],
            MEMBER_IDS_COLUMN: [["m0", "m1"], ["m0", "m1"]],
            MEMBER_SEQUENCES_COLUMN: [["AC", "AD"], ["AC", "AD"]],
            SUBCLUSTER_OFFSETS_COLUMN: pa.array(
                [[0, 1, 2], bad_offsets], type=pa.list_(pa.int32())
            ),
        }
    )
    pq.write_table(table, d / "shard-0.parquet")
    ds = ShardedProteinDataset(d, shuffle_rows=False, sample_members="subcluster")
    with pytest.raises(ValueError, match=r"row 1: subcluster_offsets"):
        _rows(ds)


def test_large_list_and_large_string_columns_work(tmp_path: Path) -> None:
    path = tmp_path / "large.parquet"
    schema = pa.schema(
        [
            ("sequence_id", pa.large_string()),
            ("sequence", pa.large_string()),
            (SUBCLUSTER_REP_IDS_COLUMN, pa.large_list(pa.large_string())),
            (SUBCLUSTER_REP_SEQUENCES_COLUMN, pa.large_list(pa.large_string())),
            (MEMBER_IDS_COLUMN, pa.large_list(pa.large_string())),
            (MEMBER_SEQUENCES_COLUMN, pa.large_list(pa.large_string())),
            (SUBCLUSTER_OFFSETS_COLUMN, pa.large_list(pa.int64())),
        ]
    )
    table = pa.table(
        {
            "sequence_id": ["c0", "c1"],
            "sequence": ["AAAA", "CCCC"],
            SUBCLUSTER_REP_IDS_COLUMN: [["r0_0", "r0_1"], ["r1_0"]],
            SUBCLUSTER_REP_SEQUENCES_COLUMN: [["ACDE", "FGHI"], ["KLMN"]],
            MEMBER_IDS_COLUMN: [["m0_0", "m0_1", "m0_2"], ["m1_0"]],
            MEMBER_SEQUENCES_COLUMN: [["ACDE", "ACDF", "FGHI"], ["KLMN"]],
            SUBCLUSTER_OFFSETS_COLUMN: [[0, 2, 3], [0, 1]],
        },
        schema=schema,
    )
    pq.write_table(table, path, row_group_size=1)
    for mode in ("subcluster_rep", "uniform", "subcluster"):
        rows = _rows(ShardedProteinDataset(path, shuffle_rows=False, sample_members=mode))
        assert len(rows) == 2
        assert all(
            isinstance(r["sequence_id"], str) and isinstance(r["sequence"], str) for r in rows
        )


# --------------------------------------------------------------------------- #
# OPA hierarchical schema (50% rep / 90% subcluster reps / 100% members)
# --------------------------------------------------------------------------- #

_OPA_SCHEMA = pa.schema(
    [
        ("sequence_id", pa.string()),
        ("sequence", pa.string()),
        (SUBCLUSTER_REP_IDS_COLUMN, pa.list_(pa.string())),
        (SUBCLUSTER_REP_SEQUENCES_COLUMN, pa.list_(pa.string())),
        (MEMBER_IDS_COLUMN, pa.list_(pa.string())),
        (MEMBER_SEQUENCES_COLUMN, pa.list_(pa.string())),
        (SUBCLUSTER_OFFSETS_COLUMN, pa.list_(pa.int32())),
        ("n_members", pa.int64()),
        ("n_subclusters", pa.int64()),
    ]
)


def _rows_worker(
    ds: ShardedProteinDataset,
    *,
    rank: int = 0,
    world: int = 1,
    worker: int = 0,
    num_workers: int = 1,
    pass_index: int = 0,
) -> list[dict[str, object]]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            dataset_mod,
            "_resolve_distributed_context",
            lambda: (rank, world, worker, num_workers),
        )
        return list(ds._iter_pass(pass_index))


def _write_opa_skewed(
    tmp_path: Path, *, n_shards: int = 2, rows_per_shard: int = 200, row_group_size: int = 50
) -> Path:
    """Write a synthetic OPA-schema dataset with 2 skewed subclusters (1 vs 9 members).

    Written with small row groups so PyArrow returns multi-row-group shards.
    """
    d = tmp_path / "opa_skewed"
    d.mkdir()
    sub_rep_ids = ["rep90_k0", "rep90_k1"]
    sub_rep_seqs = ["AAAA", "CCCC"]
    mem_ids = [f"k{0 if j == 0 else 1}m{j}" for j in range(10)]
    mem_seqs = ["AC" * (j + 1) for j in range(10)]
    for s in range(n_shards):
        table = pa.table(
            {
                "sequence_id": [f"c50_s{s}r{i}" for i in range(rows_per_shard)],
                "sequence": ["GGGG"] * rows_per_shard,
                SUBCLUSTER_REP_IDS_COLUMN: [sub_rep_ids] * rows_per_shard,
                SUBCLUSTER_REP_SEQUENCES_COLUMN: [sub_rep_seqs] * rows_per_shard,
                MEMBER_IDS_COLUMN: [mem_ids] * rows_per_shard,
                MEMBER_SEQUENCES_COLUMN: [mem_seqs] * rows_per_shard,
                SUBCLUSTER_OFFSETS_COLUMN: [[0, 1, 10]] * rows_per_shard,
                "n_members": [10] * rows_per_shard,
                "n_subclusters": [2] * rows_per_shard,
            },
            schema=_OPA_SCHEMA,
        )
        pq.write_table(table, d / f"shard-{s:05d}.parquet", row_group_size=row_group_size)
    return d


@pytest.mark.parametrize("mode", [False, "subcluster_rep", True, "uniform", "subcluster"])
def test_opa_singletons_all_modes(tmp_path: Path, mode: bool | str) -> None:
    d = tmp_path / "opa_singletons"
    d.mkdir()
    table = pa.table(
        {
            "sequence_id": ["s0", "s1"],
            "sequence": ["ACDE", "FGHI"],
            SUBCLUSTER_REP_IDS_COLUMN: [["s0"], ["s1"]],
            SUBCLUSTER_REP_SEQUENCES_COLUMN: [["ACDE"], ["FGHI"]],
            MEMBER_IDS_COLUMN: [["s0"], ["s1"]],
            MEMBER_SEQUENCES_COLUMN: [["ACDE"], ["FGHI"]],
            SUBCLUSTER_OFFSETS_COLUMN: [[0, 1], [0, 1]],
            "n_members": [1, 1],
            "n_subclusters": [1, 1],
        },
        schema=_OPA_SCHEMA,
    )
    pq.write_table(table, d / "shard-00000.parquet")
    rows = _rows(ShardedProteinDataset(d, shuffle_rows=False, sample_members=mode))
    assert rows == [
        {"sequence_id": "s0", "sequence": "ACDE"},
        {"sequence_id": "s1", "sequence": "FGHI"},
    ]


def test_opa_skewed_subclusters_all_four_modes(tmp_path: Path) -> None:
    d = _write_opa_skewed(tmp_path)

    # Arm A1 (False): always 50% cluster rep
    a1 = _rows(ShardedProteinDataset(d, seed=11, sample_members=False))
    assert len(a1) == 400
    assert all(str(r["sequence_id"]).startswith("c50_") and r["sequence"] == "GGGG" for r in a1)

    # Arm A2 ("subcluster_rep"): uniform over the 2 subcluster reps (~50/50)
    a2 = _rows(ShardedProteinDataset(d, seed=11, sample_members="subcluster_rep"))
    assert len(a2) == 400
    assert all(
        (r["sequence_id"], r["sequence"]) in {("rep90_k0", "AAAA"), ("rep90_k1", "CCCC")}
        for r in a2
    )
    a2_k0 = sum(r["sequence_id"] == "rep90_k0" for r in a2)
    assert 160 < a2_k0 < 240

    # Arm A3 (True / "uniform"): size-weighted over the 10 flat members (~10% k0, ~90% k1)
    a3_true = _rows(ShardedProteinDataset(d, seed=11, sample_members=True))
    a3_unif = _rows(ShardedProteinDataset(d, seed=11, sample_members="uniform"))
    assert a3_true == a3_unif
    a3_k0 = sum(r["sequence_id"] == "k0m0" for r in a3_unif)
    assert 15 < a3_k0 < 70

    # Arm A4 ("subcluster"): uniform over subclusters (~50/50), then uniform member inside block
    a4 = _rows(ShardedProteinDataset(d, seed=11, sample_members="subcluster"))
    assert len(a4) == 400
    a4_k0 = sum(r["sequence_id"] == "k0m0" for r in a4)
    assert 160 < a4_k0 < 240
    assert len({r["sequence_id"] for r in a4} - {"k0m0"}) == 9


def test_opa_capped_subcluster_rep_excluded_from_members(tmp_path: Path) -> None:
    """When water-filling caps a subcluster, its 90% rep need not appear in member_sequences."""
    d = tmp_path / "opa_capped"
    d.mkdir()
    n_rows = 60
    rep_ids = ["rep90_0", "rep90_1", "rep90_2"]
    rep_seqs = ["MMMMM", "NNNNN", "PPPPP"]  # none appear in member_sequences
    mem_ids = ["m0_a", "m0_b", "m1_a", "m2_a", "m2_b", "m2_c"]
    mem_seqs = ["ACDE", "ACDF", "GHIK", "LMNP", "LMNQ", "LMNR"]
    offsets = [0, 2, 3, 6]
    table = pa.table(
        {
            "sequence_id": [f"c50_{i}" for i in range(n_rows)],
            "sequence": ["WWWWW"] * n_rows,
            SUBCLUSTER_REP_IDS_COLUMN: [rep_ids] * n_rows,
            SUBCLUSTER_REP_SEQUENCES_COLUMN: [rep_seqs] * n_rows,
            MEMBER_IDS_COLUMN: [mem_ids] * n_rows,
            MEMBER_SEQUENCES_COLUMN: [mem_seqs] * n_rows,
            SUBCLUSTER_OFFSETS_COLUMN: [offsets] * n_rows,
            "n_members": [2000] * n_rows,
            "n_subclusters": [3] * n_rows,
        },
        schema=_OPA_SCHEMA,
    )
    pq.write_table(table, d / "shard-00000.parquet", row_group_size=20)

    a2 = _rows(
        ShardedProteinDataset(d, seed=42, shuffle_rows=False, sample_members="subcluster_rep")
    )
    a4 = _rows(ShardedProteinDataset(d, seed=42, shuffle_rows=False, sample_members="subcluster"))

    assert {r["sequence_id"] for r in a2} == set(rep_ids)
    assert {r["sequence"] for r in a2} == set(rep_seqs)
    assert {r["sequence_id"] for r in a4}.issubset(set(mem_ids))
    assert {r["sequence"] for r in a4}.isdisjoint(set(rep_seqs))

    # A2 and A4 share h1, so for every row they pick the same subcluster k.
    for r2, r4 in zip(a2, a4, strict=True):
        k = rep_ids.index(str(r2["sequence_id"]))
        assert r2["sequence"] == rep_seqs[k]
        lo, hi = offsets[k], offsets[k + 1]
        assert r4["sequence_id"] in mem_ids[lo:hi]
        assert r4["sequence"] in mem_seqs[lo:hi]


@pytest.mark.parametrize(
    ("mode", "expected_cols"),
    [
        (False, ["sequence_id", "sequence"]),
        ("subcluster_rep", [SUBCLUSTER_REP_IDS_COLUMN, SUBCLUSTER_REP_SEQUENCES_COLUMN]),
        (True, [MEMBER_IDS_COLUMN, MEMBER_SEQUENCES_COLUMN]),
        ("uniform", [MEMBER_IDS_COLUMN, MEMBER_SEQUENCES_COLUMN]),
        (
            "subcluster",
            [MEMBER_IDS_COLUMN, MEMBER_SEQUENCES_COLUMN, SUBCLUSTER_OFFSETS_COLUMN],
        ),
    ],
    ids=["false", "subcluster_rep", "true", "uniform", "subcluster"],
)
def test_column_pruning_per_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: bool | str,
    expected_cols: list[str],
) -> None:
    d = _write_opa_skewed(tmp_path, n_shards=1, rows_per_shard=10, row_group_size=4)
    seen_columns: list[list[str]] = []
    real_read_rg = dataset_mod._read_row_group_table

    def spy_read_rg(path: Path, rg_idx: int, columns: list[str]) -> pa.Table:
        seen_columns.append(list(columns))
        return real_read_rg(path, rg_idx, columns)

    monkeypatch.setattr(dataset_mod, "_read_row_group_table", spy_read_rg)
    rows = _rows(ShardedProteinDataset(d, sample_members=mode))
    assert len(rows) == 10
    assert seen_columns == [expected_cols] * 3


@pytest.mark.parametrize("mode", ["subcluster_rep", "subcluster"])
def test_hierarchical_modes_determinism_resume_reshard_and_striping(
    tmp_path: Path, mode: str
) -> None:
    d = tmp_path / f"opa_{mode}"
    d.mkdir()
    for s in range(2):
        # Distinct IDs per shard/row so we can identify rows across topologies and passes.
        table = pa.table(
            {
                "sequence_id": [f"s{s}r{i}" for i in range(6)],
                "sequence": ["GGGG"] * 6,
                SUBCLUSTER_REP_IDS_COLUMN: [[f"s{s}r{i}_k{k}" for k in range(3)] for i in range(6)],
                SUBCLUSTER_REP_SEQUENCES_COLUMN: [["ACDE", "FGHI", "KLMN"] for _ in range(6)],
                MEMBER_IDS_COLUMN: [
                    [f"s{s}r{i}_k{k}m{j}" for k in range(3) for j in range(2)] for i in range(6)
                ],
                MEMBER_SEQUENCES_COLUMN: [
                    ["ACDE", "ACDF", "FGHI", "FGHK", "KLMN", "KLMP"] for _ in range(6)
                ],
                SUBCLUSTER_OFFSETS_COLUMN: [[0, 2, 4, 6]] * 6,
                "n_members": [6] * 6,
                "n_subclusters": [3] * 6,
            },
            schema=_OPA_SCHEMA,
        )
        pq.write_table(table, d / f"shard-{s:05d}.parquet", row_group_size=3)

    ds = ShardedProteinDataset(d, seed=7, sample_members=mode)
    fresh = _rows_worker(ds)
    assert len(fresh) == 12
    assert _rows_worker(ShardedProteinDataset(d, seed=7, sample_members=mode)) == fresh

    # Changes across epochs and refill passes.
    seen_epochs = set()
    for epoch in range(8):
        ds.set_epoch(epoch)
        seen_epochs.add(
            next(
                str(r["sequence_id"])
                for r in _rows_worker(ds)
                if str(r["sequence_id"]).startswith("s0r0_")
            )
        )
    assert len(seen_epochs) > 1
    ds.set_epoch(0)
    seen_passes = {
        next(
            str(r["sequence_id"])
            for r in _rows_worker(ds, pass_index=p)
            if str(r["sequence_id"]).startswith("s0r0_")
        )
        for p in range(8)
    }
    assert len(seen_passes) > 1

    # Multi-rank and multi-worker striping produce the exact same set of (id, seq) draws.
    expected_set = sorted((str(r["sequence_id"]), str(r["sequence"])) for r in fresh)
    for world, num_workers in [(2, 1), (2, 2), (3, 2)]:
        multi = sorted(
            (str(r["sequence_id"]), str(r["sequence"]))
            for rank in range(world)
            for worker in range(num_workers)
            for r in _rows_worker(
                ds, rank=rank, world=world, worker=worker, num_workers=num_workers
            )
        )
        assert multi == expected_set

    # Checkpoint resume (set_resume_rows) and Reshard layers serve the exact same draws.
    ds.set_resume_rows([4])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dataset_mod, "_resolve_distributed_context", lambda: (0, 1, 0, 1))
        resumed = list(ds)
    assert resumed == fresh[4:]
    ds.clear_resume_skip()

    ds.set_reshards([Reshard(stride=2, epochs=[0, 0], rows=[2, 3])])
    layered = _rows_worker(ds)
    assert 0 < len(layered) < len(fresh)
    full_map = {str(r["sequence_id"]).split("_", 1)[0]: r for r in fresh}
    for row in layered:
        key = str(row["sequence_id"]).split("_", 1)[0]
        assert row == full_map[key]


def test_subcluster_rep_missing_columns_raise(tmp_path: Path) -> None:
    # Legacy cluster schema (has member_*, lacks subcluster_rep_*)
    with pytest.raises(ValueError, match=SUBCLUSTER_REP_IDS_COLUMN):
        ShardedProteinDataset(_write(tmp_path), sample_members="subcluster_rep")
    # Plain schema (only sequence_id, sequence)
    plain = tmp_path / "plain.parquet"
    pq.write_table(pa.table({"sequence_id": ["a"], "sequence": ["AC"]}), plain)
    with pytest.raises(ValueError, match=SUBCLUSTER_REP_IDS_COLUMN):
        ShardedProteinDataset(plain, sample_members="subcluster_rep")


def test_subcluster_rep_with_masking_weights_raises(tmp_path: Path) -> None:
    d = _write_opa_skewed(tmp_path, n_shards=1, rows_per_shard=4)
    with pytest.raises(ValueError, match="masking"):
        ShardedProteinDataset(d, sample_members="subcluster_rep", load_masking_weights=True)


@pytest.mark.parametrize(
    ("ids", "seqs"),
    [(["a", "b"], ["AC", "AD", "AE"]), ([], []), (["a"], None)],
    ids=["mismatch", "empty", "null-seqs"],
)
def test_mismatched_subcluster_rep_lists_raise(
    tmp_path: Path, ids: list[str], seqs: list[str] | None
) -> None:
    table = pa.table(
        {
            "sequence_id": ["r0", "r1"],
            "sequence": ["AC", "AC"],
            SUBCLUSTER_REP_IDS_COLUMN: pa.array([["r0"], ids], type=pa.list_(pa.string())),
            SUBCLUSTER_REP_SEQUENCES_COLUMN: pa.array([["AC"], seqs], type=pa.list_(pa.string())),
        }
    )
    path = tmp_path / "bad.parquet"
    pq.write_table(table, path)
    ds = ShardedProteinDataset(path, shuffle_rows=False, sample_members="subcluster_rep")
    with pytest.raises(ValueError, match=r"bad\.parquet.*row 1.*subcluster_rep_ids"):
        _rows(ds)


@pytest.mark.parametrize("mode", [False, "uniform", "subcluster_rep", "subcluster"])
def test_member_sampling_invariant_to_row_group_size(tmp_path: Path, mode: bool | str) -> None:
    """Member draws hash shard-global row indices, so draws match regardless of row_group_size."""
    table = pa.table(
        {
            "sequence_id": [f"r{i:02d}_rep" for i in range(12)],
            "sequence": [f"ACDE{'G' * (i + 1)}" for i in range(12)],
            SUBCLUSTER_REP_IDS_COLUMN: [[f"r{i:02d}_k{k}" for k in range(3)] for i in range(12)],
            SUBCLUSTER_REP_SEQUENCES_COLUMN: [["ACDE", "FGHI", "KLMN"] for _ in range(12)],
            MEMBER_IDS_COLUMN: [
                [f"r{i:02d}_k{k}m{j}" for k in range(3) for j in range(2)] for i in range(12)
            ],
            MEMBER_SEQUENCES_COLUMN: [
                ["ACDE", "ACDF", "FGHI", "FGHK", "KLMN", "KLMP"] for _ in range(12)
            ],
            SUBCLUSTER_OFFSETS_COLUMN: [[0, 2, 4, 6]] * 12,
            "n_members": [6] * 12,
            "n_subclusters": [3] * 12,
        },
        schema=_OPA_SCHEMA,
    )
    p_multi = tmp_path / "multi_rg.parquet"
    p_single = tmp_path / "single_rg.parquet"
    pq.write_table(table, p_multi, row_group_size=3)
    pq.write_table(table, p_single, row_group_size=100)

    ds_multi = ShardedProteinDataset(p_multi, seed=11, sample_members=mode)
    ds_single = ShardedProteinDataset(p_single, seed=11, sample_members=mode)
    ds_multi.set_epoch(2)
    ds_single.set_epoch(2)
    map_multi = {str(r["sequence_id"]).split("_", 1)[0]: r for r in _rows(ds_multi)}
    map_single = {str(r["sequence_id"]).split("_", 1)[0]: r for r in _rows(ds_single)}
    assert map_multi == map_single


def test_member_sampling_error_reports_shard_global_row_index(tmp_path: Path) -> None:
    """Validation errors inside a non-zero row group report the shard-global row index."""
    offsets = [[0, 2, 4]] * 6
    offsets[4] = [0, 3, 2]  # bad non-monotonic offsets on shard row 4 (local row 1 of RG 1)
    table = pa.table(
        {
            "sequence_id": [f"r{i}" for i in range(6)],
            "sequence": ["ACDE"] * 6,
            SUBCLUSTER_REP_IDS_COLUMN: [["k0", "k1"]] * 6,
            SUBCLUSTER_REP_SEQUENCES_COLUMN: [["AC", "DE"]] * 6,
            MEMBER_IDS_COLUMN: [["m0", "m1", "m2", "m3"]] * 6,
            MEMBER_SEQUENCES_COLUMN: [["AC", "AD", "DE", "DF"]] * 6,
            SUBCLUSTER_OFFSETS_COLUMN: offsets,
            "n_members": [4] * 6,
            "n_subclusters": [2] * 6,
        },
        schema=_OPA_SCHEMA,
    )
    path = tmp_path / "bad_rg1.parquet"
    pq.write_table(table, path, row_group_size=3)
    ds = ShardedProteinDataset(
        path, shuffle_shards=False, shuffle_rows=False, sample_members="subcluster"
    )
    with pytest.raises(ValueError, match=r"bad_rg1\.parquet row 4:"):
        _rows(ds)
