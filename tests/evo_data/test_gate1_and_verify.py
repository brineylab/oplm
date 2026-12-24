"""Tests for tools.evo_data.gate1_probe and tools.evo_data.verify."""

from __future__ import annotations

import json
import math
import os
import sys
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from tools.evo_data import pair_extractor
from tools.evo_data.gate1_probe import (
    FULL_SCALE_CLUSTERS,
    _load_uniref_member_counts,
    compute_gate1_report,
    sample_gate1_manifest,
)
from tools.evo_data.gate1_probe import main as gate1_main
from tools.evo_data.schemas import (
    MANIFEST_SCHEMA,
    MSA_SCHEMA,
    PAIR_SCHEMA,
    canonicalize_pair,
    divergence_bin,
)
from tools.evo_data.verify import main as verify_main
from tools.evo_data.verify import (
    render_hf_dataset_card,
    verify_layer1,
    verify_layer2,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write_synth_msa(
    path: Path,
    depths: list[int],
    *,
    seq_ids: list[str] | None = None,
    seq_len: int = 60,
) -> Path:
    """Write a minimal valid MSA_SCHEMA Parquet file for Gate 1 tests."""
    q = "A" * seq_len
    rows = []
    for i, depth in enumerate(depths):
        sid = seq_ids[i] if seq_ids is not None else f"q{i}"
        a3m_lines = [f">{sid}", q]
        for h in range(1, depth):
            a3m_lines.append(f">h{i}_{h}")
            a3m_lines.append("A" * 30 + "gg" + "C" * (seq_len - 30))
        rows.append(
            {
                "sequence_id": sid,
                "sequence": q,
                "msa_a3m": "\n".join(a3m_lines),
                "msa_depth": depth,
                "neff": float(max(1, depth)),
                "neff_sqrt_l": float(max(1, depth)) / math.sqrt(seq_len),
                "n_insert_seqs": max(0, depth - 1),
                "n_uniref30_hits": max(0, depth - 1),
                "n_envdb_hits": 0,
                "c30_cluster_id": f"c{i}",
                "holdout_flags": 0,
            }
        )
    pq.write_table(pa.Table.from_pylist(rows, schema=MSA_SCHEMA), path)
    return path


def _make_pair_row(
    idx: int,
    *,
    family_id: str = "f0",
    source: str = "uniref50",
    db_source: str = "uniref30",
    distance_t: float = 1.2,
    indel_len: int = 0,
    terminal_indel: bool = False,
) -> dict[str, object]:
    """Build a valid canonicalized PAIR_SCHEMA row with controllable indels and distance."""
    core_len = 80
    # Vary seq_a deterministically by idx (up to 160,000 unique sequences).
    aas = "ACDEFGHIKLMNPQRSTVWY"
    prefix = (
        aas[idx % 20] + aas[(idx // 20) % 20] + aas[(idx // 400) % 20] + aas[(idx // 8000) % 20]
    )
    seq_a = prefix + "A" * (core_len - 4)
    # Build seq_b >= seq_a with 1 substitution and optional internal/terminal insertion.
    if indel_len > 0:
        if terminal_indel:
            seq_b = "T" * indel_len + prefix + "C" + "A" * (core_len - 5)
            cigar = f"{indel_len}I4=1X{core_len - 5}="
        else:
            seq_b = prefix + "C" + "A" * 30 + "T" * indel_len + "A" * (core_len - 35)
            cigar = f"4=1X30={indel_len}I{core_len - 35}="
        n_ins = indel_len
        max_indel = indel_len
    else:
        seq_b = prefix + "C" + "A" * (core_len - 5)
        cigar = f"4=1X{core_len - 5}="
        n_ins = 0
        max_indel = 0

    canon_a, canon_b, canon_cigar, pair_id = canonicalize_pair(seq_a, seq_b, cigar)
    swapped = canon_a != seq_a
    actual_ins = 0 if swapped else n_ins
    actual_del = n_ins if swapped else 0
    return {
        "pair_id": pair_id,
        "seq_a": canon_a,
        "seq_b": canon_b,
        "cigar": canon_cigar,
        "distance_t": float(distance_t),
        "seq_identity": 0.90,
        "n_sub": 1,
        "n_ins": actual_ins,
        "n_del": actual_del,
        "max_indel_len": max_indel,
        "family_id": family_id,
        "c30_cluster_id": f"c_{family_id}",
        "source": source,
        "db_source": db_source,
    }


def _write_synth_pairs(
    pairs_dir: Path,
    *,
    n_deep: int,
    n_short: int = 0,
    family_ids: list[str] | None = None,
    source: str = "uniref50",
    indel_len: int = 0,
    terminal_indel: bool = False,
) -> Path:
    """Write synthetic Layer 2 shards under ``pairs_dir/{short,deep}/shard-00000.parquet``."""
    fams = family_ids or [f"q{i}" for i in range(max(1, n_deep + n_short))]
    if n_short > 0:
        (pairs_dir / "short").mkdir(parents=True, exist_ok=True)
        short_rows = [
            _make_pair_row(
                i,
                family_id=fams[i % len(fams)],
                source=source,
                distance_t=0.05,
                indel_len=indel_len,
                terminal_indel=terminal_indel,
            )
            for i in range(n_short)
        ]
        pq.write_table(
            pa.Table.from_pylist(short_rows, schema=PAIR_SCHEMA),
            pairs_dir / "short" / "shard-00000.parquet",
        )
    if n_deep > 0:
        (pairs_dir / "deep").mkdir(parents=True, exist_ok=True)
        deep_rows = [
            _make_pair_row(
                10_000 + i,
                family_id=fams[i % len(fams)],
                source=source,
                distance_t=1.2,
                indel_len=indel_len,
                terminal_indel=terminal_indel,
            )
            for i in range(n_deep)
        ]
        pq.write_table(
            pa.Table.from_pylist(deep_rows, schema=PAIR_SCHEMA),
            pairs_dir / "deep" / "shard-00000.parquet",
        )
    return pairs_dir


def test_sample_gate1_manifest_stratified_and_backfill(tmp_path: Path) -> None:
    manifest_dir = tmp_path / "manifest"
    manifest_dir.mkdir()

    # Build 2 shards: 80 eligible rows (with a sparse long/>10 stratum of only 2 rows) + 20 flagged.
    rows: list[dict[str, object]] = []
    uniref_members: dict[str, int] = {}
    idx = 0
    for nm, count in [(1, 20), (5, 20), (25, 20)]:
        for _ in range(count):
            sid = f"short_{nm}_{idx}"
            rows.append({"sequence_id": sid, "sequence": "A" * 100, "holdout_flags": 0})
            uniref_members[sid] = nm
            idx += 1
    for nm, count in [(1, 10), (5, 8), (25, 2)]:
        for _ in range(count):
            sid = f"long_{nm}_{idx}"
            rows.append({"sequence_id": sid, "sequence": "C" * 1200, "holdout_flags": 0})
            uniref_members[sid] = nm
            idx += 1
    # Flagged rows must never be sampled.
    for j in range(20):
        sid = f"flagged_{j}"
        flag = [1, 2, 4, 8][j % 4]
        rows.append({"sequence_id": sid, "sequence": "G" * 150, "holdout_flags": flag})
        uniref_members[sid] = 50

    pq.write_table(
        pa.Table.from_pylist(rows[:50], schema=MANIFEST_SCHEMA),
        manifest_dir / "shard-00000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(rows[50:], schema=MANIFEST_SCHEMA),
        manifest_dir / "shard-00001.parquet",
    )

    out_shard = tmp_path / "gate1_manifest.parquet"
    summary = sample_gate1_manifest(manifest_dir, uniref_members, out_shard, n_queries=30, seed=42)
    assert summary["n_sampled"] == 30
    assert summary["total_eligible"] == 80
    tbl = pq.read_table(out_shard)
    assert tbl.schema.equals(MANIFEST_SCHEMA)
    assert tbl.num_rows == 30
    assert all(flag == 0 for flag in tbl["holdout_flags"].to_pylist())
    sampled_ids = tbl["sequence_id"].to_pylist()
    assert len(set(sampled_ids)) == 30
    # Both sparse long/>10 rows should be included via balanced stratification before backfill.
    assert sum(1 for sid in sampled_ids if sid.startswith("long_25_")) == 2

    # Determinism check & uniref_members=None mode (2 length strata).
    out_shard_b = tmp_path / "gate1_manifest_b.parquet"
    sample_gate1_manifest(manifest_dir, uniref_members, out_shard_b, n_queries=30, seed=42)
    assert pq.read_table(out_shard_b)["sequence_id"].to_pylist() == sampled_ids

    out_len_only = tmp_path / "gate1_len_only.parquet"
    summary_len = sample_gate1_manifest(manifest_dir, None, out_len_only, n_queries=24, seed=7)
    assert summary_len["n_sampled"] == 24
    assert summary_len["stratified_by_members"] is False


def test_verify_layer1_passes_valid_and_catches_stripped_insertions(tmp_path: Path) -> None:
    msa_dir = tmp_path / "msa"
    msa_dir.mkdir()
    q = "A" * 60
    rows = [
        {
            "sequence_id": f"q{i}",
            "sequence": q,
            "msa_a3m": f">q{i}\n{q}\n>h{i}\n{'A' * 30}gg{'C' * 30}",
            "msa_depth": 2,
            "neff": 2.0,
            "neff_sqrt_l": 2.0 / math.sqrt(60),
            "n_insert_seqs": 1,
            "n_uniref30_hits": 1,
            "n_envdb_hits": 0,
            "c30_cluster_id": f"c{i}",
            "holdout_flags": [0, 1, 2, 4, 8][i % 5],
        }
        for i in range(40)
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=MSA_SCHEMA), msa_dir / "shard-00000.parquet")
    summary = verify_layer1(msa_dir, deep_check_shards=1, deep_check_rows=40, require_all_bits=True)
    assert summary["total_rows"] == 40 and summary["global_duplicates"] == 0

    # Strip all lowercase insertions -> must fail verification
    bad_rows = [
        {**r, "msa_a3m": f">{r['sequence_id']}\n{q}\n>h\n{'C' * 60}", "n_insert_seqs": 0}
        for r in rows
    ]
    pq.write_table(
        pa.Table.from_pylist(bad_rows, schema=MSA_SCHEMA), msa_dir / "shard-00000.parquet"
    )
    with pytest.raises(AssertionError, match="insertion"):
        verify_layer1(msa_dir, deep_check_shards=1, deep_check_rows=40, require_all_bits=True)


def test_verify_layer1_edge_cases_and_autocorrelation(tmp_path: Path) -> None:
    msa_dir = tmp_path / "msa_edge"
    msa_dir.mkdir()

    # Empty dir fails.
    with pytest.raises(AssertionError):
        verify_layer1(msa_dir)

    q = "A" * 60
    # 96.7% identity near-clone homolog (58/60 matches) + insertion.
    near_clone_h = "A" * 58 + "gg" + "CC"
    rows = [
        {
            "sequence_id": f"q{i}",
            "sequence": q,
            "msa_a3m": f">q{i}\n{q}\n>h{i}\n{near_clone_h}",
            "msa_depth": 2,
            "neff": 2.0,
            "neff_sqrt_l": 2.0 / math.sqrt(60),
            "n_insert_seqs": 1,
            "n_uniref30_hits": 1,
            "n_envdb_hits": 0,
            "c30_cluster_id": f"c{i}",
            "holdout_flags": 0,
        }
        for i in range(10)
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=MSA_SCHEMA), msa_dir / "shard-00000.parquet")

    # require_all_bits=True fails when bits are 0; require_near_clones=True passes.
    with pytest.raises(AssertionError, match="holdout"):
        verify_layer1(msa_dir, require_all_bits=True)
    res = verify_layer1(
        msa_dir,
        deep_check_shards=1,
        deep_check_rows=10,
        require_all_bits=False,
        require_near_clones=True,
    )
    assert res["frac_with_near_clones"] == pytest.approx(1.0)

    # Duplicate sequence_id across shards fails.
    pq.write_table(
        pa.Table.from_pylist(rows[:2], schema=MSA_SCHEMA), msa_dir / "shard-00001.parquet"
    )
    with pytest.raises(AssertionError, match="duplicate"):
        verify_layer1(msa_dir, require_all_bits=False)
    (msa_dir / "shard-00001.parquet").unlink()

    # Correlated lengths >= 2000 rows fail autocorrelation check; uncorrelated pass.
    corr_dir = tmp_path / "msa_corr"
    corr_dir.mkdir()
    corr_rows = [
        {
            "sequence_id": f"s{i}",
            "sequence": "A" * (50 + i // 40),
            "msa_a3m": (
                f">s{i}\n{'A' * (50 + i // 40)}\n>h{i}\n{'A' * 30}gg{'C' * (20 + i // 40)}"
            ),
            "msa_depth": 2,
            "neff": 2.0,
            "neff_sqrt_l": 0.2,
            "n_insert_seqs": 1,
            "n_uniref30_hits": 1,
            "n_envdb_hits": 0,
            "c30_cluster_id": f"c{i}",
            "holdout_flags": 0,
        }
        for i in range(2100)
    ]
    pq.write_table(
        pa.Table.from_pylist(corr_rows, schema=MSA_SCHEMA), corr_dir / "shard-00000.parquet"
    )
    with pytest.raises(AssertionError, match="autocorrelation"):
        verify_layer1(corr_dir, deep_check_shards=1, deep_check_rows=50, require_all_bits=False)

    # Zero-autocorrelation 4-cycle [50, 100, 100, 50] has exact r == 0.0 and std == 25.0.
    cycle_lens = [50, 100, 100, 50]
    uncorr_rows = [
        {
            "sequence_id": f"u{i}",
            "sequence": "A" * cycle_lens[i % 4],
            "msa_a3m": (
                f">u{i}\n{'A' * cycle_lens[i % 4]}\n"
                f">h{i}\n{'A' * 30}gg{'C' * (cycle_lens[i % 4] - 30)}"
            ),
            "msa_depth": 2,
            "neff": 2.0,
            "neff_sqrt_l": 0.2,
            "n_insert_seqs": 1,
            "n_uniref30_hits": 1,
            "n_envdb_hits": 0,
            "c30_cluster_id": f"c{i}",
            "holdout_flags": 0,
        }
        for i in range(2100)
    ]
    pq.write_table(
        pa.Table.from_pylist(uncorr_rows, schema=MSA_SCHEMA), corr_dir / "shard-00000.parquet"
    )
    res_uncorr = verify_layer1(
        corr_dir, deep_check_shards=1, deep_check_rows=50, require_all_bits=False
    )
    assert abs(res_uncorr["length_autocorr_r"]) < 0.01


def test_verify_layer2_passes_valid_and_catches_bad_cigar_or_bin_leak(tmp_path: Path) -> None:
    base = ("ACDEFGHIKLMNPQRSTVWY" * 3) + "ACDEFGHIKLMNPQRSTVWA"
    sb = base[:-1] + "Y"
    valid_row = {
        "pair_id": "0123456789abcdef",
        "seq_a": base,
        "seq_b": sb,
        "cigar": "79=1X",
        "distance_t": 0.05,
        "seq_identity": 79 / 80,
        "n_sub": 1,
        "n_ins": 0,
        "n_del": 0,
        "max_indel_len": 0,
        "family_id": "f0",
        "c30_cluster_id": "c0",
        "source": "trrosetta",
        "db_source": "hhblits",
    }
    pdir = tmp_path / "pairs"
    (pdir / "short").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([valid_row], schema=PAIR_SCHEMA),
        pdir / "short" / "shard-00000.parquet",
    )
    res = verify_layer2(pdir, source="trrosetta", deep_check_rows=10)
    assert res["total_rows"] == 1

    # Wrong divergence bin (0.50 in short/) -> AssertionError
    pq.write_table(
        pa.Table.from_pylist([{**valid_row, "distance_t": 0.50}], schema=PAIR_SCHEMA),
        pdir / "short" / "shard-00000.parquet",
    )
    with pytest.raises(AssertionError, match="bin"):
        verify_layer2(pdir, source="trrosetta", deep_check_rows=10)

    # Corrupt CIGAR -> AssertionError or ValueError
    pq.write_table(
        pa.Table.from_pylist([{**valid_row, "cigar": "80="}], schema=PAIR_SCHEMA),
        pdir / "short" / "shard-00000.parquet",
    )
    with pytest.raises((AssertionError, ValueError)):
        verify_layer2(pdir, source="trrosetta", deep_check_rows=10)

    # Non-canonical seq_a > seq_b -> AssertionError
    pq.write_table(
        pa.Table.from_pylist(
            [{**valid_row, "seq_a": sb, "seq_b": base}],
            schema=PAIR_SCHEMA,
        ),
        pdir / "short" / "shard-00000.parquet",
    )
    with pytest.raises(AssertionError, match="seq_a > seq_b"):
        verify_layer2(pdir, source="trrosetta", deep_check_rows=10)


def test_verify_layer2_disjointness_and_autocorrelation(tmp_path: Path) -> None:
    pdir = _write_synth_pairs(tmp_path / "u50", n_deep=5, n_short=3, source="uniref50")
    excl_dir = _write_synth_pairs(tmp_path / "tr", n_deep=5, n_short=0, source="trrosetta")

    # Identical pair_id in exclude_pair_ids_dirs must raise AssertionError.
    with pytest.raises(AssertionError, match="overlap"):
        verify_layer2(pdir, source="uniref50", exclude_pair_ids_dirs=[excl_dir])

    # Non-overlapping exclude dir passes.
    excl_clean = _write_synth_pairs(tmp_path / "ops", n_deep=0, n_short=0, source="openproteinset")
    (excl_clean / "medium").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [_make_pair_row(999_999, source="openproteinset", distance_t=0.40)],
            schema=PAIR_SCHEMA,
        ),
        excl_clean / "medium" / "shard-00000.parquet",
    )
    res = verify_layer2(pdir, source="uniref50", exclude_pair_ids_dirs=[excl_clean])
    assert res["total_rows"] == 8

    # Sorted distance_t >= 2000 rows fails per-bin autocorrelation; cycle passes.
    corr_dir = tmp_path / "pairs_corr"
    (corr_dir / "deep").mkdir(parents=True)
    # Build 2100 distinct pairs using a 3-char base-20 tag.
    unique_rows = []
    for i in range(2100):
        # 60-aa unique sequence via base-20 encoding in first 4 residues.
        aas = "ACDEFGHIKLMNPQRSTVWY"
        tag = aas[i % 20] + aas[(i // 20) % 20] + aas[(i // 400) % 20]
        sa = tag + "A" * 57
        sb = tag + "C" + "A" * 56
        ca, cb, cg, pid = canonicalize_pair(sa, sb, "3=1X56=")
        dt = float(0.80 + 1.50 * (i / 2100.0))
        assert divergence_bin(dt) == "deep"
        unique_rows.append(
            {
                "pair_id": pid,
                "seq_a": ca,
                "seq_b": cb,
                "cigar": cg,
                "distance_t": dt,
                "seq_identity": 59 / 60,
                "n_sub": 1,
                "n_ins": 0,
                "n_del": 0,
                "max_indel_len": 0,
                "family_id": f"f{i}",
                "c30_cluster_id": f"c{i}",
                "source": "uniref50",
                "db_source": "uniref30",
            }
        )
    pq.write_table(
        pa.Table.from_pylist(unique_rows, schema=PAIR_SCHEMA),
        corr_dir / "deep" / "shard-00000.parquet",
    )
    with pytest.raises(AssertionError, match="autocorrelation"):
        verify_layer2(corr_dir, source="uniref50", deep_check_rows=20)

    # Zero-autocorrelation 4-cycle for distance_t ensures exact |r| < 0.01 for n=2100.
    cycle_dt = [0.90, 2.10, 2.10, 0.90]
    for i, row in enumerate(unique_rows):
        row["distance_t"] = cycle_dt[i % 4]
    pq.write_table(
        pa.Table.from_pylist(unique_rows, schema=PAIR_SCHEMA),
        corr_dir / "deep" / "shard-00000.parquet",
    )
    res_corr_ok = verify_layer2(corr_dir, source="uniref50", deep_check_rows=20)
    assert abs(res_corr_ok["bins"]["deep"]["distance_t_autocorr_r"]) < 0.01


def test_compute_gate1_report_early_exit_logic(tmp_path: Path) -> None:
    # u30 has 10 shallow clusters (depth=2); envdb rescues 0/10 -> "approach_1_early_exit"
    # envdb rescues 3/10 (30% >= 10%) with disk < 2.5 TB -> "carry_both_to_gate2"
    rep_exit = compute_gate1_report(
        _write_synth_msa(tmp_path / "u30.parquet", depths=[2] * 10),
        _write_synth_msa(tmp_path / "full_no_rescue.parquet", depths=[2] * 10),
        _write_synth_pairs(tmp_path / "p_u30", n_deep=2),
        _write_synth_pairs(tmp_path / "p_full_no", n_deep=2),
        None,
        timing={"u30_sec": 100.0, "full_sec": 300.0},
    )
    assert rep_exit["recommendation"] == "approach_1_early_exit"

    rep_carry = compute_gate1_report(
        _write_synth_msa(tmp_path / "u30.parquet", depths=[2] * 10),
        _write_synth_msa(tmp_path / "full_rescue.parquet", depths=[15, 15, 15] + [2] * 7),
        _write_synth_pairs(tmp_path / "p_u30", n_deep=2),
        _write_synth_pairs(tmp_path / "p_full_yes", n_deep=6, family_ids=["q0", "q1", "q2"]),
        None,
        timing={"u30_sec": 100.0, "full_sec": 300.0},
    )
    assert rep_carry["recommendation"] == "carry_both_to_gate2"
    assert rep_carry["dark_cluster_rescue_rate"] == pytest.approx(0.30)
    assert rep_carry["u30_projected_tb"] > 0.0
    assert rep_carry["full_projected_tb"] > 0.0
    assert rep_carry["u30_recommended_num_shards"] in (354, 708)
    assert rep_carry["full_recommended_num_shards"] in (354, 708)
    assert set(rep_carry["arms"]["full"]["indel_length_histogram"].keys()) == {
        "1",
        "2-3",
        "4-10",
        "11-50",
    }

    # Disk budget exceeded -> approach_1_early_exit even with 30% rescue.
    rep_disk_exit = compute_gate1_report(
        tmp_path / "u30.parquet",
        tmp_path / "full_rescue.parquet",
        tmp_path / "p_u30",
        tmp_path / "p_full_yes",
        None,
        timing={"u30_sec": 100.0, "full_sec": 300.0},
        disk_limit_tb=1e-9,
    )
    assert rep_disk_exit["recommendation"] == "approach_1_early_exit"

    # Indel-length TV distance > 0.35 vs hhblits -> approach_1_early_exit.
    rep_indel_exit = compute_gate1_report(
        tmp_path / "u30.parquet",
        tmp_path / "full_rescue.parquet",
        tmp_path / "p_u30",
        _write_synth_pairs(
            tmp_path / "p_full_long_indel",
            n_deep=6,
            family_ids=["q0", "q1", "q2"],
            indel_len=15,
            terminal_indel=True,
        ),
        _write_synth_pairs(
            tmp_path / "p_hhblits",
            n_deep=6,
            source="trrosetta",
            indel_len=1,
            terminal_indel=False,
        ),
        timing={"u30_sec": 100.0, "full_sec": 300.0},
    )
    assert rep_indel_exit["indel_tv_distance_full_vs_hhblits"] == pytest.approx(1.0)
    assert rep_indel_exit["arms"]["full"]["terminal_gap_rate"] == pytest.approx(1.0)
    assert rep_indel_exit["arms"]["hhblits"]["terminal_gap_rate"] == pytest.approx(0.0)
    assert rep_indel_exit["recommendation"] == "approach_1_early_exit"
    assert FULL_SCALE_CLUSTERS == 35_360_000


def test_render_hf_dataset_card_configs_yaml() -> None:
    card_msa = render_hf_dataset_card("msa", {"total_rows": 35360000, "num_shards": 354})
    assert "config_name: msa" in card_msa and "msa/shard-*.parquet" in card_msa
    fm_msa = yaml.safe_load(card_msa.split("---")[1])
    assert any(c["config_name"] == "msa" for c in fm_msa["configs"])

    card_pairs = render_hf_dataset_card(
        "pairs", {"sources": ["trrosetta", "openproteinset", "uniref50"]}
    )
    assert "config_name: trrosetta" in card_pairs and "config_name: uniref50_short" in card_pairs
    fm_pairs = yaml.safe_load(card_pairs.split("---")[1])
    config_names = {c["config_name"] for c in fm_pairs["configs"]}
    assert {"trrosetta", "trrosetta_short", "uniref50", "uniref50_deep"}.issubset(config_names)

    with pytest.raises(ValueError, match="layer"):
        render_hf_dataset_card("unknown", {})


def test_clis_smoke(tmp_path: Path) -> None:
    # Manifest -> gate1_probe sample -> MSA/pairs -> gate1_probe report -> verify layer 1 & 2.
    manifest_dir = tmp_path / "manifest"
    manifest_dir.mkdir()
    mrows = [{"sequence_id": f"q{i}", "sequence": "A" * 60, "holdout_flags": 0} for i in range(12)]
    pq.write_table(
        pa.Table.from_pylist(mrows, schema=MANIFEST_SCHEMA),
        manifest_dir / "shard-00000.parquet",
    )
    sampled_pq = tmp_path / "sampled.parquet"
    gate1_main(
        [
            "--mode",
            "sample",
            "--manifest-dir",
            str(manifest_dir),
            "--out-shard",
            str(sampled_pq),
            "--n-queries",
            "10",
            "--seed",
            "42",
        ]
    )
    assert pq.read_table(sampled_pq).num_rows == 10

    u30_msa = _write_synth_msa(tmp_path / "u30.parquet", depths=[2] * 10)
    full_msa = _write_synth_msa(tmp_path / "full.parquet", depths=[15, 15, 15] + [2] * 7)
    u30_pairs = _write_synth_pairs(tmp_path / "u30_pairs", n_deep=2)
    full_pairs = _write_synth_pairs(
        tmp_path / "full_pairs", n_deep=6, family_ids=["q0", "q1", "q2"]
    )
    report_json = tmp_path / "gate1_report.json"
    gate1_main(
        [
            "--mode",
            "report",
            "--u30-msa",
            str(u30_msa),
            "--full-msa",
            str(full_msa),
            "--u30-pairs",
            str(u30_pairs),
            "--full-pairs",
            str(full_pairs),
            "--u30-sec",
            "100.0",
            "--full-sec",
            "300.0",
            "--num-gpus",
            "1",
            "--disk-limit-tb",
            "2.5",
            "--out-json",
            str(report_json),
        ]
    )
    rep_data = json.loads(report_json.read_text(encoding="utf-8"))
    assert rep_data["recommendation"] == "carry_both_to_gate2"

    msa_dir = tmp_path / "msa_cli"
    msa_dir.mkdir()
    _write_synth_msa(msa_dir / "shard-00000.parquet", depths=[2] * 10)
    l1_summary = tmp_path / "l1_summary.json"
    l1_card = tmp_path / "L1_README.md"
    verify_main(
        [
            "--layer",
            "1",
            "--data-dir",
            str(msa_dir),
            "--deep-check-shards",
            "1",
            "--deep-check-rows",
            "10",
            "--no-require-all-bits",
            "--summary-out",
            str(l1_summary),
            "--card-out",
            str(l1_card),
        ]
    )
    assert json.loads(l1_summary.read_text(encoding="utf-8"))["total_rows"] == 10
    assert "config_name: msa" in l1_card.read_text(encoding="utf-8")

    l2_summary = tmp_path / "l2_summary.json"
    l2_card = tmp_path / "L2_README.md"
    verify_main(
        [
            "--layer",
            "2",
            "--data-dir",
            str(full_pairs),
            "--source",
            "uniref50",
            "--deep-check-rows",
            "6",
            "--summary-out",
            str(l2_summary),
            "--card-out",
            str(l2_card),
        ]
    )
    assert json.loads(l2_summary.read_text(encoding="utf-8"))["total_rows"] == 6
    assert "config_name: uniref50" in l2_card.read_text(encoding="utf-8")


def test_verify_layer2_rejects_missing_or_empty_exclude_dir(tmp_path: Path) -> None:
    pdir = _write_synth_pairs(tmp_path / "u50", n_deep=3, n_short=0, source="uniref50")

    missing_excl = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="not found"):
        verify_layer2(pdir, source="uniref50", exclude_pair_ids_dirs=[missing_excl])

    empty_excl = tmp_path / "empty_excl"
    empty_excl.mkdir()
    with pytest.raises(AssertionError, match="No shard-"):
        verify_layer2(pdir, source="uniref50", exclude_pair_ids_dirs=[empty_excl])


def test_load_uniref_member_counts_and_cli_uniref_train_dir(tmp_path: Path) -> None:
    # 1. String-encoded delimited / JSON / numeric members column.
    str_dir = tmp_path / "uniref_str"
    str_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "sequence_id": ["q0", "q1", "q2", "q3", "q4"],
                "members": ["a,b,c", '["x", "y"]', "15", "", None],
            }
        ),
        str_dir / "part-0.parquet",
    )
    counts_str = _load_uniref_member_counts(str_dir)
    assert counts_str == {"q0": 3, "q1": 2, "q2": 15, "q3": 1, "q4": 1}

    # 2. List-encoded members column and missing-members fallback.
    list_dir = tmp_path / "uniref_list"
    list_dir.mkdir()
    pq.write_table(
        pa.table({"sequence_id": ["q0", "q1"], "members": [["m1", "m2", "m3", "m4"], []]}),
        list_dir / "part-0.parquet",
    )
    assert _load_uniref_member_counts(list_dir) == {"q0": 4, "q1": 1}

    no_mem_dir = tmp_path / "uniref_nomem"
    no_mem_dir.mkdir()
    pq.write_table(
        pa.table({"sequence_id": ["q0", "q1"]}),
        no_mem_dir / "part-0.parquet",
    )
    assert _load_uniref_member_counts(no_mem_dir) == {"q0": 1, "q1": 1}

    # 3. Unsupported member type raises TypeError explicitly.
    bad_dir = tmp_path / "uniref_bad"
    bad_dir.mkdir()
    pq.write_table(
        pa.table({"sequence_id": ["q0"], "members": [True]}),
        bad_dir / "part-0.parquet",
    )
    with pytest.raises(TypeError, match="Unsupported member"):
        _load_uniref_member_counts(bad_dir)

    # 4. End-to-end CLI exercise of --uniref-train-dir with n_members stratification.
    manifest_dir = tmp_path / "manifest"
    manifest_dir.mkdir()
    mrows = [
        {"sequence_id": f"q{i}", "sequence": "A" * (100 if i < 6 else 1200), "holdout_flags": 0}
        for i in range(12)
    ]
    pq.write_table(
        pa.Table.from_pylist(mrows, schema=MANIFEST_SCHEMA),
        manifest_dir / "shard-00000.parquet",
    )
    uniref_dir = tmp_path / "uniref_train"
    uniref_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "sequence_id": [f"q{i}" for i in range(12)],
                "members": [
                    "m1" if i % 3 == 0 else ("m1,m2,m3" if i % 3 == 1 else "12") for i in range(12)
                ],
            }
        ),
        uniref_dir / "train-00000.parquet",
    )
    out_shard = tmp_path / "gate1_with_members.parquet"
    gate1_main(
        [
            "--mode",
            "sample",
            "--manifest-dir",
            str(manifest_dir),
            "--uniref-train-dir",
            str(uniref_dir),
            "--out-shard",
            str(out_shard),
            "--n-queries",
            "6",
            "--seed",
            "42",
        ]
    )
    tbl = pq.read_table(out_shard)
    assert tbl.num_rows == 6
    assert tbl.schema.equals(MANIFEST_SCHEMA)


def test_pair_extractor_to_gate1_report_survival_rate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    holdout_dir = tmp_path / "holdouts"
    holdout_dir.mkdir()
    for fname in (
        "bit0_exemplars.fa",
        "bit0_leaves95.fa",
        "bit1_struct.fa",
        "bit2_uniref.fa",
        "bit3_evo_val.fa",
        "bit3_evo_test.fa",
    ):
        (holdout_dir / fname).write_text(f">{fname}\n{'G' * 60}\n", encoding="utf-8")

    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    monkeypatch.setattr(pair_extractor, "run_mmseqs_screen", lambda *_a, **_kw: set())

    aas = "ACDEFGHIKLMNPQRSTVWY"
    q_base = "".join(aas[(i * 7) % 20] for i in range(80))

    def _mutate(seq: str, idxs: list[int], shift: int) -> str:
        chars = list(seq)
        for idx in idxs:
            chars[idx] = aas[(aas.index(chars[idx]) + shift) % 20]
        return "".join(chars)

    # Query with 2 valid homologs + 1 fragment failing reciprocal coverage (50/80 < 0.80)
    h1 = _mutate(q_base, [2, 12, 22, 32, 42, 52], 1)
    h2 = _mutate(q_base, [5, 15, 25, 35, 45, 55], 2)
    h_frag = q_base[:50] + "-" * 30

    def _write_msa_dir(name: str, depths: list[int]) -> Path:
        msa_dir = tmp_path / f"msa_{name}"
        msa_dir.mkdir()
        rows = []
        for idx, depth in enumerate(depths):
            qid = f"q{idx}"
            if idx == 0:
                a3m = f">{qid}\n{q_base}\n>h1\n{h1}\n>h2\n{h2}\n>frag\n{h_frag}\n"
            else:
                h_alt = _mutate(q_base, [idx + 1, idx + 11, idx + 21, idx + 31], 3)
                a3m = f">{qid}\n{q_base}\n>h_alt\n{h_alt}\n"
            rows.append(
                {
                    "sequence_id": qid,
                    "sequence": q_base,
                    "msa_a3m": a3m,
                    "msa_depth": depth,
                    "neff": float(depth),
                    "neff_sqrt_l": float(depth) / math.sqrt(len(q_base)),
                    "n_insert_seqs": 0,
                    "n_uniref30_hits": depth - 1,
                    "n_envdb_hits": 0,
                    "c30_cluster_id": f"c_{idx}",
                    "holdout_flags": 0,
                }
            )
        pq_path = msa_dir / "shard-00000.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=MSA_SCHEMA), pq_path)
        return pq_path

    u30_pq = _write_msa_dir("u30", [2, 2, 2])
    full_pq = _write_msa_dir("full", [15, 15, 2])

    u30_pairs = tmp_path / "pairs_u30"
    full_pairs = tmp_path / "pairs_full"
    for in_dir, out_dir in ((u30_pq.parent, u30_pairs), (full_pq.parent, full_pairs)):
        pair_extractor.main(
            [
                "--source",
                "uniref50_pilot",
                "--input-dir",
                str(in_dir),
                "--input-format",
                "parquet",
                "--holdout-dir",
                str(holdout_dir),
                "--out-dir",
                str(out_dir),
                "--workers",
                "1",
                "--mmseqs-bin",
                str(mmseqs_bin),
                "--align-backend",
                "biopython",
            ]
        )

    u30_summary = json.loads((u30_pairs / "summary.json").read_text(encoding="utf-8"))
    full_summary = json.loads((full_pairs / "summary.json").read_text(encoding="utf-8"))
    for meta in (u30_summary, full_summary):
        assert meta["pairs_aligned"] > 0
        assert meta["pairs_passed_filters"] == meta["extracted_raw_pairs"]
        assert meta["pairs_written"] == meta["write_summary"]["total_rows"]
        assert meta["pairs_written"] < meta["pairs_aligned"]

    report = compute_gate1_report(
        u30_pq,
        full_pq,
        u30_pairs,
        full_pairs,
        None,
        timing={"u30_sec": 50.0, "full_sec": 120.0},
    )
    for arm_name, meta in (("u30", u30_summary), ("full", full_summary)):
        arm = report["arms"][arm_name]
        assert isinstance(arm["survival_rate"], float)
        assert 0.0 < arm["survival_rate"] <= 1.0
        assert arm["survival_rate"] == pytest.approx(meta["pairs_written"] / meta["pairs_aligned"])
        assert isinstance(arm["filter_survival_rate"], float)
        assert arm["filter_survival_rate"] == pytest.approx(
            meta["pairs_passed_filters"] / meta["pairs_aligned"]
        )

    # Graceful fallback when summary.json omits top-level pairs_written but has write_summary
    fallback_summary = {k: v for k, v in u30_summary.items() if k != "pairs_written"}
    (u30_pairs / "summary.json").write_text(json.dumps(fallback_summary), encoding="utf-8")
    report_fb = compute_gate1_report(
        u30_pq,
        full_pq,
        u30_pairs,
        full_pairs,
        None,
        timing={"u30_sec": 50.0, "full_sec": 120.0},
    )
    assert report_fb["arms"]["u30"]["survival_rate"] == pytest.approx(
        u30_summary["pairs_written"] / u30_summary["pairs_aligned"]
    )


def test_verify_layer1_s3_streaming_matches_local_and_cleans_temp_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket_root = tmp_path / "s3_root"
    msa_dir = bucket_root / "verify-bucket" / "layer1"
    msa_dir.mkdir(parents=True)
    q = "A" * 60
    for shard_idx in range(3):
        rows = [
            {
                "sequence_id": f"s{shard_idx}_q{i}",
                "sequence": q,
                "msa_a3m": f">s{shard_idx}_q{i}\n{q}\n>h{i}\n{'A' * 30}gg{'C' * 30}",
                "msa_depth": 2,
                "neff": 2.0,
                "neff_sqrt_l": 2.0 / math.sqrt(60),
                "n_insert_seqs": 1,
                "n_uniref30_hits": 1,
                "n_envdb_hits": 0,
                "c30_cluster_id": f"c_{shard_idx}_{i}",
                "holdout_flags": [0, 1, 2, 4, 8][(shard_idx * 10 + i) % 5],
            }
            for i in range(10)
        ]
        pq.write_table(
            pa.Table.from_pylist(rows, schema=MSA_SCHEMA),
            msa_dir / f"shard-{shard_idx:05d}.parquet",
        )
    # Non-shard parquet should be ignored by shard-*.parquet pattern
    pq.write_table(pa.table({"x": [1]}), msa_dir / "metadata.parquet")

    log_file = tmp_path / "verify_s5cmd.log"
    mock_bin_dir = tmp_path / "mock_bin"
    mock_bin_dir.mkdir()
    mock_s5cmd = mock_bin_dir / "s5cmd"
    mock_s5cmd.write_text(
        f"""#!{sys.executable}
import fnmatch
import json
import shutil
import sys
from pathlib import Path

bucket_root = Path({str(bucket_root)!r})
log_path = Path({str(log_file)!r})

args = sys.argv[1:]
endpoint = None
if len(args) >= 2 and args[0] == "--endpoint-url":
    endpoint = args[1]
    args = args[2:]

with log_path.open("a", encoding="utf-8") as lf:
    lf.write(json.dumps({{"endpoint": endpoint, "args": args}}) + "\\n")

if args[0] == "ls":
    query = args[1]
    rel = query[len("s3://"):]
    parent_rel, pattern = rel.rsplit("/", 1)
    target_dir = bucket_root / parent_rel
    matches = sorted(
        p for p in target_dir.iterdir() if p.is_file() and fnmatch.fnmatch(p.name, pattern)
    )
    if not matches:
        sys.stderr.write(f'ERROR "ls {{query}}": no object found\\n')
        sys.exit(1)
    for path in matches:
        print(f"2026/05/01 12:00:00 {{path.stat().st_size:>12d}} {{path.name}}")
    sys.exit(0)

if args[0] == "cp":
    src_uri, dst_str = args[1], args[2]
    src_path = bucket_root / src_uri[len("s3://"):]
    Path(dst_str).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_path, dst_str)
    sys.exit(0)

sys.exit(2)
""",
        encoding="utf-8",
    )
    mock_s5cmd.chmod(0o755)
    monkeypatch.setenv("PATH", f"{mock_bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    s3_uri = "s3://verify-bucket/layer1"
    local_summary = verify_layer1(
        msa_dir, deep_check_shards=2, deep_check_rows=20, require_all_bits=True
    )

    s3_tmp = tmp_path / "verify_tmp"
    s3_summary = verify_layer1(
        s3_uri,
        deep_check_shards=2,
        deep_check_rows=20,
        require_all_bits=True,
        endpoint_url="https://verify.s3",
        prefetch=1,
        tmp_dir=s3_tmp,
        s5cmd_bin=str(mock_s5cmd),
    )
    assert s3_summary["msa_dir"] == s3_uri
    assert {k: v for k, v in s3_summary.items() if k != "msa_dir"} == {
        k: v for k, v in local_summary.items() if k != "msa_dir"
    }
    assert s3_tmp.is_dir() and list(s3_tmp.iterdir()) == []

    # Verify CLI --layer 1 over S3 with --s3-endpoint / --s3-prefetch / --tmp-dir
    cli_summary_path = tmp_path / "s3_l1_summary.json"
    cli_tmp = tmp_path / "verify_cli_tmp"
    verify_main(
        [
            "--layer",
            "1",
            "--data-dir",
            s3_uri,
            "--deep-check-shards",
            "2",
            "--deep-check-rows",
            "20",
            "--s3-endpoint",
            "https://verify.s3",
            "--s3-prefetch",
            "0",
            "--tmp-dir",
            str(cli_tmp),
            "--summary-out",
            str(cli_summary_path),
        ]
    )
    cli_summary = json.loads(cli_summary_path.read_text(encoding="utf-8"))
    assert cli_summary == s3_summary
    assert cli_tmp.is_dir() and list(cli_tmp.iterdir()) == []

    # CLI --layer 2 rejects S3 URI with clear ValueError
    with pytest.raises(ValueError, match="layer 2"):
        verify_main(["--layer", "2", "--data-dir", s3_uri, "--source", "uniref50"])

    # Failure during S3 verification still cleans up all downloaded temp shards
    bad_dir = bucket_root / "verify-bucket" / "layer1_bad"
    bad_dir.mkdir(parents=True)
    bad_rows = [
        {
            "sequence_id": f"bad_q{i}",
            "sequence": q,
            "msa_a3m": f">bad_q{i}\n{q}\n>h{i}\n{'C' * 60}",
            "msa_depth": 2,
            "neff": 2.0,
            "neff_sqrt_l": 2.0 / math.sqrt(60),
            "n_insert_seqs": 0,
            "n_uniref30_hits": 1,
            "n_envdb_hits": 0,
            "c30_cluster_id": f"c_{i}",
            "holdout_flags": 0,
        }
        for i in range(10)
    ]
    pq.write_table(
        pa.Table.from_pylist(bad_rows, schema=MSA_SCHEMA), bad_dir / "shard-00000.parquet"
    )
    err_tmp = tmp_path / "verify_err_tmp"
    with pytest.raises(AssertionError, match="insertion"):
        verify_layer1(
            "s3://verify-bucket/layer1_bad",
            deep_check_shards=1,
            deep_check_rows=10,
            require_all_bits=False,
            prefetch=1,
            tmp_dir=err_tmp,
            s5cmd_bin=str(mock_s5cmd),
        )
    assert err_tmp.is_dir() and list(err_tmp.iterdir()) == []
