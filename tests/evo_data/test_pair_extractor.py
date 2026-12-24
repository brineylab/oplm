"""Tests for tools.evo_data.pair_extractor."""

from __future__ import annotations

import gzip
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tools.evo_data.alignment import LG_ALPHABET, LG_PI
from tools.evo_data.pair_extractor import (
    SOURCE_PRESETS,
    SourceBudget,
    _CompactPairIdSet,
    _run_spilled_pipeline,
    _run_spilled_pipeline_from_shards,
    _select_spilled_exclusions,
    dedup_and_cap_pairs,
    extract_pairs_from_msa,
    filter_pairs_by_endpoint_hits,
    iter_a3m_dir_msas,
    iter_layer1_parquet_msas,
    load_pair_ids_from_dirs,
    main,
    propose_candidates,
    screen_pair_endpoints,
    write_bin_sharded_pairs,
)
from tools.evo_data.schemas import (
    BIT_EVO_VALTEST,
    BIT_STRUCTURE,
    BIT_TRROSETTA,
    BIT_UNIREF_EVAL,
    DIVERGENCE_BINS,
    MSA_SCHEMA,
    PAIR_SCHEMA,
    apply_cigar,
    canonicalize_pair,
    divergence_bin,
    shard_bucket,
)


def _sample_protein(seed: int, length: int = 120) -> str:
    rng = np.random.default_rng(seed)
    return "".join(LG_ALPHABET[i] for i in rng.choice(20, size=length, p=LG_PI))


def _mutate_positions(seq: str, positions: list[int], shift: int = 1) -> str:
    chars = list(seq)
    for pos in positions:
        chars[pos] = LG_ALPHABET[(LG_ALPHABET.index(chars[pos]) + shift) % 20]
    return "".join(chars)


def _make_holdout_bundle(holdout_dir: Path, *, include_bit3: bool = True) -> None:
    holdout_dir.mkdir(parents=True, exist_ok=True)
    seq_dummy = "A" * 60
    names = ["bit0_exemplars.fa", "bit0_leaves95.fa", "bit1_struct.fa", "bit2_uniref.fa"]
    if include_bit3:
        names.extend(["bit3_evo_val.fa", "bit3_evo_test.fa"])
    for fname in names:
        (holdout_dir / fname).write_text(f">{fname}\n{seq_dummy}\n", encoding="utf-8")


def test_source_presets_and_canonical_sources() -> None:
    expected = {
        "trrosetta": SourceBudget("trrosetta", 1500, 1000),
        "openproteinset": SourceBudget("openproteinset", 300, 200),
        "uniref50_pilot": SourceBudget("uniref50", 64, 128),
        "uniref50": SourceBudget("uniref50", 24, 128),
        "uniref50_val": SourceBudget("uniref50", 64, 32),
        "uniref50_test": SourceBudget("uniref50", 64, 32),
    }
    assert expected == SOURCE_PRESETS
    assert {b.canonical_source for b in SOURCE_PRESETS.values()} == {
        "trrosetta",
        "openproteinset",
        "uniref50",
    }


def test_propose_candidates_stratification_db_source_and_dedup() -> None:
    base = _sample_protein(11, 100)
    # 80-99% bucket (10% divergence)
    h_high1 = _mutate_positions(base, list(range(0, 100, 10)), shift=1)
    h_high2 = _mutate_positions(base, list(range(1, 100, 10)), shift=2)
    # 50-80% bucket (~35% divergence, with lowercase insertions kept intact)
    h_mid_base = _mutate_positions(base, list(range(0, 100, 3)), shift=3)
    h_mid1 = h_mid_base[:30] + "ggs" + h_mid_base[30:]
    h_mid2 = _mutate_positions(base, list(range(1, 100, 3)), shift=4)
    # 20-50% bucket (~65% divergence)
    h_low1 = _mutate_positions(base, [i for i in range(100) if i % 3 != 0], shift=5)
    h_low2 = _mutate_positions(base, [i for i in range(100) if i % 3 != 1], shift=6)

    # Duplicates and invalid sequences that must be filtered out (A3M '.' padding keeps valid seq)
    dup_query = base[:50] + "..." + base[50:]
    dup_h_high1 = h_high1.lower()  # lowercase-only copy has identical unaligned sequence
    bad_x = "X" + base[1:]
    bad_short = base[:49]
    bad_long = ("A" * 2047) + base[:0]

    a3m = "\n".join(
        [
            f">q0\n{base}",
            f">UniRef100_H1\n{h_high1}",
            f">envdb:E1\n{h_high2}",
            f">UniRef100_M1\n{h_mid1}",
            f">envdb:E2\n{h_mid2}",
            f">UniRef100_L1\n{h_low1}",
            f">envdb:E3\n{h_low2}",
            f">dup_q\n{dup_query}",
            f">dup_h\n{dup_h_high1}",
            f">bad_x\n{bad_x}",
            f">bad_short\n{bad_short}",
            f">bad_long\n{bad_long}",
        ]
    )

    cands = propose_candidates(a3m, max_proposals=12, rng=random.Random(42), source="uniref50")
    assert len(cands) == 12

    seen_unordered_seqs: set[tuple[str, str]] = set()
    query_anchored = 0
    leaf_leaf = 0
    db_sources: set[str] = set()
    for id_a, seq_a, id_b, seq_b, db_src in cands:
        assert seq_a != seq_b
        assert len(seq_a) >= 50 and len(seq_b) >= 50
        assert "X" not in seq_a and "X" not in seq_b
        assert seq_a.isupper() and seq_b.isupper()
        key = (seq_a, seq_b) if seq_a <= seq_b else (seq_b, seq_a)
        assert key not in seen_unordered_seqs
        seen_unordered_seqs.add(key)
        if id_a == "q0" or id_b == "q0":
            query_anchored += 1
        else:
            leaf_leaf += 1
        db_sources.add(db_src)

    # Lowercase insertion "ggs" was preserved in unaligned h_mid1
    all_seqs = {s for _, sa, _, sb, _ in cands for s in (sa, sb)}
    assert h_mid_base[:30] + "GGS" + h_mid_base[30:] in all_seqs
    assert query_anchored > 0 and leaf_leaf > 0
    assert db_sources.issubset({"uniref30", "envdb", "uniref30+envdb"})
    # Verify exact db_source mapping on a full proposal budget
    all_cands = propose_candidates(a3m, max_proposals=50, rng=random.Random(42), source="uniref50")
    found_db_sources = {c[4] for c in all_cands}
    assert found_db_sources == {"uniref30", "envdb", "uniref30+envdb"}

    # Canonical source trrosetta / openproteinset always emit "hhblits"
    hh_cands = propose_candidates(a3m, max_proposals=6, rng=random.Random(42), source="trrosetta")
    assert {c[4] for c in hh_cands} == {"hhblits"}


def test_extract_pairs_preserves_insertions_skips_bad_aas_and_filters_fragments() -> None:
    rng = np.random.default_rng(7)
    base = "".join(LG_ALPHABET[i] for i in rng.choice(20, size=120, p=LG_PI))
    # Mutate 18 sites (~15% divergence) + insert 3 aa lowercase in a3m + delete 2 aa
    mut_chars = list(base)
    for pos in range(5, 110, 6):
        mut_chars[pos] = LG_ALPHABET[(LG_ALPHABET.index(mut_chars[pos]) + 1) % 20]
    h1_a3m = (
        "".join(mut_chars[:40]) + "ggs" + "".join(mut_chars[40:70]) + "--" + "".join(mut_chars[72:])
    )
    # Bad homologs: non-standard AA 'X', truncated fragment (len 48), huge 60-aa insertion
    bad_x = "X" + base[1:]
    bad_frag = base[:48] + "-" * 72
    bad_indel = base[:50] + ("g" * 60) + base[50:]
    a3m = (
        f">q0\n{base}\n>h1\n{h1_a3m}\n"
        f">bad_x\n{bad_x}\n>bad_frag\n{bad_frag}\n>bad_indel\n{bad_indel}\n"
    )

    pairs = extract_pairs_from_msa(
        "q0",
        "c30_0",
        "uniref50",
        a3m,
        max_proposals=16,
        max_retained=16,
        seed=42,
        align_backend="biopython",
    )
    assert len(pairs) == 1
    p = pairs[0]
    assert p["n_ins"] + p["n_del"] == 5
    assert 0.01 <= p["distance_t"] <= 2.5
    assert p["max_indel_len"] == 3
    assert p["db_source"] == "uniref30"
    stats = apply_cigar(p["seq_a"], p["cigar"], p["seq_b"])
    assert stats.n_sub == p["n_sub"]
    assert stats.n_ins == p["n_ins"]
    assert stats.n_del == p["n_del"]
    assert stats.max_indel_len == p["max_indel_len"]


def test_extract_pairs_filters_low_reciprocal_coverage_and_excess_indel_fraction() -> None:
    base = _sample_protein(19, 120)
    # Length-60 fragment: valid length >= 50, but reciprocal coverage 60/120 = 0.50 < 0.80
    frag_60 = base[:60] + "-" * 60
    # Excessive indel fraction: two 21-aa insertions -> 42/162 = 0.259 > 0.25 (max_indel_len <= 50)
    excess_mut = _mutate_positions(base, list(range(5, 100, 10)), shift=1)
    excess_indel = excess_mut[:35] + ("g" * 21) + excess_mut[35:85] + ("g" * 21) + excess_mut[85:]

    a3m = f">q0\n{base}\n>frag_60\n{frag_60}\n>excess_indel\n{excess_indel}\n"
    pairs = extract_pairs_from_msa(
        "q0",
        "c30_0",
        "uniref50",
        a3m,
        max_proposals=16,
        max_retained=16,
        seed=42,
        align_backend="biopython",
    )
    assert pairs == []


def test_extract_pairs_canonical_flip_swaps_ins_and_del_and_uses_canonical_source() -> None:
    base_core = _sample_protein(23, 118)
    # Force query > homolog lexicographically: query starts with 'YY', homolog starts with 'AA'
    query_seq = "YY" + base_core
    mut = _mutate_positions(base_core, list(range(10, 105, 8)), shift=2)
    # Relative to query: insert 3 residues ("ggs") and delete 1 residue ("-")
    homolog_a3m = "AA" + mut[:35] + "ggs" + mut[35:75] + "-" + mut[76:]
    a3m = f">q_high\n{query_seq}\n>envdb:h_low\n{homolog_a3m}\n"

    pairs = extract_pairs_from_msa(
        "q_high",
        "c30_flip",
        "uniref50_pilot",
        a3m,
        max_proposals=8,
        max_retained=8,
        seed=42,
        align_backend="biopython",
    )
    assert len(pairs) == 1
    p = pairs[0]
    assert p["source"] == "uniref50"
    assert p["db_source"] == "uniref30+envdb"
    # Canonicalization flipped query and homolog so seq_a starts with 'AA' and seq_b with 'YY'
    assert p["seq_a"].startswith("AA")
    assert p["seq_b"].startswith("YY")
    assert p["seq_a"] < p["seq_b"]
    stats = apply_cigar(p["seq_a"], p["cigar"], p["seq_b"])
    assert p["n_sub"] == stats.n_sub
    assert p["n_ins"] == stats.n_ins
    assert p["n_del"] == stats.n_del
    assert p["max_indel_len"] == stats.max_indel_len
    assert p["n_ins"] != p["n_del"]


def test_extract_pairs_singleton_returns_empty() -> None:
    assert (
        extract_pairs_from_msa(
            "q0",
            "q0",
            "uniref50",
            f">q0\n{'A' * 80}\n",
            max_proposals=16,
            max_retained=16,
            seed=42,
        )
        == []
    )


def test_dedup_priority_subtraction_and_c30_cap() -> None:
    # 12 pairs under same c30 across short/medium/deep + 1 duplicate + 1 excluded pair_id
    recs: list[dict[str, Any]] = []
    for i in range(12):
        t = [0.1, 0.4, 1.2][i % 3]
        recs.append({"pair_id": f"pid_{i:02d}", "c30_cluster_id": "C1", "distance_t": t})
    recs.append({"pair_id": "pid_00", "c30_cluster_id": "C1", "distance_t": 0.1})  # dup
    out = dedup_and_cap_pairs(recs, c30_cap=6, exclude_pair_ids={"pid_01"}, seed=42)
    assert len(out) == 6
    assert "pid_01" not in {r["pair_id"] for r in out}
    # Bin-balanced cap keeps all 3 divergence bins represented
    assert {divergence_bin(r["distance_t"]) for r in out} == {"short", "medium", "deep"}

    # Order invariance: reversed input yields identical pair_id set
    out_rev = dedup_and_cap_pairs(
        list(reversed(recs)), c30_cap=6, exclude_pair_ids={"pid_01"}, seed=42
    )
    assert [r["pair_id"] for r in out_rev] == [r["pair_id"] for r in out]


def test_filter_pairs_by_endpoint_hits_catches_seq_b_only() -> None:
    pairs = [
        {"pair_id": "p1", "seq_a": "AAA", "seq_b": "BBB"},
        {"pair_id": "p2", "seq_a": "AAA", "seq_b": "CCC"},
        {"pair_id": "p3", "seq_a": "DDD", "seq_b": "CCC"},
    ]
    seq_to_id = {"AAA": "u0", "BBB": "u1", "CCC": "u2", "DDD": "u3"}
    kept = filter_pairs_by_endpoint_hits(pairs, {"u1"}, seq_to_id)
    assert [p["pair_id"] for p in kept] == ["p2", "p3"]
    kept_a = filter_pairs_by_endpoint_hits(pairs, {"u0"}, seq_to_id)
    assert [p["pair_id"] for p in kept_a] == ["p3"]


def test_screen_pair_endpoints_thresholds_and_bit3_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holdout_dir = tmp_path / "holdouts"
    _make_holdout_bundle(holdout_dir, include_bit3=True)
    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    pairs = [
        {"pair_id": "p_clean", "seq_a": "A" * 60, "seq_b": "C" * 60},
        {"pair_id": "p_hit_b0", "seq_a": "D" * 60, "seq_b": "E" * 60},
        {"pair_id": "p_hit_b3", "seq_a": "F" * 60, "seq_b": "G" * 60},
    ]

    recorded_calls: dict[str, tuple[float, float, int, int]] = {}
    observed_tmp_dirs: list[Path] = []

    def fake_screen(
        _mm_bin: Path,
        query_fa: Path,
        target_fa: Path,
        tmp_dir: Path,
        *,
        min_seq_id: float,
        cov: float,
        cov_mode: int,
        threads: int,
        sensitivity: float = 5.7,
    ) -> set[str]:
        expected_sens = 2.5 if min_seq_id >= 0.70 else 5.7
        assert sensitivity == pytest.approx(expected_sens)
        observed_tmp_dirs.append(tmp_dir)
        recorded_calls[target_fa.name] = (min_seq_id, cov, cov_mode, threads)
        # Parse query fasta to locate sequence IDs for 'E'*60 and 'G'*60
        seq_to_qid: dict[str, str] = {}
        cur_id = ""
        for line in query_fa.read_text(encoding="utf-8").splitlines():
            if line.startswith(">"):
                cur_id = line[1:].strip()
            elif line.strip():
                seq_to_qid[line.strip()] = cur_id
        if target_fa.name == "bit0_exemplars.fa":
            return {seq_to_qid["E" * 60]}
        if target_fa.name == "bit3_evo_test.fa":
            return {seq_to_qid["G" * 60]}
        return set()

    import tools.evo_data.pair_extractor as pe_mod

    monkeypatch.setattr(pe_mod, "run_mmseqs_screen", fake_screen)

    kept_train, stats_train = screen_pair_endpoints(
        pairs, holdout_dir, mmseqs_bin=mmseqs_bin, threads=8, screen_bit3=True
    )
    assert [p["pair_id"] for p in kept_train] == ["p_clean"]
    assert stats_train["pairs_in"] == 3
    assert stats_train["pairs_out"] == 1
    assert stats_train["unique_endpoints"] == 6
    assert recorded_calls == {
        "bit0_exemplars.fa": (0.30, 0.50, 1, 8),
        "bit0_leaves95.fa": (0.70, 0.80, 0, 8),
        "bit1_struct.fa": (0.30, 0.50, 1, 8),
        "bit2_uniref.fa": (0.70, 0.80, 0, 8),
        "bit3_evo_val.fa": (0.30, 0.50, 1, 8),
        "bit3_evo_test.fa": (0.30, 0.50, 1, 8),
    }
    assert len(observed_tmp_dirs) == 6
    assert len(set(observed_tmp_dirs)) == 6
    assert {d.name for d in observed_tmp_dirs} == {
        "bit0_exemplars",
        "bit0_leaves95",
        "bit1_struct",
        "bit2_uniref",
        "bit3_evo_val",
        "bit3_evo_test",
    }
    assert len({d.parent for d in observed_tmp_dirs}) == 1
    assert all(not d.exists() and not d.parent.exists() for d in observed_tmp_dirs)

    # With screen_bit3=False, bit3 FASTAs are neither required nor screened
    (holdout_dir / "bit3_evo_val.fa").unlink()
    (holdout_dir / "bit3_evo_test.fa").unlink()
    recorded_calls.clear()
    observed_tmp_dirs.clear()
    kept_eval, stats_eval = screen_pair_endpoints(
        pairs, holdout_dir, mmseqs_bin=mmseqs_bin, threads=4, screen_bit3=False
    )
    assert [p["pair_id"] for p in kept_eval] == ["p_clean", "p_hit_b3"]
    assert stats_eval["pairs_out"] == 2
    assert set(recorded_calls.keys()) == {
        "bit0_exemplars.fa",
        "bit0_leaves95.fa",
        "bit1_struct.fa",
        "bit2_uniref.fa",
    }
    assert len(observed_tmp_dirs) == 4 and len(set(observed_tmp_dirs)) == 4
    assert all(not d.exists() and not d.parent.exists() for d in observed_tmp_dirs)

    with pytest.raises(FileNotFoundError, match="bit3_evo_val.fa"):
        screen_pair_endpoints(
            pairs, holdout_dir, mmseqs_bin=mmseqs_bin, threads=4, screen_bit3=True
        )


def test_write_bin_sharded_pairs_roundtrip(tmp_path: Path) -> None:
    base = "ACDEFGHIKLMNPQRSTVWY" * 4
    pairs: list[dict[str, Any]] = []
    for i, t in enumerate([0.05, 0.15, 0.35, 0.65, 1.10, 2.10]):
        sb = base[:-1] + LG_ALPHABET[(i + 1) % 20]
        pairs.append(
            {
                "pair_id": f"000000000000000{i}",
                "seq_a": base,
                "seq_b": sb,
                "cigar": f"{len(base) - 1}=1X",
                "distance_t": t,
                "seq_identity": 79 / 80,
                "n_sub": 1,
                "n_ins": 0,
                "n_del": 0,
                "max_indel_len": 0,
                "family_id": f"f{i}",
                "c30_cluster_id": f"c{i}",
                "source": "trrosetta",
                "db_source": "hhblits",
            }
        )
    summary = write_bin_sharded_pairs(pairs, tmp_path / "pairs_out", pairs_per_shard=10, seed=42)
    assert summary["bins"]["short"]["rows"] == 2
    assert summary["bins"]["medium"]["rows"] == 2
    assert summary["bins"]["deep"]["rows"] == 2
    for b in DIVERGENCE_BINS:
        shard_path = tmp_path / "pairs_out" / b / "shard-00000.parquet"
        t_tbl = pq.read_table(shard_path)
        assert t_tbl.schema.equals(PAIR_SCHEMA)
        meta = pq.read_metadata(shard_path)
        assert meta.row_group(0).column(0).compression == "ZSTD"
        got_ids = t_tbl["pair_id"].to_pylist()
        expected_ids = sorted(
            [p["pair_id"] for p in pairs if divergence_bin(p["distance_t"]) == b],
            key=lambda pid: (shard_bucket(pid, 1, seed=42)[1], pid),
        )
        assert got_ids == expected_ids

    # Partial bins (only short present) should not create empty shards in medium/deep
    short_only_dir = tmp_path / "short_only"
    summary_short = write_bin_sharded_pairs(pairs[:2], short_only_dir, pairs_per_shard=1, seed=42)
    assert summary_short["bins"]["short"]["rows"] == 2
    assert summary_short["bins"]["short"]["num_shards"] == 2
    assert summary_short["bins"]["medium"]["rows"] == 0
    assert summary_short["bins"]["deep"]["rows"] == 0
    assert (short_only_dir / "short" / "shard-00000.parquet").is_file()
    assert (short_only_dir / "short" / "shard-00001.parquet").is_file()
    assert list((short_only_dir / "short").glob("*.tmp*")) == []
    assert not (short_only_dir / "medium").exists()


def test_iter_layer1_parquet_msas_and_iter_a3m_dir_msas(tmp_path: Path) -> None:
    msa_dir = tmp_path / "msa"
    msa_dir.mkdir()
    q = "A" * 60
    rows = [
        {
            "sequence_id": "clean_ok",
            "sequence": q,
            "msa_a3m": f">clean_ok\n{q}\n>h1\n{'C' * 60}",
            "msa_depth": 2,
            "neff": 2.0,
            "neff_sqrt_l": 0.25,
            "n_insert_seqs": 0,
            "n_uniref30_hits": 1,
            "n_envdb_hits": 0,
            "c30_cluster_id": "C30_A",
            "holdout_flags": 0,
        },
        {
            "sequence_id": "singleton",
            "sequence": q,
            "msa_a3m": f">singleton\n{q}",
            "msa_depth": 1,
            "neff": 1.0,
            "neff_sqrt_l": 0.12,
            "n_insert_seqs": 0,
            "n_uniref30_hits": 0,
            "n_envdb_hits": 0,
            "c30_cluster_id": "singleton",
            "holdout_flags": 0,
        },
        {
            "sequence_id": "val_reserved",
            "sequence": q,
            "msa_a3m": f">val_reserved\n{q}\n>h2\n{'D' * 60}",
            "msa_depth": 2,
            "neff": 2.0,
            "neff_sqrt_l": 0.25,
            "n_insert_seqs": 0,
            "n_uniref30_hits": 1,
            "n_envdb_hits": 0,
            "c30_cluster_id": "C30_V",
            "holdout_flags": BIT_EVO_VALTEST,
        },
        {
            "sequence_id": "val_contaminated_b0",
            "sequence": q,
            "msa_a3m": f">val_contaminated_b0\n{q}\n>h3\n{'E' * 60}",
            "msa_depth": 2,
            "neff": 2.0,
            "neff_sqrt_l": 0.25,
            "n_insert_seqs": 0,
            "n_uniref30_hits": 1,
            "n_envdb_hits": 0,
            "c30_cluster_id": "C30_BAD",
            "holdout_flags": BIT_EVO_VALTEST | BIT_TRROSETTA,
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=MSA_SCHEMA), msa_dir / "shard-00000.parquet")

    train_msas = list(iter_layer1_parquet_msas(msa_dir))
    assert [(f, c) for f, c, _ in train_msas] == [("clean_ok", "C30_A")]

    eval_msas = list(
        iter_layer1_parquet_msas(
            msa_dir,
            allowed_seq_ids={"val_reserved", "val_contaminated_b0"},
            disallowed_flag_mask=BIT_TRROSETTA | BIT_STRUCTURE | BIT_UNIREF_EVAL,
        )
    )
    assert [(f, c) for f, c, _ in eval_msas] == [("val_reserved", "C30_V")]

    # A3M directory recursion (.a3m and .a3m.gz) with unique relative stem
    a3m_dir = tmp_path / "a3ms"
    (a3m_dir / "nested").mkdir(parents=True)
    (a3m_dir / "fam_a.a3m").write_text(f">fam_a\n{q}\n", encoding="utf-8")
    with gzip.open(a3m_dir / "nested" / "fam_a.a3m.gz", "wt", encoding="utf-8") as fh:
        fh.write(f">nested_fam\n{q}\n")
    discovered = list(iter_a3m_dir_msas(a3m_dir))
    assert [(f, c) for f, c, _ in discovered] == [
        ("fam_a", "fam_a"),
        ("nested/fam_a", "nested/fam_a"),
    ]


def test_cli_end_to_end_parquet_a3m_val_split_and_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holdout_dir = tmp_path / "holdouts"
    _make_holdout_bundle(holdout_dir, include_bit3=True)
    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    q_shared = _sample_protein(101, 100)
    h_shared = _mutate_positions(q_shared, list(range(5, 95, 10)), shift=1)
    h_contam = _mutate_positions(q_shared, list(range(2, 92, 9)), shift=3)
    q_val = _sample_protein(202, 100)
    h_val = _mutate_positions(q_val, list(range(4, 94, 9)), shift=1)

    screen_targets_seen: list[set[str]] = []

    def fake_screen(
        _mm_bin: Path,
        query_fa: Path,
        target_fa: Path,
        _tmp_dir: Path,
        *,
        min_seq_id: float,
        cov: float,
        cov_mode: int,
        threads: int,
        sensitivity: float = 5.7,
    ) -> set[str]:
        if not screen_targets_seen:
            screen_targets_seen.append(set())
        screen_targets_seen[-1].add(target_fa.name)
        seq_to_qid: dict[str, str] = {}
        cur_id = ""
        for line in query_fa.read_text(encoding="utf-8").splitlines():
            if line.startswith(">"):
                cur_id = line[1:].strip()
            elif line.strip():
                seq_to_qid[line.strip()] = cur_id
        if target_fa.name == "bit1_struct.fa" and h_contam in seq_to_qid:
            return {seq_to_qid[h_contam]}
        return set()

    import tools.evo_data.pair_extractor as pe_mod

    monkeypatch.setattr(pe_mod, "run_mmseqs_screen", fake_screen)

    # 1. TrRosetta a3m-dir with workers=1 vs workers=2 (determinism + real spawn pool)
    tr_in = tmp_path / "tr_a3m"
    tr_in.mkdir()
    (tr_in / "fam0.a3m").write_text(f">fam0\n{q_shared}\n>h0\n{h_shared}\n", encoding="utf-8")

    tr_out_w1 = tmp_path / "pairs_tr_w1"
    tr_out_w2 = tmp_path / "pairs_tr_w2"
    base_tr_args = [
        "--source",
        "trrosetta",
        "--input-dir",
        str(tr_in),
        "--input-format",
        "a3m-dir",
        "--holdout-dir",
        str(holdout_dir),
        "--mmseqs-bin",
        str(mmseqs_bin),
        "--align-backend",
        "biopython",
        "--seed",
        "42",
    ]
    main([*base_tr_args, "--out-dir", str(tr_out_w1), "--workers", "1"])
    main([*base_tr_args, "--out-dir", str(tr_out_w2), "--workers", "2"])

    tr_tbl1 = pq.read_table(tr_out_w1 / "short" / "shard-00000.parquet")
    tr_tbl2 = pq.read_table(tr_out_w2 / "short" / "shard-00000.parquet")
    assert tr_tbl1.equals(tr_tbl2)
    assert tr_tbl1.num_rows == 1
    assert tr_tbl1["source"].to_pylist() == ["trrosetta"]
    assert tr_tbl1["db_source"].to_pylist() == ["hhblits"]

    # 2. UniRef50 parquet with priority subtraction (--exclude-pairs-dir) + partner screen
    u50_in = tmp_path / "u50_msa"
    u50_in.mkdir()
    q_env = _sample_protein(151, 100)
    h_env = _mutate_positions(q_env, list(range(3, 93, 9)), shift=2)
    q_both_env = _sample_protein(161, 100)
    h_both_env1 = _mutate_positions(q_both_env, list(range(2, 92, 9)), shift=1)
    h_both_env2 = _mutate_positions(q_both_env, list(range(4, 94, 9)), shift=3)
    msa_rows = [
        {
            "sequence_id": "u_train_collide",
            "sequence": q_shared,
            "msa_a3m": (
                f">u_train_collide\n{q_shared}\n"
                f">h_shared\n{h_shared}\n"  # collides with TrRosetta -> priority subtracted
                f">h_contam\n{h_contam}\n"  # dropped by endpoint screen against bit1_struct
            ),
            "msa_depth": 3,
            "neff": 2.5,
            "neff_sqrt_l": 0.25,
            "n_insert_seqs": 0,
            "n_uniref30_hits": 2,
            "n_envdb_hits": 0,
            "c30_cluster_id": "C30_TRAIN",
            "holdout_flags": 0,
        },
        {
            "sequence_id": "u_train_env",
            "sequence": q_env,
            "msa_a3m": f">u_train_env\n{q_env}\n>envdb:h_extra\n{h_env}\n",
            "msa_depth": 2,
            "neff": 2.0,
            "neff_sqrt_l": 0.2,
            "n_insert_seqs": 0,
            "n_uniref30_hits": 0,
            "n_envdb_hits": 1,
            "c30_cluster_id": "C30_ENV",
            "holdout_flags": 0,
        },
        {
            "sequence_id": "envdb:q_both_env",
            "sequence": q_both_env,
            "msa_a3m": (
                f">envdb:q_both_env\n{q_both_env}\n"
                f">envdb:h1\n{h_both_env1}\n"
                f">envdb:h2\n{h_both_env2}\n"
            ),
            "msa_depth": 3,
            "neff": 3.0,
            "neff_sqrt_l": 0.3,
            "n_insert_seqs": 0,
            "n_uniref30_hits": 0,
            "n_envdb_hits": 2,
            "c30_cluster_id": "C30_ENV_ONLY",
            "holdout_flags": 0,
        },
        {
            "sequence_id": "u_val",
            "sequence": q_val,
            "msa_a3m": f">u_val\n{q_val}\n>h_val\n{h_val}\n",
            "msa_depth": 2,
            "neff": 2.0,
            "neff_sqrt_l": 0.2,
            "n_insert_seqs": 0,
            "n_uniref30_hits": 1,
            "n_envdb_hits": 0,
            "c30_cluster_id": "C30_VAL",
            "holdout_flags": BIT_EVO_VALTEST,
        },
    ]
    pq.write_table(
        pa.Table.from_pylist(msa_rows, schema=MSA_SCHEMA),
        u50_in / "shard-00000.parquet",
    )

    u50_out = tmp_path / "pairs_u50"
    main(
        [
            "--source",
            "uniref50",
            "--input-dir",
            str(u50_in),
            "--input-format",
            "parquet",
            "--holdout-dir",
            str(holdout_dir),
            "--out-dir",
            str(u50_out),
            "--exclude-pairs-dir",
            str(tr_out_w1),
            "--workers",
            "1",
            "--mmseqs-bin",
            str(mmseqs_bin),
            "--align-backend",
            "biopython",
            "--max-proposals",
            "4",
        ]
    )
    u50_all_ids = load_pair_ids_from_dirs([u50_out])
    assert len(u50_all_ids) >= 2
    assert u50_all_ids.isdisjoint(load_pair_ids_from_dirs([tr_out_w1]))
    u50_tables = [pq.read_table(p) for p in sorted(u50_out.rglob("*.parquet"))]
    u50_sources = {s for tbl in u50_tables for s in tbl["source"].to_pylist()}
    u50_db_sources = {s for tbl in u50_tables for s in tbl["db_source"].to_pylist()}
    assert u50_sources == {"uniref50"}
    assert u50_db_sources == {"uniref30+envdb", "envdb"}
    # Contaminated h_contam partner must have been dropped by endpoint screening
    u50_endpoints = {
        s for tbl in u50_tables for s in (tbl["seq_a"].to_pylist() + tbl["seq_b"].to_pylist())
    }
    assert h_contam not in u50_endpoints

    # 3. uniref50_val requires --bit3-split-json and skips Bit 3 screening (screen_bit3=False)
    with pytest.raises(ValueError, match="bit3-split-json"):
        main(
            [
                "--source",
                "uniref50_val",
                "--input-dir",
                str(u50_in),
                "--input-format",
                "parquet",
                "--holdout-dir",
                str(holdout_dir),
                "--out-dir",
                str(tmp_path / "pairs_val_err"),
                "--mmseqs-bin",
                str(mmseqs_bin),
            ]
        )

    split_json = tmp_path / "bit3_split.json"
    split_json.write_text(json.dumps({"val": ["u_val"], "test": []}), encoding="utf-8")
    screen_targets_seen.clear()
    val_out = tmp_path / "pairs_u50_val"
    main(
        [
            "--source",
            "uniref50_val",
            "--input-dir",
            str(u50_in),
            "--input-format",
            "parquet",
            "--holdout-dir",
            str(holdout_dir),
            "--out-dir",
            str(val_out),
            "--exclude-pairs-dir",
            str(tr_out_w1),
            "--exclude-pairs-dir",
            str(u50_out),
            "--bit3-split-json",
            str(split_json),
            "--workers",
            "1",
            "--mmseqs-bin",
            str(mmseqs_bin),
            "--align-backend",
            "biopython",
        ]
    )
    val_tbl = pq.read_table(val_out / "short" / "shard-00000.parquet")
    assert val_tbl.num_rows == 1
    assert val_tbl["family_id"].to_pylist() == ["u_val"]
    assert val_tbl["source"].to_pylist() == ["uniref50"]
    assert screen_targets_seen == [
        {"bit0_exemplars.fa", "bit0_leaves95.fa", "bit1_struct.fa", "bit2_uniref.fa"}
    ]

    # 4. Upfront missing mmseqs binary fails before creating outputs
    with pytest.raises(FileNotFoundError, match="mmseqs"):
        main(
            [
                "--source",
                "trrosetta",
                "--input-dir",
                str(tr_in),
                "--input-format",
                "a3m-dir",
                "--holdout-dir",
                str(holdout_dir),
                "--out-dir",
                str(tmp_path / "pairs_missing_mm"),
                "--mmseqs-bin",
                str(tmp_path / "missing_mmseqs"),
            ]
        )


def test_compact_pair_id_set_and_spilled_exclusion_strategies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hex_a = canonicalize_pair("A" * 60, "C" * 60, "60X")[3]
    hex_b = "0000000000000000"
    hex_c = "ffffffffffffffff"
    non_hex = "pid_custom"

    cset = _CompactPairIdSet.from_ids([hex_c, hex_a, hex_b, hex_a, non_hex])
    assert len(cset) == 4
    assert bool(cset) is True
    mask = cset.contains_mask([hex_a, "1234567890abcdef", hex_b, hex_c, non_hex, "other"])
    assert mask.tolist() == [True, False, True, True, True, False]

    empty_set = _CompactPairIdSet.empty()
    assert len(empty_set) == 0 and bool(empty_set) is False
    assert empty_set.contains_mask([hex_a]).tolist() == [False]

    # Write 20 excluded pair_ids into exclude_dir, and 2 candidate pair_ids into pair_stage
    excl_dir = tmp_path / "excl"
    excl_dir.mkdir()
    excl_ids = [f"{i:016x}" for i in range(20)]
    pq.write_table(pa.table({"pair_id": excl_ids}), excl_dir / "shard-00000.parquet")

    pair_stage = tmp_path / "pair_stage"
    pair_stage.mkdir(parents=True)
    pq.write_table(
        pa.table({"pair_id": [excl_ids[5], "aaaaaaaaaaaaaaaa"]}),
        pair_stage / "b_00000.parquet",
    )

    # Strategy 1 (extracted_total * 4 <= total_exclude_rows): must NOT call from_parquet_dirs
    orig_from_dirs = _CompactPairIdSet.from_parquet_dirs

    def fail_if_called(_cls: Any, _dirs: Any) -> Any:
        raise AssertionError("Strategy 1 should stream exclude dirs instead of loading all IDs")

    monkeypatch.setattr(_CompactPairIdSet, "from_parquet_dirs", classmethod(fail_if_called))
    res_small, n_excl = _select_spilled_exclusions([excl_dir], pair_stage, extracted_total=2)
    assert n_excl == 20
    assert len(res_small) == 1
    assert res_small.contains_mask([excl_ids[5], excl_ids[0], "aaaaaaaaaaaaaaaa"]).tolist() == [
        True,
        False,
        False,
    ]

    # Strategy 2 (large extracted_total relative to exclude_dir_rows): uses compact uint64 array
    monkeypatch.setattr(_CompactPairIdSet, "from_parquet_dirs", orig_from_dirs)
    res_large, n_excl2 = _select_spilled_exclusions([excl_dir], pair_stage, extracted_total=15)
    assert n_excl2 == 20
    assert len(res_large) == 20
    assert res_large.contains_mask([excl_ids[0], excl_ids[19], "aaaaaaaaaaaaaaaa"]).tolist() == [
        True,
        True,
        False,
    ]


def test_spilled_pipeline_matches_in_memory_pipeline_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holdout_dir = tmp_path / "holdouts"
    _make_holdout_bundle(holdout_dir, include_bit3=True)
    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    # Build MSAs spanning short, medium, and deep distances, plus cross-c30 dup and endpoint hit.
    q_cap = _sample_protein(301, 100)
    h_short = [
        _mutate_positions(q_cap, list(range(k, 90, 12)), shift=(k % 5) + 1) for k in range(3)
    ]
    h_med = [_mutate_positions(q_cap, list(range(k, 95, 3)), shift=(k % 5) + 1) for k in range(3)]
    h_deep = [
        _mutate_positions(q_cap, [i for i in range(100) if (i + k) % 3 != 0], shift=(k % 5) + 1)
        for k in range(3)
    ]
    h_contam = _mutate_positions(q_cap, list(range(1, 95, 11)), shift=4)

    q_dup = _sample_protein(302, 100)
    h_dup = _mutate_positions(q_dup, list(range(2, 92, 10)), shift=2)
    q_excl = _sample_protein(303, 100)
    h_excl = _mutate_positions(q_excl, list(range(3, 93, 10)), shift=3)

    msas = [
        (
            "fam_cap",
            "C_CAP",
            "\n".join(
                [f">fam_cap\n{q_cap}"]
                + [f">hs_{i}\n{s}" for i, s in enumerate(h_short)]
                + [f">hm_{i}\n{s}" for i, s in enumerate(h_med)]
                + [f">hd_{i}\n{s}" for i, s in enumerate(h_deep)]
                + [f">h_contam\n{h_contam}"]
            ),
        ),
        ("fam_dup_a", "C_DUP_A", f">fam_dup_a\n{q_dup}\n>hd\n{h_dup}\n"),
        ("fam_dup_b", "C_DUP_B", f">fam_dup_b\n{q_dup}\n>hd\n{h_dup}\n"),
        ("fam_excl", "C_EXCL", f">fam_excl\n{q_excl}\n>he\n{h_excl}\n"),
    ]

    # Pre-seed exclude_dir with the exact pair_id from (q_excl, h_excl)
    excl_pairs = extract_pairs_from_msa(
        "fam_excl",
        "C_EXCL",
        "uniref50",
        msas[3][2],
        max_proposals=8,
        max_retained=8,
        seed=42,
        align_backend="biopython",
    )
    assert len(excl_pairs) == 1
    excl_dir = tmp_path / "prior_pairs"
    write_bin_sharded_pairs(excl_pairs, excl_dir, pairs_per_shard=10, seed=42)

    def fake_screen(
        _mm_bin: Path,
        query_fa: Path,
        target_fa: Path,
        _tmp_dir: Path,
        *,
        min_seq_id: float,
        cov: float,
        cov_mode: int,
        threads: int,
        sensitivity: float = 5.7,
    ) -> set[str]:
        seq_to_qid: dict[str, str] = {}
        cur_id = ""
        for line in query_fa.read_text(encoding="utf-8").splitlines():
            if line.startswith(">"):
                cur_id = line[1:].strip()
            elif line.strip():
                seq_to_qid[line.strip()] = cur_id
        if target_fa.name == "bit1_struct.fa" and h_contam in seq_to_qid:
            return {seq_to_qid[h_contam]}
        return set()

    import tools.evo_data.pair_extractor as pe_mod

    monkeypatch.setattr(pe_mod, "run_mmseqs_screen", fake_screen)

    # 1. In-memory reference pipeline
    raw_inmem: list[dict[str, Any]] = []
    for fid, c30_id, a3m in msas:
        raw_inmem.extend(
            extract_pairs_from_msa(
                fid,
                c30_id,
                "uniref50",
                a3m,
                max_proposals=16,
                max_retained=16,
                seed=42,
                align_backend="biopython",
            )
        )
    excl_ids = load_pair_ids_from_dirs([excl_dir])
    capped_inmem = dedup_and_cap_pairs(raw_inmem, c30_cap=4, exclude_pair_ids=excl_ids, seed=42)
    screened_inmem, _ = screen_pair_endpoints(
        capped_inmem, holdout_dir, mmseqs_bin=mmseqs_bin, threads=1, screen_bit3=True
    )
    inmem_out = tmp_path / "inmem_out"
    write_bin_sharded_pairs(screened_inmem, inmem_out, pairs_per_shard=2, seed=42)

    # 2. Out-of-core spilled pipeline forced to flush every 2 rows across 3 buckets
    scratch_root = tmp_path / "scratch_tmp"
    scratch_root.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch_root))

    spilled_out = tmp_path / "spilled_out"
    summary = _run_spilled_pipeline(
        msas,
        source="uniref50",
        holdout_dir=holdout_dir,
        out_dir=spilled_out,
        exclude_pairs_dirs=[excl_dir],
        mmseqs_bin=mmseqs_bin,
        align_backend="biopython",
        max_proposals=16,
        c30_cap=4,
        pairs_per_shard=2,
        workers=1,
        seed=42,
        screen_bit3=True,
        spill_buckets=3,
        spill_flush_rows=2,
    )
    assert summary["write_summary"]["total_rows"] == len(screened_inmem)
    assert list(scratch_root.iterdir()) == []

    # Verify bit-for-bit identical Parquet files across every bin and shard
    inmem_rel = sorted(p.relative_to(inmem_out) for p in inmem_out.rglob("*.parquet"))
    spilled_rel = sorted(p.relative_to(spilled_out) for p in spilled_out.rglob("*.parquet"))
    assert inmem_rel == spilled_rel and len(inmem_rel) >= 2
    for rel_path in inmem_rel:
        assert pq.read_table(spilled_out / rel_path).equals(pq.read_table(inmem_out / rel_path))


def test_sigterm_cleans_up_screen_and_spilled_scratch_dirs(tmp_path: Path) -> None:
    holdout_dir = tmp_path / "holdouts"
    _make_holdout_bundle(holdout_dir, include_bit3=True)

    scratch_root = tmp_path / "scratch_tmp"
    scratch_root.mkdir()
    ready_file = tmp_path / "mmseqs_ready"

    # Fake mmseqs script signals readiness once 'search' begins and waits for SIGTERM.
    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text(
        "\n".join(
            [
                "#!/bin/sh",
                'if [ "$1" = "search" ]; then',
                f'  echo "$4" > "{ready_file}"',
                "  sleep 30",
                "fi",
                "exit 0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mmseqs_bin.chmod(0o755)

    repo_root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "PYTHONPATH": str(repo_root),
        "TMPDIR": str(scratch_root),
    }

    # Part A: SIGTERM inside screen_pair_endpoints deletes evo_endpoint_screen_* temp dir
    script_screen = (
        "from pathlib import Path\n"
        "from tools.evo_data.pair_extractor import screen_pair_endpoints\n"
        f"pairs = [{{'pair_id': 'p1', 'seq_a': {'A' * 60!r}, 'seq_b': {'C' * 60!r}}}]\n"
        f"screen_pair_endpoints(pairs, Path({str(holdout_dir)!r}), "
        f"mmseqs_bin=Path({str(mmseqs_bin)!r}), threads=1, screen_bit3=True)\n"
    )
    proc_screen = subprocess.Popen(
        [sys.executable, "-c", script_screen],
        env=env,
        cwd=str(repo_root),
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists():
            if proc_screen.poll() is not None:
                raise AssertionError(
                    f"screen_pair_endpoints child exited early ({proc_screen.returncode})"
                )
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for fake mmseqs search in Part A")
            time.sleep(0.05)

        assert any(p.name.startswith("evo_endpoint_screen_") for p in scratch_root.iterdir())
        os.kill(proc_screen.pid, signal.SIGTERM)
        rc = proc_screen.wait(timeout=10.0)
        assert rc != 0
    finally:
        if proc_screen.poll() is None:
            proc_screen.kill()
            proc_screen.wait(timeout=5.0)
    assert list(scratch_root.iterdir()) == []

    # Part B: SIGTERM during CLI main() deletes evo_pairs_work_* and screen dirs
    ready_file.unlink(missing_ok=True)
    tr_in = tmp_path / "tr_a3m"
    tr_in.mkdir()
    q = _sample_protein(401, 80)
    h = _mutate_positions(q, list(range(5, 75, 10)), shift=1)
    (tr_in / "fam0.a3m").write_text(f">fam0\n{q}\n>h0\n{h}\n", encoding="utf-8")

    out_dir = tmp_path / "out_sigterm"
    proc_cli = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tools.evo_data.pair_extractor",
            "--source",
            "trrosetta",
            "--input-dir",
            str(tr_in),
            "--input-format",
            "a3m-dir",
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
        ],
        env=env,
        cwd=str(repo_root),
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists():
            if proc_cli.poll() is not None:
                raise AssertionError(f"CLI child exited early ({proc_cli.returncode})")
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for fake mmseqs search in Part B")
            time.sleep(0.05)

        assert any(p.name.startswith("evo_pairs_work_") for p in scratch_root.iterdir())
        os.kill(proc_cli.pid, signal.SIGTERM)
        rc = proc_cli.wait(timeout=10.0)
        assert rc != 0
    finally:
        if proc_cli.poll() is None:
            proc_cli.kill()
            proc_cli.wait(timeout=5.0)
    assert list(scratch_root.iterdir()) == []


def test_spilled_pipeline_scratch_files_stay_bounded_across_many_flushes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holdout_dir = tmp_path / "holdouts"
    _make_holdout_bundle(holdout_dir, include_bit3=True)
    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    # Build 20 MSAs each with 9 homologs (3 short, 3 medium, 3 deep) -> ~180+ pairs
    msas: list[tuple[str, str, str]] = []
    for m_idx in range(20):
        q = _sample_protein(500 + m_idx, 90)
        hs = [_mutate_positions(q, list(range(k, 85, 11)), shift=(k % 5) + 1) for k in range(3)]
        hm = [_mutate_positions(q, list(range(k, 85, 3)), shift=(k % 5) + 1) for k in range(3)]
        hd = [
            _mutate_positions(q, [i for i in range(90) if (i + k) % 3 != 0], shift=(k % 5) + 1)
            for k in range(3)
        ]
        a3m = "\n".join(
            [f">fam_{m_idx}\n{q}"] + [f">h_{i}\n{s}" for i, s in enumerate(hs + hm + hd)]
        )
        msas.append((f"fam_{m_idx}", f"C_{m_idx}", a3m))

    import tools.evo_data.pair_extractor as pe_mod

    monkeypatch.setattr(
        pe_mod,
        "run_mmseqs_screen",
        lambda *_args, **_kwargs: set(),
    )
    # Force multi-pass shard fan-out (max 3 writers open at once when num_shards > 3)
    monkeypatch.setattr(pe_mod, "_MAX_OPEN_WRITERS", 3)

    real_parquet_writer = pq.ParquetWriter
    created_paths: list[Path] = []
    write_calls_by_stage: dict[str, int] = {
        "pair_stage": 0,
        "c30_stage": 0,
        "ep_stage": 0,
        "bin_stage": 0,
        "shard_stage": 0,
    }
    open_count = 0
    peak_open = 0

    class SpyParquetWriter:
        def __init__(self, where: Any, schema: pa.Schema, **kwargs: Any) -> None:
            nonlocal open_count, peak_open
            path = Path(where)
            created_paths.append(path)
            self._path = path
            self._inner = real_parquet_writer(where, schema, **kwargs)
            self._closed = False
            open_count += 1
            peak_open = max(peak_open, open_count)

        def write_table(self, table: pa.Table) -> None:
            for stage in write_calls_by_stage:
                if stage in self._path.parts:
                    write_calls_by_stage[stage] += 1
                    break
            self._inner.write_table(table)

        def close(self) -> None:
            nonlocal open_count
            if not self._closed:
                self._closed = True
                open_count -= 1
                self._inner.close()

    monkeypatch.setattr(pe_mod.pq, "ParquetWriter", SpyParquetWriter)

    scratch_root = tmp_path / "scratch_tmp"
    scratch_root.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch_root))

    out_dir = tmp_path / "bounded_out"
    summary = _run_spilled_pipeline(
        msas,
        source="uniref50",
        holdout_dir=holdout_dir,
        out_dir=out_dir,
        exclude_pairs_dirs=[],
        mmseqs_bin=mmseqs_bin,
        align_backend="biopython",
        max_proposals=16,
        c30_cap=32,
        pairs_per_shard=6,
        workers=1,
        seed=42,
        screen_bit3=True,
        spill_buckets=4,
        spill_flush_rows=4,
    )

    total_rows = summary["write_summary"]["total_rows"]
    assert total_rows >= 150
    assert open_count == 0
    assert (
        peak_open <= 4
    )  # pair_stage/c30_stage use spill_buckets=4; shard_stage <= _MAX_OPEN_WRITERS=3
    assert list(scratch_root.iterdir()) == []

    # Verify many flush cycles occurred yet scratch file counts stayed O(buckets) / O(shards)
    by_stage: dict[str, set[Path]] = {k: set() for k in write_calls_by_stage}
    for p in created_paths:
        for stage in by_stage:
            if stage in p.parts:
                by_stage[stage].add(p)
                break

    assert write_calls_by_stage["pair_stage"] >= 30
    assert write_calls_by_stage["c30_stage"] > len(by_stage["c30_stage"])
    assert write_calls_by_stage["ep_stage"] > len(by_stage["ep_stage"])
    assert write_calls_by_stage["bin_stage"] > len(by_stage["bin_stage"])

    assert 1 <= len(by_stage["pair_stage"]) <= 4
    assert 1 <= len(by_stage["c30_stage"]) <= 4
    assert 1 <= len(by_stage["ep_stage"]) <= 4
    assert 1 <= len(by_stage["bin_stage"]) <= 3
    total_output_shards = sum(b["num_shards"] for b in summary["write_summary"]["bins"].values())
    assert total_output_shards >= 10
    assert len(by_stage["shard_stage"]) <= 2 * total_output_shards
    # Ensure shard_stage used multi-pass coarse fan-out under _MAX_OPEN_WRITERS=3
    assert any(p.name.startswith("g_") for p in by_stage["shard_stage"])
    assert any(p.name.startswith("s_") for p in by_stage["shard_stage"])
    for out_pq in sorted(out_dir.rglob("*.parquet")):
        assert pq.read_table(out_pq).schema.equals(PAIR_SCHEMA)


def test_tmp_dir_cli_and_empty_holdout_fasta_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holdout_dir = tmp_path / "holdouts"
    _make_holdout_bundle(holdout_dir, include_bit3=True)
    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    # 1. Empty or header-only Bit 0 FASTAs fail loudly instead of disabling screening.
    (holdout_dir / "bit0_exemplars.fa").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        screen_pair_endpoints(
            [{"pair_id": "p1", "seq_a": "A" * 60, "seq_b": "C" * 60}],
            holdout_dir,
            mmseqs_bin=mmseqs_bin,
            threads=1,
            screen_bit3=True,
        )

    tr_in = tmp_path / "tr_a3m"
    tr_in.mkdir()
    q = _sample_protein(601, 80)
    h = _mutate_positions(q, list(range(4, 74, 10)), shift=1)
    (tr_in / "fam0.a3m").write_text(f">fam0\n{q}\n>h0\n{h}\n", encoding="utf-8")

    _make_holdout_bundle(holdout_dir, include_bit3=True)
    (holdout_dir / "bit0_leaves95.fa").write_text(">only_header\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        main(
            [
                "--source",
                "trrosetta",
                "--input-dir",
                str(tr_in),
                "--input-format",
                "a3m-dir",
                "--holdout-dir",
                str(holdout_dir),
                "--out-dir",
                str(tmp_path / "pairs_err"),
                "--mmseqs-bin",
                str(mmseqs_bin),
                "--align-backend",
                "biopython",
            ]
        )

    # 2. --tmp-dir / tmp_parent redirects all temporary spill & endpoint screen directories.
    _make_holdout_bundle(holdout_dir, include_bit3=True)
    observed_screen_tmp_dirs: list[Path] = []

    def _spy_screen(
        _mm_bin: Path,
        _query_fa: Path,
        _target_fa: Path,
        screen_tmp: Path,
        **_kwargs: Any,
    ) -> set[str]:
        observed_screen_tmp_dirs.append(screen_tmp)
        return set()

    import tools.evo_data.pair_extractor as pe_mod

    monkeypatch.setattr(pe_mod, "run_mmseqs_screen", _spy_screen)

    screen_parent = tmp_path / "screen_tmp_parent"
    screen_pair_endpoints(
        [{"pair_id": "p1", "seq_a": "A" * 60, "seq_b": "C" * 60}],
        holdout_dir,
        mmseqs_bin=mmseqs_bin,
        threads=1,
        screen_bit3=False,
        tmp_parent=screen_parent,
    )
    assert screen_parent.is_dir()
    assert len(observed_screen_tmp_dirs) == 4
    assert all(p.is_relative_to(screen_parent) for p in observed_screen_tmp_dirs)
    assert list(screen_parent.iterdir()) == []

    observed_screen_tmp_dirs.clear()
    cli_tmp_dir = tmp_path / "nested_cli_tmp" / "work"
    cli_out_dir = tmp_path / "pairs_custom_tmp"
    main(
        [
            "--source",
            "trrosetta",
            "--input-dir",
            str(tr_in),
            "--input-format",
            "a3m-dir",
            "--holdout-dir",
            str(holdout_dir),
            "--out-dir",
            str(cli_out_dir),
            "--workers",
            "1",
            "--mmseqs-bin",
            str(mmseqs_bin),
            "--align-backend",
            "biopython",
            "--tmp-dir",
            str(cli_tmp_dir),
        ]
    )
    assert cli_tmp_dir.is_dir()
    assert len(observed_screen_tmp_dirs) == 6
    assert all(p.is_relative_to(cli_tmp_dir) for p in observed_screen_tmp_dirs)
    assert any(
        part.startswith("evo_pairs_work_") for p in observed_screen_tmp_dirs for part in p.parts
    )
    assert list(cli_tmp_dir.iterdir()) == []
    assert (cli_out_dir / "summary.json").is_file()


def _make_mock_s5cmd(
    bin_dir: Path,
    bucket_root: Path,
    *,
    log_file: Path,
) -> Path:
    """Create an executable mock ``s5cmd`` script serving local files under ``bucket_root``."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "s5cmd"
    script.write_text(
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

cmd = args[0]
if cmd == "ls":
    query = args[1]
    assert query.startswith("s3://"), f"unexpected ls query: {{query}}"
    rel = query[len("s3://"):]
    parent_rel, pattern = rel.rsplit("/", 1)
    target_dir = bucket_root / parent_rel
    if not target_dir.is_dir():
        sys.stderr.write(f'ERROR "ls {{query}}": no object found\\n')
        sys.exit(1)
    matches = sorted(
        p for p in target_dir.iterdir() if p.is_file() and fnmatch.fnmatch(p.name, pattern)
    )
    if not matches:
        sys.stderr.write(f'ERROR "ls {{query}}": no object found\\n')
        sys.exit(1)
    for path in matches:
        size = path.stat().st_size
        print(f"2026/05/01 12:00:00 {{size:>12d}} {{path.name}}")
    sys.exit(0)

if cmd == "cp":
    src_uri, dst_str = args[1], args[2]
    assert src_uri.startswith("s3://"), f"unexpected cp source: {{src_uri}}"
    rel = src_uri[len("s3://"):]
    src_path = bucket_root / rel
    if not src_path.is_file():
        sys.stderr.write(f'ERROR "cp {{src_uri}}": no object found\\n')
        sys.exit(1)
    dst_path = Path(dst_str)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_path, dst_path)
    sys.exit(0)

sys.stderr.write(f"unsupported mock s5cmd subcommand: {{cmd}}\\n")
sys.exit(2)
""",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _build_multi_shard_layer1_corpus(msa_dir: Path) -> tuple[list[Path], str]:
    """Write 3 Layer 1 Parquet shards with short/medium/deep pairs and cross-shard duplicates."""
    msa_dir.mkdir(parents=True, exist_ok=True)

    q_dup = _sample_protein(700, 100)
    h_dup = _mutate_positions(q_dup, list(range(3, 93, 10)), shift=2)
    h_contam = _mutate_positions(q_dup, list(range(1, 91, 9)), shift=4)

    def _make_msa_row(
        seq_id: str, c30_id: str, seed_idx: int, *, extra: str = ""
    ) -> dict[str, Any]:
        q = _sample_protein(seed_idx, 100)
        h_s = _mutate_positions(q, list(range(2, 92, 11)), shift=1)
        h_m = _mutate_positions(q, list(range(1, 95, 3)), shift=2)
        h_d = _mutate_positions(q, [i for i in range(100) if i % 3 != 0], shift=3)
        a3m_lines = [
            f">{seq_id}\n{q}",
            f">hs\n{h_s}",
            f">envdb:hm\n{h_m}",
            f">hd\n{h_d}",
        ]
        if extra:
            a3m_lines.append(extra)
        return {
            "sequence_id": seq_id,
            "sequence": q,
            "msa_a3m": "\n".join(a3m_lines) + "\n",
            "msa_depth": 4 + (1 if extra else 0),
            "neff": 3.5,
            "neff_sqrt_l": 0.35,
            "n_insert_seqs": 0,
            "n_uniref30_hits": 2,
            "n_envdb_hits": 1,
            "c30_cluster_id": c30_id,
            "holdout_flags": 0,
        }

    shard_rows = [
        [
            _make_msa_row("s0_m0", "C_SHARED", 701),
            {
                "sequence_id": "s0_dup",
                "sequence": q_dup,
                "msa_a3m": f">s0_dup\n{q_dup}\n>h_dup\n{h_dup}\n>h_contam\n{h_contam}\n",
                "msa_depth": 3,
                "neff": 2.5,
                "neff_sqrt_l": 0.25,
                "n_insert_seqs": 0,
                "n_uniref30_hits": 2,
                "n_envdb_hits": 0,
                "c30_cluster_id": "C_DUP_0",
                "holdout_flags": 0,
            },
        ],
        [
            _make_msa_row("s1_m0", "C_SHARED", 711),
            _make_msa_row("s1_m1", "C_SHARD1", 712),
        ],
        [
            _make_msa_row("s2_m0", "C_SHARD2", 721),
            {
                "sequence_id": "s2_dup",
                "sequence": q_dup,
                "msa_a3m": f">s2_dup\n{q_dup}\n>h_dup\n{h_dup}\n",
                "msa_depth": 2,
                "neff": 2.0,
                "neff_sqrt_l": 0.2,
                "n_insert_seqs": 0,
                "n_uniref30_hits": 1,
                "n_envdb_hits": 0,
                "c30_cluster_id": "C_DUP_2",
                "holdout_flags": 0,
            },
        ],
    ]

    paths: list[Path] = []
    for idx, rows in enumerate(shard_rows):
        p = msa_dir / f"shard-{idx:05d}.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=MSA_SCHEMA), p)
        paths.append(p)
    return paths, h_contam


def _assert_pair_dirs_identical(dir_a: Path, dir_b: Path) -> None:
    rel_a = sorted(p.relative_to(dir_a) for p in dir_a.rglob("*.parquet"))
    rel_b = sorted(p.relative_to(dir_b) for p in dir_b.rglob("*.parquet"))
    assert rel_a == rel_b and len(rel_a) >= 2
    for rel in rel_a:
        assert pq.read_table(dir_a / rel).equals(pq.read_table(dir_b / rel))


def test_s3_streamed_pair_extractor_matches_local_and_cleans_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holdout_dir = tmp_path / "holdouts"
    _make_holdout_bundle(holdout_dir, include_bit3=True)
    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    bucket_root = tmp_path / "s3_root"
    local_msa_dir = bucket_root / "test-bucket" / "layer1"
    _, h_contam = _build_multi_shard_layer1_corpus(local_msa_dir)
    s3_uri = "s3://test-bucket/layer1"

    log_file = tmp_path / "s5cmd.log"
    mock_bin_dir = tmp_path / "mock_bin"
    mock_s5cmd = _make_mock_s5cmd(mock_bin_dir, bucket_root, log_file=log_file)
    monkeypatch.setenv("PATH", f"{mock_bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    def fake_screen(
        _mm_bin: Path,
        query_fa: Path,
        target_fa: Path,
        _tmp_dir: Path,
        **_kwargs: Any,
    ) -> set[str]:
        seq_to_qid: dict[str, str] = {}
        cur_id = ""
        for line in query_fa.read_text(encoding="utf-8").splitlines():
            if line.startswith(">"):
                cur_id = line[1:].strip()
            elif line.strip():
                seq_to_qid[line.strip()] = cur_id
        if target_fa.name == "bit1_struct.fa" and h_contam in seq_to_qid:
            return {seq_to_qid[h_contam]}
        return set()

    import tools.evo_data.pair_extractor as pe_mod

    monkeypatch.setattr(pe_mod, "run_mmseqs_screen", fake_screen)

    # 0. iter_layer1_parquet_msas over S3 matches local identically and cleans up cache
    s3_iter_cache = tmp_path / "iter_cache"
    local_msas = list(iter_layer1_parquet_msas(local_msa_dir))
    s3_msas = list(
        iter_layer1_parquet_msas(
            s3_uri,
            endpoint_url="https://mock.s3",
            prefetch=1,
            cache_dir=s3_iter_cache,
            s5cmd_bin=str(mock_s5cmd),
        )
    )
    assert s3_msas == local_msas
    assert not s3_iter_cache.exists()
    log_file.unlink(missing_ok=True)

    # 1. Local baseline via main()
    local_out = tmp_path / "out_local"
    local_tmp = tmp_path / "tmp_local"
    base_args = [
        "--source",
        "uniref50",
        "--input-format",
        "parquet",
        "--holdout-dir",
        str(holdout_dir),
        "--workers",
        "1",
        "--mmseqs-bin",
        str(mmseqs_bin),
        "--align-backend",
        "biopython",
        "--max-proposals",
        "8",
        "--c30-cap",
        "4",
        "--pairs-per-shard",
        "4",
        "--seed",
        "42",
    ]
    main(
        [
            *base_args,
            "--input-dir",
            str(local_msa_dir),
            "--out-dir",
            str(local_out),
            "--tmp-dir",
            str(local_tmp),
        ]
    )
    assert list(local_tmp.iterdir()) == []

    # 2. S3-streamed main() with --s3-endpoint and --s3-prefetch 1
    s3_out = tmp_path / "out_s3"
    s3_tmp = tmp_path / "tmp_s3"
    main(
        [
            *base_args,
            "--input-dir",
            s3_uri,
            "--out-dir",
            str(s3_out),
            "--tmp-dir",
            str(s3_tmp),
            "--s3-endpoint",
            "https://mock.s3",
            "--s3-prefetch",
            "1",
        ]
    )
    _assert_pair_dirs_identical(local_out, s3_out)
    assert list(s3_tmp.iterdir()) == []

    local_summary = json.loads((local_out / "summary.json").read_text(encoding="utf-8"))
    s3_summary = json.loads((s3_out / "summary.json").read_text(encoding="utf-8"))
    for key in (
        "msas_processed",
        "pairs_aligned",
        "pairs_passed_filters",
        "pairs_written",
        "deduped_pairs",
        "screen_stats",
    ):
        assert s3_summary[key] == local_summary[key]
    assert s3_summary["write_summary"]["bins"] == local_summary["write_summary"]["bins"]
    assert s3_summary["input_dir"] == s3_uri

    # Verify s5cmd received endpoint and downloaded all 3 shards exactly once
    log_entries = [
        json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line
    ]
    assert all(entry["endpoint"] == "https://mock.s3" for entry in log_entries)
    cp_srcs = [entry["args"][1] for entry in log_entries if entry["args"][0] == "cp"]
    assert cp_srcs == [f"{s3_uri}/shard-{i:05d}.parquet" for i in range(3)]

    # 3. Direct _run_spilled_pipeline_from_shards with prefetch=0 matches identically
    s3_p0_out = tmp_path / "out_s3_p0"
    s3_p0_tmp = tmp_path / "tmp_s3_p0"
    _run_spilled_pipeline_from_shards(
        s3_uri,
        source="uniref50",
        holdout_dir=holdout_dir,
        out_dir=s3_p0_out,
        exclude_pairs_dirs=[],
        mmseqs_bin=mmseqs_bin,
        align_backend="biopython",
        max_proposals=8,
        c30_cap=4,
        pairs_per_shard=4,
        workers=1,
        seed=42,
        screen_bit3=True,
        spill_buckets=4,
        spill_flush_rows=2,
        tmp_parent=s3_p0_tmp,
        endpoint_url="https://mock.s3",
        prefetch=0,
        s5cmd_bin=str(mock_s5cmd),
    )
    _assert_pair_dirs_identical(local_out, s3_p0_out)
    assert list(s3_p0_tmp.iterdir()) == []

    # 4. Validation: reject S3 URI with --input-format a3m-dir, bad --s3-prefetch, a3m resume
    with pytest.raises(ValueError, match="parquet"):
        main(
            [
                "--source",
                "trrosetta",
                "--input-dir",
                s3_uri,
                "--input-format",
                "a3m-dir",
                "--holdout-dir",
                str(holdout_dir),
                "--out-dir",
                str(tmp_path / "err_a3m"),
                "--mmseqs-bin",
                str(mmseqs_bin),
            ]
        )
    with pytest.raises(ValueError, match="s3-prefetch"):
        main(
            [
                *base_args,
                "--input-dir",
                s3_uri,
                "--out-dir",
                str(tmp_path / "err_prefetch"),
                "--s3-prefetch",
                "-1",
            ]
        )
    with pytest.raises(ValueError, match="resume-work-dir"):
        main(
            [
                "--source",
                "trrosetta",
                "--input-dir",
                str(local_msa_dir),
                "--input-format",
                "a3m-dir",
                "--holdout-dir",
                str(holdout_dir),
                "--out-dir",
                str(tmp_path / "err_resume_a3m"),
                "--mmseqs-bin",
                str(mmseqs_bin),
                "--resume-work-dir",
                str(tmp_path / "rw"),
            ]
        )


def test_stage1_resume_work_dir_recovers_mid_failure_without_redownloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holdout_dir = tmp_path / "holdouts"
    _make_holdout_bundle(holdout_dir, include_bit3=True)
    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    bucket_root = tmp_path / "s3_root"
    local_msa_dir = bucket_root / "resume-bucket" / "layer1"
    _, h_contam = _build_multi_shard_layer1_corpus(local_msa_dir)
    s3_uri = "s3://resume-bucket/layer1"

    log_file = tmp_path / "s5cmd_resume.log"
    mock_bin_dir = tmp_path / "mock_bin_resume"
    mock_s5cmd = _make_mock_s5cmd(mock_bin_dir, bucket_root, log_file=log_file)
    monkeypatch.setenv("PATH", f"{mock_bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    def fake_screen(
        _mm_bin: Path,
        query_fa: Path,
        target_fa: Path,
        _tmp_dir: Path,
        **_kwargs: Any,
    ) -> set[str]:
        seq_to_qid: dict[str, str] = {}
        cur_id = ""
        for line in query_fa.read_text(encoding="utf-8").splitlines():
            if line.startswith(">"):
                cur_id = line[1:].strip()
            elif line.strip():
                seq_to_qid[line.strip()] = cur_id
        if target_fa.name == "bit1_struct.fa" and h_contam in seq_to_qid:
            return {seq_to_qid[h_contam]}
        return set()

    import tools.evo_data.pair_extractor as pe_mod

    monkeypatch.setattr(pe_mod, "run_mmseqs_screen", fake_screen)

    # 1. Uninterrupted local reference run
    ref_out = tmp_path / "ref_out"
    main(
        [
            "--source",
            "uniref50",
            "--input-dir",
            str(local_msa_dir),
            "--input-format",
            "parquet",
            "--holdout-dir",
            str(holdout_dir),
            "--out-dir",
            str(ref_out),
            "--workers",
            "1",
            "--mmseqs-bin",
            str(mmseqs_bin),
            "--align-backend",
            "biopython",
            "--max-proposals",
            "8",
            "--c30-cap",
            "4",
            "--pairs-per-shard",
            "4",
            "--seed",
            "42",
        ]
    )
    ref_summary = json.loads((ref_out / "summary.json").read_text(encoding="utf-8"))

    # 2. Interrupted Run 1: inject failure on 2nd MSA of shard-00001 after shard-00000 completes
    orig_extract = pe_mod._extract_pairs_with_stats

    def fail_on_shard1_second_msa(
        family_id: str,
        c30_cluster_id: str,
        source: str,
        a3m_text: str,
        **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], int]:
        if family_id == "s1_m1":
            raise RuntimeError("simulated mid-shard crash on shard-00001")
        return orig_extract(family_id, c30_cluster_id, source, a3m_text, **kwargs)

    monkeypatch.setattr(pe_mod, "_extract_pairs_with_stats", fail_on_shard1_second_msa)

    resume_work = tmp_path / "resume_work"
    run_tmp = tmp_path / "run_tmp"
    resumed_out = tmp_path / "resumed_out"
    with pytest.raises(RuntimeError, match="simulated mid-shard crash"):
        _run_spilled_pipeline_from_shards(
            s3_uri,
            source="uniref50",
            holdout_dir=holdout_dir,
            out_dir=resumed_out,
            exclude_pairs_dirs=[],
            mmseqs_bin=mmseqs_bin,
            align_backend="biopython",
            max_proposals=8,
            c30_cap=4,
            pairs_per_shard=4,
            workers=1,
            seed=42,
            screen_bit3=True,
            spill_buckets=64,
            spill_flush_rows=1,
            tmp_parent=run_tmp,
            resume_work_dir=resume_work,
            prefetch=1,
            s5cmd_bin=str(mock_s5cmd),
        )

    # Verify resuming with mismatched seed or spill_buckets fails loudly instead of corrupting dedup
    with pytest.raises(ValueError, match="Stage-1 config mismatch"):
        _run_spilled_pipeline_from_shards(
            s3_uri,
            source="uniref50",
            holdout_dir=holdout_dir,
            out_dir=resumed_out,
            exclude_pairs_dirs=[],
            mmseqs_bin=mmseqs_bin,
            align_backend="biopython",
            max_proposals=8,
            c30_cap=4,
            pairs_per_shard=4,
            workers=1,
            seed=999,
            screen_bit3=True,
            spill_buckets=64,
            spill_flush_rows=1,
            tmp_parent=run_tmp,
            resume_work_dir=resume_work,
            prefetch=1,
            s5cmd_bin=str(mock_s5cmd),
        )

    # Verify Run 1 checkpoint state & clean S3 cache
    done_0 = resume_work / "pair_stage" / "done" / "shard-00000.json"
    done_1 = resume_work / "pair_stage" / "done" / "shard-00001.json"
    shard_1_dir = resume_work / "pair_stage" / "shards" / "shard-00001"
    assert done_0.is_file()
    marker_0 = json.loads(done_0.read_text(encoding="utf-8"))
    assert set(marker_0.keys()) == {"shard", "msas", "aligned", "extracted"}
    assert marker_0["shard"] == "shard-00000"
    assert marker_0["msas"] == 2
    assert marker_0["extracted"] > 0
    assert not done_1.exists()
    assert shard_1_dir.is_dir() and any(shard_1_dir.glob("b_*.parquet"))
    # Ephemeral S3 cache must be completely cleaned up even after mid-Stage-1 crash!
    assert list(run_tmp.iterdir()) == []

    # Plant a corrupt marker file in partial shard-00001 dir and a stale c30_stage dir
    (shard_1_dir / "corrupt_partial.parquet").write_bytes(b"not a parquet file")
    stale_c30 = resume_work / "c30_stage"
    stale_c30.mkdir(parents=True, exist_ok=True)
    (stale_c30 / "c_00000.parquet").write_bytes(b"stale garbage")

    # 3. Resumed Run 2 via CLI main() with --resume-work-dir
    monkeypatch.setattr(pe_mod, "_extract_pairs_with_stats", orig_extract)
    log_file.write_text("", encoding="utf-8")

    main(
        [
            "--source",
            "uniref50",
            "--input-dir",
            s3_uri,
            "--input-format",
            "parquet",
            "--holdout-dir",
            str(holdout_dir),
            "--out-dir",
            str(resumed_out),
            "--workers",
            "1",
            "--mmseqs-bin",
            str(mmseqs_bin),
            "--align-backend",
            "biopython",
            "--max-proposals",
            "8",
            "--c30-cap",
            "4",
            "--pairs-per-shard",
            "4",
            "--seed",
            "42",
            "--tmp-dir",
            str(run_tmp),
            "--resume-work-dir",
            str(resume_work),
            "--s3-prefetch",
            "1",
        ]
    )

    # Completed shard-00000 MUST NOT have been re-downloaded in Run 2!
    run2_entries = [
        json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line
    ]
    run2_cp_srcs = [entry["args"][1] for entry in run2_entries if entry["args"][0] == "cp"]
    assert run2_cp_srcs == [
        f"{s3_uri}/shard-00001.parquet",
        f"{s3_uri}/shard-00002.parquet",
    ]

    # Output Parquet tables and summary totals must match uninterrupted run identically!
    _assert_pair_dirs_identical(ref_out, resumed_out)
    resumed_summary = json.loads((resumed_out / "summary.json").read_text(encoding="utf-8"))
    for key in (
        "msas_processed",
        "pairs_aligned",
        "pairs_passed_filters",
        "pairs_written",
        "extracted_raw_pairs",
        "deduped_pairs",
        "screen_stats",
    ):
        assert resumed_summary[key] == ref_summary[key]
    assert resumed_summary["write_summary"]["bins"] == ref_summary["write_summary"]["bins"]
    assert list(run_tmp.iterdir()) == []
    assert list(resume_work.iterdir()) == []

    # 4. Multi-worker pool reuse (workers=2) across multiple shards with --resume-work-dir
    w2_out = tmp_path / "resumed_w2_out"
    w2_work = tmp_path / "resume_work_w2"
    main(
        [
            "--source",
            "uniref50",
            "--input-dir",
            s3_uri,
            "--input-format",
            "parquet",
            "--holdout-dir",
            str(holdout_dir),
            "--out-dir",
            str(w2_out),
            "--workers",
            "2",
            "--mmseqs-bin",
            str(mmseqs_bin),
            "--align-backend",
            "biopython",
            "--max-proposals",
            "8",
            "--c30-cap",
            "4",
            "--pairs-per-shard",
            "4",
            "--seed",
            "42",
            "--resume-work-dir",
            str(w2_work),
            "--s3-prefetch",
            "1",
        ]
    )
    _assert_pair_dirs_identical(ref_out, w2_out)
    assert list(w2_work.iterdir()) == []
