"""Tests for tools.evo_data.pair_extractor."""

from __future__ import annotations

import gzip
import json
import random
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tools.evo_data.alignment import LG_ALPHABET, LG_PI
from tools.evo_data.pair_extractor import (
    SOURCE_PRESETS,
    SourceBudget,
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
    divergence_bin,
    shard_bucket,
)

if TYPE_CHECKING:
    from pathlib import Path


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
        assert sensitivity == pytest.approx(5.7)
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
    assert all(not d.exists() for d in observed_tmp_dirs)

    # With screen_bit3=False, bit3 FASTAs are neither required nor screened
    (holdout_dir / "bit3_evo_val.fa").unlink()
    (holdout_dir / "bit3_evo_test.fa").unlink()
    recorded_calls.clear()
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
