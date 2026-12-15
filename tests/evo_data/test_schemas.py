"""Tests for tools.evo_data.schemas."""

from __future__ import annotations

import math

import pyarrow as pa
import pytest
from tools.evo_data.schemas import (
    BIT_EVO_VALTEST,
    BIT_STRUCTURE,
    BIT_TRROSETTA,
    BIT_UNIREF_EVAL,
    DIVERGENCE_BINS,
    MANIFEST_SCHEMA,
    MAX_DISTANCE_T,
    MAX_INDEL_FRAC,
    MAX_INDEL_LEN,
    MAX_SEQ_LEN,
    MEDIUM_T_MAX,
    MIN_DISTANCE_T,
    MIN_RECIPROCAL_COV,
    MIN_SEQ_LEN,
    MSA_SCHEMA,
    MSA_TMP_SCHEMA,
    PAIR_SCHEMA,
    SHORT_T_MAX,
    STANDARD_AAS,
    CigarStats,
    apply_cigar,
    canonicalize_pair,
    divergence_bin,
    flip_cigar,
    is_valid_protein,
    parse_a3m_text,
    shard_bucket,
    unalign_a3m_seq,
)


def test_constants() -> None:
    assert len(STANDARD_AAS) == 20
    assert isinstance(STANDARD_AAS, frozenset)
    assert set("ACDEFGHIKLMNPQRSTVWY") == STANDARD_AAS
    assert MIN_SEQ_LEN == 50
    assert MAX_SEQ_LEN == 2046
    assert MIN_DISTANCE_T == 0.01
    assert MAX_DISTANCE_T == 2.5
    assert SHORT_T_MAX == 0.20
    assert MEDIUM_T_MAX == 0.70
    assert MIN_RECIPROCAL_COV == 0.80
    assert MAX_INDEL_LEN == 50
    assert MAX_INDEL_FRAC == 0.25
    assert (BIT_TRROSETTA, BIT_STRUCTURE, BIT_UNIREF_EVAL, BIT_EVO_VALTEST) == (1, 2, 4, 8)
    assert DIVERGENCE_BINS == ("short", "medium", "deep")


def test_schemas_exact_fields_and_types() -> None:
    assert [f.name for f in MANIFEST_SCHEMA] == ["sequence_id", "sequence", "holdout_flags"]
    assert MANIFEST_SCHEMA.field("sequence_id").type == pa.string()
    assert MANIFEST_SCHEMA.field("sequence").type == pa.string()
    assert MANIFEST_SCHEMA.field("holdout_flags").type == pa.uint16()
    assert all(not f.nullable for f in MANIFEST_SCHEMA)

    assert [f.name for f in MSA_SCHEMA] == [
        "sequence_id",
        "sequence",
        "msa_a3m",
        "msa_depth",
        "neff",
        "neff_sqrt_l",
        "n_insert_seqs",
        "n_uniref30_hits",
        "n_envdb_hits",
        "c30_cluster_id",
        "holdout_flags",
    ]
    assert MSA_SCHEMA.field("sequence_id").type == pa.string()
    assert MSA_SCHEMA.field("sequence").type == pa.string()
    assert MSA_SCHEMA.field("msa_a3m").type == pa.large_string()
    assert MSA_SCHEMA.field("msa_depth").type == pa.int32()
    assert MSA_SCHEMA.field("neff").type == pa.float32()
    assert MSA_SCHEMA.field("neff_sqrt_l").type == pa.float32()
    assert MSA_SCHEMA.field("n_insert_seqs").type == pa.int32()
    assert MSA_SCHEMA.field("n_uniref30_hits").type == pa.int32()
    assert MSA_SCHEMA.field("n_envdb_hits").type == pa.int32()
    assert MSA_SCHEMA.field("c30_cluster_id").type == pa.string()
    assert MSA_SCHEMA.field("holdout_flags").type == pa.uint16()
    assert all(not f.nullable for f in MSA_SCHEMA)

    assert [f.name for f in MSA_TMP_SCHEMA] == ["row_idx", *[f.name for f in MSA_SCHEMA]]
    assert MSA_TMP_SCHEMA.field("row_idx").type == pa.int32()
    assert all(not f.nullable for f in MSA_TMP_SCHEMA)

    assert [f.name for f in PAIR_SCHEMA] == [
        "pair_id",
        "seq_a",
        "seq_b",
        "cigar",
        "distance_t",
        "seq_identity",
        "n_sub",
        "n_ins",
        "n_del",
        "max_indel_len",
        "family_id",
        "c30_cluster_id",
        "source",
        "db_source",
    ]
    assert PAIR_SCHEMA.field("pair_id").type == pa.string()
    assert PAIR_SCHEMA.field("seq_a").type == pa.string()
    assert PAIR_SCHEMA.field("seq_b").type == pa.string()
    assert PAIR_SCHEMA.field("cigar").type == pa.string()
    assert PAIR_SCHEMA.field("distance_t").type == pa.float32()
    assert PAIR_SCHEMA.field("seq_identity").type == pa.float32()
    assert PAIR_SCHEMA.field("n_sub").type == pa.int32()
    assert PAIR_SCHEMA.field("n_ins").type == pa.int32()
    assert PAIR_SCHEMA.field("n_del").type == pa.int32()
    assert PAIR_SCHEMA.field("max_indel_len").type == pa.int32()
    assert PAIR_SCHEMA.field("family_id").type == pa.string()
    assert PAIR_SCHEMA.field("c30_cluster_id").type == pa.string()
    assert PAIR_SCHEMA.field("source").type == pa.string()
    assert PAIR_SCHEMA.field("db_source").type == pa.string()
    assert all(not f.nullable for f in PAIR_SCHEMA)


def test_canonicalize_pair_symmetry_with_terminal_gaps() -> None:
    # seq_a = "MMACDEFGH" (len 9), seq_b = "ACWDEPPFGH" (len 10)
    # 2D (MM), 2= (AC), 1I (W), 2= (DE), 2I (PP), 3= (FGH)
    cigar_ab = "2D2=1I2=2I3="
    stats_ab = apply_cigar("MMACDEFGH", cigar_ab, "ACWDEPPFGH")
    assert isinstance(stats_ab, CigarStats)
    assert (stats_ab.n_match, stats_ab.n_sub, stats_ab.n_ins, stats_ab.n_del) == (7, 0, 3, 2)
    assert stats_ab.max_indel_len == 2
    assert stats_ab.cov_a == pytest.approx(7 / 9)
    assert stats_ab.cov_b == pytest.approx(10 / 10)
    assert stats_ab.seq_identity == pytest.approx(7 / 12)

    c1_a, c1_b, c1_c, pid1 = canonicalize_pair("MMACDEFGH", "ACWDEPPFGH", cigar_ab)
    c2_a, c2_b, c2_c, pid2 = canonicalize_pair("ACWDEPPFGH", "MMACDEFGH", flip_cigar(cigar_ab))
    assert (c1_a, c1_b, c1_c, pid1) == (c2_a, c2_b, c2_c, pid2)
    assert c1_a == "ACWDEPPFGH" and c1_b == "MMACDEFGH"
    assert len(pid1) == 16
    int(pid1, 16)
    stats_canon = apply_cigar(c1_a, c1_c, c1_b)
    assert stats_canon.n_ins == stats_ab.n_del and stats_canon.n_del == stats_ab.n_ins
    assert stats_canon.cov_a == pytest.approx(stats_ab.cov_b)
    assert stats_canon.cov_b == pytest.approx(stats_ab.cov_a)


def test_canonicalize_pair_no_swap_when_ordered_or_equal() -> None:
    c_a, c_b, c_cig, pid = canonicalize_pair("ACDE", "ACDF", "3=1X")
    assert (c_a, c_b, c_cig) == ("ACDE", "ACDF", "3=1X")
    assert len(pid) == 16

    eq_a, eq_b, eq_cig, eq_pid = canonicalize_pair("ACDE", "ACDE", "4=")
    assert (eq_a, eq_b, eq_cig) == ("ACDE", "ACDE", "4=")
    assert len(eq_pid) == 16


def test_apply_cigar_substitutions_and_terminal_vs_internal_gaps() -> None:
    # seq_a: MM + AC + Y + DE + P (len 8)
    # seq_b:      AC + W + DE + K + TT (len 8)
    # CIGAR: 2D 2= 1X 2= 1X 2I
    stats = apply_cigar("MMACYDEP", "2D2=1X2=1X2I", "ACWDEKTT")
    assert stats.n_match == 4
    assert stats.n_sub == 2
    assert stats.n_ins == 2
    assert stats.n_del == 2
    assert stats.max_indel_len == 2
    assert stats.cov_a == pytest.approx(6 / 8)
    assert stats.cov_b == pytest.approx(6 / 8)
    assert stats.seq_identity == pytest.approx(4 / 10)

    # Single leading/trailing gap without internal gaps vs single-run gap
    stats_single_lead = apply_cigar("MMACDE", "2D4=", "ACDE")
    assert stats_single_lead.cov_a == pytest.approx(4 / 6)
    assert stats_single_lead.cov_b == pytest.approx(1.0)

    stats_both_ends = apply_cigar("MMACDEKKK", "2D4=3D", "ACDE")
    assert stats_both_ends.cov_a == pytest.approx(4 / 9)
    assert stats_both_ends.cov_b == pytest.approx(1.0)

    # Unaligned single-run CIGAR must not double-count leading and trailing
    stats_all_del = apply_cigar("MM", "2D", "")
    assert stats_all_del.cov_a == pytest.approx(0.0)
    assert stats_all_del.cov_b == pytest.approx(0.0)
    assert stats_all_del.seq_identity == pytest.approx(0.0)

    stats_all_ins = apply_cigar("", "2I", "AA")
    assert stats_all_ins.cov_a == pytest.approx(0.0)
    assert stats_all_ins.cov_b == pytest.approx(0.0)
    assert stats_all_ins.seq_identity == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("seq_a", "cigar", "seq_b"),
    [
        ("ACDE", "4=", "ACDF"),  # mismatch on =
        ("ACDE", "3=1X", "ACDE"),  # equal residues on X
        ("ACDE", "3=", "ACDE"),  # too short for seqs
        ("ACDE", "5=", "ACDE"),  # too long for seqs
        ("ACDE", "", "ACDE"),  # empty cigar
        ("", "", ""),  # empty cigar and seqs
        ("ACDE", "4M", "ACDE"),  # unsupported M op
        ("ACDE", "0=4=", "ACDE"),  # zero run length
        ("ACDE", "4=foo", "ACDE"),  # trailing garbage
        ("ACDE", "=4", "ACDE"),  # missing count
        ("ACDE", "2I2=", "ACDE"),  # overruns seq_b / misses seq_a
        ("AC", "3D", ""),  # D overruns seq_a
    ],
)
def test_apply_cigar_rejects_invalid_inputs(seq_a: str, cigar: str, seq_b: str) -> None:
    with pytest.raises(ValueError):
        apply_cigar(seq_a, cigar, seq_b)


def test_flip_cigar() -> None:
    assert flip_cigar("2D2=1I1X2I3=") == "2I2=1D1X2D3="
    assert flip_cigar(flip_cigar("2D2=1I1X2I3=")) == "2D2=1I1X2I3="
    with pytest.raises(ValueError):
        flip_cigar("")
    with pytest.raises(ValueError):
        flip_cigar("4M")


def test_parse_a3m_and_unalign_preserves_lowercase_insertions() -> None:
    raw = "\n\n>q1 desc\nACDE\n>h1\nA-c.dE*\n\x00>h2\nAC\nfgDE\n"
    recs = parse_a3m_text(raw)
    assert recs == [("q1", "ACDE"), ("h1", "A-c.dE*"), ("h2", "ACfgDE")]
    assert unalign_a3m_seq("A-c.dE*") == "ACDE"
    assert unalign_a3m_seq("ACfgDE") == "ACFGDE"
    assert unalign_a3m_seq("A C\tD\nE - . *") == "ACDE"
    assert parse_a3m_text("") == []
    with pytest.raises(ValueError):
        parse_a3m_text("ACDE\n>q1\nACDE\n")


def test_parse_a3m_ignores_hash_metadata_and_comment_lines() -> None:
    raw = (
        "#A3M#\n"
        "#100\t1\n"
        ">q1 query\n"
        "ACDE\n"
        "# inline comment inside record\n"
        "FGHI\n"
        "# comment between records\n"
        ">h1\n"
        "ACdeFGHI\n"
    )
    assert parse_a3m_text(raw) == [("q1", "ACDEFGHI"), ("h1", "ACdeFGHI")]
    assert parse_a3m_text("# only comments\n#100\t1\n") == []


def test_divergence_bin_bounds() -> None:
    assert divergence_bin(0.01) == "short"
    assert divergence_bin(0.20) == "short"
    assert divergence_bin(0.2001) == "medium"
    assert divergence_bin(0.70) == "medium"
    assert divergence_bin(0.7001) == "deep"
    assert divergence_bin(2.50) == "deep"
    with pytest.raises(ValueError):
        divergence_bin(0.009)
    with pytest.raises(ValueError):
        divergence_bin(2.51)
    with pytest.raises(ValueError):
        divergence_bin(math.nan)


def test_is_valid_protein_and_shard_bucket_determinism() -> None:
    assert is_valid_protein("A" * 50)
    assert is_valid_protein("ACDEFGHIKLMNPQRSTVWY" * 3)
    assert is_valid_protein("A" * 2046)
    assert not is_valid_protein("A" * 49)
    assert not is_valid_protein("A" * 2047)
    assert not is_valid_protein("A" * 49 + "X")
    assert not is_valid_protein("A" * 49 + "B")
    assert not is_valid_protein("A" * 49 + "U")
    assert not is_valid_protein("A" * 49 + "Z")
    assert not is_valid_protein("A" * 49 + "O")
    assert not is_valid_protein("a" * 50)
    assert is_valid_protein("A" * 10, min_len=5, max_len=10)

    b1, d1 = shard_bucket("UniRef100_A", 354, seed=42)
    b2, d2 = shard_bucket("UniRef100_A", 354, seed=42)
    assert (b1, d1) == (b2, d2) and 0 <= b1 < 354
    assert len(d1) == 8
    assert shard_bucket("UniRef100_A", 1, seed=42)[0] == 0
    with pytest.raises(ValueError):
        shard_bucket("UniRef100_A", 0)
