"""Tests for tools.evo_data.holdouts."""

from __future__ import annotations

import gzip
import io
import json
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tools.evo_data.holdouts import (
    accumulate_holdout_flags,
    extract_structure_and_uniref_fastas,
    extract_trrosetta_test_fastas,
    main,
    parse_mmcif_chains,
    parse_pdb_seqres_chains,
    run_mmseqs_screen,
    select_bit3_valtest,
    write_shuffled_manifest,
)
from tools.evo_data.schemas import (
    BIT_EVO_VALTEST,
    BIT_STRUCTURE,
    BIT_TRROSETTA,
    BIT_UNIREF_EVAL,
    MANIFEST_SCHEMA,
    shard_bucket,
)


def _add_tar_text(tf: tarfile.TarFile, name: str, text: str) -> None:
    data = text.encode("utf-8")
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def test_accumulate_holdout_flags_bitwise_or() -> None:
    flags = accumulate_holdout_flags(
        ["s0", "s1", "s2", "s3"],
        {
            BIT_TRROSETTA: {"s1", "s3"},
            BIT_STRUCTURE: {"s2", "s3"},
            BIT_UNIREF_EVAL: {"s3"},
            BIT_EVO_VALTEST: {"s2"},
        },
    )
    assert flags == [0, 1, 10, 7]


def test_accumulate_holdout_flags_rejects_invalid_bitmask() -> None:
    with pytest.raises(ValueError, match="uint16"):
        accumulate_holdout_flags(["s0"], {1 << 16: {"s0"}})


def test_select_bit3_valtest_stratified_and_handles_sparse_strata() -> None:
    # Mix of lengths across all 3 bins and member counts across all 3 bins, with 1 sparse stratum
    rows = []
    for i in range(90):
        seq_len = [100, 700, 1500][i % 3]
        nm = [1, 5, 20][(i // 3) % 3]
        if seq_len == 1500 and nm == 20 and i > 20:
            nm = 1  # make (long, >10) sparse
        rows.append((f"id_{i}", "A" * seq_len, nm))
    val, test = select_bit3_valtest(rows, n_val=18, n_test=18, seed=42)
    assert len(val) == 18 and len(test) == 18
    val_ids = {r[0] for r in val}
    test_ids = {r[0] for r in test}
    assert len(val_ids) == 18 and len(test_ids) == 18
    assert val_ids.isdisjoint(test_ids)
    # Deterministic on repeat
    val2, test2 = select_bit3_valtest(rows, n_val=18, n_test=18, seed=42)
    assert val == val2 and test == test2
    # Both val and test include L > 1022 sequences
    assert any(len(seq) > 1022 for _, seq in val)
    assert any(len(seq) > 1022 for _, seq in test)


def test_select_bit3_valtest_full_9_strata_and_validation() -> None:
    rows: list[tuple[str, str, int]] = []
    idx = 0
    for seq_len in (100, 700, 1500):
        for nm in (1, 5, 20):
            for _ in range(4):
                rows.append((f"u_{idx}", "C" * seq_len, nm))
                idx += 1

    val, test = select_bit3_valtest(rows, n_val=9, n_test=9, seed=7)
    meta = {sid: (len(seq), nm) for sid, seq, nm in rows}

    def _strata(split: list[tuple[str, str]]) -> set[tuple[int, int]]:
        out: set[tuple[int, int]] = set()
        for sid, _ in split:
            seq_len, nm = meta[sid]
            lb = 0 if seq_len <= 512 else (1 if seq_len <= 1022 else 2)
            nb = 0 if nm <= 1 else (1 if nm <= 10 else 2)
            out.add((lb, nb))
        return out

    assert len(_strata(val)) == 9
    assert len(_strata(test)) == 9

    with pytest.raises(ValueError, match="clean_rows"):
        select_bit3_valtest(rows, n_val=20, n_test=20, seed=42)

    with pytest.raises(ValueError, match="non-negative"):
        select_bit3_valtest(rows, n_val=-1, n_test=1)

    empty_val, empty_test = select_bit3_valtest(rows, n_val=0, n_test=0)
    assert empty_val == [] and empty_test == []


def test_extract_trrosetta_test_fastas_preserves_insertions(tmp_path: Path) -> None:
    a3m = tmp_path / "fam1.a3m"
    a3m.write_text(">ex1\n" + "A" * 60 + "\n>leaf1\n" + "A" * 30 + "gg" + "-" * 5 + "A" * 25 + "\n")
    ex_fa, lf_fa, stats = extract_trrosetta_test_fastas([a3m], tmp_path / "out")
    assert stats["exemplars"] == 1 and stats["leaves_raw"] == 2
    assert "A" * 30 + "GG" + "A" * 25 in lf_fa.read_text()
    assert "A" * 60 in ex_fa.read_text()


def test_extract_trrosetta_test_fastas_gz_dedup_and_mmseqs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a3m_gz = tmp_path / "fam_gz.a3m.gz"
    seq1 = "ACDEFGHIKLMNPQRSTVWY" * 3
    seq2 = "ACDEFGHIKLMNPQRSTVWY" * 2 + "aa" + "ACDEFGHIKLMNPQRSTVWY"
    with gzip.open(a3m_gz, "wt", encoding="utf-8") as fh:
        fh.write(f">q0\n{seq1}\n>l1\n{seq1}\n>l2\n{seq2}\n")

    # Exact dedup when mmseqs_bin is None
    ex_fa, lf_fa, stats = extract_trrosetta_test_fastas([a3m_gz], tmp_path / "dedup")
    assert stats["exemplars"] == 1
    assert stats["leaves_raw"] == 3
    assert stats["leaves_95"] == 2
    assert ex_fa.name == "bit0_exemplars.fa"
    assert lf_fa.name == "bit0_leaves95.fa"

    # Mocked mmseqs easy-linclust when mmseqs_bin is provided
    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\n")
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], *, check: bool = True, **kwargs: Any) -> Any:
        recorded_cmds.append(cmd)
        out_prefix = Path(cmd[3])
        rep_fa = Path(f"{out_prefix}_rep_seq.fasta")
        rep_fa.write_text(f">rep0\n{seq1}\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    _, lf_clustered, stats_c = extract_trrosetta_test_fastas(
        [a3m_gz], tmp_path / "linclust", mmseqs_bin=mmseqs_bin, threads=8
    )
    assert len(recorded_cmds) == 1
    cmd = recorded_cmds[0]
    assert cmd[:2] == [str(mmseqs_bin), "easy-linclust"]
    assert "--min-seq-id" in cmd and cmd[cmd.index("--min-seq-id") + 1] == "0.95"
    assert "-c" in cmd and cmd[cmd.index("-c") + 1] == "0.9"
    assert "--cov-mode" in cmd and cmd[cmd.index("--cov-mode") + 1] == "0"
    assert "--threads" in cmd and cmd[cmd.index("--threads") + 1] == "8"
    assert stats_c["leaves_95"] == 1
    assert f">rep0\n{seq1}\n" == lf_clustered.read_text()


def test_extract_trrosetta_test_fastas_rejects_empty_inputs(tmp_path: Path) -> None:
    out_empty_list = tmp_path / "out_empty_list"
    with pytest.raises(ValueError, match="No TrRosetta test"):
        extract_trrosetta_test_fastas([], out_empty_list)
    assert not (out_empty_list / "bit0_exemplars.fa").exists()

    empty_a3m = tmp_path / "empty.a3m"
    empty_a3m.write_text("#A3M#\n\n", encoding="utf-8")
    out_empty_records = tmp_path / "out_empty_records"
    with pytest.raises(ValueError, match="exemplar"):
        extract_trrosetta_test_fastas([empty_a3m], out_empty_records)
    assert not (out_empty_records / "bit0_exemplars.fa").exists()

    empty_tr_dir = tmp_path / "empty_tr_dir"
    empty_tr_dir.mkdir()
    struct_dir = tmp_path / "struct"
    struct_dir.mkdir()
    uniref_dir = tmp_path / "uniref"
    uniref_dir.mkdir()
    with pytest.raises(ValueError, match="No TrRosetta test"):
        main(
            [
                "--mode",
                "freeze-only",
                "--trrosetta-test-dir",
                str(empty_tr_dir),
                "--struct-eval-dir",
                str(struct_dir),
                "--uniref-eval-dir",
                str(uniref_dir),
                "--out-dir",
                str(tmp_path / "out_cli_empty"),
            ]
        )


def test_parse_pdb_seqres_chains_multichain_and_atom_fallback() -> None:
    pdb_text = (
        "SEQRES   1 A    4  ALA CYS ASP GLU\n"
        "SEQRES   1 B    3  MET PHE GLY\n"
        "SEQRES   1 C    4  DA DC DG DT\n"
    )
    chains = parse_pdb_seqres_chains(pdb_text)
    assert chains == [("A", "ACDE"), ("B", "MFG")]

    atom_only = (
        "ATOM      1  CA  ALA A   1       0.0   0.0   0.0  1.00  0.00           C\n"
        "ATOM      2  CB  ALA A   1       0.0   0.0   0.0  1.00  0.00           C\n"
        "ATOM      3  CA  CYS A   2       0.0   0.0   0.0  1.00  0.00           C\n"
        "ATOM      4  CA  MET B   1       0.0   0.0   0.0  1.00  0.00           C\n"
        "ATOM      5  CA  VAL B   2       0.0   0.0   0.0  1.00  0.00           C\n"
    )
    assert parse_pdb_seqres_chains(atom_only) == [("A", "AC"), ("B", "MV")]


def test_parse_mmcif_chains_loop_multi_entity_and_fallback() -> None:
    loop_cif = (
        "data_8ABC\n"
        "loop_\n"
        "_entity_poly.entity_id\n"
        "_entity_poly.type\n"
        "_entity_poly.pdbx_seq_one_letter_code\n"
        "_entity_poly.pdbx_seq_one_letter_code_can\n"
        "_entity_poly.pdbx_strand_id\n"
        "1 'polypeptide(L)'\n"
        ";ACDEF\n"
        "GHIKL\n"
        ";\n"
        ";ACDEF\n"
        "GHIKL\n"
        ";\n"
        "A,B\n"
        "2 'polyribonucleotide' AUGC AUGC C\n"
        "3 'polypeptide(L)' '(MSE)NPQ' MNPQ D\n"
        "#\n"
    )
    chains = parse_mmcif_chains(loop_cif)
    assert chains == [("1", "ACDEFGHIKL"), ("3", "MNPQ")]
    assert all("ENTITYPOLY" not in seq for _, seq in chains)

    poly_seq_cif = (
        "data_9XYZ\n"
        "loop_\n"
        "_entity_poly_seq.entity_id\n"
        "_entity_poly_seq.num\n"
        "_entity_poly_seq.mon_id\n"
        "1 1 ALA\n"
        "1 2 GLY\n"
        "1 2 SER\n"
        "2 1 DA\n"
        "2 2 DT\n"
        "3 1 TRP\n"
        "3 2 TYR\n"
    )
    assert parse_mmcif_chains(poly_seq_cif) == [("1", "AG"), ("3", "WY")]


def test_extract_structure_and_uniref_fastas_pdb_targz_mmcif_and_parquet(tmp_path: Path) -> None:
    struct_dir = tmp_path / "struct"
    (struct_dir / "casp15_16").mkdir(parents=True)
    (struct_dir / "cameo").mkdir(parents=True)

    # CASP multi-chain PDB with SEQRES (chains must stay separate)
    (struct_dir / "casp15_16" / "T1100.pdb").write_text(
        "SEQRES   1 A    4  ALA CYS ASP GLU\n"
        "SEQRES   2 A    4  PHE GLY HIS ILE\n"
        "SEQRES   1 B    3  VAL TRP TYR\n"
    )
    # CAMEO multi-entity loop_ mmCIF
    (struct_dir / "cameo" / "8abc.cif").write_text(
        "loop_\n"
        "_entity_poly.entity_id\n"
        "_entity_poly.type\n"
        "_entity_poly.pdbx_seq_one_letter_code_can\n"
        "_entity_poly.pdbx_strand_id\n"
        "1 'polypeptide(L)'\n"
        ";MKTAYIAKQRQISFVKSHFSRQ\n"
        "LEERLGLIEVQAPILSRV\n"
        ";\n"
        "A\n"
        "2 'polyribonucleotide' AUGCAUGC B\n"
        "3 'polypeptide(L)' PPPQQQRRR C\n"
    )
    # pdb40.tar.gz archive
    with tarfile.open(struct_dir / "pdb40.tar.gz", "w:gz") as tf:
        _add_tar_text(
            tf,
            "pdb40/1xyzA.pdb",
            "SEQRES   1 A    3  LYS LEU MET\n",
        )

    uniref_dir = tmp_path / "uniref"
    uniref_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "sequence_id": ["UniRef50_EV1"],
                "sequence": ["acdefghiklmnpqrstvwy*"],
            }
        ),
        uniref_dir / "eval.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "sequence_id": ["UniRef50_TE1"],
                "sequence": ["MKTAYIAKQRQ"],
            }
        ),
        uniref_dir / "test.parquet",
    )

    out_dir = tmp_path / "holdouts"
    bit1_fa, bit2_fa, counts = extract_structure_and_uniref_fastas(struct_dir, uniref_dir, out_dir)
    assert bit1_fa.name == "bit1_struct.fa"
    assert bit2_fa.name == "bit2_uniref.fa"
    bit1_lines = bit1_fa.read_text().splitlines()
    bit2_text = bit2_fa.read_text()

    assert "ACDEFGHI" in bit1_lines
    assert "VWY" in bit1_lines
    assert "ACDEFGHIVWY" not in bit1_lines
    assert "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV" in bit1_lines
    assert "PPPQQQRRR" in bit1_lines
    assert "KLM" in bit1_lines
    assert "ACDEFGHIKLMNPQRSTVWY" not in bit1_lines
    assert "ACDEFGHIKLMNPQRSTVWY" in bit2_text
    assert "MKTAYIAKQRQ" in bit2_text
    assert counts["casp15_16"] == 2
    assert counts["cameo"] == 2
    assert counts["pdb40"] == 1
    assert counts["uniref_eval"] == 1
    assert counts["uniref_test"] == 1

    # Also verify nested extracted pdb40 subdirectory traversal via rglob("*")
    (struct_dir / "pdb40" / "nested").mkdir(parents=True)
    (struct_dir / "pdb40" / "nested" / "2abcA.pdb").write_text("SEQRES   1 A    3  TRP TYR VAL\n")
    (struct_dir / "pdb40.tar.gz").unlink()
    bit1_dir, _, counts2 = extract_structure_and_uniref_fastas(struct_dir, uniref_dir, out_dir)
    assert "WYV" in bit1_dir.read_text()
    assert counts2["pdb40"] == 1


def test_run_mmseqs_screen_skips_empty_fastas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = False

    def fail_run(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("subprocess.run should not be called on empty FASTAs")

    monkeypatch.setattr(subprocess, "run", fail_run)
    q_empty = tmp_path / "q.fa"
    t_full = tmp_path / "t.fa"
    q_empty.write_text("")
    t_full.write_text(">t0\n" + "A" * 60 + "\n")
    assert (
        run_mmseqs_screen(
            tmp_path / "mmseqs",
            q_empty,
            t_full,
            tmp_path / "tmp",
            min_seq_id=0.30,
            cov=0.50,
            cov_mode=1,
            threads=4,
        )
        == set()
    )
    assert (
        run_mmseqs_screen(
            tmp_path / "mmseqs",
            t_full,
            q_empty,
            tmp_path / "tmp",
            min_seq_id=0.30,
            cov=0.50,
            cov_mode=1,
            threads=4,
        )
        == set()
    )
    assert not called


def test_run_mmseqs_screen_argv_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    q_fa = tmp_path / "query.fa"
    t_fa = tmp_path / "target.fa"
    q_fa.write_text(">q0\n" + "A" * 60 + "\n>q1\n" + "C" * 60 + "\n")
    t_fa.write_text(">t0\n" + "A" * 60 + "\n")
    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\n")
    tmp_dir = tmp_path / "scratch"
    cmds: list[list[str]] = []

    def fake_run(cmd: list[str], *, check: bool = True, **kwargs: Any) -> Any:
        assert check is True
        cmds.append(cmd)
        if cmd[1] == "convertalis":
            out_tsv = Path(cmd[5])
            out_tsv.write_text("q0\tt0\t1.000\t1.000\t1.000\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    hits = run_mmseqs_screen(
        mmseqs_bin,
        q_fa,
        t_fa,
        tmp_dir,
        min_seq_id=0.30,
        cov=0.50,
        cov_mode=1,
        threads=12,
        sensitivity=5.7,
    )
    assert hits == {"q0"}
    assert [c[1] for c in cmds] == ["createdb", "createdb", "search", "convertalis"]
    search_cmd = cmds[2]
    assert "--min-seq-id" in search_cmd
    assert search_cmd[search_cmd.index("--min-seq-id") + 1] == "0.3"
    assert "-c" in search_cmd and search_cmd[search_cmd.index("-c") + 1] == "0.5"
    assert "--cov-mode" in search_cmd and search_cmd[search_cmd.index("--cov-mode") + 1] == "1"
    assert "-s" in search_cmd and search_cmd[search_cmd.index("-s") + 1] == "5.7"
    assert "--db-load-mode" in search_cmd
    assert search_cmd[search_cmd.index("--db-load-mode") + 1] == "0"
    assert "--threads" in search_cmd and search_cmd[search_cmd.index("--threads") + 1] == "12"
    conv_cmd = cmds[3]
    assert "--format-output" in conv_cmd
    assert conv_cmd[conv_cmd.index("--format-output") + 1] == "query,target,fident,qcov,tcov"
    assert "--threads" in conv_cmd and conv_cmd[conv_cmd.index("--threads") + 1] == "12"
    # Scratch subdirectory cleaned up
    assert list(tmp_dir.iterdir()) == []


def test_run_mmseqs_screen_grouped_and_pair_extractor_batching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.evo_data import pair_extractor as pe_mod
    from tools.evo_data.holdouts import run_mmseqs_screen_grouped

    q_fa = tmp_path / "query.fa"
    q_fa.write_text(">q0\n" + "A" * 60 + "\n>q1\n" + "C" * 60 + "\n>q2\n" + "D" * 60 + "\n")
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
        (holdout_dir / fname).write_text(f">shared_id desc\n{'A' * 60}\n")

    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\n")
    tmp_dir = tmp_path / "scratch"
    tmp_dir.mkdir()
    cmds: list[list[str]] = []

    def fake_run(cmd: list[str], *, check: bool = True, **kwargs: Any) -> Any:
        assert check is True
        cmds.append(cmd)
        if cmd[1] == "convertalis":
            out_tsv = Path(cmd[5])
            # Return hits against prefix 0 and prefix 1 to verify per-file attribution
            out_tsv.write_text("q0\t0|shared_id\nq1\t1|shared_id\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    # Direct grouped helper with prebuilt query_db skips query createdb
    direct_hits = run_mmseqs_screen_grouped(
        mmseqs_bin,
        q_fa,
        {"a.fa": holdout_dir / "bit0_exemplars.fa", "b.fa": holdout_dir / "bit1_struct.fa"},
        tmp_dir,
        min_seq_id=0.30,
        cov=0.50,
        cov_mode=1,
        threads=8,
        sensitivity=5.7,
        query_db=tmp_path / "prebuilt_qdb",
    )
    assert direct_hits == {"a.fa": {"q0"}, "b.fa": {"q1"}}
    assert [c[1] for c in cmds] == ["createdb", "search", "convertalis"]

    # Full 6-screen pair_extractor batching: 1 shared query createdb + 2 grouped searches
    cmds.clear()
    screens = pe_mod._validate_holdout_screens(holdout_dir, screen_bit3=True)
    hits_by_file, all_hits = pe_mod._run_holdout_screens(
        mmseqs_bin=mmseqs_bin,
        query_fa=q_fa,
        holdout_dir=holdout_dir,
        tmp_dir=tmp_dir,
        screens=screens,
        threads=16,
    )
    search_cmds = [c for c in cmds if c[1] == "search"]
    assert len(search_cmds) == 2
    createdb_cmds = [c for c in cmds if c[1] == "createdb"]
    # 1 shared query createdb + 2 combined target createdb calls (vs 12 unbatched!)
    assert len(createdb_cmds) == 3
    sens_by_id = {c[c.index("--min-seq-id") + 1]: c[c.index("-s") + 1] for c in search_cmds}
    assert sens_by_id == {"0.3": "5.7", "0.7": "2.5"}
    assert hits_by_file["bit0_exemplars.fa"] == {"q0"}
    assert hits_by_file["bit1_struct.fa"] == {"q1"}
    assert hits_by_file["bit0_leaves95.fa"] == {"q0"}
    assert hits_by_file["bit2_uniref.fa"] == {"q1"}
    assert all_hits == {"q0", "q1"}


def test_write_shuffled_manifest_preserves_all_rows_and_flags(tmp_path: Path) -> None:
    rows = [(f"id_{i}", "A" * (50 + (i % 500)), i % 16) for i in range(400)]
    summary = write_shuffled_manifest(rows, tmp_path / "manifest", num_shards=4, seed=42)
    assert summary["total_rows"] == 400 and summary["num_shards"] == 4
    reloaded = []
    for p in sorted((tmp_path / "manifest").glob("shard-*.parquet")):
        t = pq.read_table(p)
        assert t.schema.equals(MANIFEST_SCHEMA)
        reloaded.extend(
            zip(
                t["sequence_id"].to_pylist(),
                t["sequence"].to_pylist(),
                t["holdout_flags"].to_pylist(),
                strict=True,
            )
        )
    assert sorted(reloaded) == sorted(rows)
    assert list((tmp_path / "manifest").glob("*.tmp")) == []


def test_write_shuffled_manifest_intra_shard_order_and_empty_shards(tmp_path: Path) -> None:
    rows = [("id_a", "A" * 60, 0), ("id_b", "C" * 60, 8)]
    summary = write_shuffled_manifest(rows, tmp_path / "manifest", num_shards=5, seed=99)
    assert summary["total_rows"] == 2 and summary["num_shards"] == 5
    shards = sorted((tmp_path / "manifest").glob("shard-*.parquet"))
    assert len(shards) == 5
    for sid, _, _ in rows:
        bucket, _ = shard_bucket(sid, 5, seed=99)
        tbl = pq.read_table(tmp_path / "manifest" / f"shard-{bucket:05d}.parquet")
        assert sid in tbl["sequence_id"].to_pylist()
    # Check intra-shard order by (digest, seq_id) when multiple rows land in 1 shard
    many = [(f"s_{i}", "A" * 55, 0) for i in range(25)]
    write_shuffled_manifest(many, tmp_path / "single", num_shards=1, seed=42)
    tbl1 = pq.read_table(tmp_path / "single" / "shard-00000.parquet")
    got_ids = tbl1["sequence_id"].to_pylist()
    expected_ids = sorted(
        [r[0] for r in many],
        key=lambda k: (shard_bucket(k, 1, seed=42)[1], k),
    )
    assert got_ids == expected_ids


def test_cli_freeze_only_and_freeze_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tr_dir = tmp_path / "trrosetta"
    tr_dir.mkdir()
    tr_seq = "ACDEFGHIKLMNPQRSTVWY" * 3
    (tr_dir / "fam0.a3m").write_text(f">tr0\n{tr_seq}\n>tr_leaf\n{tr_seq}\n")

    struct_dir = tmp_path / "struct"
    (struct_dir / "casp15_16").mkdir(parents=True)
    (struct_dir / "cameo").mkdir(parents=True)
    (struct_dir / "pdb40").mkdir(parents=True)
    (struct_dir / "casp15_16" / "T1.pdb").write_text("SEQRES   1 A    3  MET MET MET\n")

    uniref_eval = tmp_path / "uniref"
    uniref_train = uniref_eval / "train"
    uniref_train.mkdir(parents=True)
    pq.write_table(
        pa.table({"sequence_id": ["eval0"], "sequence": ["G" * 60]}),
        uniref_eval / "eval.parquet",
    )

    # Create 20 clean + 3 holdout-matching candidates in uniref/train/
    train_ids = ["hit_tr", "hit_struct", "hit_uniref"] + [f"clean_{i}" for i in range(20)]
    train_seqs = [tr_seq, "M" * 60, "G" * 60] + [
        ("ACDEFGHIKLMNPQRSTVWY" * 4)[:-1] + "ACDEFGHIKLMNPQRSTVWY"[i % 20] for i in range(20)
    ]
    train_nm = [5] * len(train_ids)
    pq.write_table(
        pa.table({"sequence_id": train_ids, "sequence": train_seqs, "n_members": train_nm}),
        uniref_train / "part-000.parquet",
    )

    # 1. freeze-only mode
    out_freeze = tmp_path / "out_freeze"
    main(
        [
            "--mode",
            "freeze-only",
            "--trrosetta-test-dir",
            str(tr_dir),
            "--struct-eval-dir",
            str(struct_dir),
            "--uniref-eval-dir",
            str(uniref_eval),
            "--uniref-train-dir",
            str(uniref_train),
            "--out-dir",
            str(out_freeze),
            "--mmseqs-bin",
            str(tmp_path / "missing_mmseqs"),
        ]
    )
    assert (out_freeze / "holdouts" / "bit0_exemplars.fa").exists()
    assert (out_freeze / "holdouts" / "bit0_leaves95.fa").exists()
    assert (out_freeze / "holdouts" / "bit1_struct.fa").exists()
    assert (out_freeze / "holdouts" / "bit2_uniref.fa").exists()
    assert (out_freeze / "holdouts" / "holdout_summary.json").exists()
    freeze_summary = json.loads((out_freeze / "holdouts" / "holdout_summary.json").read_text())
    assert freeze_summary["bit0_stats"]["linclust_used"] is False
    assert not (out_freeze / ".work" / "manifest").exists()

    # Upfront validation: freeze-and-manifest must fail fast if mmseqs_bin or input dirs are missing
    out_missing_mm = tmp_path / "out_missing_mm"
    with pytest.raises(FileNotFoundError, match="mmseqs"):
        main(
            [
                "--mode",
                "freeze-and-manifest",
                "--trrosetta-test-dir",
                str(tr_dir),
                "--struct-eval-dir",
                str(struct_dir),
                "--uniref-eval-dir",
                str(uniref_eval),
                "--uniref-train-dir",
                str(uniref_train),
                "--out-dir",
                str(out_missing_mm),
                "--mmseqs-bin",
                str(tmp_path / "missing_mmseqs"),
            ]
        )
    assert not (out_missing_mm / "holdouts" / "bit0_leaves95.fa").exists()

    with pytest.raises(FileNotFoundError, match="struct-eval-dir"):
        main(
            [
                "--mode",
                "freeze-only",
                "--trrosetta-test-dir",
                str(tr_dir),
                "--struct-eval-dir",
                str(tmp_path / "missing_struct"),
                "--uniref-eval-dir",
                str(uniref_eval),
                "--out-dir",
                str(tmp_path / "out_missing_struct"),
            ]
        )

    # 2. freeze-and-manifest mode with fake mmseqs binary and mocked run_mmseqs_screen
    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\n")
    screen_calls: dict[str, tuple[float, float, int]] = {}

    def fake_screen(
        mm_bin: Path,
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
        tname = target_fa.name
        screen_calls[tname] = (min_seq_id, cov, cov_mode)
        if tname == "bit0_exemplars.fa":
            return {"hit_tr"}
        if tname == "bit0_leaves95.fa":
            return {"hit_tr", "hit_struct"}  # hit_struct gets both bit 0 and bit 1
        if tname == "bit1_struct.fa":
            return {"hit_struct"}
        if tname == "bit2_uniref.fa":
            return {"hit_uniref"}
        if tname == "bit3_evo_all.fa":
            return set()  # verify reserved val/test IDs still get BIT_EVO_VALTEST
        return set()

    import tools.evo_data.holdouts as holdouts_mod

    monkeypatch.setattr(holdouts_mod, "run_mmseqs_screen", fake_screen)
    # Also bypass easy-linclust subprocess inside extract_trrosetta_test_fastas
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: (
            Path(f"{cmd[3]}_rep_seq.fasta").write_text(f">r0\n{tr_seq}\n"),
            subprocess.CompletedProcess(cmd, 0),
        )[1],
    )

    out_full = tmp_path / "out_full"
    main(
        [
            "--mode",
            "freeze-and-manifest",
            "--trrosetta-test-dir",
            str(tr_dir),
            "--struct-eval-dir",
            str(struct_dir),
            "--uniref-eval-dir",
            str(uniref_eval),
            "--uniref-train-dir",
            str(uniref_train),
            "--out-dir",
            str(out_full),
            "--mmseqs-bin",
            str(mmseqs_bin),
            "--threads",
            "4",
            "--num-shards",
            "3",
            "--n-val",
            "2",
            "--n-test",
            "2",
            "--seed",
            "42",
        ]
    )

    split_data = json.loads((out_full / "holdouts" / "bit3_split.json").read_text())
    assert screen_calls == {
        "bit0_exemplars.fa": (0.30, 0.50, 1),
        "bit0_leaves95.fa": (0.70, 0.80, 0),
        "bit1_struct.fa": (0.30, 0.50, 1),
        "bit2_uniref.fa": (0.70, 0.80, 0),
        "bit3_evo_all.fa": (0.30, 0.50, 1),
    }
    full_summary = json.loads((out_full / "holdouts" / "holdout_summary.json").read_text())
    assert full_summary["bit0_stats"]["linclust_used"] is True
    assert set(split_data.keys()) == {"val", "test"}
    assert len(split_data["val"]) == 2 and len(split_data["test"]) == 2
    reserved = set(split_data["val"]) | set(split_data["test"])
    assert reserved.isdisjoint({"hit_tr", "hit_struct", "hit_uniref"})

    # Read back manifest shards: all 23 rows retained with exact bitmasks
    shards = sorted((out_full / ".work" / "manifest").glob("shard-*.parquet"))
    assert len(shards) == 3
    flags_by_id: dict[str, int] = {}
    for sp in shards:
        tbl = pq.read_table(sp)
        assert tbl.schema.equals(MANIFEST_SCHEMA)
        for sid, fl in zip(
            tbl["sequence_id"].to_pylist(), tbl["holdout_flags"].to_pylist(), strict=True
        ):
            flags_by_id[sid] = fl

    assert len(flags_by_id) == 23
    assert flags_by_id["hit_tr"] == BIT_TRROSETTA
    assert flags_by_id["hit_struct"] == (BIT_TRROSETTA | BIT_STRUCTURE)
    assert flags_by_id["hit_uniref"] == BIT_UNIREF_EVAL
    for rid in reserved:
        assert flags_by_id[rid] == BIT_EVO_VALTEST
    for cid in set(train_ids) - {"hit_tr", "hit_struct", "hit_uniref"} - reserved:
        assert flags_by_id[cid] == 0


def test_extract_structure_and_uniref_fastas_reads_manifest_parquet(tmp_path: Path) -> None:
    struct_dir = tmp_path / "struct_manifest"
    struct_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "set": ["casp15_16", "cameo", "pdb40", "pdb40_256"],
                "name": ["T1104", "7a73_A", "1abc_A", "1abc_A"],
                "sequence": ["A" * 60, "C" * 60, "D" * 60, "D" * 60],
            }
        ),
        struct_dir / "manifest.parquet",
    )
    uniref_root = tmp_path / "uniref"
    uniref_root.mkdir()
    pq.write_table(
        pa.table({"sequence_id": ["e0"], "sequence": ["E" * 60]}),
        uniref_root / "eval.parquet",
    )
    bit1_fa, bit2_fa, counts = extract_structure_and_uniref_fastas(
        struct_dir, uniref_root, tmp_path / "out"
    )
    assert counts["casp15_16"] == 1
    assert counts["cameo"] == 1
    assert counts["pdb40"] == 1
    assert counts["pdb40_256"] == 1
    # Duplicate sequence from pdb40_256 subset is deduplicated in bit1_struct.fa
    assert counts["bit1_total"] == 3
    assert counts["bit2_total"] == 1
    assert "D" * 60 in bit1_fa.read_text()
    assert "E" * 60 in bit2_fa.read_text()
