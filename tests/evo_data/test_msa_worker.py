"""Tests for tools.evo_data.msa_worker."""

from __future__ import annotations

import math
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tools.evo_data import msa_worker
from tools.evo_data.msa_worker import (
    LocalGpuServer,
    assemble_final_shard,
    assemble_msa_row,
    build_envdb_commands,
    build_uniref30_commands,
    compute_neff_from_a3m,
    filter_envdb_hits,
    main,
    parse_a3m_db_to_rows,
    parse_shard_spec,
    parse_top_c30_hits,
    stage_dbs_to_shm,
)
from tools.evo_data.schemas import MANIFEST_SCHEMA, MSA_SCHEMA, MSA_TMP_SCHEMA


def _make_fake_a3m_db(
    db_path: Path,
    entries_by_qid: dict[int, list[tuple[str, str]]],
) -> None:
    """Write an MMseqs2-style NUL-delimited A3M database and ``.index`` file."""
    offset = 0
    index_lines: list[str] = []
    with db_path.open("wb") as dfh:
        for qid in sorted(entries_by_qid):
            recs = entries_by_qid[qid]
            payload = "".join(f">{hdr}\n{seq}\n" for hdr, seq in recs).encode("utf-8") + b"\x00"
            dfh.write(payload)
            index_lines.append(f"{qid}\t{offset}\t{len(payload)}\n")
            offset += len(payload)
    Path(f"{db_path}.index").write_text("".join(index_lines), encoding="utf-8")


def _naive_reference_neff(
    query_seq: str,
    entries: list[tuple[str, str]],
    identity_threshold: float = 0.80,
) -> float:
    """Explicit 3D NumPy reference matching extract_distill_uniref50_worker.py."""
    alphabet = "ARNDCEQGHILKMFPSTWYV"
    aa_to_idx = {aa: idx for idx, aa in enumerate(alphabet)}
    qlen = len(query_seq)
    rows = [query_seq]
    for _, seq in entries:
        mc = "".join(ch for ch in seq if ch == "-" or ("A" <= ch <= "Z"))
        if len(mc) == qlen:
            rows.append(mc)
    if len(rows) <= 1:
        return 1.0
    arr = np.frombuffer("".join(rows).encode("ascii"), dtype="S1").reshape(len(rows), qlen)
    encoded = np.full(arr.shape, 20, dtype=np.uint8)
    valid = np.zeros(arr.shape, dtype=bool)
    for aa, idx in aa_to_idx.items():
        b_aa = aa.encode("ascii")
        encoded[arr == b_aa] = idx
        valid |= arr == b_aa
    matches = (encoded[:, None, :] == encoded[None, :, :]) & valid[:, None, :] & valid[None, :, :]
    n_non_gap = np.maximum(valid.sum(axis=1), 1)
    identities = matches.sum(axis=2, dtype=np.int32) / n_non_gap[:, None]
    clusters = (identities >= identity_threshold).sum(axis=1)
    weights = np.divide(1.0, clusters, out=np.zeros(len(rows)), where=clusters > 0)
    weights[valid.sum(axis=1) == 0] = 0.0
    return max(1.0, float(weights.sum()))


def test_build_uniref30_commands_flags_and_c30_export(tmp_path: Path) -> None:
    cmds = dict(
        build_uniref30_commands(
            Path("/bin/mmseqs"),
            tmp_path / "q.fa",
            tmp_path / "db",
            tmp_path / "w",
            threads=16,
            db_load_mode=2,
        )
    )
    assert cmds["search"][cmds["search"].index("--gpu") + 1] == "1"
    assert cmds["search"][cmds["search"].index("--gpu-server") + 1] == "1"
    assert cmds["search"][cmds["search"].index("--max-seqs") + 1] == "2000"
    assert cmds["search"][cmds["search"].index("--db-load-mode") + 1] == "2"
    assert (
        "--max-seq-id" in cmds["expandaln"]
        and cmds["expandaln"][cmds["expandaln"].index("--max-seq-id") + 1] == "0.99"
    )
    assert cmds["align"][cmds["align"].index("--max-accept") + 1] == "4000"
    assert cmds["align"][cmds["align"].index("--alt-ali") + 1] == "0"
    assert (
        "--diff" in cmds["result2msa"]
        and cmds["result2msa"][cmds["result2msa"].index("--diff") + 1] == "512"
    )
    assert cmds["result2msa"][cmds["result2msa"].index("--filter-min-enable") + 1] == "512"
    assert cmds["result2msa"][cmds["result2msa"].index("--max-seq-id") + 1] == "0.99"
    assert cmds["result2msa"][cmds["result2msa"].index("--msa-format-mode") + 1] == "6"
    assert cmds["result2msa"][cmds["result2msa"].index("--qid") + 1] == "0.0,0.2,0.4,0.6,0.8,1.0"
    assert "convertalis_c30" in cmds
    conv = cmds["convertalis_c30"]
    assert conv[1] == "convertalis"
    assert conv[conv.index("--format-output") + 1] == "query,target,fident,qcov,evalue"
    assert str(tmp_path / "w" / "c30_hits.tsv") in conv


def test_build_envdb_commands_flags_and_profile_reuse(tmp_path: Path) -> None:
    qdb = tmp_path / "u30" / "qdb"
    prof_res = tmp_path / "u30" / "prof_res"
    cmds = dict(
        build_envdb_commands(
            Path("/bin/mmseqs"),
            qdb,
            prof_res,
            tmp_path / "db",
            tmp_path / "w_env",
            threads=16,
            db_load_mode=0,
        )
    )
    search_cmd = cmds["search"]
    assert search_cmd[2] == str(prof_res)
    assert search_cmd[3] == str(tmp_path / "db" / "colabfold_envdb_202108_db")
    assert search_cmd[search_cmd.index("--num-iterations") + 1] == "1"
    assert search_cmd[search_cmd.index("--gpu") + 1] == "1"
    assert search_cmd[search_cmd.index("--gpu-server") + 1] == "1"
    assert cmds["expandaln"][cmds["expandaln"].index("--max-seq-id") + 1] == "0.99"
    assert cmds["align"][2] == str(prof_res)
    assert cmds["align"][cmds["align"].index("--max-accept") + 1] == "4000"
    assert cmds["align"][cmds["align"].index("--alt-ali") + 1] == "0"
    r2m = cmds["result2msa"]
    assert r2m[2] == str(qdb)
    assert r2m[5] == str(tmp_path / "w_env" / "envdb.a3m")
    assert r2m[r2m.index("--msa-format-mode") + 1] == "6"
    assert r2m[r2m.index("--max-seq-id") + 1] == "0.99"
    assert r2m[r2m.index("--filter-min-enable") + 1] == "512"
    assert r2m[r2m.index("--diff") + 1] == "512"
    assert r2m[r2m.index("--qid") + 1] == "0.0,0.2,0.4,0.6,0.8,1.0"


def test_parse_top_c30_hits_filters_thresholds(tmp_path: Path) -> None:
    tsv = tmp_path / "hits.tsv"
    tsv.write_text(
        "r0\tUniRef30_BADCOV\t0.80\t0.30\t1e-10\n"
        "r0\tUniRef30_GOOD1\t0.45\t0.85\t1e-20\n"
        "r0\tUniRef30_GOOD2\t0.60\t0.90\t1e-5\n"
        "r1\tUniRef30_LOWID\t0.25\t0.90\t1e-10\n",
        encoding="utf-8",
    )
    top = parse_top_c30_hits(tsv)
    assert top == {"r0": "UniRef30_GOOD1"}


def test_parse_top_c30_hits_tie_break_and_missing(tmp_path: Path) -> None:
    assert parse_top_c30_hits(tmp_path / "missing.tsv") == {}
    tsv = tmp_path / "ties.tsv"
    tsv.write_text(
        "q0\tU30_A\t0.40\t0.60\t1e-15\n"
        "q0\tU30_B\t0.70\t0.60\t1e-15\n"
        "q1\tU30_FIRST\t0.50\t0.70\t1e-12\n"
        "q1\tU30_SECOND\t0.50\t0.90\t1e-12\n"
        "q2\tU30_HIGE\t0.90\t0.90\t5e-3\n",
        encoding="utf-8",
    )
    assert parse_top_c30_hits(tsv) == {"q0": "U30_B", "q1": "U30_FIRST"}


def test_filter_envdb_hits_drops_short_fragments_and_tags_prefix() -> None:
    entries = [
        ("frag1", "A" * 20 + "-" * 80),  # cov 0.20 -> drop
        ("good1", "A" * 60 + "gg" + "-" * 40),  # 60 match cols / 100 -> keep (cov 0.60)
        ("envdb:already", "A" * 80 + "-" * 20),  # keep without double prefix
    ]
    kept = filter_envdb_hits(entries, query_len=100, min_cov=0.50)
    assert [h for h, _ in kept] == ["envdb:good1", "envdb:already"]
    assert "gg" in kept[0][1]  # lowercase insertions preserved!


def test_filter_envdb_hits_excludes_insertions_dots_stars_and_validates_qlen() -> None:
    entries = [
        ("ins_padded", "A" * 40 + "gggggggggg" + "." * 10 + "-" * 50 + "*"),
    ]
    assert filter_envdb_hits(entries, query_len=100, min_cov=0.50) == []
    with pytest.raises(ValueError, match="query_len"):
        filter_envdb_hits(entries, query_len=0)


def test_compute_neff_and_assemble_msa_row_singleton_and_insertions() -> None:
    q = "A" * 60
    # Singleton MSA
    row_single = assemble_msa_row("q0", q, 0, [], [], None)
    assert row_single["msa_depth"] == 1
    assert row_single["neff"] == pytest.approx(1.0)
    assert row_single["n_insert_seqs"] == 0
    assert row_single["c30_cluster_id"] == "q0"
    assert row_single["msa_a3m"] == f">q0\n{q}"

    # Multi-seq with ragged lowercase insertions + '.' pads
    u30 = [
        ("UniRef100_H1", "A" * 30 + "ggg" + "C" * 30),  # 50% id, has insertions
        ("UniRef100_H2", "A" * 30 + "..." + "A" * 30),  # 100% id to query (no insertions)
    ]
    env = [("envdb:E1", "D" * 60)]
    row = assemble_msa_row("q1", q, 4, u30, env, "UniRef30_X")
    assert row["msa_depth"] == 4
    assert row["n_insert_seqs"] == 1
    assert row["n_uniref30_hits"] == 2 and row["n_envdb_hits"] == 1
    assert row["c30_cluster_id"] == "UniRef30_X"
    assert row["holdout_flags"] == 4
    assert "ggg" in row["msa_a3m"]
    assert 2.0 <= row["neff"] <= 3.5
    assert row["neff"] == pytest.approx(3.0)
    assert row["neff_sqrt_l"] == pytest.approx(3.0 / math.sqrt(60))


def test_compute_neff_matches_reference_edge_cases_and_subsampling() -> None:
    q = "ACDEFGHIKLMNPQRSTVWY" * 3  # len 60
    entries = [
        ("h_exact80", q[:48] + "A" * 12),  # 48/60 == 0.80 -> clusters with q
        ("h_gapped", q[:45] + "ttt" + "-" * 15),  # 45/45 == 1.0 to itself, 45/60=0.75 to q
        ("h_ragged_bad", "ACDE"),  # mismatched match-col length -> skipped safely
        ("h_all_x", "X" * 60),  # non-standard AAs -> weight 0
    ]
    got = compute_neff_from_a3m(q, entries, identity_threshold=0.80, max_seqs=512)
    ref = _naive_reference_neff(q, entries, identity_threshold=0.80)
    assert got == pytest.approx(ref, rel=1e-6)

    # Deterministic subsampling when > max_seqs
    many = [(f"h_{i}", ("C" if i % 2 else "D") * 60) for i in range(40)]
    n1 = compute_neff_from_a3m(q, many, max_seqs=10)
    n2 = compute_neff_from_a3m(q, many, max_seqs=10)
    assert n1 == n2 and n1 >= 1.0


def test_assemble_msa_row_duplicate_query_and_schema_roundtrip() -> None:
    q = "M" * 60
    u30 = [
        ("q1", "M" * 60),  # exact query duplicate at index 0 -> skipped
        ("UniRef100_IDENT", "M" * 60),  # distinct homolog ID with identical seq -> kept
        ("bad_len", "M" * 10),  # corrupt match length -> skipped
    ]
    row = assemble_msa_row("q1", q, 8, u30, [], None)
    assert row["n_uniref30_hits"] == 1
    assert row["msa_depth"] == 2
    assert row["c30_cluster_id"] == "q1"
    tbl = pa.Table.from_pylist([row], schema=MSA_SCHEMA)
    assert tbl.schema.equals(MSA_SCHEMA)


def test_parse_a3m_db_to_rows_with_nul_bytes(tmp_path: Path) -> None:
    a3m_db = tmp_path / "out.a3m"
    _make_fake_a3m_db(
        a3m_db,
        {
            0: [("0", "ACDE"), ("UniRef100_A", "ACggDE"), ("UniRef100_B", "AC-E")],
            1: [("1", "GGGG")],
        },
    )
    qid_to_idx = {0: "0", 1: "1"}
    parsed = parse_a3m_db_to_rows(a3m_db, qid_to_idx)
    assert parsed["0"] == [("UniRef100_A", "ACggDE"), ("UniRef100_B", "AC-E")]
    assert parsed["1"] == []


def test_stage_dbs_to_shm_thresholds_and_fallback(tmp_path: Path) -> None:
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    for name in ("uniref30_2302_db", "colabfold_envdb_202108_db"):
        for ext in ("", ".dbtype", ".index", ".idx", ".idx.dbtype"):
            (db_dir / f"{name}{ext}").write_bytes(b"payload")

    def _usage_gb(gb: float) -> Any:
        nbytes = int(gb * (1024**3))
        return type("Usage", (), {"total": nbytes, "used": 0, "free": nbytes})()

    # Low shm -> fallback db_load_mode=0
    with (
        patch("tools.evo_data.msa_worker.shutil.disk_usage", return_value=_usage_gb(200)),
        patch("tools.evo_data.msa_worker._read_cgroup_memory_gb", return_value=2000.0),
    ):
        target_dir, mode = stage_dbs_to_shm(db_dir, tmp_path / "shm1", include_envdb=False)
        assert (target_dir, mode) == (db_dir, 0)

    # Low cgroup -> fallback db_load_mode=0
    with (
        patch("tools.evo_data.msa_worker.shutil.disk_usage", return_value=_usage_gb(800)),
        patch("tools.evo_data.msa_worker._read_cgroup_memory_gb", return_value=230.0),
    ):
        target_dir, mode = stage_dbs_to_shm(db_dir, tmp_path / "shm2", include_envdb=False)
        assert (target_dir, mode) == (db_dir, 0)

    # Mid shm (450 GB, 600 GB cgroup) with envdb -> stage uniref30 only, leave envdb on db_dir
    shm3 = tmp_path / "shm3"
    with (
        patch("tools.evo_data.msa_worker.shutil.disk_usage", return_value=_usage_gb(450)),
        patch("tools.evo_data.msa_worker._read_cgroup_memory_gb", return_value=600.0),
    ):
        target_dir, mode = stage_dbs_to_shm(db_dir, shm3, include_envdb=True)
        assert (target_dir, mode) == (shm3, 2)
        assert (shm3 / "uniref30_2302_db.dbtype").is_file()
        assert not (shm3 / "colabfold_envdb_202108_db.dbtype").exists()

    # High shm (800 GB, 1200 GB cgroup) with envdb -> stage both
    shm4 = tmp_path / "shm4"
    with (
        patch("tools.evo_data.msa_worker.shutil.disk_usage", return_value=_usage_gb(800)),
        patch("tools.evo_data.msa_worker._read_cgroup_memory_gb", return_value=1200.0),
    ):
        target_dir, mode = stage_dbs_to_shm(db_dir, shm4, include_envdb=True)
        assert (target_dir, mode) == (shm4, 2)
        assert (shm4 / "uniref30_2302_db.dbtype").is_file()
        assert (shm4 / "colabfold_envdb_202108_db.dbtype").is_file()


def test_assemble_final_shard_sorts_validates_and_writes_atomically(tmp_path: Path) -> None:
    q = "A" * 60
    r0 = {"row_idx": 0, **assemble_msa_row("id0", q, 0, [], [], None)}
    r1 = {"row_idx": 1, **assemble_msa_row("id1", q, 1, [("h1", "C" * 60)], [], "U30_1")}
    r2 = {
        "row_idx": 2,
        **assemble_msa_row("id2", q, 2, [("h2", "A" * 30 + "gg" + "C" * 30)], [], None),
    }
    r3 = {"row_idx": 3, **assemble_msa_row("id3", q, 4, [], [], None)}

    p_a = tmp_path / "part_a.parquet"
    p_b = tmp_path / "part_b.parquet"
    pq.write_table(pa.Table.from_pylist([r2, r0], schema=MSA_TMP_SCHEMA), p_a)
    pq.write_table(pa.Table.from_pylist([r3, r1], schema=MSA_TMP_SCHEMA), p_b)

    out_path = tmp_path / "out" / "shard-00000.parquet"
    summary = assemble_final_shard([p_a, p_b], out_path, expected_rows=4)
    assert summary["rows"] == 4
    tbl = pq.read_table(out_path)
    assert tbl.schema.equals(MSA_SCHEMA)
    assert tbl["sequence_id"].to_pylist() == ["id0", "id1", "id2", "id3"]
    assert tbl["holdout_flags"].to_pylist() == [0, 1, 2, 4]
    assert not list((tmp_path / "out").glob("*.tmp*"))
    meta = pq.ParquetFile(out_path).metadata
    assert meta.row_group(0).column(0).compression == "ZSTD"

    # Duplicate/missing row_idx must fail loudly
    p_bad = tmp_path / "part_bad.parquet"
    pq.write_table(pa.Table.from_pylist([r0, r0], schema=MSA_TMP_SCHEMA), p_bad)
    with pytest.raises((RuntimeError, ValueError)):
        assemble_final_shard([p_bad, p_b], out_path, expected_rows=4)
    with pytest.raises((RuntimeError, ValueError)):
        assemble_final_shard([p_a, p_b], out_path, expected_rows=5)


def test_parse_shard_spec() -> None:
    assert parse_shard_spec("0,1,2,3") == [0, 1, 2, 3]
    assert parse_shard_spec("0-3") == [0, 1, 2, 3]
    assert parse_shard_spec("0-2,5,7-8") == [0, 1, 2, 5, 7, 8]
    with pytest.raises(ValueError):
        parse_shard_spec("")
    with pytest.raises(ValueError):
        parse_shard_spec("5-2")


def test_local_gpu_server_cleans_up_on_early_exit(tmp_path: Path) -> None:
    fake_script = tmp_path / "fake_mmseqs.py"
    fake_script.write_text("import sys; print('fatal gpu error'); sys.exit(2)\n", encoding="utf-8")
    srv = LocalGpuServer(
        Path(fake_script),
        tmp_path / "db",
        gpu_id="0",
        max_seqs=2000,
        db_load_mode=0,
    )
    with patch("tools.evo_data.msa_worker.subprocess.Popen") as popen_mock:
        real_proc = subprocess.Popen(
            ["python3", str(fake_script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        popen_mock.return_value = real_proc
        with pytest.raises(RuntimeError, match="exited"):
            srv.__enter__()
        assert real_proc.stdout is not None and real_proc.stdout.closed


def test_main_single_manifest_and_shard_mode_mocked(tmp_path: Path) -> None:
    seq_a = "A" * 60
    seq_b = "C" * 60
    manifest_tbl = pa.table(
        {
            "sequence_id": ["seq_a", "seq_b"],
            "sequence": [seq_a, seq_b],
            "holdout_flags": [0, 8],
        },
        schema=MANIFEST_SCHEMA,
    )
    single_manifest = tmp_path / "gate1_manifest.parquet"
    pq.write_table(manifest_tbl, single_manifest)

    db_dir = tmp_path / "db"
    db_dir.mkdir()
    mmseqs_bin = tmp_path / "mmseqs"
    mmseqs_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    batch_seqs: dict[Path, list[str]] = {}

    def _fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        subcmd = cmd[1]
        if subcmd == "createdb":
            fasta = Path(cmd[2])
            qdb = Path(cmd[3])
            qdb.parent.mkdir(parents=True, exist_ok=True)
            lines = fasta.read_text().splitlines()
            headers = [ln[1:].strip() for ln in lines if ln.startswith(">")]
            seqs = [ln.strip() for ln in lines if ln and not ln.startswith(">")]
            batch_seqs[qdb.parent] = seqs
            Path(f"{qdb}.lookup").write_text(
                "".join(f"{idx}\t{hdr}\t0\n" for idx, hdr in enumerate(headers)),
                encoding="utf-8",
            )
            Path(f"{qdb}_h").write_bytes(b"")
        elif subcmd == "result2profile":
            prof = Path(cmd[5])
            Path(f"{prof}.dbtype").write_bytes(b"")
        elif subcmd == "convertalis":
            tsv = Path(cmd[5])
            seqs = batch_seqs[tsv.parent]
            lines = [
                f"{idx}\tUniRef30_MATCH\t0.55\t0.90\t1e-25\n"
                for idx, seq in enumerate(seqs)
                if seq == seq_a
            ]
            tsv.write_text("".join(lines), encoding="utf-8")
        elif subcmd == "result2msa":
            out_a3m = Path(cmd[5])
            qdb_parent = Path(cmd[2]).parent
            seqs = batch_seqs[qdb_parent]
            if out_a3m.name == "out.a3m":
                entries: dict[int, list[tuple[str, str]]] = {}
                for idx, seq in enumerate(seqs):
                    if seq == seq_a:
                        entries[idx] = [
                            (str(idx), seq_a),
                            ("UniRef100_H1", "A" * 30 + "gg" + "D" * 30),
                        ]
                    else:
                        entries[idx] = [(str(idx), seq_b)]
                _make_fake_a3m_db(out_a3m, entries)
            elif out_a3m.name == "envdb.a3m":
                entries = {}
                for idx, seq in enumerate(seqs):
                    if seq == seq_a:
                        entries[idx] = [
                            (str(idx), seq_a),
                            ("FRAG_DROP", "A" * 10 + "-" * 50),
                            ("E_KEEP", "E" * 60),
                        ]
                    else:
                        entries[idx] = [(str(idx), seq_b)]
                _make_fake_a3m_db(out_a3m, entries)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    class _NoopGpuServer:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _NoopGpuServer:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

    out_single = tmp_path / "gate1_out" / "msa.parquet"
    with (
        patch("tools.evo_data.msa_worker.LocalGpuServer", _NoopGpuServer),
        patch("tools.evo_data.msa_worker.subprocess.run", side_effect=_fake_subprocess_run),
        patch("tools.evo_data.msa_worker.stage_dbs_to_shm", return_value=(db_dir, 0)),
    ):
        main(
            [
                "--single-manifest-parquet",
                str(single_manifest),
                "--out-parquet",
                str(out_single),
                "--db-dir",
                str(db_dir),
                "--mmseqs-bin",
                str(mmseqs_bin),
                "--include-envdb",
                "--num-gpus",
                "1",
                "--threads-per-gpu",
                "4",
                "--batch-size",
                "1",
                "--tmp-dir",
                str(tmp_path / "work_single"),
            ]
        )

    res_tbl = pq.read_table(out_single)
    assert res_tbl.schema.equals(MSA_SCHEMA)
    assert res_tbl["sequence_id"].to_pylist() == ["seq_a", "seq_b"]
    assert res_tbl["c30_cluster_id"].to_pylist() == ["UniRef30_MATCH", "seq_b"]
    assert res_tbl["n_uniref30_hits"].to_pylist() == [1, 0]
    assert res_tbl["n_envdb_hits"].to_pylist() == [1, 0]
    assert res_tbl["n_insert_seqs"].to_pylist() == [1, 0]
    assert res_tbl["holdout_flags"].to_pylist() == [0, 8]
    assert "envdb:E_KEEP" in res_tbl["msa_a3m"].to_pylist()[0]
    assert "FRAG_DROP" not in res_tbl["msa_a3m"].to_pylist()[0]

    # Shard mode + resume test
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    pq.write_table(manifest_tbl, manifest_dir / "shard-00000.parquet")
    out_dir = tmp_path / "msa_shards"

    with (
        patch("tools.evo_data.msa_worker.LocalGpuServer", _NoopGpuServer),
        patch("tools.evo_data.msa_worker.subprocess.run", side_effect=_fake_subprocess_run),
        patch("tools.evo_data.msa_worker.stage_dbs_to_shm", return_value=(db_dir, 0)),
    ):
        main(
            [
                "--manifest-dir",
                str(manifest_dir),
                "--out-dir",
                str(out_dir),
                "--shards",
                "0",
                "--db-dir",
                str(db_dir),
                "--mmseqs-bin",
                str(mmseqs_bin),
                "--num-gpus",
                "1",
                "--threads-per-gpu",
                "4",
                "--batch-size",
                "2500",
                "--tmp-dir",
                str(tmp_path / "work_shards"),
            ]
        )

    shard0 = pq.read_table(out_dir / "shard-00000.parquet")
    assert shard0.schema.equals(MSA_SCHEMA)
    assert shard0["n_envdb_hits"].to_pylist() == [0, 0]

    # Second call should skip finalized shard cleanly without invoking subprocess.run
    with patch("tools.evo_data.msa_worker.subprocess.run") as run_mock:
        main(
            [
                "--manifest-dir",
                str(manifest_dir),
                "--out-dir",
                str(out_dir),
                "--shards",
                "0",
                "--db-dir",
                str(db_dir),
                "--mmseqs-bin",
                str(mmseqs_bin),
                "--num-gpus",
                "1",
            ]
        )
        run_mock.assert_not_called()

    # Auto-discovery of shards when --shards is omitted
    out_dir_auto = tmp_path / "msa_shards_auto"
    with (
        patch("tools.evo_data.msa_worker.LocalGpuServer", _NoopGpuServer),
        patch("tools.evo_data.msa_worker.subprocess.run", side_effect=_fake_subprocess_run),
        patch("tools.evo_data.msa_worker.stage_dbs_to_shm", return_value=(db_dir, 0)),
    ):
        main(
            [
                "--manifest-dir",
                str(manifest_dir),
                "--out-dir",
                str(out_dir_auto),
                "--db-dir",
                str(db_dir),
                "--mmseqs-bin",
                str(mmseqs_bin),
                "--num-gpus",
                "1",
                "--tmp-dir",
                str(tmp_path / "work_auto"),
            ]
        )
    assert (out_dir_auto / "shard-00000.parquet").is_file()

    # Default --tmp-dir resolves $TMPDIR dynamically at parse/run time
    custom_tmpdir = tmp_path / "custom_env_tmp"
    custom_tmpdir.mkdir()
    with pytest.MonkeyPatch.context() as mp_ctx:
        mp_ctx.setenv("TMPDIR", str(custom_tmpdir))
        parsed_default = msa_worker._build_arg_parser().parse_args([])
        assert parsed_default.tmp_dir == custom_tmpdir / "evo_msa_work"

        out_dir_env_tmp = tmp_path / "msa_shards_env_tmp"
        seen_work_bases: list[Path] = []
        orig_gpu_worker_main = msa_worker.gpu_worker_main

        def _spy_gpu_worker_main(**kwargs: Any) -> dict[str, Any]:
            seen_work_bases.append(kwargs["tmp_dir"])
            return orig_gpu_worker_main(**kwargs)

        with (
            patch("tools.evo_data.msa_worker.LocalGpuServer", _NoopGpuServer),
            patch("tools.evo_data.msa_worker.subprocess.run", side_effect=_fake_subprocess_run),
            patch("tools.evo_data.msa_worker.stage_dbs_to_shm", return_value=(db_dir, 0)),
            patch("tools.evo_data.msa_worker.gpu_worker_main", side_effect=_spy_gpu_worker_main),
        ):
            main(
                [
                    "--manifest-dir",
                    str(manifest_dir),
                    "--out-dir",
                    str(out_dir_env_tmp),
                    "--shards",
                    "0",
                    "--db-dir",
                    str(db_dir),
                    "--mmseqs-bin",
                    str(mmseqs_bin),
                    "--num-gpus",
                    "1",
                ]
            )
        assert seen_work_bases == [custom_tmpdir / "evo_msa_work"]
        assert (out_dir_env_tmp / "shard-00000.parquet").is_file()


def test_edge_case_validations(tmp_path: Path) -> None:
    empty_out = tmp_path / "empty.parquet"
    summary = assemble_final_shard([], empty_out, expected_rows=0)
    assert summary["rows"] == 0
    assert pq.read_table(empty_out).schema.equals(MSA_SCHEMA)

    with pytest.raises(ValueError, match="query_seq"):
        compute_neff_from_a3m("", [])
    with pytest.raises(ValueError, match="max_seqs"):
        compute_neff_from_a3m("A" * 50, [], max_seqs=0)
    with pytest.raises(ValueError, match="Cannot combine"):
        main(
            [
                "--single-manifest-parquet",
                str(empty_out),
                "--out-parquet",
                str(tmp_path / "x.parquet"),
                "--manifest-dir",
                str(tmp_path),
            ]
        )
    with pytest.raises(ValueError, match="batch-size"):
        main(["--batch-size", "0"])


def _write_fake_mmseqs_wrapper(tmp_path: Path, state_dir: Path) -> Path:
    """Create an executable ``sh -> sys.executable`` fake mmseqs binary for process tests."""
    state_dir.mkdir(parents=True, exist_ok=True)
    py_script = tmp_path / "fake_mmseqs_proc.py"
    py_script.write_text(
        "import os, signal, sys, time\n"
        "from pathlib import Path\n"
        "state_dir = Path(os.environ['FAKE_MMSEQS_STATE_DIR'])\n"
        "subcmd = sys.argv[1]\n"
        "if subcmd == 'gpuserver':\n"
        "    db_name = Path(sys.argv[2]).name\n"
        "    def _on_term(_sig, _frame):\n"
        "        (state_dir / f'{db_name}.sigterm').write_text('1', encoding='utf-8')\n"
        "        sys.exit(0)\n"
        "    signal.signal(signal.SIGTERM, _on_term)\n"
        "    (state_dir / f'{db_name}.pid').write_text(str(os.getpid()), encoding='utf-8')\n"
        "    print('1234567890', flush=True)\n"
        "    while True:\n"
        "        time.sleep(0.05)\n"
        "elif subcmd == 'createdb':\n"
        "    (state_dir / 'createdb.started').write_text('1', encoding='utf-8')\n"
        "    while True:\n"
        "        time.sleep(0.05)\n",
        encoding="utf-8",
    )
    wrapper = tmp_path / "fake_mmseqs.sh"
    wrapper.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(py_script))} "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return wrapper


def _wait_until(predicate: Any, timeout_s: float = 15.0, err_msg: str = "timed out") -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(err_msg)


def _pid_exited_or_zombie(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        stat_txt = stat_path.read_text(encoding="utf-8", errors="replace")
        rparen = stat_txt.rfind(")")
        if rparen != -1 and len(stat_txt) > rparen + 2 and stat_txt[rparen + 2] == "Z":
            return True
    return False


def test_gpu_worker_sigterm_cleans_up_child_servers_and_tmp_dir(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    mmseqs_bin = _write_fake_mmseqs_wrapper(tmp_path, state_dir)
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    work_tmp = tmp_path / "work_tmp"
    shard_tmp = tmp_path / "shard_tmp"

    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["FAKE_MMSEQS_STATE_DIR"] = str(state_dir)
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(repo_root)
    )

    driver = (
        "from pathlib import Path\n"
        "from tools.evo_data.msa_worker import gpu_worker_main\n"
        f"gpu_worker_main(worker_idx=0, gpu_id='0', "
        f"shard_tasks=[(0, [(0, 'q0', {'A' * 60!r}, 0)], Path({str(shard_tmp)!r}))], "
        f"mmseqs_bin=Path({str(mmseqs_bin)!r}), "
        f"uniref30_dir=Path({str(db_dir)!r}), uniref30_load_mode=0, "
        f"envdb_dir=Path({str(db_dir)!r}), envdb_load_mode=0, include_envdb=True, "
        f"tmp_dir=Path({str(work_tmp)!r}))\n"
    )
    worker_proc = subprocess.Popen(
        [sys.executable, "-c", driver],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        u30_pid_file = state_dir / "uniref30_2302_db.pid"
        env_pid_file = state_dir / "colabfold_envdb_202108_db.pid"
        createdb_marker = state_dir / "createdb.started"
        tmp_base = work_tmp / f"evo_msa_g0_{worker_proc.pid}"

        def _ready() -> bool:
            if worker_proc.poll() is not None:
                out = worker_proc.stdout.read() if worker_proc.stdout else ""
                raise AssertionError(f"worker exited early rc={worker_proc.returncode}:\n{out}")
            return (
                u30_pid_file.is_file()
                and env_pid_file.is_file()
                and createdb_marker.is_file()
                and tmp_base.is_dir()
            )

        _wait_until(_ready, timeout_s=15.0, err_msg="worker never reached active mmseqs step")

        u30_pid = int(u30_pid_file.read_text(encoding="utf-8").strip())
        env_pid = int(env_pid_file.read_text(encoding="utf-8").strip())

        # Simulate mp.Pool.terminate() sending SIGTERM to sibling worker
        worker_proc.terminate()
        rc = worker_proc.wait(timeout=15)
        assert rc != 0

        assert (state_dir / "uniref30_2302_db.sigterm").is_file()
        assert (state_dir / "colabfold_envdb_202108_db.sigterm").is_file()
        for child_pid in (u30_pid, env_pid):
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)
        assert not tmp_base.exists()
    finally:
        if worker_proc.poll() is None:
            worker_proc.kill()
            worker_proc.wait(timeout=5)
        if worker_proc.stdout is not None:
            worker_proc.stdout.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux-only")
def test_local_gpu_server_pdeathsig_kills_child_on_parent_sigkill(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    mmseqs_bin = _write_fake_mmseqs_wrapper(tmp_path, state_dir)
    db_path = tmp_path / "uniref30_2302_db"

    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["FAKE_MMSEQS_STATE_DIR"] = str(state_dir)
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(repo_root)
    )

    driver = (
        "import time\n"
        "from pathlib import Path\n"
        "from tools.evo_data.msa_worker import LocalGpuServer\n"
        f"with LocalGpuServer(Path({str(mmseqs_bin)!r}), Path({str(db_path)!r}), "
        "'0', max_seqs=2000, db_load_mode=0):\n"
        f"    Path({str(state_dir / 'parent.ready')!r}).write_text('1', encoding='utf-8')\n"
        "    while True:\n"
        "        time.sleep(0.1)\n"
    )
    parent_proc = subprocess.Popen(
        [sys.executable, "-c", driver],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        pid_file = state_dir / "uniref30_2302_db.pid"
        ready_file = state_dir / "parent.ready"

        def _ready() -> bool:
            if parent_proc.poll() is not None:
                out = parent_proc.stdout.read() if parent_proc.stdout else ""
                raise AssertionError(f"parent exited early rc={parent_proc.returncode}:\n{out}")
            return pid_file.is_file() and ready_file.is_file()

        _wait_until(_ready, timeout_s=15.0, err_msg="LocalGpuServer did not become ready")
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())

        os.kill(parent_proc.pid, signal.SIGKILL)
        parent_proc.wait(timeout=5)

        _wait_until(
            lambda: (
                (state_dir / "uniref30_2302_db.sigterm").is_file()
                and _pid_exited_or_zombie(child_pid)
            ),
            timeout_s=5.0,
            err_msg="gpuserver child was not terminated by PR_SET_PDEATHSIG on parent SIGKILL",
        )
    finally:
        if parent_proc.poll() is None:
            parent_proc.kill()
            parent_proc.wait(timeout=5)
        if parent_proc.stdout is not None:
            parent_proc.stdout.close()
