"""Tests for tools.evo_data.cluster_jobs."""

from __future__ import annotations

import hashlib
import io
import json
import shlex
import subprocess
import tarfile
from pathlib import Path

import pytest
from tools.evo_data import gate1_probe, holdouts, msa_worker, pair_extractor, verify
from tools.evo_data.cluster_jobs import (
    DB_DIR,
    DEFAULT_CORPUS_DIR,
    MMSEQS_BIN,
    STRUCT_EVAL_DIR,
    TRROSETTA_ZENODO_RECORD,
    UNIREF_DIR,
    UNIREF_TRAIN_DIR,
    build_gate1_cmd,
    build_msa_wave_cmds,
    build_step0_cmd,
    build_trrosetta_pairs_cmd,
    find_missing_shards,
    stage_trrosetta_zenodo,
)
from tools.evo_data.cluster_jobs import main as cluster_jobs_main


def _flag_value(cmd: list[str], flag: str) -> str:
    """Return the argument immediately following ``flag`` before ``--``."""
    sep = cmd.index("--")
    prefix = cmd[:sep]
    idx = prefix.index(flag)
    return prefix[idx + 1]


def _remote_script(cmd: list[str]) -> str:
    """Return the remote bash command string after ``--``."""
    sep = cmd.index("--")
    assert sep == len(cmd) - 2
    assert "tools/evo_data" in cmd[:sep]
    return cmd[sep + 1]


def _extract_python_module_invocations(script: str) -> list[tuple[str, list[str]]]:
    """Extract ``(module_name, argv)`` pairs for ``python3 -m tools.evo_data.<mod>`` lines."""
    invocations: list[tuple[str, list[str]]] = []
    in_heredoc = False
    for raw_line in script.splitlines():
        line_stripped = raw_line.strip()
        if in_heredoc:
            if line_stripped == "PY":
                in_heredoc = False
            continue
        if "<<'PY'" in raw_line or '<<"PY"' in raw_line or "<<PY" in raw_line:
            in_heredoc = True
            continue
        if "python3 -m tools.evo_data." not in raw_line:
            continue
        for stmt in raw_line.split(";"):
            stripped = stmt.strip()
            if "python3 -m tools.evo_data." not in stripped:
                continue
            tokens = shlex.split(stripped)
            for idx in range(len(tokens) - 2):
                if (
                    tokens[idx] == "python3"
                    and tokens[idx + 1] == "-m"
                    and tokens[idx + 2].startswith("tools.evo_data.")
                ):
                    mod = tokens[idx + 2]
                    argv: list[str] = []
                    for tok in tokens[idx + 3 :]:
                        if tok in {"&&", "||", "|"}:
                            break
                        argv.append(tok)
                    invocations.append((mod, argv))
                    break
    return invocations


def test_pinned_container_constants() -> None:
    assert str(DB_DIR) == "/mnt/data/colabfold_db"
    assert str(MMSEQS_BIN) == "/mnt/data/colabfold_db/mmseqs_gpu/bin/mmseqs"
    assert str(UNIREF_DIR) == "/mnt/data/datasets/plm-training-data/uniref"
    assert str(UNIREF_TRAIN_DIR) == "/mnt/data/datasets/plm-training-data/uniref/train"
    assert str(STRUCT_EVAL_DIR) == "/mnt/data/datasets/plm-training-data/structure-evals/2026-10-12"
    assert str(DEFAULT_CORPUS_DIR) == "/mnt/data/briney/oplm-data/oplm-evo-data"
    assert TRROSETTA_ZENODO_RECORD == "23315010"


def test_build_commands_use_flyloft_and_bundle_tools() -> None:
    tr_dir = Path("/mnt/data/trrosetta")
    cmd0 = build_step0_cmd(DEFAULT_CORPUS_DIR, tr_dir)
    assert cmd0[:3] == ["flyloft", "job", "submit"]
    assert _flag_value(cmd0, "--cluster") == "coreweave-barcelona"
    assert _flag_value(cmd0, "--name") == "evo-step0-holdouts"
    assert _flag_value(cmd0, "--gpu-type") == "b200"
    assert _flag_value(cmd0, "--gpus") == "2"
    assert _flag_value(cmd0, "--cpus") == "32"
    assert _flag_value(cmd0, "--time") == "04:00:00"
    assert _flag_value(cmd0, "--tool") == "msa-pairformer@1.0.2"
    assert "tools/evo_data" in cmd0[: cmd0.index("--")]

    cmd_tr = build_trrosetta_pairs_cmd(DEFAULT_CORPUS_DIR, tr_dir)
    assert cmd_tr[:3] == ["flyloft", "job", "submit"]
    assert _flag_value(cmd_tr, "--cluster") == "coreweave-barcelona"
    assert _flag_value(cmd_tr, "--name") == "evo-pairs-trrosetta"
    assert _flag_value(cmd_tr, "--gpus") == "0"
    assert _flag_value(cmd_tr, "--cpus") == "32"
    assert _flag_value(cmd_tr, "--mem") == "128G"
    assert _flag_value(cmd_tr, "--time") == "04:00:00"
    assert _flag_value(cmd_tr, "--tool") == "datascience@1.2.0"

    wave = build_msa_wave_cmds(DEFAULT_CORPUS_DIR, list(range(10)), shards_per_job=4)
    assert [w["shards"] for w in wave] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert all(w["include_envdb"] is False for w in wave)
    assert all(_flag_value(w["cmd"], "--time") == "06:00:00" for w in wave)
    assert all(_flag_value(w["cmd"], "--gpus") == "8" for w in wave)
    assert all(_flag_value(w["cmd"], "--gpu-type") == "b200" for w in wave)
    assert all(_flag_value(w["cmd"], "--tool") == "msa-pairformer@1.0.2" for w in wave)


def test_step0_remote_script_contains_guard_zenodo_writable_and_out_copy() -> None:
    script = _remote_script(build_step0_cmd(DEFAULT_CORPUS_DIR, Path("/mnt/data/trrosetta")))
    assert "set -euo pipefail" in script
    assert 'ln -s "$PWD/evo_data" tools/evo_data' in script
    assert 'export PYTHONPATH="$PWD:${PYTHONPATH:-}"' in script
    assert TRROSETTA_ZENODO_RECORD in script
    assert "python3 -m tools.evo_data.holdouts" in script
    assert "holdout_summary.json" in script
    assert "$FLYLOFT_OUT" in script


def test_trrosetta_remote_script_installs_parasail_checks_parity_and_verifies() -> None:
    script = _remote_script(
        build_trrosetta_pairs_cmd(DEFAULT_CORPUS_DIR, Path("/mnt/data/trrosetta"), workers=16)
    )
    assert "pip install --no-cache-dir parasail" in script
    assert "tools.evo_data.alignment" in script
    assert "align_pair" in script
    assert "python3 -m tools.evo_data.pair_extractor" in script
    assert "--align-backend parasail" in script
    assert "python3 -m tools.evo_data.verify" in script
    assert "$FLYLOFT_OUT/trrosetta_verify.json" in script


@pytest.mark.parametrize("include_envdb", [False, True])
def test_gate1_command_structure_and_toggling(include_envdb: bool) -> None:
    cmd = build_gate1_cmd(DEFAULT_CORPUS_DIR, include_envdb=include_envdb)
    tag = "full" if include_envdb else "u30"
    assert cmd[:3] == ["flyloft", "job", "submit"]
    assert _flag_value(cmd, "--cluster") == "coreweave-barcelona"
    assert _flag_value(cmd, "--name") == f"evo-gate1-{tag}"
    assert _flag_value(cmd, "--gpu-type") == "b200"
    assert _flag_value(cmd, "--gpus") == "8"
    assert _flag_value(cmd, "--time") == "03:00:00"
    assert _flag_value(cmd, "--tool") == "msa-pairformer@1.0.2"

    script = _remote_script(cmd)
    assert "tools.evo_data.gate1_probe" in script
    assert "manifest_10k.parquet" in script
    assert "tools.evo_data.msa_worker" in script
    assert f"msa_{tag}/shard-00000.parquet" in script
    assert f"timing_{tag}.json" in script
    assert "$FLYLOFT_OUT" in script
    assert "tools.evo_data.pair_extractor" in script
    assert f"pairs_{tag}" in script
    if include_envdb:
        assert "--include-envdb" in script
    else:
        assert "--include-envdb" not in script


def test_msa_wave_envdb_and_validation() -> None:
    wave_full = build_msa_wave_cmds(
        DEFAULT_CORPUS_DIR,
        [2, 5, 9],
        shards_per_job=2,
        include_envdb=True,
    )
    assert len(wave_full) == 2
    assert [w["shards"] for w in wave_full] == [[2, 5], [9]]
    assert all(w["include_envdb"] is True for w in wave_full)
    assert all(_flag_value(w["cmd"], "--time") == "12:00:00" for w in wave_full)
    assert all("--include-envdb" in _remote_script(w["cmd"]) for w in wave_full)

    assert build_msa_wave_cmds(DEFAULT_CORPUS_DIR, []) == []

    with pytest.raises(ValueError, match="shards_per_job"):
        build_msa_wave_cmds(DEFAULT_CORPUS_DIR, [0, 1], shards_per_job=0)
    with pytest.raises(ValueError, match="non-negative"):
        build_msa_wave_cmds(DEFAULT_CORPUS_DIR, [-1, 0])
    with pytest.raises(ValueError, match="ordered"):
        build_msa_wave_cmds(DEFAULT_CORPUS_DIR, [3, 1])
    with pytest.raises(ValueError, match="ordered"):
        build_msa_wave_cmds(DEFAULT_CORPUS_DIR, [1, 1])


def test_shell_quoting_for_paths_with_spaces() -> None:
    spaced_corpus = Path("/tmp/my corpus/dir'1")
    spaced_tr = Path("/tmp/tr rosetta/data")
    script0 = _remote_script(build_step0_cmd(spaced_corpus, spaced_tr))
    assert shlex.quote(str(spaced_corpus)) in script0
    assert shlex.quote(str(spaced_tr)) in script0
    assert shlex.quote(str(spaced_tr / "test")) in script0

    script_tr = _remote_script(build_trrosetta_pairs_cmd(spaced_corpus, spaced_tr))
    assert shlex.quote(str(spaced_tr / "train")) in script_tr
    assert shlex.quote(str(spaced_corpus / "pairs" / "trrosetta")) in script_tr

    script_g1 = _remote_script(build_gate1_cmd(spaced_corpus, include_envdb=False))
    assert shlex.quote(str(spaced_corpus / ".work" / "gate1" / "manifest_10k.parquet")) in script_g1


def test_validation_for_step0_and_trrosetta_threads_workers() -> None:
    with pytest.raises(ValueError, match="threads"):
        build_step0_cmd(DEFAULT_CORPUS_DIR, Path("/mnt/data/trrosetta"), threads=0)
    with pytest.raises(ValueError, match="workers"):
        build_trrosetta_pairs_cmd(DEFAULT_CORPUS_DIR, Path("/mnt/data/trrosetta"), workers=0)


def test_find_missing_shards(tmp_path: Path) -> None:
    msa_dir = tmp_path / "msa"
    assert find_missing_shards(msa_dir, [0, 1, 2]) == [0, 1, 2]

    msa_dir.mkdir(parents=True)
    (msa_dir / "shard-00000.parquet").write_bytes(b"parquet-bytes")
    (msa_dir / "shard-00001.parquet").write_bytes(b"")  # 0-byte partial/corrupt
    (msa_dir / "shard-00003.parquet").write_bytes(b"ok")

    assert find_missing_shards(msa_dir, [0, 1, 2, 3, 4]) == [1, 2, 4]

    with pytest.raises(ValueError, match="non-negative"):
        find_missing_shards(msa_dir, [-1])


def test_all_emitted_python_cli_flags_parse_against_real_parsers() -> None:
    parsers = {
        "tools.evo_data.holdouts": holdouts._build_arg_parser(),
        "tools.evo_data.msa_worker": msa_worker._build_arg_parser(),
        "tools.evo_data.pair_extractor": pair_extractor._build_arg_parser(),
        "tools.evo_data.gate1_probe": gate1_probe._build_arg_parser(),
        "tools.evo_data.verify": verify._build_arg_parser(),
    }

    commands = [
        build_step0_cmd(DEFAULT_CORPUS_DIR, Path("/mnt/data/trrosetta"), threads=48),
        build_trrosetta_pairs_cmd(DEFAULT_CORPUS_DIR, Path("/mnt/data/trrosetta"), workers=24),
        build_gate1_cmd(DEFAULT_CORPUS_DIR, include_envdb=False),
        build_gate1_cmd(DEFAULT_CORPUS_DIR, include_envdb=True),
        build_msa_wave_cmds(DEFAULT_CORPUS_DIR, [0, 1], include_envdb=False)[0]["cmd"],
        build_msa_wave_cmds(DEFAULT_CORPUS_DIR, [2, 3], include_envdb=True)[0]["cmd"],
    ]

    seen_modules: set[str] = set()
    for cmd in commands:
        invocations = _extract_python_module_invocations(_remote_script(cmd))
        assert invocations, f"No python3 -m tools.evo_data invocations found in {cmd}"
        for mod, argv in invocations:
            seen_modules.add(mod)
            parsed = parsers[mod].parse_args(argv)
            assert parsed is not None

    assert seen_modules == set(parsers.keys())


def test_cli_dry_run_outputs_shell_and_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cluster_jobs_main(["step0", "--format", "json", "--trrosetta-dir", str(tmp_path / "tr")])
    step0_out = json.loads(capsys.readouterr().out)
    assert step0_out["cmd"][:3] == ["flyloft", "job", "submit"]
    assert "flyloft job submit" in step0_out["shell"]

    cluster_jobs_main(["gate1", "--include-envdb", "--format", "shell"])
    g1_shell = capsys.readouterr().out
    assert "evo-gate1-full" in g1_shell

    msa_dir = tmp_path / "corpus" / "msa"
    msa_dir.mkdir(parents=True)
    (msa_dir / "shard-00000.parquet").write_bytes(b"done")
    cluster_jobs_main(
        [
            "msa-wave",
            "--corpus-dir",
            str(tmp_path / "corpus"),
            "--shards",
            "0-2",
            "--shards-per-job",
            "2",
            "--resume-from-existing",
            "--format",
            "json",
        ]
    )
    wave_out = json.loads(capsys.readouterr().out)
    assert [w["shards"] for w in wave_out] == [[1, 2]]
    assert "shell" in wave_out[0]

    cluster_jobs_main(
        ["missing-shards", "--msa-dir", str(msa_dir), "--shards", "0-2", "--format", "json"]
    )
    miss_out = json.loads(capsys.readouterr().out)
    assert miss_out == {"missing_shards": [1, 2]}

    cluster_jobs_main(["trrosetta-pairs", "--format", "shell"])
    tr_shell = capsys.readouterr().out
    assert "evo-pairs-trrosetta" in tr_shell


def test_remote_bash_scripts_pass_bash_syntax_check() -> None:
    commands = [
        build_step0_cmd(Path("/tmp/spaced dir"), Path("/tmp/tr rosetta")),
        build_trrosetta_pairs_cmd(Path("/tmp/spaced dir"), Path("/tmp/tr rosetta")),
        build_gate1_cmd(Path("/tmp/spaced dir"), include_envdb=False),
        build_gate1_cmd(Path("/tmp/spaced dir"), include_envdb=True),
        build_msa_wave_cmds(Path("/tmp/spaced dir"), [0, 1], include_envdb=False)[0]["cmd"],
        build_msa_wave_cmds(Path("/tmp/spaced dir"), [2, 3], include_envdb=True)[0]["cmd"],
    ]
    for cmd in commands:
        script = _remote_script(cmd)
        proc = subprocess.run(
            ["bash", "-n", "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"bash -n failed: {proc.stderr}\nScript:\n{script}"


def test_gate1_manifest_10k_atomic_per_job_publish_and_no_overwrite(tmp_path: Path) -> None:
    script_u30 = _remote_script(build_gate1_cmd(tmp_path, include_envdb=False))
    script_full = _remote_script(build_gate1_cmd(tmp_path, include_envdb=True))
    assert ".manifest_10k.u30" in script_u30
    assert ".manifest_10k.full" in script_full
    assert '--out-shard "$_tmp_manifest"' in script_u30
    assert '--out-shard "$_tmp_manifest"' in script_full

    # Extract only the manifest_10k conditional block and execute it with a stub python3.
    def _manifest_block(script: str) -> str:
        lines = script.splitlines()
        start = next(i for i, ln in enumerate(lines) if "if [ ! -s " in ln)
        end = next(i for i in range(start, len(lines)) if lines[i].strip() == "fi")
        return "\n".join(lines[start : end + 1])

    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    stub_py = stub_bin / "python3"
    stub_py.write_text(
        "#!/usr/bin/env bash\n"
        'out=""\n'
        "while [ $# -gt 0 ]; do\n"
        '  if [ "$1" = "--out-shard" ]; then out="$2"; shift 2; else shift; fi\n'
        "done\n"
        'printf "%s" "${STUB_PAYLOAD:-first}" > "$out"\n',
        encoding="utf-8",
    )
    stub_py.chmod(0o755)

    gate1_dir = tmp_path / ".work" / "gate1"
    gate1_dir.mkdir(parents=True)
    manifest_10k = gate1_dir / "manifest_10k.parquet"

    env_base = {"PATH": f"{stub_bin}:/usr/bin:/bin"}
    proc1 = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _manifest_block(script_u30)],
        env={**env_base, "STUB_PAYLOAD": "from-u30"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc1.returncode == 0, proc1.stderr
    assert manifest_10k.read_text(encoding="utf-8") == "from-u30"
    assert list(gate1_dir.glob(".manifest_10k.*")) == []

    # Simulate concurrent race: remove `-s` guard and force full job to run its publish step
    # while manifest_10k.parquet already exists; first-writer-wins must preserve "from-u30".
    forced_full = _manifest_block(script_full).replace(
        f"if [ ! -s {shlex.quote(str(manifest_10k))} ]; then",
        "if true; then",
    )
    proc2 = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", forced_full],
        env={**env_base, "STUB_PAYLOAD": "from-full"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert manifest_10k.read_text(encoding="utf-8") == "from-u30"
    assert list(gate1_dir.glob(".manifest_10k.*")) == []


def test_stage_trrosetta_zenodo_crash_safe_part_size_md5_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive_buf = io.BytesIO()
    with tarfile.open(fileobj=archive_buf, mode="w:gz") as tf:
        for rel, body in (
            ("trrosetta/train/fam1.a3m", b">q\n" + b"A" * 60 + b"\n"),
            ("trrosetta/test/test1.a3m", b">q\n" + b"C" * 60 + b"\n"),
        ):
            info = tarfile.TarInfo(name=rel)
            info.size = len(body)
            tf.addfile(info, io.BytesIO(body))
    archive_bytes = archive_buf.getvalue()
    archive_md5 = hashlib.md5(archive_bytes).hexdigest()

    meta_bytes = json.dumps(
        {
            "files": [
                {
                    "key": "trrosetta.tar.gz",
                    "size": len(archive_bytes),
                    "checksum": f"md5:{archive_md5}",
                    "links": {"self": "https://zenodo.org/api/files/trrosetta.tar.gz"},
                }
            ]
        }
    ).encode("utf-8")

    calls: list[tuple[str, float | None]] = []
    serve_truncated = {"flag": True}

    def _fake_urlopen(url: str, timeout: float | None = None) -> io.BytesIO:
        calls.append((url, timeout))
        if url.endswith("/records/23315010"):
            return io.BytesIO(meta_bytes)
        if serve_truncated["flag"]:
            return io.BytesIO(archive_bytes[:10])
        return io.BytesIO(archive_bytes)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    tr_dir = tmp_path / "trrosetta"
    dl_dir = tr_dir / ".zenodo_download"
    dl_dir.mkdir(parents=True)
    # Pre-seed a stale non-empty corrupt cached file; must NOT be trusted.
    stale_dest = dl_dir / "trrosetta.tar.gz"
    stale_dest.write_bytes(b"corrupt-partial-cache")

    # 1) Truncated download fails validation, leaves no .part files, and keeps stale dest untouched.
    with pytest.raises(RuntimeError, match="failed size/checksum validation"):
        stage_trrosetta_zenodo(tr_dir, timeout=45.0)
    assert all(timeout == 45.0 for _, timeout in calls)
    assert list(dl_dir.glob("*.part*")) == []
    assert stale_dest.read_bytes() == b"corrupt-partial-cache"

    # 2) Valid download replaces stale cache atomically and stages train/ + test/.
    serve_truncated["flag"] = False
    calls.clear()
    stage_trrosetta_zenodo(tr_dir, timeout=30.0)
    assert [url for url, _ in calls] == [
        "https://zenodo.org/api/records/23315010",
        "https://zenodo.org/api/files/trrosetta.tar.gz",
    ]
    assert all(timeout == 30.0 for _, timeout in calls)
    assert list(dl_dir.glob("*.part*")) == []
    assert stale_dest.read_bytes() == archive_bytes
    assert (tr_dir / "train" / "fam1.a3m").is_file()
    assert (tr_dir / "test" / "test1.a3m").is_file()

    # 3) If train/test are missing but valid cached archive matches size+MD5, no re-download occurs.
    (tr_dir / "test" / "test1.a3m").unlink()
    (tr_dir / "test").rmdir()
    calls.clear()
    stage_trrosetta_zenodo(tr_dir, timeout=30.0)
    assert [url for url, _ in calls] == ["https://zenodo.org/api/records/23315010"]
    assert (tr_dir / "test" / "test1.a3m").is_file()

    # 4) When train/test are already staged, zero network requests are made.
    calls.clear()
    stage_trrosetta_zenodo(tr_dir, timeout=30.0)
    assert calls == []
