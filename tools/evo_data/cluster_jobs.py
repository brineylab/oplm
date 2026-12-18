"""Dry-run ``flyloft job submit`` command builders and wave helpers for OPLM.evo."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.util
import json
import os
import shlex
import shutil
import stat
import subprocess
import tarfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from tools.evo_data.msa_worker import parse_shard_spec

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

CLUSTER_NAME: str = "coreweave-barcelona"
DB_DIR: Path = Path("/mnt/data/colabfold_db")
MMSEQS_BIN: Path = Path("/mnt/data/colabfold_db/mmseqs_gpu/bin/mmseqs")
UNIREF_DIR: Path = Path("/mnt/data/datasets/plm-training-data/uniref")
UNIREF_TRAIN_DIR: Path = Path("/mnt/data/datasets/plm-training-data/uniref/train")
STRUCT_EVAL_DIR: Path = Path("/mnt/data/datasets/plm-training-data/structure-evals/2026-10-12")
DEFAULT_CORPUS_DIR: Path = Path("/mnt/data/briney/oplm-data/oplm-evo-data")
DEFAULT_TRROSETTA_DIR: Path = Path("/mnt/data/trrosetta")
TRROSETTA_ZENODO_RECORD: str = "23315010"
TRROSETTA_TRAINING_SET_URL: str = "https://files.ipd.uw.edu/pub/trRosetta/training_set.tar.gz"

MSA_PAIRFORMER_TOOL: str = "msa-pairformer@1.0.2"
DATASCIENCE_TOOL: str = "datascience@1.2.0"

_STAGING_GUARD_LINES: tuple[str, ...] = (
    "set -euo pipefail",
    '[ -d tools/evo_data ] || (mkdir -p tools && ln -s "$PWD/evo_data" tools/evo_data)',
    'export PYTHONPATH="$PWD:${PYTHONPATH:-}"',
    'FLYLOFT_OUT="${FLYLOFT_OUT:-$PWD}"',
)


def _flyloft_submit_cmd(
    *,
    name: str,
    gpus: int,
    time_limit: str,
    tool: str,
    remote_script: str,
    gpu_type: str | None = None,
    cpus: int | None = None,
    mem: str | None = None,
) -> list[str]:
    """Assemble a ``flyloft job submit`` argv list bundling ``tools/evo_data``."""
    cmd: list[str] = [
        "flyloft",
        "job",
        "submit",
        "--cluster",
        CLUSTER_NAME,
        "--name",
        name,
    ]
    if gpu_type is not None:
        cmd.extend(["--gpu-type", gpu_type])
    cmd.extend(["--gpus", str(gpus)])
    if cpus is not None:
        cmd.extend(["--cpus", str(cpus)])
    if mem is not None:
        cmd.extend(["--mem", mem])
    cmd.extend(
        [
            "--time",
            time_limit,
            "--tool",
            tool,
            "tools/evo_data",
            "--",
            remote_script,
        ]
    )
    return cmd


def _render_remote_script(body_lines: Sequence[str]) -> str:
    """Prepend the ``tools/evo_data`` staging guard to ``body_lines``."""
    return "\n".join([*_STAGING_GUARD_LINES, *body_lines])


def _validate_positive_int(value: int, name: str) -> None:
    """Reject booleans and integers smaller than 1."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")


def _validate_shard_ids(shard_ids: Sequence[int], *, require_ordered: bool) -> list[int]:
    """Validate non-negative integer shard IDs (and optionally strictly increasing order)."""
    validated: list[int] = []
    for sid in shard_ids:
        if isinstance(sid, bool) or not isinstance(sid, int) or sid < 0:
            raise ValueError(f"Shard IDs must be non-negative integers, got {sid!r}")
        if require_ordered and validated and sid <= validated[-1]:
            raise ValueError(
                f"shard_ids must be strictly ordered and unique, got {validated[-1]} before {sid}"
            )
        validated.append(sid)
    return validated


def _is_valid_cached_file(
    path: Path,
    *,
    expected_size: int | None = None,
    checksum: str | None = None,
) -> bool:
    """Return True if ``path`` exists, is non-empty, and matches ``expected_size``/``checksum``."""
    if not path.is_file():
        return False
    actual_size = path.stat().st_size
    if actual_size == 0:
        return False
    if expected_size is not None and actual_size != int(expected_size):
        return False
    if checksum is not None and ":" in checksum:
        alg, expected_digest = checksum.split(":", 1)
        alg_norm = alg.strip().lower()
        expected_norm = expected_digest.strip().lower()
        hasher = hashlib.new(alg_norm)
        with path.open("rb") as fh:
            while chunk := fh.read(1024 * 1024):
                hasher.update(chunk)
        if hasher.hexdigest().lower() != expected_norm:
            return False
    return True


def _has_staged_a3ms(directory: Path) -> bool:
    """Return True if ``directory`` exists and contains at least one ``.a3m`` or ``.a3m.gz``."""
    if not directory.is_dir():
        return False
    return any(directory.rglob("*.a3m")) or any(directory.rglob("*.a3m.gz"))


def _validate_tar_member(member: tarfile.TarInfo, dest_resolved: Path) -> None:
    """Reject symlinks, hardlinks, special files, and path-traversal tar members."""
    if member.issym() or member.islnk():
        raise ValueError(f"Unsafe tar link member: {member.name!r}")
    if not (member.isfile() or member.isdir()):
        raise ValueError(f"Unsafe tar member type: {member.name!r}")
    if member.name.startswith("/"):
        raise ValueError(f"Unsafe absolute tar member path: {member.name!r}")
    member_path = Path(member.name)
    if member_path.is_absolute() or ".." in member_path.parts:
        raise ValueError(f"Unsafe tar member path: {member.name!r}")
    target = (dest_resolved / member_path).resolve()
    if target != dest_resolved and dest_resolved not in target.parents:
        raise ValueError(f"Tar path traversal detected: {member.name!r}")


@contextlib.contextmanager
def _open_zstd_stream(archive_path: Path) -> Iterator[IO[bytes]]:
    """Yield a decompressed binary stream for a ``.tar.zst`` archive."""
    if importlib.util.find_spec("zstandard") is not None:
        zstandard = importlib.import_module("zstandard")
        dctx = zstandard.ZstdDecompressor()
        with archive_path.open("rb") as raw_fh, dctx.stream_reader(raw_fh) as reader:
            yield reader
        return

    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        raise RuntimeError(
            f"Cannot extract {archive_path.name}: neither 'zstandard' package nor "
            "'zstd' CLI binary is available"
        )

    proc = subprocess.Popen(
        [zstd_bin, "-dc", "-q", str(archive_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    assert proc.stderr is not None
    stream_broken = False
    try:
        yield proc.stdout
    except BaseException:
        stream_broken = True
        proc.kill()
        raise
    finally:
        proc.stdout.close()
        stderr_bytes = proc.stderr.read()
        proc.stderr.close()
        rc = proc.wait()
        if not stream_broken and rc != 0:
            stderr_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"zstd decompression failed for {archive_path} (exit={rc}): {stderr_msg}"
            )


def _extract_tar_zst(archive_path: Path, dest_dir: Path, dest_resolved: Path) -> None:
    """Validate all members of a ``.tar.zst`` archive before streaming extraction."""
    with _open_zstd_stream(archive_path) as stream, tarfile.open(fileobj=stream, mode="r|") as tf:
        for member in tf:
            _validate_tar_member(member, dest_resolved)

    with _open_zstd_stream(archive_path) as stream, tarfile.open(fileobj=stream, mode="r|") as tf:
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)


def _safe_extract_archive(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract a ``.tar*``, ``.tar.zst``, or ``.zip`` archive into ``dest_dir``."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    name = archive_path.name
    if name.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                _validate_tar_member(member, dest_resolved)
            try:
                tf.extractall(dest_dir, filter="data")
            except TypeError:
                tf.extractall(dest_dir)
    elif name.endswith((".tar.zst", ".tzst")):
        _extract_tar_zst(archive_path, dest_dir, dest_resolved)
    elif name.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zf:
            for member in zf.infolist():
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError(f"Unsafe zip symlink member: {member.filename!r}")
                member_path = Path(member.filename)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(f"Unsafe zip member path: {member.filename!r}")
                target = (dest_resolved / member_path).resolve()
                if target != dest_resolved and dest_resolved not in target.parents:
                    raise ValueError(f"Zip path traversal detected: {member.filename!r}")
            zf.extractall(dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.name!r}")


def _download_verified(
    url: str,
    dest: Path,
    *,
    timeout: float,
    expected_size: int | None = None,
    checksum: str | None = None,
) -> None:
    """Crash-safely download ``url`` to ``dest`` via a per-PID ``.part`` file."""
    if _is_valid_cached_file(dest, expected_size=expected_size, checksum=checksum):
        return

    part_path = dest.with_name(f"{dest.name}.part.{os.getpid()}")
    try:
        with (
            urllib.request.urlopen(url, timeout=timeout) as src,
            part_path.open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        if not _is_valid_cached_file(
            part_path,
            expected_size=expected_size,
            checksum=checksum,
        ):
            raise RuntimeError(
                f"Downloaded file {dest.name!r} failed size/checksum validation "
                f"(expected size={expected_size!r}, checksum={checksum!r})"
            )
        part_path.replace(dest)
    except BaseException:
        part_path.unlink(missing_ok=True)
        raise


def split_trrosetta_a3ms(
    raw_a3m_dir: Path,
    test_family_ids: set[str],
    out_dir: Path,
) -> dict[str, int]:
    """Split extracted TrRosetta ``.a3m``/``.a3m.gz`` files into ``train/`` and ``test/``.

    Args:
        raw_a3m_dir: Directory containing extracted raw TrRosetta ``.a3m`` / ``.a3m.gz`` files.
        test_family_ids: Non-empty set of family ID stems assigned to ``out_dir / 'test'``.
        out_dir: Output root directory where ``train/`` and ``test/`` subdirectories are populated.

    Returns:
        Counts dictionary ``{"train": n_train, "test": n_test, "total": n_total}``.
    """
    if not raw_a3m_dir.is_dir():
        raise FileNotFoundError(f"raw_a3m_dir not found: {raw_a3m_dir}")
    if not test_family_ids:
        raise ValueError("test_family_ids must be non-empty")

    a3m_paths = sorted(
        p
        for p in {*raw_a3m_dir.rglob("*.a3m"), *raw_a3m_dir.rglob("*.a3m.gz")}
        if p.is_file() and not p.name.startswith(".")
    )
    if not a3m_paths:
        raise FileNotFoundError(f"No .a3m or .a3m.gz files found in {raw_a3m_dir}")

    train_dir = out_dir / "train"
    test_dir = out_dir / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    train_count = 0
    test_count = 0
    seen_targets: set[Path] = set()

    for src in a3m_paths:
        family_id = src.name[:-7] if src.name.endswith(".a3m.gz") else src.stem
        is_test = family_id in test_family_ids
        dest_dir = test_dir if is_test else train_dir
        dest = dest_dir / src.name
        if dest in seen_targets:
            raise ValueError(f"Duplicate TrRosetta A3M filename during split: {dest}")
        seen_targets.add(dest)

        part = dest.with_name(f".{dest.name}.part.{os.getpid()}")
        try:
            shutil.copy2(src, part)
            part.replace(dest)
        except BaseException:
            part.unlink(missing_ok=True)
            raise

        if is_test:
            test_count += 1
        else:
            train_count += 1

    if test_count == 0:
        raise ValueError(f"None of test_family_ids matched A3Ms in {raw_a3m_dir}")
    if train_count == 0:
        raise ValueError(f"All A3Ms in {raw_a3m_dir} matched test_family_ids, leaving train/ empty")

    return {"train": train_count, "test": test_count, "total": train_count + test_count}


def stage_trrosetta_zenodo(
    trrosetta_dir: Path,
    *,
    record_id: str = TRROSETTA_ZENODO_RECORD,
    timeout: float = 60.0,
    exclude_prefixes: tuple[str, ...] = ("peint_checkpoints",),
    include_files: Sequence[str] | None = None,
    training_set_url: str | None = TRROSETTA_TRAINING_SET_URL,
    test_family_ids: set[str] | None = None,
) -> None:
    """Download and stage TrRosetta Zenodo ``train/`` and ``test/`` A3Ms crash-safely.

    Downloads selected record files into per-PID ``.part`` temporary files with explicit
    socket timeouts, verifies ``size`` and ``checksum`` (when provided by Zenodo) before
    atomically renaming into ``.zenodo_download/``, extracts archives safely (including
    ``.tar.zst``), and ensures both ``trrosetta_dir/train`` and ``trrosetta_dir/test``
    contain A3M files. By default skips ``peint_checkpoints*`` archives. When
    ``test_family_ids`` and ``training_set_url`` are supplied and A3Ms are not already
    present in the Zenodo archives, downloads ``training_set_url`` and splits via
    :func:`split_trrosetta_a3ms`.

    Args:
        trrosetta_dir: Target root directory for TrRosetta ``train/`` and ``test/``.
        record_id: Zenodo record identifier (default ``23315010``).
        timeout: Per-request socket timeout in seconds for ``urllib.request.urlopen``.
        exclude_prefixes: Zenodo filename prefixes to skip (default ``("peint_checkpoints",)``).
        include_files: Optional explicit allowlist of Zenodo filenames to download.
        training_set_url: Optional URL for raw TrRosetta A3M tarball
            (default :data:`TRROSETTA_TRAINING_SET_URL`), used if ``test_family_ids`` is given
            and Zenodo archives do not contain ``train/`` and ``test/`` A3Ms.
        test_family_ids: Optional set of test-split family IDs for splitting
            ``training_set_url`` via :func:`split_trrosetta_a3ms`.

    Raises:
        RuntimeError: If a downloaded file fails size/checksum validation or required
            ``train/`` / ``test/`` A3M trees are missing after extraction.
    """
    if timeout <= 0:
        raise ValueError(f"timeout must be > 0, got {timeout!r}")
    if test_family_ids is not None and not test_family_ids:
        raise ValueError("test_family_ids must be non-empty when provided")

    if _has_staged_a3ms(trrosetta_dir / "test") and _has_staged_a3ms(trrosetta_dir / "train"):
        return

    trrosetta_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = trrosetta_dir / ".zenodo_download"
    dl_dir.mkdir(parents=True, exist_ok=True)

    record_url = f"https://zenodo.org/api/records/{record_id}"
    with urllib.request.urlopen(record_url, timeout=timeout) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    include_set = set(include_files) if include_files is not None else None
    for entry in meta.get("files", []):
        key = str(entry["key"])
        if Path(key).name != key or key in {".", ".."}:
            raise ValueError(f"Unsafe Zenodo filename: {key!r}")
        if include_set is not None and key not in include_set:
            continue
        if any(key.startswith(prefix) for prefix in exclude_prefixes):
            continue

        url = str(entry["links"]["self"])
        raw_size = entry.get("size")
        expected_size = int(raw_size) if raw_size is not None else None
        raw_checksum = entry.get("checksum")
        checksum = str(raw_checksum) if raw_checksum is not None else None

        dest = dl_dir / key
        _download_verified(
            url,
            dest,
            timeout=timeout,
            expected_size=expected_size,
            checksum=checksum,
        )
        _safe_extract_archive(dest, trrosetta_dir)

    if not (trrosetta_dir / "test").is_dir() or not (trrosetta_dir / "train").is_dir():
        for sub in sorted(trrosetta_dir.iterdir()):
            if sub.is_dir() and (sub / "test").is_dir() and (sub / "train").is_dir():
                for part in ("train", "test"):
                    target = trrosetta_dir / part
                    if not target.exists():
                        shutil.move(str(sub / part), str(target))
                break

    if (
        not (_has_staged_a3ms(trrosetta_dir / "test") and _has_staged_a3ms(trrosetta_dir / "train"))
        and test_family_ids is not None
        and training_set_url is not None
    ):
        url_name = Path(urllib.parse.urlparse(training_set_url).path).name
        raw_name = url_name or "training_set.tar.gz"
        if Path(raw_name).name != raw_name or raw_name in {".", ".."}:
            raise ValueError(f"Unsafe training_set_url filename: {raw_name!r}")
        raw_dest = dl_dir / raw_name
        _download_verified(training_set_url, raw_dest, timeout=timeout)
        raw_extract_dir = trrosetta_dir / f".raw_training_set.{os.getpid()}"
        try:
            _safe_extract_archive(raw_dest, raw_extract_dir)
            split_trrosetta_a3ms(raw_extract_dir, test_family_ids, trrosetta_dir)
        finally:
            shutil.rmtree(raw_extract_dir, ignore_errors=True)

    if not _has_staged_a3ms(trrosetta_dir / "test"):
        raise RuntimeError(
            f"Missing TrRosetta test A3Ms under {trrosetta_dir / 'test'}. "
            f"Zenodo record {record_id!r} distributes PEINT artifacts rather than raw A3Ms; "
            f"download {TRROSETTA_TRAINING_SET_URL} and call split_trrosetta_a3ms(...) or "
            "pass test_family_ids to stage_trrosetta_zenodo()."
        )
    if not _has_staged_a3ms(trrosetta_dir / "train"):
        raise RuntimeError(
            f"Missing TrRosetta train A3Ms under {trrosetta_dir / 'train'}. "
            f"Download {TRROSETTA_TRAINING_SET_URL} and call split_trrosetta_a3ms(...) or "
            "pass test_family_ids to stage_trrosetta_zenodo()."
        )


def build_step0_cmd(
    corpus_dir: Path,
    trrosetta_dir: Path,
    *,
    threads: int = 32,
) -> list[str]:
    """Build the Step 0a/0b holdout-freeze & manifest-prep ``flyloft`` command.

    Args:
        corpus_dir: Root OPLM.evo corpus directory on shared cluster storage.
        trrosetta_dir: Directory where Zenodo ``10.5281/zenodo.23315010`` TrRosetta
            ``train/`` and ``test/`` A3M trees are staged.
        threads: Number of CPU threads allocated to Step 0 MMseqs2 screening.

    Returns:
        Argument list suitable for ``flyloft job submit``.
    """
    _validate_positive_int(threads, "threads")

    q_corpus = shlex.quote(str(corpus_dir))
    q_tr_dir = shlex.quote(str(trrosetta_dir))
    q_tr_test = shlex.quote(str(trrosetta_dir / "test"))
    q_tr_train = shlex.quote(str(trrosetta_dir / "train"))
    q_struct_eval = shlex.quote(str(STRUCT_EVAL_DIR))
    q_uniref_eval = shlex.quote(str(UNIREF_DIR))
    q_uniref_train = shlex.quote(str(UNIREF_TRAIN_DIR))
    q_mmseqs = shlex.quote(str(MMSEQS_BIN))
    q_summary = shlex.quote(str(corpus_dir / "holdouts" / "holdout_summary.json"))
    q_record = shlex.quote(TRROSETTA_ZENODO_RECORD)

    body_lines = [
        f"mkdir -p {q_corpus} {q_tr_dir}",
        f"_write_probe={q_corpus}/.write_check_$$",
        'touch "$_write_probe" && rm -f "$_write_probe"',
        (
            f"if [ ! -d {q_tr_test} ] || [ ! -d {q_tr_train} ] || "
            f"[ -z \"$(find {q_tr_test} -maxdepth 3 \\( -name '*.a3m' -o -name '*.a3m.gz' \\) "
            '-print -quit)" ] || '
            f"[ -z \"$(find {q_tr_train} -maxdepth 3 \\( -name '*.a3m' -o -name '*.a3m.gz' \\) "
            '-print -quit)" ]; then'
        ),
        (
            f"  TRROSETTA_DIR={q_tr_dir} ZENODO_RECORD={q_record} python3 -c "
            '"import os; from pathlib import Path; '
            "from tools.evo_data.cluster_jobs import stage_trrosetta_zenodo; "
            "stage_trrosetta_zenodo(Path(os.environ['TRROSETTA_DIR']), "
            "record_id=os.environ['ZENODO_RECORD'])\""
        ),
        "fi",
        " ".join(
            [
                "python3 -m tools.evo_data.holdouts",
                "--mode freeze-and-manifest",
                f"--trrosetta-test-dir {q_tr_test}",
                f"--struct-eval-dir {q_struct_eval}",
                f"--uniref-eval-dir {q_uniref_eval}",
                f"--uniref-train-dir {q_uniref_train}",
                f"--out-dir {q_corpus}",
                f"--mmseqs-bin {q_mmseqs}",
                f"--threads {threads}",
            ]
        ),
        'mkdir -p "$FLYLOFT_OUT"',
        f'cp {q_summary} "$FLYLOFT_OUT/holdout_summary.json"',
    ]

    return _flyloft_submit_cmd(
        name="evo-step0-holdouts",
        gpu_type="b200",
        gpus=2,
        cpus=threads,
        time_limit="04:00:00",
        tool=MSA_PAIRFORMER_TOOL,
        remote_script=_render_remote_script(body_lines),
    )


def build_trrosetta_pairs_cmd(
    corpus_dir: Path,
    trrosetta_dir: Path,
    *,
    workers: int = 32,
) -> list[str]:
    """Build the Day-1 CPU ``pairs/trrosetta/`` extraction and verification command.

    Includes installing ``parasail`` if missing and running a live ``parasail`` vs.
    ``biopython`` parity check via ``tools.evo_data.alignment.align_pair`` prior to
    pair extraction and §9 Layer 2 verification.

    Args:
        corpus_dir: Root OPLM.evo corpus directory on shared cluster storage.
        trrosetta_dir: Directory containing staged TrRosetta ``train/`` A3Ms.
        workers: Number of CPU workers for alignment and extraction.

    Returns:
        Argument list suitable for ``flyloft job submit``.
    """
    _validate_positive_int(workers, "workers")

    q_tr_train = shlex.quote(str(trrosetta_dir / "train"))
    q_holdout_dir = shlex.quote(str(corpus_dir / "holdouts"))
    q_out_dir = shlex.quote(str(corpus_dir / "pairs" / "trrosetta"))
    q_mmseqs = shlex.quote(str(MMSEQS_BIN))

    body_lines = [
        'python3 -c "import parasail" 2>/dev/null || '
        "python3 -m pip install --no-cache-dir parasail",
        "python3 - <<'PY'",
        "from tools.evo_data.alignment import align_pair",
        "from tools.evo_data.schemas import flip_cigar",
        "pairs = [",
        '    ("ACDEFGHIKLMNPQRSTVWY" * 3, "ACDEFGHIKLMNPQRSTVWY" * 3),',
        "    (",
        '        "ACDEFGHIKLMNPQRSTVWY" * 3,',
        '        "ACDEFGHIKLVNPQRTTVWYACDEFGHIKLMNPQRSTVWYACDEGHIKLMNPQRSTVWY",',
        "    ),",
        "    (",
        '        "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH",',
        '        "MVLSEGEWQLVLHVWAKVEADVAGHGQDILIRLFKSHPETLEKFDRFKHLK",',
        "    ),",
        "]",
        "for seq_a, seq_b in pairs:",
        '    res_p = align_pair(seq_a, seq_b, backend="parasail")',
        '    res_b = align_pair(seq_a, seq_b, backend="biopython")',
        '    assert res_p.score == res_b.score, f"Score mismatch: {res_p.score} != {res_b.score}"',
        '    assert res_p.stats == res_b.stats, f"Stats mismatch: {res_p.stats} != {res_b.stats}"',
        "    assert (",
        '        align_pair(seq_b, seq_a, backend="parasail").cigar == flip_cigar(res_p.cigar)',
        "    )",
        "PY",
        " ".join(
            [
                "python3 -m tools.evo_data.pair_extractor",
                "--source trrosetta",
                f"--input-dir {q_tr_train}",
                "--input-format a3m-dir",
                f"--holdout-dir {q_holdout_dir}",
                f"--out-dir {q_out_dir}",
                f"--workers {workers}",
                f"--mmseqs-bin {q_mmseqs}",
                "--align-backend parasail",
            ]
        ),
        'mkdir -p "$FLYLOFT_OUT"',
        " ".join(
            [
                "python3 -m tools.evo_data.verify",
                "--layer 2",
                f"--data-dir {q_out_dir}",
                "--source trrosetta",
                '--summary-out "$FLYLOFT_OUT/trrosetta_verify.json"',
            ]
        ),
    ]

    return _flyloft_submit_cmd(
        name="evo-pairs-trrosetta",
        gpus=0,
        cpus=workers,
        mem="128G",
        time_limit="04:00:00",
        tool=DATASCIENCE_TOOL,
        remote_script=_render_remote_script(body_lines),
    )


def build_gate1_cmd(corpus_dir: Path, *, include_envdb: bool) -> list[str]:
    """Build the Gate 1 10k-cluster MSA + Layer 2 probe ``flyloft`` command.

    Args:
        corpus_dir: Root OPLM.evo corpus directory on shared cluster storage.
        include_envdb: Whether to run the ``uniref30 + envdb`` arm (``full``)
            instead of ``uniref30``-only (``u30``).

    Returns:
        Argument list suitable for ``flyloft job submit``.
    """
    tag = "full" if include_envdb else "u30"
    gate1_dir = corpus_dir / ".work" / "gate1"
    manifest_dir = corpus_dir / ".work" / "manifest"
    manifest_10k = gate1_dir / "manifest_10k.parquet"
    msa_dir = gate1_dir / f"msa_{tag}"
    msa_pq = msa_dir / "shard-00000.parquet"
    pairs_dir = gate1_dir / f"pairs_{tag}"
    timing_name = f"timing_{tag}.json"
    timing_json = gate1_dir / timing_name

    q_gate1_dir = shlex.quote(str(gate1_dir))
    q_manifest_dir = shlex.quote(str(manifest_dir))
    q_manifest_10k = shlex.quote(str(manifest_10k))
    q_tmp_manifest_prefix = shlex.quote(str(gate1_dir / f".manifest_10k.{tag}"))
    q_uniref_train = shlex.quote(str(UNIREF_TRAIN_DIR))
    q_msa_dir = shlex.quote(str(msa_dir))
    q_msa_pq = shlex.quote(str(msa_pq))
    q_db_dir = shlex.quote(str(DB_DIR))
    q_mmseqs = shlex.quote(str(MMSEQS_BIN))
    q_timing_json = shlex.quote(str(timing_json))
    q_timing_name = shlex.quote(timing_name)
    q_holdout_dir = shlex.quote(str(corpus_dir / "holdouts"))
    q_pairs_dir = shlex.quote(str(pairs_dir))
    q_tag = shlex.quote(tag)
    q_envdb_flag = shlex.quote("1" if include_envdb else "0")

    msa_args = [
        "python3 -m tools.evo_data.msa_worker",
        f"--single-manifest-parquet {q_manifest_10k}",
        f"--out-parquet {q_msa_pq}",
        f"--db-dir {q_db_dir}",
        f"--mmseqs-bin {q_mmseqs}",
        "--num-gpus 8",
    ]
    if include_envdb:
        msa_args.append("--include-envdb")

    body_lines = [
        f"mkdir -p {q_gate1_dir} {q_msa_dir}",
        f"if [ ! -s {q_manifest_10k} ]; then",
        "  _host=$(hostname -s 2>/dev/null || echo host)",
        f'  _tmp_manifest={q_tmp_manifest_prefix}."$$.${{_host}}.tmp.parquet"',
        "  trap 'rm -f \"$_tmp_manifest\"' EXIT",
        "  "
        + " ".join(
            [
                "python3 -m tools.evo_data.gate1_probe",
                "--mode sample",
                f"--manifest-dir {q_manifest_dir}",
                '--out-shard "$_tmp_manifest"',
                "--n-queries 10000",
                "--seed 42",
                f"--uniref-train-dir {q_uniref_train}",
            ]
        ),
        (
            f'  ln "$_tmp_manifest" {q_manifest_10k} 2>/dev/null || '
            f'mv -n "$_tmp_manifest" {q_manifest_10k} 2>/dev/null || true'
        ),
        '  rm -f "$_tmp_manifest"',
        "  trap - EXIT",
        "fi",
        "GATE1_T0=$(python3 -c \"import time; print(f'{time.monotonic():.6f}')\")",
        " ".join(msa_args),
        "GATE1_T1=$(python3 -c \"import time; print(f'{time.monotonic():.6f}')\")",
        (
            f'GATE1_T0="$GATE1_T0" GATE1_T1="$GATE1_T1" GATE1_ARM={q_tag} '
            f"GATE1_ENVDB={q_envdb_flag} GATE1_OUT_PQ={q_msa_pq} "
            f"GATE1_TIMING_JSON={q_timing_json} python3 - <<'PY'"
        ),
        "import json, os",
        "from pathlib import Path",
        't0 = float(os.environ["GATE1_T0"])',
        't1 = float(os.environ["GATE1_T1"])',
        "payload = {",
        '    "arm": os.environ["GATE1_ARM"],',
        '    "include_envdb": os.environ["GATE1_ENVDB"] == "1",',
        '    "num_gpus": 8,',
        '    "wall_seconds": round(max(0.0, t1 - t0), 3),',
        '    "out_parquet": os.environ["GATE1_OUT_PQ"],',
        "}",
        'Path(os.environ["GATE1_TIMING_JSON"]).write_text(',
        '    json.dumps(payload, indent=2) + "\\n", encoding="utf-8"',
        ")",
        "PY",
        'mkdir -p "$FLYLOFT_OUT"',
        f'cp {q_timing_json} "$FLYLOFT_OUT"/{q_timing_name}',
        'python3 -c "import parasail" 2>/dev/null || '
        "python3 -m pip install --no-cache-dir parasail",
        " ".join(
            [
                "python3 -m tools.evo_data.pair_extractor",
                "--source uniref50_pilot",
                f"--input-dir {q_msa_dir}",
                "--input-format parquet",
                f"--holdout-dir {q_holdout_dir}",
                f"--out-dir {q_pairs_dir}",
                "--workers 32",
                f"--mmseqs-bin {q_mmseqs}",
                "--align-backend parasail",
            ]
        ),
    ]

    return _flyloft_submit_cmd(
        name=f"evo-gate1-{tag}",
        gpu_type="b200",
        gpus=8,
        time_limit="03:00:00",
        tool=MSA_PAIRFORMER_TOOL,
        remote_script=_render_remote_script(body_lines),
    )


def build_msa_wave_cmds(
    corpus_dir: Path,
    shard_ids: Sequence[int],
    *,
    shards_per_job: int = 4,
    include_envdb: bool = False,
) -> list[dict[str, Any]]:
    """Chunk ordered manifest shard IDs into preemption-safe 8x B200 MSA jobs.

    Args:
        corpus_dir: Root OPLM.evo corpus directory on shared cluster storage.
        shard_ids: Strictly ordered, unique, non-negative manifest shard IDs.
        shards_per_job: Number of shards assigned to each 8x B200 job.
        include_envdb: Whether to enable ``--include-envdb`` (sets 12h wall time
            instead of 6h for ``uniref30``-only).

    Returns:
        List of job specification dicts with keys ``"name"``, ``"shards"``,
        ``"cmd"``, and ``"include_envdb"``.
    """
    _validate_positive_int(shards_per_job, "shards_per_job")
    ordered_shards = _validate_shard_ids(shard_ids, require_ordered=True)
    if not ordered_shards:
        return []

    tag = "full" if include_envdb else "u30"
    time_limit = "12:00:00" if include_envdb else "06:00:00"
    manifest_dir = corpus_dir / ".work" / "manifest"
    msa_dir = corpus_dir / "msa"

    q_manifest_dir = shlex.quote(str(manifest_dir))
    q_msa_dir = shlex.quote(str(msa_dir))
    q_db_dir = shlex.quote(str(DB_DIR))
    q_mmseqs = shlex.quote(str(MMSEQS_BIN))

    jobs: list[dict[str, Any]] = []
    for offset in range(0, len(ordered_shards), shards_per_job):
        chunk = ordered_shards[offset : offset + shards_per_job]
        name = f"evo-msa-{tag}-{chunk[0]:05d}-{chunk[-1]:05d}"
        shard_spec = ",".join(str(s) for s in chunk)

        msa_args = [
            "python3 -m tools.evo_data.msa_worker",
            f"--manifest-dir {q_manifest_dir}",
            f"--out-dir {q_msa_dir}",
            f"--shards {shlex.quote(shard_spec)}",
            f"--db-dir {q_db_dir}",
            f"--mmseqs-bin {q_mmseqs}",
            "--num-gpus 8",
        ]
        if include_envdb:
            msa_args.append("--include-envdb")

        body_lines = [
            f"mkdir -p {q_msa_dir}",
            " ".join(msa_args),
        ]
        cmd = _flyloft_submit_cmd(
            name=name,
            gpu_type="b200",
            gpus=8,
            time_limit=time_limit,
            tool=MSA_PAIRFORMER_TOOL,
            remote_script=_render_remote_script(body_lines),
        )
        jobs.append(
            {
                "name": name,
                "shards": chunk,
                "cmd": cmd,
                "include_envdb": include_envdb,
            }
        )
    return jobs


def find_missing_shards(msa_dir: Path, expected_shards: Sequence[int]) -> list[int]:
    """Return expected shard IDs whose ``shard-{i:05d}.parquet`` is absent or 0 bytes.

    Args:
        msa_dir: Layer 1 output directory containing ``shard-*.parquet`` files.
        expected_shards: Sequence of expected non-negative shard IDs.

    Returns:
        List of missing or empty shard IDs in the order given by ``expected_shards``.
    """
    checked = _validate_shard_ids(expected_shards, require_ordered=False)
    missing: list[int] = []
    for sid in checked:
        shard_path = msa_dir / f"shard-{sid:05d}.parquet"
        if not shard_path.is_file() or shard_path.stat().st_size == 0:
            missing.append(sid)
    return missing


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dry-run flyloft job submit command builder for OPLM.evo."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_step0 = sub.add_parser("step0", help="Render Step 0a/0b holdouts & manifest command.")
    p_step0.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    p_step0.add_argument("--trrosetta-dir", type=Path, default=DEFAULT_TRROSETTA_DIR)
    p_step0.add_argument("--threads", type=int, default=32)
    p_step0.add_argument("--format", choices=("shell", "json"), default="shell")

    p_tr = sub.add_parser("trrosetta-pairs", help="Render Day-1 pairs/trrosetta/ command.")
    p_tr.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    p_tr.add_argument("--trrosetta-dir", type=Path, default=DEFAULT_TRROSETTA_DIR)
    p_tr.add_argument("--workers", type=int, default=32)
    p_tr.add_argument("--format", choices=("shell", "json"), default="shell")

    p_g1 = sub.add_parser("gate1", help="Render Gate 1 10k-cluster probe command.")
    p_g1.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    p_g1.add_argument("--include-envdb", action="store_true")
    p_g1.add_argument("--format", choices=("shell", "json"), default="shell")

    p_wave = sub.add_parser("msa-wave", help="Render Layer 1 8x B200 wave commands.")
    p_wave.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    p_wave.add_argument("--shards", type=str, default="0-353")
    p_wave.add_argument("--shards-per-job", type=int, default=4)
    p_wave.add_argument("--include-envdb", action="store_true")
    p_wave.add_argument("--resume-from-existing", action="store_true")
    p_wave.add_argument("--format", choices=("shell", "json"), default="shell")

    p_miss = sub.add_parser("missing-shards", help="List missing or 0-byte Layer 1 shards.")
    p_miss.add_argument("--msa-dir", type=Path, default=DEFAULT_CORPUS_DIR / "msa")
    p_miss.add_argument("--shards", type=str, default="0-353")
    p_miss.add_argument("--format", choices=("shell", "json"), default="shell")

    return parser


def _print_single_cmd(cmd: list[str], fmt: str) -> None:
    if fmt == "json":
        print(json.dumps({"cmd": cmd, "shell": shlex.join(cmd)}, indent=2))
    else:
        print(shlex.join(cmd))


def main(argv: list[str] | None = None) -> None:
    """Dry-run CLI entrypoint printing ``flyloft job submit`` commands without executing."""
    args = _build_arg_parser().parse_args(argv)

    if args.subcommand == "step0":
        cmd = build_step0_cmd(args.corpus_dir, args.trrosetta_dir, threads=args.threads)
        _print_single_cmd(cmd, args.format)
    elif args.subcommand == "trrosetta-pairs":
        cmd = build_trrosetta_pairs_cmd(args.corpus_dir, args.trrosetta_dir, workers=args.workers)
        _print_single_cmd(cmd, args.format)
    elif args.subcommand == "gate1":
        cmd = build_gate1_cmd(args.corpus_dir, include_envdb=args.include_envdb)
        _print_single_cmd(cmd, args.format)
    elif args.subcommand == "msa-wave":
        shard_ids = parse_shard_spec(args.shards)
        if args.resume_from_existing:
            shard_ids = find_missing_shards(args.corpus_dir / "msa", shard_ids)
        jobs = build_msa_wave_cmds(
            args.corpus_dir,
            shard_ids,
            shards_per_job=args.shards_per_job,
            include_envdb=args.include_envdb,
        )
        if args.format == "json":
            payload = [{**job, "shell": shlex.join(job["cmd"])} for job in jobs]
            print(json.dumps(payload, indent=2))
        else:
            for job in jobs:
                print(f"# {job['name']} (shards={job['shards']})")
                print(shlex.join(job["cmd"]))
    elif args.subcommand == "missing-shards":
        expected = parse_shard_spec(args.shards)
        missing = find_missing_shards(args.msa_dir, expected)
        if args.format == "json":
            print(json.dumps({"missing_shards": missing}, indent=2))
        else:
            print(",".join(str(s) for s in missing))


if __name__ == "__main__":
    main()
