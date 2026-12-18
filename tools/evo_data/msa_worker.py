"""Step 1 OPLM.evo Layer 1 worker: 8x B200 GPU MMseqs2 full-A3M Parquet extractor.

Processes upfront globally shuffled ``MANIFEST_SCHEMA`` Parquet files (either
shard directories via ``--manifest-dir`` / ``--out-dir`` / ``--shards`` or a
single manifest file via ``--single-manifest-parquet`` / ``--out-parquet`` for
Gate 1 probes) and writes ``MSA_SCHEMA`` zstd Parquet shards in exact manifest
row order.

Key differences from ``extract_distill_uniref50_worker.py``:
- Removes ``MSAPairformer`` and ``hhfilter`` completely.
- Preserves all lowercase A3M insertion characters and near-clones up to
  ``--max-seq-id 0.99`` with ``--diff 512``.
- Exports top qualifying ``uniref30_2302`` hit (``fident >= 0.30``,
  ``qcov >= 0.50``, ``evalue <= 1e-3``) as ``c30_cluster_id`` via
  ``mmseqs convertalis``.
- Supports ``--include-envdb`` to run a 1-iteration profile search against
  ``colabfold_envdb_202108_db`` using the iteration-2 UniRef30 profile,
  filtering fragments with match-column coverage ``< 0.50`` and tagging
  surviving headers with ``envdb:``.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import ctypes
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tools.evo_data.schemas import (
    MSA_SCHEMA,
    MSA_TMP_SCHEMA,
    parse_a3m_text,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

UNIREF30_DB_NAME: str = "uniref30_2302_db"
ENVDB_DB_NAME: str = "colabfold_envdb_202108_db"

SHM_MIN_FREE_GB_UNIREF30: float = 350.0
CGROUP_MIN_GB_UNIREF30: float = 450.0
SHM_MIN_FREE_GB_FULL: float = 650.0
CGROUP_MIN_GB_FULL: float = 900.0

_ALPHABET: str = "ARNDCEQGHILKMFPSTWYV"
_AA_TO_INDEX: dict[str, int] = {aa: idx for idx, aa in enumerate(_ALPHABET)}
_SHARD_FILE_RE = re.compile(r"^shard-(\d+)\.parquet$")
_PR_SET_PDEATHSIG: int = 1

_MMSEQS_DB_SUFFIXES: tuple[str, ...] = (
    "",
    ".dbtype",
    ".index",
    ".GPU_READY",
    ".lookup",
    ".source",
    "_h",
    "_h.dbtype",
    "_h.index",
    ".idx",
    ".idx.dbtype",
    ".idx.index",
)


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] {msg}", flush=True)


def _extract_match_columns(a3m_seq: str) -> str:
    """Keep uppercase match-column residues and ``-`` gaps, stripping insertions/pads."""
    return "".join(ch for ch in a3m_seq if ch == "-" or ("A" <= ch <= "Z"))


def _build_expand_and_msa_steps(
    mmseqs_bin: Path,
    qdb: Path,
    prof_res: Path,
    exp_target: Path,
    res_db: Path,
    work_dir: Path,
    out_a3m: Path,
    *,
    prefix: str,
    threads: int,
    db_load_mode: int,
    max_seq_id: float,
    diff: int,
) -> list[tuple[str, list[str]]]:
    """Build shared ``expandaln -> align -> filterresult -> result2msa`` MMseqs2 steps."""
    res_exp = work_dir / f"{prefix}_exp"
    res_realign = work_dir / f"{prefix}_exp_realign"
    res_filter = work_dir / f"{prefix}_exp_realign_filter"
    return [
        (
            "expandaln",
            [
                str(mmseqs_bin),
                "expandaln",
                str(qdb),
                str(exp_target),
                str(res_db),
                str(exp_target),
                str(res_exp),
                "--db-load-mode",
                str(db_load_mode),
                "--threads",
                str(threads),
                "--expansion-mode",
                "0",
                "-e",
                "inf",
                "--expand-filter-clusters",
                "1",
                "--max-seq-id",
                str(max_seq_id),
            ],
        ),
        (
            "align",
            [
                str(mmseqs_bin),
                "align",
                str(prof_res),
                str(exp_target),
                str(res_exp),
                str(res_realign),
                "--db-load-mode",
                str(db_load_mode),
                "-e",
                "10",
                "--max-accept",
                "4000",
                "--threads",
                str(threads),
                "--alt-ali",
                "0",
                "-a",
            ],
        ),
        (
            "filterresult",
            [
                str(mmseqs_bin),
                "filterresult",
                str(qdb),
                str(exp_target),
                str(res_realign),
                str(res_filter),
                "--db-load-mode",
                str(db_load_mode),
                "--qid",
                "0",
                "--qsc",
                "0.8",
                "--diff",
                "0",
                "--threads",
                str(threads),
                "--max-seq-id",
                "1.0",
                "--filter-min-enable",
                "100",
            ],
        ),
        (
            "result2msa",
            [
                str(mmseqs_bin),
                "result2msa",
                str(qdb),
                str(exp_target),
                str(res_filter),
                str(out_a3m),
                "--msa-format-mode",
                "6",
                "--db-load-mode",
                str(db_load_mode),
                "--threads",
                str(threads),
                "--filter-msa",
                "1",
                "--filter-min-enable",
                str(diff),
                "--diff",
                str(diff),
                "--qid",
                "0.0,0.2,0.4,0.6,0.8,1.0",
                "--qsc",
                "0",
                "--max-seq-id",
                str(max_seq_id),
            ],
        ),
    ]


def build_uniref30_commands(
    mmseqs_bin: Path,
    fasta_path: Path,
    target_dir: Path,
    work_dir: Path,
    *,
    threads: int,
    db_load_mode: int,
    max_seqs: int = 2000,
    max_seq_id: float = 0.99,
    diff: int = 512,
) -> list[tuple[str, list[str]]]:
    """Build the 2-iteration GPU MMseqs2 command pipeline against ``uniref30_2302_db``.

    Args:
        mmseqs_bin: Path to the MMseqs2 binary.
        fasta_path: Input batch query FASTA file.
        target_dir: Directory holding ``uniref30_2302_db*`` files.
        work_dir: Scratch directory for query DBs and intermediate results.
        threads: CPU thread budget per step.
        db_load_mode: MMseqs2 ``--db-load-mode`` (``2`` for ``/dev/shm`` mmap, ``0`` fallback).
        max_seqs: Maximum hits retained by prefilter/search.
        max_seq_id: Maximum pairwise identity retained by ``expandaln`` and ``result2msa``.
        diff: Diversity target passed to ``--filter-min-enable`` and ``--diff``.

    Returns:
        Ordered list of ``(step_name, argv)`` tuples including ``convertalis_c30``.
    """
    target_base = target_dir / UNIREF30_DB_NAME
    exp_target = target_dir / f"{UNIREF30_DB_NAME}.idx"
    qdb = work_dir / "qdb"
    res = work_dir / "res"
    prof_res = work_dir / "prof_res"

    cmds: list[tuple[str, list[str]]] = [
        (
            "createdb",
            [
                str(mmseqs_bin),
                "createdb",
                str(fasta_path),
                str(qdb),
                "--threads",
                str(threads),
            ],
        ),
        (
            "search",
            [
                str(mmseqs_bin),
                "search",
                str(qdb),
                str(target_base),
                str(res),
                str(work_dir / "tmp"),
                "--num-iterations",
                "2",
                "--db-load-mode",
                str(db_load_mode),
                "-a",
                "-e",
                "0.1",
                "--max-seqs",
                str(max_seqs),
                "--gpu",
                "1",
                "--gpu-server",
                "1",
                "--prefilter-mode",
                "1",
                "--threads",
                str(threads),
            ],
        ),
        (
            "result2profile",
            [
                str(mmseqs_bin),
                "result2profile",
                str(qdb),
                str(target_base),
                str(res),
                str(prof_res),
                "--db-load-mode",
                str(db_load_mode),
                "--threads",
                str(threads),
            ],
        ),
        (
            "lndb",
            [
                str(mmseqs_bin),
                "lndb",
                f"{qdb}_h",
                str(work_dir / "prof_res_h"),
            ],
        ),
    ]
    cmds.extend(
        _build_expand_and_msa_steps(
            mmseqs_bin,
            qdb,
            prof_res,
            exp_target,
            res,
            work_dir,
            work_dir / "out.a3m",
            prefix="res",
            threads=threads,
            db_load_mode=db_load_mode,
            max_seq_id=max_seq_id,
            diff=diff,
        )
    )
    cmds.append(
        (
            "convertalis_c30",
            [
                str(mmseqs_bin),
                "convertalis",
                str(qdb),
                str(target_base),
                str(res),
                str(work_dir / "c30_hits.tsv"),
                "--format-output",
                "query,target,fident,qcov,evalue",
                "--db-load-mode",
                str(db_load_mode),
                "--threads",
                str(threads),
            ],
        )
    )
    return cmds


def build_envdb_commands(
    mmseqs_bin: Path,
    qdb: Path,
    prof_res: Path,
    target_dir: Path,
    work_dir: Path,
    *,
    threads: int,
    db_load_mode: int,
    max_seqs: int = 2000,
    max_seq_id: float = 0.99,
    diff: int = 512,
) -> list[tuple[str, list[str]]]:
    """Build the 1-iteration profile-to-``colabfold_envdb_202108_db`` MMseqs2 command pipeline.

    Args:
        mmseqs_bin: Path to the MMseqs2 binary.
        qdb: Existing query sequence database from the UniRef30 stage.
        prof_res: Existing iteration-2 profile database from the UniRef30 stage.
        target_dir: Directory holding ``colabfold_envdb_202108_db*`` files.
        work_dir: Scratch directory for EnvDB intermediate outputs and ``envdb.a3m``.
        threads: CPU thread budget per step.
        db_load_mode: MMseqs2 ``--db-load-mode`` (``2`` for ``/dev/shm`` mmap, ``0`` fallback).
        max_seqs: Maximum hits retained by search.
        max_seq_id: Maximum pairwise identity retained by ``expandaln`` and ``result2msa``.
        diff: Diversity target passed to ``--filter-min-enable`` and ``--diff``.

    Returns:
        Ordered list of ``(step_name, argv)`` tuples ending with ``envdb.a3m``.
    """
    target_base = target_dir / ENVDB_DB_NAME
    exp_target = target_dir / f"{ENVDB_DB_NAME}.idx"
    res_envdb = work_dir / "res_envdb"

    cmds: list[tuple[str, list[str]]] = [
        (
            "search",
            [
                str(mmseqs_bin),
                "search",
                str(prof_res),
                str(target_base),
                str(res_envdb),
                str(work_dir / "tmp_envdb"),
                "--num-iterations",
                "1",
                "--db-load-mode",
                str(db_load_mode),
                "-a",
                "-e",
                "0.1",
                "--max-seqs",
                str(max_seqs),
                "--gpu",
                "1",
                "--gpu-server",
                "1",
                "--prefilter-mode",
                "1",
                "--threads",
                str(threads),
            ],
        )
    ]
    cmds.extend(
        _build_expand_and_msa_steps(
            mmseqs_bin,
            qdb,
            prof_res,
            exp_target,
            res_envdb,
            work_dir,
            work_dir / "envdb.a3m",
            prefix="res_envdb",
            threads=threads,
            db_load_mode=db_load_mode,
            max_seq_id=max_seq_id,
            diff=diff,
        )
    )
    return cmds


def parse_top_c30_hits(
    hits_tsv: Path,
    *,
    min_fident: float = 0.30,
    min_qcov: float = 0.50,
    max_evalue: float = 1e-3,
) -> dict[str, str]:
    """Select the best qualifying UniRef30 cluster target per query from ``convertalis`` TSV.

    Filters hits by ``fident >= min_fident``, ``qcov >= min_qcov``, and
    ``evalue <= max_evalue``, breaking ties by lowest ``evalue``, then highest
    ``fident``, then first seen.

    Args:
        hits_tsv: Tab-separated ``query, target, fident, qcov, evalue`` file.
        min_fident: Minimum fractional sequence identity.
        min_qcov: Minimum query coverage fraction.
        max_evalue: Maximum E-value threshold.

    Returns:
        Mapping ``{query_id: best_target_id}``.
    """
    if not hits_tsv.is_file():
        return {}

    best: dict[str, tuple[float, float, int, str]] = {}
    with hits_tsv.open("r", encoding="utf-8", errors="replace") as fh:
        for order_idx, raw_line in enumerate(fh):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t")
            if len(parts) < 5:
                continue
            query, target = parts[0], parts[1]
            if not query or not target:
                continue
            try:
                fident = float(parts[2])
                qcov = float(parts[3])
                evalue = float(parts[4])
            except ValueError:
                continue
            if not (math.isfinite(fident) and math.isfinite(qcov) and math.isfinite(evalue)):
                continue
            if fident < min_fident or qcov < min_qcov or evalue > max_evalue:
                continue

            candidate = (evalue, -fident, order_idx, target)
            prev = best.get(query)
            if prev is None or candidate < prev:
                best[query] = candidate

    return {query: item[3] for query, item in best.items()}


def filter_envdb_hits(
    entries: Sequence[tuple[str, str]],
    query_len: int,
    *,
    min_cov: float = 0.50,
) -> list[tuple[str, str]]:
    """Drop short EnvDB fragments and tag surviving headers with ``envdb:``.

    Aligned match-column coverage counts uppercase ASCII letters ``A-Z`` divided
    by ``query_len`` (lowercase insertions, ``-``, ``.``, and ``*`` do not count).
    Lowercase insertions are preserved intact in surviving sequences.

    Args:
        entries: Raw ``(header, a3m_seq)`` EnvDB hit entries.
        query_len: Length of the canonical query sequence.
        min_cov: Minimum aligned query coverage fraction.

    Returns:
        Filtered ``(tagged_header, a3m_seq)`` list.
    """
    if query_len <= 0:
        raise ValueError(f"query_len must be > 0, got {query_len}")
    if not (0.0 <= min_cov <= 1.0):
        raise ValueError(f"min_cov must be in [0, 1], got {min_cov}")

    kept: list[tuple[str, str]] = []
    for header, a3m_seq in entries:
        seq_clean = "".join(a3m_seq.split())
        aligned_cols = sum(1 for ch in seq_clean if "A" <= ch <= "Z")
        if aligned_cols / query_len < min_cov:
            continue
        clean_hdr = header.replace("\n", " ").replace("\r", " ").strip()
        tagged_hdr = clean_hdr if clean_hdr.startswith("envdb:") else f"envdb:{clean_hdr}"
        kept.append((tagged_hdr, seq_clean))
    return kept


def compute_neff_from_a3m(
    query_seq: str,
    entries: Sequence[tuple[str, str]],
    *,
    identity_threshold: float = 0.80,
    max_seqs: int = 512,
) -> float:
    """Compute 80%-identity reweighted Neff over uppercase match columns.

    Strips lowercase insertion characters, ``.``, ``*``, and whitespace from each
    entry before projecting onto the ``len(query_seq)`` match columns. Entries
    whose match-column length mismatches ``len(query_seq)`` are safely skipped.
    If total sequences exceed ``max_seqs``, deterministically subsamples to
    ``max_seqs`` while always retaining ``query_seq`` at index 0.

    Args:
        query_seq: Canonical uppercase query sequence.
        entries: Non-query ``(header, a3m_seq)`` homolog entries.
        identity_threshold: Pairwise clustering threshold (default ``0.80``).
        max_seqs: Maximum rows included in the pairwise Neff calculation.

    Returns:
        Effective sequence count ``Neff >= 1.0`` (``1.0`` for singletons).
    """
    if max_seqs < 1:
        raise ValueError(f"max_seqs must be >= 1, got {max_seqs}")

    q_match = _extract_match_columns(query_seq)
    qlen = len(q_match)
    if qlen == 0:
        raise ValueError("query_seq must contain at least one match-column residue")

    proj_rows: list[str] = [q_match]
    for _, hseq in entries:
        mc = _extract_match_columns(hseq)
        if len(mc) == qlen:
            proj_rows.append(mc)

    if len(proj_rows) <= 1 or max_seqs == 1:
        return 1.0

    if len(proj_rows) > max_seqs:
        rng = np.random.default_rng(42)
        chosen = np.sort(rng.choice(len(proj_rows) - 1, size=max_seqs - 1, replace=False) + 1)
        proj_rows = [proj_rows[0], *(proj_rows[int(idx)] for idx in chosen)]

    n_rows = len(proj_rows)
    arr = np.frombuffer("".join(proj_rows).encode("ascii"), dtype="S1").reshape(n_rows, qlen)
    encoded = np.full(arr.shape, 255, dtype=np.uint8)
    valid = np.zeros(arr.shape, dtype=bool)
    for aa, idx in _AA_TO_INDEX.items():
        mask = arr == aa.encode("ascii")
        encoded[mask] = idx
        valid |= mask

    # Exact integer dot product via float32 one-hot matmul (exact up to 2^24 = 16.7M).
    one_hot = np.zeros((n_rows, qlen, 20), dtype=np.float32)
    row_idx, col_idx = np.nonzero(valid)
    one_hot[row_idx, col_idx, encoded[row_idx, col_idx]] = 1.0
    flat = one_hot.reshape(n_rows, qlen * 20)
    matches = np.rint(flat @ flat.T).astype(np.int32)

    n_non_gap = np.maximum(valid.sum(axis=1), 1)
    identities = matches / n_non_gap[:, None]
    clusters = (identities >= identity_threshold).sum(axis=1)
    weights = np.divide(
        1.0,
        clusters,
        out=np.zeros(n_rows, dtype=np.float64),
        where=clusters > 0,
    )
    weights[valid.sum(axis=1) == 0] = 0.0
    return max(1.0, float(weights.sum()))


def _clean_homolog_entries(
    entries: Sequence[tuple[str, str]],
    *,
    seq_id: str,
    sequence: str,
    allow_envdb_query_prefix: bool = False,
) -> list[tuple[str, str]]:
    """Filter malformed rows and skip an accidental query duplicate at index 0."""
    qlen = len(sequence)
    cleaned: list[tuple[str, str]] = []
    for idx, (hdr, hseq) in enumerate(entries):
        seq_clean = "".join(hseq.split())
        match_cols = _extract_match_columns(seq_clean)
        if len(match_cols) != qlen:
            continue
        clean_hdr = hdr.replace("\n", " ").replace("\r", " ").strip()
        if idx == 0 and match_cols == sequence:
            is_query_dup = clean_hdr == seq_id or (
                allow_envdb_query_prefix and clean_hdr == f"envdb:{seq_id}"
            )
            if is_query_dup:
                continue
        if not clean_hdr:
            clean_hdr = f"homolog_{idx}"
        cleaned.append((clean_hdr, seq_clean))
    return cleaned


def assemble_msa_row(
    seq_id: str,
    sequence: str,
    holdout_flags: int,
    uniref30_entries: Sequence[tuple[str, str]],
    envdb_entries: Sequence[tuple[str, str]],
    top_c30: str | None,
) -> dict[str, Any]:
    """Assemble one ``MSA_SCHEMA`` record dict from UniRef30 and optional EnvDB hits.

    Args:
        seq_id: Canonical UniRef50 query sequence identifier.
        sequence: Raw uppercase canonical query protein sequence.
        holdout_flags: ``uint16`` holdout bitmask carried from the manifest.
        uniref30_entries: Non-query ``(header, a3m_seq)`` hits from ``uniref30_2302``.
        envdb_entries: Filtered ``(header, a3m_seq)`` hits from ``colabfold_envdb``.
        top_c30: Top qualifying UniRef30 cluster ID, or ``None`` for self-fallback.

    Returns:
        Dictionary matching all fields of ``MSA_SCHEMA``.
    """
    flags = int(holdout_flags)
    if flags < 0 or flags > 0xFFFF:
        raise ValueError(f"holdout_flags must fit in uint16 [0, 65535], got {flags}")

    clean_u30 = _clean_homolog_entries(uniref30_entries, seq_id=seq_id, sequence=sequence)
    clean_env = _clean_homolog_entries(
        envdb_entries,
        seq_id=seq_id,
        sequence=sequence,
        allow_envdb_query_prefix=True,
    )
    homologs = [*clean_u30, *clean_env]

    n_u30 = len(clean_u30)
    n_env = len(clean_env)
    msa_depth = 1 + n_u30 + n_env
    n_insert_seqs = sum(1 for _, hseq in homologs if any("a" <= ch <= "z" for ch in hseq))

    neff = compute_neff_from_a3m(sequence, homologs)
    neff_sqrt_l = float(neff / math.sqrt(len(sequence)))

    records: list[tuple[str, str]] = [(seq_id, sequence), *homologs]
    msa_a3m = "\n".join(f">{hdr}\n{seq}" for hdr, seq in records)

    return {
        "sequence_id": seq_id,
        "sequence": sequence,
        "msa_a3m": msa_a3m,
        "msa_depth": msa_depth,
        "neff": neff,
        "neff_sqrt_l": neff_sqrt_l,
        "n_insert_seqs": n_insert_seqs,
        "n_uniref30_hits": n_u30,
        "n_envdb_hits": n_env,
        "c30_cluster_id": top_c30 if top_c30 else seq_id,
        "holdout_flags": flags,
    }


def parse_a3m_db_to_rows(
    a3m_db: Path,
    qid_to_idx: dict[int, str],
) -> dict[str, list[tuple[str, str]]]:
    """Parse an MMseqs2 ``result2msa --msa-format-mode 6`` DB into per-query hit lists.

    Args:
        a3m_db: Path to ``out.a3m`` or ``envdb.a3m`` (expects sibling ``.index``).
        qid_to_idx: Mapping from numeric MMseqs2 query ID to FASTA key string.

    Returns:
        Mapping ``{query_key: [(homolog_id, a3m_seq), ...]}`` with record 0 (query) stripped.
    """
    out: dict[str, list[tuple[str, str]]] = {}
    idx_file = Path(f"{a3m_db}.index")
    if not idx_file.is_file() or not a3m_db.is_file():
        return out

    with idx_file.open("r", encoding="utf-8", errors="replace") as ifh, a3m_db.open("rb") as dfh:
        for line in ifh:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, offset, length = int(parts[0]), int(parts[1]), int(parts[2])
            key = qid_to_idx.get(qid)
            if key is None:
                continue
            dfh.seek(offset)
            raw = dfh.read(length).decode("utf-8", errors="replace")
            entries = parse_a3m_text(raw)
            hits = [
                (hdr if hdr else f"homolog_{idx}", seq)
                for idx, (hdr, seq) in enumerate(entries[1:])
            ]
            out[key] = hits
    return out


def _read_cgroup_memory_gb() -> float | None:
    """Return cgroup memory limit in GiB, or ``None`` if unlimited/unavailable."""
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        path = Path(p)
        if path.is_file():
            raw = path.read_text(encoding="utf-8").strip()
            if raw.isdigit() and int(raw) < (1 << 60):
                return int(raw) / (1024**3)
    return None


def _existing_ancestor(path: Path) -> Path:
    cur = path
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def _stage_single_db(db_dir: Path, shm_dir: Path, db_name: str) -> None:
    files = [
        db_dir / f"{db_name}{ext}"
        for ext in _MMSEQS_DB_SUFFIXES
        if (db_dir / f"{db_name}{ext}").is_file()
    ]
    if not files:
        raise FileNotFoundError(f"No database files found for {db_name} in {db_dir}")

    total_gb = sum(p.stat().st_size for p in files) / (1024**3)
    _log(f"Staging {db_name} ({total_gb:.1f} GB across {len(files)} files) to {shm_dir}...")
    t0 = time.perf_counter()

    def _copy_file(src: Path) -> None:
        dst = shm_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_copy_file, files))

    dt = time.perf_counter() - t0
    _log(f"Staged {db_name} to {shm_dir} in {dt:.1f}s ({total_gb / max(dt, 1e-3):.2f} GB/s)")


def stage_dbs_to_shm(
    db_dir: Path,
    shm_dir: Path,
    *,
    include_envdb: bool = False,
) -> tuple[Path, int]:
    """Stage MMseqs2 target DB(s) into ``/dev/shm`` when space and cgroup limits allow.

    Stages ``uniref30_2302_db*`` when ``/dev/shm`` free >= 350 GiB and cgroup RAM
    >= 450 GiB (else returns ``(db_dir, 0)``). When ``include_envdb=True``, also
    stages ``colabfold_envdb_202108_db*`` if ``/dev/shm`` free >= 650 GiB and cgroup
    RAM >= 900 GiB (otherwise EnvDB falls back to ``db_dir`` with ``db_load_mode=0``).

    Args:
        db_dir: Persistent directory containing the MMseqs2 databases.
        shm_dir: Target subdirectory inside ``/dev/shm``.
        include_envdb: Whether EnvDB is also needed for this run.

    Returns:
        Tuple ``(uniref30_target_dir, uniref30_db_load_mode)``.
    """
    probe = _existing_ancestor(shm_dir)
    shm_free_gb = shutil.disk_usage(probe).free / (1024**3)
    cgroup_gb = _read_cgroup_memory_gb()

    if shm_free_gb < SHM_MIN_FREE_GB_UNIREF30 or (
        cgroup_gb is not None and cgroup_gb < CGROUP_MIN_GB_UNIREF30
    ):
        _log(
            f"Skipping /dev/shm staging (shm_free={shm_free_gb:.1f} GiB, cgroup={cgroup_gb}); "
            f"reading from {db_dir} with db_load_mode=0"
        )
        return db_dir, 0

    shm_dir.mkdir(parents=True, exist_ok=True)
    _stage_single_db(db_dir, shm_dir, UNIREF30_DB_NAME)

    if include_envdb:
        if shm_free_gb >= SHM_MIN_FREE_GB_FULL and (
            cgroup_gb is None or cgroup_gb >= CGROUP_MIN_GB_FULL
        ):
            _stage_single_db(db_dir, shm_dir, ENVDB_DB_NAME)
        else:
            _log(
                f"Skipping /dev/shm staging for {ENVDB_DB_NAME} "
                f"(shm_free={shm_free_gb:.1f} GiB, cgroup={cgroup_gb}; need "
                f"{SHM_MIN_FREE_GB_FULL:.0f}/{CGROUP_MIN_GB_FULL:.0f} GiB); "
                f"reading {ENVDB_DB_NAME} from {db_dir} with db_load_mode=0"
            )

    return shm_dir, 2


def _make_pdeathsig_preexec(sig: int = signal.SIGTERM) -> Callable[[], None] | None:
    """Return a Linux ``preexec_fn`` setting ``PR_SET_PDEATHSIG``, or ``None``."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        prctl = libc.prctl
        prctl.argtypes = [
            ctypes.c_int,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
        ]
        prctl.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None

    def _set_pdeathsig() -> None:
        if prctl(_PR_SET_PDEATHSIG, sig, 0, 0, 0) != 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))

    return _set_pdeathsig


@contextlib.contextmanager
def _sigterm_as_system_exit() -> Iterator[None]:
    """Translate the first ``SIGTERM`` on the main thread into ``SystemExit``."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    terminating = False
    prev_handler = signal.getsignal(signal.SIGTERM)

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        nonlocal terminating
        if terminating:
            return
        terminating = True
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev_handler)


class LocalGpuServer:
    """Context manager managing one resident ``mmseqs gpuserver`` subprocess."""

    def __init__(
        self,
        mmseqs_bin: Path,
        db_path: Path,
        gpu_id: str,
        max_seqs: int,
        db_load_mode: int,
        *,
        startup_timeout_s: float = 300.0,
    ) -> None:
        self.mmseqs_bin = mmseqs_bin
        self.db_path = db_path
        self.gpu_id = gpu_id
        self.max_seqs = max_seqs
        self.db_load_mode = db_load_mode
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None
        self._ready = threading.Event()
        self._exited = threading.Event()
        self._tail: collections.deque[str] = collections.deque(maxlen=20)

    def _drain(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                s = line.strip()
                if not s:
                    continue
                self._tail.append(s)
                if s.isdigit() and len(s) >= 10:
                    self._ready.set()
                elif "error" in s.lower() or "fail" in s.lower():
                    _log(f"[gpu={self.gpu_id} gpuserver {self.db_path.name}] {s}")
        finally:
            self._exited.set()

    def close(self) -> None:
        """Terminate the ``gpuserver`` subprocess and close its output stream."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self._reader is not None:
            self._reader.join(timeout=5)
        if self.proc is not None and self.proc.stdout is not None:
            self.proc.stdout.close()

    def __enter__(self) -> LocalGpuServer:
        cmd = [
            str(self.mmseqs_bin),
            "gpuserver",
            str(self.db_path),
            "--max-seqs",
            str(self.max_seqs),
            "--db-load-mode",
            str(self.db_load_mode),
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.gpu_id
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            preexec_fn=_make_pdeathsig_preexec(),
        )
        self._reader = threading.Thread(target=self._drain, daemon=True)
        self._reader.start()

        try:
            deadline = time.monotonic() + self.startup_timeout_s
            while not self._ready.is_set():
                if self._exited.is_set() or self.proc.poll() is not None:
                    tail = "\n".join(self._tail)
                    raise RuntimeError(
                        f"gpu={self.gpu_id}: gpuserver ({self.db_path.name}) exited early "
                        f"with rc={self.proc.poll()}:\n{tail}"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    tail = "\n".join(self._tail)
                    raise RuntimeError(
                        f"gpu={self.gpu_id}: timed out waiting for gpuserver "
                        f"({self.db_path.name}):\n{tail}"
                    )
                self._ready.wait(timeout=min(0.2, remaining))

            if self.proc.poll() is not None:
                tail = "\n".join(self._tail)
                raise RuntimeError(
                    f"gpu={self.gpu_id}: gpuserver ({self.db_path.name}) exited "
                    f"rc={self.proc.returncode}:\n{tail}"
                )
            time.sleep(1.0)
            _log(
                f"[gpu={self.gpu_id}] gpuserver ({self.db_path.name}) ready in "
                f"{time.perf_counter() - t0:.1f}s"
            )
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _run_mmseqs_steps(
    steps: Sequence[tuple[str, list[str]]],
    *,
    env: dict[str, str],
    gpu_id: str,
) -> None:
    for step, cmd in steps:
        cp = subprocess.run(
            cmd,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if cp.returncode != 0:
            tail = "\n".join(cp.stdout.splitlines()[-25:])
            raise RuntimeError(f"[gpu={gpu_id}] mmseqs {step} failed (rc={cp.returncode}):\n{tail}")


def _read_qdb_lookup(qdb: Path) -> dict[int, str]:
    lookup_path = Path(f"{qdb}.lookup")
    if not lookup_path.is_file():
        raise FileNotFoundError(f"Missing MMseqs2 query lookup file: {lookup_path}")
    qid_to_idx: dict[int, str] = {}
    with lookup_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                qid_to_idx[int(parts[0])] = parts[1].split()[0]
    return qid_to_idx


def _write_table_atomic(
    table: pa.Table,
    out_path: Path,
    *,
    row_group_size: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(
            table,
            tmp_path,
            compression="zstd",
            compression_level=3,
            row_group_size=row_group_size,
        )
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _default_tmp_dir() -> Path:
    """Resolve ephemeral scratch root from ``$TMPDIR`` or ``tempfile.gettempdir()``."""
    env_tmp = os.environ.get("TMPDIR") or os.environ.get("TEMP") or os.environ.get("TMP")
    base = Path(env_tmp) if env_tmp else Path(tempfile.gettempdir())
    return base / "evo_msa_work"


def gpu_worker_main(
    *,
    worker_idx: int,
    gpu_id: str,
    shard_tasks: list[tuple[int, list[tuple[int, str, str, int]], Path]],
    mmseqs_bin: Path,
    uniref30_dir: Path,
    uniref30_load_mode: int,
    envdb_dir: Path | None = None,
    envdb_load_mode: int = 0,
    include_envdb: bool = False,
    batch_size: int = 2500,
    threads: int = 16,
    max_seqs: int = 2000,
    max_seq_id: float = 0.99,
    diff: int = 512,
    tmp_dir: Path | None = None,
) -> dict[str, Any]:
    """Run resident ``gpuserver``(s) for one GPU and extract full-A3M micro-batches.

    Args:
        worker_idx: Zero-based worker slot index.
        gpu_id: CUDA GPU device index string.
        shard_tasks: List of ``(shard_id, records, shard_tmp_dir)`` assignments,
            where each record is ``(row_idx, sequence_id, sequence, holdout_flags)``.
        mmseqs_bin: Path to the MMseqs2 binary.
        uniref30_dir: Directory containing ``uniref30_2302_db*``.
        uniref30_load_mode: MMseqs2 ``--db-load-mode`` for UniRef30.
        envdb_dir: Directory containing ``colabfold_envdb_202108_db*`` if enabled.
        envdb_load_mode: MMseqs2 ``--db-load-mode`` for EnvDB.
        include_envdb: Whether to run the secondary EnvDB profile search.
        batch_size: Rows per MMseqs2 micro-batch.
        threads: CPU threads per GPU worker.
        max_seqs: MMseqs2 ``--max-seqs`` setting.
        max_seq_id: Identity ceiling for ``expandaln`` and ``result2msa``.
        diff: Diversity target for ``result2msa``.
        tmp_dir: Ephemeral local scratch root (defaults to ``$TMPDIR/evo_msa_work``).

    Returns:
        Summary statistics dictionary for this GPU worker.
    """
    if include_envdb and envdb_dir is None:
        raise ValueError("envdb_dir must be provided when include_envdb=True")

    resolved_tmp_dir = _default_tmp_dir() if tmp_dir is None else tmp_dir
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env["MMSEQS_CALL_DEPTH"] = "1"

    tmp_base = resolved_tmp_dir / f"evo_msa_g{gpu_id}_{os.getpid()}"
    tmp_base.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {
        "worker_idx": worker_idx,
        "gpu_id": gpu_id,
        "total_rows": sum(len(recs) for _, recs, _ in shard_tasks),
        "batches_skipped": 0,
        "batches_done": 0,
        "mmseqs_s": 0.0,
        "assemble_s": 0.0,
    }

    with _sigterm_as_system_exit():
        try:
            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    LocalGpuServer(
                        mmseqs_bin,
                        uniref30_dir / UNIREF30_DB_NAME,
                        gpu_id,
                        max_seqs=max_seqs,
                        db_load_mode=uniref30_load_mode,
                    )
                )
                if include_envdb and envdb_dir is not None:
                    stack.enter_context(
                        LocalGpuServer(
                            mmseqs_bin,
                            envdb_dir / ENVDB_DB_NAME,
                            gpu_id,
                            max_seqs=max_seqs,
                            db_load_mode=envdb_load_mode,
                        )
                    )

                for shard_id, records, shard_tmp_dir in shard_tasks:
                    shard_tmp_dir.mkdir(parents=True, exist_ok=True)
                    n_batches = math.ceil(len(records) / batch_size)

                    for bi in range(n_batches):
                        out_msa_pq = shard_tmp_dir / f"msa_g{worker_idx}_b{bi:03d}.parquet"
                        if out_msa_pq.is_file() and out_msa_pq.stat().st_size > 0:
                            stats["batches_skipped"] += 1
                            continue

                        lo = bi * batch_size
                        hi = min(len(records), (bi + 1) * batch_size)
                        batch_recs = records[lo:hi]
                        b_tmp = tmp_base / f"s{shard_id:05d}_b{bi:03d}"
                        b_tmp.mkdir(parents=True, exist_ok=True)

                        try:
                            t_mm = time.perf_counter()
                            fa = b_tmp / "q.fasta"
                            with fa.open("w", encoding="utf-8") as fh:
                                for local_idx, (_, _, seq, _) in enumerate(batch_recs):
                                    fh.write(f">{local_idx}\n{seq}\n")

                            u30_work = b_tmp / "mm_u30"
                            u30_work.mkdir(parents=True, exist_ok=True)
                            u30_cmds = build_uniref30_commands(
                                mmseqs_bin,
                                fa,
                                uniref30_dir,
                                u30_work,
                                threads=threads,
                                db_load_mode=uniref30_load_mode,
                                max_seqs=max_seqs,
                                max_seq_id=max_seq_id,
                                diff=diff,
                            )
                            _run_mmseqs_steps(u30_cmds, env=env, gpu_id=gpu_id)
                            qid_to_idx = _read_qdb_lookup(u30_work / "qdb")
                            u30_hom_map = parse_a3m_db_to_rows(u30_work / "out.a3m", qid_to_idx)
                            top_c30_map = parse_top_c30_hits(u30_work / "c30_hits.tsv")

                            env_hom_map_raw: dict[str, list[tuple[str, str]]] = {}
                            if include_envdb and envdb_dir is not None:
                                env_work = b_tmp / "mm_envdb"
                                env_work.mkdir(parents=True, exist_ok=True)
                                env_cmds = build_envdb_commands(
                                    mmseqs_bin,
                                    u30_work / "qdb",
                                    u30_work / "prof_res",
                                    envdb_dir,
                                    env_work,
                                    threads=threads,
                                    db_load_mode=envdb_load_mode,
                                    max_seqs=max_seqs,
                                    max_seq_id=max_seq_id,
                                    diff=diff,
                                )
                                _run_mmseqs_steps(env_cmds, env=env, gpu_id=gpu_id)
                                env_hom_map_raw = parse_a3m_db_to_rows(
                                    env_work / "envdb.a3m", qid_to_idx
                                )
                                shutil.rmtree(env_work, ignore_errors=True)

                            shutil.rmtree(u30_work, ignore_errors=True)
                            dt_mm = time.perf_counter() - t_mm
                            stats["mmseqs_s"] += dt_mm

                            t_asm = time.perf_counter()
                            batch_rows: list[dict[str, Any]] = []
                            for local_idx, (row_idx, seq_id, seq, holdout_flags) in enumerate(
                                batch_recs
                            ):
                                key = str(local_idx)
                                u30_hits = u30_hom_map.get(key, [])
                                env_raw = env_hom_map_raw.get(key, [])
                                env_hits = (
                                    filter_envdb_hits(env_raw, len(seq), min_cov=0.50)
                                    if env_raw
                                    else []
                                )
                                row = assemble_msa_row(
                                    seq_id,
                                    seq,
                                    holdout_flags,
                                    u30_hits,
                                    env_hits,
                                    top_c30_map.get(key),
                                )
                                batch_rows.append({"row_idx": row_idx, **row})

                            msa_tbl = pa.Table.from_pylist(batch_rows, schema=MSA_TMP_SCHEMA)
                            _write_table_atomic(
                                msa_tbl,
                                out_msa_pq,
                                row_group_size=min(max(len(batch_rows), 1), 2500),
                            )
                            dt_asm = time.perf_counter() - t_asm
                            stats["assemble_s"] += dt_asm
                            stats["batches_done"] += 1

                            rate = len(batch_recs) / max(dt_mm + dt_asm, 1e-3)
                            _log(
                                f"[shard={shard_id:05d} gpu={gpu_id}] batch {bi + 1}/{n_batches} "
                                f"({len(batch_recs)} rows): mmseqs={dt_mm:.1f}s, "
                                f"asm={dt_asm:.1f}s ({rate:.2f} seq/s)"
                            )
                        finally:
                            shutil.rmtree(b_tmp, ignore_errors=True)
        finally:
            shutil.rmtree(tmp_base, ignore_errors=True)

    return stats


def _worker_entry(kwargs: dict[str, Any]) -> dict[str, Any]:
    return gpu_worker_main(**kwargs)


def assemble_final_shard(
    tmp_parquets: Sequence[Path],
    out_path: Path,
    expected_rows: int,
) -> dict[str, Any]:
    """Restore manifest ``row_idx`` order and atomically write a final ``MSA_SCHEMA`` shard.

    Args:
        tmp_parquets: Micro-batch temporary Parquet paths in ``MSA_TMP_SCHEMA``.
        out_path: Destination ``shard-XXXXX.parquet`` (or single-manifest Parquet) path.
        expected_rows: Exact number of rows expected from the input manifest.

    Returns:
        Summary dictionary with row count, file size, KB/row, depth/Neff means, and timing.
    """
    if expected_rows < 0:
        raise ValueError(f"expected_rows must be non-negative, got {expected_rows}")

    t0 = time.perf_counter()
    if expected_rows == 0:
        if not tmp_parquets:
            empty_tbl = pa.Table.from_pylist([], schema=MSA_SCHEMA)
            _write_table_atomic(empty_tbl, out_path, row_group_size=10_000)
            return {
                "out_path": str(out_path),
                "rows": 0,
                "size_bytes": out_path.stat().st_size,
                "size_mb": 0.0,
                "kb_per_row": 0.0,
                "mean_depth": 0.0,
                "mean_neff": 0.0,
                "frac_with_insertions": 0.0,
                "assemble_s": round(time.perf_counter() - t0, 2),
            }
    elif not tmp_parquets:
        raise RuntimeError(
            f"No temporary batch parquets provided for {out_path} (expected {expected_rows} rows)"
        )

    tables = [pq.read_table(p, schema=MSA_TMP_SCHEMA) for p in tmp_parquets]
    cat = pa.concat_tables(tables)
    del tables

    sorted_tbl = cat.sort_by([("row_idx", "ascending")])
    del cat

    row_idx = sorted_tbl["row_idx"].to_numpy(zero_copy_only=False)
    if len(row_idx) != expected_rows or not np.array_equal(
        row_idx, np.arange(expected_rows, dtype=np.int32)
    ):
        raise ValueError(
            f"{out_path.name}: row_idx integrity check failed "
            f"(got {len(row_idx)} rows, expected contiguous 0..{expected_rows - 1})"
        )

    final_tbl = sorted_tbl.drop_columns(["row_idx"]).cast(MSA_SCHEMA)
    del sorted_tbl
    if not final_tbl.schema.equals(MSA_SCHEMA):
        raise ValueError(f"{out_path.name}: assembled schema does not match MSA_SCHEMA")

    depths = final_tbl["msa_depth"].to_numpy(zero_copy_only=False)
    neffs = final_tbl["neff"].to_numpy(zero_copy_only=False)
    n_inserts = final_tbl["n_insert_seqs"].to_numpy(zero_copy_only=False)
    mean_depth = float(np.mean(depths)) if expected_rows > 0 else 0.0
    mean_neff = float(np.mean(neffs)) if expected_rows > 0 else 0.0
    frac_ins = float(np.mean(n_inserts > 0)) if expected_rows > 0 else 0.0

    _write_table_atomic(final_tbl, out_path, row_group_size=10_000)
    del final_tbl

    out_bytes = out_path.stat().st_size
    summary = {
        "out_path": str(out_path),
        "rows": expected_rows,
        "size_bytes": out_bytes,
        "size_mb": round(out_bytes / 1e6, 2),
        "kb_per_row": round(out_bytes / max(expected_rows, 1) / 1e3, 2),
        "mean_depth": round(mean_depth, 3),
        "mean_neff": round(mean_neff, 3),
        "frac_with_insertions": round(frac_ins, 4),
        "assemble_s": round(time.perf_counter() - t0, 2),
    }
    _log(f"Finalized {out_path}: {json.dumps(summary)}")
    return summary


def parse_shard_spec(spec: str) -> list[int]:
    """Parse a comma/range shard specification such as ``'0,1,2,3'`` or ``'0-3,5'``.

    Args:
        spec: Comma-separated shard IDs or inclusive ``start-end`` ranges.

    Returns:
        Sorted list of unique non-negative shard IDs.
    """
    tokens = [tok.strip() for tok in spec.split(",") if tok.strip()]
    if not tokens:
        raise ValueError(f"Empty shard specification: {spec!r}")

    shard_ids: set[int] = set()
    for tok in tokens:
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                raise ValueError(f"Invalid shard range token: {tok!r}")
            lo, hi = int(parts[0]), int(parts[1])
            if lo > hi:
                raise ValueError(f"Invalid descending shard range: {tok!r}")
            shard_ids.update(range(lo, hi + 1))
        else:
            if not tok.isdigit():
                raise ValueError(f"Invalid shard ID token: {tok!r}")
            shard_ids.add(int(tok))

    return sorted(shard_ids)


def _discover_shard_ids(manifest_dir: Path) -> list[int]:
    shard_ids: list[int] = []
    for path in manifest_dir.iterdir():
        match = _SHARD_FILE_RE.match(path.name)
        if match and path.is_file():
            shard_ids.append(int(match.group(1)))
    shard_ids.sort()
    if not shard_ids:
        raise FileNotFoundError(f"No shard-XXXXX.parquet files found in {manifest_dir}")
    return shard_ids


def _detect_gpu_ids(num_gpus: int) -> list[str]:
    if num_gpus < 1:
        raise ValueError(f"num_gpus must be >= 1, got {num_gpus}")

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and visible.lower() not in ("nodevfiles", "-1"):
        ids = [tok.strip() for tok in visible.split(",") if tok.strip()]
        if ids:
            return ids[:num_gpus]

    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        ids = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip().isdigit()]
        if ids:
            return ids[:num_gpus]
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    return [str(i) for i in range(num_gpus)]


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 1 OPLM.evo GPU MMseqs2 full-A3M Parquet worker (Layer 1)."
    )
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--shards",
        type=str,
        default=None,
        help="Comma/range shard spec, e.g. '0,1,2,3' or '0-3'.",
    )
    parser.add_argument("--single-manifest-parquet", type=Path, default=None)
    parser.add_argument("--out-parquet", type=Path, default=None)
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=Path("/mnt/data/colabfold_db"),
    )
    parser.add_argument(
        "--mmseqs-bin",
        type=Path,
        default=Path("/mnt/data/colabfold_db/mmseqs_gpu/bin/mmseqs"),
    )
    parser.add_argument("--include-envdb", action="store_true")
    parser.add_argument("--max-seqs", type=int, default=2000)
    parser.add_argument("--max-seq-id", type=float, default=0.99)
    parser.add_argument("--diff", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2500)
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--threads-per-gpu", type=int, default=16)
    parser.add_argument("--tmp-dir", type=Path, default=_default_tmp_dir())
    return parser


def _resolve_jobs(
    args: argparse.Namespace,
) -> tuple[bool, list[tuple[int, Path, Path, Path]]]:
    """Validate CLI mode and return ``(is_single, [(shard_id, in_pq, out_pq, tmp_dir), ...])``."""
    has_single = args.single_manifest_parquet is not None or args.out_parquet is not None
    has_shards = (
        args.manifest_dir is not None or args.out_dir is not None or args.shards is not None
    )

    if has_single and has_shards:
        raise ValueError(
            "Cannot combine --single-manifest-parquet/--out-parquet with "
            "--manifest-dir/--out-dir/--shards"
        )

    if has_single:
        if args.single_manifest_parquet is None or args.out_parquet is None:
            raise ValueError(
                "Both --single-manifest-parquet and --out-parquet are required together"
            )
        if not args.single_manifest_parquet.is_file():
            raise FileNotFoundError(
                f"Single manifest parquet not found: {args.single_manifest_parquet}"
            )
        batch_tmp = args.out_parquet.parent / f".{args.out_parquet.stem}_tmp_batches"
        return True, [(0, args.single_manifest_parquet, args.out_parquet, batch_tmp)]

    if args.manifest_dir is None or args.out_dir is None:
        raise ValueError(
            "Provide either (--manifest-dir and --out-dir) or "
            "(--single-manifest-parquet and --out-parquet)"
        )
    if not args.manifest_dir.is_dir():
        raise FileNotFoundError(f"Manifest directory not found: {args.manifest_dir}")

    shard_ids = (
        parse_shard_spec(args.shards) if args.shards else _discover_shard_ids(args.manifest_dir)
    )
    jobs: list[tuple[int, Path, Path, Path]] = []
    for sid in shard_ids:
        in_pq = args.manifest_dir / f"shard-{sid:05d}.parquet"
        if not in_pq.is_file():
            raise FileNotFoundError(f"Manifest shard not found: {in_pq}")
        out_pq = args.out_dir / f"shard-{sid:05d}.parquet"
        shard_tmp = args.out_dir / ".tmp_shards" / f"shard_{sid:05d}"
        jobs.append((sid, in_pq, out_pq, shard_tmp))
    return False, jobs


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Layer 1 GPU MMseqs2 full-A3M extraction."""
    args = _build_arg_parser().parse_args(argv)
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.threads_per_gpu < 1:
        raise ValueError(f"--threads-per-gpu must be >= 1, got {args.threads_per_gpu}")
    if args.max_seqs < 1:
        raise ValueError(f"--max-seqs must be >= 1, got {args.max_seqs}")
    if args.diff < 1:
        raise ValueError(f"--diff must be >= 1, got {args.diff}")
    if not (0.0 < args.max_seq_id <= 1.0):
        raise ValueError(f"--max-seq-id must be in (0, 1], got {args.max_seq_id}")

    _, jobs = _resolve_jobs(args)

    pending: list[tuple[int, Path, Path, Path]] = []
    for sid, in_pq, out_pq, tmp_batches in jobs:
        if out_pq.is_file() and out_pq.stat().st_size > 0:
            _log(f"{out_pq} already finalized; skipping.")
            continue
        pending.append((sid, in_pq, out_pq, tmp_batches))

    if not pending:
        _log("All requested outputs already finalized; exiting cleanly.")
        return

    if not args.mmseqs_bin.is_file():
        raise FileNotFoundError(f"MMseqs2 binary not found: {args.mmseqs_bin}")

    gpu_ids = _detect_gpu_ids(args.num_gpus)
    active_gpus = len(gpu_ids)
    _log(
        f"Starting Layer 1 extraction for {len(pending)} item(s) across {active_gpus} GPU(s) "
        f"({gpu_ids}), threads/gpu={args.threads_per_gpu}, include_envdb={args.include_envdb}, "
        f"max_seq_id={args.max_seq_id}, diff={args.diff}"
    )

    per_gpu_tasks: list[list[tuple[int, list[tuple[int, str, str, int]], Path]]] = [
        [] for _ in range(active_gpus)
    ]
    expected_counts: dict[int, int] = {}

    for sid, in_pq, _, tmp_batches in pending:
        tbl = pq.read_table(in_pq, columns=["sequence_id", "sequence", "holdout_flags"])
        sids = tbl["sequence_id"].to_pylist()
        seqs = tbl["sequence"].to_pylist()
        flags = tbl["holdout_flags"].to_pylist()
        n_rows = len(sids)
        expected_counts[sid] = n_rows
        _log(f"Loaded manifest {in_pq.name}: {n_rows:,} rows")

        gpu_slices: list[list[tuple[int, str, str, int]]] = [[] for _ in range(active_gpus)]
        for row_idx, (seq_id, seq, flag) in enumerate(zip(sids, seqs, flags, strict=True)):
            gpu_slices[row_idx % active_gpus].append((row_idx, str(seq_id), str(seq), int(flag)))
        for g_idx in range(active_gpus):
            if gpu_slices[g_idx]:
                per_gpu_tasks[g_idx].append((sid, gpu_slices[g_idx], tmp_batches))

    shm_dir = Path(f"/dev/shm/evo_msa_u30_{os.getpid()}")
    t_start = time.perf_counter()
    with _sigterm_as_system_exit():
        try:
            target_dir, db_load_mode = stage_dbs_to_shm(
                args.db_dir,
                shm_dir,
                include_envdb=args.include_envdb,
            )
            u30_dir, u30_load_mode = target_dir, db_load_mode
            if args.include_envdb:
                env_staged = (target_dir / f"{ENVDB_DB_NAME}.dbtype").is_file() or (
                    target_dir / ENVDB_DB_NAME
                ).is_file()
                env_dir = target_dir if env_staged else args.db_dir
                env_load_mode = db_load_mode if env_staged else 0
            else:
                env_dir = args.db_dir
                env_load_mode = 0

            worker_args = [
                {
                    "worker_idx": idx,
                    "gpu_id": gpu_ids[idx],
                    "shard_tasks": per_gpu_tasks[idx],
                    "mmseqs_bin": args.mmseqs_bin,
                    "uniref30_dir": u30_dir,
                    "uniref30_load_mode": u30_load_mode,
                    "envdb_dir": env_dir,
                    "envdb_load_mode": env_load_mode,
                    "include_envdb": args.include_envdb,
                    "batch_size": args.batch_size,
                    "threads": args.threads_per_gpu,
                    "max_seqs": args.max_seqs,
                    "max_seq_id": args.max_seq_id,
                    "diff": args.diff,
                    "tmp_dir": args.tmp_dir,
                }
                for idx in range(active_gpus)
                if per_gpu_tasks[idx]
            ]

            if len(worker_args) == 1:
                worker_stats = [_worker_entry(worker_args[0])]
            elif len(worker_args) > 1:
                ctx = mp.get_context("spawn")
                pool = ctx.Pool(processes=len(worker_args))
                try:
                    worker_stats = pool.map(_worker_entry, worker_args)
                    pool.close()
                except BaseException:
                    pool.terminate()
                    raise
                finally:
                    pool.join()
            else:
                worker_stats = []
        finally:
            shutil.rmtree(shm_dir, ignore_errors=True)

    for sid, _, out_pq, tmp_batches in pending:
        tmp_parquets = sorted(tmp_batches.glob("msa_g*_b*.parquet"))
        assemble_final_shard(tmp_parquets, out_pq, expected_rows=expected_counts[sid])
        shutil.rmtree(tmp_batches, ignore_errors=True)

    wall_s = round(time.perf_counter() - t_start, 2)
    total_rows = sum(expected_counts.values())
    _log(
        f"Completed {len(pending)} output(s) ({total_rows:,} rows) in {wall_s}s; "
        f"workers={json.dumps(worker_stats)}"
    )


if __name__ == "__main__":
    main()
