"""Step 0a/0b: Holdout FASTA freezer, MMseqs2 screener, Bit 3 stratification, and manifest."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
from tools.evo_data.schemas import (
    BIT_EVO_VALTEST,
    BIT_STRUCTURE,
    BIT_TRROSETTA,
    BIT_UNIREF_EVAL,
    MANIFEST_SCHEMA,
    MAX_SEQ_LEN,
    MIN_SEQ_LEN,
    is_valid_protein,
    parse_a3m_text,
    shard_bucket,
    unalign_a3m_seq,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

AA3_TO_1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

_PAREN_MONOMER_RE = re.compile(r"\([A-Za-z0-9]+\)")
_STRUCTURE_EXTS: tuple[str, ...] = (".pdb", ".cif", ".mmcif")


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] {msg}", flush=True)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_fasta_records(path: Path, records: Iterable[tuple[str, str]]) -> int:
    """Atomically write ``(seq_id, sequence)`` records to a FASTA file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    count = 0
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            for seq_id, seq in records:
                fh.write(f">{seq_id}\n{seq}\n")
                count += 1
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return count


def _fasta_has_records(path: Path) -> bool:
    """Return True if ``path`` exists, is non-empty, and contains at least one FASTA header."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.lstrip().startswith(">"):
                return True
    return False


def _count_fasta_records(path: Path) -> int:
    """Count FASTA records in ``path`` by header lines."""
    if not path.is_file():
        return 0
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                count += 1
    return count


def parse_pdb_seqres(text: str) -> str:
    """Parse protein sequence from PDB ``SEQRES`` records, falling back to ``ATOM`` C-alpha."""
    seq_3: list[str] = []
    for line in text.splitlines():
        if line.startswith("SEQRES"):
            seq_3.extend(line[19:].split())
    if seq_3:
        return "".join(AA3_TO_1.get(res, "X") for res in seq_3)

    seen_res: set[tuple[str, str]] = set()
    ca_seq: list[str] = []
    for line in text.splitlines():
        if not line.startswith("ATOM  ") or len(line) < 27:
            continue
        if line[12:16].strip() != "CA":
            continue
        chain_id = line[21]
        res_seq = line[22:27]
        key = (chain_id, res_seq)
        if key in seen_res:
            continue
        seen_res.add(key)
        res_name = line[17:20].strip()
        ca_seq.append(AA3_TO_1.get(res_name, "X"))
    return "".join(ca_seq)


def _clean_cif_one_letter(raw: str) -> str:
    cleaned = _PAREN_MONOMER_RE.sub("X", raw)
    return "".join(ch for ch in cleaned.upper() if ch.isalpha())


def parse_mmcif_seq(text: str) -> str:
    """Parse canonical one-letter sequence from mmCIF ``_entity_poly`` or ``_entity_poly_seq``."""
    lines = text.splitlines()
    n = len(lines)
    i = 0
    target_tags = (
        "_entity_poly.pdbx_seq_one_letter_code_can",
        "_entity_poly.pdbx_seq_one_letter_code",
    )

    # Single-value tag outside a loop
    for tag in target_tags:
        i = 0
        while i < n:
            stripped = lines[i].strip()
            if stripped == tag:
                i += 1
                while i < n and not lines[i].strip():
                    i += 1
                if i < n and lines[i].startswith(";"):
                    chunks = [lines[i][1:]]
                    i += 1
                    while i < n and not lines[i].startswith(";"):
                        chunks.append(lines[i])
                        i += 1
                    seq = _clean_cif_one_letter("".join(chunks))
                    if seq:
                        return seq
                elif i < n:
                    val = lines[i].strip().strip("'\"")
                    if val not in ("?", "."):
                        seq = _clean_cif_one_letter(val)
                        if seq:
                            return seq
                break
            if stripped.startswith(tag + " "):
                val = stripped[len(tag) :].strip().strip("'\"")
                if val not in ("?", "."):
                    seq = _clean_cif_one_letter(val)
                    if seq:
                        return seq
                break
            i += 1

    # Fallback: loop_ over _entity_poly_seq.mon_id
    i = 0
    while i < n:
        if lines[i].strip() == "loop_":
            i += 1
            headers: list[str] = []
            while i < n and lines[i].strip().startswith("_"):
                headers.append(lines[i].strip())
                i += 1
            if "_entity_poly_seq.mon_id" in headers:
                mon_idx = headers.index("_entity_poly_seq.mon_id")
                seq_3: list[str] = []
                while i < n:
                    s = lines[i].strip()
                    if not s or s.startswith(("#", "loop_", "_")):
                        break
                    parts = s.split()
                    if len(parts) > mon_idx:
                        seq_3.append(parts[mon_idx])
                    i += 1
                if seq_3:
                    return "".join(AA3_TO_1.get(res, "X") for res in seq_3)
                continue
        i += 1

    return ""


def _parse_structure_text(filename: str, text: str) -> str:
    lower = filename.lower()
    if lower.endswith(".pdb"):
        return parse_pdb_seqres(text)
    if lower.endswith((".cif", ".mmcif")):
        return parse_mmcif_seq(text)
    return ""


def run_mmseqs_screen(
    mmseqs_bin: Path,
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
    """Run an MMseqs2 sequence screen and return the set of hit query sequence IDs.

    Skips invocation and returns an empty set if either ``query_fa`` or ``target_fa``
    has no FASTA records.

    Args:
        mmseqs_bin: Path to the ``mmseqs`` executable.
        query_fa: Query FASTA path (IDs from this file are returned on hit).
        target_fa: Target holdout FASTA path.
        tmp_dir: Scratch directory under which a unique temporary subdirectory is created
            and cleaned up upon completion.
        min_seq_id: Minimum sequence identity threshold passed to ``--min-seq-id``.
        cov: Coverage threshold passed to ``-c``.
        cov_mode: MMseqs2 coverage mode passed to ``--cov-mode``.
        threads: Number of CPU threads for ``search`` and ``convertalis``.
        sensitivity: MMseqs2 search sensitivity passed to ``-s``.

    Returns:
        Set of query IDs (column 0 of ``convertalis`` output) matching any target.
    """
    if not _fasta_has_records(query_fa) or not _fasta_has_records(target_fa):
        return set()
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    if not (0.0 <= min_seq_id <= 1.0):
        raise ValueError(f"min_seq_id must be in [0, 1], got {min_seq_id}")
    if not (0.0 <= cov <= 1.0):
        raise ValueError(f"cov must be in [0, 1], got {cov}")

    tmp_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="mmseqs_screen_", dir=tmp_dir))
    try:
        query_db = work_dir / "query_db"
        target_db = work_dir / "target_db"
        res_db = work_dir / "res_db"
        mm_tmp = work_dir / "mm_tmp"
        res_tsv = work_dir / "hits.tsv"

        cmds = [
            [str(mmseqs_bin), "createdb", str(query_fa), str(query_db)],
            [str(mmseqs_bin), "createdb", str(target_fa), str(target_db)],
            [
                str(mmseqs_bin),
                "search",
                str(query_db),
                str(target_db),
                str(res_db),
                str(mm_tmp),
                "--min-seq-id",
                str(min_seq_id),
                "-c",
                str(cov),
                "--cov-mode",
                str(cov_mode),
                "-s",
                str(sensitivity),
                "--db-load-mode",
                "0",
                "--threads",
                str(threads),
            ],
            [
                str(mmseqs_bin),
                "convertalis",
                str(query_db),
                str(target_db),
                str(res_db),
                str(res_tsv),
                "--format-output",
                "query,target,fident,qcov,tcov",
                "--threads",
                str(threads),
            ],
        ]
        for cmd in cmds:
            subprocess.run(cmd, check=True)

        hits: set[str] = set()
        if res_tsv.is_file():
            with res_tsv.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    query_id = stripped.split("\t", 1)[0]
                    if query_id:
                        hits.add(query_id)
        return hits
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _read_a3m_file(path: Path) -> str:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="replace")


def extract_trrosetta_test_fastas(
    a3m_paths: Sequence[Path],
    out_dir: Path,
    *,
    mmseqs_bin: Path | None = None,
    threads: int = 16,
) -> tuple[Path, Path, dict[str, int]]:
    """Extract Bit 0 exemplar and 95%-clustered leaf FASTAs from TrRosetta test A3Ms.

    Record 0 of each A3M is written to ``bit0_exemplars.fa``. All records (exemplars and
    leaves, unaligned with lowercase insertions preserved and uppercased via
    :func:`unalign_a3m_seq`) are collected, exact-deduplicated, and—when ``mmseqs_bin``
    is provided—clustered with ``mmseqs easy-linclust --min-seq-id 0.95 -c 0.9 --cov-mode 0``
    into ``bit0_leaves95.fa``.

    Args:
        a3m_paths: Input ``.a3m`` or ``.a3m.gz`` file paths.
        out_dir: Directory where ``bit0_exemplars.fa`` and ``bit0_leaves95.fa`` are written.
        mmseqs_bin: Optional path to ``mmseqs`` binary for 95% clustering.
        threads: Number of CPU threads for ``mmseqs easy-linclust``.

    Returns:
        Tuple ``(exemplars_fa, leaves95_fa, stats)``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    exemplars_fa = out_dir / "bit0_exemplars.fa"
    leaves95_fa = out_dir / "bit0_leaves95.fa"

    exemplar_records: list[tuple[str, str]] = []
    unique_leaves: list[tuple[str, str]] = []
    seen_leaf_seqs: set[str] = set()
    leaves_raw = 0

    for a3m_path in sorted(a3m_paths):
        records = parse_a3m_text(_read_a3m_file(a3m_path))
        if not records:
            continue
        fam_id = a3m_path.name[:-7] if a3m_path.name.endswith(".a3m.gz") else a3m_path.stem

        ex_id, ex_raw = records[0]
        ex_seq = unalign_a3m_seq(ex_raw)
        if ex_seq:
            header = f"{fam_id}__{ex_id}" if ex_id else fam_id
            exemplar_records.append((header, ex_seq))

        for idx, (rec_id, raw_seq) in enumerate(records):
            seq = unalign_a3m_seq(raw_seq)
            if not seq:
                continue
            leaves_raw += 1
            if seq not in seen_leaf_seqs:
                seen_leaf_seqs.add(seq)
                header = f"{fam_id}__{idx}_{rec_id}" if rec_id else f"{fam_id}__{idx}"
                unique_leaves.append((header, seq))

    n_exemplars = _write_fasta_records(exemplars_fa, exemplar_records)

    if not unique_leaves or mmseqs_bin is None:
        n_leaves95 = _write_fasta_records(leaves95_fa, unique_leaves)
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="trrosetta_linclust_", dir=out_dir))
        try:
            raw_fa = work_dir / "leaves_unique.fa"
            _write_fasta_records(raw_fa, unique_leaves)
            out_prefix = work_dir / "linclust"
            mm_tmp = work_dir / "tmp"
            cmd = [
                str(mmseqs_bin),
                "easy-linclust",
                str(raw_fa),
                str(out_prefix),
                str(mm_tmp),
                "--min-seq-id",
                "0.95",
                "-c",
                "0.9",
                "--cov-mode",
                "0",
                "--threads",
                str(threads),
            ]
            subprocess.run(cmd, check=True)
            rep_fa = Path(f"{out_prefix}_rep_seq.fasta")
            if not rep_fa.is_file():
                raise FileNotFoundError(
                    f"Expected MMseqs2 representative FASTA not found: {rep_fa}"
                )
            _atomic_write_text(leaves95_fa, rep_fa.read_text(encoding="utf-8", errors="replace"))
            n_leaves95 = _count_fasta_records(leaves95_fa)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    stats = {
        "a3m_files": len(a3m_paths),
        "exemplars": n_exemplars,
        "leaves_raw": leaves_raw,
        "leaves_unique": len(unique_leaves),
        "leaves_95": n_leaves95,
    }
    return exemplars_fa, leaves95_fa, stats


def _iter_structure_split_records(struct_eval_dir: Path, split: str) -> Iterable[tuple[str, str]]:
    split_dir = struct_eval_dir / split
    if split_dir.is_dir():
        files = sorted(
            p for p in split_dir.iterdir() if p.is_file() and p.suffix.lower() in _STRUCTURE_EXTS
        )
        if files:
            for p in files:
                seq = _parse_structure_text(p.name, p.read_text(encoding="utf-8", errors="replace"))
                if seq:
                    yield f"{split}__{p.stem}", seq
            return

    tgz_path = struct_eval_dir / f"{split}.tar.gz"
    if tgz_path.is_file():
        with tarfile.open(tgz_path, "r:gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                if not member.name.lower().endswith(_STRUCTURE_EXTS):
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                text = fh.read().decode("utf-8", errors="replace")
                seq = _parse_structure_text(member.name, text)
                if seq:
                    yield f"{split}__{Path(member.name).stem}", seq


def extract_structure_and_uniref_fastas(
    struct_eval_dir: Path,
    uniref_root: Path,
    out_dir: Path,
) -> tuple[Path, Path, dict[str, int]]:
    """Extract Bit 1 structure-eval and Bit 2 UniRef-eval FASTAs into separate files.

    Reads ``casp15_16``, ``cameo``, and ``pdb40`` (either extracted directories or
    ``*.tar.gz`` archives) into ``bit1_struct.fa``, and ``uniref/{eval,test}.parquet``
    into ``bit2_uniref.fa``.

    Args:
        struct_eval_dir: Directory containing ``casp15_16``, ``cameo``, and ``pdb40``/tarball.
        uniref_root: Directory containing ``eval.parquet`` and ``test.parquet``.
        out_dir: Output directory for ``bit1_struct.fa`` and ``bit2_uniref.fa``.

    Returns:
        Tuple ``(bit1_struct_fa, bit2_uniref_fa, counts)``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    bit1_fa = out_dir / "bit1_struct.fa"
    bit2_fa = out_dir / "bit2_uniref.fa"

    counts: dict[str, int] = {}
    bit1_records: list[tuple[str, str]] = []
    for split in ("casp15_16", "cameo", "pdb40"):
        split_recs = list(_iter_structure_split_records(struct_eval_dir, split))
        counts[split] = len(split_recs)
        bit1_records.extend(split_recs)
    counts["bit1_total"] = _write_fasta_records(bit1_fa, bit1_records)

    bit2_records: list[tuple[str, str]] = []
    for split in ("eval", "test"):
        pq_path = uniref_root / f"{split}.parquet"
        if not pq_path.is_file():
            counts[f"uniref_{split}"] = 0
            continue
        tbl = pq.read_table(pq_path, columns=["sequence"])
        n_split = 0
        for idx, raw_seq in enumerate(tbl["sequence"].to_pylist()):
            if raw_seq is None:
                continue
            seq = str(raw_seq).strip().rstrip("*").upper()
            if seq:
                bit2_records.append((f"uniref_{split}__{idx}", seq))
                n_split += 1
        counts[f"uniref_{split}"] = n_split
    counts["bit2_total"] = _write_fasta_records(bit2_fa, bit2_records)

    return bit1_fa, bit2_fa, counts


def _stratum_index(seq_len: int, n_members: int) -> int:
    len_bin = 0 if seq_len <= 512 else (1 if seq_len <= 1022 else 2)
    nm_bin = 0 if n_members <= 1 else (1 if n_members <= 10 else 2)
    return len_bin * 3 + nm_bin


def select_bit3_valtest(
    clean_rows: Sequence[tuple[str, str, int]],
    *,
    n_val: int = 1000,
    n_test: int = 1000,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Stratify clean UniRef50 clusters into disjoint Bit 3 ``val`` and ``test`` splits.

    Partitions ``clean_rows`` (``(sequence_id, sequence, n_members)``) across 9 strata
    (3 length bins ``[50, 512]``, ``(512, 1022]``, ``(1022, 2046]`` × 3 ``n_members`` bins
    ``1``, ``2..10``, ``>10``), draws via round-robin water-filling so sparse strata backfill
    smoothly from the remaining strata without duplicate IDs, and splits each stratum
    proportionally between ``val`` and ``test``.

    Args:
        clean_rows: Pre-screened ``(sequence_id, sequence, n_members)`` rows with Bits 0–2 clear.
        n_val: Number of validation clusters to select.
        n_test: Number of test clusters to select.
        seed: Random seed controlling deterministic shuffling.

    Returns:
        Tuple ``(val_rows, test_rows)`` of ``(sequence_id, sequence)`` pairs.
    """
    if n_val < 0 or n_test < 0:
        raise ValueError(f"n_val and n_test must be non-negative, got ({n_val}, {n_test})")

    seen_ids: set[str] = set()
    dedup_rows: list[tuple[str, str, int]] = []
    for seq_id, seq, n_members in clean_rows:
        if seq_id not in seen_ids:
            seen_ids.add(seq_id)
            dedup_rows.append((seq_id, seq, n_members))

    total_needed = n_val + n_test
    if total_needed > len(dedup_rows):
        raise ValueError(
            f"Requested n_val + n_test ({total_needed}) exceeds available clean_rows "
            f"({len(dedup_rows)})"
        )
    if total_needed == 0:
        return [], []

    rng = random.Random(seed)
    strata: list[list[tuple[str, str]]] = [[] for _ in range(9)]
    for seq_id, seq, n_members in dedup_rows:
        strata[_stratum_index(len(seq), n_members)].append((seq_id, seq))

    for bucket in strata:
        bucket.sort(key=lambda item: item[0])
        rng.shuffle(bucket)

    picked_by_stratum: list[list[tuple[str, str]]] = [[] for _ in range(9)]
    cursors = [0] * 9
    total_picked = 0
    while total_picked < total_needed:
        made_progress = False
        for s in range(9):
            if cursors[s] < len(strata[s]):
                picked_by_stratum[s].append(strata[s][cursors[s]])
                cursors[s] += 1
                total_picked += 1
                made_progress = True
                if total_picked == total_needed:
                    break
        if not made_progress:
            break

    ordered = [item for bucket in picked_by_stratum for item in bucket]
    val: list[tuple[str, str]] = []
    test: list[tuple[str, str]] = []
    val_assigned = 0
    for idx, item in enumerate(ordered):
        target_val = ((idx + 1) * n_val) // total_needed
        if val_assigned < target_val:
            val.append(item)
            val_assigned += 1
        else:
            test.append(item)

    rng.shuffle(val)
    rng.shuffle(test)
    return val, test


def accumulate_holdout_flags(
    seq_ids: Sequence[str],
    bit_hits: Mapping[int, set[str]],
) -> list[int]:
    """Bitwise-OR holdout bitmasks across all bits into ``uint16``-safe integers.

    Args:
        seq_ids: Ordered sequence IDs to flag.
        bit_hits: Mapping from bit flag value (e.g., ``BIT_TRROSETTA``) to hit ID sets.

    Returns:
        List of ``uint16``-safe integer bitmasks aligned with ``seq_ids``.
    """
    items: list[tuple[int, set[str]]] = []
    for bit, hits in bit_hits.items():
        if bit < 0 or bit > 0xFFFF:
            raise ValueError(f"Holdout bitmask must fit in uint16 [0, 65535], got {bit}")
        if hits:
            items.append((bit, hits))

    flags: list[int] = [0] * len(seq_ids)
    for idx, seq_id in enumerate(seq_ids):
        mask = 0
        for bit, hits in items:
            if seq_id in hits:
                mask |= bit
        flags[idx] = mask
    return flags


def write_shuffled_manifest(
    rows: Sequence[tuple[str, str, int]],
    out_dir: Path,
    *,
    num_shards: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Partition all rows into globally hash-shuffled ``MANIFEST_SCHEMA`` Parquet shards.

    Retains ALL flagged and unflagged rows. Each row is routed to
    ``shard_bucket(seq_id, num_shards, seed=seed)``, sorted deterministically within each
    shard by ``(digest, seq_id)``, and written atomically as zstd level-3 Parquet with
    ``row_group_size=10_000``.

    Args:
        rows: Sequence of ``(sequence_id, sequence, holdout_flags)`` tuples.
        out_dir: Destination directory for ``shard-XXXXX.parquet`` files.
        num_shards: Total number of manifest shards to write.
        seed: Hash seed passed to :func:`shard_bucket`.

    Returns:
        Summary dictionary of row counts, shard distribution, and flag counts.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")

    out_dir.mkdir(parents=True, exist_ok=True)
    buckets: list[list[tuple[bytes, str, str, int]]] = [[] for _ in range(num_shards)]

    flagged_rows = 0
    bit_counts = {
        "bit0_trrosetta": 0,
        "bit1_structure": 0,
        "bit2_uniref_eval": 0,
        "bit3_evo_valtest": 0,
    }

    for seq_id, seq, flags in rows:
        if flags < 0 or flags > 0xFFFF:
            raise ValueError(f"holdout_flags must fit in uint16 [0, 65535], got {flags}")
        bucket, digest = shard_bucket(seq_id, num_shards, seed=seed)
        buckets[bucket].append((digest, seq_id, seq, flags))
        if flags:
            flagged_rows += 1
            if flags & BIT_TRROSETTA:
                bit_counts["bit0_trrosetta"] += 1
            if flags & BIT_STRUCTURE:
                bit_counts["bit1_structure"] += 1
            if flags & BIT_UNIREF_EVAL:
                bit_counts["bit2_uniref_eval"] += 1
            if flags & BIT_EVO_VALTEST:
                bit_counts["bit3_evo_valtest"] += 1

    shard_counts: list[int] = []
    for bucket_idx in range(num_shards):
        bucket_rows = buckets[bucket_idx]
        bucket_rows.sort(key=lambda r: (r[0], r[1]))

        table = pa.table(
            {
                "sequence_id": pa.array([r[1] for r in bucket_rows], type=pa.string()),
                "sequence": pa.array([r[2] for r in bucket_rows], type=pa.string()),
                "holdout_flags": pa.array([r[3] for r in bucket_rows], type=pa.uint16()),
            },
            schema=MANIFEST_SCHEMA,
        )
        final_path = out_dir / f"shard-{bucket_idx:05d}.parquet"
        tmp_path = out_dir / f".shard-{bucket_idx:05d}.parquet.tmp.{os.getpid()}"
        try:
            pq.write_table(
                table,
                tmp_path,
                compression="zstd",
                compression_level=3,
                row_group_size=10_000,
            )
            tmp_path.replace(final_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        shard_counts.append(len(bucket_rows))
        buckets[bucket_idx].clear()

    total_rows = len(rows)
    return {
        "total_rows": total_rows,
        "clean_rows": total_rows - flagged_rows,
        "flagged_rows": flagged_rows,
        "flag_bit_counts": bit_counts,
        "num_shards": num_shards,
        "min_rows_per_shard": min(shard_counts),
        "max_rows_per_shard": max(shard_counts),
        "mean_rows_per_shard": round(total_rows / num_shards, 2),
        "out_dir": str(out_dir),
        "seed": seed,
    }


def _load_uniref_train_candidates(
    uniref_train_dir: Path,
) -> tuple[list[tuple[str, str, int]], dict[str, int]]:
    shards = sorted(uniref_train_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No Parquet shards found in {uniref_train_dir}")

    candidates: list[tuple[str, str, int]] = []
    seen_ids: set[str] = set()
    total_scanned = 0
    dropped_invalid = 0
    dropped_dup = 0

    for shard_path in shards:
        schema = pq.read_schema(shard_path)
        cols = ["sequence_id", "sequence"]
        member_col: str | None = None
        for candidate_col in ("n_members", "cluster_size", "members"):
            if candidate_col in schema.names:
                member_col = candidate_col
                cols.append(candidate_col)
                break

        tbl = pq.read_table(shard_path, columns=cols)
        sids = tbl["sequence_id"].to_pylist()
        seqs = tbl["sequence"].to_pylist()
        members_raw = tbl[member_col].to_pylist() if member_col is not None else [1] * len(sids)
        total_scanned += len(sids)

        for sid, raw_seq, mem_val in zip(sids, seqs, members_raw, strict=True):
            if sid is None or raw_seq is None:
                dropped_invalid += 1
                continue
            seq_id = str(sid)
            seq = str(raw_seq).strip().rstrip("*").upper()
            if not is_valid_protein(seq, min_len=MIN_SEQ_LEN, max_len=MAX_SEQ_LEN):
                dropped_invalid += 1
                continue
            if seq_id in seen_ids:
                dropped_dup += 1
                continue
            seen_ids.add(seq_id)

            if isinstance(mem_val, (list, tuple)):
                n_members = max(1, len(mem_val))
            elif mem_val is None:
                n_members = 1
            else:
                n_members = max(1, int(mem_val))
            candidates.append((seq_id, seq, n_members))

    stats = {
        "shards_read": len(shards),
        "total_scanned": total_scanned,
        "kept_candidates": len(candidates),
        "dropped_invalid": dropped_invalid,
        "dropped_dup": dropped_dup,
    }
    return candidates, stats


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 0 OPLM.evo holdout freezer & upfront shuffled manifest builder."
    )
    parser.add_argument(
        "--mode",
        choices=("freeze-and-manifest", "freeze-only"),
        default="freeze-and-manifest",
    )
    parser.add_argument("--trrosetta-test-dir", type=Path, required=True)
    parser.add_argument(
        "--struct-eval-dir",
        type=Path,
        default=Path("/mnt/data/datasets/plm-training-data/structure-evals/2026-10-12"),
    )
    parser.add_argument(
        "--uniref-eval-dir",
        type=Path,
        default=Path("/mnt/data/datasets/plm-training-data/uniref"),
    )
    parser.add_argument(
        "--uniref-train-dir",
        type=Path,
        default=Path("/mnt/data/datasets/plm-training-data/uniref/train"),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--mmseqs-bin",
        type=Path,
        default=Path("/mnt/data/colabfold_db/mmseqs_gpu/bin/mmseqs"),
    )
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--num-shards", type=int, default=354)
    parser.add_argument("--n-val", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Step 0a/0b holdout freeze and shuffled manifest generation."""
    args = _build_arg_parser().parse_args(argv)
    if not args.trrosetta_test_dir.is_dir():
        raise FileNotFoundError(f"trrosetta-test-dir not found: {args.trrosetta_test_dir}")

    holdouts_dir = args.out_dir / "holdouts"
    holdouts_dir.mkdir(parents=True, exist_ok=True)

    a3m_paths = sorted(
        {
            *args.trrosetta_test_dir.rglob("*.a3m"),
            *args.trrosetta_test_dir.rglob("*.a3m.gz"),
        }
    )
    mmseqs_for_linclust = args.mmseqs_bin if args.mmseqs_bin.is_file() else None
    _log(f"Extracting Bit 0 TrRosetta test FASTAs from {len(a3m_paths)} A3M files...")
    bit0_ex_fa, bit0_lf_fa, bit0_stats = extract_trrosetta_test_fastas(
        a3m_paths,
        holdouts_dir,
        mmseqs_bin=mmseqs_for_linclust,
        threads=args.threads,
    )

    _log("Extracting Bit 1 structure-eval and Bit 2 UniRef-eval FASTAs...")
    bit1_fa, bit2_fa, bit12_counts = extract_structure_and_uniref_fastas(
        args.struct_eval_dir,
        args.uniref_eval_dir,
        holdouts_dir,
    )

    summary: dict[str, Any] = {
        "mode": args.mode,
        "seed": args.seed,
        "bit0_stats": bit0_stats,
        "bit12_counts": bit12_counts,
    }

    if args.mode == "freeze-only":
        _atomic_write_text(
            holdouts_dir / "holdout_summary.json",
            json.dumps(summary, indent=2) + "\n",
        )
        _log("Step 0a freeze-only complete.")
        return

    if not args.mmseqs_bin.is_file():
        raise FileNotFoundError(f"mmseqs binary not found: {args.mmseqs_bin}")

    _log(f"Loading UniRef50 train representatives from {args.uniref_train_dir}...")
    candidates, load_stats = _load_uniref_train_candidates(args.uniref_train_dir)
    summary["load_stats"] = load_stats

    tmp_root = Path(tempfile.mkdtemp(prefix="evo_step0_", dir=args.out_dir))
    try:
        candidates_fa = tmp_root / "candidates.fa"
        _write_fasta_records(candidates_fa, ((sid, seq) for sid, seq, _ in candidates))

        _log("Screening candidates against Bit 0 (TrRosetta exemplars + 95%-clustered leaves)...")
        bit0_ex_hits = run_mmseqs_screen(
            args.mmseqs_bin,
            candidates_fa,
            bit0_ex_fa,
            tmp_root,
            min_seq_id=0.30,
            cov=0.50,
            cov_mode=1,
            threads=args.threads,
        )
        bit0_lf_hits = run_mmseqs_screen(
            args.mmseqs_bin,
            candidates_fa,
            bit0_lf_fa,
            tmp_root,
            min_seq_id=0.70,
            cov=0.80,
            cov_mode=0,
            threads=args.threads,
        )
        bit0_hits = bit0_ex_hits | bit0_lf_hits

        _log("Screening candidates against Bit 1 (pdb40/cameo/casp15_16)...")
        bit1_hits = run_mmseqs_screen(
            args.mmseqs_bin,
            candidates_fa,
            bit1_fa,
            tmp_root,
            min_seq_id=0.30,
            cov=0.50,
            cov_mode=1,
            threads=args.threads,
        )

        _log("Screening candidates against Bit 2 (uniref/{eval,test})...")
        bit2_hits = run_mmseqs_screen(
            args.mmseqs_bin,
            candidates_fa,
            bit2_fa,
            tmp_root,
            min_seq_id=0.70,
            cov=0.80,
            cov_mode=0,
            threads=args.threads,
        )

        pre_flagged = bit0_hits | bit1_hits | bit2_hits
        clean_for_bit3 = [row for row in candidates if row[0] not in pre_flagged]

        _log(
            f"Selecting stratified Bit 3 val={args.n_val} / test={args.n_test} from "
            f"{len(clean_for_bit3):,} clean clusters..."
        )
        val_rows, test_rows = select_bit3_valtest(
            clean_for_bit3,
            n_val=args.n_val,
            n_test=args.n_test,
            seed=args.seed,
        )
        bit3_val_fa = holdouts_dir / "bit3_evo_val.fa"
        bit3_test_fa = holdouts_dir / "bit3_evo_test.fa"
        _write_fasta_records(bit3_val_fa, val_rows)
        _write_fasta_records(bit3_test_fa, test_rows)

        bit3_split = {
            "val": [seq_id for seq_id, _ in val_rows],
            "test": [seq_id for seq_id, _ in test_rows],
        }
        _atomic_write_text(
            holdouts_dir / "bit3_split.json",
            json.dumps(bit3_split, indent=2) + "\n",
        )

        _log("Screening candidates against Bit 3 (evo val/test)...")
        bit3_val_hits = run_mmseqs_screen(
            args.mmseqs_bin,
            candidates_fa,
            bit3_val_fa,
            tmp_root,
            min_seq_id=0.30,
            cov=0.50,
            cov_mode=1,
            threads=args.threads,
        )
        bit3_test_hits = run_mmseqs_screen(
            args.mmseqs_bin,
            candidates_fa,
            bit3_test_fa,
            tmp_root,
            min_seq_id=0.30,
            cov=0.50,
            cov_mode=1,
            threads=args.threads,
        )
        reserved_bit3 = set(bit3_split["val"]) | set(bit3_split["test"])
        bit3_hits = bit3_val_hits | bit3_test_hits | reserved_bit3

        flags = accumulate_holdout_flags(
            [row[0] for row in candidates],
            {
                BIT_TRROSETTA: bit0_hits,
                BIT_STRUCTURE: bit1_hits,
                BIT_UNIREF_EVAL: bit2_hits,
                BIT_EVO_VALTEST: bit3_hits,
            },
        )
        manifest_rows = [
            (seq_id, seq, flag) for (seq_id, seq, _), flag in zip(candidates, flags, strict=True)
        ]

        manifest_dir = args.out_dir / ".work" / "manifest"
        _log(f"Writing {len(manifest_rows):,} rows to {args.num_shards} shuffled shards...")
        manifest_summary = write_shuffled_manifest(
            manifest_rows,
            manifest_dir,
            num_shards=args.num_shards,
            seed=args.seed,
        )

        summary["screen_hits"] = {
            "bit0_exemplars": len(bit0_ex_hits),
            "bit0_leaves95": len(bit0_lf_hits),
            "bit0_union": len(bit0_hits),
            "bit1_structure": len(bit1_hits),
            "bit2_uniref_eval": len(bit2_hits),
            "bit3_val_hits": len(bit3_val_hits),
            "bit3_test_hits": len(bit3_test_hits),
            "bit3_reserved": len(reserved_bit3),
            "bit3_union": len(bit3_hits),
        }
        summary["manifest_summary"] = manifest_summary
        _atomic_write_text(
            holdouts_dir / "holdout_summary.json",
            json.dumps(summary, indent=2) + "\n",
        )
        _log("Step 0a/0b freeze-and-manifest complete.")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
