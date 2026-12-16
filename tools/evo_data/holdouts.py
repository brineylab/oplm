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
    from collections.abc import Iterable, Iterator, Mapping, Sequence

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


def parse_pdb_seqres_chains(text: str) -> list[tuple[str, str]]:
    """Parse protein chains separately from PDB ``SEQRES`` records, or ``ATOM`` C-alpha."""
    has_seqres = False
    seqres_chains: dict[str, list[str]] = {}
    for line in text.splitlines():
        if line.startswith("SEQRES"):
            has_seqres = True
            chain_id = line[11].strip() if len(line) > 11 else ""
            seqres_chains.setdefault(chain_id or "0", []).extend(line[19:].split())
    if has_seqres:
        return [
            (cid, "".join(AA3_TO_1.get(res, "X") for res in residues))
            for cid, residues in seqres_chains.items()
            if any(res in AA3_TO_1 for res in residues)
        ]

    seen_res: set[tuple[str, str]] = set()
    atom_chains: dict[str, list[str]] = {}
    for line in text.splitlines():
        if not line.startswith("ATOM  ") or len(line) < 27:
            continue
        if line[12:16].strip() != "CA":
            continue
        chain_id = line[21].strip() or "0"
        res_seq = line[22:27]
        key = (chain_id, res_seq)
        if key in seen_res:
            continue
        seen_res.add(key)
        res_name = line[17:20].strip()
        atom_chains.setdefault(chain_id, []).append(res_name)
    return [
        (cid, "".join(AA3_TO_1.get(res, "X") for res in residues))
        for cid, residues in atom_chains.items()
        if any(res in AA3_TO_1 for res in residues)
    ]


def _clean_cif_one_letter(raw: str) -> str:
    cleaned = _PAREN_MONOMER_RE.sub("X", raw)
    return "".join(ch for ch in cleaned.upper() if ch.isalpha())


def _iter_cif_tokens(text: str) -> Iterator[tuple[str, bool]]:
    """Yield ``(token, is_bare)`` pairs from mmCIF/STAR text.

    ``is_bare`` is True only for unquoted, non-multiline tokens so quoted values or
    ``;``-delimited multiline strings are never mistaken for CIF keywords or tags.
    """
    lines = text.splitlines()
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i]
        if line.startswith(";"):
            chunks = [line[1:]]
            i += 1
            while i < n and not lines[i].startswith(";"):
                chunks.append(lines[i])
                i += 1
            if i < n:
                i += 1
            yield "\n".join(chunks), False
            continue

        j = 0
        m = len(line)
        while j < m:
            ch = line[j]
            if ch.isspace():
                j += 1
                continue
            if ch == "#":
                break
            if ch in ("'", '"'):
                quote = ch
                j += 1
                start = j
                while j < m:
                    if line[j] == quote and (j + 1 == m or line[j + 1].isspace()):
                        break
                    j += 1
                yield line[start:j], False
                if j < m:
                    j += 1
            else:
                start = j
                while j < m and not line[j].isspace():
                    j += 1
                yield line[start:j], True
        i += 1


def _is_cif_delimiter(tok: str, is_bare: bool) -> bool:
    if not is_bare:
        return False
    lower = tok.lower()
    return (
        lower == "loop_"
        or tok.startswith("_")
        or lower.startswith(("data_", "save_", "stop_", "global_"))
    )


def parse_mmcif_chains(text: str) -> list[tuple[str, str]]:
    """Parse protein entity chains from mmCIF ``_entity_poly`` or ``_entity_poly_seq``."""
    tokens = list(_iter_cif_tokens(text))
    n = len(tokens)
    i = 0

    poly_chains: list[tuple[str, str]] = []
    poly_seq_entities: dict[str, list[str]] = {}
    seen_poly_seq_pos: set[tuple[str, str]] = set()
    single_tags: dict[str, str] = {}

    can_tag = "_entity_poly.pdbx_seq_one_letter_code_can"
    raw_tag = "_entity_poly.pdbx_seq_one_letter_code"

    while i < n:
        tok, is_bare = tokens[i]
        if is_bare and tok.lower() == "loop_":
            i += 1
            headers: list[str] = []
            while i < n and tokens[i][1] and tokens[i][0].startswith("_"):
                headers.append(tokens[i][0])
                i += 1
            values: list[str] = []
            while i < n and not _is_cif_delimiter(tokens[i][0], tokens[i][1]):
                values.append(tokens[i][0])
                i += 1

            ncols = len(headers)
            if ncols > 0 and (can_tag in headers or raw_tag in headers):
                can_idx = headers.index(can_tag) if can_tag in headers else None
                raw_idx = headers.index(raw_tag) if raw_tag in headers else None
                type_idx = (
                    headers.index("_entity_poly.type") if "_entity_poly.type" in headers else None
                )
                ent_idx = (
                    headers.index("_entity_poly.entity_id")
                    if "_entity_poly.entity_id" in headers
                    else None
                )
                strand_idx = (
                    headers.index("_entity_poly.pdbx_strand_id")
                    if "_entity_poly.pdbx_strand_id" in headers
                    else None
                )
                for row_start in range(0, len(values) - ncols + 1, ncols):
                    row = values[row_start : row_start + ncols]
                    if type_idx is not None and not row[type_idx].lower().startswith("polypeptide"):
                        continue
                    raw_seq = ""
                    if can_idx is not None and row[can_idx] not in ("?", "."):
                        raw_seq = row[can_idx]
                    elif raw_idx is not None and row[raw_idx] not in ("?", "."):
                        raw_seq = row[raw_idx]
                    seq = _clean_cif_one_letter(raw_seq)
                    if not seq:
                        continue
                    cid = ""
                    if ent_idx is not None and row[ent_idx] not in ("?", "."):
                        cid = row[ent_idx]
                    elif strand_idx is not None and row[strand_idx] not in ("?", "."):
                        cid = row[strand_idx]
                    else:
                        cid = str(len(poly_chains))
                    poly_chains.append((cid, seq))
            elif ncols > 0 and "_entity_poly_seq.mon_id" in headers:
                mon_idx = headers.index("_entity_poly_seq.mon_id")
                ent_idx = (
                    headers.index("_entity_poly_seq.entity_id")
                    if "_entity_poly_seq.entity_id" in headers
                    else None
                )
                num_idx = (
                    headers.index("_entity_poly_seq.num")
                    if "_entity_poly_seq.num" in headers
                    else None
                )
                for row_start in range(0, len(values) - ncols + 1, ncols):
                    row = values[row_start : row_start + ncols]
                    eid = row[ent_idx] if ent_idx is not None else "1"
                    if num_idx is not None:
                        pos_key = (eid, row[num_idx])
                        if pos_key in seen_poly_seq_pos:
                            continue
                        seen_poly_seq_pos.add(pos_key)
                    poly_seq_entities.setdefault(eid, []).append(row[mon_idx])
            continue

        if (
            is_bare
            and tok.startswith("_")
            and i + 1 < n
            and not _is_cif_delimiter(tokens[i + 1][0], tokens[i + 1][1])
        ):
            single_tags[tok] = tokens[i + 1][0]
            i += 2
            continue
        i += 1

    if poly_chains:
        return poly_chains

    if can_tag in single_tags or raw_tag in single_tags:
        poly_type = single_tags.get("_entity_poly.type")
        if poly_type is None or poly_type.lower().startswith("polypeptide"):
            raw_seq = single_tags.get(can_tag, "")
            if raw_seq in ("", "?", "."):
                raw_seq = single_tags.get(raw_tag, "")
            if raw_seq not in ("", "?", "."):
                seq = _clean_cif_one_letter(raw_seq)
                if seq:
                    eid = single_tags.get("_entity_poly.entity_id", "1")
                    if eid in ("?", "."):
                        eid = single_tags.get("_entity_poly.pdbx_strand_id", "1")
                    return [(eid, seq)]

    return [
        (eid, "".join(AA3_TO_1.get(res, "X") for res in mons))
        for eid, mons in poly_seq_entities.items()
        if any(res in AA3_TO_1 for res in mons)
    ]


def _parse_structure_chains(filename: str, text: str) -> list[tuple[str, str]]:
    lower = filename.lower()
    if lower.endswith(".pdb"):
        return parse_pdb_seqres_chains(text)
    if lower.endswith((".cif", ".mmcif")):
        return parse_mmcif_chains(text)
    return []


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


def run_mmseqs_screen_grouped(
    mmseqs_bin: Path,
    query_fa: Path,
    target_fastas: Mapping[str, Path],
    tmp_dir: Path,
    *,
    min_seq_id: float,
    cov: float,
    cov_mode: int,
    threads: int,
    sensitivity: float = 5.7,
    query_db: Path | None = None,
    max_seqs: int = 1000,
) -> dict[str, set[str]]:
    """Run one combined MMseqs2 screen across multiple target FASTAs sharing thresholds.

    Each target header is prefixed with ``{group_idx}|`` in a combined temporary FASTA so
    hits are attributed back to their exact originating target file key. When ``query_db``
    is provided, the prebuilt MMseqs2 query database is reused directly.

    Args:
        mmseqs_bin: Path to the ``mmseqs`` executable.
        query_fa: Query FASTA path (checked for non-emptiness if ``query_db`` is ``None``).
        target_fastas: Mapping from logical key (e.g. filename) to target FASTA path.
        tmp_dir: Scratch directory for temporary MMseqs2 databases and intermediate files.
        min_seq_id: Minimum sequence identity threshold passed to ``--min-seq-id``.
        cov: Coverage threshold passed to ``-c``.
        cov_mode: MMseqs2 coverage mode passed to ``--cov-mode``.
        threads: Number of CPU threads for ``search`` and ``convertalis``.
        sensitivity: MMseqs2 search sensitivity passed to ``-s``.
        query_db: Optional prebuilt MMseqs2 query database to reuse across screen groups.
        max_seqs: Maximum target hits retained per query (``--max-seqs``).

    Returns:
        Mapping from each key in ``target_fastas`` to its set of hit query sequence IDs.
    """
    hits_by_key: dict[str, set[str]] = {key: set() for key in target_fastas}
    if not target_fastas:
        return hits_by_key
    if query_db is None and not _fasta_has_records(query_fa):
        return hits_by_key
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    if not (0.0 <= min_seq_id <= 1.0):
        raise ValueError(f"min_seq_id must be in [0, 1], got {min_seq_id}")
    if not (0.0 <= cov <= 1.0):
        raise ValueError(f"cov must be in [0, 1], got {cov}")
    if max_seqs < 1:
        raise ValueError(f"max_seqs must be >= 1, got {max_seqs}")

    tmp_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="mmseqs_group_", dir=tmp_dir))
    try:
        combined_target_fa = work_dir / "combined_targets.fa"
        idx_to_key: dict[str, str] = {}
        n_target_records = 0
        with combined_target_fa.open("w", encoding="utf-8") as out_fh:
            for idx, (key, target_fa) in enumerate(target_fastas.items()):
                prefix = str(idx)
                idx_to_key[prefix] = key
                if not target_fa.is_file():
                    continue
                with target_fa.open("r", encoding="utf-8", errors="replace") as in_fh:
                    for raw_line in in_fh:
                        stripped = raw_line.strip()
                        if not stripped:
                            continue
                        if stripped.startswith(">"):
                            rec_id = stripped[1:].split(None, 1)[0]
                            if not rec_id:
                                rec_id = f"rec{n_target_records}"
                            out_fh.write(f">{prefix}|{rec_id}\n")
                            n_target_records += 1
                        else:
                            out_fh.write(f"{stripped}\n")

        if n_target_records == 0:
            return hits_by_key

        effective_query_db = query_db if query_db is not None else (work_dir / "query_db")
        target_db = work_dir / "target_db"
        res_db = work_dir / "res_db"
        mm_tmp = work_dir / "mm_tmp"
        res_tsv = work_dir / "hits.tsv"

        cmds: list[list[str]] = []
        if query_db is None:
            cmds.append([str(mmseqs_bin), "createdb", str(query_fa), str(effective_query_db)])
        cmds.extend(
            [
                [str(mmseqs_bin), "createdb", str(combined_target_fa), str(target_db)],
                [
                    str(mmseqs_bin),
                    "search",
                    str(effective_query_db),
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
                    "--max-seqs",
                    str(max_seqs),
                    "--db-load-mode",
                    "0",
                    "--threads",
                    str(threads),
                ],
                [
                    str(mmseqs_bin),
                    "convertalis",
                    str(effective_query_db),
                    str(target_db),
                    str(res_db),
                    str(res_tsv),
                    "--format-output",
                    "query,target",
                    "--threads",
                    str(threads),
                ],
            ]
        )
        for cmd in cmds:
            subprocess.run(cmd, check=True)

        if res_tsv.is_file():
            with res_tsv.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    parts = stripped.split("\t", 1)
                    if len(parts) != 2:
                        continue
                    query_id, target_id = parts
                    if not query_id or "|" not in target_id:
                        continue
                    prefix = target_id.split("|", 1)[0]
                    key = idx_to_key.get(prefix)
                    if key is not None:
                        hits_by_key[key].add(query_id)
        return hits_by_key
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
    if not a3m_paths:
        raise ValueError("No TrRosetta test .a3m or .a3m.gz files provided")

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

    if not exemplar_records:
        raise ValueError("No TrRosetta test exemplar sequences extracted from A3M files")

    n_exemplars = _write_fasta_records(exemplars_fa, exemplar_records)
    if n_exemplars == 0:
        raise ValueError("No TrRosetta test exemplar sequences written")

    linclust_used = bool(unique_leaves and mmseqs_bin is not None)
    if not linclust_used:
        n_leaves95 = _write_fasta_records(leaves95_fa, unique_leaves)
    else:
        assert mmseqs_bin is not None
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

    if n_leaves95 == 0:
        raise ValueError("No TrRosetta test leaf sequences written")

    stats: dict[str, int] = {
        "a3m_files": len(a3m_paths),
        "exemplars": n_exemplars,
        "leaves_raw": leaves_raw,
        "leaves_unique": len(unique_leaves),
        "leaves_95": n_leaves95,
        "linclust_used": linclust_used,
    }
    return exemplars_fa, leaves95_fa, stats


def _iter_structure_split_records(struct_eval_dir: Path, split: str) -> Iterable[tuple[str, str]]:
    split_dir = struct_eval_dir / split
    if split_dir.is_dir():
        files = sorted(
            p for p in split_dir.rglob("*") if p.is_file() and p.suffix.lower() in _STRUCTURE_EXTS
        )
        if files:
            for p in files:
                rel_stem = "_".join(p.relative_to(split_dir).with_suffix("").parts)
                chains = _parse_structure_chains(
                    p.name, p.read_text(encoding="utf-8", errors="replace")
                )
                for cid, seq in chains:
                    yield f"{split}__{rel_stem}__{cid}", seq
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
                chains = _parse_structure_chains(member.name, text)
                stem = Path(member.name).stem
                for cid, seq in chains:
                    yield f"{split}__{stem}__{cid}", seq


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
    if not struct_eval_dir.is_dir():
        raise FileNotFoundError(f"struct-eval-dir not found: {struct_eval_dir}")
    if not uniref_root.is_dir():
        raise FileNotFoundError(f"uniref-eval-dir not found: {uniref_root}")

    out_dir.mkdir(parents=True, exist_ok=True)
    bit1_fa = out_dir / "bit1_struct.fa"
    bit2_fa = out_dir / "bit2_uniref.fa"

    counts: dict[str, int] = {}
    bit1_records: list[tuple[str, str]] = []
    manifest_pq = struct_eval_dir / "manifest.parquet"
    if manifest_pq.is_file():
        tbl = pq.read_table(manifest_pq)
        cols = set(tbl.column_names)
        if "sequence" not in cols:
            raise ValueError(f"{manifest_pq} is missing required 'sequence' column")
        set_col = tbl["set"].to_pylist() if "set" in cols else ["struct"] * tbl.num_rows
        name_col = tbl["name"].to_pylist() if "name" in cols else [None] * tbl.num_rows
        seq_col = tbl["sequence"].to_pylist()
        seen_seqs: set[str] = set()
        for idx, (split_val, name_val, raw_seq) in enumerate(
            zip(set_col, name_col, seq_col, strict=True)
        ):
            if raw_seq is None:
                continue
            seq = str(raw_seq).strip().rstrip("*").upper()
            if not seq:
                continue
            split_key = str(split_val) if split_val is not None else "struct"
            counts[split_key] = counts.get(split_key, 0) + 1
            if seq in seen_seqs:
                continue
            seen_seqs.add(seq)
            rec_name = str(name_val).strip() if name_val else f"{idx}"
            bit1_records.append((f"{split_key}__{rec_name}", seq))
    else:
        seen_seqs = set()
        for split in ("casp15_16", "cameo", "cameo_256", "pdb40", "pdb40_2048", "pdb40_256"):
            split_recs = list(_iter_structure_split_records(struct_eval_dir, split))
            if split in ("casp15_16", "cameo", "pdb40") or split_recs:
                counts[split] = len(split_recs)
            for rec_id, seq in split_recs:
                if seq in seen_seqs:
                    continue
                seen_seqs.add(seq)
                bit1_records.append((rec_id, seq))
    counts["bit1_total"] = _write_fasta_records(bit1_fa, bit1_records)
    if counts["bit1_total"] == 0:
        raise ValueError(f"No structure sequences extracted from {struct_eval_dir}")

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
    if counts["bit2_total"] == 0:
        raise ValueError(f"No UniRef eval/test sequences extracted from {uniref_root}")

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
    strata: list[list[tuple[str, int]]] = [[] for _ in range(9)]
    unique_count = 0
    for idx, (seq_id, seq, n_members) in enumerate(clean_rows):
        if seq_id in seen_ids:
            continue
        seen_ids.add(seq_id)
        unique_count += 1
        strata[_stratum_index(len(seq), n_members)].append((seq_id, idx))
    seen_ids.clear()

    total_needed = n_val + n_test
    if total_needed > unique_count:
        raise ValueError(
            f"Requested n_val + n_test ({total_needed}) exceeds available clean_rows "
            f"({unique_count})"
        )
    if total_needed == 0:
        return [], []

    rng = random.Random(seed)
    for bucket in strata:
        bucket.sort(key=lambda item: item[0])
        rng.shuffle(bucket)

    picked_by_stratum: list[list[tuple[str, int]]] = [[] for _ in range(9)]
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
    strata.clear()

    ordered = [item for bucket in picked_by_stratum for item in bucket]
    val: list[tuple[str, str]] = []
    test: list[tuple[str, str]] = []
    val_assigned = 0
    for pos, (seq_id, row_idx) in enumerate(ordered):
        target_val = ((pos + 1) * n_val) // total_needed
        pair = (seq_id, clean_rows[row_idx][1])
        if val_assigned < target_val:
            val.append(pair)
            val_assigned += 1
        else:
            test.append(pair)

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
    buckets: list[list[tuple[bytes, int]]] = [[] for _ in range(num_shards)]

    flagged_rows = 0
    bit_counts = {
        "bit0_trrosetta": 0,
        "bit1_structure": 0,
        "bit2_uniref_eval": 0,
        "bit3_evo_valtest": 0,
    }

    for idx, (seq_id, _seq, flags) in enumerate(rows):
        if flags < 0 or flags > 0xFFFF:
            raise ValueError(f"holdout_flags must fit in uint16 [0, 65535], got {flags}")
        bucket, digest = shard_bucket(seq_id, num_shards, seed=seed)
        buckets[bucket].append((digest, idx))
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
        bucket_refs = buckets[bucket_idx]
        bucket_refs.sort(key=lambda r: (r[0], rows[r[1]][0]))

        table = pa.table(
            {
                "sequence_id": pa.array([rows[r[1]][0] for r in bucket_refs], type=pa.string()),
                "sequence": pa.array([rows[r[1]][1] for r in bucket_refs], type=pa.string()),
                "holdout_flags": pa.array([rows[r[1]][2] for r in bucket_refs], type=pa.uint16()),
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

        shard_counts.append(len(bucket_refs))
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
    if not args.struct_eval_dir.is_dir():
        raise FileNotFoundError(f"struct-eval-dir not found: {args.struct_eval_dir}")
    if not args.uniref_eval_dir.is_dir():
        raise FileNotFoundError(f"uniref-eval-dir not found: {args.uniref_eval_dir}")

    if args.mode == "freeze-and-manifest":
        if not args.mmseqs_bin.is_file():
            raise FileNotFoundError(f"mmseqs binary not found: {args.mmseqs_bin}")
        if not args.uniref_train_dir.is_dir():
            raise FileNotFoundError(f"uniref-train-dir not found: {args.uniref_train_dir}")
        mmseqs_for_linclust: Path | None = args.mmseqs_bin
    elif args.mmseqs_bin.is_file():
        mmseqs_for_linclust = args.mmseqs_bin
    else:
        _log(
            f"WARN: mmseqs binary not found at {args.mmseqs_bin}; falling back to "
            "exact-sequence deduplication for bit0_leaves95.fa"
        )
        mmseqs_for_linclust = None

    holdouts_dir = args.out_dir / "holdouts"
    holdouts_dir.mkdir(parents=True, exist_ok=True)

    a3m_paths = sorted(
        {
            *args.trrosetta_test_dir.rglob("*.a3m"),
            *args.trrosetta_test_dir.rglob("*.a3m.gz"),
        }
    )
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
        del clean_for_bit3
        bit3_val_fa = holdouts_dir / "bit3_evo_val.fa"
        bit3_test_fa = holdouts_dir / "bit3_evo_test.fa"
        bit3_all_fa = tmp_root / "bit3_evo_all.fa"
        _write_fasta_records(bit3_val_fa, val_rows)
        _write_fasta_records(bit3_test_fa, test_rows)
        _write_fasta_records(bit3_all_fa, [*val_rows, *test_rows])

        bit3_split = {
            "val": [seq_id for seq_id, _ in val_rows],
            "test": [seq_id for seq_id, _ in test_rows],
        }
        del val_rows, test_rows
        _atomic_write_text(
            holdouts_dir / "bit3_split.json",
            json.dumps(bit3_split, indent=2) + "\n",
        )

        _log("Screening candidates against Bit 3 (evo val+test combined)...")
        bit3_screen_hits = run_mmseqs_screen(
            args.mmseqs_bin,
            candidates_fa,
            bit3_all_fa,
            tmp_root,
            min_seq_id=0.30,
            cov=0.50,
            cov_mode=1,
            threads=args.threads,
        )
        reserved_bit3 = set(bit3_split["val"]) | set(bit3_split["test"])
        bit3_hits = bit3_screen_hits | reserved_bit3

        summary["screen_hits"] = {
            "bit0_exemplars": len(bit0_ex_hits),
            "bit0_leaves95": len(bit0_lf_hits),
            "bit0_union": len(bit0_hits),
            "bit1_structure": len(bit1_hits),
            "bit2_uniref_eval": len(bit2_hits),
            "bit3_screen_hits": len(bit3_screen_hits),
            "bit3_reserved": len(reserved_bit3),
            "bit3_union": len(bit3_hits),
        }

        flags = accumulate_holdout_flags(
            [row[0] for row in candidates],
            {
                BIT_TRROSETTA: bit0_hits,
                BIT_STRUCTURE: bit1_hits,
                BIT_UNIREF_EVAL: bit2_hits,
                BIT_EVO_VALTEST: bit3_hits,
            },
        )
        del (
            bit0_ex_hits,
            bit0_lf_hits,
            bit0_hits,
            bit1_hits,
            bit2_hits,
            bit3_screen_hits,
            bit3_hits,
            reserved_bit3,
            pre_flagged,
        )

        manifest_rows = [
            (seq_id, seq, flag) for (seq_id, seq, _), flag in zip(candidates, flags, strict=True)
        ]
        candidates.clear()
        del candidates, flags

        manifest_dir = args.out_dir / ".work" / "manifest"
        _log(f"Writing {len(manifest_rows):,} rows to {args.num_shards} shuffled shards...")
        manifest_summary = write_shuffled_manifest(
            manifest_rows,
            manifest_dir,
            num_shards=args.num_shards,
            seed=args.seed,
        )
        del manifest_rows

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
