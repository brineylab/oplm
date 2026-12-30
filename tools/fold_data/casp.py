"""Convert official CASP15/16 domain tarballs into a ``STRUCTURE_SCHEMA`` v2 eval shard."""

from __future__ import annotations

import datetime
import json
import math
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pyarrow.parquet as pq

from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.complex import (
    complex_to_row,
    protein_complex_from_sequences,
    rows_to_table,
)
from oplm.fold.data.vocab import PROTEIN_1TO3

_DOMAIN_FILE_RE = re.compile(r"^(T\d+(?:s\d+)?)(?:v(\d+))?-(D\d+)(?:_v(\d+))?$", re.IGNORECASE)
_STANDARD_AA: frozenset[str] = frozenset(PROTEIN_1TO3) - {"X"}
_HYDROGEN_SYMBOLS: frozenset[str] = frozenset({"H", "D", "T"})
_MIN_LEN = 50
_MAX_LEN = 1024
_LONG_RANGE_MIN_SEQ_SEP = 24
_LONG_RANGE_CB_CUTOFF = 8.0
_ROW_GROUP_SIZE = 512

_CASP_SOURCES: tuple[tuple[str, str, str], ...] = (
    ("casp15", "casp15.seq.txt", "casp15.targets.TS-domains.public_12.20.2022.tar.gz"),
    ("casp16", "casp16.T1.seq.txt", "casp16.targets_monomer_trimmed2domains.tgz"),
)


@dataclass(frozen=True, slots=True)
class _DomainCandidate:
    dataset: str
    canonical_target: str
    domain: str
    version: int
    is_alias: int
    file_name: str
    member_name: str
    pdb_bytes: bytes


def _canonical_casp_target(raw_target: str, dataset: str) -> str:
    target = raw_target[0].upper() + raw_target[1:].lower()
    if dataset == "casp16" and re.match(r"^T[02]\d{3}", target):
        return "T1" + target[2:]
    return target


def _parse_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    current_id: str | None = None
    chunks: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_id is not None and chunks:
                seqs[current_id] = "".join(chunks).upper()
            header = line[1:].strip().split()[0]
            current_id = header[0].upper() + header[1:].lower() if header else None
            chunks = []
        elif current_id is not None:
            chunks.append(line)
    if current_id is not None and chunks:
        seqs[current_id] = "".join(chunks).upper()
    return seqs


def _lookup_sequence(
    seqs: dict[str, str],
    canonical_target: str,
    raw_target: str,
) -> str | None:
    if canonical_target in seqs:
        return seqs[canonical_target]
    if raw_target in seqs:
        return seqs[raw_target]
    base = re.sub(r"v\d+$", "", canonical_target)
    return seqs.get(base)


def _resolve_pdb_residue_atoms(res: gemmi.Residue) -> dict[str, tuple[float, float, float]]:
    chosen: dict[str, tuple[float, float, float]] = {}
    best_key: dict[str, tuple[float, str]] = {}
    for atom in res:
        sym = atom.element.name.upper()
        if sym in _HYDROGEN_SYMBOLS or int(atom.element.atomic_number) == 1 or atom.is_hydrogen():
            continue
        name = atom.name.strip().upper()
        if not name:
            continue
        x, y, z = float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)
        occ = float(atom.occ)
        if not (
            math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(z)
            and math.isfinite(occ)
            and occ > 0.0
        ):
            continue
        alt = "" if atom.altloc in ("\x00", " ", ".") else str(atom.altloc).upper()
        key = (-occ, alt)
        if name not in best_key or key < best_key[name]:
            best_key[name] = key
            chosen[name] = (x, y, z)
    return chosen


def _count_long_range_contacts(cb_pts: list[tuple[int, np.ndarray]]) -> int:
    if len(cb_pts) < 2:
        return 0
    res_idx = np.asarray([p[0] for p in cb_pts], dtype=np.int32)
    xyz = np.stack([p[1] for p in cb_pts], axis=0)
    cutoff2 = _LONG_RANGE_CB_CUTOFF * _LONG_RANGE_CB_CUTOFF
    count = 0
    for i in range(len(cb_pts) - 1):
        mask = (res_idx[i + 1 :] - res_idx[i]) >= _LONG_RANGE_MIN_SEQ_SEP
        if not np.any(mask):
            continue
        diff = xyz[i + 1 :][mask] - xyz[i]
        count += int(np.sum(np.sum(diff * diff, axis=-1) < cutoff2))
    return count


def _virtual_cb(
    aa_letter: str,
    obs: dict[str, tuple[float, float, float]],
) -> np.ndarray | None:
    if "CB" in obs:
        return np.asarray(obs["CB"], dtype=np.float64)
    if aa_letter == "G" and "CA" in obs:
        return np.asarray(obs["CA"], dtype=np.float64)
    if "N" in obs and "CA" in obs and "C" in obs:
        n_xyz = np.asarray(obs["N"], dtype=np.float64)
        ca_xyz = np.asarray(obs["CA"], dtype=np.float64)
        c_xyz = np.asarray(obs["C"], dtype=np.float64)
        b = ca_xyz - n_xyz
        c = c_xyz - ca_xyz
        a = np.cross(b, c)
        return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + ca_xyz
    return None


def _build_domain_row(
    cand: _DomainCandidate,
    seq: str,
    conformers: ReferenceConformers,
) -> dict[str, object] | str:
    if not (_MIN_LEN <= len(seq) <= _MAX_LEN):
        return "length"
    if not set(seq).issubset(_STANDARD_AA):
        return "non_standard"

    st = gemmi.read_pdb_string(cand.pdb_bytes.decode("utf-8", errors="replace"))
    if len(st) == 0 or len(st[0]) == 0:
        return "empty"

    obs_by_res_idx: dict[int, dict[str, tuple[float, float, float]]] = {}
    for chain in st[0]:
        for res in chain:
            if res.het_flag == "H":
                continue
            if str(res.seqid.icode).strip():
                continue
            if res.seqid.num is None:
                continue
            res_idx = int(res.seqid.num) - 1
            if not (0 <= res_idx < len(seq)):
                continue
            if res.name.strip().upper() != PROTEIN_1TO3[seq[res_idx]]:
                continue
            atoms = _resolve_pdb_residue_atoms(res)
            if atoms:
                obs_by_res_idx.setdefault(res_idx, atoms)

    offsets: list[int] = []
    total_atoms = 0
    for aa in seq:
        offsets.append(total_atoms)
        total_atoms += conformers[PROTEIN_1TO3[aa]].num_atoms

    coords = np.zeros((total_atoms, 3), dtype=np.float32)
    resolved = np.zeros(total_atoms, dtype=np.bool_)
    cb_pts: list[tuple[int, np.ndarray]] = []
    for res_idx, aa in enumerate(seq):
        obs = obs_by_res_idx.get(res_idx)
        if not obs:
            continue
        tmpl = conformers[PROTEIN_1TO3[aa]]
        base = offsets[res_idx]
        for local_i, atom_name in enumerate(tmpl.atoms):
            xyz = obs.get(atom_name.upper())
            if xyz is not None:
                coords[base + local_i] = xyz
                resolved[base + local_i] = True
        cb = _virtual_cb(aa, obs)
        if cb is not None:
            cb_pts.append((res_idx, cb))

    if not cb_pts:
        return "contacts"
    n_contacts = _count_long_range_contacts(cb_pts)
    if n_contacts < len(cb_pts) / 5.0:
        return "contacts"

    entry_id = f"{cand.dataset}_{cand.canonical_target}_{cand.domain}"
    cpx = protein_complex_from_sequences(
        id=entry_id,
        chain_ids=["A"],
        sequences=[seq],
        atom_coords=coords,
        atom_resolved=resolved,
        conformers=conformers,
    )
    return complex_to_row(cpx)


def build_casp15_16_eval(casp_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Build a canonical 1-token-per-residue CASP15/16 Parquet shard readable by ``load_targets``.

    Follows ``docs/data.md`` (*Structure evaluation sets*): excludes combined multi-domain units,
    maps CASP16 ``T2xxx``/``T0xxx`` aliases to ``T1xxx``, keeps the lowest version per
    ``(target, domain)``, enforces length ``50..1024`` aa, standard residues only, and at least
    ``L/5`` long-range virtual CB contacts (``|i - j| >= 24``, ``< 8 A``).
    """
    present: list[tuple[str, Path, Path]] = []
    for dataset, seq_name, tar_name in _CASP_SOURCES:
        seq_path = casp_dir / seq_name
        tar_path = casp_dir / tar_name
        if seq_path.is_file() or tar_path.is_file():
            if not (seq_path.is_file() and tar_path.is_file()):
                raise FileNotFoundError(
                    f"Incomplete {dataset} inputs in {casp_dir}: "
                    f"need both {seq_name} and {tar_name}"
                )
            present.append((dataset, seq_path, tar_path))
    if not present:
        raise FileNotFoundError(f"No CASP15/16 sequence/tarball pairs found in {casp_dir}")

    conformers = ReferenceConformers.load()
    skipped: dict[str, int] = {}
    total_candidates = 0
    duplicate_count = 0
    selected_entries: list[tuple[_DomainCandidate, str]] = []

    for dataset, seq_path, tar_path in present:
        seqs = _parse_fasta(seq_path)
        by_key: dict[tuple[str, str], list[tuple[_DomainCandidate, str]]] = {}
        with tarfile.open(tar_path, "r:*") as tf:
            members = sorted(
                (m for m in tf.getmembers() if m.isfile()),
                key=lambda m: m.name,
            )
            for member in members:
                fname = Path(member.name).name
                if not fname.lower().endswith(".pdb"):
                    continue
                total_candidates += 1
                stem = fname[:-4]
                match = _DOMAIN_FILE_RE.match(stem)
                if match is None:
                    skipped["combined"] = skipped.get("combined", 0) + 1
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                raw_target = match.group(1)[0].upper() + match.group(1)[1:].lower()
                canonical_target = _canonical_casp_target(raw_target, dataset)
                ver_s = match.group(2) or match.group(4)
                version = int(ver_s) if ver_s is not None else 0
                domain = match.group(3).upper()
                is_alias = 0 if raw_target.startswith("T1") else 1
                cand = _DomainCandidate(
                    dataset=dataset,
                    canonical_target=canonical_target,
                    domain=domain,
                    version=version,
                    is_alias=is_alias,
                    file_name=fname,
                    member_name=member.name,
                    pdb_bytes=fh.read(),
                )
                by_key.setdefault((canonical_target, domain), []).append((cand, raw_target))

        for key in sorted(by_key):
            group = sorted(
                by_key[key],
                key=lambda item: (item[0].version, item[0].is_alias, item[0].file_name),
            )
            if len(group) > 1:
                duplicate_count += len(group) - 1
            best_cand, best_raw = group[0]
            seq = _lookup_sequence(seqs, best_cand.canonical_target, best_raw)
            if seq is None:
                skipped["missing_sequence"] = skipped.get("missing_sequence", 0) + 1
                continue
            selected_entries.append((best_cand, seq))

    rows: list[dict[str, object]] = []
    for cand, seq in selected_entries:
        result = _build_domain_row(cand, seq, conformers)
        if isinstance(result, str):
            skipped[result] = skipped.get(result, 0) + 1
        else:
            rows.append(result)
    rows.sort(key=lambda r: str(r["id"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / "casp15_16.parquet"
    tmp_parquet = out_parquet.with_name(f"{out_parquet.name}.tmp")
    table = rows_to_table(rows)
    try:
        pq.write_table(
            table,
            tmp_parquet,
            compression="zstd",
            row_group_size=min(_ROW_GROUP_SIZE, max(1, len(rows))),
        )
        tmp_parquet.replace(out_parquet)
    except BaseException:
        tmp_parquet.unlink(missing_ok=True)
        raise

    summary: dict[str, Any] = {
        "completed_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "candidates": total_candidates,
        "distinct_domains": len(selected_entries),
        "duplicates": duplicate_count,
        "exported": len(rows),
        "skipped": dict(sorted(skipped.items())),
        "output": str(out_parquet),
    }
    summary_path = out_dir / "casp_summary.json"
    summary_tmp = summary_path.with_name(f"{summary_path.name}.tmp")
    try:
        summary_tmp.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        summary_tmp.replace(summary_path)
    except BaseException:
        summary_tmp.unlink(missing_ok=True)
        raise
    success_path = out_dir / "_SUCCESS"
    success_tmp = success_path.with_name(f"{success_path.name}.tmp")
    try:
        success_tmp.write_text(summary["completed_utc"] + "\n", encoding="utf-8")
        success_tmp.replace(success_path)
    except BaseException:
        success_tmp.unlink(missing_ok=True)
        raise
    return summary
