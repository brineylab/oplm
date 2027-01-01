"""End-to-end tests for CASP anti-leakage screening, build-distill, curate-distill, and CLI."""

from __future__ import annotations

import io
import json
import stat
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from tools.fold_data.ccd_index import find_heavy_atom_automorphisms
from tools.fold_data.cli import app
from tools.fold_data.distill import (
    build_distill_dataset,
    curate_distill_dataset,
    run_parse_distill,
)
from tools.fold_data.schemas import (
    ASSIGNMENT_SCHEMA,
    CCD_INDEX_SCHEMA,
    PROVENANCE_FIELDS,
    CCDEntry,
)
from tools.fold_data.splits import _PROT_LIGAND_SCREEN_SCHEMA, screen_against_eval_db
from tools.fold_data.verify import verify_dataset_dir
from tools.fold_data.writer import write_final_shards
from typer.testing import CliRunner

from oplm.data.sequence.dataset import InterleavedDataset
from oplm.fold import FoldConfig, OplmForFolding
from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.collate import collate_rows
from oplm.fold.data.complex import (
    STRUCTURE_SCHEMA,
    complex_to_row,
    protein_complex_from_sequences,
    rows_to_table,
    table_row_to_complex,
)
from oplm.fold.data.dataset import StructureDataset
from oplm.fold.data.vocab import PROTEIN_1TO3
from oplm.fold.modeling_fold import TrainSettings

_ELEM_SYMBOL = {6: "C", 7: "N", 8: "O", 15: "P", 16: "S"}
_AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

_FAKE_MMSEQS_SCRIPT = """#!__PYTHON__
import sys
from pathlib import Path

def read_fasta(path):
    records = []
    header = None
    chunks = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.upper())
    if header is not None:
        records.append((header, "".join(chunks)))
    return records

def best_local_identity_and_qcov(q, t, dbtype, min_seq_id=0.4):
    if dbtype == 2:
        q = q.replace("U", "T")
        t = t.replace("U", "T")
    lq, lt = len(q), len(t)
    if lq == 0 or lt == 0:
        return 0.0, 0.0
    if q in t:
        return 1.0, 1.0
    if t in q:
        return 1.0, lt / lq
    min_ov = max(1, (lq + 1) // 2)
    best_id = 0.0
    best_qcov = 0.0
    if min_ov >= 24:
        k = 6 if min_seq_id >= 0.8 else 4
        t_pos = {}
        for pos in range(lt - k + 1):
            t_pos.setdefault(t[pos : pos + k], []).append(pos)
        offsets = set()
        for qpos in range(0, lq - k + 1, k):
            for pos in t_pos.get(q[qpos : qpos + k], ()):
                offsets.add(pos - qpos)
        cand_offsets = (off for off in offsets if -(lq - min_ov) <= off <= lt - min_ov)
    else:
        cand_offsets = range(-(lq - min_ov), lt - min_ov + 1)
    for offset in cand_offsets:
        q_start = max(0, -offset)
        t_start = max(0, offset)
        ov = min(lq - q_start, lt - t_start)
        if ov < min_ov:
            continue
        matches = 0
        for i in range(ov):
            a = q[q_start + i]
            b = t[t_start + i]
            if a == b and a not in ("X", "N"):
                matches += 1
        ident = matches / ov
        qcov = ov / lq
        if ident > best_id or (ident == best_id and qcov > best_qcov):
            best_id = ident
            best_qcov = qcov
    return best_id, best_qcov

def get_flag(args, name, default=None):
    if name in args:
        idx = args.index(name)
        return args[idx + 1]
    return default

def main():
    args = sys.argv[1:]
    cmd = args[0]
    if cmd == "version":
        print("fake-mmseqs 1.0")
        return
    if cmd == "easy-cluster":
        fasta = Path(args[1])
        prefix = Path(args[2])
        min_seq_id = float(get_flag(args, "--min-seq-id", "0.4"))
        cov = float(get_flag(args, "-c", "0.8"))
        cov_mode = int(get_flag(args, "--cov-mode", "0"))
        dbtype = int(get_flag(args, "--dbtype", "1"))
        recs = read_fasta(fasta)
        parent = {sid: sid for sid, _ in recs}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for i in range(len(recs)):
            id_a, seq_a = recs[i]
            la = len(seq_a)
            for j in range(i + 1, len(recs)):
                id_b, seq_b = recs[j]
                lb = len(seq_b)
                if la == 0 or lb == 0:
                    continue
                if cov_mode == 0 and min(la, lb) / max(la, lb) < cov - 1e-9:
                    continue
                ident_ab, qcov_ab = best_local_identity_and_qcov(seq_a, seq_b, dbtype, min_seq_id)
                ident_ba, qcov_ba = best_local_identity_and_qcov(seq_b, seq_a, dbtype, min_seq_id)
                if cov_mode == 0:
                    cov_ok = qcov_ab >= cov - 1e-9 and qcov_ba >= cov - 1e-9
                elif cov_mode == 2:
                    cov_ok = qcov_ab >= cov - 1e-9 or qcov_ba >= cov - 1e-9
                else:
                    cov_ok = qcov_ab >= cov - 1e-9
                if cov_ok and max(ident_ab, ident_ba) >= min_seq_id - 1e-9:
                    ra, rb = find(id_a), find(id_b)
                    if ra != rb:
                        if ra < rb:
                            parent[rb] = ra
                        else:
                            parent[ra] = rb
        out = prefix.parent / (prefix.name + "_cluster.tsv")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for sid, _ in recs:
                fh.write(f"{find(sid)}\\t{sid}\\n")
        return
    if cmd == "easy-search":
        q_fa = Path(args[1])
        t_fa = Path(args[2])
        out = Path(args[3])
        min_seq_id = float(get_flag(args, "--min-seq-id", "0.4"))
        cov = float(get_flag(args, "-c", "0.5"))
        cov_mode = int(get_flag(args, "--cov-mode", "2"))
        dbtype = int(get_flag(args, "--dbtype", "1"))
        min_kmer_len = 20 if dbtype == 2 else 15
        queries = read_fasta(q_fa)
        targets = read_fasta(t_fa)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for qid, qseq in queries:
                if len(qseq) < min_kmer_len:
                    continue
                for tid, tseq in targets:
                    if len(tseq) < min_kmer_len:
                        continue
                    ident, qcov = best_local_identity_and_qcov(qseq, tseq, dbtype, min_seq_id)
                    if cov_mode == 2:
                        cov_ok = qcov >= cov - 1e-9
                    elif cov_mode == 0:
                        tcov = (qcov * len(qseq)) / len(tseq) if len(tseq) else 0.0
                        cov_ok = qcov >= cov - 1e-9 and tcov >= cov - 1e-9
                    else:
                        cov_ok = qcov >= cov - 1e-9
                    if cov_ok and ident >= min_seq_id - 1e-9:
                        fh.write(f"{qid}\\t{tid}\\t{ident:.6f}\\t{qcov:.6f}\\n")
        return
    sys.stderr.write(f"unsupported fake mmseqs subcommand: {cmd}\\n")
    sys.exit(2)

if __name__ == "__main__":
    main()
"""

_CIF_ATOM_HEADER = """\
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num"""


def _install_fake_mmseqs(tmp_path: Path) -> str:
    script = tmp_path / "fake_mmseqs.py"
    script.write_text(
        _FAKE_MMSEQS_SCRIPT.replace("__PYTHON__", sys.executable),
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(script)


def _make_seq(seed: int, length: int) -> str:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(_AA_ALPHABET), size=length)
    return "".join(_AA_ALPHABET[int(i)] for i in idx)


def _folded_origin(
    idx: int,
    *,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    y_sign: float = 1.0,
) -> tuple[float, float, float]:
    """Compact 3D grid origin with |i - j| >= 24 neighbors at ~4.8 A (< 8 A) and no clashes."""
    gx = idx % 6
    gy = (idx // 6) % 6
    gz = idx // 36
    return (
        shift[0] + gx * 4.5,
        shift[1] + y_sign * gy * 4.8,
        shift[2] + gz * 4.8,
    )


def _straight_origin(
    idx: int, *, shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> tuple[float, float, float]:
    """Linear rod origin with zero long-range (|i - j| >= 24, < 8 A) contacts."""
    return (shift[0] + idx * 4.5, shift[1], shift[2])


def _make_protein_cif_bytes(
    conformers: ReferenceConformers,
    chains: list[dict[str, Any]],
    *,
    ligands: list[dict[str, Any]] | None = None,
) -> bytes:
    """Build a multi-chain mmCIF with explicit sequences, coordinates, B-factors, and ligands."""
    entity_lines: list[str] = []
    poly_lines: list[str] = []
    seq_lines: list[str] = []
    asym_lines: list[str] = []
    atom_lines: list[str] = []
    serial = 1

    for ent_idx, ch in enumerate(chains, start=1):
        cid = str(ch["chain_id"])
        seq = str(ch["seq"])
        folded = bool(ch.get("folded", True))
        shift = tuple(ch.get("shift", (0.0, 0.0, 0.0)))
        y_sign = float(ch.get("y_sign", 1.0))
        bfactors = ch.get("bfactors")
        default_b = float(ch.get("bfactor", 88.0))
        resolved_count = ch.get("resolved_count", len(seq))

        entity_lines.append(f"{ent_idx} polymer")
        poly_lines.append(f"{ent_idx} 'polypeptide(L)'")
        asym_lines.append(f"{cid} {ent_idx}")

        for res_i, aa in enumerate(seq):
            res_num = res_i + 1
            resname = PROTEIN_1TO3[aa]
            seq_lines.append(f"{ent_idx} {res_num} {resname}")
            if res_i >= resolved_count:
                continue
            origin = (
                _folded_origin(res_i, shift=shift, y_sign=y_sign)
                if folded
                else _straight_origin(res_i, shift=shift)
            )
            b_val = float(bfactors[res_i]) if bfactors is not None else default_b
            tmpl = conformers[resname]
            pos = tmpl.positions.numpy()
            for name, elem, xyz in zip(tmpl.atoms, tmpl.elements, pos, strict=True):
                sym = _ELEM_SYMBOL[int(elem)]
                x = origin[0] + float(xyz[0])
                y = origin[1] + float(xyz[1])
                z = origin[2] + float(xyz[2])
                atom_lines.append(
                    f"ATOM {serial} {sym} {name} . {resname} {cid} {ent_idx} {res_num} ? "
                    f"{x:.3f} {y:.3f} {z:.3f} 1.00 {b_val:.2f} {res_num} {cid} 1"
                )
                serial += 1

    next_ent = len(chains) + 1
    for lig in ligands or ():
        cid = str(lig["chain_id"])
        ccd = str(lig["ccd"])
        center = tuple(lig["center"])
        b_val = float(lig.get("bfactor", 90.0))
        atom_coords = lig["atoms"]
        entity_lines.append(f"{next_ent} non-polymer")
        asym_lines.append(f"{cid} {next_ent}")
        for name, sym, (dx, dy, dz) in atom_coords:
            x = center[0] + dx
            y = center[1] + dy
            z = center[2] + dz
            atom_lines.append(
                f"HETATM {serial} {sym} {name} . {ccd} {cid} {next_ent} . ? "
                f"{x:.3f} {y:.3f} {z:.3f} 1.00 {b_val:.2f} 1 {cid} 1"
            )
            serial += 1
        next_ent += 1

    text = f"""\
data_PRED
loop_
_entity.id
_entity.type
{chr(10).join(entity_lines)}
loop_
_entity_poly.entity_id
_entity_poly.type
{chr(10).join(poly_lines)}
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
{chr(10).join(seq_lines)}
loop_
_struct_asym.id
_struct_asym.entity_id
{chr(10).join(asym_lines)}
{_CIF_ATOM_HEADER}
{chr(10).join(atom_lines)}
"""
    return text.encode("utf-8")


def _ring_ligand_atoms() -> list[tuple[str, str, tuple[float, float, float]]]:
    return [
        ("C1", "C", (1.40, 0.00, 0.00)),
        ("C2", "C", (0.70, 0.00, 1.21)),
        ("C3", "C", (-0.70, 0.00, 1.21)),
        ("C4", "C", (-1.40, 0.00, 0.00)),
        ("C5", "C", (-0.70, 0.00, -1.21)),
        ("C6", "C", (0.70, 0.00, -1.21)),
    ]


def _make_drug_ccd_entry(code: str, fp_bytes: bytes) -> CCDEntry:
    atoms = _ring_ligand_atoms()
    elements = tuple(6 for _ in atoms)
    charges = tuple(0 for _ in atoms)
    bonds = ((0, 1, 2), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2), (5, 0, 1))
    perms = find_heavy_atom_automorphisms(elements, charges, bonds)
    ref_pos = tuple(coord for _, _, xyz in atoms for coord in xyz)
    return CCDEntry(
        code=code,
        chem_type="NON-POLYMER",
        is_saccharide=False,
        parent_comp_id=None,
        smiles="c1ccccc1",
        valid=True,
        atom_names=tuple(name for name, _, _ in atoms),
        atom_elements=elements,
        atom_charges=charges,
        leaving_flags=tuple(False for _ in atoms),
        bonds_src=tuple(b[0] for b in bonds),
        bonds_dst=tuple(b[1] for b in bonds),
        bonds_order=tuple(b[2] for b in bonds),
        ref_pos=ref_pos,
        fp_bytes=fp_bytes,
        sym_perms=tuple(i for p in perms for i in p) if len(perms) > 1 else None,
        sym_n_perms=len(perms),
    )


def _write_ccd_index(path: Path, entries: list[CCDEntry]) -> Path:
    table = pa.Table.from_pylist([e.to_arrow_dict() for e in entries], schema=CCD_INDEX_SCHEMA)
    pq.write_table(table, path)
    return path


def _make_compact_casp_domain_pdb(seq: str) -> bytes:
    """Build a compact CASP domain PDB satisfying >= L/5 long-range contacts."""
    conformers = ReferenceConformers.load()
    lines: list[str] = []
    serial = 1
    for res_i, aa in enumerate(seq):
        resname = PROTEIN_1TO3[aa]
        res_num = res_i + 1
        origin = _folded_origin(res_i)
        tmpl = conformers[resname]
        pos = tmpl.positions.numpy()
        for name, elem, xyz in zip(tmpl.atoms, tmpl.elements, pos, strict=True):
            sym = _ELEM_SYMBOL[int(elem)]
            atom_field = f" {name:<3s}" if len(name) < 4 else f"{name:<4s}"
            x = origin[0] + float(xyz[0])
            y = origin[1] + float(xyz[1])
            z = origin[2] + float(xyz[2])
            lines.append(
                f"ATOM  {serial:5d} {atom_field} {resname:>3s} A{res_num:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {sym:>2s}  "
            )
            serial += 1
    lines.append("TER")
    lines.append("END")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _write_tar_gz(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def _make_empty_eval_screen_db(
    screen_dir: Path, *, pl_rows: list[dict[str, Any]] | None = None
) -> Path:
    screen_dir.mkdir(parents=True, exist_ok=True)
    (screen_dir / "monomer_40.fasta").write_text("", encoding="utf-8")
    (screen_dir / "na_80.fasta").write_text("", encoding="utf-8")
    (screen_dir / "abag_antigens_70.fasta").write_text("", encoding="utf-8")
    (screen_dir / "abag_cdrh3_85.tsv").write_text("eval_id\tkind\tsequence\n", encoding="utf-8")
    (screen_dir / "prot_prot_interfaces.json").write_text(
        json.dumps({"chains": {}, "unseen_chain_ids": [], "interfaces": []}) + "\n",
        encoding="utf-8",
    )
    pq.write_table(
        pa.Table.from_pylist(pl_rows or [], schema=_PROT_LIGAND_SCREEN_SCHEMA),
        screen_dir / "prot_ligand_pairs.parquet",
    )
    return screen_dir


def _make_exp_complex(
    entry_id: str,
    seq: str,
    conformers: ReferenceConformers,
) -> Any:
    coords_chunks: list[np.ndarray] = []
    for res_i, aa in enumerate(seq):
        tmpl = conformers[PROTEIN_1TO3[aa]]
        origin = np.asarray(_folded_origin(res_i), dtype=np.float32)
        coords_chunks.append(tmpl.positions.numpy().astype(np.float32) + origin)
    coords = np.concatenate(coords_chunks, axis=0)
    resolved = np.ones(coords.shape[0], dtype=np.bool_)
    return protein_complex_from_sequences(
        id=entry_id,
        chain_ids=["A"],
        sequences=[seq],
        atom_coords=coords,
        atom_resolved=resolved,
        conformers=conformers,
    )


def _read_train_ids(out_dir: Path) -> set[str]:
    ids: set[str] = set()
    for shard in sorted((out_dir / "train").glob("*.parquet")):
        tbl = pq.read_table(shard, columns=["id"])
        ids.update(tbl.column("id").to_pylist())
    return ids


def test_build_distill_quality_filters_and_fast_refilter(tmp_path: Path) -> None:
    """Review Focus 5: default AF2/OpenFold filters, cached re-filtering, and 0-row error."""
    conformers = ReferenceConformers.load()
    fake_mmseqs = _install_fake_mmseqs(tmp_path)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # 1. short (<200) folded monomer
    (raw_dir / "short_mono.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": _make_seq(1, 40), "folded": True, "bfactor": 90.0}],
        )
    )
    # 2. >1024 folded monomer
    (raw_dir / "too_long_mono.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": _make_seq(2, 1050), "folded": True, "bfactor": 90.0}],
        )
    )
    # 3. low mean pLDDT (0.55) folded monomer
    (raw_dir / "low_plddt.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": _make_seq(3, 210), "folded": True, "bfactor": 55.0}],
        )
    )
    # 4. passes mean_plddt (~0.72), fails plddt70_frac (0.40 < 0.50)
    bimodal_b = [99.0] * 84 + [54.0] * 126
    (raw_dir / "low_plddt70_frac.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": _make_seq(4, 210), "folded": True, "bfactors": bimodal_b}],
        )
    )
    # 5. low chain_resolved_frac (60% resolved < 70%)
    (raw_dir / "low_resolved.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [
                {
                    "chain_id": "A",
                    "seq": "A" * 210,
                    "folded": True,
                    "bfactor": 90.0,
                    "resolved_count": 126,
                }
            ],
        )
    )
    # 6. zero-long-range-contact straight helix (210 aa)
    (raw_dir / "straight_helix.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": _make_seq(6, 210), "folded": False, "bfactor": 90.0}],
        )
    )
    # 7. non-contacting folded dimer (110 + 110 = 220 tokens, chains 200 A apart)
    (raw_dir / "noncontact_dimer.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [
                {"chain_id": "A", "seq": _make_seq(7, 110), "folded": True, "bfactor": 88.0},
                {
                    "chain_id": "B",
                    "seq": _make_seq(8, 110),
                    "folded": True,
                    "bfactor": 88.0,
                    "shift": (200.0, 0.0, 0.0),
                },
            ],
        )
    )
    # 8. contacting folded dimer (110 + 110 = 220 tokens, chains contacting across y=0/-4.5 plane)
    (raw_dir / "contact_dimer.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [
                {"chain_id": "A", "seq": _make_seq(9, 110), "folded": True, "bfactor": 88.0},
                {
                    "chain_id": "B",
                    "seq": _make_seq(10, 110),
                    "folded": True,
                    "bfactor": 88.0,
                    "shift": (0.0, -4.5, 0.0),
                    "y_sign": -1.0,
                },
            ],
        )
    )
    # 9. high-pLDDT folded monomer (220 aa)
    (raw_dir / "good_mono.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": _make_seq(11, 220), "folded": True, "bfactor": 91.0}],
        )
    )
    # 10. receptor (210 aa folded) + contacting short peptide (10 aa, 0 long-range contacts)
    (raw_dir / "receptor_peptide.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [
                {"chain_id": "A", "seq": _make_seq(12, 210), "folded": True, "bfactor": 90.0},
                {
                    "chain_id": "B",
                    "seq": _make_seq(13, 10),
                    "folded": False,
                    "bfactor": 86.0,
                    "shift": (0.0, -4.0, 0.0),
                },
            ],
        )
    )

    parsed_dir = tmp_path / "parsed"
    parse_res = run_parse_distill(
        [raw_dir],
        parsed_dir,
        source_name="synth_distill",
        workers=1,
        max_tokens=5120,
    )
    assert parse_res["parsed"] == 10

    # Default AF2/OpenFold filters
    out_default = tmp_path / "out_default"
    res_default = build_distill_dataset(
        parsed_dir,
        out_default,
        skip_eval_screen=True,
        mmseqs=fake_mmseqs,
        threads=1,
        n_buckets=2,
        train_row_group_size=4,
        train_rows_per_shard=16,
    )
    assert _read_train_ids(out_default) == {
        "good_mono",
        "contact_dimer",
        "noncontact_dimer",
        "receptor_peptide",
    }
    summary_default = json.loads((out_default / "summary.json").read_text(encoding="utf-8"))
    assert summary_default["input_rows"] == 10
    assert summary_default["train_rows"] == 4
    assert summary_default["filter_drops"] == {
        "min_tokens": 1,
        "max_tokens": 1,
        "min_mean_plddt": 1,
        "min_plddt70_frac": 1,
        "min_chain_resolved_frac": 1,
        "min_long_range_contacts": 1,
    }
    assert res_default["train_rows"] == 4
    assert verify_dataset_dir(out_default)["status"] == "ok"

    # Re-run on SAME parsed_dir with relaxed min_tokens=20 & min_long_range_contacts=0
    out_relaxed = tmp_path / "out_relaxed"
    build_distill_dataset(
        parsed_dir,
        out_relaxed,
        skip_eval_screen=True,
        min_tokens=20,
        min_long_range_contacts=0,
        mmseqs=fake_mmseqs,
        threads=1,
        n_buckets=2,
        train_row_group_size=4,
        train_rows_per_shard=16,
    )
    assert _read_train_ids(out_relaxed) == {
        "short_mono",
        "straight_helix",
        "good_mono",
        "contact_dimer",
        "noncontact_dimer",
        "receptor_peptide",
    }

    # Re-run on SAME parsed_dir requiring >= 5 interface contacts
    out_iface = tmp_path / "out_iface"
    build_distill_dataset(
        parsed_dir,
        out_iface,
        skip_eval_screen=True,
        min_interface_contacts=5,
        mmseqs=fake_mmseqs,
        threads=1,
        n_buckets=2,
        train_row_group_size=4,
        train_rows_per_shard=16,
    )
    assert _read_train_ids(out_iface) == {"contact_dimer", "receptor_peptide"}
    summary_iface = json.loads((out_iface / "summary.json").read_text(encoding="utf-8"))
    assert summary_iface["filter_drops"]["min_interface_contacts"] == 2

    # Zero surviving rows raises ValueError without writing broken output
    out_empty = tmp_path / "out_empty"
    with pytest.raises(ValueError, match="0"):
        build_distill_dataset(
            parsed_dir,
            out_empty,
            skip_eval_screen=True,
            min_mean_plddt=0.99,
            mmseqs=fake_mmseqs,
            threads=1,
        )
    assert not (out_empty / "_SUCCESS").exists()


def test_build_distill_casp_sibling_autodetect_and_ligand_ccd_guard(tmp_path: Path) -> None:
    """Review Focus 4: CASP15/16 sibling autodetect, writer FASTA emission, and ligand CCD guard."""
    conformers = ReferenceConformers.load()
    fake_mmseqs = _install_fake_mmseqs(tmp_path)

    casp_seq = _make_seq(101, 60)
    clean_seq = _make_seq(202, 60)
    pl_prot_seq = _make_seq(303, 60)

    # 1. Verify write_final_shards with casp_dir emits eval/eval_screen_db/casp15_16_40.fasta
    wwpdb_parsed = tmp_path / "wwpdb_parsed"
    wwpdb_parsed.mkdir()
    train_seq = _make_seq(404, 60)
    train_cpx = _make_exp_complex("1trn_asm1", train_seq, conformers)
    part_row = complex_to_row(train_cpx)
    part_row["source_dataset"] = "wwpdb"
    part_row["release_date"] = "2020-01-01"
    part_row["resolution"] = 2.0
    part_row["method"] = "X-RAY DIFFRACTION"
    part_schema = pa.schema([*STRUCTURE_SCHEMA, *PROVENANCE_FIELDS])
    pq.write_table(
        pa.Table.from_arrays(
            [pa.array([part_row[f.name]], type=f.type) for f in part_schema],
            schema=part_schema,
        ),
        wwpdb_parsed / "part-00000-00000.parquet",
    )

    wwpdb_split = tmp_path / "wwpdb_split"
    wwpdb_split.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "1trn_asm1",
                    "pdb_id": "1trn",
                    "split": "train",
                    "cohort": "train",
                    "sampling_weight": 1.0,
                    "scored_ligand_chains": [],
                    "ab_ag_keep_chains": [],
                    "strict_unseen_both_chains": False,
                    "unseen_antigen_40": False,
                }
            ],
            schema=ASSIGNMENT_SCHEMA,
        ),
        wwpdb_split / "assignments.parquet",
    )
    _make_empty_eval_screen_db(wwpdb_split / "eval_screen_db")

    casp_src = tmp_path / "casp_src"
    casp_src.mkdir()
    (casp_src / "casp15.seq.txt").write_text(f">T1104\n{casp_seq}\n", encoding="utf-8")
    _write_tar_gz(
        casp_src / "casp15.targets.TS-domains.public_12.20.2022.tar.gz",
        {"T1104-D1.pdb": _make_compact_casp_domain_pdb(casp_seq)},
    )

    wwpdb_out = tmp_path / "wwpdb_out"
    write_final_shards(
        wwpdb_parsed,
        wwpdb_split,
        wwpdb_out,
        n_buckets=2,
        train_row_group_size=4,
        train_rows_per_shard=16,
        casp_dir=casp_src,
    )
    casp_fasta = wwpdb_out / "eval" / "eval_screen_db" / "casp15_16_40.fasta"
    assert casp_fasta.is_file()
    assert casp_seq in casp_fasta.read_text(encoding="utf-8")
    manifest_paths = {r["path"] for r in pq.read_table(wwpdb_out / "manifest.parquet").to_pylist()}
    assert "eval/eval_screen_db/casp15_16_40.fasta" in manifest_paths
    assert verify_dataset_dir(wwpdb_out)["status"] == "ok"

    # 2. Build an eval/eval_screen_db + sibling eval/casp15_16/shard-00000.parquet WITHOUT
    # casp15_16_40.fasta and verify build_distill_dataset auto-detects sibling casp15_16.
    legacy_eval = tmp_path / "legacy_eval"
    legacy_screen_db = _make_empty_eval_screen_db(legacy_eval / "eval_screen_db")
    casp_sibling_dir = legacy_eval / "casp15_16"
    casp_sibling_dir.mkdir(parents=True)
    casp_cpx = _make_exp_complex("casp15_T1104_D1", casp_seq, conformers)
    pq.write_table(
        rows_to_table([complex_to_row(casp_cpx)]), casp_sibling_dir / "shard-00000.parquet"
    )

    poly_raw = tmp_path / "poly_raw"
    poly_raw.mkdir()
    (poly_raw / "casp_homolog.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": casp_seq, "folded": True, "bfactor": 90.0}],
        )
    )
    (poly_raw / "clean_poly.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": clean_seq, "folded": True, "bfactor": 90.0}],
        )
    )
    poly_parsed = tmp_path / "poly_parsed"
    run_parse_distill([poly_raw], poly_parsed, source_name="ops")

    # Missing eval_screen_db without skip_eval_screen=True must raise ValueError
    with pytest.raises(ValueError, match="eval_screen_db"):
        build_distill_dataset(
            poly_parsed,
            tmp_path / "missing_screen_out",
            min_tokens=20,
            min_long_range_contacts=0,
            mmseqs=fake_mmseqs,
            threads=1,
        )

    # Auto-detect sibling casp15_16/ without casp15_16_40.fasta
    poly_out = tmp_path / "poly_out"
    build_distill_dataset(
        poly_parsed,
        poly_out,
        eval_screen_db=legacy_screen_db,
        min_tokens=20,
        min_long_range_contacts=0,
        mmseqs=fake_mmseqs,
        threads=1,
        n_buckets=2,
    )
    assert _read_train_ids(poly_out) == {"clean_poly"}
    poly_summary = json.loads((poly_out / "summary.json").read_text(encoding="utf-8"))
    assert poly_summary["eval_screen_dropped"] == 1
    assert poly_summary["casp_sibling_autodetected"] is True

    # Direct screen_against_eval_db catches CASP via written casp15_16_40.fasta too
    direct_excluded = screen_against_eval_db(
        sorted(poly_parsed.glob("meta-*.parquet")),
        wwpdb_out / "eval" / "eval_screen_db",
        tmp_path / "direct_screen_work",
        mmseqs=fake_mmseqs,
        threads=1,
    )
    assert direct_excluded == {"casp_homolog"}

    # CLI screen-distill --extra-monomer-eval-dir catches CASP from an explicit extra dir
    extra_only_db = _make_empty_eval_screen_db(tmp_path / "isolated_db" / "eval_screen_db")
    screen_report_path = tmp_path / "screen_extra.json"
    runner = CliRunner()
    screen_res = runner.invoke(
        app,
        [
            "screen-distill",
            str(poly_parsed),
            str(extra_only_db),
            str(screen_report_path),
            "--extra-monomer-eval-dir",
            str(casp_sibling_dir),
            "--mmseqs",
            fake_mmseqs,
            "--threads",
            "1",
        ],
    )
    assert screen_res.exit_code == 0, screen_res.output
    assert json.loads(screen_report_path.read_text(encoding="utf-8"))["excluded_ids"] == [
        "casp_homolog"
    ]

    # 3. Drug-ligand missing-ccd_index guard & Tanimoto >= 0.85 screening
    fp_a = bytes([0xFF] * 32 + [0x00] * 224)  # 256-bit overlap with fp_sim
    fp_sim = bytes([0xFF] * 31 + [0x00] * 225)  # Tanimoto = 248 / 256 = 0.96875 >= 0.85
    fp_diff = bytes([0x00] * 32 + [0xFF] * 32 + [0x00] * 192)  # Tanimoto = 0.0
    ccd_path = _write_ccd_index(
        tmp_path / "ccd.parquet",
        [
            _make_drug_ccd_entry("DR1", fp_a),
            _make_drug_ccd_entry("DR2", fp_sim),
            _make_drug_ccd_entry("DR3", fp_diff),
        ],
    )
    pl_screen_db = _make_empty_eval_screen_db(
        tmp_path / "pl_eval" / "eval_screen_db",
        pl_rows=[
            {
                "eval_id": "2pl1_asm1",
                "chain_id": "A",
                "protein_seq": pl_prot_seq,
                "ligand_ccd": "DR1",
                "fp_bytes": fp_a,
            }
        ],
    )

    lig_raw = tmp_path / "lig_raw"
    lig_raw.mkdir()
    # Protein match + contacting similar drug DR2 -> must be dropped when ccd_index supplied
    (lig_raw / "leaked_pl.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": pl_prot_seq, "folded": True, "bfactor": 90.0}],
            ligands=[
                {
                    "chain_id": "B",
                    "ccd": "DR2",
                    "center": (2.25, -4.5, 0.0),
                    "atoms": _ring_ligand_atoms(),
                }
            ],
        )
    )
    # Protein match + contacting dissimilar drug DR3 -> kept
    (lig_raw / "clean_pl.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": pl_prot_seq, "folded": True, "bfactor": 90.0}],
            ligands=[
                {
                    "chain_id": "B",
                    "ccd": "DR3",
                    "center": (2.25, -4.5, 0.0),
                    "atoms": _ring_ligand_atoms(),
                }
            ],
        )
    )
    (lig_raw / "clean_monomer.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": clean_seq, "folded": True, "bfactor": 90.0}],
        )
    )

    lig_parsed = tmp_path / "lig_parsed"
    lig_parse_res = run_parse_distill(
        [lig_raw], lig_parsed, source_name="boltz_pl", ccd_index_path=ccd_path
    )
    assert lig_parse_res["parsed"] == 3

    # Without ccd_index_path: surviving drug ligands + non-empty prot_ligand_pairs -> ValueError
    with pytest.raises(ValueError, match="ccd"):
        build_distill_dataset(
            lig_parsed,
            tmp_path / "lig_out_fail",
            eval_screen_db=pl_screen_db,
            ccd_index_path=None,
            min_tokens=20,
            min_long_range_contacts=0,
            mmseqs=fake_mmseqs,
            threads=1,
        )

    # With ccd_index_path: drops leaked_pl (DR2 ~ DR1), keeps clean_pl (DR3) and clean_monomer
    lig_out = tmp_path / "lig_out"
    build_distill_dataset(
        lig_parsed,
        lig_out,
        eval_screen_db=pl_screen_db,
        ccd_index_path=ccd_path,
        min_tokens=20,
        min_long_range_contacts=0,
        mmseqs=fake_mmseqs,
        threads=1,
        n_buckets=2,
    )
    assert _read_train_ids(lig_out) == {"clean_pl", "clean_monomer"}

    # Pure polymer candidates succeed without ccd_index_path even with non-empty prot_ligand_pairs
    pure_out = tmp_path / "pure_out"
    build_distill_dataset(
        poly_parsed,
        pure_out,
        eval_screen_db=pl_screen_db,
        ccd_index_path=None,
        min_tokens=20,
        min_long_range_contacts=0,
        mmseqs=fake_mmseqs,
        threads=1,
        n_buckets=2,
    )
    assert _read_train_ids(pure_out) == {"casp_homolog", "clean_poly"}

    # Zero survivors after eval screening raises ValueError without writing _SUCCESS
    leak_only_raw = tmp_path / "leak_only_raw"
    leak_only_raw.mkdir()
    (leak_only_raw / "casp_only.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": casp_seq, "folded": True, "bfactor": 90.0}],
        )
    )
    leak_only_parsed = tmp_path / "leak_only_parsed"
    run_parse_distill([leak_only_raw], leak_only_parsed, source_name="ops")
    leak_only_out = tmp_path / "leak_only_out"
    with pytest.raises(ValueError, match="eval screening"):
        build_distill_dataset(
            leak_only_parsed,
            leak_only_out,
            eval_screen_db=legacy_screen_db,
            min_tokens=20,
            min_long_range_contacts=0,
            mmseqs=fake_mmseqs,
            threads=1,
        )
    assert not (leak_only_out / "_SUCCESS").exists()


def test_eval_screen_hardening_empty_extra_dir_relative_dot_and_skip_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty/non-dir extra eval dirs fail; relative '.' resolves ../casp15_16; empty ignored."""
    conformers = ReferenceConformers.load()
    fake_mmseqs = _install_fake_mmseqs(tmp_path)

    casp_seq = _make_seq(701, 60)
    clean_seq = _make_seq(702, 60)

    poly_raw = tmp_path / "poly_raw"
    poly_raw.mkdir()
    (poly_raw / "casp_homolog.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": casp_seq, "folded": True, "bfactor": 90.0}],
        )
    )
    (poly_raw / "clean_poly.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": clean_seq, "folded": True, "bfactor": 90.0}],
        )
    )
    poly_parsed = tmp_path / "poly_parsed"
    run_parse_distill([poly_raw], poly_parsed, source_name="ops")
    meta_paths = sorted(poly_parsed.glob("meta-*.parquet"))

    base_db = _make_empty_eval_screen_db(tmp_path / "base_eval" / "eval_screen_db")
    empty_extra_dir = tmp_path / "empty_extra_eval"
    empty_extra_dir.mkdir()
    not_a_dir = tmp_path / "not_a_dir.parquet"
    not_a_dir.write_bytes(b"not a directory")
    missing_dir = tmp_path / "does_not_exist_eval"

    # 1. Direct screen_against_eval_db and build_distill_dataset reject empty / non-dir / missing
    with pytest.raises(ValueError, match="no \\*\\.parquet"):
        screen_against_eval_db(
            meta_paths,
            base_db,
            tmp_path / "work_empty",
            extra_monomer_eval_dirs=[empty_extra_dir],
            mmseqs=fake_mmseqs,
            threads=1,
        )
    with pytest.raises(FileNotFoundError, match="directory not found"):
        screen_against_eval_db(
            meta_paths,
            base_db,
            tmp_path / "work_file",
            extra_monomer_eval_dirs=[not_a_dir],
            mmseqs=fake_mmseqs,
            threads=1,
        )
    with pytest.raises(FileNotFoundError, match="directory not found"):
        screen_against_eval_db(
            meta_paths,
            base_db,
            tmp_path / "work_missing",
            extra_monomer_eval_dirs=[missing_dir],
            mmseqs=fake_mmseqs,
            threads=1,
        )

    with pytest.raises(ValueError, match="no \\*\\.parquet"):
        build_distill_dataset(
            poly_parsed,
            tmp_path / "out_empty_extra",
            eval_screen_db=base_db,
            extra_monomer_eval_dirs=[empty_extra_dir],
            min_tokens=20,
            min_long_range_contacts=0,
            mmseqs=fake_mmseqs,
            threads=1,
        )
    with pytest.raises(FileNotFoundError, match="directory not found"):
        build_distill_dataset(
            poly_parsed,
            tmp_path / "out_file_extra",
            eval_screen_db=base_db,
            extra_monomer_eval_dirs=[not_a_dir],
            min_tokens=20,
            min_long_range_contacts=0,
            mmseqs=fake_mmseqs,
            threads=1,
        )
    with pytest.raises(FileNotFoundError, match="directory not found"):
        build_distill_dataset(
            poly_parsed,
            tmp_path / "out_missing_extra",
            eval_screen_db=base_db,
            extra_monomer_eval_dirs=[missing_dir],
            min_tokens=20,
            min_long_range_contacts=0,
            mmseqs=fake_mmseqs,
            threads=1,
        )

    # CLI screen-distill --extra-monomer-eval-dir also surfaces ValueError on empty dir
    runner = CliRunner()
    cli_empty = runner.invoke(
        app,
        [
            "screen-distill",
            str(poly_parsed),
            str(base_db),
            str(tmp_path / "screen_empty.json"),
            "--extra-monomer-eval-dir",
            str(empty_extra_dir),
            "--mmseqs",
            fake_mmseqs,
            "--threads",
            "1",
        ],
    )
    assert cli_empty.exit_code != 0
    assert isinstance(cli_empty.exception, ValueError)

    # 2. Relative eval_screen_db=Path(".") resolves ../casp15_16 and screens CASP homolog
    rel_eval_root = tmp_path / "rel_eval"
    rel_screen_db = _make_empty_eval_screen_db(rel_eval_root / "eval_screen_db")
    rel_casp_dir = rel_eval_root / "casp15_16"
    rel_casp_dir.mkdir(parents=True)
    casp_cpx = _make_exp_complex("casp15_T1104_D1", casp_seq, conformers)
    pq.write_table(
        rows_to_table([complex_to_row(casp_cpx)]),
        rel_casp_dir / "shard-00000.parquet",
    )

    rel_out = tmp_path / "rel_out"
    with monkeypatch.context() as mp:
        mp.chdir(rel_screen_db)
        build_distill_dataset(
            poly_parsed,
            rel_out,
            eval_screen_db=Path("."),
            min_tokens=20,
            min_long_range_contacts=0,
            mmseqs=fake_mmseqs,
            threads=1,
            n_buckets=2,
        )
    assert _read_train_ids(rel_out) == {"clean_poly"}
    rel_summary = json.loads((rel_out / "summary.json").read_text(encoding="utf-8"))
    assert rel_summary["eval_screen_dropped"] == 1
    assert rel_summary["casp_sibling_autodetected"] is True
    assert rel_summary["extra_monomer_eval_dirs"] == [str(rel_casp_dir.resolve())]

    # 3. Empty sibling ../casp15_16 (0 *.parquet files) is NOT auto-appended and does not crash
    empty_sib_root = tmp_path / "empty_sib_eval"
    empty_sib_db = _make_empty_eval_screen_db(empty_sib_root / "eval_screen_db")
    (empty_sib_root / "casp15_16").mkdir(parents=True)

    empty_sib_out = tmp_path / "empty_sib_out"
    build_distill_dataset(
        poly_parsed,
        empty_sib_out,
        eval_screen_db=empty_sib_db,
        min_tokens=20,
        min_long_range_contacts=0,
        mmseqs=fake_mmseqs,
        threads=1,
        n_buckets=2,
    )
    assert _read_train_ids(empty_sib_out) == {"casp_homolog", "clean_poly"}
    empty_sib_summary = json.loads((empty_sib_out / "summary.json").read_text(encoding="utf-8"))
    assert empty_sib_summary["eval_screen_dropped"] == 0
    assert empty_sib_summary["casp_sibling_autodetected"] is False
    assert empty_sib_summary["extra_monomer_eval_dirs"] == []

    # 4. skip_eval_screen=True records "extra_monomer_eval_dirs": [] in summary.json
    skip_out = tmp_path / "skip_eval_out"
    build_distill_dataset(
        poly_parsed,
        skip_out,
        skip_eval_screen=True,
        extra_monomer_eval_dirs=[rel_casp_dir],
        min_tokens=20,
        min_long_range_contacts=0,
        mmseqs=fake_mmseqs,
        threads=1,
        n_buckets=2,
    )
    skip_summary = json.loads((skip_out / "summary.json").read_text(encoding="utf-8"))
    assert skip_summary["skip_eval_screen"] is True
    assert skip_summary["eval_screen_db"] is None
    assert skip_summary["extra_monomer_eval_dirs"] == []
    assert skip_summary["casp_sibling_autodetected"] is False


def test_cli_curate_distill_parse_max_tokens_and_live_interleaved_fold_step(
    tmp_path: Path,
) -> None:
    """Review Focus 5: curate-distill CLI, --parse-max-tokens isolation, and live fold step."""
    conformers = ReferenceConformers.load()
    fake_mmseqs = _install_fake_mmseqs(tmp_path)

    # Verify CLI help exposes all new distillation commands
    proc = subprocess.run(
        [sys.executable, "-m", "tools.fold_data", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    for cmd in ("download-openproteinset", "parse-distill", "build-distill", "curate-distill"):
        assert cmd in proc.stdout

    raw_dir = tmp_path / "distill_in"
    raw_dir.mkdir()
    (raw_dir / "med_40.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": _make_seq(501, 40), "folded": True, "bfactor": 88.0}],
        )
    )
    (raw_dir / "med_50.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": _make_seq(502, 50), "folded": True, "bfactor": 86.0}],
        )
    )
    (raw_dir / "long_90.cif").write_bytes(
        _make_protein_cif_bytes(
            conformers,
            [{"chain_id": "A", "seq": _make_seq(503, 90), "folded": True, "bfactor": 90.0}],
        )
    )

    work_dir = tmp_path / "work"
    out_dir = tmp_path / "out_60"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "curate-distill",
            str(raw_dir),
            "--work-dir",
            str(work_dir),
            "--out-dir",
            str(out_dir),
            "--source-name",
            "ops_mini",
            "--parse-max-tokens",
            "5120",
            "--min-tokens",
            "20",
            "--max-tokens",
            "60",
            "--min-long-range-contacts",
            "0",
            "--skip-eval-screen",
            "--mmseqs",
            fake_mmseqs,
            "--threads",
            "1",
            "--n-buckets",
            "2",
            "--train-row-group-size",
            "4",
            "--train-rows-per-shard",
            "16",
            "--crop-size",
            "32",
        ],
    )
    assert res.exit_code == 0, res.output

    # >60-token entry must remain uncropped in <work_dir>/parsed
    parsed_dir = work_dir / "parsed"
    parsed_tokens_by_id: dict[str, int] = {}
    for part in sorted(parsed_dir.glob("part-*.parquet")):
        tbl = pq.read_table(part)
        for row_i in range(tbl.num_rows):
            cpx = table_row_to_complex(tbl, row_i)
            parsed_tokens_by_id[cpx.id] = cpx.num_tokens
    assert parsed_tokens_by_id == {"med_40": 40, "med_50": 50, "long_90": 90}

    # Final output excluded long_90 at max_tokens=60, and verify_dataset_dir passes
    assert _read_train_ids(out_dir) == {"med_40", "med_50"}
    assert verify_dataset_dir(out_dir, crop_size=32)["status"] == "ok"

    # Re-building from cached parsed_dir with --max-tokens 120 recovers long_90 intact
    out_120 = tmp_path / "out_120"
    res_build = runner.invoke(
        app,
        [
            "build-distill",
            str(parsed_dir),
            str(out_120),
            "--min-tokens",
            "20",
            "--max-tokens",
            "120",
            "--min-long-range-contacts",
            "0",
            "--skip-eval-screen",
            "--mmseqs",
            fake_mmseqs,
            "--threads",
            "1",
            "--n-buckets",
            "2",
        ],
    )
    assert res_build.exit_code == 0, res_build.output
    assert _read_train_ids(out_120) == {"med_40", "med_50", "long_90"}

    # Re-running build-distill without --force skips cleanly on _SUCCESS
    before_utc = json.loads((out_120 / "summary.json").read_text(encoding="utf-8"))["completed_utc"]
    res_skip = runner.invoke(
        app,
        [
            "build-distill",
            str(parsed_dir),
            str(out_120),
            "--skip-eval-screen",
        ],
    )
    assert res_skip.exit_code == 0, res_skip.output
    assert "skip" in res_skip.output.lower()
    after_utc = json.loads((out_120 / "summary.json").read_text(encoding="utf-8"))["completed_utc"]
    assert after_utc == before_utc

    # Smoke-test parse-distill and download-openproteinset CLI subcommands
    cli_parsed = tmp_path / "cli_parsed"
    res_parse_cli = runner.invoke(
        app,
        [
            "parse-distill",
            str(raw_dir),
            str(cli_parsed),
            "--source-name",
            "cli_ops",
            "--plddt-scale",
            "100.0",
        ],
    )
    assert res_parse_cli.exit_code == 0, res_parse_cli.output
    assert (cli_parsed / "_SUCCESS").is_file()

    fake_aws = tmp_path / "fake_aws.py"
    fake_aws.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(0)\n", encoding="utf-8")
    fake_aws.chmod(fake_aws.stat().st_mode | stat.S_IXUSR)
    dl_dir = tmp_path / "ops_dl"
    res_dl = runner.invoke(
        app,
        ["download-openproteinset", str(dl_dir), "--aws", str(fake_aws)],
    )
    assert res_dl.exit_code == 0, res_dl.output
    assert (dl_dir / "_SUCCESS").is_file()

    # Confirm direct Python API curate_distill_dataset works cleanly too
    out_api = tmp_path / "out_api"
    api_res = curate_distill_dataset(
        [raw_dir],
        work_dir=work_dir,
        out_dir=out_api,
        source_name="ops_mini",
        parse_max_tokens=5120,
        min_tokens=20,
        max_tokens=60,
        min_long_range_contacts=0,
        skip_eval_screen=True,
        mmseqs=fake_mmseqs,
        threads=1,
        n_buckets=2,
        crop_size=32,
    )
    assert api_res["parse"]["resumed_skip"] is True
    assert api_res["verify"]["status"] == "ok"

    # Build a small experimental wwPDB train shard directory and run a live interleaved step
    wwpdb_train = tmp_path / "wwpdb_train"
    wwpdb_train.mkdir()
    exp_rows = []
    for idx, seed in enumerate((601, 602)):
        seq = _make_seq(seed, 36)
        cpx = _make_exp_complex(f"exp_{idx}", seq, conformers)
        exp_rows.append(complex_to_row(cpx))
    exp_tbl = rows_to_table(exp_rows)
    exp_tbl = exp_tbl.append_column(
        "sampling_weight", pa.array([1.0] * len(exp_rows), type=pa.float32())
    )
    pq.write_table(exp_tbl, wwpdb_train / "shard-00000.parquet")

    ds_exp = StructureDataset(wwpdb_train, crop_size=32, shuffle_shards=False, shuffle_rows=False)
    ds_distill = StructureDataset(
        out_dir / "train", crop_size=32, shuffle_shards=False, shuffle_rows=False
    )
    mixed = InterleavedDataset([ds_exp, ds_distill], [0.5, 0.5], num_samples=8, seed=0)
    rows = [row for _, row in zip(range(4), mixed, strict=False)]
    assert len(rows) == 4

    batch = collate_rows(rows, crop_size=32)
    is_dist = batch.targets.is_distillation
    assert bool(is_dist.any()) and bool((~is_dist).any())

    torch.manual_seed(0)
    cfg = FoldConfig(
        use_lm=False,
        pair_width=32,
        token_width=64,
        atom_width=32,
        atom_encoder_blocks=1,
        atom_encoder_heads=2,
        uid_rope_pairs=2,
        trunk_blocks=1,
        lm_encoder_blocks=1,
        coda_blocks=1,
        diffusion_blocks=1,
        diffusion_heads=4,
        diffusion_atom_blocks=1,
        diffusion_atom_heads=2,
        fourier_dim=16,
        confidence_blocks=1,
        plddt_bins=10,
        pae_bins=8,
        pde_bins=8,
        confidence_dist_bins=5,
        distogram_bins=8,
        inference_num_steps=2,
        inference_num_loops=1,
        attention_backend="dense",
        trimul_backend="reference",
    )
    model = OplmForFolding(cfg).train()
    settings = TrainSettings(diffusion_samples=2, confidence_rollout_steps=1)
    out = model(batch.features, targets=batch.targets, train=settings, num_loops=1)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
