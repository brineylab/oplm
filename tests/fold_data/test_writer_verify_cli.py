"""End-to-end tests for Stage 5 writer, verifier, and Typer CLI."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import stat
import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from oplm.data.build.manifest import sha256_file
from oplm.fold.data.collate import collate_rows
from oplm.fold.data.complex import STRUCTURE_SCHEMA, table_row_to_complex
from oplm.fold.data.dataset import StructureDataset
from oplm.fold.data.vocab import PROTEIN_1TO3, MolType
from oplm.fold.eval.complex_eval import load_complex_targets
from oplm.fold.eval.targets import load_targets

if TYPE_CHECKING:
    from pathlib import Path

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
        search_type = get_flag(args, "--search-type")
        if dbtype == 2 and search_type != "3":
            sys.stderr.write(f"expected --search-type 3 for dbtype 2, got {search_type}\\n")
            sys.exit(2)
        if dbtype != 2 and search_type is not None:
            sys.stderr.write(f"unexpected --search-type {search_type} for dbtype {dbtype}\\n")
            sys.exit(2)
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

_MINI_COMPONENTS_CIF = """\
data_NAG
_chem_comp.id NAG
_chem_comp.type D-SACCHARIDE
_chem_comp.mon_nstd_parent_comp_id ?
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N  0.000  0.000 0.000
O1 O 0 Y -1.200  0.600 0.000
C2 C 0 N  1.200  0.800 0.000
C3 C 0 N  2.500  0.000 0.000
C4 C 0 N  2.500 -1.400 0.000
C5 C 0 N  1.200 -2.100 0.000
O5 O 0 N  0.000 -1.400 0.000
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 O1 SING
C1 C2 SING
C2 C3 SING
C3 C4 SING
C4 C5 SING
C5 O5 SING
O5 C1 SING

data_DRG
_chem_comp.id DRG
_chem_comp.type NON-POLYMER
_chem_comp.mon_nstd_parent_comp_id ?
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N  1.400  0.000 0.000
C2 C 0 N  0.700  1.212 0.000
C3 C 0 N -0.700  1.212 0.000
C4 C 0 N -1.400  0.000 0.000
C5 C 0 N -0.700 -1.212 0.000
C6 C 0 N  0.700 -1.212 0.000
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
C1 C2 AROM Y
C2 C3 AROM Y
C3 C4 AROM Y
C4 C5 AROM Y
C5 C6 AROM Y
C6 C1 AROM Y

data_GOL
_chem_comp.id GOL
_chem_comp.type NON-POLYMER
_chem_comp.mon_nstd_parent_comp_id ?
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N 0.000 0.000 0.000
O1 O 0 N 1.400 0.000 0.000
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 O1 SING
"""


def _make_seq(seed_idx: int, length: int, alphabet: str = "ACDEFGHIKLMNPQRSTVWY") -> str:
    """Generate a deterministic low-similarity sequence."""
    out: list[str] = []
    block = 0
    while len(out) < length:
        digest = hashlib.blake2b(f"e2e:{seed_idx}:{block}".encode(), digest_size=64).digest()
        out.extend(alphabet[b % len(alphabet)] for b in digest)
        block += 1
    return "".join(out[:length])


def _make_vh_seq(seed_idx: int, cdrh3: str) -> str:
    prefix = _make_seq(seed_idx, 95).replace("C", "A")
    suffix = _make_seq(seed_idx + 500, 12).replace("W", "A")
    return f"{prefix}C{cdrh3}WGQG{suffix}"


def _make_fake_mmseqs(tmp_path: Path) -> str:
    script = tmp_path / "fake_mmseqs"
    script.write_text(_FAKE_MMSEQS_SCRIPT.replace("__PYTHON__", sys.executable), encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def _protein_backbone_atoms(
    seq: str,
    *,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    hairpin: bool = False,
    omit_o_on_first: bool = False,
) -> list[tuple[int, str, str, str, tuple[float, float, float]]]:
    """Return ``(res_seq_1based, comp_id, atom_name, element, xyz)`` tuples."""
    ox, oy, oz = origin
    rows: list[tuple[int, str, str, str, tuple[float, float, float]]] = []
    half = max(1, len(seq) // 2)
    for i, aa in enumerate(seq):
        comp = PROTEIN_1TO3[aa]
        if hairpin:
            if i < half:
                ca = (ox + i * 2.2, oy, oz)
                cb_dy = 1.0
            else:
                rev = i - half
                ca = (ox + (half - 1 - rev) * 2.2, oy + 5.0, oz)
                cb_dy = -1.0
        else:
            ca = (ox + i * 3.8, oy, oz)
            cb_dy = 1.0
        rows.append((i + 1, comp, "N", "N", (ca[0] - 0.5, ca[1] - 0.8, ca[2])))
        rows.append((i + 1, comp, "CA", "C", ca))
        rows.append((i + 1, comp, "C", "C", (ca[0] + 0.5, ca[1] + 0.8, ca[2])))
        if not (omit_o_on_first and i == 0):
            rows.append((i + 1, comp, "O", "O", (ca[0] + 1.2, ca[1] + 1.4, ca[2])))
        if aa != "G":
            rows.append((i + 1, comp, "CB", "C", (ca[0], ca[1] + cb_dy, ca[2] + 0.6)))
    return rows


def _rna_atoms(
    seq: str, *, origin: tuple[float, float, float]
) -> list[tuple[int, str, str, str, tuple[float, float, float]]]:
    ox, oy, oz = origin
    rows: list[tuple[int, str, str, str, tuple[float, float, float]]] = []
    for i, base in enumerate(seq):
        x = ox + i * 3.8
        rows.append((i + 1, base, "P", "P", (x - 0.8, oy, oz)))
        rows.append((i + 1, base, "C1'", "C", (x, oy, oz)))
        rows.append((i + 1, base, "C4'", "C", (x + 0.8, oy + 0.6, oz)))
        rows.append((i + 1, base, "O3'", "O", (x + 1.4, oy, oz + 0.5)))
    return rows


def _ligand_atoms(
    comp: str,
    names_elems_rel: list[tuple[str, str, tuple[float, float, float]]],
    *,
    origin: tuple[float, float, float],
) -> list[tuple[int, str, str, str, tuple[float, float, float]]]:
    ox, oy, oz = origin
    return [
        (1, comp, name, elem, (ox + dx, oy + dy, oz + dz))
        for name, elem, (dx, dy, dz) in names_elems_rel
    ]


_NAG_REL = [
    ("C1", "C", (0.0, 0.0, 0.0)),
    ("C2", "C", (1.2, 0.8, 0.0)),
    ("C3", "C", (2.5, 0.0, 0.0)),
    ("C4", "C", (2.5, -1.4, 0.0)),
    ("C5", "C", (1.2, -2.1, 0.0)),
    ("O5", "O", (0.0, -1.4, 0.0)),
]

_DRG_REL = [
    ("C1", "C", (1.4, 0.0, 0.0)),
    ("C2", "C", (0.7, 1.212, 0.0)),
    ("C3", "C", (-0.7, 1.212, 0.0)),
    ("C4", "C", (-1.4, 0.0, 0.0)),
    ("C5", "C", (-0.7, -1.212, 0.0)),
    ("C6", "C", (0.7, -1.212, 0.0)),
]


def _write_entry_cif(
    path: Path,
    pdb_id: str,
    *,
    release_date: str,
    chains: list[
        tuple[
            str,
            int,
            str,
            list[tuple[int, str]] | None,
            list[tuple[int, str, str, str, tuple[float, float, float]]],
        ]
    ],
    entities: list[tuple[int, str, str | None]],
    conns: list[tuple[str, str, int, str, str, str, int, str]] = (),
    resolution: float = 2.0,
) -> Path:
    """Write a complete miniature mmCIF file accepted by ``parse_mmcif_entry``.

    Each chain tuple is ``(asym_id, entity_id, group_pdb, poly_seq_or_none, atoms)``.
    Each entity tuple is ``(entity_id, entity_type, poly_type_or_none)``.
    """
    lines = [
        f"data_{pdb_id.upper()}",
        f"_entry.id {pdb_id.upper()}",
        "_exptl.method 'X-RAY DIFFRACTION'",
        f"_refine.ls_d_res_high {resolution:.2f}",
        f"_pdbx_audit_revision_history.revision_date {release_date}",
        "loop_",
        "_entity.id",
        "_entity.type",
    ]
    for eid, etype, _ in entities:
        lines.append(f"{eid} {etype}")

    poly_entities = [(eid, ptype) for eid, _, ptype in entities if ptype is not None]
    if poly_entities:
        lines.extend(["loop_", "_entity_poly.entity_id", "_entity_poly.type"])
        for eid, ptype in poly_entities:
            lines.append(f"{eid} '{ptype}'")

        seen_poly_seq: set[int] = set()
        poly_seq_lines: list[str] = []
        for _, eid, _, poly_seq, _ in chains:
            if poly_seq is None or eid in seen_poly_seq:
                continue
            seen_poly_seq.add(eid)
            for num, mon in poly_seq:
                poly_seq_lines.append(f"{eid} {num} {mon}")
        if poly_seq_lines:
            lines.extend(
                [
                    "loop_",
                    "_entity_poly_seq.entity_id",
                    "_entity_poly_seq.num",
                    "_entity_poly_seq.mon_id",
                    *poly_seq_lines,
                ]
            )

    lines.extend(["loop_", "_struct_asym.id", "_struct_asym.entity_id"])
    for asym_id, eid, _, _, _ in chains:
        lines.append(f"{asym_id} {eid}")

    if conns:
        lines.extend(
            [
                "loop_",
                "_struct_conn.id",
                "_struct_conn.conn_type_id",
                "_struct_conn.ptnr1_label_asym_id",
                "_struct_conn.ptnr1_label_comp_id",
                "_struct_conn.ptnr1_label_seq_id",
                "_struct_conn.ptnr1_auth_seq_id",
                "_struct_conn.ptnr1_pdbx_PDB_ins_code",
                "_struct_conn.ptnr1_label_atom_id",
                "_struct_conn.ptnr1_symmetry",
                "_struct_conn.ptnr2_label_asym_id",
                "_struct_conn.ptnr2_label_comp_id",
                "_struct_conn.ptnr2_label_seq_id",
                "_struct_conn.ptnr2_auth_seq_id",
                "_struct_conn.ptnr2_pdbx_PDB_ins_code",
                "_struct_conn.ptnr2_label_atom_id",
                "_struct_conn.ptnr2_symmetry",
            ]
        )
        for ci, (a1, c1, s1, at1, a2, c2, s2, at2) in enumerate(conns, start=1):
            lseq1 = "." if c1 in ("NAG", "DRG", "GOL") else str(s1)
            lseq2 = "." if c2 in ("NAG", "DRG", "GOL") else str(s2)
            lines.append(
                f"cov{ci} covale {a1} {c1} {lseq1} {s1} ? {at1} 1_555 "
                f"{a2} {c2} {lseq2} {s2} ? {at2} 1_555"
            )

    asym_csv = ",".join(asym_id for asym_id, *_ in chains)
    lines.extend(
        [
            "_pdbx_struct_assembly.id 1",
            "_pdbx_struct_assembly.details author_defined_assembly",
            "_pdbx_struct_assembly_gen.assembly_id 1",
            "_pdbx_struct_assembly_gen.oper_expression 1",
            f"_pdbx_struct_assembly_gen.asym_id_list {asym_csv}",
            "_pdbx_struct_oper_list.id 1",
            "_pdbx_struct_oper_list.type 'identity operation'",
            "_pdbx_struct_oper_list.matrix[1][1] 1.0",
            "_pdbx_struct_oper_list.matrix[1][2] 0.0",
            "_pdbx_struct_oper_list.matrix[1][3] 0.0",
            "_pdbx_struct_oper_list.vector[1] 0.0",
            "_pdbx_struct_oper_list.matrix[2][1] 0.0",
            "_pdbx_struct_oper_list.matrix[2][2] 1.0",
            "_pdbx_struct_oper_list.matrix[2][3] 0.0",
            "_pdbx_struct_oper_list.vector[2] 0.0",
            "_pdbx_struct_oper_list.matrix[3][1] 0.0",
            "_pdbx_struct_oper_list.matrix[3][2] 0.0",
            "_pdbx_struct_oper_list.matrix[3][3] 1.0",
            "_pdbx_struct_oper_list.vector[3] 0.0",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_entity_id",
            "_atom_site.label_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_asym_id",
            "_atom_site.pdbx_PDB_model_num",
        ]
    )
    serial = 1
    for asym_id, eid, group_pdb, poly_seq, atoms in chains:
        for res_seq, comp, atom_name, elem, (x, y, z) in atoms:
            label_seq = "." if poly_seq is None else str(res_seq)
            lines.append(
                f"{group_pdb} {serial} {elem} {atom_name} . {comp} {asym_id} {eid} "
                f"{label_seq} ? {x:.3f} {y:.3f} {z:.3f} 1.00 20.0 {res_seq} {asym_id} 1"
            )
            serial += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _poly_prot(seq: str) -> list[tuple[int, str]]:
    return [(i + 1, PROTEIN_1TO3[aa]) for i, aa in enumerate(seq)]


def _poly_rna(seq: str) -> list[tuple[int, str]]:
    return [(i + 1, b) for i, b in enumerate(seq)]


def _build_trimeric_abag_cif(
    path: Path,
    pdb_id: str,
    *,
    release_date: str,
    ag_seq: str,
    vh_seq: str,
    vl_seq: str,
    include_glycan_on_a: bool = False,
) -> Path:
    """Build a 3-protomer antigen + 3-Fab complex where H1/L1 bridges protomers A and B.

    Protomer C is far away from H1/L1, while H2/L2 and H3/L3 sit near B/C respectively.
    """
    ag_a = _protein_backbone_atoms(ag_seq, origin=(0.0, 0.0, 0.0))
    ag_b = _protein_backbone_atoms(ag_seq, origin=(0.0, 5.2, 0.0))
    ag_c = _protein_backbone_atoms(ag_seq, origin=(0.0, 50.0, 0.0))
    # H1 bridges A (y=0) and B (y=5.2) closely (~3.3-3.8 A, zero clashes) and misses C (y=50).
    h1 = _protein_backbone_atoms(vh_seq, origin=(0.0, 2.6, 3.3))
    l1 = _protein_backbone_atoms(vl_seq, origin=(0.0, 2.6, 8.3))
    # H2/L2 and H3/L3 are separated along Y so 460 A-long extended chains never overlap.
    h2 = _protein_backbone_atoms(vh_seq, origin=(0.0, 25.0, 4.2))
    l2 = _protein_backbone_atoms(vl_seq, origin=(0.0, 25.0, 9.2))
    h3 = _protein_backbone_atoms(vh_seq, origin=(0.0, 50.0, 4.6))
    l3 = _protein_backbone_atoms(vl_seq, origin=(0.0, 50.0, 9.6))

    entities: list[tuple[int, str, str | None]] = [
        (1, "polymer", "polypeptide(L)"),
        (2, "polymer", "polypeptide(L)"),
        (3, "polymer", "polypeptide(L)"),
    ]
    chains: list[
        tuple[
            str,
            int,
            str,
            list[tuple[int, str]] | None,
            list[tuple[int, str, str, str, tuple[float, float, float]]],
        ]
    ] = [
        ("A", 1, "ATOM", _poly_prot(ag_seq), ag_a),
        ("B", 1, "ATOM", _poly_prot(ag_seq), ag_b),
        ("C", 1, "ATOM", _poly_prot(ag_seq), ag_c),
        ("H1", 2, "ATOM", _poly_prot(vh_seq), h1),
        ("L1", 3, "ATOM", _poly_prot(vl_seq), l1),
        ("H2", 2, "ATOM", _poly_prot(vh_seq), h2),
        ("L2", 3, "ATOM", _poly_prot(vl_seq), l2),
        ("H3", 2, "ATOM", _poly_prot(vh_seq), h3),
        ("L3", 3, "ATOM", _poly_prot(vl_seq), l3),
    ]
    conns: list[tuple[str, str, int, str, str, str, int, str]] = []
    if include_glycan_on_a:
        entities.append((4, "non-polymer", None))
        nag_atoms = _ligand_atoms("NAG", _NAG_REL, origin=(7.6, -4.2, 0.0))
        chains.append(("G1", 4, "HETATM", None, nag_atoms))
        conns.append(("A", PROTEIN_1TO3[ag_seq[2]], 3, "CB", "G1", "NAG", 1, "C1"))
    return _write_entry_cif(
        path,
        pdb_id,
        release_date=release_date,
        entities=entities,
        chains=chains,
        conns=conns,
    )


def _setup_mini_wwpdb(tmp_path: Path) -> dict[str, Path]:
    raw_dir = tmp_path / "raw"
    mmcif_dir = raw_dir / "mmcif"
    mmcif_dir.mkdir(parents=True, exist_ok=True)

    components_cif = raw_dir / "components.cif.gz"
    with gzip.open(components_cif, "wt", encoding="utf-8") as fh:
        fh.write(_MINI_COMPONENTS_CIF)

    # Pre-cutoff monomers (8 entries so global shuffling is unmistakably non-sorted).
    for idx in range(1, 9):
        pdb_id = f"1m0{idx}"
        seq = _make_seq(100 + idx, 55)
        _write_entry_cif(
            mmcif_dir / f"{pdb_id}.cif",
            pdb_id,
            release_date="2020-05-01",
            entities=[(1, "polymer", "polypeptide(L)")],
            chains=[
                (
                    "A",
                    1,
                    "ATOM",
                    _poly_prot(seq),
                    _protein_backbone_atoms(seq, hairpin=True, omit_o_on_first=(idx == 1)),
                )
            ],
        )

    # Pre-cutoff trimeric Ab-Ag (must stay full unsliced 9-chain assembly in train/).
    train_ag_seq = _make_seq(200, 16)
    train_vh_seq = _make_vh_seq(201, "TRNYGMDVAA")
    train_vl_seq = _make_seq(202, 20)
    _build_trimeric_abag_cif(
        mmcif_dir / "1t01.cif",
        "1t01",
        release_date="2021-01-10",
        ag_seq=train_ag_seq,
        vh_seq=train_vh_seq,
        vl_seq=train_vl_seq,
        include_glycan_on_a=False,
    )

    # Post-cutoff monomer (len 60, compact hairpin, high bb_frac, >= 12 LR contacts).
    eval_mono_seq = _make_seq(300, 60)
    _write_entry_cif(
        mmcif_dir / "2m01.cif",
        "2m01",
        release_date="2022-06-01",
        entities=[(1, "polymer", "polypeptide(L)")],
        chains=[
            (
                "A",
                1,
                "ATOM",
                _poly_prot(eval_mono_seq),
                _protein_backbone_atoms(eval_mono_seq, hairpin=True, omit_o_on_first=True),
            )
        ],
    )

    # Post-cutoff glycosylated PPI (2 contacting protein chains + attached NAG).
    ppi_a = _make_seq(310, 18)
    ppi_b = _make_seq(311, 18)
    _write_entry_cif(
        mmcif_dir / "2p01.cif",
        "2p01",
        release_date="2022-07-01",
        entities=[
            (1, "polymer", "polypeptide(L)"),
            (2, "polymer", "polypeptide(L)"),
            (3, "non-polymer", None),
        ],
        chains=[
            ("A", 1, "ATOM", _poly_prot(ppi_a), _protein_backbone_atoms(ppi_a, origin=(0, 0, 0))),
            ("B", 2, "ATOM", _poly_prot(ppi_b), _protein_backbone_atoms(ppi_b, origin=(0, 3.8, 0))),
            ("G", 3, "HETATM", None, _ligand_atoms("NAG", _NAG_REL, origin=(7.6, -3.5, 0.0))),
        ],
        conns=[("A", PROTEIN_1TO3[ppi_a[2]], 3, "CB", "G", "NAG", 1, "C1")],
    )

    # Post-cutoff trimeric Ab-Ag with quaternary epitope across protomers A and B + glycan on A.
    eval_ag_seq = _make_seq(320, 16)
    eval_vh_seq = _make_vh_seq(321, "EVLSPWYKQQ")
    eval_vl_seq = _make_seq(322, 20)
    _build_trimeric_abag_cif(
        mmcif_dir / "2a01.cif",
        "2a01",
        release_date="2022-08-01",
        ag_seq=eval_ag_seq,
        vh_seq=eval_vh_seq,
        vl_seq=eval_vl_seq,
        include_glycan_on_a=True,
    )

    # Post-cutoff Prot-RNA complex.
    na_prot_seq = _make_seq(330, 18)
    na_rna_seq = "ACGUACGUAC"
    _write_entry_cif(
        mmcif_dir / "2n01.cif",
        "2n01",
        release_date="2022-09-01",
        entities=[
            (1, "polymer", "polypeptide(L)"),
            (2, "polymer", "polyribonucleotide"),
        ],
        chains=[
            (
                "A",
                1,
                "ATOM",
                _poly_prot(na_prot_seq),
                _protein_backbone_atoms(na_prot_seq, origin=(0.0, 0.0, 0.0)),
            ),
            ("R", 2, "ATOM", _poly_rna(na_rna_seq), _rna_atoms(na_rna_seq, origin=(0.0, 3.8, 0.0))),
        ],
    )

    # Post-cutoff Prot-Ligand complex with symmetric 6-carbon DRG drug ligand.
    lig_prot_seq = _make_seq(340, 20)
    _write_entry_cif(
        mmcif_dir / "2l01.cif",
        "2l01",
        release_date="2022-10-01",
        entities=[
            (1, "polymer", "polypeptide(L)"),
            (2, "non-polymer", None),
        ],
        chains=[
            (
                "A",
                1,
                "ATOM",
                _poly_prot(lig_prot_seq),
                _protein_backbone_atoms(lig_prot_seq, origin=(0.0, 0.0, 0.0)),
            ),
            ("D", 2, "HETATM", None, _ligand_atoms("DRG", _DRG_REL, origin=(3.8, 5.2, 0.0))),
        ],
    )

    # SAbDab TSV for both trimeric Ab-Ag entries.
    sabdab_tsv = raw_dir / "sabdab_summary_all.tsv"
    sabdab_lines = [
        "pdb\tHchain\tLchain\tantigen_chain\tantigen_type",
        "1t01\tH1\tL1\tA|B|C\tprotein",
        "1t01\tH2\tL2\tA|B|C\tprotein",
        "1t01\tH3\tL3\tA|B|C\tprotein",
        "2a01\tH1\tL1\tA|B|C\tprotein",
        "2a01\tH2\tL2\tA|B|C\tprotein",
        "2a01\tH3\tL3\tA|B|C\tprotein",
    ]
    sabdab_tsv.write_text("\n".join(sabdab_lines) + "\n", encoding="utf-8")

    return {
        "raw_dir": raw_dir,
        "mmcif_dir": mmcif_dir,
        "components_cif": components_cif,
        "sabdab_tsv": sabdab_tsv,
    }


def _expected_shuffled_order(ids: list[str], seed: int, n_buckets: int) -> list[str]:
    buckets: dict[int, list[str]] = {}
    for row_id in ids:
        digest = hashlib.blake2b(f"{seed}:{row_id}".encode(), digest_size=8).digest()
        b = int.from_bytes(digest, "big") % n_buckets
        buckets.setdefault(b, []).append(row_id)
    out: list[str] = []
    for b in sorted(buckets):
        arr = np.asarray(buckets[b], dtype=object)
        perm = np.random.default_rng(seed + b).permutation(len(arr))
        out.extend(str(x) for x in arr[perm])
    return out


def _run_mini_pipeline(tmp_path: Path) -> tuple[dict[str, Path], str]:
    from tools.fold_data.cli import app

    runner = CliRunner()
    inputs = _setup_mini_wwpdb(tmp_path)
    fake_mmseqs = _make_fake_mmseqs(tmp_path)
    work_dir = tmp_path / "work"
    ccd_parquet = work_dir / "ccd_index.parquet"
    parsed_dir = work_dir / "parsed"
    split_dir = work_dir / "splits"
    out_dir = tmp_path / "out"

    res = runner.invoke(
        app, ["index-ccd", str(inputs["components_cif"]), str(ccd_parquet), "--workers", "1"]
    )
    assert res.exit_code == 0, res.output

    res = runner.invoke(
        app,
        [
            "parse-wwpdb",
            str(inputs["mmcif_dir"]),
            str(ccd_parquet),
            str(parsed_dir),
            "--sabdab-tsv",
            str(inputs["sabdab_tsv"]),
            "--workers",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output

    res = runner.invoke(
        app,
        [
            "cluster-and-split",
            str(parsed_dir),
            str(ccd_parquet),
            str(split_dir),
            "--cutoff-date",
            "2021-09-30",
            "--mmseqs",
            fake_mmseqs,
            "--threads",
            "1",
            "--seed",
            "42",
        ],
    )
    assert res.exit_code == 0, res.output

    res = runner.invoke(
        app,
        [
            "write-shards",
            str(parsed_dir),
            str(split_dir),
            str(out_dir),
            "--n-buckets",
            "4",
            "--train-row-group-size",
            "4",
            "--train-rows-per-shard",
            "5",
            "--eval-row-group-size",
            "256",
            "--seed",
            "42",
        ],
    )
    assert res.exit_code == 0, res.output

    res = runner.invoke(app, ["verify", str(out_dir), "--crop-size", "64"])
    assert res.exit_code == 0, res.output

    return {
        **inputs,
        "work_dir": work_dir,
        "ccd_parquet": ccd_parquet,
        "parsed_dir": parsed_dir,
        "split_dir": split_dir,
        "out_dir": out_dir,
    }, fake_mmseqs


def test_end_to_end_pipeline_from_mmcif_to_verified_shards(tmp_path: Path) -> None:
    """Review Focus #3: full mmCIF -> verified v2 shards with unsliced train & sliced ab_ag."""
    from tools.fold_data.verify import verify_dataset_dir

    paths, _ = _run_mini_pipeline(tmp_path)
    out_dir = paths["out_dir"]

    # 1. Verify train/ shards: full unsliced trimeric Ab-Ag, shuffled, weights & provenance.
    train_shards = sorted((out_dir / "train").glob("shard-*.parquet"))
    assert len(train_shards) == 2  # 9 rows split at train_rows_per_shard=5

    train_ids: list[str] = []
    train_trimeric_found = False
    for shard in train_shards:
        pf = pq.ParquetFile(shard)
        names = set(pf.schema_arrow.names)
        assert set(STRUCTURE_SCHEMA.names).issubset(names)
        assert "sampling_weight" in names
        for col in ("source_dataset", "release_date", "resolution", "method"):
            assert col in names
        for rg_idx in range(pf.num_row_groups):
            assert pf.metadata.row_group(rg_idx).num_rows <= 4
        tbl = pq.read_table(shard)
        for row_idx in range(tbl.num_rows):
            cpx = table_row_to_complex(tbl, row_idx)
            train_ids.append(cpx.id)
            if cpx.id.startswith("1t01"):
                train_trimeric_found = True
                assert len(cpx.chains) == 9
                assert {ch.chain_id for ch in cpx.chains} == {
                    "A",
                    "B",
                    "C",
                    "H1",
                    "L1",
                    "H2",
                    "L2",
                    "H3",
                    "L3",
                }
            w = float(tbl.column("sampling_weight")[row_idx].as_py())
            assert np.isfinite(w) and w > 0.0

    assert train_trimeric_found
    assert len(train_ids) == 9
    assert train_ids != sorted(train_ids)
    assert train_ids == _expected_shuffled_order(sorted(train_ids), seed=42, n_buckets=4)

    ds = StructureDataset(out_dir / "train", crop_size=64, shuffle_shards=False, shuffle_rows=False)
    sample_rows = [row for _, row in zip(range(4), ds, strict=False)]
    assert len(sample_rows) == 4
    batch = collate_rows(sample_rows, crop_size=64)
    assert batch.features.token_mask.shape[0] == 4

    # 2. Verify sliced Ab-Ag eval cohort keeps 1 Fab + both contacting antigen protomers + glycan.
    abag_dirs = [
        d for d in (out_dir / "eval" / "valid_ab_ag", out_dir / "eval" / "test_ab_ag") if d.is_dir()
    ]
    assert len(abag_dirs) == 1
    abag_targets, abag_cov = load_complex_targets(abag_dirs[0])
    assert abag_cov.selected == 1
    abag = abag_targets[0]
    assert abag.entry_id.startswith("2a01")
    kept_chains = {ch.chain_id for ch in abag.complex.chains}
    assert {"H1", "L1", "A", "B", "G1"}.issubset(kept_chains)
    assert "C" not in kept_chains
    assert not ({"H2", "L2", "H3", "L3"} & kept_chains)
    assert abag.scored_ligand_chains == ()

    # Compare sliced token count against full parsed 2a01 complex.
    parsed_2a01_tokens = None
    for part in sorted(paths["parsed_dir"].glob("part-*.parquet")):
        tbl = pq.read_table(part)
        for row_idx in range(tbl.num_rows):
            cpx = table_row_to_complex(tbl, row_idx)
            if cpx.id.startswith("2a01"):
                parsed_2a01_tokens = cpx.num_tokens
    assert parsed_2a01_tokens is not None
    assert abag.complex.num_tokens < parsed_2a01_tokens

    # 3. Verify all remaining eval cohorts load cleanly via oplm loaders.
    mono_targets, mono_cov = load_targets(out_dir / "eval" / "test_monomer")
    assert mono_cov.selected == 1
    assert mono_targets[0].entry_id.startswith("2m01")

    ppi_targets, ppi_cov = load_complex_targets(out_dir / "eval" / "test_prot_prot")
    assert ppi_cov.selected == 1
    assert ppi_targets[0].entry_id.startswith("2p01")
    assert ppi_targets[0].scored_ligand_chains == ()
    assert any(ch.mol_type == MolType.LIGAND for ch in ppi_targets[0].complex.chains)

    na_targets, na_cov = load_complex_targets(out_dir / "eval" / "test_na")
    assert na_cov.selected == 1
    assert na_targets[0].entry_id.startswith("2n01")
    assert na_targets[0].scored_ligand_chains == ()

    pl_targets, pl_cov = load_complex_targets(out_dir / "eval" / "test_prot_ligand")
    assert pl_cov.selected == 1
    assert pl_targets[0].entry_id.startswith("2l01")
    assert pl_targets[0].scored_ligand_chains == ("D",)
    assert pl_targets[0].complex.sym_atom_groups is not None

    # 4. Verify eval_screen_db copied, summary.json written, manifest.parquet valid, verify ok.
    assert (out_dir / "eval" / "eval_screen_db" / "monomer_40.fasta").is_file()
    assert (out_dir / "eval" / "eval_screen_db" / "prot_ligand_pairs.parquet").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "train" / "summary.json").is_file()
    assert (out_dir / "_SUCCESS").is_file()

    manifest = pq.read_table(out_dir / "manifest.parquet").to_pylist()
    manifest_paths = {row["path"] for row in manifest}
    assert "train/shard-00000.parquet" in manifest_paths
    assert "train/shard-00001.parquet" in manifest_paths
    assert "eval/test_monomer/shard-00000.parquet" in manifest_paths
    assert "eval/eval_screen_db/monomer_40.fasta" in manifest_paths
    for row in manifest:
        fp = out_dir / row["path"]
        assert fp.is_file()
        assert fp.stat().st_size == row["bytes"]
        assert sha256_file(fp) == row["sha256"]
        if fp.suffix == ".parquet":
            assert pq.ParquetFile(fp).metadata.num_rows == row["rows"]

    report = verify_dataset_dir(out_dir, max_train_rows_check=128, crop_size=64)
    assert report["status"] == "ok"


def test_verify_catches_corrupt_unresolved_coords_and_bad_weight(tmp_path: Path) -> None:
    """Verifier rejects non-zero unresolved coords and non-positive/NaN sampling_weight."""
    from tools.fold_data.verify import verify_dataset_dir

    paths, _ = _run_mini_pipeline(tmp_path)
    out_dir = paths["out_dir"]

    # Mutate an unresolved atom coord to 1.0 in eval/test_monomer.
    bad_coords_dir = tmp_path / "bad_coords"
    shutil.copytree(out_dir, bad_coords_dir)
    mono_shard = bad_coords_dir / "eval" / "test_monomer" / "shard-00000.parquet"
    tbl = pq.read_table(mono_shard)
    row = tbl.to_pylist()[0]
    unresolved_idx = row["atom_resolved"].index(False)
    coords = list(row["atom_coords"])
    coords[unresolved_idx * 3] = 1.0
    row["atom_coords"] = coords
    pq.write_table(pa.Table.from_pylist([row], schema=tbl.schema), mono_shard)
    with pytest.raises(ValueError, match="unresolved"):
        verify_dataset_dir(bad_coords_dir, crop_size=64)

    # Mutate train sampling_weight to 0.0.
    bad_weight_dir = tmp_path / "bad_weight"
    shutil.copytree(out_dir, bad_weight_dir)
    train_shard = bad_weight_dir / "train" / "shard-00000.parquet"
    tbl = pq.read_table(train_shard)
    weights = tbl.column("sampling_weight").to_pylist()
    weights[0] = 0.0
    tbl = tbl.set_column(
        tbl.schema.get_field_index("sampling_weight"),
        "sampling_weight",
        pa.array(weights, type=pa.float32()),
    )
    pq.write_table(tbl, train_shard)
    with pytest.raises(ValueError, match="sampling_weight"):
        verify_dataset_dir(bad_weight_dir, crop_size=64)

    weights[0] = float("nan")
    tbl = tbl.set_column(
        tbl.schema.get_field_index("sampling_weight"),
        "sampling_weight",
        pa.array(weights, type=pa.float32()),
    )
    pq.write_table(tbl, train_shard)
    with pytest.raises(ValueError, match="sampling_weight"):
        verify_dataset_dir(bad_weight_dir, crop_size=64)


def test_cli_help_and_resumable_skip(tmp_path: Path) -> None:
    """CLI exposes all 8 commands; resumable stages skip on _SUCCESS; screen-distill works."""
    from tools.fold_data.cli import app

    proc = subprocess.run(
        [sys.executable, "-m", "tools.fold_data", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    for cmd in (
        "download",
        "index-ccd",
        "parse-wwpdb",
        "cluster-and-split",
        "write-shards",
        "verify",
        "screen-distill",
        "run-all",
    ):
        assert cmd in proc.stdout

    paths, fake_mmseqs = _run_mini_pipeline(tmp_path)
    runner = CliRunner()

    # Re-running write-shards without --force skips cleanly.
    summary_path = paths["out_dir"] / "summary.json"
    before_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    res = runner.invoke(
        app,
        [
            "write-shards",
            str(paths["parsed_dir"]),
            str(paths["split_dir"]),
            str(paths["out_dir"]),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "skip" in res.output.lower()
    after_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert after_summary["completed_utc"] == before_summary["completed_utc"]

    # Re-running index-ccd without --force skips cleanly.
    ccd_mtime = paths["ccd_parquet"].stat().st_mtime_ns
    res = runner.invoke(app, ["index-ccd", str(paths["components_cif"]), str(paths["ccd_parquet"])])
    assert res.exit_code == 0, res.output
    assert "skip" in res.output.lower()
    assert paths["ccd_parquet"].stat().st_mtime_ns == ccd_mtime

    # screen-distill flags leaking monomer and ignores clean monomer.
    distill_dir = tmp_path / "distill"
    distill_dir.mkdir()
    eval_mono_seq = _make_seq(300, 60)
    clean_seq = _make_seq(999, 60)
    from tools.fold_data.schemas import ASSEMBLY_META_SCHEMA

    meta_rows = [
        {
            "id": "distill_leak",
            "pdb_id": "dl01",
            "part_file": "p.parquet",
            "part_row": 0,
            "release_date": "2024-01-01",
            "resolution": 2.0,
            "method": "X-RAY DIFFRACTION",
            "num_chains": 1,
            "num_tokens": len(eval_mono_seq),
            "num_atoms": len(eval_mono_seq) * 5,
            "chain_ids": ["A"],
            "chain_author_ids": ["A"],
            "chain_mol_types": [int(MolType.PROTEIN)],
            "chain_sequences": [eval_mono_seq],
            "chain_entity_keys": [f"0:{eval_mono_seq}:"],
            "chain_has_modres": [False],
            "chain_resolved_frac": [1.0],
            "chain_backbone_resolved_frac": [1.0],
            "chain_long_range_contacts": [20],
            "ligand_chain_ids": [],
            "ligand_ccds": [],
            "ligand_heavy_atoms": [],
            "ligand_is_saccharide": [],
            "contacting_pairs_a": [],
            "contacting_pairs_b": [],
            "contacting_pairs_n": [],
            "is_sabdab_entry": False,
            "sabdab_h_asyms": [],
            "sabdab_l_asyms": [],
            "sabdab_ag_asyms_csv": [],
            "cdrh3_seqs": [],
        },
        {
            "id": "distill_clean",
            "pdb_id": "dc01",
            "part_file": "p.parquet",
            "part_row": 1,
            "release_date": "2024-01-01",
            "resolution": 2.0,
            "method": "X-RAY DIFFRACTION",
            "num_chains": 1,
            "num_tokens": len(clean_seq),
            "num_atoms": len(clean_seq) * 5,
            "chain_ids": ["A"],
            "chain_author_ids": ["A"],
            "chain_mol_types": [int(MolType.PROTEIN)],
            "chain_sequences": [clean_seq],
            "chain_entity_keys": [f"0:{clean_seq}:"],
            "chain_has_modres": [False],
            "chain_resolved_frac": [1.0],
            "chain_backbone_resolved_frac": [1.0],
            "chain_long_range_contacts": [20],
            "ligand_chain_ids": [],
            "ligand_ccds": [],
            "ligand_heavy_atoms": [],
            "ligand_is_saccharide": [],
            "contacting_pairs_a": [],
            "contacting_pairs_b": [],
            "contacting_pairs_n": [],
            "is_sabdab_entry": False,
            "sabdab_h_asyms": [],
            "sabdab_l_asyms": [],
            "sabdab_ag_asyms_csv": [],
            "cdrh3_seqs": [],
        },
    ]
    distill_meta = distill_dir / "meta-00000-00000.parquet"
    pq.write_table(pa.Table.from_pylist(meta_rows, schema=ASSEMBLY_META_SCHEMA), distill_meta)
    report_json = tmp_path / "distill_screen.json"
    res = runner.invoke(
        app,
        [
            "screen-distill",
            str(distill_dir),
            str(paths["out_dir"] / "eval" / "eval_screen_db"),
            str(report_json),
            "--ccd-index",
            str(paths["ccd_parquet"]),
            "--mmseqs",
            fake_mmseqs,
            "--threads",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    screen_report = json.loads(report_json.read_text(encoding="utf-8"))
    assert screen_report["excluded_ids"] == ["distill_leak"]
    assert screen_report["count"] == 1


def test_write_final_shards_sweeps_stale_tmp_buckets_on_retry(tmp_path: Path) -> None:
    """Stale .tmp_buckets_* left by a killed run is removed on retry and excluded from manifest."""
    from tools.fold_data.writer import write_final_shards

    paths, _ = _run_mini_pipeline(tmp_path)
    out_dir = paths["out_dir"]
    stale_dir = out_dir / ".tmp_buckets_stale"
    stale_dir.mkdir()
    stale_bucket = stale_dir / "bucket-00000.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3]}), stale_bucket)

    write_final_shards(
        paths["parsed_dir"],
        paths["split_dir"],
        out_dir,
        n_buckets=4,
        train_row_group_size=4,
        train_rows_per_shard=5,
        seed=42,
        force=True,
    )

    assert not stale_dir.exists()
    manifest_paths = {
        row["path"] for row in pq.read_table(out_dir / "manifest.parquet").to_pylist()
    }
    assert not any(".tmp_buckets_" in p for p in manifest_paths)


def test_write_final_shards_and_cli_reject_negative_seed(tmp_path: Path) -> None:
    """Negative seed fails immediately in write_final_shards and is rejected by CLI options."""
    from tools.fold_data.cli import app
    from tools.fold_data.writer import write_final_shards

    paths, _ = _run_mini_pipeline(tmp_path)
    fresh_out = tmp_path / "neg_seed_out"
    with pytest.raises(ValueError, match="seed"):
        write_final_shards(
            paths["parsed_dir"],
            paths["split_dir"],
            fresh_out,
            seed=-1,
        )
    assert not fresh_out.exists()

    runner = CliRunner()
    for subcmd in (
        ["write-shards", str(paths["parsed_dir"]), str(paths["split_dir"]), str(fresh_out)],
        ["cluster-and-split", str(paths["parsed_dir"]), str(paths["ccd_parquet"]), str(fresh_out)],
        ["run-all", str(paths["raw_dir"]), str(paths["work_dir"]), str(fresh_out)],
    ):
        res = runner.invoke(app, [*subcmd, "--seed", "-1"])
        assert res.exit_code != 0, f"{subcmd[0]} accepted --seed -1"
        assert "seed" in res.output.lower()


def test_write_final_shards_and_run_all_reject_missing_casp_dir(tmp_path: Path) -> None:
    """Explicit nonexistent casp_dir or --skip-download --include-casp raises FileNotFoundError."""
    from tools.fold_data.cli import app
    from tools.fold_data.writer import write_final_shards

    paths, fake_mmseqs = _run_mini_pipeline(tmp_path)
    missing_casp = tmp_path / "missing_casp"
    guarded_out = tmp_path / "guarded_out"
    guarded_out.mkdir()
    sentinel = guarded_out / "keep.txt"
    sentinel.write_text("intact", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="CASP"):
        write_final_shards(
            paths["parsed_dir"],
            paths["split_dir"],
            guarded_out,
            casp_dir=missing_casp,
            force=True,
        )
    assert sentinel.read_text(encoding="utf-8") == "intact"
    assert not (guarded_out / "_SUCCESS").exists()

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "run-all",
            str(paths["raw_dir"]),
            str(paths["work_dir"]),
            str(guarded_out),
            "--skip-download",
            "--include-casp",
            "--mmseqs",
            fake_mmseqs,
            "--force",
        ],
    )
    assert res.exit_code != 0
    assert isinstance(res.exception, FileNotFoundError)
    assert sentinel.read_text(encoding="utf-8") == "intact"
    assert not (guarded_out / "_SUCCESS").exists()
