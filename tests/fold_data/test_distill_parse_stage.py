"""Tests for archive/directory discovery, chunked parse-distill, and OpenProteinSet sync."""

from __future__ import annotations

import gzip
import io
import json
import stat
import sys
import tarfile
import zipfile
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq
import pytest
from tools.fold_data.ccd_index import find_heavy_atom_automorphisms
from tools.fold_data.distill import (
    derive_distill_entry_id,
    download_openproteinset,
    run_parse_distill,
)
from tools.fold_data.parse_stage import PART_SCHEMA
from tools.fold_data.schemas import CCD_INDEX_SCHEMA, DISTILL_META_SCHEMA, CCDEntry

from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.complex import table_row_to_complex

if TYPE_CHECKING:
    from pathlib import Path

_ELEM_SYMBOL = {6: "C", 7: "N", 8: "O", 15: "P", 16: "S"}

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


def _residue_atoms(
    conformers: ReferenceConformers,
    resname: str,
    origin: tuple[float, float, float],
) -> list[tuple[str, str, tuple[float, float, float]]]:
    tmpl = conformers[resname]
    ox, oy, oz = origin
    pos = tmpl.positions.numpy()
    return [
        (
            name,
            _ELEM_SYMBOL[int(elem)],
            (ox + float(xyz[0]), oy + float(xyz[1]), oz + float(xyz[2])),
        )
        for name, elem, xyz in zip(tmpl.atoms, tmpl.elements, pos, strict=True)
    ]


def _make_pdb_bytes(
    conformers: ReferenceConformers,
    residues: tuple[str, ...] = ("ALA", "GLY", "SER", "VAL"),
    *,
    bfactor: float = 85.0,
    x_offset: float = 0.0,
) -> bytes:
    lines: list[str] = []
    serial = 1
    for resseq, resname in enumerate(residues, start=1):
        for name, sym, (x, y, z) in _residue_atoms(
            conformers, resname, (x_offset + resseq * 6.0, 0.0, 0.0)
        ):
            atom_field = f" {name:<3s}" if len(name) < 4 else f"{name:<4s}"
            lines.append(
                f"ATOM  {serial:5d} {atom_field} {resname:>3s} A{resseq:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfactor:6.2f}          {sym:>2s}  "
            )
            serial += 1
    lines.append("TER")
    lines.append("END")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _make_cif_bytes(
    conformers: ReferenceConformers,
    residues: tuple[str, ...] = ("ALA", "GLY", "SER", "VAL"),
    *,
    bfactor: float = 92.0,
    x_offset: float = 0.0,
) -> bytes:
    seq_lines: list[str] = []
    atom_lines: list[str] = []
    serial = 1
    for resseq, resname in enumerate(residues, start=1):
        seq_lines.append(f"1 {resseq} {resname}")
        for name, sym, (x, y, z) in _residue_atoms(
            conformers, resname, (x_offset + resseq * 6.0, 0.0, 0.0)
        ):
            atom_lines.append(
                f"ATOM {serial} {sym} {name} . {resname} A 1 {resseq} ? "
                f"{x:.3f} {y:.3f} {z:.3f} 1.00 {bfactor:.2f} {resseq} A 1"
            )
            serial += 1
    text = f"""\
data_PRED
loop_
_entity.id
_entity.type
1 polymer
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
{chr(10).join(seq_lines)}
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
{_CIF_ATOM_HEADER}
{chr(10).join(atom_lines)}
"""
    return text.encode("utf-8")


def _write_tar(path: Path, members: list[tuple[str, bytes]], *, compress: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") if compress else tarfile.open(path, "w") as tf:
        for name, data in members:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def _write_zip(path: Path, members: list[tuple[str, bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members:
            zf.writestr(name, data)


def _read_parsed_outputs(out_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Read all part/meta shards from ``out_dir``, verifying schemas and part_file/part_row."""
    part_files = sorted(out_dir.glob("part-*.parquet"))
    meta_files = sorted(out_dir.glob("meta-*.parquet"))
    assert len(part_files) == len(meta_files)

    metas_by_id: dict[str, dict[str, Any]] = {}
    complexes_by_id: dict[str, Any] = {}
    for part_file, meta_file in zip(part_files, meta_files, strict=True):
        ptbl = pq.read_table(part_file)
        mtbl = pq.read_table(meta_file)
        assert ptbl.schema == PART_SCHEMA
        assert mtbl.schema == DISTILL_META_SCHEMA
        assert ptbl.num_rows == mtbl.num_rows
        for row_i in range(mtbl.num_rows):
            mrow = mtbl.slice(row_i, 1).to_pylist()[0]
            assert mrow["part_file"] == part_file.name
            assert mrow["part_row"] == row_i
            cpx = table_row_to_complex(ptbl, row_i)
            assert cpx.id == mrow["id"]
            assert cpx.is_distillation is True
            assert ptbl.column("source_dataset")[row_i].as_py() == mrow["source_dataset"]
            assert ptbl.column("method")[row_i].as_py() == "PREDICTED"
            assert mrow["id"] not in metas_by_id, f"Duplicate entry id {mrow['id']!r}"
            metas_by_id[mrow["id"]] = mrow
            complexes_by_id[mrow["id"]] = cpx
    return metas_by_id, complexes_by_id


def _write_mini_ccd_index(path: Path) -> Path:
    import pyarrow as pa

    elements = (6, 8)
    charges = (0, 0)
    bonds = ((0, 1, 1),)
    perms = find_heavy_atom_automorphisms(elements, charges, bonds)
    entry = CCDEntry(
        code="GOL",
        chem_type="NON-POLYMER",
        is_saccharide=False,
        parent_comp_id=None,
        smiles="CO",
        valid=True,
        atom_names=("C1", "O1"),
        atom_elements=elements,
        atom_charges=charges,
        leaving_flags=(False, False),
        bonds_src=(0,),
        bonds_dst=(1,),
        bonds_order=(1,),
        ref_pos=(-0.7, 0.0, 0.0, 0.7, 0.0, 0.0),
        fp_bytes=bytes(256),
        sym_perms=tuple(i for p in perms for i in p) if len(perms) > 1 else None,
        sym_n_perms=len(perms),
    )
    table = pa.Table.from_pylist([entry.to_arrow_dict()], schema=CCD_INDEX_SCHEMA)
    pq.write_table(table, path)
    return path


def test_derive_distill_entry_id_rules() -> None:
    assert derive_distill_entry_id("", "aa/U1/pdb/U1") == "aa_U1"
    assert derive_distill_entry_id("", "t1/pdb/ranked_0") == "t1_ranked_0"
    assert derive_distill_entry_id("", "t2/pdb/ranked_0") == "t2_ranked_0"
    assert derive_distill_entry_id("archive_a", "AF-P1-F1") == "archive_a__AF-P1-F1"
    assert derive_distill_entry_id("ops", "aa/U1/pdb/U1") == "ops__aa_U1"
    assert derive_distill_entry_id("", "pdb") == "pdb"
    assert derive_distill_entry_id("", "./aa/U1/PDB/U1") == "aa_U1"


def test_derive_id_nested_archives_and_dual_format_dedup(tmp_path: Path) -> None:
    """Review Focus 3: nested archives, OpenProteinSet/generic IDs, .cif > .pdb dedup, resume."""
    conformers = ReferenceConformers.load()
    raw_dir = tmp_path / "distill_raw"
    out_dir = tmp_path / "parsed"

    # Distinct coordinates and B-factors so .cif vs .pdb choice is unambiguously verifiable.
    pdb_decoy = _make_pdb_bytes(conformers, bfactor=55.0, x_offset=100.0)
    cif_winner_p1 = _make_cif_bytes(conformers, bfactor=91.0, x_offset=10.0)
    cif_winner_p2 = _make_cif_bytes(conformers, bfactor=93.0, x_offset=20.0)
    cif_winner_p3 = _make_cif_bytes(conformers, bfactor=95.0, x_offset=30.0)
    pdb_only_u1 = _make_pdb_bytes(conformers, bfactor=84.0, x_offset=0.0)
    pdb_only_t1 = _make_pdb_bytes(conformers, bfactor=81.0, x_offset=1.0)
    pdb_only_t2 = _make_pdb_bytes(conformers, bfactor=82.0, x_offset=2.0)
    pdb_only_tgz = _make_pdb_bytes(conformers, bfactor=77.0, x_offset=40.0)
    cif_zip = _make_cif_bytes(conformers, bfactor=88.0, x_offset=50.0)

    # 1. Loose OpenProteinSet-style and generic target directories
    u1_path = raw_dir / "aa" / "U1" / "pdb" / "U1.pdb"
    u1_path.parent.mkdir(parents=True, exist_ok=True)
    u1_path.write_bytes(pdb_only_u1)

    t1_path = raw_dir / "t1" / "pdb" / "ranked_0.pdb"
    t1_path.parent.mkdir(parents=True, exist_ok=True)
    t1_path.write_bytes(pdb_only_t1)

    t2_path = raw_dir / "t2" / "pdb" / "ranked_0.pdb"
    t2_path.parent.mkdir(parents=True, exist_ok=True)
    t2_path.write_bytes(pdb_only_t2)

    # Dotfiles and *.tmp files must be ignored
    (raw_dir / ".hidden.pdb").write_bytes(pdb_decoy)
    (raw_dir / ".hidden_dir").mkdir(parents=True, exist_ok=True)
    (raw_dir / ".hidden_dir" / "ignored.pdb").write_bytes(pdb_decoy)
    (raw_dir / "partial.pdb.tmp").write_bytes(pdb_decoy)
    (raw_dir / "partial.tar.gz.tmp").write_bytes(b"not a tar")

    # 2. Nested uncompressed .tar: pdb listed BEFORE cif
    _write_tar(
        raw_dir / "archives" / "batch_tar.tar",
        [
            ("AF-P1-F1.pdb.gz", gzip.compress(pdb_decoy)),
            ("AF-P1-F1.cif.gz", gzip.compress(cif_winner_p1)),
            ("._AF-P1-F1.pdb.gz", gzip.compress(pdb_decoy)),
            ("README.txt", b"ignore me"),
        ],
        compress=False,
    )

    # 3. Nested streaming .tar.gz:
    #    - AF-P2-F1: cif listed BEFORE pdb
    #    - AF-P3-F1: pdb listed BEFORE cif
    #    - AF-P4-F1: pdb-only (must still be emitted when archive finishes)
    _write_tar(
        raw_dir / "archives" / "batch_tgz.tar.gz",
        [
            ("./AF-P2-F1.cif.gz", gzip.compress(cif_winner_p2)),
            ("./AF-P2-F1.pdb.gz", gzip.compress(pdb_decoy)),
            ("./AF-P3-F1.pdb.gz", gzip.compress(pdb_decoy)),
            ("./AF-P3-F1.cif.gz", gzip.compress(cif_winner_p3)),
            ("./AF-P4-F1.pdb.gz", gzip.compress(pdb_only_tgz)),
            ("./notes.tmp", b"ignore"),
        ],
        compress=True,
    )

    # 4. Nested .zip archive (with both a dual-format pair and a unique entry)
    _write_zip(
        raw_dir / "archives" / "batch_zip.zip",
        [
            ("AF-Z1-F1.pdb.gz", gzip.compress(pdb_decoy)),
            ("AF-Z1-F1.cif.gz", gzip.compress(cif_zip)),
            ("__MACOSX/._AF-Z1-F1.cif.gz", b"junk"),
        ],
    )

    summary = run_parse_distill(
        [raw_dir],
        out_dir,
        source_name="afdb_test",
        rows_per_part=3,
    )
    assert summary["parsed"] == 8
    assert summary["skipped"] == 0
    assert summary["files_seen"] == 8
    assert (out_dir / "_SUCCESS").is_file()
    assert (out_dir / "parse_summary.json").is_file()
    assert len(summary["parts"]) == 3  # 8 rows with rows_per_part=3 -> 3 + 3 + 2

    metas, complexes = _read_parsed_outputs(out_dir)
    assert len(metas) == 8
    assert all(m["source_dataset"] == "afdb_test" for m in metas.values())
    assert all(m["method"] == "PREDICTED" for m in metas.values())

    def _find_single(suffix: str) -> str:
        matches = [eid for eid in metas if eid.endswith(suffix)]
        assert len(matches) == 1, f"Expected 1 ID ending with {suffix!r}, got {matches}"
        return matches[0]

    # OpenProteinSet collapsed trailing U1 and dropped /pdb/; generic t1/t2 stay distinct
    id_u1 = _find_single("__aa_U1")
    id_t1 = _find_single("__t1_ranked_0")
    id_t2 = _find_single("__t2_ranked_0")
    assert len({id_u1, id_t1, id_t2}) == 3

    # Dual-format pairs in .tar, .tar.gz (both orders!), and .zip MUST resolve to .cif
    for suffix, expected_plddt, expected_x_shift in (
        ("__AF-P1-F1", 0.91, 10.0),
        ("__AF-P2-F1", 0.93, 20.0),
        ("__AF-P3-F1", 0.95, 30.0),
        ("__AF-Z1-F1", 0.88, 50.0),
    ):
        eid = _find_single(suffix)
        assert metas[eid]["mean_plddt"] == pytest.approx(expected_plddt, abs=1e-4)
        cpx = complexes[eid]
        assert float(np.mean(cpx.atom_plddt)) == pytest.approx(expected_plddt, abs=1e-4)
        # First residue N is near x_offset + 6.0 (decoy pdb would be near 106.0)
        min_x = float(np.min(cpx.atom_coords[:, 0]))
        assert abs(min_x - (expected_x_shift + 6.0)) < 5.0

    # PDB-only entry inside .tar.gz must also be emitted
    id_p4 = _find_single("__AF-P4-F1")
    assert metas[id_p4]["mean_plddt"] == pytest.approx(0.77, abs=1e-4)

    # Resume skips cleanly without overwriting existing shards
    sentinel_part = out_dir / summary["parts"][0]
    mtime_before = sentinel_part.stat().st_mtime_ns
    resumed = run_parse_distill([raw_dir], out_dir, source_name="afdb_test", rows_per_part=3)
    assert resumed["resumed_skip"] is True
    assert resumed["parsed"] == 8
    assert sentinel_part.stat().st_mtime_ns == mtime_before

    # force=True re-runs and refreshes shards
    forced = run_parse_distill(
        [raw_dir],
        out_dir,
        source_name="afdb_forced",
        rows_per_part=10,
        force=True,
    )
    assert forced.get("resumed_skip") is not True
    assert forced["parsed"] == 8
    assert len(forced["parts"]) == 1
    forced_metas, _ = _read_parsed_outputs(out_dir)
    assert len(forced_metas) == 8
    assert all(m["source_dataset"] == "afdb_forced" for m in forced_metas.values())


def test_parse_distill_multi_chunk_union_and_workers(tmp_path: Path) -> None:
    """Multi-chunk + multi-worker runs partition cleanly and union to the single-chunk run."""
    conformers = ReferenceConformers.load()
    raw_dir = tmp_path / "multi_raw"

    # Loose files
    for idx in range(5):
        p = raw_dir / f"loose_{idx}" / "pdb" / f"target_{idx}.pdb"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_make_pdb_bytes(conformers, bfactor=75.0 + idx, x_offset=float(idx)))

    # Multiple .tar.gz archives (len(archives) == 3 >= num_chunks == 2)
    # including dual-format pairs in both orders and a corrupt entry to verify skip_counts
    pdb_decoy = _make_pdb_bytes(conformers, bfactor=40.0, x_offset=200.0)
    for arch_idx in range(3):
        members: list[tuple[str, bytes]] = [
            (
                f"P{arch_idx}_A.pdb.gz",
                gzip.compress(pdb_decoy),
            ),
            (
                f"P{arch_idx}_A.cif.gz",
                gzip.compress(
                    _make_cif_bytes(conformers, bfactor=85.0 + arch_idx, x_offset=10.0 * arch_idx)
                ),
            ),
            (
                f"P{arch_idx}_B.cif.gz",
                gzip.compress(
                    _make_cif_bytes(conformers, bfactor=90.0 + arch_idx, x_offset=15.0 * arch_idx)
                ),
            ),
            (
                f"P{arch_idx}_B.pdb.gz",
                gzip.compress(pdb_decoy),
            ),
            (
                f"P{arch_idx}_C.pdb.gz",
                gzip.compress(
                    _make_pdb_bytes(conformers, bfactor=78.0 + arch_idx, x_offset=5.0 * arch_idx)
                ),
            ),
        ]
        if arch_idx == 1:
            members.append(("broken.pdb.gz", b"not-valid-gzip"))
        _write_tar(raw_dir / f"shard_{arch_idx}.tar.gz", members, compress=True)

    ccd_path = _write_mini_ccd_index(tmp_path / "ccd_index.parquet")

    # Single-chunk reference run (workers=1)
    single_dir = tmp_path / "out_single"
    s_single = run_parse_distill(
        [raw_dir],
        single_dir,
        source_name="multi_src",
        ccd_index_path=ccd_path,
        workers=1,
        num_chunks=1,
        chunk_index=0,
        rows_per_part=4,
    )
    assert (single_dir / "_SUCCESS").is_file()
    assert (single_dir / "parse_summary.json").is_file()
    assert s_single["parsed"] == 14  # 5 loose + 3 * 3 archives
    assert s_single["skipped"] == 1
    assert s_single["skip_counts"] == {"parse_error": 1}
    ref_metas, ref_cpx = _read_parsed_outputs(single_dir)

    # Two-chunk parallel run (workers=2)
    chunked_dir = tmp_path / "out_chunked"
    s0 = run_parse_distill(
        [raw_dir],
        chunked_dir,
        source_name="multi_src",
        ccd_index_path=ccd_path,
        workers=2,
        num_chunks=2,
        chunk_index=0,
        rows_per_part=3,
    )
    s1 = run_parse_distill(
        [raw_dir],
        chunked_dir,
        source_name="multi_src",
        ccd_index_path=ccd_path,
        workers=2,
        num_chunks=2,
        chunk_index=1,
        rows_per_part=3,
    )
    assert (chunked_dir / "_SUCCESS-00000").is_file()
    assert (chunked_dir / "_SUCCESS-00001").is_file()
    assert (chunked_dir / "parse_summary-00000.json").is_file()
    assert (chunked_dir / "parse_summary-00001.json").is_file()
    assert not (chunked_dir / "_SUCCESS").exists()
    assert set(s0["parts"]).isdisjoint(set(s1["parts"]))
    assert s0["parsed"] > 0 and s1["parsed"] > 0
    assert s0["parsed"] + s1["parsed"] == s_single["parsed"]
    assert s0["skipped"] + s1["skipped"] == s_single["skipped"]

    chunk_metas, chunk_cpx = _read_parsed_outputs(chunked_dir)
    assert set(chunk_metas) == set(ref_metas)
    for eid, ref_m in ref_metas.items():
        cm = chunk_metas[eid]
        assert cm["mean_plddt"] == pytest.approx(ref_m["mean_plddt"], abs=1e-5)
        assert cm["plddt70_frac"] == pytest.approx(ref_m["plddt70_frac"], abs=1e-5)
        np.testing.assert_allclose(chunk_cpx[eid].atom_coords, ref_cpx[eid].atom_coords, atol=1e-5)
        np.testing.assert_allclose(chunk_cpx[eid].atom_plddt, ref_cpx[eid].atom_plddt, atol=1e-5)

    # Also cover len(archives) < num_chunks (member-level chunking across a single .tar.gz
    # containing dual-format pairs in BOTH orders, plus a single .zip):
    # blake2b(rel_no_ext) % num_chunks ensures .pdb and .cif siblings always land in the same chunk!
    single_tgz = tmp_path / "only.tar.gz"
    _write_tar(
        single_tgz,
        [
            ("M1.pdb.gz", gzip.compress(pdb_decoy)),
            ("M1.cif.gz", gzip.compress(_make_cif_bytes(conformers, bfactor=91.0, x_offset=1.0))),
            ("M2.cif.gz", gzip.compress(_make_cif_bytes(conformers, bfactor=92.0, x_offset=2.0))),
            ("M2.pdb.gz", gzip.compress(pdb_decoy)),
            ("M3.pdb.gz", gzip.compress(pdb_decoy)),
            ("M3.cif.gz", gzip.compress(_make_cif_bytes(conformers, bfactor=93.0, x_offset=3.0))),
            ("M4.pdb.gz", gzip.compress(_make_pdb_bytes(conformers, bfactor=84.0, x_offset=4.0))),
            ("M5.cif.gz", gzip.compress(_make_cif_bytes(conformers, bfactor=95.0, x_offset=5.0))),
        ],
        compress=True,
    )
    single_zip = tmp_path / "only.zip"
    _write_zip(
        single_zip,
        [
            ("Z1.pdb.gz", gzip.compress(pdb_decoy)),
            ("Z1.cif.gz", gzip.compress(_make_cif_bytes(conformers, bfactor=89.0, x_offset=6.0))),
            ("Z2.pdb", _make_pdb_bytes(conformers, bfactor=82.0, x_offset=7.0)),
            ("Z3.cif", _make_cif_bytes(conformers, bfactor=94.0, x_offset=8.0)),
        ],
    )

    sub_single_dir = tmp_path / "sub_single"
    run_parse_distill([single_tgz, single_zip], sub_single_dir, workers=1, num_chunks=1)
    sub_ref_metas, sub_ref_cpx = _read_parsed_outputs(sub_single_dir)
    assert len(sub_ref_metas) == 8

    sub_chunk_dir = tmp_path / "sub_chunked"
    for ci in range(3):  # num_chunks=3 > len(archives)=2 -> member-level chunking
        run_parse_distill(
            [single_tgz, single_zip],
            sub_chunk_dir,
            workers=2,
            num_chunks=3,
            chunk_index=ci,
        )
    sub_chunk_metas, sub_chunk_cpx = _read_parsed_outputs(sub_chunk_dir)
    assert set(sub_chunk_metas) == set(sub_ref_metas)
    for eid in sub_ref_metas:
        assert sub_chunk_metas[eid]["mean_plddt"] == pytest.approx(
            sub_ref_metas[eid]["mean_plddt"], abs=1e-5
        )
        np.testing.assert_allclose(
            sub_chunk_cpx[eid].atom_coords, sub_ref_cpx[eid].atom_coords, atol=1e-5
        )


def test_download_openproteinset_syncs_only_structures_and_resumes(tmp_path: Path) -> None:
    """Fake executable aws verifies exact CLI args, summary + _SUCCESS, resume, and missing bin."""
    log_path = tmp_path / "aws_invocations.jsonl"
    fake_aws = tmp_path / "fake_aws"
    fake_aws.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"log = pathlib.Path({str(log_path)!r})\n"
        "with log.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "dest = pathlib.Path(sys.argv[4])\n"
        "dest.mkdir(parents=True, exist_ok=True)\n"
        "(dest / 'marker.pdb').write_text('END\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_aws.chmod(fake_aws.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    raw_dir = tmp_path / "ops_raw"
    summary = download_openproteinset(raw_dir, aws=str(fake_aws))

    expected_args = [
        "s3",
        "sync",
        "s3://openfold/uniclust30/",
        str(raw_dir / "uniclust30"),
        "--no-sign-request",
        "--exclude",
        "*",
        "--include",
        "*.pdb",
        "--include",
        "*.pdb.gz",
        "--include",
        "*.cif",
        "--include",
        "*.cif.gz",
    ]
    invocations = [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert invocations == [expected_args]
    assert (raw_dir / "_SUCCESS").is_file()
    summary_path = raw_dir / "download_openproteinset_summary.json"
    assert summary_path.is_file()
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk["s3_uri"] == "s3://openfold/uniclust30/"
    assert on_disk["dest_dir"] == str(raw_dir / "uniclust30")
    assert summary["dest_dir"] == str(raw_dir / "uniclust30")

    # Second call without force skips cleanly without invoking aws
    resumed = download_openproteinset(raw_dir, aws=str(fake_aws))
    assert resumed["resumed_skip"] is True
    invocations_after = [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(invocations_after) == 1

    # force=True re-runs aws sync
    forced = download_openproteinset(raw_dir, aws=str(fake_aws), force=True)
    assert forced.get("resumed_skip") is not True
    invocations_forced = [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(invocations_forced) == 2

    # Missing aws binary raises FileNotFoundError and does not create _SUCCESS
    missing_dir = tmp_path / "ops_missing_aws"
    with pytest.raises(FileNotFoundError):
        download_openproteinset(missing_dir, aws=str(tmp_path / "definitely_missing_aws_bin"))
    assert not (missing_dir / "_SUCCESS").exists()
    assert not (missing_dir / "download_openproteinset_summary.json").exists()

    # Non-executable aws file also raises FileNotFoundError
    non_exec = tmp_path / "not_executable_aws"
    non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    non_exec.chmod(0o644)
    with pytest.raises(FileNotFoundError):
        download_openproteinset(missing_dir, aws=str(non_exec))


def test_parse_distill_validation_and_missing_inputs(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_err"
    with pytest.raises(FileNotFoundError):
        run_parse_distill([tmp_path / "does_not_exist"], out_dir)
    assert not (out_dir / "_SUCCESS").exists()

    existing_dir = tmp_path / "empty_in"
    existing_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        run_parse_distill(
            [existing_dir],
            out_dir,
            ccd_index_path=tmp_path / "missing_ccd.parquet",
        )
    assert not (out_dir / "_SUCCESS").exists()

    with pytest.raises(ValueError):
        run_parse_distill([], out_dir)
    with pytest.raises(ValueError):
        run_parse_distill([existing_dir], out_dir, plddt_scale=50.0)
    with pytest.raises(ValueError):
        run_parse_distill([existing_dir], out_dir, workers=0)
    with pytest.raises(ValueError):
        run_parse_distill([existing_dir], out_dir, num_chunks=2, chunk_index=2)


def test_parse_distill_edge_cases_single_container_tgz_scale_and_collisions(
    tmp_path: Path,
) -> None:
    """Cover single-container no-prefix IDs, loose dedup, .tgz superseding corrupt .pdb,
    member-chunked .tar, plddt_scale=1.0 with workers=2, and same-stem container disambiguation."""
    conformers = ReferenceConformers.load()

    # 1. Single loose directory container -> no prefix, loose .pdb + .cif dedups to .cif
    loose_only = tmp_path / "ops_only"
    u1_dir = loose_only / "aa" / "U1" / "pdb"
    u1_dir.mkdir(parents=True)
    (u1_dir / "U1.pdb").write_bytes(_make_pdb_bytes(conformers, bfactor=50.0, x_offset=100.0))
    (u1_dir / "U1.cif").write_bytes(_make_cif_bytes(conformers, bfactor=94.0, x_offset=5.0))
    t1_dir = loose_only / "t1" / "pdb"
    t1_dir.mkdir(parents=True)
    (t1_dir / "ranked_0.pdb").write_bytes(_make_pdb_bytes(conformers, bfactor=83.0))

    out_loose = tmp_path / "out_loose_only"
    s_loose = run_parse_distill([loose_only], out_loose)
    assert s_loose["parsed"] == 2
    loose_metas, _ = _read_parsed_outputs(out_loose)
    assert set(loose_metas) == {"aa_U1", "t1_ranked_0"}
    assert loose_metas["aa_U1"]["mean_plddt"] == pytest.approx(0.94, abs=1e-4)

    # 2. .tgz with corrupt .pdb.gz superseded by valid .cif.gz (must not record parse_error!)
    tgz_path = tmp_path / "archive.tgz"
    _write_tar(
        tgz_path,
        [
            ("T1.pdb.gz", b"corrupt-not-gzip"),
            ("T1.cif.gz", gzip.compress(_make_cif_bytes(conformers, bfactor=0.87))),
        ],
        compress=True,
    )
    out_tgz = tmp_path / "out_tgz"
    s_tgz = run_parse_distill([tgz_path], out_tgz, plddt_scale=1.0, workers=2)
    assert s_tgz["parsed"] == 1
    assert s_tgz["skipped"] == 0
    assert s_tgz["files_seen"] == 1
    assert s_tgz["plddt_scale"] == 1.0
    tgz_metas, _ = _read_parsed_outputs(out_tgz)
    assert set(tgz_metas) == {"T1"}
    assert tgz_metas["T1"]["mean_plddt"] == pytest.approx(0.87, abs=1e-4)

    # 3. Single uncompressed .tar split across 2 chunks (member-level chunking)
    single_tar = tmp_path / "only.tar"
    _write_tar(
        single_tar,
        [
            ("A.pdb", _make_pdb_bytes(conformers, bfactor=50.0)),
            ("A.cif", _make_cif_bytes(conformers, bfactor=91.0)),
            ("B.pdb", _make_pdb_bytes(conformers, bfactor=82.0)),
            ("C.cif", _make_cif_bytes(conformers, bfactor=89.0)),
        ],
        compress=False,
    )
    out_tar = tmp_path / "out_tar_chunked"
    run_parse_distill([single_tar], out_tar, num_chunks=2, chunk_index=0)
    run_parse_distill([single_tar], out_tar, num_chunks=2, chunk_index=1)
    tar_metas, _ = _read_parsed_outputs(out_tar)
    assert set(tar_metas) == {"A", "B", "C"}
    assert tar_metas["A"]["mean_plddt"] == pytest.approx(0.91, abs=1e-4)

    # 4. Same-stem archives (same.tar + same.tar.gz) and direct file inputs from distinct dirs
    same_tar = tmp_path / "same.tar"
    same_tgz = tmp_path / "same.tar.gz"
    _write_tar(same_tar, [("X.cif", _make_cif_bytes(conformers, bfactor=88.0))], compress=False)
    _write_tar(same_tgz, [("X.cif", _make_cif_bytes(conformers, bfactor=92.0))], compress=True)
    d1_f = tmp_path / "d1" / "ranked_0.pdb"
    d2_f = tmp_path / "d2" / "ranked_0.pdb"
    d1_f.parent.mkdir()
    d2_f.parent.mkdir()
    d1_f.write_bytes(_make_pdb_bytes(conformers, bfactor=75.0))
    d2_f.write_bytes(_make_pdb_bytes(conformers, bfactor=79.0))

    out_coll = tmp_path / "out_coll"
    s_coll = run_parse_distill([same_tar, same_tgz, d1_f, d2_f], out_coll)
    assert s_coll["parsed"] == 4
    coll_metas, _ = _read_parsed_outputs(out_coll)
    assert len(coll_metas) == 4
    assert sorted(m["mean_plddt"] for m in coll_metas.values()) == pytest.approx(
        [0.75, 0.79, 0.88, 0.92], abs=1e-4
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_streaming_tgz_spills_pdb_buffer_and_handles_late_superseding_siblings(
    tmp_path: Path,
    workers: int,
) -> None:
    """Bounded-RAM streaming .tar.gz spills pending PDBs and handles late .cif.gz & .pdb."""
    conformers = ReferenceConformers.load()
    tgz_path = tmp_path / f"spilled_w{workers}.tar.gz"

    # Build >= 10 .pdb.gz entries with rows_per_part=2 so multiple spills occur even with
    # workers=2 (max_inflight=8), followed by:
    # - E2.pdb (higher rank than .pdb.gz, still PDB) superseding spilled E2.pdb.gz
    # - E5.cif.gz superseding spilled E5.pdb.gz (leaving a partial spill to re-chunk)
    # - E1.cif.gz arriving LAST, superseding spilled E1.pdb.gz (leaving spill #0 empty)
    # - E_bad.pdb.gz corrupt entry verifying pending_pdb_skips alongside spills
    members: list[tuple[str, bytes]] = [
        ("E1.pdb.gz", gzip.compress(_make_pdb_bytes(conformers, bfactor=50.0, x_offset=100.0))),
        ("E2.pdb.gz", gzip.compress(_make_pdb_bytes(conformers, bfactor=52.0, x_offset=110.0))),
        ("E3.pdb.gz", gzip.compress(_make_pdb_bytes(conformers, bfactor=73.0, x_offset=30.0))),
        ("E4.pdb.gz", gzip.compress(_make_pdb_bytes(conformers, bfactor=74.0, x_offset=40.0))),
        ("E5.pdb.gz", gzip.compress(_make_pdb_bytes(conformers, bfactor=55.0, x_offset=150.0))),
        ("E6.pdb.gz", gzip.compress(_make_pdb_bytes(conformers, bfactor=76.0, x_offset=60.0))),
        ("E7.pdb.gz", gzip.compress(_make_pdb_bytes(conformers, bfactor=77.0, x_offset=70.0))),
        ("E8.pdb.gz", gzip.compress(_make_pdb_bytes(conformers, bfactor=78.0, x_offset=80.0))),
        ("E9.pdb.gz", gzip.compress(_make_pdb_bytes(conformers, bfactor=79.0, x_offset=90.0))),
        ("E10.pdb.gz", gzip.compress(_make_pdb_bytes(conformers, bfactor=80.0, x_offset=95.0))),
        ("E_bad.pdb.gz", b"corrupt-not-gzip"),
        ("E2.pdb", _make_pdb_bytes(conformers, bfactor=88.0, x_offset=20.0)),
        ("E5.cif.gz", gzip.compress(_make_cif_bytes(conformers, bfactor=95.0, x_offset=50.0))),
        ("E1.cif.gz", gzip.compress(_make_cif_bytes(conformers, bfactor=91.0, x_offset=10.0))),
    ]
    _write_tar(tgz_path, members, compress=True)

    out_dir = tmp_path / f"out_spilled_w{workers}"
    summary = run_parse_distill(
        [tgz_path],
        out_dir,
        source_name="afdb_spill",
        workers=workers,
        rows_per_part=2,
    )
    assert summary["files_seen"] == 11
    assert summary["parsed"] == 10
    assert summary["skipped"] == 1
    assert summary["skip_counts"] == {"parse_error": 1}
    assert list(out_dir.glob(".tmp_tgz_*")) == []

    metas, complexes = _read_parsed_outputs(out_dir)
    expected_plddt = {
        "E1": 0.91,  # late .cif.gz superseded spilled E1.pdb.gz
        "E2": 0.88,  # late .pdb superseded spilled E2.pdb.gz (NOT suppressed!)
        "E3": 0.73,
        "E4": 0.74,
        "E5": 0.95,  # late .cif.gz superseded spilled E5.pdb.gz
        "E6": 0.76,
        "E7": 0.77,
        "E8": 0.78,
        "E9": 0.79,
        "E10": 0.80,
    }
    assert set(metas) == set(expected_plddt)
    for eid, exp_val in expected_plddt.items():
        assert metas[eid]["mean_plddt"] == pytest.approx(exp_val, abs=1e-4)
        assert float(np.mean(complexes[eid].atom_plddt)) == pytest.approx(exp_val, abs=1e-4)

    # Confirm winning coordinates for superseded entries (decoy PDBs had x_offset >= 100)
    assert abs(float(np.min(complexes["E1"].atom_coords[:, 0])) - 16.0) < 5.0
    assert abs(float(np.min(complexes["E2"].atom_coords[:, 0])) - 26.0) < 5.0
    assert abs(float(np.min(complexes["E5"].atom_coords[:, 0])) - 56.0) < 5.0


def test_parse_distill_empty_chunk_skips_pool_and_conformer_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty chunk emits summary + _SUCCESS without spinning up workers or loading conformers."""
    import tools.fold_data.distill as distill_mod

    empty_dir = tmp_path / "empty_raw"
    empty_dir.mkdir()
    out_dir = tmp_path / "out_empty_chunk"

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Should not be called for an empty chunk")

    monkeypatch.setattr(distill_mod, "ProcessPoolExecutor", _boom)
    monkeypatch.setattr(distill_mod, "load_ccd_index", _boom)
    monkeypatch.setattr(distill_mod.ReferenceConformers, "load", classmethod(_boom))

    summary = run_parse_distill(
        [empty_dir],
        out_dir,
        source_name="empty_src",
        workers=4,
        num_chunks=2,
        chunk_index=1,
    )
    assert summary["files_seen"] == 0
    assert summary["parsed"] == 0
    assert summary["skipped"] == 0
    assert summary["parts"] == []
    assert summary["meta_parts"] == []
    assert (out_dir / "parse_summary-00001.json").is_file()
    assert (out_dir / "_SUCCESS-00001").is_file()
