"""Tests for tools.fold_data.{download,casp,parse_stage}."""

from __future__ import annotations

import gzip
import io
import json
import tarfile
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq
import pytest
from tools.fold_data.ccd_index import find_heavy_atom_automorphisms
from tools.fold_data.schemas import (
    ASSEMBLY_META_SCHEMA,
    CCD_INDEX_SCHEMA,
    PROVENANCE_FIELDS,
    CCDEntry,
)

from oplm.data.build.manifest import sha256_file
from oplm.fold.data.complex import STRUCTURE_SCHEMA, table_row_to_complex
from oplm.fold.eval.targets import load_targets

if TYPE_CHECKING:
    from pathlib import Path

_CASP15_SEQ_NAME = "casp15.seq.txt"
_CASP15_TAR_NAME = "casp15.targets.TS-domains.public_12.20.2022.tar.gz"
_CASP16_SEQ_NAME = "casp16.T1.seq.txt"
_CASP16_TAR_NAME = "casp16.targets_monomer_trimmed2domains.tgz"

_EXPECTED_CASP_URLS = {
    "https://predictioncenter.org/download_area/CASP15/targets/"
    "casp15.targets.TS-domains.public_12.20.2022.tar.gz",
    "https://predictioncenter.org/download_area/CASP15/sequences/casp15.seq.txt",
    "https://predictioncenter.org/download_area/CASP16/targets/"
    "casp16.targets_monomer_trimmed2domains.tgz",
    "https://predictioncenter.org/download_area/CASP16/sequences/casp16.T1.seq.txt",
}


def _make_compact_domain_pdb(
    seq: str,
    start_res: int,
    end_res: int,
    *,
    extended: bool = False,
) -> bytes:
    """Build a minimal PDB string for residues ``start_res..end_res`` (1-based inclusive).

    When ``extended=False``, folds the domain into two antiparallel strands separated by 5.0 A
    so that residues separated by ``>= 24`` positions form many virtual CB contacts ``< 8 A``.
    """
    lines: list[str] = []
    serial = 1
    length = end_res - start_res + 1
    half = max(1, length // 2)
    for offset, res_num in enumerate(range(start_res, end_res + 1)):
        if extended:
            ca = (offset * 3.8, 0.0, 0.0)
        elif offset < half:
            # First strand runs +x along y = 0
            ca = (offset * 2.0, 0.0, 0.0)
        else:
            # Second strand folds back -x along y = 5.0 so |i - j| >= 24 pairs sit ~5.0 A apart
            rev = offset - half
            x = (half - 1 - rev) * 2.0
            ca = (x, 5.0, 0.0)
        atoms = [
            ("N", "N", (ca[0] - 0.5, ca[1] - 0.8, ca[2])),
            ("CA", "C", ca),
            ("C", "C", (ca[0] + 0.5, ca[1] + 0.8, ca[2])),
            ("O", "O", (ca[0] + 1.2, ca[1] + 1.5, ca[2])),
            ("CB", "C", (ca[0], ca[1] + (1.0 if offset < half else -1.0), ca[2] + 0.5)),
        ]
        for atom_name, elem, (x, y, z) in atoms:
            lines.append(
                f"ATOM  {serial:5d}  {atom_name:<3s} ALA A{res_num:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {elem:>2s}"
            )
            serial += 1
    lines.append("END")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _write_tar_gz(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def _mini_cif_text(
    pdb_id: str,
    *,
    method: str = "X-RAY DIFFRACTION",
    resolution: float = 2.0,
    release_date: str = "2024-01-15",
) -> str:
    res_block = f"_refine.ls_d_res_high {resolution:.2f}\n" if method == "X-RAY DIFFRACTION" else ""
    return f"""\
data_{pdb_id.upper()}
_entry.id {pdb_id.upper()}
_exptl.method '{method}'
{res_block}_pdbx_audit_revision_history.revision_date {release_date}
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
1 1 ALA
1 2 GLY
1 3 SER
1 4 ALA
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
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
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 ? 0.000 0.000 0.000 1.00 20.0 1 A 1
ATOM 2 C CA . ALA A 1 1 ? 1.460 0.000 0.000 1.00 20.0 1 A 1
ATOM 3 C C . ALA A 1 1 ? 2.010 1.420 0.000 1.00 20.0 1 A 1
ATOM 4 O O . ALA A 1 1 ? 1.250 2.390 0.000 1.00 20.0 1 A 1
ATOM 5 C CB . ALA A 1 1 ? 1.990 -0.770 -1.210 1.00 20.0 1 A 1
ATOM 6 N N . GLY A 1 2 ? 3.500 1.500 0.000 1.00 20.0 2 A 1
ATOM 7 C CA . GLY A 1 2 ? 4.300 2.700 0.000 1.00 20.0 2 A 1
ATOM 8 C C . GLY A 1 2 ? 5.800 2.500 0.000 1.00 20.0 2 A 1
ATOM 9 O O . GLY A 1 2 ? 6.400 1.450 0.000 1.00 20.0 2 A 1
ATOM 10 N N . SER A 1 3 ? 6.500 3.700 0.000 1.00 20.0 3 A 1
ATOM 11 C CA . SER A 1 3 ? 8.000 3.800 0.000 1.00 20.0 3 A 1
ATOM 12 C C . SER A 1 3 ? 8.600 5.100 0.000 1.00 20.0 3 A 1
ATOM 13 O O . SER A 1 3 ? 7.900 6.100 0.000 1.00 20.0 3 A 1
ATOM 14 C CB . SER A 1 3 ? 8.600 2.600 -0.800 1.00 20.0 3 A 1
ATOM 15 O OG . SER A 1 3 ? 9.950 2.400 -0.500 1.00 20.0 3 A 1
ATOM 16 N N . ALA A 1 4 ? 9.900 5.200 0.000 1.00 20.0 4 A 1
ATOM 17 C CA . ALA A 1 4 ? 10.600 6.500 0.000 1.00 20.0 4 A 1
ATOM 18 C C . ALA A 1 4 ? 12.100 6.400 0.000 1.00 20.0 4 A 1
ATOM 19 O O . ALA A 1 4 ? 12.700 5.300 0.000 1.00 20.0 4 A 1
ATOM 20 C CB . ALA A 1 4 ? 10.100 7.400 -1.100 1.00 20.0 4 A 1
"""


def _write_mini_ccd_index(path: Path) -> Path:
    elements = (6, 6)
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
        atom_elements=(6, 8),
        atom_charges=(0, 0),
        leaving_flags=(False, False),
        bonds_src=(0,),
        bonds_dst=(1,),
        bonds_order=(1,),
        ref_pos=(-0.7, 0.0, 0.0, 0.7, 0.0, 0.0),
        fp_bytes=bytes(256),
        sym_perms=tuple(i for p in perms for i in p) if len(perms) > 1 else None,
        sym_n_perms=len(perms),
    )
    import pyarrow as pa

    table = pa.Table.from_pylist([entry.to_arrow_dict()], schema=CCD_INDEX_SCHEMA)
    pq.write_table(table, path)
    return path


def test_download_raw_sources_writes_summary_and_skips_when_success_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.fold_data import download

    raw_dir = tmp_path / "raw"
    rsync_calls: list[list[str]] = []
    http_calls: list[tuple[str, Path]] = []

    def fake_run(cmd: list[str], *, check: bool = False, **kwargs: Any) -> Any:
        assert check is True
        rsync_calls.append(list(cmd))
        return None

    def fake_download(url: str, dest: Path) -> None:
        http_calls.append((url, dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(f"payload:{url}".encode())

    monkeypatch.setattr(download.subprocess, "run", fake_run)
    monkeypatch.setattr(download, "_download_file", fake_download)

    summary = download.download_raw_sources(raw_dir, include_casp=True)

    assert len(rsync_calls) == 1
    assert rsync_calls[0] == [
        "rsync",
        "-rlpt",
        "-v",
        "-z",
        "--delete",
        "--port=33444",
        "rsync.rcsb.org::ftp_data/structures/divided/mmCIF/",
        str(raw_dir / "mmcif"),
    ]
    assert summary["mmcif_dir"] == str(raw_dir / "mmcif")
    seen_urls = {url for url, _ in http_calls}
    assert "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz" in seen_urls
    assert "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab/summary/all/" in seen_urls
    assert _EXPECTED_CASP_URLS.issubset(seen_urls)

    assert (raw_dir / "_SUCCESS").is_file()
    summary_path = raw_dir / "download_summary.json"
    assert summary_path.is_file()
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk["files"]["components.cif.gz"]["sha256"] == sha256_file(
        raw_dir / "components.cif.gz"
    )
    assert (
        on_disk["files"]["components.cif.gz"]["bytes"]
        == (raw_dir / "components.cif.gz").stat().st_size
    )
    assert on_disk["files"]["sabdab_summary_all.tsv"]["sha256"] == sha256_file(
        raw_dir / "sabdab_summary_all.tsv"
    )
    assert summary["files"] == on_disk["files"]

    # Second run without force skips cleanly
    rsync_calls.clear()
    http_calls.clear()
    skipped = download.download_raw_sources(raw_dir, include_casp=True)
    assert rsync_calls == []
    assert http_calls == []
    assert skipped["files"] == on_disk["files"]

    # force=True re-runs; skip_mmcif=True omits rsync; local sabdab_tsv avoids HTTP download
    local_sabdab = tmp_path / "local_sabdab.tsv"
    local_sabdab.write_text("pdb\tHchain\tLchain\tantigen_chain\tantigen_type\n", encoding="utf-8")
    download.download_raw_sources(
        raw_dir,
        skip_mmcif=True,
        include_casp=False,
        sabdab_tsv=local_sabdab,
        force=True,
    )
    assert rsync_calls == []
    assert [url for url, _ in http_calls] == [
        "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"
    ]
    assert (raw_dir / "sabdab_summary_all.tsv").read_text(encoding="utf-8") == (
        local_sabdab.read_text(encoding="utf-8")
    )


def test_download_raw_sources_atomic_cleanup_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.fold_data import download

    class _BoomResponse:
        def __enter__(self) -> _BoomResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self, size: int = -1) -> bytes:
            raise OSError("network dropped")

    seen_timeouts: list[float | None] = []

    def fake_urlopen(url: str, timeout: float | None = None) -> _BoomResponse:
        seen_timeouts.append(timeout)
        return _BoomResponse()

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    raw_dir = tmp_path / "raw_fail"
    with pytest.raises(OSError, match="network dropped"):
        download.download_raw_sources(raw_dir, skip_mmcif=True)

    assert len(seen_timeouts) == 1
    assert seen_timeouts[0] is not None and seen_timeouts[0] > 0.0
    assert not (raw_dir / "components.cif.gz").exists()
    assert not (raw_dir / "components.cif.gz.tmp").exists()
    assert not (raw_dir / "_SUCCESS").exists()

    with pytest.raises(ValueError, match="timeout"):
        download._download_file("https://example.invalid/x", raw_dir / "x", timeout=0.0)
    with pytest.raises(ValueError, match="timeout"):
        download._download_file("https://example.invalid/x", raw_dir / "x", timeout=-5.0)


def test_casp15_16_converter_deduplicates_t2_and_loads_via_load_targets(
    tmp_path: Path,
) -> None:
    from tools.fold_data.casp import build_casp15_16_eval

    casp_dir = tmp_path / "casp"
    out_dir = tmp_path / "casp_out"
    casp_dir.mkdir()

    seq_60 = "A" * 60
    seq_short = "A" * 40
    (casp_dir / _CASP15_SEQ_NAME).write_text(
        f">T1104\n{seq_60}\n>T1105\n{seq_short}\n",
        encoding="utf-8",
    )
    (casp_dir / _CASP16_SEQ_NAME).write_text(
        f">T1100\n{seq_60}\n>T1200\n{seq_60}\n",
        encoding="utf-8",
    )

    folded_domain = _make_compact_domain_pdb(seq_60, 11, 50, extended=False)
    # Inject HETATM water at flanking res 5, insertion-coded res 10A and 11A (before real 11),
    # and a mismatched residue name (GLY where seq has ALA) at flanking res 9.
    decoys = (
        "\n".join(
            [
                "HETATM 9001  O   HOH A   5       1.000   2.000   3.000  1.00 20.00           O",
                "ATOM   9002  CA  ALA A  10A      4.000   5.000   6.000  1.00 20.00           C",
                "ATOM   9003  CA  ALA A  11A     99.000  99.000  99.000  1.00 20.00           C",
                "ATOM   9004  CA  GLY A   9       7.000   8.000   9.000  1.00 20.00           C",
            ]
        )
        + "\n"
    ).encode("utf-8")
    folded_domain_with_decoys = decoys + folded_domain
    extended_domain = _make_compact_domain_pdb(seq_60, 11, 50, extended=True)
    short_domain = _make_compact_domain_pdb(seq_short, 1, 40, extended=False)

    _write_tar_gz(
        casp_dir / _CASP15_TAR_NAME,
        {
            "T1104-D1.pdb": folded_domain_with_decoys,
            "T1104-D1-D2.pdb": folded_domain,  # combined unit -> excluded
            "T1105-D1.pdb": short_domain,  # length < 50 -> excluded
        },
    )
    _write_tar_gz(
        casp_dir / _CASP16_TAR_NAME,
        {
            "T2100-D1.pdb": folded_domain,  # maps to T1100-D1 (version 0, kept over v2)
            "T1100-D1_v2.pdb": extended_domain,  # higher version duplicate -> dropped
            "T1200-D1.pdb": extended_domain,  # fails >= L/5 long-range contacts
        },
    )

    summary = build_casp15_16_eval(casp_dir, out_dir)
    assert summary["duplicates"] == 1
    assert summary["exported"] == 2
    assert summary["skipped"]["combined"] == 1
    assert summary["skipped"]["length"] == 1
    assert summary["skipped"]["contacts"] == 1

    targets, coverage = load_targets(out_dir, target_set="casp15_16")
    assert coverage.selected == 2
    assert len(targets) == 2
    by_entry = {t.entry_id: t for t in targets}
    assert set(by_entry) == {"casp15_T1104_D1", "casp16_T1100_D1"}

    for target in targets:
        assert len(target.sequence) == 60
        assert target.ca_index.shape == (60,)
        res_idx = target.residue_index
        flanking = (res_idx < 10) | (res_idx >= 50)
        modeled = ~flanking
        assert np.any(target.resolved[modeled])
        assert not np.any(target.resolved[flanking])
        np.testing.assert_array_equal(target.coords[flanking], 0.0)
        # Residue 11 (0-based index 10) must not pick up decoy 11A coordinates (99, 99, 99)
        ca_11 = int(target.ca_index[10])
        assert bool(target.resolved[ca_11])
        np.testing.assert_allclose(target.coords[ca_11], [0.0, 0.0, 0.0], atol=1e-5)


def test_run_parse_wwpdb_chunked_and_resumable(tmp_path: Path) -> None:
    from tools.fold_data.parse_stage import run_parse_wwpdb

    mmcif_dir = tmp_path / "mmCIF"
    (mmcif_dir / "ab").mkdir(parents=True)
    (mmcif_dir / "cd").mkdir(parents=True)

    # 3 valid X-ray entries + 1 NMR entry (sorted: ab/1abc, ab/2abc, cd/1cde, cd/2cde)
    entries = {
        mmcif_dir / "ab" / "1abc.cif.gz": _mini_cif_text("1abc"),
        mmcif_dir / "ab" / "2abc.cif.gz": _mini_cif_text("2abc", method="SOLUTION NMR"),
        mmcif_dir / "cd" / "1cde.cif.gz": _mini_cif_text("1cde"),
        mmcif_dir / "cd" / "2cde.cif.gz": _mini_cif_text("2cde"),
    }
    for path, content in entries.items():
        path.write_bytes(gzip.compress(content.encode("utf-8")))

    ccd_path = _write_mini_ccd_index(tmp_path / "ccd_index.parquet")
    out_dir = tmp_path / "parsed"

    # Chunk 0 gets ab/1abc (valid) and cd/1cde (valid); chunk 1 gets ab/2abc (NMR) and cd/2cde
    s0 = run_parse_wwpdb(
        mmcif_dir,
        ccd_path,
        out_dir,
        num_chunks=2,
        chunk_index=0,
        rows_per_part=1,
    )
    s1 = run_parse_wwpdb(
        mmcif_dir,
        ccd_path,
        out_dir,
        num_chunks=2,
        chunk_index=1,
        rows_per_part=1,
    )

    assert (out_dir / "parse_summary-00000.json").is_file()
    assert (out_dir / "parse_summary-00001.json").is_file()
    assert (out_dir / "_SUCCESS-00000").is_file()
    assert (out_dir / "_SUCCESS-00001").is_file()
    assert s0["parsed"] == 2 and s0["skipped"] == 0
    assert s1["parsed"] == 1 and s1["skipped"] == 1
    assert s1["skip_counts"]["method_nmr"] == 1

    expected_part_names = [*STRUCTURE_SCHEMA.names, *(f.name for f in PROVENANCE_FIELDS)]
    part_files = sorted(out_dir.glob("part-*.parquet"))
    meta_files = sorted(out_dir.glob("meta-*.parquet"))
    assert len(part_files) == 3
    assert len(meta_files) == 3

    seen_ids: set[str] = set()
    for part_file, meta_file in zip(part_files, meta_files, strict=True):
        ptbl = pq.read_table(part_file)
        mtbl = pq.read_table(meta_file)
        assert ptbl.schema.names == expected_part_names
        assert mtbl.schema == ASSEMBLY_META_SCHEMA
        assert ptbl.column("source_dataset").to_pylist() == ["wwpdb"] * ptbl.num_rows
        for row_i in range(mtbl.num_rows):
            mrow = mtbl.slice(row_i, 1).to_pylist()[0]
            assert mrow["part_file"] == part_file.name
            part_row = mrow["part_row"]
            cpx = table_row_to_complex(ptbl, part_row)
            assert cpx.id == mrow["id"]
            assert cpx.id not in seen_ids
            seen_ids.add(cpx.id)

    assert {cid.split("_")[0] for cid in seen_ids} == {"1abc", "1cde", "2cde"}

    # Resumable: second call on chunk 0 skips cleanly
    s0_again = run_parse_wwpdb(
        mmcif_dir,
        ccd_path,
        out_dir,
        num_chunks=2,
        chunk_index=0,
        rows_per_part=1,
    )
    assert s0_again["parsed"] == 2
    assert s0_again["resumed_skip"] is True

    # Missing mmcif_dir must raise FileNotFoundError without writing _SUCCESS
    missing_out = tmp_path / "parsed_missing"
    with pytest.raises(FileNotFoundError, match="mmCIF directory not found"):
        run_parse_wwpdb(tmp_path / "does_not_exist", ccd_path, missing_out)
    assert not (missing_out / "_SUCCESS").exists()
    assert not (missing_out / "parse_summary.json").exists()

    # Retry without _SUCCESS and force=False must clear stale chunk-0 shards only
    retry_out = tmp_path / "parsed_retry"
    retry_out.mkdir()
    stale_part_c0 = retry_out / "part-00000-00099.parquet"
    stale_meta_c0 = retry_out / "meta-00000-00099.parquet"
    other_part_c1 = retry_out / "part-00001-00099.parquet"
    stale_part_c0.write_bytes(b"stale")
    stale_meta_c0.write_bytes(b"stale")
    other_part_c1.write_bytes(b"other-chunk")
    run_parse_wwpdb(
        mmcif_dir,
        ccd_path,
        retry_out,
        num_chunks=2,
        chunk_index=0,
        rows_per_part=10,
        force=False,
    )
    assert not stale_part_c0.exists()
    assert not stale_meta_c0.exists()
    assert other_part_c1.exists()

    # Single-chunk multiprocessing run writes parse_summary.json and _SUCCESS
    single_out = tmp_path / "parsed_single"
    s_single = run_parse_wwpdb(
        mmcif_dir,
        ccd_path,
        single_out,
        workers=2,
        num_chunks=1,
        chunk_index=0,
        rows_per_part=2,
    )
    assert (single_out / "parse_summary.json").is_file()
    assert (single_out / "_SUCCESS").is_file()
    assert s_single["parsed"] == 3
    assert s_single["skip_counts"]["method_nmr"] == 1
