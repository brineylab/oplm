"""Tests for tools.fold_data.sabdab and tools.fold_data.mmcif_parser."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pytest
from tools.fold_data.ccd_index import find_heavy_atom_automorphisms
from tools.fold_data.mmcif_parser import ParsedAssembly, parse_mmcif_entry
from tools.fold_data.sabdab import (
    SabdabRecord,
    extract_cdrh3_from_vh,
    load_sabdab_index,
)
from tools.fold_data.schemas import ASSEMBLY_META_SCHEMA, CCDEntry

from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.complex import (
    complex_to_row,
    rows_to_table,
    table_row_to_complex,
)
from oplm.fold.data.featurize import featurize_complex
from oplm.fold.data.vocab import (
    DNA_RES_TYPES,
    PROTEIN_RES_TYPES,
    RNA_RES_TYPES,
    UNK_RES_TYPE,
    MolType,
)

if TYPE_CHECKING:
    from pathlib import Path


def _make_ccd_entry(
    code: str,
    chem_type: str,
    atoms: list[tuple[str, int, int, bool, tuple[float, float, float]]],
    bonds: list[tuple[str, str, int]],
    *,
    is_saccharide: bool = False,
    parent_comp_id: str | None = None,
) -> CCDEntry:
    name_to_idx = {name: i for i, (name, *_) in enumerate(atoms)}
    names = tuple(name for name, *_ in atoms)
    elements = tuple(elem for _, elem, *_ in atoms)
    charges = tuple(chg for _, _, chg, *_ in atoms)
    leaving = tuple(lv for _, _, _, lv, _ in atoms)
    raw_coords = np.asarray([xyz for *_, xyz in atoms], dtype=np.float32)
    centered = raw_coords - raw_coords.mean(axis=0, keepdims=True)
    bond_tuples = sorted(
        (min(name_to_idx[u], name_to_idx[v]), max(name_to_idx[u], name_to_idx[v]), order)
        for u, v, order in bonds
    )
    sym_perms: tuple[int, ...] | None = None
    sym_n_perms = 1
    if len(names) > 1:
        perms = find_heavy_atom_automorphisms(elements, charges, bond_tuples, max_perms=257)
        if 1 < len(perms) <= 256:
            sym_perms = tuple(idx for perm in perms for idx in perm)
            sym_n_perms = len(perms)
    return CCDEntry(
        code=code,
        chem_type=chem_type,
        is_saccharide=is_saccharide,
        parent_comp_id=parent_comp_id,
        smiles=None,
        valid=True,
        atom_names=names,
        atom_elements=elements,
        atom_charges=charges,
        leaving_flags=leaving,
        bonds_src=tuple(u for u, _, _ in bond_tuples),
        bonds_dst=tuple(v for _, v, _ in bond_tuples),
        bonds_order=tuple(o for _, _, o in bond_tuples),
        ref_pos=tuple(float(v) for v in centered.ravel()),
        fp_bytes=bytes(256),
        sym_perms=sym_perms,
        sym_n_perms=sym_n_perms,
    )


def _mini_ccd_lookup() -> dict[str, CCDEntry]:
    sep = _make_ccd_entry(
        "SEP",
        "L-PEPTIDE LINKING",
        [
            ("N", 7, 0, False, (0.0, 0.0, 0.0)),
            ("CA", 6, 0, False, (1.46, 0.0, 0.0)),
            ("C", 6, 0, False, (2.01, 1.42, 0.0)),
            ("O", 8, 0, False, (1.25, 2.39, 0.0)),
            ("OXT", 8, 0, True, (3.35, 1.52, 0.0)),
            ("CB", 6, 0, False, (1.99, -0.77, -1.21)),
            ("OG", 8, 0, False, (1.55, -0.15, -2.41)),
            ("P", 15, 0, False, (2.10, -0.60, -3.85)),
            ("O1P", 8, 0, False, (1.30, -1.80, -4.30)),
            ("O2P", 8, -1, False, (3.55, -0.90, -3.70)),
            ("O3P", 8, -1, False, (1.95, 0.55, -4.85)),
        ],
        [
            ("N", "CA", 1),
            ("CA", "C", 1),
            ("C", "O", 2),
            ("C", "OXT", 1),
            ("CA", "CB", 1),
            ("CB", "OG", 1),
            ("OG", "P", 1),
            ("P", "O1P", 2),
            ("P", "O2P", 1),
            ("P", "O3P", 1),
        ],
        parent_comp_id="SER",
    )
    nag = _make_ccd_entry(
        "NAG",
        "D-SACCHARIDE",
        [
            ("C1", 6, 0, False, (0.0, 0.0, 0.0)),
            ("O1", 8, 0, True, (-1.2, 0.6, 0.0)),
            ("C2", 6, 0, False, (1.2, 0.8, 0.0)),
            ("C3", 6, 0, False, (2.5, 0.0, 0.0)),
            ("C4", 6, 0, False, (2.5, -1.4, 0.0)),
            ("C5", 6, 0, False, (1.2, -2.1, 0.0)),
            ("O5", 8, 0, False, (0.0, -1.4, 0.0)),
        ],
        [
            ("C1", "O1", 1),
            ("C1", "C2", 1),
            ("C2", "C3", 1),
            ("C3", "C4", 1),
            ("C4", "C5", 1),
            ("C5", "O5", 1),
            ("O5", "C1", 1),
        ],
        is_saccharide=True,
    )
    ben_atoms = [
        (
            f"C{i + 1}",
            6,
            0,
            False,
            (
                float(1.4 * np.cos(i * np.pi / 3.0)),
                float(1.4 * np.sin(i * np.pi / 3.0)),
                0.0,
            ),
        )
        for i in range(6)
    ]
    ben_bonds = [(f"C{i + 1}", f"C{((i + 1) % 6) + 1}", 4) for i in range(6)]
    ben = _make_ccd_entry("BEN", "NON-POLYMER", ben_atoms, ben_bonds)
    zn = _make_ccd_entry("ZN", "NON-POLYMER", [("ZN", 30, 2, False, (0.0, 0.0, 0.0))], [])
    na = _make_ccd_entry("NA", "NON-POLYMER", [("NA", 11, 1, False, (0.0, 0.0, 0.0))], [])
    gol = _make_ccd_entry(
        "GOL",
        "NON-POLYMER",
        [
            ("C1", 6, 0, False, (0.0, 0.0, 0.0)),
            ("O1", 8, 0, False, (1.4, 0.0, 0.0)),
        ],
        [("C1", "O1", 1)],
    )
    return {"SEP": sep, "NAG": nag, "BEN": ben, "ZN": zn, "NA": na, "GOL": gol}


def _atom_site_line(
    atom_serial: int,
    *,
    group: str = "ATOM",
    symbol: str,
    atom_id: str,
    alt_id: str = ".",
    comp_id: str,
    label_asym_id: str,
    entity_id: int,
    label_seq_id: int | str = ".",
    xyz: tuple[float, float, float],
    occ: float = 1.0,
    auth_seq_id: int = 1,
    auth_asym_id: str | None = None,
    model_num: int = 1,
) -> str:
    auth_asym = label_asym_id if auth_asym_id is None else auth_asym_id
    x, y, z = xyz
    return (
        f"{group} {atom_serial} {symbol} {atom_id} {alt_id} {comp_id} "
        f"{label_asym_id} {entity_id} {label_seq_id} ? "
        f"{x:.3f} {y:.3f} {z:.3f} {occ:.2f} 20.0 {auth_seq_id} {auth_asym} {model_num}"
    )


_ATOM_SITE_HEADER = """\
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


def _write_cif(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def _assert_roundtrip(parsed: ParsedAssembly) -> None:
    row = complex_to_row(parsed.complex)
    table = rows_to_table([row])
    rt = table_row_to_complex(table, 0)
    assert rt.id == parsed.complex.id
    assert rt.num_tokens == parsed.complex.num_tokens
    assert rt.num_atoms == parsed.complex.num_atoms
    np.testing.assert_array_equal(rt.token_res_type, parsed.complex.token_res_type)
    np.testing.assert_array_equal(rt.token_mol_type, parsed.complex.token_mol_type)
    np.testing.assert_array_equal(rt.token_lm_pos, parsed.complex.token_lm_pos)
    np.testing.assert_array_equal(rt.token_bonds_src, parsed.complex.token_bonds_src)
    np.testing.assert_array_equal(rt.token_bonds_dst, parsed.complex.token_bonds_dst)
    np.testing.assert_array_equal(rt.atom_bonds_src, parsed.complex.atom_bonds_src)
    np.testing.assert_array_equal(rt.atom_bonds_dst, parsed.complex.atom_bonds_dst)
    np.testing.assert_allclose(rt.atom_coords, parsed.complex.atom_coords, atol=1e-5)
    meta_tbl = pa.Table.from_pylist([parsed.meta.to_arrow_dict()], schema=ASSEMBLY_META_SCHEMA)
    assert meta_tbl.num_rows == 1
    assert parsed.meta.part_file == ""
    assert parsed.meta.part_row == -1
    ex = featurize_complex(rt)
    assert ex.features.num_tokens == parsed.complex.num_tokens


def _bond_set(src: np.ndarray, dst: np.ndarray) -> set[tuple[int, int]]:
    assert np.all(src < dst)
    pairs = list(zip(src.tolist(), dst.tolist(), strict=True))
    assert len(pairs) == len(set(pairs))
    return set(pairs)


def _decode_sym_groups(parsed: ParsedAssembly) -> list[np.ndarray]:
    groups = parsed.complex.sym_atom_groups
    offsets = parsed.complex.sym_group_offsets
    if groups is None or offsets is None or offsets.size == 0:
        return []
    out: list[np.ndarray] = []
    for g in range(0, int(offsets.size), 3):
        start, n_atoms, n_perms = int(offsets[g]), int(offsets[g + 1]), int(offsets[g + 2])
        out.append(groups[start : start + n_perms * n_atoms].reshape(n_perms, n_atoms))
    return out


def test_standard_protein_na_and_zero_occupancy_altloc(tmp_path: Path) -> None:
    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()

    lines: list[str] = []
    serial = 1

    # Protein chain A: ALA(1), GLY(2 unmodeled), CYS(3), SER(4), ALA(5)
    # Altloc A (0.3) vs B (0.7) on CYS(3) SG; zero-occupancy OG on SER(4); extra H on ALA(1).
    ala1 = [
        ("N", "N", (0.0, 0.0, 0.0)),
        ("CA", "C", (1.46, 0.0, 0.0)),
        ("C", "C", (2.01, 1.42, 0.0)),
        ("O", "O", (1.25, 2.39, 0.0)),
        ("CB", "C", (1.99, -0.77, -1.21)),
    ]
    for name, sym, xyz in ala1:
        lines.append(
            _atom_site_line(
                serial,
                symbol=sym,
                atom_id=name,
                comp_id="ALA",
                label_asym_id="A",
                entity_id=1,
                label_seq_id=1,
                xyz=xyz,
                auth_seq_id=1,
            )
        )
        serial += 1
    # Hydrogen to strip
    lines.append(
        _atom_site_line(
            serial,
            symbol="H",
            atom_id="HA",
            comp_id="ALA",
            label_asym_id="A",
            entity_id=1,
            label_seq_id=1,
            xyz=(1.8, -0.5, 0.9),
            auth_seq_id=1,
        )
    )
    serial += 1

    # GLY(2) intentionally omitted (unmodeled loop residue)

    cys3_sg_b = (10.0, 0.0, 0.0)
    for name, sym, xyz in [
        ("N", "N", (6.5, 0.0, 0.0)),
        ("CA", "C", (7.9, 0.0, 0.0)),
        ("C", "C", (8.5, 1.4, 0.0)),
        ("O", "O", (7.7, 2.4, 0.0)),
        ("CB", "C", (8.5, -0.8, -1.2)),
    ]:
        lines.append(
            _atom_site_line(
                serial,
                symbol=sym,
                atom_id=name,
                comp_id="CYS",
                label_asym_id="A",
                entity_id=1,
                label_seq_id=3,
                xyz=xyz,
                auth_seq_id=3,
            )
        )
        serial += 1
    # Altloc A (occ=0.3) vs B (occ=0.7) for SG
    lines.append(
        _atom_site_line(
            serial,
            symbol="S",
            atom_id="SG",
            alt_id="A",
            comp_id="CYS",
            label_asym_id="A",
            entity_id=1,
            label_seq_id=3,
            xyz=(99.0, 99.0, 99.0),
            occ=0.3,
            auth_seq_id=3,
        )
    )
    serial += 1
    lines.append(
        _atom_site_line(
            serial,
            symbol="S",
            atom_id="SG",
            alt_id="B",
            comp_id="CYS",
            label_asym_id="A",
            entity_id=1,
            label_seq_id=3,
            xyz=cys3_sg_b,
            occ=0.7,
            auth_seq_id=3,
        )
    )
    serial += 1

    # SER(4) with zero-occupancy OG
    for name, sym, xyz, occ in [
        ("N", "N", (11.0, 0.0, 0.0), 1.0),
        ("CA", "C", (12.4, 0.0, 0.0), 1.0),
        ("C", "C", (13.0, 1.4, 0.0), 1.0),
        ("O", "O", (12.2, 2.4, 0.0), 1.0),
        ("CB", "C", (13.0, -0.8, -1.2), 1.0),
        ("OG", "O", (14.2, -0.8, -1.2), 0.0),
    ]:
        lines.append(
            _atom_site_line(
                serial,
                symbol=sym,
                atom_id=name,
                comp_id="SER",
                label_asym_id="A",
                entity_id=1,
                label_seq_id=4,
                xyz=xyz,
                occ=occ,
                auth_seq_id=4,
            )
        )
        serial += 1

    # ALA(5)
    for name, sym, xyz in [
        ("N", "N", (15.0, 0.0, 0.0)),
        ("CA", "C", (16.4, 0.0, 0.0)),
        ("C", "C", (17.0, 1.4, 0.0)),
        ("O", "O", (16.2, 2.4, 0.0)),
        ("CB", "C", (17.0, -0.8, -1.2)),
    ]:
        lines.append(
            _atom_site_line(
                serial,
                symbol=sym,
                atom_id=name,
                comp_id="ALA",
                label_asym_id="A",
                entity_id=1,
                label_seq_id=5,
                xyz=xyz,
                auth_seq_id=5,
            )
        )
        serial += 1

    # Model 2 atom (must be ignored)
    lines.append(
        _atom_site_line(
            serial,
            symbol="C",
            atom_id="CA",
            comp_id="ALA",
            label_asym_id="A",
            entity_id=1,
            label_seq_id=1,
            xyz=(500.0, 500.0, 500.0),
            auth_seq_id=1,
            model_num=2,
        )
    )
    serial += 1

    # RNA chain R: A, G, C, U
    for ri, rcode in enumerate(("A", "G", "C", "U"), start=1):
        tmpl = conformers[rcode]
        base_x = 30.0 + ri * 6.0
        for ai, (aname, elem) in enumerate(zip(tmpl.atoms, tmpl.elements, strict=True)):
            sym = "C" if elem == 6 else "N" if elem == 7 else "O" if elem == 8 else "P"
            lines.append(
                _atom_site_line(
                    serial,
                    symbol=sym,
                    atom_id=aname,
                    comp_id=rcode,
                    label_asym_id="R",
                    entity_id=2,
                    label_seq_id=ri,
                    xyz=(base_x + ai * 0.1, 20.0, 0.0),
                    auth_seq_id=ri,
                )
            )
            serial += 1

    # DNA chain D: DA, DG, DC, DT
    for ri, dcode in enumerate(("DA", "DG", "DC", "DT"), start=1):
        tmpl = conformers[dcode]
        base_x = 30.0 + ri * 6.0
        for ai, (aname, elem) in enumerate(zip(tmpl.atoms, tmpl.elements, strict=True)):
            sym = "C" if elem == 6 else "N" if elem == 7 else "O" if elem == 8 else "P"
            lines.append(
                _atom_site_line(
                    serial,
                    symbol=sym,
                    atom_id=aname,
                    comp_id=dcode,
                    label_asym_id="D",
                    entity_id=3,
                    label_seq_id=ri,
                    xyz=(base_x + ai * 0.1, 40.0, 0.0),
                    auth_seq_id=ri,
                )
            )
            serial += 1

    # Coordinated ZN (2.1 A from CYS-SG altloc B at (10, 0, 0), > 2.3 A from all else) -> retained
    lines.append(
        _atom_site_line(
            serial,
            group="HETATM",
            symbol="ZN",
            atom_id="ZN",
            comp_id="ZN",
            label_asym_id="Z",
            entity_id=4,
            xyz=(10.0, -2.1, 0.0),
            auth_seq_id=101,
        )
    )
    serial += 1

    # Distant uncoordinated NA (12.0 A from nearest heavy atom) -> stripped
    lines.append(
        _atom_site_line(
            serial,
            group="HETATM",
            symbol="NA",
            atom_id="NA",
            comp_id="NA",
            label_asym_id="N",
            entity_id=5,
            xyz=(10.0, -12.0, 0.0),
            auth_seq_id=102,
        )
    )
    serial += 1

    # Crystallization aid GOL -> stripped
    lines.append(
        _atom_site_line(
            serial,
            group="HETATM",
            symbol="C",
            atom_id="C1",
            comp_id="GOL",
            label_asym_id="G",
            entity_id=6,
            xyz=(10.0, 0.0, 3.0),
            auth_seq_id=103,
        )
    )
    serial += 1

    # Water HOH -> stripped
    lines.append(
        _atom_site_line(
            serial,
            group="HETATM",
            symbol="O",
            atom_id="O",
            comp_id="HOH",
            label_asym_id="W",
            entity_id=7,
            xyz=(1.0, 1.0, 1.0),
            auth_seq_id=201,
        )
    )

    cif = f"""\
data_1ABC
_entry.id 1ABC
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 1.80
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2022-05-10
loop_
_entity.id
_entity.type
1 polymer
2 polymer
3 polymer
4 non-polymer
5 non-polymer
6 non-polymer
7 water
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
2 polyribonucleotide
3 polydeoxyribonucleotide
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ALA
1 2 GLY
1 3 CYS
1 4 SER
1 5 ALA
2 1 A
2 2 G
2 3 C
2 4 U
3 1 DA
3 2 DG
3 3 DC
3 4 DT
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
R 2
D 3
Z 4
N 5
G 6
W 7
{_ATOM_SITE_HEADER}
{chr(10).join(lines)}
"""
    path = _write_cif(tmp_path / "1abc.cif", cif)
    res = parse_mmcif_entry(path, ccd_lookup, conformers=conformers)
    assert isinstance(res, ParsedAssembly)
    _assert_roundtrip(res)

    c = res.complex
    chain_ids = [ch.chain_id for ch in c.chains]
    assert chain_ids == ["A", "R", "D", "Z"]
    assert res.meta.id == "1abc_asm0"
    assert res.meta.pdb_id == "1abc"
    assert res.meta.release_date == "2022-05-10"
    assert res.meta.resolution == pytest.approx(1.80)
    assert res.meta.method == "X-RAY DIFFRACTION"
    assert c.chains[0].protein_sequence == "AGCSA"

    # Protein tokens: unbroken 1..5 lm_pos, exact ReferenceConformers atom order
    prot_toks = c.chain_tokens(0)
    assert len(prot_toks) == 5
    np.testing.assert_array_equal(c.token_lm_pos[prot_toks], [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(
        c.token_res_type[prot_toks],
        [PROTEIN_RES_TYPES[x] for x in ("ALA", "GLY", "CYS", "SER", "ALA")],
    )
    names = c.atom_names()
    for tok_i, code in zip(prot_toks, ("ALA", "GLY", "CYS", "SER", "ALA"), strict=True):
        s = int(c.token_atom_start[tok_i])
        n = int(c.token_atom_count[tok_i])
        assert tuple(names[s : s + n]) == conformers[code].atoms

    # Model 1 kept (ALA1 CA at (1.46, 0, 0), not (500, 500, 500))
    ala1_s = int(c.token_atom_start[prot_toks[0]])
    ala1_ca = ala1_s + conformers["ALA"].atoms.index("CA")
    np.testing.assert_allclose(c.atom_coords[ala1_ca], [1.46, 0.0, 0.0], atol=1e-4)

    # Unmodeled GLY(2): all unresolved, coords zero, frame invalid
    gly2_tok = prot_toks[1]
    gly2_s = int(c.token_atom_start[gly2_tok])
    gly2_n = int(c.token_atom_count[gly2_tok])
    assert not np.any(c.atom_resolved[gly2_s : gly2_s + gly2_n])
    np.testing.assert_array_equal(c.atom_coords[gly2_s : gly2_s + gly2_n], 0.0)
    assert not bool(c.token_frame_valid[gly2_tok])

    # CYS(3) SG: altloc B (0.7) chosen
    cys3_s = int(c.token_atom_start[prot_toks[2]])
    cys3_sg = cys3_s + conformers["CYS"].atoms.index("SG")
    assert bool(c.atom_resolved[cys3_sg])
    np.testing.assert_allclose(c.atom_coords[cys3_sg], cys3_sg_b, atol=1e-4)

    # SER(4) OG: zero occupancy -> unresolved and coords == [0, 0, 0]
    ser4_s = int(c.token_atom_start[prot_toks[3]])
    ser4_og = ser4_s + conformers["SER"].atoms.index("OG")
    assert not bool(c.atom_resolved[ser4_og])
    np.testing.assert_array_equal(c.atom_coords[ser4_og], [0.0, 0.0, 0.0])

    # RNA and DNA token types
    rna_toks = c.chain_tokens(1)
    dna_toks = c.chain_tokens(2)
    np.testing.assert_array_equal(c.token_mol_type[rna_toks], int(MolType.RNA))
    np.testing.assert_array_equal(c.token_mol_type[dna_toks], int(MolType.DNA))
    np.testing.assert_array_equal(
        c.token_res_type[rna_toks], [RNA_RES_TYPES[x] for x in ("A", "G", "C", "U")]
    )
    np.testing.assert_array_equal(
        c.token_res_type[dna_toks], [DNA_RES_TYPES[x] for x in ("DA", "DG", "DC", "DT")]
    )
    np.testing.assert_array_equal(c.token_lm_pos[rna_toks], -1)
    np.testing.assert_array_equal(c.token_lm_pos[dna_toks], -1)

    # ZN retained with invalid frame
    zn_toks = c.chain_tokens(3)
    assert len(zn_toks) == 1
    assert not bool(c.token_frame_valid[zn_toks[0]])
    assert res.meta.ligand_chain_ids == ("Z",)
    assert res.meta.ligand_ccds == ("ZN",)
    assert res.meta.ligand_heavy_atoms == (1,)
    assert res.meta.ligand_is_saccharide == (False,)


def test_modified_residue_covalent_glycan_leaving_atoms_and_sym_pinning(tmp_path: Path) -> None:
    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()
    sep = ccd_lookup["SEP"]
    nag = ccd_lookup["NAG"]
    ben = ccd_lookup["BEN"]

    lines: list[str] = []
    serial = 1

    # Protein chain A: ALA(1), SEP(2, internal, no OXT), ASN(3), CYS(4)
    # Plus CYS(5) in chain B for disulf (2.03 A) and metalc (ignored).
    for name, sym, xyz in [
        ("N", "N", (0.0, 0.0, 0.0)),
        ("CA", "C", (1.46, 0.0, 0.0)),
        ("C", "C", (2.01, 1.42, 0.0)),
        ("O", "O", (1.25, 2.39, 0.0)),
        ("CB", "C", (1.99, -0.77, -1.21)),
    ]:
        lines.append(
            _atom_site_line(
                serial,
                symbol=sym,
                atom_id=name,
                comp_id="ALA",
                label_asym_id="A",
                entity_id=1,
                label_seq_id=1,
                xyz=xyz,
                auth_seq_id=1,
            )
        )
        serial += 1

    # SEP(2) without OXT leaving atom; N near ALA(1) C (1.33 A), C near ASN(3) N (1.33 A)
    sep_coords = {
        "N": (3.20, 1.50, 0.0),
        "CA": (4.65, 1.50, 0.0),
        "C": (5.20, 2.90, 0.0),
        "O": (4.45, 3.85, 0.0),
        "CB": (5.20, 0.70, -1.20),
        "OG": (4.75, 1.30, -2.40),
        "P": (5.30, 0.85, -3.85),
        "O1P": (4.50, -0.35, -4.30),
        "O2P": (6.75, 0.55, -3.70),
        "O3P": (5.15, 2.00, -4.85),
    }
    sym_by_elem = {6: "C", 7: "N", 8: "O", 15: "P"}
    for name, elem in zip(sep.atom_names, sep.atom_elements, strict=True):
        if name == "OXT":
            continue
        lines.append(
            _atom_site_line(
                serial,
                group="HETATM",
                symbol=sym_by_elem[elem],
                atom_id=name,
                comp_id="SEP",
                label_asym_id="A",
                entity_id=1,
                label_seq_id=2,
                xyz=sep_coords[name],
                auth_seq_id=2,
            )
        )
        serial += 1

    # ASN(3) with ND2 at (10.0, 4.0, 0.0) covalently linked to NAG C1 at (11.45, 4.0, 0.0)
    for name, sym, xyz in [
        ("N", "N", (6.50, 3.00, 0.0)),
        ("CA", "C", (7.90, 3.00, 0.0)),
        ("C", "C", (8.50, 4.40, 0.0)),
        ("O", "O", (7.75, 5.35, 0.0)),
        ("CB", "C", (8.50, 2.20, -1.20)),
        ("CG", "C", (9.60, 3.00, -0.60)),
        ("OD1", "O", (10.10, 2.60, 0.50)),
        ("ND2", "N", (10.00, 4.00, 0.0)),
    ]:
        lines.append(
            _atom_site_line(
                serial,
                symbol=sym,
                atom_id=name,
                comp_id="ASN",
                label_asym_id="A",
                entity_id=1,
                label_seq_id=3,
                xyz=xyz,
                auth_seq_id=3,
            )
        )
        serial += 1

    # CYS(4) with SG at (12.0, 10.0, 0.0) for disulf bridge
    for name, sym, xyz in [
        ("N", "N", (9.50, 8.00, 0.0)),
        ("CA", "C", (10.90, 8.00, 0.0)),
        ("C", "C", (11.50, 9.40, 0.0)),
        ("O", "O", (10.75, 10.35, 0.0)),
        ("CB", "C", (11.50, 8.80, -1.00)),
        ("SG", "S", (12.00, 10.00, 0.0)),
    ]:
        lines.append(
            _atom_site_line(
                serial,
                symbol=sym,
                atom_id=name,
                comp_id="CYS",
                label_asym_id="A",
                entity_id=1,
                label_seq_id=4,
                xyz=xyz,
                auth_seq_id=4,
            )
        )
        serial += 1

    # Chain B: 4-residue protein containing CYS(1) SG at (14.03, 10.0, 0.0) (2.03 A from A:CYS4:SG)
    # and LYS(2) NZ at (20.0, 0.0, 0.0) covalently linked to BEN1 C1 at (21.45, 0.0, 0.0).
    chain_b_res = [
        (
            1,
            "CYS",
            [
                ("N", "N", (15.5, 8.0, 0.0)),
                ("CA", "C", (14.8, 8.0, 0.0)),
                ("C", "C", (14.5, 9.4, 0.0)),
                ("O", "O", (15.3, 10.2, 0.0)),
                ("CB", "C", (14.3, 8.8, -0.8)),
                ("SG", "S", (14.03, 10.0, 0.0)),
            ],
        ),
        (
            2,
            "LYS",
            [
                ("N", "N", (17.0, 0.0, 0.0)),
                ("CA", "C", (18.4, 0.0, 0.0)),
                ("C", "C", (19.0, 1.4, 0.0)),
                ("O", "O", (18.2, 2.4, 0.0)),
                ("CB", "C", (19.0, -0.8, -1.2)),
                ("CG", "C", (19.5, -0.2, -2.0)),
                ("CD", "C", (19.8, 0.2, -1.5)),
                ("CE", "C", (19.9, 0.1, -0.8)),
                ("NZ", "N", (20.0, 0.0, 0.0)),
            ],
        ),
        (
            3,
            "ALA",
            [
                ("N", "N", (20.2, 2.0, 0.0)),
                ("CA", "C", (21.6, 2.0, 0.0)),
                ("C", "C", (22.2, 3.4, 0.0)),
                ("O", "O", (21.4, 4.4, 0.0)),
                ("CB", "C", (22.2, 1.2, -1.2)),
            ],
        ),
        (
            4,
            "ALA",
            [
                ("N", "N", (23.5, 4.0, 0.0)),
                ("CA", "C", (24.9, 4.0, 0.0)),
                ("C", "C", (25.5, 5.4, 0.0)),
                ("O", "O", (24.7, 6.4, 0.0)),
                ("CB", "C", (25.5, 3.2, -1.2)),
            ],
        ),
    ]
    for seq_id, comp, atoms in chain_b_res:
        for name, sym, xyz in atoms:
            lines.append(
                _atom_site_line(
                    serial,
                    symbol=sym,
                    atom_id=name,
                    comp_id=comp,
                    label_asym_id="B",
                    entity_id=2,
                    label_seq_id=seq_id,
                    xyz=xyz,
                    auth_seq_id=seq_id,
                )
            )
            serial += 1

    # NAG glycan chain G (O1 leaving atom absent; C1 at (11.45, 4.0, 0.0) bonded to A:ASN3:ND2)
    nag_coords = {
        "C1": (11.45, 4.0, 0.0),
        "C2": (12.65, 4.8, 0.0),
        "C3": (13.95, 4.0, 0.0),
        "C4": (13.95, 2.6, 0.0),
        "C5": (12.65, 1.9, 0.0),
        "O5": (11.45, 2.6, 0.0),
    }
    for name, elem in zip(nag.atom_names, nag.atom_elements, strict=True):
        if name == "O1":
            continue
        lines.append(
            _atom_site_line(
                serial,
                group="HETATM",
                symbol="C" if elem == 6 else "O",
                atom_id=name,
                comp_id="NAG",
                label_asym_id="G",
                entity_id=3,
                xyz=nag_coords[name],
                auth_seq_id=101,
            )
        )
        serial += 1

    # Covalently linked BEN chain L (C1 at (21.45, 0.0, 0.0) linked to B:LYS2:NZ)
    for i, name in enumerate(ben.atom_names):
        angle = i * np.pi / 3.0
        xyz = (
            float(22.85 - 1.4 * np.cos(angle)),
            float(1.4 * np.sin(angle)),
            0.0,
        )
        lines.append(
            _atom_site_line(
                serial,
                group="HETATM",
                symbol="C",
                atom_id=name,
                comp_id="BEN",
                label_asym_id="L",
                entity_id=4,
                xyz=xyz,
                auth_seq_id=201,
            )
        )
        serial += 1

    # Free BEN chain F (far away at x=40.0, no covalent bonds)
    for i, name in enumerate(ben.atom_names):
        angle = i * np.pi / 3.0
        xyz = (
            float(40.0 + 1.4 * np.cos(angle)),
            float(1.4 * np.sin(angle)),
            0.0,
        )
        lines.append(
            _atom_site_line(
                serial,
                group="HETATM",
                symbol="C",
                atom_id=name,
                comp_id="BEN",
                label_asym_id="F",
                entity_id=4,
                xyz=xyz,
                auth_seq_id=202,
            )
        )
        serial += 1

    # Coordinated ZN chain Z (2.1 A from A:CYS4:SG) with _struct_conn metalc (must be ignored!)
    lines.append(
        _atom_site_line(
            serial,
            group="HETATM",
            symbol="ZN",
            atom_id="ZN",
            comp_id="ZN",
            label_asym_id="Z",
            entity_id=5,
            xyz=(12.00, 12.10, 0.0),
            auth_seq_id=301,
        )
    )

    cif = f"""\
data_2MOD
_entry.id 2MOD
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 1.90
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2023-01-15
loop_
_entity.id
_entity.type
1 polymer
2 polymer
3 branched
4 non-polymer
5 non-polymer
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
2 'polypeptide(L)'
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ALA
1 2 SEP
1 3 ASN
1 4 CYS
2 1 CYS
2 2 LYS
2 3 ALA
2 4 ALA
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
B 2
G 3
L 4
F 4
Z 5
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_pdbx_PDB_ins_code
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_pdbx_PDB_ins_code
_struct_conn.ptnr2_symmetry
cov1 covale A ASN 3 ND2 A 3 ? 1_555 G NAG . C1 G 101 ? 1_555
cov2 covale B LYS 2 NZ B 2 ? 1_555 L BEN . C1 L 201 ? 1_555
dis1 disulf A CYS 4 SG A 4 ? 1_555 B CYS 1 SG B 1 ? 1_555
met1 metalc A CYS 4 SG A 4 ? 1_555 Z ZN . ZN Z 301 ? 1_555
{_ATOM_SITE_HEADER}
{chr(10).join(lines)}
"""
    path = _write_cif(tmp_path / "2mod.cif", cif)
    res = parse_mmcif_entry(path, ccd_lookup, conformers=conformers)
    assert isinstance(res, ParsedAssembly)
    _assert_roundtrip(res)

    c = res.complex
    chain_idx = {ch.chain_id: i for i, ch in enumerate(c.chains)}
    names = c.atom_names()
    tok_bonds = _bond_set(c.token_bonds_src, c.token_bonds_dst)
    atom_bonds = _bond_set(c.atom_bonds_src, c.atom_bonds_dst)
    assert all(0 <= u < v < c.num_tokens for u, v in tok_bonds)
    assert all(0 <= u < v < c.num_atoms for u, v in atom_bonds)

    # SEP: atom-tokenized, PROTEIN, UNK, lm_pos=2, seq[1]=="S", OXT dropped, internal/backbone
    assert c.chains[chain_idx["A"]].protein_sequence == "ASNC"
    assert res.meta.chain_has_modres[chain_idx["A"]] is True
    assert res.meta.chain_has_modres[chain_idx["B"]] is False
    a_toks = c.chain_tokens(chain_idx["A"])
    ala1_tok = int(a_toks[0])
    sep_toks = [int(t) for t in a_toks if c.token_residue_index[t] == 1]
    asn3_tok = int(next(t for t in a_toks if c.token_residue_index[t] == 2))
    cys4_tok = int(next(t for t in a_toks if c.token_residue_index[t] == 3))
    assert len(sep_toks) == 10  # 11 heavy atoms - OXT
    sep_atom_names = [names[int(c.token_atom_start[t])] for t in sep_toks]
    assert "OXT" not in sep_atom_names
    np.testing.assert_array_equal(c.token_mol_type[sep_toks], int(MolType.PROTEIN))
    np.testing.assert_array_equal(c.token_res_type[sep_toks], UNK_RES_TYPE)
    np.testing.assert_array_equal(c.token_lm_pos[sep_toks], 2)

    sep_n_idx = next(
        int(c.token_atom_start[t]) for t in sep_toks if names[int(c.token_atom_start[t])] == "N"
    )
    sep_ca_idx = next(
        int(c.token_atom_start[t]) for t in sep_toks if names[int(c.token_atom_start[t])] == "CA"
    )
    sep_c_idx = next(
        int(c.token_atom_start[t]) for t in sep_toks if names[int(c.token_atom_start[t])] == "C"
    )
    ala1_c_idx = int(c.token_atom_start[ala1_tok]) + conformers["ALA"].atoms.index("C")
    asn3_n_idx = int(c.token_atom_start[asn3_tok]) + conformers["ASN"].atoms.index("N")
    sep_n_tok = next(t for t in sep_toks if names[int(c.token_atom_start[t])] == "N")
    sep_ca_tok = next(t for t in sep_toks if names[int(c.token_atom_start[t])] == "CA")
    sep_c_tok = next(t for t in sep_toks if names[int(c.token_atom_start[t])] == "C")

    assert (min(sep_n_idx, sep_ca_idx), max(sep_n_idx, sep_ca_idx)) in atom_bonds
    assert (min(sep_n_tok, sep_ca_tok), max(sep_n_tok, sep_ca_tok)) in tok_bonds
    assert (min(ala1_c_idx, sep_n_idx), max(ala1_c_idx, sep_n_idx)) in atom_bonds
    assert (min(ala1_tok, sep_n_tok), max(ala1_tok, sep_n_tok)) in tok_bonds
    assert (min(sep_c_idx, asn3_n_idx), max(sep_c_idx, asn3_n_idx)) in atom_bonds
    assert (min(sep_c_tok, asn3_tok), max(sep_c_tok, asn3_tok)) in tok_bonds

    # NAG: O1 dropped, is_saccharide=True, linked to ASN-ND2 in both token_bonds and atom_bonds
    g_toks = [int(t) for t in c.chain_tokens(chain_idx["G"])]
    assert len(g_toks) == 6
    nag_names = [names[int(c.token_atom_start[t])] for t in g_toks]
    assert "O1" not in nag_names
    nag_meta_idx = res.meta.ligand_chain_ids.index("G")
    assert res.meta.ligand_is_saccharide[nag_meta_idx] is True
    asn3_nd2 = int(c.token_atom_start[asn3_tok]) + conformers["ASN"].atoms.index("ND2")
    nag_c1_tok = next(t for t in g_toks if names[int(c.token_atom_start[t])] == "C1")
    nag_c1_atom = int(c.token_atom_start[nag_c1_tok])
    assert (min(asn3_nd2, nag_c1_atom), max(asn3_nd2, nag_c1_atom)) in atom_bonds
    assert (min(asn3_tok, nag_c1_tok), max(asn3_tok, nag_c1_tok)) in tok_bonds

    # BEN symmetry groups: free BEN has 12 perms, covalently linked BEN has 2 perms with C1 fixed
    l_atoms = [int(c.token_atom_start[t]) for t in c.chain_tokens(chain_idx["L"])]
    f_atoms = [int(c.token_atom_start[t]) for t in c.chain_tokens(chain_idx["F"])]
    l_c1 = next(a for a in l_atoms if names[a] == "C1")
    l_set = set(l_atoms)
    f_set = set(f_atoms)
    sym_mats = _decode_sym_groups(res)
    linked_sym = [m for m in sym_mats if set(m[0].tolist()) == l_set]
    free_sym = [m for m in sym_mats if set(m[0].tolist()) == f_set]
    assert len(free_sym) == 1
    assert free_sym[0].shape == (12, 6)
    assert len(linked_sym) == 1
    assert linked_sym[0].shape == (2, 6)
    c1_col = int(np.flatnonzero(linked_sym[0][0] == l_c1)[0])
    assert np.all(linked_sym[0][:, c1_col] == l_c1)

    # disulf: in atom_bonds ONLY, absent from token_bonds
    b_toks = c.chain_tokens(chain_idx["B"])
    b_cys1_tok = int(b_toks[0])
    a_cys4_sg = int(c.token_atom_start[cys4_tok]) + conformers["CYS"].atoms.index("SG")
    b_cys1_sg = int(c.token_atom_start[b_cys1_tok]) + conformers["CYS"].atoms.index("SG")
    assert (min(a_cys4_sg, b_cys1_sg), max(a_cys4_sg, b_cys1_sg)) in atom_bonds
    assert (min(cys4_tok, b_cys1_tok), max(cys4_tok, b_cys1_tok)) not in tok_bonds

    # metalc: in neither atom_bonds nor token_bonds
    z_tok = int(c.chain_tokens(chain_idx["Z"])[0])
    z_atom = int(c.token_atom_start[z_tok])
    assert (min(a_cys4_sg, z_atom), max(a_cys4_sg, z_atom)) not in atom_bonds
    assert (min(cys4_tok, z_tok), max(cys4_tok, z_tok)) not in tok_bonds

    # Non-collinear BEN atoms receive valid 3-atom local PAE frames from bonded neighbors
    f_toks = [int(t) for t in c.chain_tokens(chain_idx["F"])]
    assert bool(np.all(c.token_frame_valid[f_toks]))
    for tok_i, atom_i in zip(f_toks, f_atoms, strict=True):
        fa, fb, fc = (int(x) for x in c.token_frame_atoms[tok_i])
        assert fb == atom_i
        assert fa in f_set and fc in f_set and fa != fc


def test_bioassembly_expansion_chain_id_collision_and_sabdab_physical_pairing(
    tmp_path: Path,
) -> None:
    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()

    # Construct a canonical VH sequence with IMGT framework-3 C and WGQG
    vh_prefix = (
        "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSA"
        "ISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYY"
    )
    assert len(vh_prefix) == 95
    cdrh3 = "ARDGYWFDY"
    vh_seq = vh_prefix + "C" + cdrh3 + "WGQGTLVTVSS"
    assert extract_cdrh3_from_vh(vh_seq) == cdrh3
    assert extract_cdrh3_from_vh("ACDEFGHIKLMNPQRSTVWY") is None
    assert extract_cdrh3_from_vh("A" * 95 + "C" + "A" * 40 + "WGQGTLVTVSS") is None

    # Write SAbDab TSV with NA handling and multi-chain antigen syntax
    sabdab_tsv = tmp_path / "sabdab_summary_all.tsv"
    sabdab_tsv.write_text(
        "pdb\tHchain\tLchain\tantigen_chain\tantigen_type\n"
        "3SAB\tH\tL\tA|A_2\tprotein\n"
        "4NAN\tH\tNA\tA\tprotein\n",
        encoding="utf-8",
    )
    sabdab_idx = load_sabdab_index(sabdab_tsv)
    assert sabdab_idx["3sab"] == [
        SabdabRecord(
            pdb_id="3sab",
            h_chain="H",
            l_chain="L",
            antigen_chains=("A", "A_2"),
            antigen_type="protein",
        )
    ]
    assert sabdab_idx["4nan"][0].l_chain is None

    # Build ASU with H (full VH), L (4 AA), A (4 AA), and pre-existing A_2 (4 AA far away).
    # 3-fold translational symmetry places copies at x = 0, 50, 100.
    lines: list[str] = []
    serial = 1

    def add_poly_chain(
        label_asym: str,
        entity_id: int,
        res_codes: list[str],
        origin: tuple[float, float, float],
    ) -> None:
        nonlocal serial
        ox, oy, oz = origin
        for ri, code in enumerate(res_codes, start=1):
            tmpl = conformers[code]
            for aname, elem in zip(tmpl.atoms, tmpl.elements, strict=True):
                sym = "C" if elem == 6 else "N" if elem == 7 else "O" if elem == 8 else "S"
                lines.append(
                    _atom_site_line(
                        serial,
                        symbol=sym,
                        atom_id=aname,
                        comp_id=code,
                        label_asym_id=label_asym,
                        entity_id=entity_id,
                        label_seq_id=ri,
                        xyz=(ox + ri * 0.2, oy, oz),
                        auth_seq_id=ri,
                    )
                )
                serial += 1

    from oplm.fold.data.vocab import PROTEIN_1TO3

    vh_codes = [PROTEIN_1TO3[ch] for ch in vh_seq]
    add_poly_chain("H", 1, vh_codes, (0.0, 0.0, 0.0))
    add_poly_chain("L", 2, ["ASP", "ILE", "GLN", "MET"], (0.0, 3.0, 0.0))
    add_poly_chain("A", 3, ["ALA", "GLY", "SER", "VAL"], (0.0, 0.0, 3.0))
    add_poly_chain("A_2", 3, ["ALA", "GLY", "SER", "VAL"], (0.0, 25.0, 0.0))

    poly_seq_rows: list[str] = []
    for num, code in enumerate(vh_codes, start=1):
        poly_seq_rows.append(f"1 {num} {code}")
    for num, code in enumerate(("ASP", "ILE", "GLN", "MET"), start=1):
        poly_seq_rows.append(f"2 {num} {code}")
    for num, code in enumerate(("ALA", "GLY", "SER", "VAL"), start=1):
        poly_seq_rows.append(f"3 {num} {code}")

    cif = f"""\
data_3SAB
_entry.id 3SAB
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 2.10
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2021-08-01
loop_
_entity.id
_entity.type
1 polymer
2 polymer
3 polymer
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
2 'polypeptide(L)'
3 'polypeptide(L)'
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
{chr(10).join(poly_seq_rows)}
loop_
_struct_asym.id
_struct_asym.entity_id
H 1
L 2
A 3
A_2 3
loop_
_pdbx_struct_assembly.id
_pdbx_struct_assembly.details
_pdbx_struct_assembly.method_details
_pdbx_struct_assembly.oligomeric_details
_pdbx_struct_assembly.oligomeric_count
1 author_defined_assembly ? trimeric 12
loop_
_pdbx_struct_assembly_gen.assembly_id
_pdbx_struct_assembly_gen.oper_expression
_pdbx_struct_assembly_gen.asym_id_list
1 (1,2,3) H,L,A,A_2
loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.type
_pdbx_struct_oper_list.name
_pdbx_struct_oper_list.matrix[1][1]
_pdbx_struct_oper_list.matrix[1][2]
_pdbx_struct_oper_list.matrix[1][3]
_pdbx_struct_oper_list.vector[1]
_pdbx_struct_oper_list.matrix[2][1]
_pdbx_struct_oper_list.matrix[2][2]
_pdbx_struct_oper_list.matrix[2][3]
_pdbx_struct_oper_list.vector[2]
_pdbx_struct_oper_list.matrix[3][1]
_pdbx_struct_oper_list.matrix[3][2]
_pdbx_struct_oper_list.matrix[3][3]
_pdbx_struct_oper_list.vector[3]
1 'identity operation' 1_555 1 0 0 0 0 1 0 0 0 0 1 0
2 ncs 2_555 1 0 0 50 0 1 0 0 0 0 1 0
3 ncs 3_555 1 0 0 100 0 1 0 0 0 0 1 0
{_ATOM_SITE_HEADER}
{chr(10).join(lines)}
"""
    path = _write_cif(tmp_path / "3sab.cif", cif)
    res = parse_mmcif_entry(path, ccd_lookup, conformers=conformers, sabdab_index=sabdab_idx)
    assert isinstance(res, ParsedAssembly)
    _assert_roundtrip(res)

    c = res.complex
    chain_ids = [ch.chain_id for ch in c.chains]
    assert len(chain_ids) == 12
    assert len(chain_ids) == len(set(chain_ids))
    assert res.meta.id == "3sab_asm1"
    assert "A_2" in chain_ids

    # Identical entity copies share token_entity_id with dense token_sym_id = 0..k-1
    h_idxs = [i for i, aid in enumerate(res.meta.chain_author_ids) if aid == "H"]
    h_ents = {int(c.token_entity_id[c.chain_tokens(i)[0]]) for i in h_idxs}
    h_syms = sorted(int(c.token_sym_id[c.chain_tokens(i)[0]]) for i in h_idxs)
    assert len(h_ents) == 1
    assert h_syms == [0, 1, 2]

    a_idxs = [i for i, aid in enumerate(res.meta.chain_author_ids) if aid in ("A", "A_2")]
    a_ents = {int(c.token_entity_id[c.chain_tokens(i)[0]]) for i in a_idxs}
    a_syms = sorted(int(c.token_sym_id[c.chain_tokens(i)[0]]) for i in a_idxs)
    assert len(a_ents) == 1
    assert a_syms == [0, 1, 2, 3, 4, 5]

    # SAbDab physical pairing: each H copy pairs only with its < 5 A contacting L and A copy
    assert res.meta.is_sabdab_entry is True
    assert len(res.meta.sabdab_ab_pairs) == 3
    assert res.meta.cdrh3_seqs == (cdrh3, cdrh3, cdrh3)
    chain_to_idx = {ch.chain_id: i for i, ch in enumerate(c.chains)}
    for h_asym, l_asym, ag_asyms in res.meta.sabdab_ab_pairs:
        assert l_asym is not None
        assert len(ag_asyms) == 1
        h_xyz = c.atom_coords[
            c.atom_resolved
            & np.isin(
                np.repeat(np.arange(c.num_tokens), c.token_atom_count),
                c.chain_tokens(chain_to_idx[h_asym]),
            )
        ]
        l_xyz = c.atom_coords[
            c.atom_resolved
            & np.isin(
                np.repeat(np.arange(c.num_tokens), c.token_atom_count),
                c.chain_tokens(chain_to_idx[l_asym]),
            )
        ]
        ag_xyz = c.atom_coords[
            c.atom_resolved
            & np.isin(
                np.repeat(np.arange(c.num_tokens), c.token_atom_count),
                c.chain_tokens(chain_to_idx[ag_asyms[0]]),
            )
        ]
        assert float(np.linalg.norm(h_xyz[:, None, :] - l_xyz[None, :, :], axis=-1).min()) < 5.0
        assert float(np.linalg.norm(h_xyz[:, None, :] - ag_xyz[None, :, :], axis=-1).min()) < 5.0


def test_nmr_high_res_clash_artifact_and_giant_assembly_cap(tmp_path: Path) -> None:
    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()

    # 1. NMR entry -> "method_nmr"
    nmr_cif = """\
data_1NMR
_entry.id 1NMR
_exptl.method 'SOLUTION NMR'
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2020-01-01
"""
    assert parse_mmcif_entry(_write_cif(tmp_path / "nmr.cif", nmr_cif), ccd_lookup) == "method_nmr"

    # 2. 5.0 A X-ray -> "resolution_gt_max"
    lowres_cif = """\
data_1LOW
_entry.id 1LOW
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 5.0
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2020-01-01
"""
    assert (
        parse_mmcif_entry(_write_cif(tmp_path / "low.cif", lowres_cif), ccd_lookup)
        == "resolution_gt_max"
    )

    # 3. Steric-clash artifact: two non-bonded identical chains completely overlapping (< 1.7 A)
    clash_lines: list[str] = []
    serial = 1
    for cid in ("A", "B"):
        for ri in range(1, 5):
            for name, sym, xyz in [
                ("N", "N", (ri * 3.8, 0.0, 0.0)),
                ("CA", "C", (ri * 3.8 + 1.0, 0.0, 0.0)),
                ("C", "C", (ri * 3.8 + 2.0, 0.5, 0.0)),
                ("O", "O", (ri * 3.8 + 2.0, 1.5, 0.0)),
            ]:
                clash_lines.append(
                    _atom_site_line(
                        serial,
                        symbol=sym,
                        atom_id=name,
                        comp_id="GLY",
                        label_asym_id=cid,
                        entity_id=1,
                        label_seq_id=ri,
                        xyz=xyz,
                        auth_seq_id=ri,
                    )
                )
                serial += 1
    clash_cif = f"""\
data_1CLH
_entry.id 1CLH
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 2.0
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2020-01-01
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
1 1 GLY
1 2 GLY
1 3 GLY
1 4 GLY
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
B 1
{_ATOM_SITE_HEADER}
{chr(10).join(clash_lines)}
"""
    assert (
        parse_mmcif_entry(
            _write_cif(tmp_path / "clash.cif", clash_cif),
            ccd_lookup,
            conformers=conformers,
        )
        == "clash_artifact"
    )

    # 4. Giant assembly cap (10 chains, max_chains=4, max_tokens=200):
    # Chain P0 contacts P1, P2, P3, and covalently linked glycan G0 (kept atomic with P0).
    # Chains P4..P8 are arranged sequentially in space at 4.0 A intervals.
    giant_lines: list[str] = []
    serial = 1
    chain_defs: list[tuple[str, int, float]] = [(f"P{i}", 1, float(i * 4.0)) for i in range(9)]
    for cid, eid, x0 in chain_defs:
        for ri in range(1, 5):
            comp = "ASN" if ri == 1 else "GLY"
            res_atoms = [
                ("N", "N", 0.0, ri * 3.8, 0.0),
                ("CA", "C", 0.5, ri * 3.8 + 0.5, 0.0),
                ("C", "C", 1.0, ri * 3.8 + 1.0, 0.0),
                ("O", "O", 1.0, ri * 3.8 + 2.0, 0.0),
            ]
            if ri == 1:
                res_atoms.append(("ND2", "N", 0.0, ri * 3.8, 3.0))
            for name, sym, dx, dy, dz in res_atoms:
                giant_lines.append(
                    _atom_site_line(
                        serial,
                        symbol=sym,
                        atom_id=name,
                        comp_id=comp,
                        label_asym_id=cid,
                        entity_id=eid,
                        label_seq_id=ri,
                        xyz=(x0 + dx, dy, dz),
                        auth_seq_id=ri,
                    )
                )
                serial += 1

    nag = ccd_lookup["NAG"]
    for i, (name, elem) in enumerate(zip(nag.atom_names, nag.atom_elements, strict=True)):
        if name == "O1":
            continue
        giant_lines.append(
            _atom_site_line(
                serial,
                group="HETATM",
                symbol="C" if elem == 6 else "O",
                atom_id=name,
                comp_id="NAG",
                label_asym_id="G0",
                entity_id=2,
                xyz=(16.0, 3.8 + i * 0.3, 4.45 + i * 0.6),
                auth_seq_id=50,
            )
        )
        serial += 1

    asym_rows = "\n".join(f"{cid} 1" for cid, _, _ in chain_defs) + "\nG0 2"
    giant_cif = f"""\
data_4GNT
_entry.id 4GNT
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 2.5
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2023-06-01
loop_
_entity.id
_entity.type
1 polymer
2 branched
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ASN
1 2 GLY
1 3 GLY
1 4 GLY
loop_
_struct_asym.id
_struct_asym.entity_id
{asym_rows}
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_pdbx_PDB_ins_code
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_pdbx_PDB_ins_code
_struct_conn.ptnr2_symmetry
cov1 covale P4 ASN 1 ND2 P4 1 ? 1_555 G0 NAG . C1 G0 50 ? 1_555
{_ATOM_SITE_HEADER}
{chr(10).join(giant_lines)}
"""
    giant_res = parse_mmcif_entry(
        _write_cif(tmp_path / "giant.cif", giant_cif),
        ccd_lookup,
        conformers=conformers,
        max_chains=4,
        max_tokens=200,
    )
    assert isinstance(giant_res, ParsedAssembly)
    _assert_roundtrip(giant_res)
    kept_ids = {ch.chain_id for ch in giant_res.complex.chains}
    assert len(kept_ids) == 4
    assert giant_res.complex.num_tokens <= 200
    assert "P4" in kept_ids
    assert "G0" in kept_ids


def test_additional_filters_and_long_range_contacts(tmp_path: Path) -> None:
    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()

    # Missing release date
    no_date = """\
data_1NOD
_entry.id 1NOD
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 2.0
"""
    assert (
        parse_mmcif_entry(_write_cif(tmp_path / "nodate.cif", no_date), ccd_lookup)
        == "missing_release_date"
    )

    # Unsupported method and missing resolution
    bad_method = """\
data_1BAD
_entry.id 1BAD
_exptl.method 'THEORETICAL MODEL'
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2020-01-01
"""
    assert (
        parse_mmcif_entry(_write_cif(tmp_path / "badm.cif", bad_method), ccd_lookup)
        == "method_unsupported"
    )

    no_res = """\
data_1NRS
_entry.id 1NRS
_exptl.method 'ELECTRON MICROSCOPY'
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2020-01-01
"""
    assert (
        parse_mmcif_entry(_write_cif(tmp_path / "nores.cif", no_res), ccd_lookup)
        == "missing_resolution"
    )

    # Chain A (25-residue L-protein folded so res 1 and 25 CB atoms are 5 A apart -> 1 LR contact),
    # Chain D (polypeptide(D), dropped), Chain S (3 resolved residues, dropped),
    # Chain U (4 UNK residues, dropped), plus hydrog _struct_conn (ignored).
    lines: list[str] = []
    serial = 1
    for ri in range(1, 26):
        if ri == 25:
            ca = (5.0, 0.0, 0.0)
            n = (5.0, 1.4, 0.0)
            c_xyz = (5.0, -0.8, 1.2)
            cb = (5.0, 0.0, 0.0)
        else:
            ca = (0.0, ri * 3.8, 0.0)
            n = (-0.5, ri * 3.8 - 1.0, 0.0)
            c_xyz = (0.5, ri * 3.8 + 1.0, 0.0)
            cb = (0.0, 0.0, 0.0) if ri == 1 else (1.2, ri * 3.8, 0.5)
        comp = "GLY" if ri in (1, 25) else "ALA"
        atoms = [
            ("N", "N", n),
            ("CA", "C", ca),
            ("C", "C", c_xyz),
            ("O", "O", (c_xyz[0] + 0.5, c_xyz[1] + 0.5, 0.0)),
        ]
        if comp == "ALA":
            atoms.append(("CB", "C", cb))
        for name, sym, xyz in atoms:
            lines.append(
                _atom_site_line(
                    serial,
                    symbol=sym,
                    atom_id=name,
                    comp_id=comp,
                    label_asym_id="A",
                    entity_id=1,
                    label_seq_id=ri,
                    xyz=xyz,
                    auth_seq_id=ri,
                )
            )
            serial += 1

    for cid, eid, n_res, comp in (("D", 2, 4, "ALA"), ("S", 3, 3, "ALA"), ("U", 4, 4, "UNK")):
        for ri in range(1, n_res + 1):
            lines.append(
                _atom_site_line(
                    serial,
                    symbol="C",
                    atom_id="CA",
                    comp_id=comp,
                    label_asym_id=cid,
                    entity_id=eid,
                    label_seq_id=ri,
                    xyz=(30.0 + eid * 10.0, ri * 3.8, 0.0),
                    auth_seq_id=ri,
                )
            )
            serial += 1

    seq_rows = [f"1 {i} {'GLY' if i in (1, 25) else 'ALA'}" for i in range(1, 26)]
    seq_rows += [f"2 {i} ALA" for i in range(1, 5)]
    seq_rows += [f"3 {i} ALA" for i in range(1, 4)]
    seq_rows += [f"4 {i} UNK" for i in range(1, 5)]
    cif = f"""\
data_5FLT
_entry.id 5FLT
_exptl.method 'ELECTRON MICROSCOPY'
_em_3d_reconstruction.resolution 2.8
_pdbx_database_status.recvd_initial_deposition_date 2024-02-03
loop_
_entity.id
_entity.type
1 polymer
2 polymer
3 polymer
4 polymer
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
2 'polypeptide(D)'
3 'polypeptide(L)'
4 'polypeptide(L)'
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
{chr(10).join(seq_rows)}
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
D 2
S 3
U 4
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_pdbx_PDB_ins_code
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_pdbx_PDB_ins_code
_struct_conn.ptnr2_symmetry
hyd1 hydrog A GLY 1 O A 1 ? 1_555 A GLY 25 N A 25 ? 1_555
{_ATOM_SITE_HEADER}
{chr(10).join(lines)}
"""
    res = parse_mmcif_entry(
        _write_cif(tmp_path / "5flt.cif", cif),
        ccd_lookup,
        conformers=conformers,
    )
    assert isinstance(res, ParsedAssembly)
    _assert_roundtrip(res)
    assert res.meta.chain_ids == ("A",)
    assert res.meta.release_date == "2024-02-03"
    assert res.meta.method == "ELECTRON MICROSCOPY"
    assert res.meta.resolution == pytest.approx(2.8)
    assert res.meta.chain_long_range_contacts == (1,)
    assert res.complex.token_bonds_src.size == 0
    assert res.complex.atom_bonds_src.size == 0


def test_unresolved_cross_symmetry_struct_conn_not_broadcast(tmp_path: Path) -> None:
    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()
    ben = ccd_lookup["BEN"]

    lines: list[str] = []
    serial = 1
    # Protein chain A with unresolved CYS(4) SG (occ=0.0)
    for ri, comp in enumerate(("ALA", "GLY", "ASN", "CYS"), start=1):
        tmpl = conformers[comp]
        for ai, (aname, elem) in enumerate(zip(tmpl.atoms, tmpl.elements, strict=True)):
            sym = "C" if elem == 6 else "N" if elem == 7 else "O" if elem == 8 else "S"
            occ = 0.0 if (comp == "CYS" and aname == "SG") else 1.0
            lines.append(
                _atom_site_line(
                    serial,
                    symbol=sym,
                    atom_id=aname,
                    comp_id=comp,
                    label_asym_id="A",
                    entity_id=1,
                    label_seq_id=ri,
                    xyz=(ri * 3.8, ai * 0.6, 0.0),
                    occ=occ,
                    auth_seq_id=ri,
                )
            )
            serial += 1

    # BEN chain L in a separate assembly generator; C1 unresolved (occ=0.0)
    for i, aname in enumerate(ben.atom_names):
        angle = i * np.pi / 3.0
        lines.append(
            _atom_site_line(
                serial,
                group="HETATM",
                symbol="C",
                atom_id=aname,
                comp_id="BEN",
                label_asym_id="L",
                entity_id=2,
                xyz=(float(20.0 + 1.4 * np.cos(angle)), float(1.4 * np.sin(angle)), 0.0),
                occ=0.0 if aname == "C1" else 1.0,
                auth_seq_id=101,
            )
        )
        serial += 1

    cif = f"""\
data_6XSM
_entry.id 6XSM
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 2.0
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2023-02-01
loop_
_entity.id
_entity.type
1 polymer
2 non-polymer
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
1 3 ASN
1 4 CYS
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
L 2
loop_
_pdbx_struct_assembly.id
_pdbx_struct_assembly.details
_pdbx_struct_assembly.method_details
_pdbx_struct_assembly.oligomeric_details
_pdbx_struct_assembly.oligomeric_count
1 author_defined_assembly ? dimeric 4
loop_
_pdbx_struct_assembly_gen.assembly_id
_pdbx_struct_assembly_gen.oper_expression
_pdbx_struct_assembly_gen.asym_id_list
1 (1,2) A
1 (1,2) L
loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.type
_pdbx_struct_oper_list.name
_pdbx_struct_oper_list.matrix[1][1]
_pdbx_struct_oper_list.matrix[1][2]
_pdbx_struct_oper_list.matrix[1][3]
_pdbx_struct_oper_list.vector[1]
_pdbx_struct_oper_list.matrix[2][1]
_pdbx_struct_oper_list.matrix[2][2]
_pdbx_struct_oper_list.matrix[2][3]
_pdbx_struct_oper_list.vector[2]
_pdbx_struct_oper_list.matrix[3][1]
_pdbx_struct_oper_list.matrix[3][2]
_pdbx_struct_oper_list.matrix[3][3]
_pdbx_struct_oper_list.vector[3]
1 'identity operation' 1_555 1 0 0 0 0 1 0 0 0 0 1 0
2 ncs 2_555 1 0 0 50 0 1 0 0 0 0 1 0
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_pdbx_PDB_ins_code
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_pdbx_PDB_ins_code
_struct_conn.ptnr2_symmetry
dis1 disulf A CYS 4 SG A 4 ? 1_555 A CYS 4 SG A 4 ? 2_555
cov1 covale A ASN 3 ND2 A 3 ? 1_555 L BEN . C1 L 101 ? 1_555
{_ATOM_SITE_HEADER}
{chr(10).join(lines)}
"""
    res = parse_mmcif_entry(
        _write_cif(tmp_path / "6xsm.cif", cif), ccd_lookup, conformers=conformers
    )
    assert isinstance(res, ParsedAssembly)
    _assert_roundtrip(res)
    c = res.complex
    chain_idx = {ch.chain_id: i for i, ch in enumerate(c.chains)}
    atom_bonds = _bond_set(c.atom_bonds_src, c.atom_bonds_dst)
    tok_bonds = _bond_set(c.token_bonds_src, c.token_bonds_dst)

    # Zero cross-chain bonds fabricated despite unresolved endpoints across symmetry/generators
    atom_to_chain = np.repeat(c.token_asym_id, c.token_atom_count)
    assert all(atom_to_chain[u] == atom_to_chain[v] for u, v in atom_bonds)
    assert all(c.token_asym_id[u] == c.token_asym_id[v] for u, v in tok_bonds)

    # Both BEN copies retain all 12 automorphisms (neither pinned by a bogus link)
    sym_mats = _decode_sym_groups(res)
    for cid in ("L", "L_2"):
        l_set = {int(c.token_atom_start[t]) for t in c.chain_tokens(chain_idx[cid])}
        matches = [m for m in sym_mats if set(m[0].tolist()) == l_set]
        assert len(matches) == 1
        assert matches[0].shape == (12, 6)


def test_standard_backbone_covale_excluded_and_invalid_conn_rejected(tmp_path: Path) -> None:
    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()

    lines: list[str] = []
    serial = 1
    # Protein chain A: ALA(1), CYS(2), CYS(3), ALA(4)
    for ri, comp in enumerate(("ALA", "CYS", "CYS", "ALA"), start=1):
        tmpl = conformers[comp]
        for ai, (aname, elem) in enumerate(zip(tmpl.atoms, tmpl.elements, strict=True)):
            sym = "C" if elem == 6 else "N" if elem == 7 else "O" if elem == 8 else "S"
            if comp == "ALA" and aname == "C" and ri == 1:
                xyz = (1.0, 0.0, 0.0)
            elif comp == "CYS" and aname == "N" and ri == 2:
                xyz = (2.33, 0.0, 0.0)
            elif comp == "CYS" and aname == "SG" and ri == 2:
                xyz = (5.0, 2.0, 0.0)
            elif comp == "CYS" and aname == "SG" and ri == 3:
                xyz = (5.0, 4.0, 0.0)
            else:
                xyz = (ri * 4.0 + ai * 0.2, 0.0, 0.0)
            lines.append(
                _atom_site_line(
                    serial,
                    symbol=sym,
                    atom_id=aname,
                    comp_id=comp,
                    label_asym_id="A",
                    entity_id=1,
                    label_seq_id=ri,
                    xyz=xyz,
                    auth_seq_id=ri,
                )
            )
            serial += 1

    # RNA chain R: A(1), G(2), C(3), U(4) with O3'(1) close to P(2)
    for ri, code in enumerate(("A", "G", "C", "U"), start=1):
        tmpl = conformers[code]
        for ai, (aname, elem) in enumerate(zip(tmpl.atoms, tmpl.elements, strict=True)):
            sym = "C" if elem == 6 else "N" if elem == 7 else "O" if elem == 8 else "P"
            if ri == 1 and aname == "O3'":
                xyz = (1.0, 20.0, 0.0)
            elif ri == 2 and aname == "P":
                xyz = (2.6, 20.0, 0.0)
            else:
                xyz = (ri * 4.0 + ai * 0.1, 20.0, 0.0)
            lines.append(
                _atom_site_line(
                    serial,
                    symbol=sym,
                    atom_id=aname,
                    comp_id=code,
                    label_asym_id="R",
                    entity_id=2,
                    label_seq_id=ri,
                    xyz=xyz,
                    auth_seq_id=ri,
                )
            )
            serial += 1

    cif = f"""\
data_7BKB
_entry.id 7BKB
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 2.0
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2023-03-01
loop_
_entity.id
_entity.type
1 polymer
2 polymer
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
2 polyribonucleotide
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ALA
1 2 CYS
1 3 CYS
1 4 ALA
2 1 A
2 2 G
2 3 C
2 4 U
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
R 2
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_pdbx_PDB_ins_code
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_pdbx_PDB_ins_code
_struct_conn.ptnr2_symmetry
bb1 covale A ALA 1 C A 1 ? 1_555 A CYS 2 N A 2 ? 1_555
bb2 covale R A 1 O3' R 1 ? 1_555 R G 2 P R 2 ? 1_555
sc1 covale A CYS 2 SG A 2 ? 1_555 A CYS 3 SG A 3 ? 1_555
bad1 covale A ALA 1 BOGUS A 1 ? 1_555 A CYS 2 CA A 2 ? 1_555
miss1 covale A ALA 99 CB A 99 ? 1_555 A CYS 2 CB A 2 ? 1_555
{_ATOM_SITE_HEADER}
{chr(10).join(lines)}
"""
    res = parse_mmcif_entry(
        _write_cif(tmp_path / "7bkb.cif", cif), ccd_lookup, conformers=conformers
    )
    assert isinstance(res, ParsedAssembly)
    _assert_roundtrip(res)
    c = res.complex
    a_toks = c.chain_tokens(0)
    cys2_tok, cys3_tok = int(a_toks[1]), int(a_toks[2])
    cys2_sg = int(c.token_atom_start[cys2_tok]) + conformers["CYS"].atoms.index("SG")
    cys3_sg = int(c.token_atom_start[cys3_tok]) + conformers["CYS"].atoms.index("SG")
    # Only the adjacent sidechain link survives; bb1, bb2, bad1, and miss1 are all dropped.
    assert _bond_set(c.token_bonds_src, c.token_bonds_dst) == {(cys2_tok, cys3_tok)}
    assert _bond_set(c.atom_bonds_src, c.atom_bonds_dst) == {(cys2_sg, cys3_sg)}


def test_sabdab_excludes_colocated_hetatms_and_metals(tmp_path: Path) -> None:
    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()
    nag = ccd_lookup["NAG"]

    lines: list[str] = []
    serial = 1
    for label_asym, auth_asym, eid, origin in (
        ("H", "H", 1, (0.0, 0.0, 0.0)),
        ("L", "L", 1, (0.0, 3.0, 0.0)),
        ("A", "A", 1, (0.0, 0.0, 3.0)),
    ):
        ox, oy, oz = origin
        for ri in range(1, 5):
            tmpl = conformers["GLY"]
            for ai, (aname, elem) in enumerate(zip(tmpl.atoms, tmpl.elements, strict=True)):
                sym = "C" if elem == 6 else "N" if elem == 7 else "O"
                lines.append(
                    _atom_site_line(
                        serial,
                        symbol=sym,
                        atom_id=aname,
                        comp_id="GLY",
                        label_asym_id=label_asym,
                        entity_id=eid,
                        label_seq_id=ri,
                        xyz=(ox + ri * 0.5, oy + ai * 0.3, oz),
                        auth_seq_id=ri,
                        auth_asym_id=auth_asym,
                    )
                )
                serial += 1

    # Coordinated ZN sharing auth_asym_id="L" (2.1 A from H, not colliding < 1.7 A)
    lines.append(
        _atom_site_line(
            serial,
            group="HETATM",
            symbol="ZN",
            atom_id="ZN",
            comp_id="ZN",
            label_asym_id="ZL",
            entity_id=2,
            xyz=(0.5, -2.1, 0.0),
            auth_seq_id=101,
            auth_asym_id="L",
        )
    )
    serial += 1

    # Saccharide NAG sharing auth_asym_id="A" (contacting H within < 5 A)
    for i, (aname, elem) in enumerate(zip(nag.atom_names, nag.atom_elements, strict=True)):
        lines.append(
            _atom_site_line(
                serial,
                group="HETATM",
                symbol="C" if elem == 6 else "O",
                atom_id=aname,
                comp_id="NAG",
                label_asym_id="GA",
                entity_id=3,
                xyz=(2.0 + i * 0.5, 0.0, -3.2),
                auth_seq_id=201,
                auth_asym_id="A",
            )
        )
        serial += 1

    cif = f"""\
data_8SAB
_entry.id 8SAB
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 2.0
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2023-04-01
loop_
_entity.id
_entity.type
1 polymer
2 non-polymer
3 branched
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 GLY
1 2 GLY
1 3 GLY
1 4 GLY
loop_
_struct_asym.id
_struct_asym.entity_id
H 1
L 1
A 1
ZL 2
GA 3
{_ATOM_SITE_HEADER}
{chr(10).join(lines)}
"""
    path = _write_cif(tmp_path / "8sab.cif", cif)
    prot_idx = {
        "8sab": [
            SabdabRecord(
                pdb_id="8sab",
                h_chain="H",
                l_chain="L",
                antigen_chains=("A",),
                antigen_type="protein",
            )
        ]
    }
    res_prot = parse_mmcif_entry(path, ccd_lookup, conformers=conformers, sabdab_index=prot_idx)
    assert isinstance(res_prot, ParsedAssembly)
    assert res_prot.meta.sabdab_ab_pairs == [("H", "L", ("A",))]

    carb_idx = {
        "8sab": [
            SabdabRecord(
                pdb_id="8sab",
                h_chain="H",
                l_chain="L",
                antigen_chains=("A",),
                antigen_type="carbohydrate",
            )
        ]
    }
    res_carb = parse_mmcif_entry(path, ccd_lookup, conformers=conformers, sabdab_index=carb_idx)
    assert isinstance(res_carb, ParsedAssembly)
    assert res_carb.meta.sabdab_ab_pairs == [("H", "L", ("GA",))]


def test_giant_cap_reversed_glycan_links_and_seed_bundle_fallback(tmp_path: Path) -> None:
    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()
    nag = ccd_lookup["NAG"]

    lines: list[str] = []
    serial = 1

    # Polymer P0 (most raw contacts, but 4 linked ligands -> 5-chain bundle > max_chains=4)
    # Polymer P1 (2-sugar chain G1-G2 via REVERSED _struct_conn G2->G1 -> 3-chain bundle fits!)
    for cid, x0 in (("P0", 0.0), ("P1", 30.0)):
        for ri in range(1, 5):
            comp = "ASN" if ri == 1 else "GLY"
            atoms = [
                ("N", "N", (x0, ri * 3.8, 0.0)),
                ("CA", "C", (x0 + 0.5, ri * 3.8 + 0.5, 0.0)),
                ("C", "C", (x0 + 1.0, ri * 3.8 + 1.0, 0.0)),
                ("O", "O", (x0 + 1.0, ri * 3.8 + 2.0, 0.0)),
            ]
            if ri == 1:
                atoms.append(("ND2", "N", (x0, 3.8, 3.0)))
            for name, sym, xyz in atoms:
                lines.append(
                    _atom_site_line(
                        serial,
                        symbol=sym,
                        atom_id=name,
                        comp_id=comp,
                        label_asym_id=cid,
                        entity_id=1,
                        label_seq_id=ri,
                        xyz=xyz,
                        auth_seq_id=ri,
                    )
                )
                serial += 1

    def add_nag(label_asym: str, auth_seq: int, origin: tuple[float, float, float]) -> None:
        nonlocal serial
        ox, oy, oz = origin
        for i, (aname, elem) in enumerate(zip(nag.atom_names, nag.atom_elements, strict=True)):
            if aname == "O1":
                continue
            lines.append(
                _atom_site_line(
                    serial,
                    group="HETATM",
                    symbol="C" if elem == 6 else "O",
                    atom_id=aname,
                    comp_id="NAG",
                    label_asym_id=label_asym,
                    entity_id=2,
                    xyz=(ox + i * 0.4, oy + (i % 2) * 0.5, oz + i * 0.5),
                    auth_seq_id=auth_seq,
                )
            )
            serial += 1

    # 4 ligands linked to P0 (far apart along x/z to avoid clashes)
    for k in range(4):
        add_nag(f"L{k}", 10 + k, (0.0 + k * 2.5, 3.8 + k * 0.2, 4.45 + k * 2.5))
    # 2 ligands linked to P1: G1 at 1.45 A from P1:1:ND2, G2 linked to G1 via reversed row G2->G1
    add_nag("G1", 50, (30.0, 3.8, 4.45))
    add_nag("G2", 51, (32.0, 4.3, 6.95))

    cif = f"""\
data_9REV
_entry.id 9REV
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 2.2
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2023-07-01
loop_
_entity.id
_entity.type
1 polymer
2 branched
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ASN
1 2 GLY
1 3 GLY
1 4 GLY
loop_
_struct_asym.id
_struct_asym.entity_id
P0 1
P1 1
L0 2
L1 2
L2 2
L3 2
G1 2
G2 2
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_pdbx_PDB_ins_code
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_pdbx_PDB_ins_code
_struct_conn.ptnr2_symmetry
c0 covale P0 ASN 1 ND2 P0 1 ? 1_555 L0 NAG . C1 L0 10 ? 1_555
c1 covale L0 NAG . C4 L0 10 ? 1_555 L1 NAG . C1 L1 11 ? 1_555
c2 covale L1 NAG . C4 L1 11 ? 1_555 L2 NAG . C1 L2 12 ? 1_555
c3 covale L2 NAG . C4 L2 12 ? 1_555 L3 NAG . C1 L3 13 ? 1_555
g0 covale P1 ASN 1 ND2 P1 1 ? 1_555 G1 NAG . C1 G1 50 ? 1_555
g1 covale G2 NAG . C1 G2 51 ? 1_555 G1 NAG . C4 G1 50 ? 1_555
{_ATOM_SITE_HEADER}
{chr(10).join(lines)}
"""
    res = parse_mmcif_entry(
        _write_cif(tmp_path / "9rev.cif", cif),
        ccd_lookup,
        conformers=conformers,
        max_chains=4,
        max_tokens=200,
    )
    assert isinstance(res, ParsedAssembly)
    _assert_roundtrip(res)
    kept = {ch.chain_id for ch in res.complex.chains}
    # P0's 5-chain bundle exceeds max_chains=4, so parser selects P1's 3-chain bundle (including
    # distal G2 even though g1 lists G2 as ptnr1 and G1 as ptnr2).
    assert kept == {"P1", "G1", "G2"}


def test_branched_glycan_aggregated_single_ligand_entry(tmp_path: Path) -> None:
    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()
    nag = ccd_lookup["NAG"]

    lines: list[str] = []
    serial = 1
    for ri in range(1, 5):
        comp = "ASN" if ri == 1 else "GLY"
        atoms = [
            ("N", "N", (0.0, ri * 3.8, 0.0)),
            ("CA", "C", (0.5, ri * 3.8 + 0.5, 0.0)),
            ("C", "C", (1.0, ri * 3.8 + 1.0, 0.0)),
            ("O", "O", (1.0, ri * 3.8 + 2.0, 0.0)),
        ]
        if ri == 1:
            atoms.append(("ND2", "N", (0.0, 3.8, 3.0)))
        for name, sym, xyz in atoms:
            lines.append(
                _atom_site_line(
                    serial,
                    symbol=sym,
                    atom_id=name,
                    comp_id=comp,
                    label_asym_id="A",
                    entity_id=1,
                    label_seq_id=ri,
                    xyz=xyz,
                    auth_seq_id=ri,
                )
            )
            serial += 1

    # Single branched chain G with two NAG residues (O1 dropped on both -> 6 + 6 = 12 atoms)
    for res_num, z0 in ((101, 4.45), (102, 7.50)):
        for i, (aname, elem) in enumerate(zip(nag.atom_names, nag.atom_elements, strict=True)):
            if aname == "O1":
                continue
            lines.append(
                _atom_site_line(
                    serial,
                    group="HETATM",
                    symbol="C" if elem == 6 else "O",
                    atom_id=aname,
                    comp_id="NAG",
                    label_asym_id="G",
                    entity_id=2,
                    xyz=(0.0 + i * 0.4, 3.8 + (i % 2) * 0.5, z0 + i * 0.4),
                    auth_seq_id=res_num,
                )
            )
            serial += 1

    cif = f"""\
data_9BRN
_entry.id 9BRN
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 2.0
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2023-08-01
loop_
_entity.id
_entity.type
1 polymer
2 branched
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ASN
1 2 GLY
1 3 GLY
1 4 GLY
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
G 2
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_pdbx_PDB_ins_code
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_pdbx_PDB_ins_code
_struct_conn.ptnr2_symmetry
c1 covale A ASN 1 ND2 A 1 ? 1_555 G NAG . C1 G 101 ? 1_555
c2 covale G NAG . C4 G 101 ? 1_555 G NAG . C1 G 102 ? 1_555
{_ATOM_SITE_HEADER}
{chr(10).join(lines)}
"""
    res = parse_mmcif_entry(
        _write_cif(tmp_path / "9brn.cif", cif), ccd_lookup, conformers=conformers
    )
    assert isinstance(res, ParsedAssembly)
    _assert_roundtrip(res)
    assert res.meta.ligand_chain_ids == ("G",)
    assert res.meta.ligand_ccds == ("NAG-NAG",)
    assert res.meta.ligand_heavy_atoms == (12,)
    assert res.meta.ligand_is_saccharide == (True,)


def test_giant_cap_ligand_candidate_pulls_host_atomically(tmp_path: Path) -> None:
    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()
    nag = ccd_lookup["NAG"]

    lines: list[str] = []
    serial = 1
    # A (seed, most contacts via both G and B), B (contacts A at 4.0 A),
    # G (contacts A at 2.5 A, covalently linked to H which is > 5 A from A).
    for cid, x0 in (("A", 0.0), ("B", -4.0), ("H", 7.0)):
        for ri in range(1, 5):
            comp = "ASN" if ri == 1 else "GLY"
            atoms = [
                ("N", "N", (x0, ri * 3.8, 0.0)),
                ("CA", "C", (x0 + 0.5, ri * 3.8 + 0.5, 0.0)),
                ("C", "C", (x0 + 1.0, ri * 3.8 + 1.0, 0.0)),
                ("O", "O", (x0 + 1.0, ri * 3.8 + 2.0, 0.0)),
            ]
            if ri == 1:
                atoms.append(("ND2", "N", (x0, 3.8, 3.0)))
            for name, sym, xyz in atoms:
                lines.append(
                    _atom_site_line(
                        serial,
                        symbol=sym,
                        atom_id=name,
                        comp_id=comp,
                        label_asym_id=cid,
                        entity_id=1,
                        label_seq_id=ri,
                        xyz=xyz,
                        auth_seq_id=ri,
                    )
                )
                serial += 1

    # G near A (2.5 A from A:1:ND2) and covalently linked to H:1:ND2 (C1 at x=5.55, 1.45 A from H)
    for i, (aname, elem) in enumerate(zip(nag.atom_names, nag.atom_elements, strict=True)):
        if aname == "O1":
            continue
        lines.append(
            _atom_site_line(
                serial,
                group="HETATM",
                symbol="C" if elem == 6 else "O",
                atom_id=aname,
                comp_id="NAG",
                label_asym_id="G",
                entity_id=2,
                xyz=(5.55 - i * 0.6, 3.8, 3.0 + (i % 2) * 0.6),
                auth_seq_id=50,
            )
        )
        serial += 1

    cif = f"""\
data_9HST
_entry.id 9HST
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 2.0
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2023-09-01
loop_
_entity.id
_entity.type
1 polymer
2 branched
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ASN
1 2 GLY
1 3 GLY
1 4 GLY
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
B 1
H 1
G 2
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_pdbx_PDB_ins_code
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_pdbx_PDB_ins_code
_struct_conn.ptnr2_symmetry
c1 covale H ASN 1 ND2 H 1 ? 1_555 G NAG . C1 G 50 ? 1_555
{_ATOM_SITE_HEADER}
{chr(10).join(lines)}
"""
    path = _write_cif(tmp_path / "9hst.cif", cif)
    res2 = parse_mmcif_entry(path, ccd_lookup, conformers=conformers, max_chains=2, max_tokens=200)
    assert isinstance(res2, ParsedAssembly)
    # With max_chains=2, G cannot be pulled without its host H, so B is chosen instead.
    assert {ch.chain_id for ch in res2.complex.chains} == {"A", "B"}

    res3 = parse_mmcif_entry(path, ccd_lookup, conformers=conformers, max_chains=3, max_tokens=200)
    assert isinstance(res3, ParsedAssembly)
    # With max_chains=3, nearest contacting G pulls its host H atomically.
    assert {ch.chain_id for ch in res3.complex.chains} == {"A", "G", "H"}


def test_aabb_prefilter_skips_distant_chains_and_chunks_pts_b(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tools.fold_data.mmcif_parser as mp

    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()

    def _make_chain(
        chain_id: str,
        pts: np.ndarray,
        *,
        mol_type: MolType = MolType.PROTEIN,
        ccd_entry: CCDEntry | None = None,
    ) -> mp._ChainBuild:
        comp = mp._Component(
            chain_id=chain_id,
            chain_idx=0,
            res_index=0,
            comp_id=ccd_entry.code if ccd_entry is not None else "GLY",
            orig_label_asym_id=chain_id,
            copy_key=(0, 0),
            label_seq=1 if mol_type != MolType.LIGAND else None,
            auth_seq=1,
            ins_code="",
            mol_type=mol_type,
            is_atom_tokenized=ccd_entry is not None,
            is_unknown=False,
            is_saccharide=False,
            seq_char="G" if mol_type == MolType.PROTEIN else "",
            template=None if ccd_entry is not None else conformers["GLY"],
            ccd_entry=ccd_entry,
            obs_atoms={
                (ccd_entry.atom_names[0].upper() if ccd_entry is not None else "CA"): (
                    mp._ResolvedAtom(
                        name=ccd_entry.atom_names[0] if ccd_entry is not None else "CA",
                        element=ccd_entry.atom_elements[0] if ccd_entry is not None else 6,
                        coords=(float(pts[0, 0]), float(pts[0, 1]), float(pts[0, 2])),
                        occ=1.0,
                        resolved=True,
                        altloc="",
                    )
                )
            },
            atom_coords=pts.astype(np.float32),
            atom_resolved=np.ones(pts.shape[0], dtype=np.bool_),
        )
        return mp._ChainBuild(
            chain_id=chain_id,
            orig_label_asym_id=chain_id,
            orig_author_chain_id=chain_id,
            copy_key=(0, 0),
            mol_type=mol_type,
            entity_type="non-polymer" if mol_type == MolType.LIGAND else "polymer",
            sequence="G" if mol_type == MolType.PROTEIN else "",
            entity_key=chain_id,
            has_modres=False,
            components=[comp],
            resolved_coords=pts.astype(np.float32),
            num_tokens=pts.shape[0],
        )

    zn_entry = CCDEntry(
        code="ZN",
        chem_type="NON-POLYMER",
        is_saccharide=False,
        parent_comp_id=None,
        smiles="[Zn+2]",
        valid=True,
        atom_names=("ZN",),
        atom_elements=(30,),
        atom_charges=(2,),
        leaving_flags=(False,),
        bonds_src=(),
        bonds_dst=(),
        bonds_order=(),
        ref_pos=(0.0, 0.0, 0.0),
        fp_bytes=bytes(256),
        sym_perms=None,
        sym_n_perms=1,
    )

    # Track calls to _min_dist_to_target and _pair_distance_stats.
    real_min_dist = mp._min_dist_to_target
    real_pair_stats = mp._pair_distance_stats
    min_dist_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    pair_stats_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def spy_min_dist(pts_a: np.ndarray, pts_b: np.ndarray) -> np.ndarray:
        min_dist_calls.append((pts_a.shape, pts_b.shape))
        return real_min_dist(pts_a, pts_b)

    def spy_pair_stats(pts_a: np.ndarray, pts_b: np.ndarray, cutoff: float) -> tuple[int, float]:
        pair_stats_calls.append((pts_a.shape, pts_b.shape))
        return real_pair_stats(pts_a, pts_b, cutoff)

    # Verify chunk_b slicing works identically across > 4096 target atoms.
    rng = np.random.default_rng(7)
    pts_query = rng.normal(0.0, 5.0, size=(3, 3)).astype(np.float32)
    pts_big = rng.normal(0.0, 10.0, size=(4500, 3)).astype(np.float32)
    expected_min = np.min(
        np.linalg.norm(
            pts_query.astype(np.float64)[:, None, :] - pts_big.astype(np.float64)[None, :, :],
            axis=-1,
        ),
        axis=1,
    )
    np.testing.assert_allclose(real_min_dist(pts_query, pts_big), expected_min, rtol=1e-12)

    monkeypatch.setattr(mp, "_min_dist_to_target", spy_min_dist)
    monkeypatch.setattr(mp, "_pair_distance_stats", spy_pair_stats)

    # 1. _filter_uncoordinated_metals skips distant non-metal chains via AABB.
    ch_a = _make_chain("A", np.array([[0.0, 0.0, 0.0]], dtype=np.float32))
    ch_far = _make_chain("F", np.array([[200.0, 0.0, 0.0]], dtype=np.float32))
    zn_near = _make_chain(
        "Z1",
        np.array([[2.1, 0.0, 0.0]], dtype=np.float32),
        mol_type=MolType.LIGAND,
        ccd_entry=zn_entry,
    )
    zn_far = _make_chain(
        "Z2",
        np.array([[100.0, 0.0, 0.0]], dtype=np.float32),
        mol_type=MolType.LIGAND,
        ccd_entry=zn_entry,
    )
    kept_metals = mp._filter_uncoordinated_metals([ch_a, ch_far, zn_near, zn_far])
    assert [ch.chain_id for ch in kept_metals] == ["A", "F", "Z1"]
    assert len(min_dist_calls) == 1

    # 2. _has_clash_artifact skips distant chain pairs via AABB and still catches close clashes.
    min_dist_calls.clear()
    ch_b_far = _make_chain("B", np.array([[50.0, 0.0, 0.0]], dtype=np.float32))
    ch_c_far = _make_chain("C", np.array([[100.0, 0.0, 0.0]], dtype=np.float32))
    assert not mp._has_clash_artifact([ch_a, ch_b_far, ch_c_far], frozenset())
    assert min_dist_calls == []
    ch_clash = _make_chain("D", np.array([[0.5, 0.0, 0.0]], dtype=np.float32))
    assert mp._has_clash_artifact([ch_a, ch_b_far, ch_clash], frozenset())
    assert len(min_dist_calls) == 1

    # 3. _cap_giant_assembly skips distant chain pairs while preserving contact selection.
    ch_close = _make_chain("B", np.array([[2.5, 0.0, 0.0]], dtype=np.float32))
    capped = mp._cap_giant_assembly([ch_a, ch_close, ch_c_far], [], max_chains=2, max_tokens=10)
    assert {ch.chain_id for ch in capped} == {"A", "B"}
    assert len(pair_stats_calls) == 1

    # 4. Full parse_mmcif_entry final contact scan skips distant chains (A vs C, B vs C).
    pair_stats_calls.clear()
    lines: list[str] = []
    serial = 1
    for cid, x0 in (("A", 0.0), ("B", 3.0), ("C", 150.0)):
        for ri in range(1, 5):
            for aname, sym, dx in (
                ("N", "N", 0.0),
                ("CA", "C", 0.5),
                ("C", "C", 1.0),
                ("O", "O", 1.5),
            ):
                lines.append(
                    _atom_site_line(
                        serial,
                        symbol=sym,
                        atom_id=aname,
                        comp_id="GLY",
                        label_asym_id=cid,
                        entity_id=1,
                        label_seq_id=ri,
                        xyz=(x0 + dx, ri * 3.8, 0.0),
                        auth_seq_id=ri,
                    )
                )
                serial += 1
    cif = f"""\
data_9AAB
_entry.id 9AAB
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 2.0
_pdbx_audit_revision_history.ordinal 1
_pdbx_audit_revision_history.revision_date 2023-09-01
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
1 1 GLY
1 2 GLY
1 3 GLY
1 4 GLY
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
B 1
C 1
{_ATOM_SITE_HEADER}
{chr(10).join(lines)}
"""
    res = parse_mmcif_entry(
        _write_cif(tmp_path / "9aab.cif", cif), ccd_lookup, conformers=conformers
    )
    assert isinstance(res, ParsedAssembly)
    assert list(zip(res.meta.contacting_pairs_a, res.meta.contacting_pairs_b, strict=True)) == [
        ("A", "B")
    ]
    assert len(pair_stats_calls) == 1
