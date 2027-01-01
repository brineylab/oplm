"""Tests for tools.fold_data.distill and DISTILL_META_SCHEMA."""

from __future__ import annotations

import gzip
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pytest
from tools.fold_data.ccd_index import find_heavy_atom_automorphisms
from tools.fold_data.distill import (
    ParsedDistillEntry,
    parse_predicted_structure_bytes,
    validate_plddt_scale,
)
from tools.fold_data.mmcif_parser import ParsedAssembly, parse_mmcif_entry
from tools.fold_data.schemas import (
    ASSEMBLY_META_SCHEMA,
    DISTILL_EXTRA_META_FIELDS,
    DISTILL_META_SCHEMA,
    CCDEntry,
)

from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.complex import complex_to_row, rows_to_table, table_row_to_complex
from oplm.fold.data.featurize import featurize_complex
from oplm.fold.data.vocab import MolType

if TYPE_CHECKING:
    from pathlib import Path


def _pdb_atom_line(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float],
    *,
    record: str = "ATOM",
    icode: str = " ",
    occ: float = 1.0,
    bfactor: float | str = 85.0,
    element: str = "C",
) -> str:
    atom_field = f" {name:<3s}" if len(name) < 4 else f"{name:<4s}"
    x, y, z = xyz
    b_str = f"{bfactor:>6s}" if isinstance(bfactor, str) else f"{bfactor:6.2f}"
    return (
        f"{record:<6s}{serial:5d} {atom_field} {resname:>3s} {chain:1s}"
        f"{resseq:4d}{icode:1s}   {x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{b_str}"
        f"          {element:>2s}  "
    )


def _cif_atom_line(
    serial: int,
    *,
    group: str = "ATOM",
    symbol: str,
    atom_id: str,
    comp_id: str,
    label_asym_id: str,
    entity_id: int,
    label_seq_id: int | str,
    ins_code: str = "?",
    xyz: tuple[float, float, float],
    occ: float = 1.0,
    bfactor: float | str = 85.0,
    auth_seq_id: int,
    auth_asym_id: str | None = None,
) -> str:
    auth_asym = label_asym_id if auth_asym_id is None else auth_asym_id
    x, y, z = xyz
    b_str = bfactor if isinstance(bfactor, str) else f"{bfactor:.2f}"
    return (
        f"{group} {serial} {symbol} {atom_id} . {comp_id} "
        f"{label_asym_id} {entity_id} {label_seq_id} {ins_code} "
        f"{x:.3f} {y:.3f} {z:.3f} {occ:.2f} {b_str} {auth_seq_id} {auth_asym} 1"
    )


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

_ELEM_SYMBOL = {6: "C", 7: "N", 8: "O", 15: "P", 16: "S"}


def _residue_atoms_from_template(
    conformers: ReferenceConformers,
    resname: str,
    origin: tuple[float, float, float],
) -> list[tuple[str, str, tuple[float, float, float]]]:
    tmpl = conformers[resname]
    ox, oy, oz = origin
    pos = tmpl.positions.numpy()
    out: list[tuple[str, str, tuple[float, float, float]]] = []
    for name, elem, xyz in zip(tmpl.atoms, tmpl.elements, pos, strict=True):
        out.append(
            (
                name,
                _ELEM_SYMBOL[int(elem)],
                (ox + float(xyz[0]), oy + float(xyz[1]), oz + float(xyz[2])),
            )
        )
    return out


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
    gol = _make_ccd_entry(
        "GOL",
        "NON-POLYMER",
        [
            ("C1", 6, 0, False, (0.0, 0.0, 0.0)),
            ("O1", 8, 0, False, (1.4, 0.0, 0.0)),
        ],
        [("C1", "O1", 1)],
    )
    return {"BEN": ben, "NAG": nag, "GOL": gol}


def _assert_distill_roundtrip(entry: ParsedDistillEntry) -> None:
    row = complex_to_row(entry.complex)
    table = rows_to_table([row])
    rt = table_row_to_complex(table, 0)
    assert rt.id == entry.complex.id
    assert rt.is_distillation is True
    np.testing.assert_allclose(rt.atom_plddt, entry.complex.atom_plddt, atol=1e-6)
    np.testing.assert_array_equal(rt.atom_bonds_src, entry.complex.atom_bonds_src)
    np.testing.assert_array_equal(rt.atom_bonds_dst, entry.complex.atom_bonds_dst)
    np.testing.assert_array_equal(rt.token_bonds_src, entry.complex.token_bonds_src)
    np.testing.assert_array_equal(rt.token_bonds_dst, entry.complex.token_bonds_dst)

    meta_tbl = pa.Table.from_pylist([entry.meta], schema=DISTILL_META_SCHEMA)
    assert meta_tbl.num_rows == 1
    assert set(entry.meta.keys()) == set(DISTILL_META_SCHEMA.names)
    assert entry.meta["part_file"] == ""
    assert entry.meta["part_row"] == -1
    assert entry.meta["method"] == "PREDICTED"

    ex = featurize_complex(rt)
    assert ex.features.num_tokens == entry.complex.num_tokens


def test_distill_meta_schema_extends_assembly_meta_schema() -> None:
    assert DISTILL_META_SCHEMA.names[: len(ASSEMBLY_META_SCHEMA)] == ASSEMBLY_META_SCHEMA.names
    extra_names = [f.name for f in DISTILL_EXTRA_META_FIELDS]
    assert extra_names == [
        "source_dataset",
        "mean_plddt",
        "plddt70_frac",
        "chain_mean_plddt",
        "chain_plddt70_frac",
    ]
    assert DISTILL_META_SCHEMA.names[len(ASSEMBLY_META_SCHEMA) :] == extra_names
    for field in DISTILL_EXTRA_META_FIELDS:
        assert field.nullable is False
    assert DISTILL_META_SCHEMA.field("source_dataset").type == pa.string()
    assert DISTILL_META_SCHEMA.field("mean_plddt").type == pa.float32()
    assert DISTILL_META_SCHEMA.field("plddt70_frac").type == pa.float32()
    assert DISTILL_META_SCHEMA.field("chain_mean_plddt").type == pa.list_(pa.float32())
    assert DISTILL_META_SCHEMA.field("chain_plddt70_frac").type == pa.list_(pa.float32())


def test_parse_predicted_pdb_and_cif_parity_numbering_gaps_and_ssbond() -> None:
    """Review Focus 1: .pdb/.pdb.gz/.cif/.cif.gz parity with gaps, 25A, SSBOND, per-atom B."""
    conformers = ReferenceConformers.load()

    # Chain A: CYS(10), ALA(25), GLY(25A), VAL(26)
    # Chain B: CYS(10), ALA(25), GLY(25A), SER(26)
    # CYS A 10 SG at (3.70, -0.77, -1.21) and CYS B 10 SG at (5.73, -0.77, -1.21) -> 2.03 A.
    chain_a_spec = [
        (
            1,
            10,
            " ",
            "CYS",
            [
                ("N", "N", (0.00, 0.00, 0.00), 85.50),
                ("CA", "C", (1.46, 0.00, 0.00), 85.50),
                ("C", "C", (2.01, 1.42, 0.00), 85.50),
                ("O", "O", (1.25, 2.39, 0.00), 85.50),
                ("CB", "C", (1.99, -0.77, -1.21), 80.00),
                ("SG", "S", (3.70, -0.77, -1.21), 80.00),
            ],
        ),
        (
            2,
            25,
            " ",
            "ALA",
            [
                ("N", "N", (3.30, 1.50, 0.00), 90.00),
                ("CA", "C", (4.70, 1.50, 0.00), 90.00),
                ("C", "C", (5.30, 2.90, 0.00), 90.00),
                ("O", "O", (4.55, 3.85, 0.00), 90.00),
                ("CB", "C", (5.20, 0.70, -1.20), 82.00),
            ],
        ),
        (
            3,
            25,
            "A",
            "GLY",
            [
                ("N", "N", (6.60, 3.00, 0.00), 75.00),
                ("CA", "C", (8.00, 3.00, 0.00), 75.00),
                ("C", "C", (8.60, 4.40, 0.00), 75.00),
                ("O", "O", (7.85, 5.35, 0.00), 75.00),
            ],
        ),
        (
            4,
            26,
            " ",
            "VAL",
            [
                ("N", "N", (9.90, 4.50, 0.00), 70.00),
                ("CA", "C", (11.30, 4.50, 0.00), 70.00),
                ("C", "C", (11.90, 5.90, 0.00), 70.00),
                ("O", "O", (11.15, 6.85, 0.00), 70.00),
                ("CB", "C", (11.80, 3.70, -1.20), 65.00),
                ("CG1", "C", (13.30, 3.70, -1.20), 65.00),
                ("CG2", "C", (11.30, 2.25, -1.20), 65.00),
            ],
        ),
    ]
    chain_b_spec = [
        (
            1,
            10,
            " ",
            "CYS",
            [
                ("N", "N", (9.50, -0.77, -1.21), 88.00),
                ("CA", "C", (8.20, -0.77, -1.21), 88.00),
                ("C", "C", (7.80, 0.65, -1.21), 88.00),
                ("O", "O", (8.55, 1.60, -1.21), 88.00),
                ("CB", "C", (7.40, -1.40, -2.30), 81.00),
                ("SG", "S", (5.73, -0.77, -1.21), 81.00),
            ],
        ),
        (
            2,
            25,
            " ",
            "ALA",
            [
                ("N", "N", (11.00, 1.50, -5.00), 92.00),
                ("CA", "C", (12.40, 1.50, -5.00), 92.00),
                ("C", "C", (13.00, 2.90, -5.00), 92.00),
                ("O", "O", (12.25, 3.85, -5.00), 92.00),
                ("CB", "C", (12.90, 0.70, -6.20), 84.00),
            ],
        ),
        (
            3,
            25,
            "A",
            "GLY",
            [
                ("N", "N", (14.30, 3.00, -5.00), 60.00),
                ("CA", "C", (15.70, 3.00, -5.00), 60.00),
                ("C", "C", (16.30, 4.40, -5.00), 60.00),
                ("O", "O", (15.55, 5.35, -5.00), 60.00),
            ],
        ),
        (
            4,
            26,
            " ",
            "SER",
            [
                ("N", "N", (17.60, 4.50, -5.00), 78.00),
                ("CA", "C", (19.00, 4.50, -5.00), 78.00),
                ("C", "C", (19.60, 5.90, -5.00), 78.00),
                ("O", "O", (18.85, 6.85, -5.00), 78.00),
                ("CB", "C", (19.50, 3.70, -6.20), 74.00),
                ("OG", "O", (20.90, 3.70, -6.20), 74.00),
            ],
        ),
    ]

    pdb_lines = [
        "SSBOND   1 CYS A   10    CYS B   10                          1555   1555  2.03",
    ]
    cif_atom_lines: list[str] = []
    serial = 1
    for chain_id, entity_id, spec in (("A", 1, chain_a_spec), ("B", 2, chain_b_spec)):
        for lseq, aseq, icode, resname, atoms in spec:
            for aname, sym, xyz, bval in atoms:
                pdb_lines.append(
                    _pdb_atom_line(
                        serial,
                        aname,
                        resname,
                        chain_id,
                        aseq,
                        xyz,
                        icode=icode,
                        bfactor=bval,
                        element=sym,
                    )
                )
                cif_atom_lines.append(
                    _cif_atom_line(
                        serial,
                        symbol=sym,
                        atom_id=aname,
                        comp_id=resname,
                        label_asym_id=chain_id,
                        entity_id=entity_id,
                        label_seq_id=lseq,
                        ins_code="?" if icode == " " else icode,
                        xyz=xyz,
                        bfactor=bval,
                        auth_seq_id=aseq,
                        auth_asym_id=chain_id,
                    )
                )
                serial += 1
        pdb_lines.append("TER")
    pdb_lines.append("END")

    pdb_bytes = ("\n".join(pdb_lines) + "\n").encode("utf-8")
    cif_text = f"""\
data_PRED1
loop_
_entity.id
_entity.type
1 polymer
2 polymer
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
2 'polypeptide(L)'
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 CYS
1 2 ALA
1 3 GLY
1 4 VAL
2 1 CYS
2 2 ALA
2 3 GLY
2 4 SER
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
B 2
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.pdbx_ptnr1_PDB_ins_code
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.pdbx_ptnr2_PDB_ins_code
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr2_symmetry
disulf1 disulf A CYS 1 10 ? SG 1_555 B CYS 1 10 ? SG 1_555
{_CIF_ATOM_HEADER}
{chr(10).join(cif_atom_lines)}
"""
    cif_bytes = cif_text.encode("utf-8")

    variants = [
        ("pdb", pdb_bytes),
        (".PDB.GZ", gzip.compress(pdb_bytes)),
        ("cif", cif_bytes),
        (".cif.gz", gzip.compress(cif_bytes)),
    ]
    parsed_all: list[ParsedDistillEntry] = []
    for fmt, payload in variants:
        res = parse_predicted_structure_bytes(
            payload,
            fmt,
            entry_id="pred_complex_001",
            source_dataset="openproteinset",
            conformers=conformers,
        )
        assert isinstance(res, ParsedDistillEntry), f"{fmt} failed with {res!r}"
        _assert_distill_roundtrip(res)
        parsed_all.append(res)

    ref = parsed_all[0]
    c = ref.complex
    assert c.id == "pred_complex_001"
    assert c.is_distillation is True
    assert [ch.chain_id for ch in c.chains] == ["A", "B"]
    assert [ch.protein_sequence for ch in c.chains] == ["CAGV", "CAGS"]
    assert c.num_tokens == 8
    assert bool(np.all(c.atom_resolved))
    assert bool(np.all(c.token_frame_valid))
    assert c.atom_plddt.dtype == np.float32
    assert bool(np.all((c.atom_plddt >= 0.0) & (c.atom_plddt <= 1.0)))

    # Per-atom pLDDT on Chain A CYS(10): CA=0.855, CB=0.80
    a_tok0_start = int(c.token_atom_start[0])
    cys_atoms = conformers["CYS"].atoms
    ca_idx = a_tok0_start + cys_atoms.index("CA")
    cb_idx = a_tok0_start + cys_atoms.index("CB")
    sg_a_idx = a_tok0_start + cys_atoms.index("SG")
    assert c.atom_plddt[ca_idx] == pytest.approx(0.855, abs=1e-5)
    assert c.atom_plddt[cb_idx] == pytest.approx(0.80, abs=1e-5)

    # Disulfide bond between Chain A CYS(10) SG and Chain B CYS(10) SG in atom_bonds_src/dst only
    b_tok0 = int(c.chain_tokens(1)[0])
    sg_b_idx = int(c.token_atom_start[b_tok0]) + cys_atoms.index("SG")
    atom_bond_pairs = set(zip(c.atom_bonds_src.tolist(), c.atom_bonds_dst.tolist(), strict=True))
    assert (min(sg_a_idx, sg_b_idx), max(sg_a_idx, sg_b_idx)) in atom_bond_pairs
    assert c.token_bonds_src.size == 0

    # Token-center averages:
    # Chain A centers: 0.855, 0.90, 0.75, 0.70 -> mean = 0.80125, >=0.70 frac = 4/4 = 1.0
    # Chain B centers: 0.88, 0.92, 0.60, 0.78 -> mean = 0.795, >=0.70 frac = 3/4 = 0.75
    assert ref.meta["source_dataset"] == "openproteinset"
    assert ref.meta["mean_plddt"] == pytest.approx((0.80125 + 0.795) / 2.0, abs=1e-5)
    assert ref.meta["plddt70_frac"] == pytest.approx(7.0 / 8.0, abs=1e-5)
    assert ref.meta["chain_mean_plddt"] == pytest.approx([0.80125, 0.795], abs=1e-5)
    assert ref.meta["chain_plddt70_frac"] == pytest.approx([1.0, 0.75], abs=1e-5)

    # Exact parity across .pdb, .pdb.gz, .cif, and .cif.gz
    for other in parsed_all[1:]:
        oc = other.complex
        assert [ch.chain_id for ch in oc.chains] == [ch.chain_id for ch in c.chains]
        assert [ch.protein_sequence for ch in oc.chains] == [ch.protein_sequence for ch in c.chains]
        np.testing.assert_array_equal(oc.token_res_type, c.token_res_type)
        np.testing.assert_array_equal(oc.token_mol_type, c.token_mol_type)
        np.testing.assert_array_equal(oc.token_asym_id, c.token_asym_id)
        np.testing.assert_array_equal(oc.token_lm_pos, c.token_lm_pos)
        np.testing.assert_array_equal(oc.atom_resolved, c.atom_resolved)
        np.testing.assert_allclose(oc.atom_coords, c.atom_coords, atol=1e-4)
        np.testing.assert_allclose(oc.atom_plddt, c.atom_plddt, atol=1e-5)
        np.testing.assert_array_equal(oc.atom_bonds_src, c.atom_bonds_src)
        np.testing.assert_array_equal(oc.atom_bonds_dst, c.atom_bonds_dst)
        np.testing.assert_array_equal(oc.token_bonds_src, c.token_bonds_src)
        np.testing.assert_array_equal(oc.token_bonds_dst, c.token_bonds_dst)
        assert other.meta["mean_plddt"] == pytest.approx(ref.meta["mean_plddt"], abs=1e-5)
        assert other.meta["plddt70_frac"] == pytest.approx(ref.meta["plddt70_frac"], abs=1e-5)
        assert other.meta["chain_mean_plddt"] == pytest.approx(
            ref.meta["chain_mean_plddt"], abs=1e-5
        )
        assert other.meta["chain_plddt70_frac"] == pytest.approx(
            ref.meta["chain_plddt70_frac"], abs=1e-5
        )


def _build_chain_cif(
    conformers: ReferenceConformers,
    residues: list[tuple[str, float | str, float]],
    *,
    atom_overrides: dict[tuple[int, str], tuple[float, float | str]] | None = None,
) -> bytes:
    """Build a minimal 1-chain mmCIF with per-residue (comp_id, bfactor, occ) and atom overrides."""
    overrides = atom_overrides or {}
    seq_lines: list[str] = []
    atom_lines: list[str] = []
    serial = 1
    for res_i, (comp_id, bval, occ) in enumerate(residues, start=1):
        seq_lines.append(f"1 {res_i} {comp_id}")
        for aname, sym, xyz in _residue_atoms_from_template(
            conformers, comp_id, (res_i * 6.0, 0.0, 0.0)
        ):
            a_occ, a_bval = overrides.get((res_i, aname), (occ, bval))
            atom_lines.append(
                _cif_atom_line(
                    serial,
                    symbol=sym,
                    atom_id=aname,
                    comp_id=comp_id,
                    label_asym_id="A",
                    entity_id=1,
                    label_seq_id=res_i,
                    xyz=xyz,
                    occ=a_occ,
                    bfactor=a_bval,
                    auth_seq_id=res_i,
                    auth_asym_id="A",
                )
            )
            serial += 1
    cif = f"""\
data_TEST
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
    return cif.encode("utf-8")


def test_plddt_scale_validation_low_bfactors_and_token_center_averaging(tmp_path: Path) -> None:
    """Review Focus 2: scale validation, no auto-scaling, token-center stats, NaN & occ=0."""
    conformers = ReferenceConformers.load()

    # 1. validate_plddt_scale accepts only 100.0 and 1.0
    assert validate_plddt_scale(100.0) == 100.0
    assert validate_plddt_scale(100) == 100.0
    assert validate_plddt_scale(1.0) == 1.0
    assert validate_plddt_scale(1) == 1.0
    for bad in (True, False, float("nan"), float("inf"), float("-inf"), 50.0, 0.0, -1.0):
        with pytest.raises(ValueError):
            validate_plddt_scale(bad)

    # 2. b_iso=0.85 at plddt_scale=100.0 yields 0.0085 (no heuristic auto-scaling)
    low_b_cif = _build_chain_cif(
        conformers,
        [("ALA", 0.85, 1.0), ("GLY", 0.85, 1.0), ("SER", 0.85, 1.0), ("VAL", 0.85, 1.0)],
    )
    res_100 = parse_predicted_structure_bytes(
        low_b_cif,
        "cif",
        entry_id="low_b_100",
        conformers=conformers,
        plddt_scale=100.0,
    )
    assert isinstance(res_100, ParsedDistillEntry)
    np.testing.assert_allclose(res_100.complex.atom_plddt, 0.0085, atol=1e-6)
    assert res_100.meta["mean_plddt"] == pytest.approx(0.0085, abs=1e-6)
    assert res_100.meta["plddt70_frac"] == pytest.approx(0.0)

    # Same bytes at plddt_scale=1.0 yield 0.85
    res_1 = parse_predicted_structure_bytes(
        low_b_cif,
        "cif",
        entry_id="low_b_1",
        conformers=conformers,
        plddt_scale=1.0,
    )
    assert isinstance(res_1, ParsedDistillEntry)
    np.testing.assert_allclose(res_1.complex.atom_plddt, 0.85, atol=1e-5)
    assert res_1.meta["mean_plddt"] == pytest.approx(0.85, abs=1e-5)
    assert res_1.meta["plddt70_frac"] == pytest.approx(1.0)

    # parse_predicted_structure_bytes rejects bad plddt_scale / bad fmt with ValueError
    with pytest.raises(ValueError):
        parse_predicted_structure_bytes(low_b_cif, "cif", entry_id="x", plddt_scale=True)
    with pytest.raises(ValueError):
        parse_predicted_structure_bytes(low_b_cif, "cif", entry_id="x", plddt_scale=float("nan"))
    with pytest.raises(ValueError):
        parse_predicted_structure_bytes(low_b_cif, "cif", entry_id="x", plddt_scale=50.0)
    with pytest.raises(ValueError):
        parse_predicted_structure_bytes(low_b_cif, "xyz", entry_id="x")

    # 3. TRP (14 atoms, b_iso=90) + GLY (4 atoms, b_iso=50) -> token-center average 0.70, 0.50
    trp_gly_cif = _build_chain_cif(
        conformers,
        [("TRP", 90.0, 1.0), ("GLY", 50.0, 1.0), ("TRP", 90.0, 1.0), ("GLY", 50.0, 1.0)],
    )
    res_tg = parse_predicted_structure_bytes(
        trp_gly_cif, "cif", entry_id="trp_gly", conformers=conformers
    )
    assert isinstance(res_tg, ParsedDistillEntry)
    assert res_tg.meta["mean_plddt"] == pytest.approx(0.70, abs=1e-5)
    assert res_tg.meta["plddt70_frac"] == pytest.approx(0.50, abs=1e-5)
    assert res_tg.meta["chain_mean_plddt"] == pytest.approx([0.70], abs=1e-5)
    assert res_tg.meta["chain_plddt70_frac"] == pytest.approx([0.50], abs=1e-5)
    assert res_tg.meta["method"] == "PREDICTED"

    # Finite out-of-range b_iso values clip to [0.0, 1.0] (100.5 -> 1.0, -5.0 -> 0.0 at scale 100;
    # 1.05 -> 1.0 at scale 1.0).
    clip_cif = _build_chain_cif(
        conformers,
        [("TRP", 90.0, 1.0), ("GLY", 50.0, 1.0), ("TRP", 90.0, 1.0), ("GLY", 50.0, 1.0)],
        atom_overrides={(1, "CA"): (1.0, 100.5), (2, "CA"): (1.0, -5.0)},
    )
    res_clip = parse_predicted_structure_bytes(
        clip_cif, "cif", entry_id="clip_100", conformers=conformers, plddt_scale=100.0
    )
    assert isinstance(res_clip, ParsedDistillEntry)
    assert res_clip.complex.atom_plddt[int(res_clip.complex.token_center_atom[0])] == pytest.approx(
        1.0
    )
    assert res_clip.complex.atom_plddt[int(res_clip.complex.token_center_atom[1])] == pytest.approx(
        0.0
    )
    assert bool(np.all((res_clip.complex.atom_plddt >= 0.0) & (res_clip.complex.atom_plddt <= 1.0)))

    clip_scale1_cif = _build_chain_cif(
        conformers,
        [("ALA", 1.05, 1.0), ("GLY", -0.20, 1.0), ("SER", 0.80, 1.0), ("VAL", 0.60, 1.0)],
    )
    res_clip1 = parse_predicted_structure_bytes(
        clip_scale1_cif, "cif", entry_id="clip_1", conformers=conformers, plddt_scale=1.0
    )
    assert isinstance(res_clip1, ParsedDistillEntry)
    assert res_clip1.complex.atom_plddt[
        int(res_clip1.complex.token_center_atom[0])
    ] == pytest.approx(1.0)
    assert res_clip1.complex.atom_plddt[
        int(res_clip1.complex.token_center_atom[1])
    ] == pytest.approx(0.0)

    # 4. Non-finite B-factors (nan, inf, -inf) on a resolved atom -> "invalid_plddt"
    nan_resolved_cif = _build_chain_cif(
        conformers,
        [("TRP", 90.0, 1.0), ("GLY", 50.0, 1.0), ("TRP", 90.0, 1.0), ("GLY", 50.0, 1.0)],
        atom_overrides={(1, "CA"): (1.0, "nan")},
    )
    for bad_token in ("nan", "inf", "-inf", "1e40", "-1e40"):
        bad_cif = _build_chain_cif(
            conformers,
            [("TRP", 90.0, 1.0), ("GLY", 50.0, 1.0), ("TRP", 90.0, 1.0), ("GLY", 50.0, 1.0)],
            atom_overrides={(1, "CA"): (1.0, bad_token)},
        )
        assert (
            parse_predicted_structure_bytes(
                bad_cif, "cif", entry_id=f"nonfinite_{bad_token}", conformers=conformers
            )
            == "invalid_plddt"
        )

    # 5. occ=0.0 unresolved atom gets atom_plddt == 0.0 and is excluded from token-center averages
    # Residue 5 (ALA) has CA occ=0.0 with NaN B-factor (and CB occ=1.0 b=90.0).
    occ0_cif = _build_chain_cif(
        conformers,
        [
            ("TRP", 90.0, 1.0),
            ("GLY", 50.0, 1.0),
            ("TRP", 90.0, 1.0),
            ("GLY", 50.0, 1.0),
            ("ALA", 90.0, 1.0),
        ],
        atom_overrides={(5, "CA"): (0.0, "nan")},
    )
    res_occ0 = parse_predicted_structure_bytes(
        occ0_cif, "cif", entry_id="occ0", conformers=conformers
    )
    assert isinstance(res_occ0, ParsedDistillEntry)
    ala5_ca = int(res_occ0.complex.token_center_atom[4])
    assert not bool(res_occ0.complex.atom_resolved[ala5_ca])
    assert res_occ0.complex.atom_plddt[ala5_ca] == pytest.approx(0.0)
    # Token 5 center is excluded, so averages remain 0.70 and 0.50 over the 4 resolved centers.
    assert res_occ0.meta["mean_plddt"] == pytest.approx(0.70, abs=1e-5)
    assert res_occ0.meta["plddt70_frac"] == pytest.approx(0.50, abs=1e-5)

    # 6. Zero resolved token centers -> "empty"
    no_centers_cif = _build_chain_cif(
        conformers,
        [("ALA", 90.0, 1.0), ("ALA", 90.0, 1.0), ("ALA", 90.0, 1.0), ("ALA", 90.0, 1.0)],
        atom_overrides={
            (1, "CA"): (0.0, 90.0),
            (2, "CA"): (0.0, 90.0),
            (3, "CA"): (0.0, 90.0),
            (4, "CA"): (0.0, 90.0),
        },
    )
    assert (
        parse_predicted_structure_bytes(
            no_centers_cif, "cif", entry_id="no_centers", conformers=conformers
        )
        == "empty"
    )

    # 7. Experimental parse_mmcif_entry MUST NOT reject NaN B-factors (is_distillation=False)
    exp_cif = (
        "data_9EXP\n"
        "_entry.id 9EXP\n"
        "_exptl.method 'X-RAY DIFFRACTION'\n"
        "_refine.ls_d_res_high 2.0\n"
        "_pdbx_audit_revision_history.ordinal 1\n"
        "_pdbx_audit_revision_history.revision_date 2023-01-01\n"
        + nan_resolved_cif.decode("utf-8").split("\n", 1)[1]
    )
    exp_path = tmp_path / "9exp.cif"
    exp_path.write_text(exp_cif, encoding="utf-8")
    exp_res = parse_mmcif_entry(exp_path, {}, conformers=conformers)
    assert isinstance(exp_res, ParsedAssembly)
    assert exp_res.complex.is_distillation is False
    np.testing.assert_array_equal(
        exp_res.complex.atom_plddt, exp_res.complex.atom_resolved.astype(np.float32)
    )


def test_optional_ccd_lookup_polymers_and_ligands() -> None:
    """ccd_lookup=None keeps AA/RNA/DNA and drops HETATMs; CCD dict tokenizes ligands cleanly."""
    conformers = ReferenceConformers.load()
    ccd_lookup = _mini_ccd_lookup()

    pdb_lines = [
        "LINK         ND2 ASN A   3                C1   NAG A 202     1555   1555  1.45",
    ]
    serial = 1

    # Protein chain A: ALA(1), GLY(2), ASN(3), VAL(4)
    prot_spec = [
        (
            1,
            "ALA",
            [
                ("N", "N", (0.00, 0.00, 0.00)),
                ("CA", "C", (1.46, 0.00, 0.00)),
                ("C", "C", (2.01, 1.42, 0.00)),
                ("O", "O", (1.25, 2.39, 0.00)),
                ("CB", "C", (1.99, -0.77, -1.21)),
            ],
        ),
        (
            2,
            "GLY",
            [
                ("N", "N", (3.30, 1.50, 0.00)),
                ("CA", "C", (4.70, 1.50, 0.00)),
                ("C", "C", (5.30, 2.90, 0.00)),
                ("O", "O", (4.55, 3.85, 0.00)),
            ],
        ),
        (
            3,
            "ASN",
            [
                ("N", "N", (6.50, 3.00, 0.00)),
                ("CA", "C", (7.90, 3.00, 0.00)),
                ("C", "C", (8.50, 4.40, 0.00)),
                ("O", "O", (7.75, 5.35, 0.00)),
                ("CB", "C", (8.50, 2.20, -1.20)),
                ("CG", "C", (9.60, 3.00, -0.60)),
                ("OD1", "O", (10.10, 2.60, 0.50)),
                ("ND2", "N", (10.00, 4.00, 0.00)),
            ],
        ),
        (
            4,
            "VAL",
            [
                ("N", "N", (9.80, 4.50, 0.00)),
                ("CA", "C", (11.20, 4.50, 0.00)),
                ("C", "C", (11.80, 5.90, 0.00)),
                ("O", "O", (11.05, 6.85, 0.00)),
                ("CB", "C", (11.70, 3.70, -1.20)),
                ("CG1", "C", (13.20, 3.70, -1.20)),
                ("CG2", "C", (11.20, 2.25, -1.20)),
            ],
        ),
    ]
    for aseq, resname, atoms in prot_spec:
        for aname, sym, xyz in atoms:
            pdb_lines.append(
                _pdb_atom_line(serial, aname, resname, "A", aseq, xyz, bfactor=90.0, element=sym)
            )
            serial += 1
    pdb_lines.append("TER")

    # HETATM BEN (symmetric benzene ring, 3.5 A from ALA1) on author chain A
    for i in range(6):
        xyz = (
            1.46 + float(1.4 * np.cos(i * np.pi / 3.0)),
            float(1.4 * np.sin(i * np.pi / 3.0)),
            3.50,
        )
        pdb_lines.append(
            _pdb_atom_line(
                serial,
                f"C{i + 1}",
                "BEN",
                "A",
                201,
                xyz,
                record="HETATM",
                bfactor=72.0,
                element="C",
            )
        )
        serial += 1

    # HETATM NAG covalently linked to ASN A 3 ND2 (10.0, 4.0, 0.0) -> NAG C1 at (11.45, 4.0, 0.0)
    # O1 leaving atom intentionally omitted.
    nag_coords = [
        ("C1", "C", (11.45, 4.00, 0.00)),
        ("C2", "C", (12.65, 4.80, 0.00)),
        ("C3", "C", (13.95, 4.00, 0.00)),
        ("C4", "C", (13.95, 2.60, 0.00)),
        ("C5", "C", (12.65, 1.90, 0.00)),
        ("O5", "O", (11.45, 2.60, 0.00)),
    ]
    for aname, sym, xyz in nag_coords:
        pdb_lines.append(
            _pdb_atom_line(
                serial,
                aname,
                "NAG",
                "A",
                202,
                xyz,
                record="HETATM",
                bfactor=78.0,
                element=sym,
            )
        )
        serial += 1

    # Crystallization aid GOL + water HOH on author chain A (both must be dropped)
    pdb_lines.append(
        _pdb_atom_line(
            serial,
            "C1",
            "GOL",
            "A",
            203,
            (0.0, 5.0, 5.0),
            record="HETATM",
            bfactor=80.0,
            element="C",
        )
    )
    serial += 1
    pdb_lines.append(
        _pdb_atom_line(
            serial,
            "O",
            "HOH",
            "A",
            301,
            (0.0, -5.0, 5.0),
            record="HETATM",
            bfactor=50.0,
            element="O",
        )
    )
    serial += 1

    # RNA chain R: A, G, C, U
    for ri, rcode in enumerate(("A", "G", "C", "U"), start=1):
        for aname, sym, xyz in _residue_atoms_from_template(
            conformers, rcode, (30.0 + ri * 7.0, 20.0, 0.0)
        ):
            pdb_lines.append(
                _pdb_atom_line(serial, aname, rcode, "R", ri, xyz, bfactor=84.0, element=sym)
            )
            serial += 1
    pdb_lines.append("TER")

    # DNA chain D: DA, DG, DC, DT
    for ri, dcode in enumerate(("DA", "DG", "DC", "DT"), start=1):
        for aname, sym, xyz in _residue_atoms_from_template(
            conformers, dcode, (30.0 + ri * 7.0, 40.0, 0.0)
        ):
            pdb_lines.append(
                _pdb_atom_line(serial, aname, dcode, "D", ri, xyz, bfactor=82.0, element=sym)
            )
            serial += 1
    pdb_lines.append("TER")
    pdb_lines.append("END")

    pdb_bytes = ("\n".join(pdb_lines) + "\n").encode("utf-8")

    # Case 1: ccd_lookup=None keeps AA/RNA/DNA and drops BEN/NAG/GOL/HOH cleanly
    res_no_ccd = parse_predicted_structure_bytes(
        pdb_bytes,
        "pdb",
        entry_id="poly_only",
        ccd_lookup=None,
        conformers=conformers,
    )
    assert isinstance(res_no_ccd, ParsedDistillEntry)
    _assert_distill_roundtrip(res_no_ccd)
    assert [ch.chain_id for ch in res_no_ccd.complex.chains] == ["A", "R", "D"]
    assert [ch.mol_type for ch in res_no_ccd.complex.chains] == [
        int(MolType.PROTEIN),
        int(MolType.RNA),
        int(MolType.DNA),
    ]
    assert res_no_ccd.meta["ligand_chain_ids"] == []
    assert res_no_ccd.meta["ligand_ccds"] == []

    # Case 2: Passing CCDEntry dict atom-tokenizes BEN & NAG without renaming polymer chain A
    res_ccd = parse_predicted_structure_bytes(
        pdb_bytes,
        "pdb",
        entry_id="poly_with_ligs",
        ccd_lookup=ccd_lookup,
        conformers=conformers,
    )
    assert isinstance(res_ccd, ParsedDistillEntry)
    _assert_distill_roundtrip(res_ccd)

    c = res_ccd.complex
    chain_ids = [ch.chain_id for ch in c.chains]
    assert "A" in chain_ids
    assert "Axp" not in chain_ids
    assert "R" in chain_ids
    assert "D" in chain_ids
    assert len(res_ccd.meta["ligand_chain_ids"]) == 2
    assert set(res_ccd.meta["ligand_ccds"]) == {"BEN", "NAG"}

    lig_by_ccd = dict(
        zip(res_ccd.meta["ligand_ccds"], res_ccd.meta["ligand_chain_ids"], strict=True)
    )
    ben_cid = lig_by_ccd["BEN"]
    nag_cid = lig_by_ccd["NAG"]
    assert ben_cid != "A" and nag_cid != "A"
    # Author chain for both split ligands stays "A"
    author_by_cid = dict(
        zip(res_ccd.meta["chain_ids"], res_ccd.meta["chain_author_ids"], strict=True)
    )
    assert author_by_cid["A"] == "A"
    assert author_by_cid[ben_cid] == "A"
    assert author_by_cid[nag_cid] == "A"

    # BEN is atom-tokenized (6 atoms, pLDDT 0.72); NAG drops O1 (6 atoms, pLDDT 0.78)
    ben_idx = chain_ids.index(ben_cid)
    nag_idx = chain_ids.index(nag_cid)
    ben_toks = c.chain_tokens(ben_idx)
    nag_toks = c.chain_tokens(nag_idx)
    assert len(ben_toks) == 6
    assert len(nag_toks) == 6
    np.testing.assert_allclose(c.atom_plddt[c.token_center_atom[ben_toks]], 0.72, atol=1e-5)
    np.testing.assert_allclose(c.atom_plddt[c.token_center_atom[nag_toks]], 0.78, atol=1e-5)

    # Covalent link ASN A 3 ND2 -- NAG C1 in BOTH token_bonds and atom_bonds
    a_idx = chain_ids.index("A")
    asn_tok = int(c.chain_tokens(a_idx)[2])
    asn_nd2 = int(c.token_atom_start[asn_tok]) + conformers["ASN"].atoms.index("ND2")
    nag_names = [c.atom_names()[int(c.token_center_atom[t])] for t in nag_toks]
    nag_c1_tok = int(nag_toks[nag_names.index("C1")])
    nag_c1_atom = int(c.token_center_atom[nag_c1_tok])
    tok_bonds = set(zip(c.token_bonds_src.tolist(), c.token_bonds_dst.tolist(), strict=True))
    atom_bonds = set(zip(c.atom_bonds_src.tolist(), c.atom_bonds_dst.tolist(), strict=True))
    assert (min(asn_tok, nag_c1_tok), max(asn_tok, nag_c1_tok)) in tok_bonds
    assert (min(asn_nd2, nag_c1_atom), max(asn_nd2, nag_c1_atom)) in atom_bonds

    # Contact metadata records protein A contacting ligands
    contact_pairs = set(
        zip(res_ccd.meta["contacting_pairs_a"], res_ccd.meta["contacting_pairs_b"], strict=True)
    )
    assert ("A", ben_cid) in contact_pairs or (ben_cid, "A") in contact_pairs
    assert ("A", nag_cid) in contact_pairs or (nag_cid, "A") in contact_pairs

    # Benzene ring has 12 symmetry permutations packed in sym_atom_groups / sym_group_offsets
    assert c.sym_atom_groups is not None
    assert c.sym_group_offsets is not None
    assert c.sym_group_offsets.size >= 3
    ben_atom_set = set(c.token_center_atom[ben_toks].tolist())
    found_ben_sym = False
    for g in range(0, int(c.sym_group_offsets.size), 3):
        start, n_atoms, n_perms = (
            int(c.sym_group_offsets[g]),
            int(c.sym_group_offsets[g + 1]),
            int(c.sym_group_offsets[g + 2]),
        )
        grp = c.sym_atom_groups[start : start + n_perms * n_atoms].reshape(n_perms, n_atoms)
        if set(grp[0].tolist()) == ben_atom_set:
            assert n_atoms == 6
            assert n_perms == 12
            found_ben_sym = True
    assert found_ben_sym


def test_skip_reasons_empty_parse_error_and_clash_artifact() -> None:
    conformers = ReferenceConformers.load()

    assert parse_predicted_structure_bytes(b"", "pdb", entry_id="e1") == "empty"
    assert parse_predicted_structure_bytes(b"   \n", "cif", entry_id="e2") == "empty"
    assert parse_predicted_structure_bytes(b"not-gzip", "pdb.gz", entry_id="e3") == "parse_error"
    assert parse_predicted_structure_bytes(b"not-gzip", "cif.gz", entry_id="e4") == "parse_error"
    assert (
        parse_predicted_structure_bytes(b"data_BAD\n_entry.id 'unclosed\n", "cif", entry_id="e5")
        == "parse_error"
    )

    # Identical coordinates on chains A and B -> clash_artifact
    pdb_lines: list[str] = []
    serial = 1
    for chain_id in ("A", "B"):
        for ri, code in enumerate(("ALA", "GLY", "SER", "VAL"), start=1):
            for aname, sym, xyz in _residue_atoms_from_template(
                conformers, code, (ri * 6.0, 0.0, 0.0)
            ):
                pdb_lines.append(
                    _pdb_atom_line(
                        serial, aname, code, chain_id, ri, xyz, bfactor=85.0, element=sym
                    )
                )
                serial += 1
        pdb_lines.append("TER")
    pdb_lines.append("END")
    clash_bytes = ("\n".join(pdb_lines) + "\n").encode("utf-8")
    assert (
        parse_predicted_structure_bytes(clash_bytes, "pdb", entry_id="clash", conformers=conformers)
        == "clash_artifact"
    )


def test_blank_chain_pdb_nan_pdb_and_minimal_cif() -> None:
    conformers = ReferenceConformers.load()

    # Blank PDB chain ID (common in predicted PDB dumps) gets assigned "A"
    blank_lines: list[str] = []
    nan_lines: list[str] = []
    cif_atom_lines: list[str] = []
    serial = 1
    for ri, code in enumerate(("ALA", "GLY", "SER", "VAL"), start=1):
        for aname, sym, xyz in _residue_atoms_from_template(conformers, code, (ri * 6.0, 0.0, 0.0)):
            blank_lines.append(
                _pdb_atom_line(serial, aname, code, " ", ri, xyz, bfactor=80.0, element=sym)
            )
            nan_lines.append(
                _pdb_atom_line(
                    serial,
                    aname,
                    code,
                    "A",
                    ri,
                    xyz,
                    bfactor="nan" if (ri == 1 and aname == "CA") else 80.0,
                    element=sym,
                )
            )
            cif_atom_lines.append(
                _cif_atom_line(
                    serial,
                    symbol=sym,
                    atom_id=aname,
                    comp_id=code,
                    label_asym_id="A",
                    entity_id=1,
                    label_seq_id=".",
                    xyz=xyz,
                    bfactor=80.0,
                    auth_seq_id=ri * 10,
                    auth_asym_id="A",
                )
            )
            serial += 1
    blank_lines.append("END")
    nan_lines.append("END")

    res_blank = parse_predicted_structure_bytes(
        ("\n".join(blank_lines) + "\n").encode("utf-8"),
        "pdb",
        entry_id="blank_pdb",
        conformers=conformers,
    )
    assert isinstance(res_blank, ParsedDistillEntry)
    assert res_blank.meta["chain_ids"] == ["A"]
    assert res_blank.meta["mean_plddt"] == pytest.approx(0.80, abs=1e-5)

    assert (
        parse_predicted_structure_bytes(
            ("\n".join(nan_lines) + "\n").encode("utf-8"),
            "pdb",
            entry_id="nan_pdb",
            conformers=conformers,
        )
        == "invalid_plddt"
    )

    minimal_cif = f"data_MIN\n{_CIF_ATOM_HEADER}\n" + "\n".join(cif_atom_lines) + "\n"
    res_min = parse_predicted_structure_bytes(
        minimal_cif.encode("utf-8"),
        "cif",
        entry_id="minimal_cif",
        conformers=conformers,
    )
    assert isinstance(res_min, ParsedDistillEntry)
    assert res_min.meta["chain_ids"] == ["A"]
    assert res_min.complex.num_tokens == 4
    assert bool(np.all(res_min.complex.atom_resolved))
    assert res_min.meta["mean_plddt"] == pytest.approx(0.80, abs=1e-5)


def test_parse_predicted_cif_honors_assembly_gen() -> None:
    """Predicted mmCIF with _pdbx_struct_assembly_gen expands the biological assembly."""
    conformers = ReferenceConformers.load()
    seq_lines: list[str] = []
    atom_lines: list[str] = []
    serial = 1
    for ri, code in enumerate(("ALA", "GLY", "SER", "VAL"), start=1):
        seq_lines.append(f"1 {ri} {code}")
        for aname, sym, xyz in _residue_atoms_from_template(conformers, code, (ri * 6.0, 0.0, 0.0)):
            atom_lines.append(
                _cif_atom_line(
                    serial,
                    symbol=sym,
                    atom_id=aname,
                    comp_id=code,
                    label_asym_id="A",
                    entity_id=1,
                    label_seq_id=ri,
                    xyz=xyz,
                    bfactor=85.0,
                    auth_seq_id=ri,
                    auth_asym_id="A",
                )
            )
            serial += 1

    cif_text = f"""\
data_SYM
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
_pdbx_struct_assembly.id 1
_pdbx_struct_assembly.details author_defined_assembly
_pdbx_struct_assembly_gen.assembly_id 1
_pdbx_struct_assembly_gen.oper_expression 1,2
_pdbx_struct_assembly_gen.asym_id_list A
loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.type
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
1 'identity operation' 1 0 0 0 0 1 0 0 0 0 1 0
2 'crystal symmetry operation' 1 0 0 0 0 1 0 25 0 0 1 0
{_CIF_ATOM_HEADER}
{chr(10).join(atom_lines)}
"""
    res = parse_predicted_structure_bytes(
        cif_text.encode("utf-8"),
        "cif",
        entry_id="sym_dimer",
        conformers=conformers,
    )
    assert isinstance(res, ParsedDistillEntry)
    assert res.meta["num_chains"] == 2
    assert res.complex.num_tokens == 8
    _assert_distill_roundtrip(res)
