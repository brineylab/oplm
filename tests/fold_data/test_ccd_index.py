"""Tests for tools.fold_data.schemas and tools.fold_data.ccd_index."""

from __future__ import annotations

import gzip
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tools.fold_data.ccd_index as ccd_index_mod
from tools.fold_data.ccd_index import (
    _match_smiles_to_ccd,
    _rdkit_coords_from_smiles,
    _rdkit_mol_from_ccd_graph,
    build_ccd_index,
    compute_fingerprint_2048,
    find_heavy_atom_automorphisms,
    load_ccd_index,
    tanimoto_from_bytes,
)
from tools.fold_data.schemas import (
    AF3_CRYSTALLIZATION_AIDS,
    ALLOWED_EXPERIMENTAL_METHODS,
    ASSEMBLY_META_SCHEMA,
    ASSIGNMENT_SCHEMA,
    CCD_INDEX_SCHEMA,
    COORD_METAL_ELEMENTS,
    COUNTERION_EXCLUDE_CCDS,
    PROVENANCE_FIELDS,
    AssemblyMeta,
)

if TYPE_CHECKING:
    from pathlib import Path


_MINI_COMPONENTS_CIF = """\
# Miniature wwPDB components.cif fixture for unit tests
data_SEP
_chem_comp.id SEP
_chem_comp.type "L-PEPTIDE LINKING"
_chem_comp.mon_nstd_parent_comp_id SER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
N   N  0 N ? ? ?  0.000  0.000  0.000
CA  C  0 N ? ? ?  1.458  0.000  0.000
C   C  0 N ? ? ?  2.009  1.420  0.000
O   O  0 N ? ? ?  1.251  2.390  0.000
OXT O  0 Y ? ? ?  3.350  1.520  0.000
CB  C  0 N ? ? ?  1.988 -0.773 -1.210
OG  O  0 N ? ? ?  1.550 -0.150 -2.410
P   P  0 N ? ? ?  2.100 -0.600 -3.850
O1P O  0 N ? ? ?  1.300 -1.800 -4.300
O2P O -1 N ? ? ?  3.550 -0.900 -3.700
O3P O -1 N ? ? ?  1.950  0.550 -4.850
HN  H  0 N ? ? ? -0.500  0.800  0.000
HA  D  0 N ? ? ?  1.800 -0.500  0.850
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
N  CA  SING N
CA C   SING N
C  O   DOUB N
C  OXT SING N
CA CB  SING N
CB OG  SING N
OG P   SING N
P  O1P DOUB N
P  O2P SING N
P  O3P SING N
N  HN  SING N
CA HA  SING N
loop_
_pdbx_chem_comp_descriptor.type
_pdbx_chem_comp_descriptor.program
_pdbx_chem_comp_descriptor.descriptor
SMILES_CANONICAL "OpenEye OEToolkits" "N[C@@H](COP(=O)([O-])[O-])C(=O)O"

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
C1 C 0 N 0.0 0.0 0.0
O1 O 0 Y 1.4 0.0 0.0
C2 C 0 N -0.5 1.4 0.0
O5 O 0 N -0.5 -0.7 1.2
H1 H 0 N 0.0 -0.9 -0.6
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 O1 SING
C1 C2 SING
C1 O5 SING
C1 H1 SING

data_BEN
_chem_comp.id BEN
_chem_comp.type NON-POLYMER
_chem_comp.mon_nstd_parent_comp_id ?
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N 11.400 20.000 -5.000 ? ? ?
C2 C 0 N 10.700 21.212 -5.000 ? ? ?
C3 C 0 N  9.300 21.212 -5.000 ? ? ?
C4 C 0 N  8.600 20.000 -5.000 ? ? ?
C5 C 0 N  9.300 18.788 -5.000 ? ? ?
C6 C 0 N 10.700 18.788 -5.000 ? ? ?
H1 H 0 N 12.480 20.000 -5.000 ? ? ?
H2 T 0 N 11.240 22.148 -5.000 ? ? ?
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
C1 C2 DOUB Y
C2 C3 SING Y
C3 C4 DOUB Y
C4 C5 SING Y
C5 C6 DOUB Y
C6 C1 SING Y
C1 H1 SING N
C2 H2 SING N

data_ZN
_chem_comp.id ZN
_chem_comp.type NON-POLYMER
_chem_comp.mon_nstd_parent_comp_id ?
_chem_comp_atom.atom_id ZN
_chem_comp_atom.type_symbol ZN
_chem_comp_atom.charge 2
_chem_comp_atom.pdbx_leaving_atom_flag N
_chem_comp_atom.pdbx_model_Cartn_x_ideal 3.5
_chem_comp_atom.pdbx_model_Cartn_y_ideal -1.2
_chem_comp_atom.pdbx_model_Cartn_z_ideal 4.8

data_BAD
_chem_comp.id BAD
_chem_comp.type NON-POLYMER
_chem_comp.mon_nstd_parent_comp_id ?
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
X1 X 0 N ? ? ? ? ? ?
X2 X 0 N ? ? ? ? ? ?
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
X1 X2 SING
"""


def _make_k10_cif_block() -> str:
    atoms = "\n".join(f"C{i} C 0 N {float(i)} 0.0 0.0" for i in range(10))
    bonds = "\n".join(f"C{i} C{j} SING" for i in range(10) for j in range(i + 1, 10))
    return (
        "data_K10\n"
        "_chem_comp.id K10\n"
        "_chem_comp.type NON-POLYMER\n"
        "_chem_comp.mon_nstd_parent_comp_id ?\n"
        "loop_\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_leaving_atom_flag\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        f"{atoms}\n"
        "loop_\n"
        "_chem_comp_bond.atom_id_1\n"
        "_chem_comp_bond.atom_id_2\n"
        "_chem_comp_bond.value_order\n"
        f"{bonds}\n"
    )


def _is_valid_automorphism(
    perm: tuple[int, ...],
    elements: list[int],
    charges: list[int],
    bonds: list[tuple[int, int, int]],
) -> bool:
    n = len(elements)
    if sorted(perm) != list(range(n)):
        return False
    for i, j in enumerate(perm):
        if elements[i] != elements[j] or charges[i] != charges[j]:
            return False
    edge_map = {(min(u, v), max(u, v)): order for u, v, order in bonds}
    mapped_map = {(min(perm[u], perm[v]), max(perm[u], perm[v])): order for u, v, order in bonds}
    return edge_map == mapped_map


def test_schemas_constants_and_assembly_meta_helpers() -> None:
    assert CCD_INDEX_SCHEMA.names == [
        "code",
        "chem_type",
        "is_saccharide",
        "parent_comp_id",
        "smiles",
        "valid",
        "atom_names",
        "atom_elements",
        "atom_charges",
        "leaving_flags",
        "bonds_src",
        "bonds_dst",
        "bonds_order",
        "ref_pos",
        "fp_bytes",
        "sym_perms",
        "sym_n_perms",
    ]
    assert ASSEMBLY_META_SCHEMA.names == [
        "id",
        "pdb_id",
        "part_file",
        "part_row",
        "release_date",
        "resolution",
        "method",
        "num_chains",
        "num_tokens",
        "num_atoms",
        "chain_ids",
        "chain_author_ids",
        "chain_mol_types",
        "chain_sequences",
        "chain_entity_keys",
        "chain_has_modres",
        "chain_resolved_frac",
        "chain_backbone_resolved_frac",
        "chain_long_range_contacts",
        "ligand_chain_ids",
        "ligand_ccds",
        "ligand_heavy_atoms",
        "ligand_is_saccharide",
        "contacting_pairs_a",
        "contacting_pairs_b",
        "contacting_pairs_n",
        "is_sabdab_entry",
        "sabdab_h_asyms",
        "sabdab_l_asyms",
        "sabdab_ag_asyms_csv",
        "cdrh3_seqs",
    ]
    assert ASSIGNMENT_SCHEMA.names == [
        "id",
        "pdb_id",
        "split",
        "cohort",
        "sampling_weight",
        "scored_ligand_chains",
        "ab_ag_keep_chains",
        "strict_unseen_both_chains",
        "unseen_antigen_40",
    ]
    assert [f.name for f in PROVENANCE_FIELDS] == [
        "source_dataset",
        "release_date",
        "resolution",
        "method",
    ]
    assert [f.type for f in PROVENANCE_FIELDS] == [
        pa.string(),
        pa.string(),
        pa.float32(),
        pa.string(),
    ]
    assert len(AF3_CRYSTALLIZATION_AIDS) == 36
    assert {"SO4", "GOL", "EDO", "PO4", "UNL", "UNX"} <= AF3_CRYSTALLIZATION_AIDS
    assert {
        "X-RAY DIFFRACTION",
        "ELECTRON MICROSCOPY",
        "NEUTRON DIFFRACTION",
        "ELECTRON CRYSTALLOGRAPHY",
    } == ALLOWED_EXPERIMENTAL_METHODS
    assert {"ZN", "MG", "MN", "FE", "CA", "CU", "CO", "NI", "K", "NA"} == COORD_METAL_ELEMENTS
    assert {"CL", "BR", "IOD"} == COUNTERION_EXCLUDE_CCDS

    meta = AssemblyMeta(
        id="1abc_1",
        pdb_id="1abc",
        part_file="part-000.parquet",
        part_row=7,
        release_date="2020-01-15",
        resolution=1.9,
        method="X-RAY DIFFRACTION",
        num_chains=3,
        num_tokens=250,
        num_atoms=1900,
        chain_ids=("A", "B", "C"),
        chain_author_ids=("H", "L", "G"),
        chain_mol_types=(0, 0, 0),
        chain_sequences=("EVQL", "DIQM", "AAAA"),
        chain_entity_keys=("k1", "k2", "k3"),
        chain_has_modres=(False, False, False),
        chain_resolved_frac=(0.95, 0.96, 0.9),
        chain_backbone_resolved_frac=(1.0, 1.0, 0.95),
        chain_long_range_contacts=(40, 35, 20),
        ligand_chain_ids=("D",),
        ligand_ccds=("ATP",),
        ligand_heavy_atoms=(31,),
        ligand_is_saccharide=(False,),
        contacting_pairs_a=("A", "A"),
        contacting_pairs_b=("B", "C"),
        contacting_pairs_n=(18, 12),
        is_sabdab_entry=True,
        sabdab_h_asyms=("A", "D"),
        sabdab_l_asyms=("B", ""),
        sabdab_ag_asyms_csv=("C,E", ""),
        cdrh3_seqs=("CARDY", "CAR"),
    )
    assert meta.sabdab_ab_pairs == [("A", "B", ("C", "E")), ("D", None, ())]
    row = meta.to_arrow_dict()
    assert list(row.keys()) == ASSEMBLY_META_SCHEMA.names
    table = pa.Table.from_pylist([row], schema=ASSEMBLY_META_SCHEMA)
    assert table.num_rows == 1


def test_automorphisms_benzene_phosphate_and_fixed_atoms() -> None:
    # Benzene (C6, aromatic bonds = 4) -> D6 (12 automorphisms)
    benz_elem = [6] * 6
    benz_chg = [0] * 6
    benz_bonds = [(i, (i + 1) % 6, 4) for i in range(6)]
    perms = find_heavy_atom_automorphisms(benz_elem, benz_chg, benz_bonds)
    assert len(perms) == 12
    assert len(set(perms)) == 12
    assert perms[0] == tuple(range(6))
    assert all(_is_valid_automorphism(p, benz_elem, benz_chg, benz_bonds) for p in perms)

    # Pinning atom 0 leaves only the reflection across 0-3 (2 automorphisms)
    fixed_perms = find_heavy_atom_automorphisms(benz_elem, benz_chg, benz_bonds, fixed_atoms=(0,))
    assert len(fixed_perms) == 2
    assert all(p[0] == 0 for p in fixed_perms)
    assert all(_is_valid_automorphism(p, benz_elem, benz_chg, benz_bonds) for p in fixed_perms)

    # PO4-like group: central P (0) + 1 double-bonded O (1) + 3 single-bonded O (2, 3, 4) -> S3 (6)
    po4_elem = [15, 8, 8, 8, 8]
    po4_chg = [0, 0, 0, -1, -1]
    # All three single-bonded oxygens share the same charge so all 6 permutations hold.
    po4_chg_sym = [0, 0, -1, -1, -1]
    po4_bonds = [(0, 1, 2), (0, 2, 1), (0, 3, 1), (0, 4, 1)]
    po4_perms = find_heavy_atom_automorphisms(po4_elem, po4_chg_sym, po4_bonds)
    assert len(po4_perms) == 6
    assert all(_is_valid_automorphism(p, po4_elem, po4_chg_sym, po4_bonds) for p in po4_perms)
    # Distinguishing charges breaks symmetry to S2 (2)
    po4_asym_perms = find_heavy_atom_automorphisms(po4_elem, po4_chg, po4_bonds)
    assert len(po4_asym_perms) == 2

    # Asymmetric chain C-N-O-S -> identity only
    chain_elem = [6, 7, 8, 16]
    chain_chg = [0, 0, 0, 0]
    chain_bonds = [(0, 1, 1), (1, 2, 1), (2, 3, 2)]
    assert find_heavy_atom_automorphisms(chain_elem, chain_chg, chain_bonds) == [(0, 1, 2, 3)]

    # Pathological K10 complete graph caps at max_perms=256
    k10_elem = [6] * 10
    k10_chg = [0] * 10
    k10_bonds = [(i, j, 1) for i in range(10) for j in range(i + 1, 10)]
    k10_perms = find_heavy_atom_automorphisms(k10_elem, k10_chg, k10_bonds, max_perms=256)
    assert len(k10_perms) == 256
    assert len(set(k10_perms)) == 256
    assert k10_perms[0] == tuple(range(10))
    assert all(_is_valid_automorphism(p, k10_elem, k10_chg, k10_bonds) for p in k10_perms)

    # Edge cases and input validation
    assert find_heavy_atom_automorphisms([], [], []) == [()]
    assert find_heavy_atom_automorphisms([30], [2], []) == [(0,)]
    with pytest.raises(ValueError, match="length"):
        find_heavy_atom_automorphisms([6, 6], [0], [])
    with pytest.raises(ValueError, match="max_perms"):
        find_heavy_atom_automorphisms([6], [0], [], max_perms=0)
    with pytest.raises(ValueError, match="max_nodes"):
        find_heavy_atom_automorphisms([6], [0], [], max_nodes=0)

    # Exhausting max_nodes on a highly symmetric graph aborts cleanly with identity only.
    k10_exhausted = find_heavy_atom_automorphisms(
        k10_elem, k10_chg, k10_bonds, max_perms=256, max_nodes=20
    )
    assert k10_exhausted == [tuple(range(10))]


def test_fingerprint_and_tanimoto_bounds() -> None:
    benz_elem = [6] * 6
    benz_chg = [0] * 6
    benz_bonds = [(i, (i + 1) % 6, 4) for i in range(6)]
    fp_benz = compute_fingerprint_2048(benz_elem, benz_chg, benz_bonds)
    fp_benz_2 = compute_fingerprint_2048(benz_elem, benz_chg, list(reversed(benz_bonds)))
    assert len(fp_benz) == 256
    assert fp_benz == fp_benz_2
    assert tanimoto_from_bytes(fp_benz, fp_benz) == 1.0

    # Permutation invariance
    perm = [3, 4, 5, 0, 1, 2]
    perm_bonds = [(perm[u], perm[v], o) for u, v, o in benz_bonds]
    assert compute_fingerprint_2048(benz_elem, benz_chg, perm_bonds) == fp_benz

    # Disjoint elements (e.g. P-O-N-S sulfate/phosphoramide-like graph)
    other_elem = [15, 8, 8, 7, 16]
    other_chg = [0, -1, 0, 0, 0]
    other_bonds = [(0, 1, 1), (0, 2, 2), (0, 3, 1), (3, 4, 1)]
    fp_other = compute_fingerprint_2048(other_elem, other_chg, other_bonds)
    assert len(fp_other) == 256
    assert tanimoto_from_bytes(fp_benz, fp_other) < 0.5

    empty_fp = compute_fingerprint_2048([], [], [])
    assert empty_fp == bytes(256)
    assert tanimoto_from_bytes(empty_fp, empty_fp) == 0.0

    with pytest.raises(ValueError, match="length"):
        tanimoto_from_bytes(b"\x00" * 16, b"\x00" * 32)


def test_build_and_load_ccd_index_from_mini_components_cif(tmp_path: Path) -> None:
    cif_gz = tmp_path / "components.cif.gz"
    cif_plain = tmp_path / "components.cif"
    content = _MINI_COMPONENTS_CIF + "\n" + _make_k10_cif_block()
    with gzip.open(cif_gz, "wt", encoding="utf-8") as fh:
        fh.write(content)
    cif_plain.write_text(content, encoding="utf-8")

    out_gz = tmp_path / "ccd_index.parquet"
    stats = build_ccd_index(cif_gz, out_gz, workers=1)
    assert stats["total"] == 6
    assert stats["valid"] == 5
    assert stats["invalid"] == 1
    assert stats["saccharides"] == 1

    table = pq.read_table(out_gz)
    assert table.schema.equals(CCD_INDEX_SCHEMA, check_metadata=False)

    entries = load_ccd_index(out_gz)
    assert set(entries.keys()) == {"SEP", "NAG", "BEN", "ZN", "BAD", "K10"}

    # Hydrogens (H, D, T) stripped across all entries
    for entry in entries.values():
        assert 1 not in entry.atom_elements
        assert len(entry.fp_bytes) == 256

    sep = entries["SEP"]
    assert sep.valid is True
    assert sep.parent_comp_id == "SER"
    assert sep.smiles == "N[C@@H](COP(=O)([O-])[O-])C(=O)O"
    assert sep.leaving_flags[sep.atom_names.index("OXT")] is True
    assert sep.leaving_flags[sep.atom_names.index("N")] is False
    assert len(sep.atom_names) == 11
    sep_pos = np.asarray(sep.ref_pos, dtype=np.float32).reshape(-1, 3)
    assert np.allclose(sep_pos.mean(axis=0), 0.0, atol=1e-5)

    nag = entries["NAG"]
    assert nag.valid is True
    assert nag.is_saccharide is True
    assert nag.leaving_flags[nag.atom_names.index("O1")] is True
    assert len(nag.atom_names) == 4

    ben = entries["BEN"]
    assert ben.valid is True
    assert ben.sym_n_perms == 12
    assert ben.sym_perms is not None
    assert len(ben.sym_perms) == 12 * 6
    assert all(order == 4 for order in ben.bonds_order)
    ben_pos = np.asarray(ben.ref_pos, dtype=np.float32).reshape(-1, 3)
    assert ben_pos.shape == (6, 3)
    assert np.allclose(ben_pos.mean(axis=0), 0.0, atol=1e-5)

    zn = entries["ZN"]
    assert zn.valid is True
    assert zn.atom_charges == (2,)
    assert zn.atom_elements == (30,)
    assert zn.ref_pos == (0.0, 0.0, 0.0)
    assert zn.sym_perms is None
    assert zn.sym_n_perms == 1

    bad = entries["BAD"]
    assert bad.valid is False
    assert bad.ref_pos == ()

    # K10 has > 256 true automorphisms, so sym_perms is omitted (None) and sym_n_perms == 1
    k10 = entries["K10"]
    assert k10.valid is True
    assert k10.sym_perms is None
    assert k10.sym_n_perms == 1

    # Multi-worker and plain CIF paths produce identical entries
    out_mp = tmp_path / "ccd_index_mp.parquet"
    stats_mp = build_ccd_index(cif_plain, out_mp, workers=2)
    assert stats_mp == stats
    assert load_ccd_index(out_mp) == entries


def test_build_ccd_index_multiprocessing_bounded_streaming(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocks = [
        f"data_M{i}\n"
        f"_chem_comp.id M{i}\n"
        "_chem_comp.type NON-POLYMER\n"
        "_chem_comp_atom.atom_id C1\n"
        "_chem_comp_atom.type_symbol C\n"
        "_chem_comp_atom.charge 0\n"
        "_chem_comp_atom.pdbx_leaving_atom_flag N\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal 0.0\n"
        "_chem_comp_atom.pdbx_model_Cartn_y_ideal 0.0\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal 0.0\n"
        for i in range(10)
    ]
    cif_path = tmp_path / "many.cif"
    cif_path.write_text("\n".join(blocks), encoding="utf-8")

    monkeypatch.setattr(ccd_index_mod, "_WORKER_BATCH_SIZE", 1)

    max_in_flight = 0
    in_flight = 0
    submitted = 0
    submitted_at_first_wait: int | None = None

    class _SpyPool(ThreadPoolExecutor):
        def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
            nonlocal in_flight, max_in_flight, submitted
            submitted += 1
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            return super().submit(fn, *args, **kwargs)

    real_wait = ccd_index_mod.wait

    def _spy_wait(fs: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal in_flight, submitted_at_first_wait
        if submitted_at_first_wait is None:
            submitted_at_first_wait = submitted
        done, not_done = real_wait(fs, *args, **kwargs)
        in_flight -= len(done)
        return done, not_done

    monkeypatch.setattr(ccd_index_mod, "ProcessPoolExecutor", _SpyPool)
    monkeypatch.setattr(ccd_index_mod, "wait", _spy_wait)

    out_path = tmp_path / "many.parquet"
    stats = build_ccd_index(cif_path, out_path, workers=2)
    assert stats["total"] == 10
    assert submitted == 10
    assert submitted_at_first_wait == 4
    assert max_in_flight <= 4
    assert set(load_ccd_index(out_path)) == {f"M{i}" for i in range(10)}


def test_fingerprint_no_blake2b_mixing_when_rdkit_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_rdkit = types.ModuleType("rdkit")
    fake_chem = types.ModuleType("rdkit.Chem")
    fake_chem.MolFromSmiles = lambda _smiles: None  # type: ignore[attr-defined]
    fake_rdkit.Chem = fake_chem  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "rdkit", fake_rdkit)
    monkeypatch.setitem(sys.modules, "rdkit.Chem", fake_chem)
    assert _rdkit_mol_from_ccd_graph([0, 6], [0, 0], [(0, 1, 1)]) is None
    monkeypatch.setattr(ccd_index_mod, "_rdkit_mol_from_ccd_graph", lambda *_a, **_kw: None)

    fp = compute_fingerprint_2048([6, 8], [0, 0], [(0, 1, 2)], smiles="INVALID")
    assert fp == bytes(256)


def test_rdkit_fingerprint_and_coords_when_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    rdkit_chem = pytest.importorskip("rdkit.Chem")

    # Benzene with aromatic bond order = 4: graph-only RDKit Morgan matches SMILES RDKit Morgan.
    benz_elem = [6] * 6
    benz_chg = [0] * 6
    benz_bonds = [(i, (i + 1) % 6, 4) for i in range(6)]
    fp_graph = compute_fingerprint_2048(benz_elem, benz_chg, benz_bonds, smiles=None)
    fp_smiles = compute_fingerprint_2048(benz_elem, benz_chg, benz_bonds, smiles="c1ccccc1")
    assert len(fp_graph) == 256
    assert fp_graph == fp_smiles
    assert any(fp_graph)

    # Graph-first ETKDGv3 coordinates preserve 1-to-1 atom order without SMILES.
    coords_graph = _rdkit_coords_from_smiles(benz_elem, benz_chg, benz_bonds, smiles=None)
    assert coords_graph is not None
    assert coords_graph.shape == (6, 3)
    assert np.isfinite(coords_graph).all()

    # Unknown/dummy elements (atomic number 0) are rejected before RDKit embedding.
    assert _rdkit_mol_from_ccd_graph([0, 6], [0, 0], [(0, 1, 1)]) is None

    # SMILES fallback preserves formal charges and falls back to bond-order-agnostic matching.
    monkeypatch.setattr(ccd_index_mod, "_rdkit_mol_from_ccd_graph", lambda *_a, **_kw: None)
    ace_elem = [6, 6, 8, 8]
    ace_chg = [0, 0, 0, -1]
    ace_bonds_delo = [(0, 1, 1), (1, 2, 4), (1, 3, 4)]
    mol = rdkit_chem.RemoveHs(rdkit_chem.MolFromSmiles("CC(=O)[O-]"))
    mapping = _match_smiles_to_ccd(mol, ace_elem, ace_chg, ace_bonds_delo)
    assert mapping is not None
    assert mol.GetAtomWithIdx(mapping[2]).GetFormalCharge() == 0
    assert mol.GetAtomWithIdx(mapping[3]).GetFormalCharge() == -1
    coords_fb = _rdkit_coords_from_smiles(ace_elem, ace_chg, ace_bonds_delo, smiles="CC(=O)[O-]")
    assert coords_fb is not None
    assert coords_fb.shape == (4, 3)
    assert np.isfinite(coords_fb).all()
