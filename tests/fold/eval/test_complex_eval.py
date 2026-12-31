"""Complex & all-atom evaluation: streaming loader, BiSyRMSD, lDDT-PLI, DockQ, scoring, CSV."""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.complex import (
    ChainInfo,
    MolecularComplex,
    complex_to_row,
    protein_complex_from_sequences,
    rows_to_table,
)
from oplm.fold.data.vocab import UNK_RES_TYPE, MolType, encode_atom_name
from oplm.fold.diffusion import random_rotations
from oplm.fold.eval.complex_eval import (
    COMPLEX_METRICS,
    ComplexEvalSettings,
    ComplexEvalTarget,
    ComplexScore,
    bisy_rmsd,
    lddt_pli,
    load_complex_targets,
    read_complex_scores,
    score_complex_target,
    score_dockq_polymer,
    summarize_complex_scores,
    write_complex_scores,
)
from oplm.fold.modeling_fold import OplmForFolding
from tests.fold.helpers import tiny_fold_config, tiny_folder, tiny_lm

if TYPE_CHECKING:
    from pathlib import Path


def _make_protein_ligand_complex(
    entry_id: str = "cplx1",
    *,
    protein_seq: str = "ACDE",
    second_protein_seq: str | None = None,
    with_covalent_bond: bool = False,
    with_sym_groups: bool = True,
    ligand_offset: tuple[float, float, float] = (5.0, 0.0, 0.0),
) -> MolecularComplex:
    """Build a synthetic pre-tokenized protein (+ optional 2nd chain) + symmetric 4-atom ligand."""
    conformers = ReferenceConformers.load()
    chain_ids = ["A"]
    seqs = [protein_seq]
    if second_protein_seq is not None:
        chain_ids.append("B")
        seqs.append(second_protein_seq)

    # Generate well-separated protein coordinates so backbone atoms never clash.
    prot_coords_list: list[np.ndarray] = []
    for chain_idx, seq in enumerate(seqs):
        for res_idx, letter in enumerate(seq):
            code = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "G": "GLY"}[letter]
            tmpl = conformers[code]
            shift = np.array([res_idx * 4.5, chain_idx * 12.0, 0.0], dtype=np.float32)
            prot_coords_list.append(tmpl.positions.numpy().astype(np.float32) + shift)
    prot_coords = np.concatenate(prot_coords_list, axis=0)
    prot_resolved = np.ones(prot_coords.shape[0], dtype=np.bool_)
    prot = protein_complex_from_sequences(
        entry_id, chain_ids, seqs, prot_coords, prot_resolved, conformers=conformers
    )

    # Append a 4-atom symmetric square-like ligand chain (atoms L0..L3, C2 swap: (0<->1, 2<->3)).
    n_prot_atoms = prot.num_atoms
    n_prot_toks = prot.num_tokens
    lig_chain_idx = len(prot.chains)
    ox, oy, oz = ligand_offset
    lig_ref = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    lig_coords = lig_ref + np.array([ox, oy, oz], dtype=np.float32)
    lig_atom_indices = np.arange(n_prot_atoms, n_prot_atoms + 4, dtype=np.int32)
    lig_name_chars = np.asarray(
        [encode_atom_name(n) for n in ("C1", "C2", "O1", "O2")], dtype=np.uint8
    )
    lig_elements = np.asarray([6, 6, 8, 8], dtype=np.uint8)
    lig_charges = np.zeros(4, dtype=np.int8)
    lig_uid = np.full(4, n_prot_toks, dtype=np.int32)

    tok_bonds_src = np.array([0], dtype=np.int32) if with_covalent_bond else np.zeros(0, np.int32)
    tok_bonds_dst = (
        np.array([n_prot_toks], dtype=np.int32) if with_covalent_bond else np.zeros(0, np.int32)
    )
    atom_bonds_src = np.array([0], dtype=np.int32) if with_covalent_bond else np.zeros(0, np.int32)
    atom_bonds_dst = (
        np.array([n_prot_atoms], dtype=np.int32) if with_covalent_bond else np.zeros(0, np.int32)
    )

    if with_sym_groups:
        # Row 0: identity [L0, L1, L2, L3]; Row 1: 180-deg swap [L1, L0, L3, L2].
        sym_groups = np.concatenate([lig_atom_indices, lig_atom_indices[[1, 0, 3, 2]]]).astype(
            np.int32
        )
        sym_offsets = np.asarray([0, 4, 2], dtype=np.int32)
    else:
        sym_groups = None
        sym_offsets = None

    return MolecularComplex(
        id=entry_id,
        is_distillation=False,
        token_res_type=np.concatenate(
            [prot.token_res_type, np.full(4, UNK_RES_TYPE, dtype=np.int8)]
        ),
        token_mol_type=np.concatenate(
            [prot.token_mol_type, np.full(4, int(MolType.LIGAND), dtype=np.int8)]
        ),
        token_asym_id=np.concatenate(
            [prot.token_asym_id, np.full(4, lig_chain_idx, dtype=np.int32)]
        ),
        token_entity_id=np.concatenate(
            [prot.token_entity_id, np.full(4, lig_chain_idx, dtype=np.int32)]
        ),
        token_sym_id=np.concatenate([prot.token_sym_id, np.zeros(4, dtype=np.int32)]),
        token_residue_index=np.concatenate([prot.token_residue_index, np.zeros(4, dtype=np.int32)]),
        token_center_atom=np.concatenate([prot.token_center_atom, lig_atom_indices]),
        token_rep_atom=np.concatenate([prot.token_rep_atom, lig_atom_indices]),
        token_atom_start=np.concatenate([prot.token_atom_start, lig_atom_indices]),
        token_atom_count=np.concatenate([prot.token_atom_count, np.ones(4, dtype=np.int32)]),
        token_frame_atoms=np.concatenate(
            [prot.token_frame_atoms, np.zeros((4, 3), dtype=np.int32)], axis=0
        ),
        token_frame_valid=np.concatenate([prot.token_frame_valid, np.zeros(4, dtype=np.bool_)]),
        token_lm_pos=np.concatenate([prot.token_lm_pos, np.full(4, -1, dtype=np.int32)]),
        atom_coords=np.concatenate([prot.atom_coords, lig_coords], axis=0),
        atom_resolved=np.concatenate([prot.atom_resolved, np.ones(4, dtype=np.bool_)]),
        atom_plddt=np.concatenate([prot.atom_plddt, np.ones(4, dtype=np.float32)]),
        atom_element=np.concatenate([prot.atom_element, lig_elements]),
        atom_charge=np.concatenate([prot.atom_charge, lig_charges]),
        atom_name_chars=np.concatenate([prot.atom_name_chars, lig_name_chars], axis=0),
        atom_ref_pos=np.concatenate([prot.atom_ref_pos, lig_ref], axis=0),
        atom_ref_space_uid=np.concatenate([prot.atom_ref_space_uid, lig_uid]),
        token_bonds_src=tok_bonds_src,
        token_bonds_dst=tok_bonds_dst,
        atom_bonds_src=atom_bonds_src,
        atom_bonds_dst=atom_bonds_dst,
        chains=[*prot.chains, ChainInfo("L", int(MolType.LIGAND), "")],
        sym_atom_groups=sym_groups,
        sym_group_offsets=sym_offsets,
    )


def _write_complex_parquet(
    path: Path, complexes: list[MolecularComplex], *, row_group_size: int = 1
) -> None:
    table = rows_to_table([complex_to_row(c) for c in complexes])
    pq.write_table(table, path, row_group_size=row_group_size)


def test_bisy_rmsd_and_lddt_pli_respect_ligand_automorphisms() -> None:
    # 6 polymer pocket atoms forming a non-coplanar cage + 4 ligand atoms.
    pocket = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 4.0],
            [4.0, 4.0, 0.0],
            [4.0, 0.0, 4.0],
        ],
        dtype=torch.float32,
    )
    lig = torch.tensor(
        [
            [1.0, 2.0, 2.0],
            [3.0, 2.0, 2.0],
            [2.0, 1.0, 2.0],
            [2.0, 3.0, 2.0],
        ],
        dtype=torch.float32,
    )
    ref = torch.cat([pocket, lig], dim=0)
    resolved = torch.ones(ref.shape[0], dtype=torch.bool)
    pocket_mask = torch.tensor([True] * 6 + [False] * 4)
    lig_atoms = torch.tensor([6, 7, 8, 9], dtype=torch.long)

    # Swap ligand atoms (0<->1, 2<->3) and apply an arbitrary rigid SE(3) transform.
    perm_swap = torch.tensor([1, 0, 3, 2], dtype=torch.long)
    perm_id = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    pred_local = ref.clone()
    pred_local[lig_atoms] = ref[lig_atoms[perm_swap]]
    rot = random_rotations(
        1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=torch.Generator().manual_seed(7),
    )[0]
    pred = pred_local @ rot.T + torch.tensor([12.0, -7.0, 3.5])

    # Without symmetry, RMSD > 1.5 Å and lDDT-PLI < 1.0.
    assert bisy_rmsd(pred, ref, resolved, pocket_mask, lig_atoms) > 1.5
    assert lddt_pli(pred, ref, resolved, pocket_mask, lig_atoms) < 0.99

    # With automorphism permissions, RMSD ~ 0.0 and lDDT-PLI ~ 1.0.
    assert bisy_rmsd(
        pred, ref, resolved, pocket_mask, lig_atoms, sym_perms=[perm_id, perm_swap]
    ) == pytest.approx(0.0, abs=1e-4)
    assert lddt_pli(
        pred, ref, resolved, pocket_mask, lig_atoms, sym_perms=[perm_id, perm_swap]
    ) == pytest.approx(1.0, abs=1e-5)

    # Distorted ligand gives BiSyRMSD > 2.0 and lower lDDT-PLI.
    distorted = pred.clone()
    distorted[lig_atoms] = distorted[lig_atoms] + torch.tensor([5.0, 0.0, 0.0])
    assert (
        bisy_rmsd(distorted, ref, resolved, pocket_mask, lig_atoms, sym_perms=[perm_id, perm_swap])
        > 2.0
    )
    assert (
        lddt_pli(distorted, ref, resolved, pocket_mask, lig_atoms, sym_perms=[perm_id, perm_swap])
        < 0.8
    )


def test_bisy_rmsd_and_lddt_pli_return_nan_on_insufficient_atoms() -> None:
    coords = torch.zeros((4, 3), dtype=torch.float32)
    resolved = torch.ones(4, dtype=torch.bool)
    pocket_2 = torch.tensor([True, True, False, False])
    lig = torch.tensor([2, 3], dtype=torch.long)
    assert math.isnan(bisy_rmsd(coords, coords, resolved, pocket_2, lig))
    assert math.isnan(lddt_pli(coords, coords, resolved, torch.zeros(4, dtype=torch.bool), lig))
    # Too far for 6 Å cutoff -> nan.
    far = torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=torch.float32)
    assert math.isnan(
        lddt_pli(
            far,
            far,
            torch.ones(2, dtype=torch.bool),
            torch.tensor([True, False]),
            torch.tensor([1]),
        )
    )


def test_load_complex_targets_streams_without_read_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    short = _make_protein_ligand_complex("short_entry", protein_seq="AC")
    medium = _make_protein_ligand_complex("medium_entry", protein_seq="ACDE")
    long_c = _make_protein_ligand_complex("long_entry", protein_seq="ACDEACDE")
    parquet = tmp_path / "complexes.parquet"
    _write_complex_parquet(parquet, [long_c, medium, short], row_group_size=1)

    def forbid_read_table(*args: object, **kwargs: object) -> None:
        raise AssertionError("pq.read_table must not be called")

    monkeypatch.setattr(pq, "read_table", forbid_read_table)

    targets, cov = load_complex_targets(parquet, target_set="test_set", max_tokens=10, limit=1)
    assert len(targets) == 1
    assert targets[0].entry_id == "medium_entry"
    assert targets[0].target_set == "test_set"
    # Arrays must be writable standalone copies (no pinned Arrow buffers).
    assert targets[0].complex.atom_coords.flags.writeable
    assert targets[0].complex.token_res_type.flags.writeable
    assert cov.listed == 3
    assert cov.selected == 1
    assert "long_entry" in cov.skipped

    # Also accepts a directory of Parquet shards.
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    _write_complex_parquet(shard_dir / "part-0.parquet", [short])
    _write_complex_parquet(shard_dir / "part-1.parquet", [medium])
    dir_targets, dir_cov = load_complex_targets(shard_dir)
    assert [t.entry_id for t in dir_targets] == ["medium_entry", "short_entry"]
    assert dir_cov.selected == 2


def test_load_complex_targets_rejects_bad_schema_and_bounds(tmp_path: Path) -> None:
    import pyarrow as pa

    bad = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"id": ["a"], "seq": ["AC"]}), bad)
    with pytest.raises(ValueError, match="STRUCTURE_SCHEMA"):
        load_complex_targets(bad)
    with pytest.raises(ValueError, match="max_tokens"):
        load_complex_targets(bad, max_tokens=0)
    with pytest.raises(ValueError, match="limit"):
        load_complex_targets(bad, limit=0)


def test_score_dockq_polymer_handles_missing_and_mocked_dockq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pred_cif = tmp_path / "pred.cif"
    ref_cif = tmp_path / "ref.cif"
    pred_cif.write_text("# dummy\n")
    ref_cif.write_text("# dummy\n")

    # Blocked DockQ import returns None cleanly.
    monkeypatch.setitem(sys.modules, "DockQ", None)
    monkeypatch.setitem(sys.modules, "DockQ.DockQ", None)
    assert score_dockq_polymer(pred_cif, ref_cif) is None

    # Mocked DockQ returns mean DockQ across native interfaces.
    fake_dockq_mod = SimpleNamespace(
        load_PDB=lambda p: p,
        run_on_all_native_interfaces=lambda m, n: (
            {"AB": {"DockQ": 0.6}, "AC": {"DockQ": 0.8}},
            1.4,
        ),
    )
    fake_pkg = SimpleNamespace(DockQ=fake_dockq_mod)
    monkeypatch.setitem(sys.modules, "DockQ", fake_pkg)
    monkeypatch.setitem(sys.modules, "DockQ.DockQ", fake_dockq_mod)
    assert score_dockq_polymer(pred_cif, ref_cif) == pytest.approx(0.7)

    # Empty native interfaces returns None.
    empty_mod = SimpleNamespace(
        load_PDB=lambda p: p,
        run_on_all_native_interfaces=lambda m, n: ({}, 0.0),
    )
    monkeypatch.setitem(sys.modules, "DockQ.DockQ", empty_mod)
    assert score_dockq_polymer(pred_cif, ref_cif) is None


def test_score_complex_target_monomer_returns_nan_ligand_metrics(
    fixture_eval_cameo: Path,
) -> None:
    targets, _ = load_complex_targets(fixture_eval_cameo, target_set="cameo")
    row = score_complex_target(tiny_folder(), targets[0], ComplexEvalSettings(seed=0))
    assert row.status == "ok", row.error
    assert math.isnan(row.bisy_rmsd)
    assert math.isnan(row.lddt_pli)
    assert math.isnan(row.ligand_success)
    assert math.isnan(row.dockq)
    assert 0.0 <= row.ptm <= 1.0
    assert 0.0 <= row.plddt <= 1.0
    assert row.has_clash in (0.0, 1.0)


def test_score_complex_target_symmetry_clash_covalent_and_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Build a protein + symmetric 4-atom ligand complex.
    comp = _make_protein_ligand_complex(
        "sym_cplx", with_sym_groups=True, ligand_offset=(4.0, 5.0, 0.0)
    )
    target = ComplexEvalTarget(target_set="val", entry_id=comp.id, complex=comp)
    ref = torch.from_numpy(comp.atom_coords).float()
    n_atoms = comp.num_atoms
    lig_idx = torch.arange(n_atoms - 4, n_atoms)

    # Sample 0: swapped automorphism (exact geometry, zero clash) -> bisy~0, lddt~1, success=1.
    sample0 = ref.clone()
    sample0[lig_idx] = ref[lig_idx[[1, 0, 3, 2]]]
    # Sample 1: ligand placed directly on top of atom 0 (severe clash, bad pose).
    sample1 = ref.clone()
    sample1[lig_idx] = ref[0]

    class _FakeModel(torch.nn.Module):
        def __init__(self, coords_out: torch.Tensor, ptm_vals: list[float]) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                atom_pad_multiple=32, inference_num_loops=1, inference_num_steps=2
            )
            self._coords_out = coords_out
            self._ptm_vals = ptm_vals
            self.device = torch.device("cpu")

        def forward(self, f: object, **kwargs: object) -> object:
            from oplm.fold.confidence import ConfidenceOutput
            from oplm.fold.modeling_fold import FoldOutput

            A = f.num_atoms  # type: ignore[attr-defined]
            L = f.num_tokens  # type: ignore[attr-defined]
            S = self._coords_out.shape[0]
            padded = torch.zeros((S, A, 3), dtype=torch.float32)
            padded[:, :n_atoms, :] = self._coords_out
            conf = ConfidenceOutput(
                plddt_logits=torch.zeros((S, A, 10)),
                plddt_per_atom=torch.full((S, A), 0.9),
                plddt=torch.full((S, L), 0.9),
                pae_logits=None,
                pae=torch.zeros((S, L, L)),
                pde_logits=None,
                pde=torch.zeros((S, L, L)),
                resolved_logits=torch.zeros((S, A, 2)),
                ptm=torch.tensor(self._ptm_vals, dtype=torch.float32),
                iptm=torch.tensor(self._ptm_vals, dtype=torch.float32),
                pair_chains_iptm=torch.zeros((S, 2, 2)),
                complex_plddt=torch.full((S,), 0.9),
                complex_iplddt=torch.full((S,), 0.85),
                has_clash=torch.zeros(S, dtype=torch.bool),
            )
            return FoldOutput(
                distogram_logits=None,
                coords=padded,
                confidence=conf,
                s_inputs=torch.zeros((1, L, 1)),
                pair=None,
            )

    # Even if sample1 has higher raw pTM, clash penalty selects sample0!
    model = _FakeModel(torch.stack([sample0, sample1]), [0.4, 0.99]).eval()
    row = score_complex_target(model, target, ComplexEvalSettings(num_samples=2, seed=0))  # type: ignore[arg-type]
    assert row.status == "ok", row.error
    assert row.bisy_rmsd == pytest.approx(0.0, abs=1e-4)
    assert row.lddt_pli == pytest.approx(1.0, abs=1e-5)
    assert row.has_clash == 0.0
    assert row.ligand_success == 1.0
    assert row.oracle_bisy_rmsd == pytest.approx(0.0, abs=1e-4)
    assert row.oracle_ligand_success == 1.0

    # A clashing pose with perfect bisy/lddt turns ligand_success to 0.0!
    clashing_model = _FakeModel(sample0.unsqueeze(0), [0.9]).eval()
    # Move ligand atom 0 onto protein atom 0 without covalent bond? No, create a clash with a
    # second ligand atom sitting right on protein atom 0 while keeping atom_bonds empty.
    monkeypatch.setattr(
        "oplm.fold.eval.complex_eval.compute_has_clash",
        lambda coords, *args, **kwargs: torch.ones(coords.shape[0], dtype=torch.bool),
    )
    clash_row = score_complex_target(
        clashing_model,  # type: ignore[arg-type]
        target,
        ComplexEvalSettings(num_samples=1, seed=0),
    )
    assert clash_row.bisy_rmsd == pytest.approx(0.0, abs=1e-4)
    assert clash_row.lddt_pli == pytest.approx(1.0, abs=1e-5)
    assert clash_row.has_clash == 1.0
    assert clash_row.ligand_success == 0.0


def test_score_complex_target_excludes_covalent_atom_bond_from_clash() -> None:
    # Place ligand atom 0 exactly 1.4 Å from protein atom 0 (would clash without covalent bond!).
    comp_unbonded = _make_protein_ligand_complex(
        "unbonded", protein_seq="A", with_covalent_bond=False, ligand_offset=(0.0, 0.0, 0.0)
    )
    n_p = comp_unbonded.num_atoms - 4
    # Place ligand atom 0 right near atom 0 (0.8 Å overlap) and others far away.
    lig_pos = comp_unbonded.atom_coords[n_p:].copy()
    lig_pos[0] = comp_unbonded.atom_coords[0] + np.array([1.2, 0.0, 0.0], dtype=np.float32)
    lig_pos[1:] = comp_unbonded.atom_coords[0] + np.array([10.0, 0.0, 0.0], dtype=np.float32)
    lig_pos[2] += np.array([2.0, 0.0, 0.0], dtype=np.float32)
    lig_pos[3] += np.array([4.0, 0.0, 0.0], dtype=np.float32)
    comp_unbonded.atom_coords[n_p:] = lig_pos

    comp_bonded = _make_protein_ligand_complex(
        "bonded", protein_seq="A", with_covalent_bond=True, ligand_offset=(0.0, 0.0, 0.0)
    )
    comp_bonded.atom_coords[n_p:] = lig_pos

    class _IdentityModel(torch.nn.Module):
        def __init__(self, coords: np.ndarray) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                atom_pad_multiple=32, inference_num_loops=1, inference_num_steps=2
            )
            self._coords = torch.from_numpy(coords).float()
            self.device = torch.device("cpu")

        def forward(self, f: object, **kwargs: object) -> object:
            from oplm.fold.modeling_fold import FoldOutput

            A = f.num_atoms  # type: ignore[attr-defined]
            L = f.num_tokens  # type: ignore[attr-defined]
            padded = torch.zeros((1, A, 3), dtype=torch.float32)
            padded[0, : self._coords.shape[0]] = self._coords
            return FoldOutput(
                distogram_logits=None,
                coords=padded,
                confidence=None,  # also verifies confidence_enabled=False fallback!
                s_inputs=torch.zeros((1, L, 1)),
                pair=None,
            )

    r_unbonded = score_complex_target(
        _IdentityModel(comp_unbonded.atom_coords).eval(),  # type: ignore[arg-type]
        ComplexEvalTarget("t", "unbonded", comp_unbonded),
        ComplexEvalSettings(compute_dockq=False),
    )
    r_bonded = score_complex_target(
        _IdentityModel(comp_bonded.atom_coords).eval(),  # type: ignore[arg-type]
        ComplexEvalTarget("t", "bonded", comp_bonded),
        ComplexEvalSettings(compute_dockq=False),
    )
    assert r_unbonded.has_clash == 1.0
    assert r_bonded.has_clash == 0.0
    assert math.isnan(r_bonded.ptm)
    assert math.isnan(r_bonded.plddt)


def test_score_complex_target_runs_without_confidence_head() -> None:
    cfg = tiny_fold_config(
        confidence_enabled=False,
        distogram_bins=8,
        inference_num_steps=2,
        inference_num_loops=1,
        lm_hidden_size=32,
        lm_num_hidden_states=3,
    )
    model = OplmForFolding(cfg).eval()
    model.attach_lm(tiny_lm())
    comp = _make_protein_ligand_complex("no_conf", protein_seq="AC")
    row = score_complex_target(
        model, ComplexEvalTarget("val", comp.id, comp), ComplexEvalSettings(compute_dockq=False)
    )
    assert row.status == "ok", row.error
    assert math.isnan(row.ptm)
    assert math.isnan(row.iptm)
    assert math.isnan(row.plddt)
    assert math.isfinite(row.bisy_rmsd)
    assert math.isfinite(row.lddt_pli)


def test_complex_score_csv_round_trip_and_summarize(tmp_path: Path) -> None:
    rows = [
        ComplexScore(
            target_set="val",
            entry_id="a",
            status="ok",
            num_chains=2,
            num_tokens=10,
            num_samples=2,
            ptm=0.8,
            iptm=0.7,
            plddt=0.85,
            complex_iplddt=0.75,
            ranking_score=0.72,
            has_clash=0.0,
            bisy_rmsd=1.0,
            lddt_pli=0.9,
            ligand_success=1.0,
            dockq=0.5,
            dockq_success=1.0,
            dockq_clash_free_success=1.0,
            oracle_bisy_rmsd=0.5,
            oracle_lddt_pli=0.95,
            oracle_ligand_success=1.0,
            oracle_dockq=0.6,
            oracle_dockq_success=1.0,
            oracle_dockq_clash_free_success=1.0,
        ),
        ComplexScore(
            target_set="val",
            entry_id="b",
            status="ok",
            num_chains=2,
            num_tokens=12,
            num_samples=2,
            ptm=0.6,
            iptm=0.5,
            plddt=0.65,
            complex_iplddt=0.55,
            ranking_score=0.52,
            has_clash=1.0,
            bisy_rmsd=3.0,
            lddt_pli=0.5,
            ligand_success=0.0,
            dockq=math.nan,
            dockq_success=math.nan,
            dockq_clash_free_success=math.nan,
            oracle_bisy_rmsd=2.5,
            oracle_lddt_pli=0.6,
            oracle_ligand_success=0.0,
            oracle_dockq=math.nan,
            oracle_dockq_success=math.nan,
            oracle_dockq_clash_free_success=math.nan,
        ),
        ComplexScore(
            target_set="val", entry_id="c", status="failed", error="RuntimeError: boom, x"
        ),
    ]
    csv_path = tmp_path / "scores.csv"
    write_complex_scores(rows, csv_path)
    back = read_complex_scores(csv_path)
    assert len(back) == 3
    assert back[0] == rows[0]
    assert math.isnan(back[1].dockq)
    assert back[2].error == "RuntimeError: boom, x"
    assert math.isnan(back[2].bisy_rmsd)

    summary = summarize_complex_scores(rows)
    assert set(summary) == {*COMPLEX_METRICS, "targets", "failed"}
    assert summary["targets"] == 2.0
    assert summary["failed"] == 1.0
    assert summary["clash_rate"] == pytest.approx(0.5)
    assert summary["bisy_rmsd"] == pytest.approx(2.0)
    assert summary["lddt_pli"] == pytest.approx(0.7)
    assert summary["ligand_success"] == pytest.approx(0.5)
    assert summary["dockq"] == pytest.approx(0.5)
    assert summary["oracle_bisy_rmsd"] == pytest.approx(1.5)
    assert math.isnan(summarize_complex_scores([])["bisy_rmsd"])


def _append_ligand_chain(
    base: MolecularComplex,
    chain_id: str,
    entity_id: int,
    sym_id: int,
    coords: np.ndarray,
    atom_names: tuple[str, ...],
    elements: tuple[int, ...],
) -> MolecularComplex:
    n_atoms = base.num_atoms
    n_toks = base.num_tokens
    m = coords.shape[0]
    chain_idx = len(base.chains)
    lig_atom_indices = np.arange(n_atoms, n_atoms + m, dtype=np.int32)
    ref_pos = coords - coords.mean(axis=0, keepdims=True)
    name_chars = np.asarray([encode_atom_name(n) for n in atom_names], dtype=np.uint8)
    elem_arr = np.asarray(elements, dtype=np.uint8)
    return MolecularComplex(
        id=base.id,
        is_distillation=base.is_distillation,
        token_res_type=np.concatenate(
            [base.token_res_type, np.full(m, UNK_RES_TYPE, dtype=np.int8)]
        ),
        token_mol_type=np.concatenate(
            [base.token_mol_type, np.full(m, int(MolType.LIGAND), dtype=np.int8)]
        ),
        token_asym_id=np.concatenate([base.token_asym_id, np.full(m, chain_idx, dtype=np.int32)]),
        token_entity_id=np.concatenate(
            [base.token_entity_id, np.full(m, entity_id, dtype=np.int32)]
        ),
        token_sym_id=np.concatenate([base.token_sym_id, np.full(m, sym_id, dtype=np.int32)]),
        token_residue_index=np.concatenate([base.token_residue_index, np.zeros(m, dtype=np.int32)]),
        token_center_atom=np.concatenate([base.token_center_atom, lig_atom_indices]),
        token_rep_atom=np.concatenate([base.token_rep_atom, lig_atom_indices]),
        token_atom_start=np.concatenate([base.token_atom_start, lig_atom_indices]),
        token_atom_count=np.concatenate([base.token_atom_count, np.ones(m, dtype=np.int32)]),
        token_frame_atoms=np.concatenate(
            [base.token_frame_atoms, np.zeros((m, 3), dtype=np.int32)], axis=0
        ),
        token_frame_valid=np.concatenate([base.token_frame_valid, np.zeros(m, dtype=np.bool_)]),
        token_lm_pos=np.concatenate([base.token_lm_pos, np.full(m, -1, dtype=np.int32)]),
        atom_coords=np.concatenate([base.atom_coords, coords.astype(np.float32)], axis=0),
        atom_resolved=np.concatenate([base.atom_resolved, np.ones(m, dtype=np.bool_)]),
        atom_plddt=np.concatenate([base.atom_plddt, np.ones(m, dtype=np.float32)]),
        atom_element=np.concatenate([base.atom_element, elem_arr]),
        atom_charge=np.concatenate([base.atom_charge, np.zeros(m, dtype=np.int8)]),
        atom_name_chars=np.concatenate([base.atom_name_chars, name_chars], axis=0),
        atom_ref_pos=np.concatenate([base.atom_ref_pos, ref_pos.astype(np.float32)], axis=0),
        atom_ref_space_uid=np.concatenate([base.atom_ref_space_uid, np.full(m, n_toks, np.int32)]),
        token_bonds_src=base.token_bonds_src,
        token_bonds_dst=base.token_bonds_dst,
        atom_bonds_src=base.atom_bonds_src,
        atom_bonds_dst=base.atom_bonds_dst,
        chains=[*base.chains, ChainInfo(chain_id, int(MolType.LIGAND), "")],
        sym_atom_groups=base.sym_atom_groups,
        sym_group_offsets=base.sym_group_offsets,
    )


def _chain_atom_indices(comp: MolecularComplex, chain_id: str) -> np.ndarray:
    c_idx = next(i for i, ch in enumerate(comp.chains) if ch.chain_id == chain_id)
    toks = comp.chain_tokens(c_idx)
    return np.concatenate(
        [
            np.arange(
                int(comp.token_atom_start[t]),
                int(comp.token_atom_start[t] + comp.token_atom_count[t]),
            )
            for t in toks
        ]
    )


def test_score_complex_skips_monoatomic_ions_respects_scored_ligand_chains_and_aligns_homomers(
    tmp_path: Path,
) -> None:
    import pyarrow as pa

    conformers = ReferenceConformers.load()
    seq = "ACDE"
    chain_a = np.concatenate(
        [
            conformers[{"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU"}[letter]]
            .positions.numpy()
            .astype(np.float32)
            + np.array([res_idx * 4.5, 0.0, 0.0], dtype=np.float32)
            for res_idx, letter in enumerate(seq)
        ],
        axis=0,
    )
    # True C2 homodimer: chain B is chain A rotated 180 deg around z through pivot (6.75, 10, 0).
    c2 = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
    pivot = np.array([6.75, 10.0, 0.0], dtype=np.float32)
    chain_b = (chain_a - pivot) @ c2.T + pivot
    prot_coords = np.concatenate([chain_a, chain_b], axis=0)
    comp = protein_complex_from_sequences(
        "homomer_zn",
        ["A", "B"],
        [seq, seq],
        prot_coords,
        np.ones(prot_coords.shape[0], dtype=np.bool_),
        conformers=conformers,
    )
    # Two identical 4-atom target ligands L1 (near A) and L2 (C2 copy near B), entity_id=1.
    lig_local = np.array(
        [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    l1_coords = lig_local + np.array([18.0, 4.0, 0.0], dtype=np.float32)
    l2_coords = (l1_coords - pivot) @ c2.T + pivot
    comp = _append_ligand_chain(
        comp,
        "L1",
        entity_id=1,
        sym_id=0,
        coords=l1_coords,
        atom_names=("C1", "C2", "O1", "O2"),
        elements=(6, 6, 8, 8),
    )
    comp = _append_ligand_chain(
        comp,
        "L2",
        entity_id=1,
        sym_id=1,
        coords=l2_coords,
        atom_names=("C1", "C2", "O1", "O2"),
        elements=(6, 6, 8, 8),
    )
    # Coordinated Zn2+ ion Z1 at 2.05 Å from chain A's first N atom (atom 0).
    a_n_pos = comp.atom_coords[0]
    zn_pos = (a_n_pos + np.array([0.0, 0.0, 2.05], dtype=np.float32))[None, :]
    comp = _append_ligand_chain(
        comp,
        "Z1",
        entity_id=2,
        sym_id=0,
        coords=zn_pos,
        atom_names=("ZN",),
        elements=(30,),
    )
    # Bystander 4-atom glycan chain G1 well away from receptor/ligands/ion.
    comp = _append_ligand_chain(
        comp,
        "G1",
        entity_id=3,
        sym_id=0,
        coords=lig_local + np.array([0.0, -25.0, 0.0], dtype=np.float32),
        atom_names=("C1", "C2", "O1", "O2"),
        elements=(6, 6, 8, 8),
    )

    table = rows_to_table([complex_to_row(comp)]).append_column(
        "scored_ligand_chains", pa.array([["L1", "L2"]], type=pa.list_(pa.string()))
    )
    shard = tmp_path / "homomer.parquet"
    pq.write_table(table, shard, row_group_size=1)

    loaded, _ = load_complex_targets(shard, target_set="val")
    assert len(loaded) == 1
    target = loaded[0]
    assert target.scored_ligand_chains == ("L1", "L2")

    # Build prediction with A<->B and L1<->L2 swapped, a non-trivial global 3D rigid transform
    # applied to A/B/L1/L2/Z1 (keeping Z1 at 2.05 Å from the swapped receptor N), and G1 placed
    # in a conflicting rotated/displaced pose far enough away to avoid clashes.
    ref_t = torch.from_numpy(comp.atom_coords.copy()).float()
    pred = ref_t.clone()
    idx_a = _chain_atom_indices(comp, "A")
    idx_b = _chain_atom_indices(comp, "B")
    idx_l1 = _chain_atom_indices(comp, "L1")
    idx_l2 = _chain_atom_indices(comp, "L2")
    idx_g1 = _chain_atom_indices(comp, "G1")
    pred[idx_a] = ref_t[idx_b]
    pred[idx_b] = ref_t[idx_a]
    pred[idx_l1] = ref_t[idx_l2]
    pred[idx_l2] = ref_t[idx_l1]
    rot_main = random_rotations(
        1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=torch.Generator().manual_seed(11),
    )[0]
    t_main = torch.tensor([15.0, -9.0, 6.5])
    pred = pred @ rot_main.T + t_main
    rot_g1 = random_rotations(
        1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=torch.Generator().manual_seed(99),
    )[0]
    g1_center = ref_t[idx_g1].mean(dim=0)
    pred[idx_g1] = (
        (ref_t[idx_g1] - g1_center) @ rot_g1.T + g1_center + torch.tensor([20.0, 50.0, 0.0])
    ) @ rot_main.T + t_main

    class _PredModel(torch.nn.Module):
        def __init__(self, coords_out: torch.Tensor) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                atom_pad_multiple=32, inference_num_loops=1, inference_num_steps=2
            )
            self._coords_out = coords_out
            self.device = torch.device("cpu")

        def forward(self, f: object, **kwargs: object) -> object:
            from oplm.fold.modeling_fold import FoldOutput

            A = f.num_atoms  # type: ignore[attr-defined]
            L = f.num_tokens  # type: ignore[attr-defined]
            padded = torch.zeros((1, A, 3), dtype=torch.float32)
            padded[0, : self._coords_out.shape[0]] = self._coords_out
            return FoldOutput(
                distogram_logits=None,
                coords=padded,
                confidence=None,
                s_inputs=torch.zeros((1, L, 1)),
                pair=None,
            )

    row = score_complex_target(
        _PredModel(pred).eval(),  # type: ignore[arg-type]
        target,
        ComplexEvalSettings(compute_dockq=False),
    )
    assert row.status == "ok", row.error
    assert row.has_clash == 0.0
    assert row.bisy_rmsd < 1e-4
    assert row.lddt_pli == pytest.approx(1.0)
    assert row.ligand_success == 1.0

    # Empty scored_ligand_chains=() disables ligand scoring.
    empty_target = ComplexEvalTarget(
        target_set="val", entry_id=comp.id, complex=comp, scored_ligand_chains=()
    )
    empty_row = score_complex_target(
        _PredModel(pred).eval(),  # type: ignore[arg-type]
        empty_target,
        ComplexEvalSettings(compute_dockq=False),
    )
    assert empty_row.status == "ok", empty_row.error
    assert math.isnan(empty_row.bisy_rmsd)
    assert math.isnan(empty_row.ligand_success)

    # Protein + single 1-atom ZN ion with scored_ligand_chains=None skips the monoatomic ion.
    prot_only_coords = prot_coords[: prot_coords.shape[0] // 2]
    prot_only = protein_complex_from_sequences(
        "zn_only",
        ["A"],
        [seq],
        prot_only_coords,
        np.ones(prot_only_coords.shape[0], dtype=np.bool_),
        conformers=conformers,
    )
    zn_only = _append_ligand_chain(
        prot_only,
        "Z1",
        entity_id=1,
        sym_id=0,
        coords=(prot_only.atom_coords[0] + np.array([0.0, 0.0, 2.05], dtype=np.float32))[None, :],
        atom_names=("ZN",),
        elements=(30,),
    )
    zn_row = score_complex_target(
        _PredModel(torch.from_numpy(zn_only.atom_coords).float()).eval(),  # type: ignore[arg-type]
        ComplexEvalTarget("val", zn_only.id, zn_only, scored_ligand_chains=None),
        ComplexEvalSettings(compute_dockq=False),
    )
    assert zn_row.status == "ok", zn_row.error
    assert zn_row.has_clash == 0.0
    assert math.isnan(zn_row.bisy_rmsd)


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_bisy_rmsd_and_lddt_pli_reject_non_finite_scored_coords(bad_val: float) -> None:
    pocket = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 4.0],
        ],
        dtype=torch.float32,
    )
    lig = torch.tensor([[1.0, 1.0, 1.0], [2.5, 1.0, 1.0]], dtype=torch.float32)
    ref = torch.cat([pocket, lig], dim=0)
    resolved = torch.ones(ref.shape[0], dtype=torch.bool)
    pocket_mask = torch.tensor([True, True, True, True, False, False])
    lig_atoms = torch.tensor([4, 5], dtype=torch.long)

    bad_lig_pred = ref.clone()
    bad_lig_pred[4, 0] = bad_val
    with pytest.raises(ValueError, match="finite"):
        bisy_rmsd(bad_lig_pred, ref, resolved, pocket_mask, lig_atoms)
    with pytest.raises(ValueError, match="finite"):
        lddt_pli(bad_lig_pred, ref, resolved, pocket_mask, lig_atoms)

    bad_pocket_ref = ref.clone()
    bad_pocket_ref[1, 2] = bad_val
    with pytest.raises(ValueError, match="finite"):
        bisy_rmsd(ref, bad_pocket_ref, resolved, pocket_mask, lig_atoms)
    with pytest.raises(ValueError, match="finite"):
        lddt_pli(ref, bad_pocket_ref, resolved, pocket_mask, lig_atoms)

    # An unresolved atom carrying a non-finite coordinate is excluded and does not raise.
    res_drop = resolved.clone()
    res_drop[5] = False
    bad_unres = ref.clone()
    bad_unres[5, 0] = bad_val
    assert bisy_rmsd(bad_unres, bad_unres, res_drop, pocket_mask, lig_atoms) == pytest.approx(
        0.0, abs=1e-5
    )
    assert lddt_pli(bad_unres, bad_unres, res_drop, pocket_mask, lig_atoms) == pytest.approx(1.0)
