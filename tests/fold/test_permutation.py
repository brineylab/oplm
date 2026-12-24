"""Tests for uncropped-GT homomultimer chain-permutation alignment."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import itertools
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from oplm.fold import permutation as permutation_mod
from oplm.fold.data.complex import ChainInfo, MolecularComplex
from oplm.fold.data.featurize import featurize_complex
from oplm.fold.data.vocab import UNK_RES_TYPE, MolType
from oplm.fold.diffusion import random_rotations, weighted_rigid_align
from oplm.fold.losses import diffusion_mse
from oplm.fold.permutation import (
    HomomerChainRef,
    HomomerReference,
    _rigid_transform,
    align_chain_permutations,
    build_homomer_reference,
    linear_sum_assignment,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def _apply_rigid(coords: torch.Tensor, rot: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    return coords @ rot.T + shift


def _protein_plus_two_ligands() -> MolecularComplex:
    """4-residue protein anchor (chain 0, entity 0) + two identical 3-atom ligands (entity 1)."""
    prot_coords = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 1.4, 0.0],
            [0.0, 1.6, 1.2],
            [3.8, 0.2, 0.5],
            [4.5, 1.5, 1.1],
            [5.8, 0.9, 0.4],
            [6.1, 2.2, 2.1],
        ],
        dtype=np.float32,
    )
    lig0 = np.asarray([[10.0, 2.0, 1.0], [11.4, 2.0, 1.0], [10.7, 3.2, 1.5]], dtype=np.float32)
    lig1 = np.asarray([[-8.0, -3.0, 4.0], [-6.6, -3.0, 4.0], [-7.3, -1.8, 4.5]], dtype=np.float32)
    coords = np.concatenate([prot_coords, lig0, lig1], axis=0)
    n_atoms = coords.shape[0]
    n_prot = prot_coords.shape[0]
    token_atom_start = np.asarray(
        [0, 2, 4, 6, n_prot, n_prot + 1, n_prot + 2, n_prot + 3, n_prot + 4, n_prot + 5],
        dtype=np.int32,
    )
    token_atom_count = np.asarray([2, 2, 2, 2, 1, 1, 1, 1, 1, 1], dtype=np.int32)
    return MolecularComplex(
        id="prot_2lig",
        is_distillation=False,
        token_res_type=np.asarray([2, 3, 4, 5] + [UNK_RES_TYPE] * 6, dtype=np.int8),
        token_mol_type=np.asarray(
            [MolType.PROTEIN] * 4 + [MolType.LIGAND] * 6,
            dtype=np.int8,
        ),
        token_asym_id=np.asarray([0, 0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int32),
        token_entity_id=np.asarray([0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int32),
        token_sym_id=np.asarray([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int32),
        token_residue_index=np.asarray([0, 1, 2, 3, 0, 0, 0, 0, 0, 0], dtype=np.int32),
        token_center_atom=token_atom_start.copy(),
        token_rep_atom=token_atom_start.copy(),
        token_atom_start=token_atom_start,
        token_atom_count=token_atom_count,
        token_frame_atoms=np.zeros((10, 3), dtype=np.int32),
        token_frame_valid=np.zeros(10, dtype=np.bool_),
        token_lm_pos=np.asarray([1, 2, 3, 4, -1, -1, -1, -1, -1, -1], dtype=np.int32),
        atom_coords=coords,
        atom_resolved=np.ones(n_atoms, dtype=np.bool_),
        atom_plddt=np.linspace(0.5, 1.0, n_atoms, dtype=np.float32),
        atom_element=np.asarray([6] * n_atoms, dtype=np.uint8),
        atom_charge=np.zeros(n_atoms, dtype=np.int8),
        atom_name_chars=np.asarray(
            [[ord(c) - 32 for c in f"A{i:<3d}"] for i in range(n_prot)]
            + [[ord(c) - 32 for c in name] for name in ("C1  ", "C2  ", "O1  ")] * 2,
            dtype=np.uint8,
        ),
        atom_ref_pos=np.zeros((n_atoms, 3), dtype=np.float32),
        atom_ref_space_uid=np.asarray([0] * n_prot + [1, 1, 1, 2, 2, 2], dtype=np.int32),
        token_bonds_src=np.zeros(0, dtype=np.int32),
        token_bonds_dst=np.zeros(0, dtype=np.int32),
        atom_bonds_src=np.zeros(0, dtype=np.int32),
        atom_bonds_dst=np.zeros(0, dtype=np.int32),
        chains=[
            ChainInfo("P", int(MolType.PROTEIN), "ACDE"),
            ChainInfo("L1", int(MolType.LIGAND), ""),
            ChainInfo("L2", int(MolType.LIGAND), ""),
        ],
    )


def test_linear_sum_assignment_matches_brute_force_on_rectangular_matrices() -> None:
    rng = np.random.default_rng(0)
    for m, k in [(1, 1), (2, 2), (2, 4), (4, 6), (5, 5)]:
        cost = rng.uniform(-5.0, 10.0, size=(m, k))
        rows, cols = linear_sum_assignment(cost)
        assert rows.dtype == np.int64 and cols.dtype == np.int64
        assert list(rows) == list(range(m)) and len(set(cols.tolist())) == m
        best = min(
            sum(cost[r, p[r]] for r in range(m)) for p in itertools.permutations(range(k), m)
        )
        assert cost[rows, cols].sum() == pytest.approx(best, abs=1e-9)

    rows_empty, cols_empty = linear_sum_assignment(np.empty((0, 3), dtype=np.float64))
    assert rows_empty.shape == (0,) and cols_empty.shape == (0,)
    assert rows_empty.dtype == np.int64 and cols_empty.dtype == np.int64

    inf_cost = np.asarray([[np.inf, 1.0, 2.0], [3.0, np.inf, 100.0]], dtype=np.float64)
    r_inf, c_inf = linear_sum_assignment(inf_cost)
    assert c_inf.tolist() == [1, 0]
    assert r_inf.tolist() == [0, 1]

    all_inf = np.full((2, 3), np.inf, dtype=np.float64)
    r_all, c_all = linear_sum_assignment(all_inf)
    assert r_all.tolist() == [0, 1] and len(set(c_all.tolist())) == 2


def test_linear_sum_assignment_validation_and_no_scipy() -> None:
    tree = ast.parse(inspect.getsource(permutation_mod))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.append(node.module)
    assert not any(name == "scipy" or name.startswith("scipy.") for name in imported)
    with pytest.raises(ValueError):
        linear_sum_assignment(np.zeros((3,), dtype=np.float64))
    with pytest.raises(ValueError):
        linear_sum_assignment(np.zeros((3, 2), dtype=np.float64))
    with pytest.raises(ValueError):
        linear_sum_assignment(np.asarray([[0.0, np.nan]], dtype=np.float64))
    with pytest.raises(ValueError):
        linear_sum_assignment(np.asarray([[0.0, -np.inf]], dtype=np.float64))


def test_rigid_transform_matches_weighted_rigid_align_and_degenerate_fallbacks() -> None:
    gen = torch.Generator().manual_seed(7)
    src = torch.randn(10, 3, generator=gen)
    rot_true = random_rotations(1, device=src.device, dtype=torch.float32, generator=gen)[0]
    shift = torch.tensor([3.0, -2.5, 1.2])
    dst = _apply_rigid(src, rot_true, shift)
    weights = torch.rand(10, generator=gen) + 0.1

    rot, src_mean, dst_mean = _rigid_transform(src, dst, weights)
    assert torch.linalg.det(rot).item() == pytest.approx(1.0, abs=1e-5)
    transformed = (src - src_mean) @ rot.T + dst_mean
    expected = weighted_rigid_align(src[None], dst[None], weights[None])[0]
    torch.testing.assert_close(transformed, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(transformed, dst, atol=1e-5, rtol=1e-5)

    rot_zero, s_zero, d_zero = _rigid_transform(src, dst, torch.zeros(10))
    torch.testing.assert_close(rot_zero, torch.eye(3))
    torch.testing.assert_close(s_zero, torch.zeros(3))
    torch.testing.assert_close(d_zero, torch.zeros(3))

    w_two = torch.zeros(10)
    w_two[1] = 1.0
    w_two[4] = 3.0
    rot_two, s_two, d_two = _rigid_transform(src, dst, w_two)
    torch.testing.assert_close(rot_two, torch.eye(3))
    torch.testing.assert_close(s_two, (src[1] + 3.0 * src[4]) / 4.0)
    torch.testing.assert_close(d_two, (dst[1] + 3.0 * dst[4]) / 4.0)


def test_align_chain_permutations_1jb6_homodimer_swap_under_rotation(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    dimer = parsed("1jb6")
    ex = featurize_complex(dimer, full_complex=dimer)
    ref = ex.targets.homomer_refs[0]
    assert ref is not None and len(ref.chains) == 2
    c0, c1 = ref.chains

    gen = torch.Generator().manual_seed(11)
    rot = random_rotations(1, device=torch.device("cpu"), dtype=torch.float32, generator=gen)[0]
    shift = torch.tensor([12.0, -7.0, 4.5])

    pred_swapped = ex.targets.coords.clone()
    pred_swapped[0, c0.crop_atom_indices] = _apply_rigid(c0.copy_coords[1], rot, shift)
    pred_swapped[0, c1.crop_atom_indices] = _apply_rigid(c1.copy_coords[0], rot, shift)

    out_coords, out_res, out_plddt = align_chain_permutations(
        pred_swapped,
        ex.targets.coords,
        ex.targets.resolved,
        ex.targets.plddt,
        ex.targets.homomer_refs,
    )
    torch.testing.assert_close(out_coords[0, c0.crop_atom_indices], c0.copy_coords[1])
    torch.testing.assert_close(out_coords[0, c1.crop_atom_indices], c1.copy_coords[0])
    assert torch.equal(out_res[0, c0.crop_atom_indices], c0.copy_resolved[1])
    assert torch.equal(out_res[0, c1.crop_atom_indices], c1.copy_resolved[0])
    torch.testing.assert_close(out_plddt[0, c0.crop_atom_indices], c0.copy_plddt[1])
    torch.testing.assert_close(out_plddt[0, c1.crop_atom_indices], c1.copy_plddt[0])
    assert diffusion_mse(pred_swapped, out_coords, out_res.float()).item() < 1e-8


def test_align_chain_permutations_handles_asymmetric_homomer_swap_and_resolved_mask(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    # Review Focus #1: 4hhb asymmetric crop (A[0:12], C[6:22]) where physical copy C has
    # residues 8..10 unresolved (and distinct pLDDT) while copy A has them resolved.
    hhb = parsed("4hhb")
    tok_a = hhb.chain_tokens(0)
    tok_c = hhb.chain_tokens(2)
    resolved = hhb.atom_resolved.copy()
    plddt = np.full(hhb.atom_resolved.shape, 0.9, dtype=np.float32)

    unres_atoms_c: list[int] = []
    for res_off in (8, 9, 10):
        t = int(tok_c[res_off])
        s, n = int(hhb.token_atom_start[t]), int(hhb.token_atom_count[t])
        resolved[s : s + n] = False
        unres_atoms_c.extend(range(s, s + n))
    for t in tok_a:
        s, n = int(hhb.token_atom_start[int(t)]), int(hhb.token_atom_count[int(t)])
        plddt[s : s + n] = 0.95
    for t in tok_c:
        s, n = int(hhb.token_atom_start[int(t)]), int(hhb.token_atom_count[int(t)])
        plddt[s : s + n] = 0.42
    assert len(unres_atoms_c) > 0

    hhb_mod = dataclasses.replace(hhb, atom_resolved=resolved, atom_plddt=plddt)
    crop = hhb_mod.select_tokens(np.concatenate([tok_a[:12], tok_c[6:22]]))
    ex = featurize_complex(crop, full_complex=hhb_mod)
    ref = ex.targets.homomer_refs[0]
    assert ref is not None and len(ref.chains) == 2
    c_a, c_c = ref.chains
    assert not bool(c_a.copy_resolved[1].all())
    assert bool(c_c.copy_resolved[0].all())
    assert not torch.equal(c_a.copy_resolved[0], c_a.copy_resolved[1])

    gen = torch.Generator().manual_seed(23)
    rot = random_rotations(1, device=torch.device("cpu"), dtype=torch.float32, generator=gen)[0]
    shift = torch.tensor([-5.0, 9.0, -3.5])

    pred = ex.targets.coords.clone()
    pred[0, c_a.crop_atom_indices] = _apply_rigid(c_a.copy_coords[1], rot, shift)
    pred[0, c_c.crop_atom_indices] = _apply_rigid(c_c.copy_coords[0], rot, shift)

    # First ensure the swapped orientation is actually distinguishable from the original.
    mse_unswapped = diffusion_mse(pred, ex.targets.coords, ex.targets.resolved.float()).item()
    assert mse_unswapped > 1e-3

    out_coords, out_res, out_plddt = align_chain_permutations(
        pred,
        ex.targets.coords,
        ex.targets.resolved,
        ex.targets.plddt,
        ex.targets.homomer_refs,
    )
    torch.testing.assert_close(out_coords[0, c_a.crop_atom_indices], c_a.copy_coords[1])
    torch.testing.assert_close(out_coords[0, c_c.crop_atom_indices], c_c.copy_coords[0])
    assert torch.equal(out_res[0, c_a.crop_atom_indices], c_a.copy_resolved[1])
    assert torch.equal(out_res[0, c_c.crop_atom_indices], c_c.copy_resolved[0])
    torch.testing.assert_close(out_plddt[0, c_a.crop_atom_indices], c_a.copy_plddt[1])
    torch.testing.assert_close(out_plddt[0, c_c.crop_atom_indices], c_c.copy_plddt[0])
    assert not bool(out_res[0, c_a.crop_atom_indices].all())
    assert bool(out_res[0, c_c.crop_atom_indices].all())
    assert diffusion_mse(pred, out_coords, out_res.float()).item() < 1e-8


def test_align_chain_permutations_protein_plus_two_identical_ligands() -> None:
    cx = _protein_plus_two_ligands()
    ex = featurize_complex(cx, full_complex=cx)
    ref = ex.targets.homomer_refs[0]
    assert ref is not None and len(ref.chains) == 2
    lig0, lig1 = ref.chains

    gen = torch.Generator().manual_seed(31)
    rot = random_rotations(1, device=torch.device("cpu"), dtype=torch.float32, generator=gen)[0]
    shift = torch.tensor([2.5, -4.0, 6.0])

    # Protein stays in original position; ONLY the two ligands are swapped (under rigid transform).
    pred = _apply_rigid(ex.targets.coords[0], rot, shift)[None]
    pred[0, lig0.crop_atom_indices] = _apply_rigid(lig0.copy_coords[1], rot, shift)
    pred[0, lig1.crop_atom_indices] = _apply_rigid(lig1.copy_coords[0], rot, shift)

    out_coords, out_res, out_plddt = align_chain_permutations(
        pred,
        ex.targets.coords,
        ex.targets.resolved,
        ex.targets.plddt,
        ex.targets.homomer_refs,
    )
    # Protein anchor atoms (0..7) remain untouched.
    torch.testing.assert_close(out_coords[0, :8], ex.targets.coords[0, :8])
    torch.testing.assert_close(out_coords[0, lig0.crop_atom_indices], lig0.copy_coords[1])
    torch.testing.assert_close(out_coords[0, lig1.crop_atom_indices], lig1.copy_coords[0])
    torch.testing.assert_close(out_plddt[0, lig0.crop_atom_indices], lig0.copy_plddt[1])
    torch.testing.assert_close(out_plddt[0, lig1.crop_atom_indices], lig1.copy_plddt[0])
    assert torch.equal(out_res, ex.targets.resolved)
    assert diffusion_mse(pred, out_coords, out_res.float()).item() < 1e-8


def test_align_chain_permutations_multisample_broadcasting_and_mixed_batch(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    dimer = parsed("1jb6")
    ex = featurize_complex(dimer, full_complex=dimer)
    ref = ex.targets.homomer_refs[0]
    assert ref is not None
    c0, c1 = ref.chains

    gen = torch.Generator().manual_seed(43)
    rot = random_rotations(1, device=torch.device("cpu"), dtype=torch.float32, generator=gen)[0]
    shift = torch.tensor([1.0, 2.0, -3.0])

    # Sample 0 matches original copy order; sample 1 matches swapped copy order.
    pred = ex.targets.coords.repeat(2, 1, 1)
    pred[0] = _apply_rigid(ex.targets.coords[0], rot, shift)
    pred[1, c0.crop_atom_indices] = _apply_rigid(c0.copy_coords[1], rot, shift)
    pred[1, c1.crop_atom_indices] = _apply_rigid(c1.copy_coords[0], rot, shift)

    out_coords, out_res, out_plddt = align_chain_permutations(
        pred,
        ex.targets.coords,
        ex.targets.resolved,
        ex.targets.plddt,
        ex.targets.homomer_refs,
    )
    assert out_coords.shape == pred.shape
    torch.testing.assert_close(out_coords[0, c0.crop_atom_indices], c0.copy_coords[0])
    torch.testing.assert_close(out_coords[0, c1.crop_atom_indices], c1.copy_coords[1])
    torch.testing.assert_close(out_coords[1, c0.crop_atom_indices], c0.copy_coords[1])
    torch.testing.assert_close(out_coords[1, c1.crop_atom_indices], c1.copy_coords[0])
    assert out_res.shape == (2, pred.shape[1]) and out_plddt.shape == (2, pred.shape[1])

    # Mixed batch via collate_examples: [1jb6 (homomer), 1crn (monomer)].
    from oplm.fold.data.collate import collate_examples

    ex_crn = featurize_complex(parsed("1crn"))
    batch = collate_examples([ex, ex_crn], crop_size=128)
    pred_mix = batch.targets.coords.clone()
    pred_mix[0, c0.crop_atom_indices] = _apply_rigid(c0.copy_coords[1], rot, shift)
    pred_mix[0, c1.crop_atom_indices] = _apply_rigid(c1.copy_coords[0], rot, shift)
    mix_coords, mix_res, _ = align_chain_permutations(
        pred_mix,
        batch.targets.coords,
        batch.targets.resolved,
        batch.targets.plddt,
        batch.targets.homomer_refs,
    )
    torch.testing.assert_close(mix_coords[0, c0.crop_atom_indices], c0.copy_coords[1])
    torch.testing.assert_close(mix_coords[0, c1.crop_atom_indices], c1.copy_coords[0])
    assert torch.equal(mix_coords[1], batch.targets.coords[1])
    assert torch.equal(mix_res[1], batch.targets.resolved[1])

    # Validation: homomer_refs length must equal B or N (reject proper divisors too).
    with pytest.raises(ValueError):
        align_chain_permutations(
            pred.repeat(2, 1, 1),
            ex.targets.coords.repeat(2, 1, 1),
            ex.targets.resolved.repeat(2, 1),
            ex.targets.plddt.repeat(2, 1),
            [ref, None, None],
        )
    with pytest.raises(ValueError):
        align_chain_permutations(
            pred.repeat(2, 1, 1),
            ex.targets.coords.repeat(4, 1, 1),
            ex.targets.resolved.repeat(4, 1),
            ex.targets.plddt.repeat(4, 1),
            [ref, None],
        )
    with pytest.raises(ValueError):
        align_chain_permutations(
            pred.repeat(2, 1, 1),
            ex.targets.coords.repeat(2, 1, 1),
            ex.targets.resolved.repeat(2, 1),
            ex.targets.plddt.repeat(2, 1),
            [ref],
        )


def test_align_chain_permutations_short_circuits_when_no_homomers(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    ex = featurize_complex(parsed("1crn"))
    pred = ex.targets.coords.clone().requires_grad_(True)
    for refs in (ex.targets.homomer_refs, None, []):
        coords, res, plddt = align_chain_permutations(
            pred, ex.targets.coords, ex.targets.resolved, ex.targets.plddt, refs
        )
        assert coords.dtype == torch.float32 and plddt.dtype == torch.float32
        assert not coords.requires_grad and not res.requires_grad and not plddt.requires_grad
        assert torch.equal(coords, ex.targets.coords)
        assert torch.equal(res, ex.targets.resolved)
        assert torch.equal(plddt, ex.targets.plddt)


def test_align_chain_permutations_heterotetramer_full_swap(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    hhb = parsed("4hhb")
    crop_toks = np.concatenate(
        [
            hhb.chain_tokens(0)[:10],
            hhb.chain_tokens(1)[:12],
            hhb.chain_tokens(2)[:10],
            hhb.chain_tokens(3)[:12],
        ]
    )
    crop = hhb.select_tokens(crop_toks)
    ex = featurize_complex(crop, full_complex=hhb)
    ref = ex.targets.homomer_refs[0]
    assert ref is not None and len(ref.chains) == 4
    c_a, c_b, c_c, c_d = ref.chains

    gen = torch.Generator().manual_seed(59)
    rot = random_rotations(1, device=torch.device("cpu"), dtype=torch.float32, generator=gen)[0]
    shift = torch.tensor([-8.0, 3.0, 11.0])

    # Swap both alpha (A <-> C) and beta (B <-> D) under a rigid transformation.
    pred = ex.targets.coords.clone()
    pred[0, c_a.crop_atom_indices] = _apply_rigid(c_a.copy_coords[1], rot, shift)
    pred[0, c_c.crop_atom_indices] = _apply_rigid(c_c.copy_coords[0], rot, shift)
    pred[0, c_b.crop_atom_indices] = _apply_rigid(c_b.copy_coords[1], rot, shift)
    pred[0, c_d.crop_atom_indices] = _apply_rigid(c_d.copy_coords[0], rot, shift)

    out_coords, out_res, _ = align_chain_permutations(
        pred,
        ex.targets.coords,
        ex.targets.resolved,
        ex.targets.plddt,
        ex.targets.homomer_refs,
    )
    torch.testing.assert_close(out_coords[0, c_a.crop_atom_indices], c_a.copy_coords[1])
    torch.testing.assert_close(out_coords[0, c_c.crop_atom_indices], c_c.copy_coords[0])
    torch.testing.assert_close(out_coords[0, c_b.crop_atom_indices], c_b.copy_coords[1])
    torch.testing.assert_close(out_coords[0, c_d.crop_atom_indices], c_d.copy_coords[0])
    assert diffusion_mse(pred, out_coords, out_res.float()).item() < 1e-8


def test_align_chain_permutations_unresolved_copies_and_small_anchor() -> None:
    # 2 cropped chains of a 3-copy entity where physical copy 2 is completely unresolved.
    copy_coords = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[10.0, 0.0, 0.0], [11.0, 0.0, 0.0]],
            [[100.0, 0.0, 0.0], [101.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    copy_res = torch.tensor([[True, True], [True, True], [False, False]])
    copy_plddt = torch.tensor([[0.9, 0.9], [0.8, 0.8], [0.1, 0.1]])
    c0 = HomomerChainRef(0, 0, 3, torch.tensor([0, 1]), copy_coords, copy_res, copy_plddt)
    c1 = HomomerChainRef(0, 1, 3, torch.tensor([2, 3]), copy_coords, copy_res, copy_plddt)
    ref = HomomerReference(chains=[c0, c1])

    target_coords = torch.cat([copy_coords[0], copy_coords[1]], dim=0)[None]
    target_res = torch.ones((1, 4), dtype=torch.bool)
    target_plddt = torch.cat([copy_plddt[0], copy_plddt[1]], dim=0)[None]
    # Predict swapped resolved copies (only 2 atoms per chain -> exercises <3 centroid fallback).
    pred = torch.cat([copy_coords[1], copy_coords[0]], dim=0)[None] + 5.0

    out_coords, out_res, out_plddt = align_chain_permutations(
        pred, target_coords, target_res, target_plddt, [ref]
    )
    assert bool(out_res.all())
    torch.testing.assert_close(out_coords[0, :2], copy_coords[1])
    torch.testing.assert_close(out_coords[0, 2:], copy_coords[0])
    torch.testing.assert_close(out_plddt[0, :2], copy_plddt[1])

    # All copies unresolved -> returns original target unchanged.
    all_unres = torch.zeros_like(copy_res)
    ref_unres = HomomerReference(
        chains=[
            HomomerChainRef(0, 0, 3, torch.tensor([0, 1]), copy_coords, all_unres, copy_plddt),
            HomomerChainRef(0, 1, 3, torch.tensor([2, 3]), copy_coords, all_unres, copy_plddt),
        ]
    )
    out_c, out_r, out_p = align_chain_permutations(
        pred, target_coords, target_res, target_plddt, [ref_unres]
    )
    assert torch.equal(out_c, target_coords)
    assert torch.equal(out_r, target_res)
    assert torch.equal(out_p, target_plddt)


def test_align_chain_permutations_anchor_prefers_resolved_over_fewer_copies() -> None:
    # Entity 0: 2 copies, completely unresolved. Entity 1: 3 copies, resolved (3 atoms each).
    # Anchor selection must pick entity 1 rather than skipping alignment on unresolved entity 0.
    unres_coords = torch.zeros((2, 2, 3), dtype=torch.float32)
    unres_mask = torch.zeros((2, 2), dtype=torch.bool)
    unres_plddt = torch.zeros((2, 2), dtype=torch.float32)

    tri_0 = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=torch.float32)
    tri_1 = tri_0 + torch.tensor([10.0, 0.0, 0.0])
    tri_2 = tri_0 + torch.tensor([0.0, 15.0, 0.0])
    res_coords = torch.stack([tri_0, tri_1, tri_2], dim=0)
    res_mask = torch.ones((3, 3), dtype=torch.bool)
    res_plddt = torch.tensor([[0.9, 0.9, 0.9], [0.7, 0.7, 0.7], [0.5, 0.5, 0.5]])

    e0_c0 = HomomerChainRef(0, 0, 2, torch.tensor([0, 1]), unres_coords, unres_mask, unres_plddt)
    e0_c1 = HomomerChainRef(0, 1, 2, torch.tensor([2, 3]), unres_coords, unres_mask, unres_plddt)
    e1_c0 = HomomerChainRef(1, 0, 3, torch.tensor([4, 5, 6]), res_coords, res_mask, res_plddt)
    e1_c1 = HomomerChainRef(1, 1, 3, torch.tensor([7, 8, 9]), res_coords, res_mask, res_plddt)
    ref = HomomerReference(chains=[e0_c0, e0_c1, e1_c0, e1_c1])

    target_coords = torch.cat([unres_coords[0], unres_coords[1], tri_0, tri_1], dim=0)[None]
    target_res = torch.cat([unres_mask[0], unres_mask[1], res_mask[0], res_mask[1]], dim=0)[None]
    target_plddt = torch.cat([unres_plddt[0], unres_plddt[1], res_plddt[0], res_plddt[1]], dim=0)[
        None
    ]

    gen = torch.Generator().manual_seed(71)
    rot = random_rotations(1, device=torch.device("cpu"), dtype=torch.float32, generator=gen)[0]
    shift = torch.tensor([3.0, -6.0, 2.0])
    pred = target_coords.clone()
    pred[0, 4:7] = _apply_rigid(tri_2, rot, shift)
    pred[0, 7:10] = _apply_rigid(tri_0, rot, shift)

    out_coords, out_res, out_plddt = align_chain_permutations(
        pred, target_coords, target_res, target_plddt, [ref]
    )
    torch.testing.assert_close(out_coords[0, 4:7], tri_2)
    torch.testing.assert_close(out_coords[0, 7:10], tri_0)
    torch.testing.assert_close(out_plddt[0, 4:7], res_plddt[2])
    torch.testing.assert_close(out_plddt[0, 7:10], res_plddt[0])
    assert bool(out_res[0, 4:10].all())
    assert not bool(out_res[0, :4].any())


def test_align_chain_permutations_validates_entity_copy_count() -> None:
    cx = _protein_plus_two_ligands()
    ref = build_homomer_reference(cx, cx)
    assert ref is not None
    # Corrupt num_copies to be smaller than the 2 cropped chains of entity 1.
    bad_ref = HomomerReference(chains=[dataclasses.replace(ch, num_copies=1) for ch in ref.chains])
    ex = featurize_complex(cx, full_complex=cx)
    with pytest.raises(ValueError):
        align_chain_permutations(
            ex.targets.coords,
            ex.targets.coords,
            ex.targets.resolved,
            ex.targets.plddt,
            [bad_ref],
        )


def test_align_chain_permutations_distillation_excludes_low_plddt_tail() -> None:
    # Each copy has 3 high-pLDDT core atoms (0..2), 1 low-pLDDT tail atom (3), and 1 low-pLDDT
    # atom (4) whose raw resolved flag differs between copy 0 (True) and copy 1 (False).
    copy_coords = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [
                [4.0, 0.0, 0.0],
                [6.0, 0.0, 0.0],
                [4.0, 2.0, 0.0],
                [4.0, 0.0, 100.0],
                [4.0, 0.0, 0.0],
            ],
        ],
        dtype=torch.float32,
    )
    copy_res = torch.tensor(
        [[True, True, True, True, True], [True, True, True, True, False]],
        dtype=torch.bool,
    )
    copy_plddt = torch.tensor(
        [[0.95, 0.95, 0.95, 0.2, 0.15], [0.95, 0.95, 0.95, 0.2, 0.15]],
        dtype=torch.float32,
    )
    c0 = HomomerChainRef(0, 0, 2, torch.tensor([0, 1, 2, 3, 4]), copy_coords, copy_res, copy_plddt)
    c1 = HomomerChainRef(0, 1, 2, torch.tensor([5, 6, 7, 8, 9]), copy_coords, copy_res, copy_plddt)
    ref = HomomerReference(chains=[c0, c1])

    target_coords = torch.cat([copy_coords[0], copy_coords[1]], dim=0)[None]
    target_res = torch.cat([copy_res[0], copy_res[1]], dim=0)[None]
    target_plddt = torch.cat([copy_plddt[0], copy_plddt[1]], dim=0)[None]

    # Core matches swapped assignment (c0 -> 1, c1 -> 0) within 0.2 Å; low-pLDDT tail is placed
    # so identity (c0 -> 0, c1 -> 1) has much smaller MSE when tails are included.
    pred = torch.cat(
        [
            torch.tensor(
                [
                    [4.0, 0.0, 0.0],
                    [6.0, 0.0, 0.0],
                    [4.0, 2.0, 0.0],
                    [4.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0],
                ]
            ),
            torch.tensor(
                [
                    [0.0, 0.0, 0.2],
                    [2.0, 0.0, 0.2],
                    [0.0, 2.0, 0.2],
                    [0.0, 0.0, 100.0],
                    [0.0, 0.0, 0.0],
                ]
            ),
        ],
        dim=0,
    )[None]

    # Non-distillation includes the low-pLDDT tail and therefore selects identity (0, 1).
    out_exp_c, _, _ = align_chain_permutations(
        pred,
        target_coords,
        target_res,
        target_plddt,
        [ref],
        is_distillation=torch.tensor([False]),
        min_distillation_plddt=0.7,
    )
    torch.testing.assert_close(out_exp_c[0, :5], copy_coords[0])
    torch.testing.assert_close(out_exp_c[0, 5:], copy_coords[1])

    # Distillation ignores pLDDT < 0.7 during alignment/scoring, selects swapped (1, 0), and still
    # returns copy 1's raw resolved (atom 4 False) and raw pLDDT (0.2, 0.15).
    out_c, out_r, out_p = align_chain_permutations(
        pred,
        target_coords,
        target_res,
        target_plddt,
        [ref],
        is_distillation=torch.tensor([True]),
        min_distillation_plddt=0.7,
    )
    torch.testing.assert_close(out_c[0, :5], copy_coords[1])
    torch.testing.assert_close(out_c[0, 5:], copy_coords[0])
    assert torch.equal(out_r[0, :5], copy_res[1])
    assert torch.equal(out_r[0, 5:], copy_res[0])
    torch.testing.assert_close(out_p[0, :5], copy_plddt[1])
    torch.testing.assert_close(out_p[0, 5:], copy_plddt[0])

    # Broadcast (B=1,) -> (N=2,) works for multi-sample pred.
    out_n2_c, out_n2_r, _ = align_chain_permutations(
        pred.repeat(2, 1, 1),
        target_coords,
        target_res,
        target_plddt,
        [ref],
        is_distillation=torch.tensor([True]),
        min_distillation_plddt=0.7,
    )
    torch.testing.assert_close(out_n2_c[1, :5], copy_coords[1])
    assert torch.equal(out_n2_r[1, :5], copy_res[1])

    # Unique-atom anchor path excludes low-pLDDT unique atoms from Kabsch alignment.
    u_coords = torch.tensor(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 100.0]],
        dtype=torch.float32,
    )
    u_res = torch.ones(4, dtype=torch.bool)
    u_plddt = torch.tensor([0.95, 0.95, 0.95, 0.2], dtype=torch.float32)
    lig_coords = torch.tensor(
        [[[5.0, 0.0, 0.0], [6.0, 0.0, 0.0]], [[15.0, 0.0, 0.0], [16.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    lig_res = torch.ones((2, 2), dtype=torch.bool)
    lig_plddt = torch.full((2, 2), 0.95, dtype=torch.float32)
    l0 = HomomerChainRef(1, 0, 2, torch.tensor([4, 5]), lig_coords, lig_res, lig_plddt)
    l1 = HomomerChainRef(1, 1, 2, torch.tensor([6, 7]), lig_coords, lig_res, lig_plddt)
    u_target = torch.cat([u_coords, lig_coords[0], lig_coords[1]], dim=0)[None]
    u_target_res = torch.cat([u_res, lig_res[0], lig_res[1]], dim=0)[None]
    u_target_plddt = torch.cat([u_plddt, lig_plddt[0], lig_plddt[1]], dim=0)[None]
    u_pred = u_target.clone()
    # Flip the low-pLDDT unique atom 3 so including it tilts Kabsch; swap the two ligands.
    u_pred[0, 3] = torch.tensor([0.0, 0.0, -100.0])
    u_pred[0, 4:6] = lig_coords[1]
    u_pred[0, 6:8] = lig_coords[0]
    u_out_c, _, u_out_p = align_chain_permutations(
        u_pred,
        u_target,
        u_target_res,
        u_target_plddt,
        [HomomerReference(chains=[l0, l1])],
        is_distillation=torch.tensor([True]),
        min_distillation_plddt=0.7,
    )
    torch.testing.assert_close(u_out_c[0, 4:6], lig_coords[1])
    torch.testing.assert_close(u_out_c[0, 6:8], lig_coords[0])
    torch.testing.assert_close(u_out_p[0, :4], u_plddt)

    # Validation on is_distillation shape/length.
    for bad_distill in (torch.tensor([[True]]), torch.tensor([True, False])):
        with pytest.raises(ValueError, match="is_distillation"):
            align_chain_permutations(
                pred,
                target_coords,
                target_res,
                target_plddt,
                [ref],
                is_distillation=bad_distill,
            )


def test_build_homomer_reference_rejects_duplicate_chain_id_sym_id() -> None:
    cx = _protein_plus_two_ligands()
    dup_sym = cx.token_sym_id.copy()
    dup_sym[cx.token_entity_id == 1] = 0
    dup_chains = [
        cx.chains[0],
        ChainInfo("L", int(MolType.LIGAND), ""),
        ChainInfo("L", int(MolType.LIGAND), ""),
    ]
    dup = dataclasses.replace(cx, token_sym_id=dup_sym, chains=dup_chains)
    with pytest.raises(ValueError, match="duplicate"):
        build_homomer_reference(dup, dup)
