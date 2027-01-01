"""Pure-PyTorch steric clash detection, element table, and complex interface pLDDT."""

from __future__ import annotations

import pytest
import torch

from oplm.fold.clash import (
    ELEMENT_SYMBOLS,
    VDW_RADII,
    clash_loss,
    compute_complex_iplddt,
    compute_has_clash,
    element_symbol,
)

gemmi = pytest.importorskip("gemmi")


def test_element_symbols_and_vdw_radii_tables() -> None:
    assert len(ELEMENT_SYMBOLS) == 119
    assert ELEMENT_SYMBOLS[0] == "X"
    assert ELEMENT_SYMBOLS[1] == "H"
    assert ELEMENT_SYMBOLS[118] == "Og"
    assert element_symbol(0) == "X"
    assert element_symbol(-5) == "X"
    assert element_symbol(119) == "X"
    assert element_symbol(6) == "C"
    assert element_symbol(16) == "S"
    assert element_symbol(26) == "Fe"
    assert element_symbol(30) == "Zn"
    for z in (1, 6, 7, 8, 9, 15, 16, 17, 26, 30, 12, 20, 34):
        sym = element_symbol(z)
        el = gemmi.Element(sym)
        assert el.atomic_number == z
        assert el.name == sym

    assert len(VDW_RADII) == 128
    assert VDW_RADII[0] == pytest.approx(1.70)
    assert VDW_RADII[1] == pytest.approx(1.20)
    assert VDW_RADII[6] == pytest.approx(1.70)
    assert VDW_RADII[7] == pytest.approx(1.55)
    assert VDW_RADII[8] == pytest.approx(1.52)
    assert VDW_RADII[16] == pytest.approx(1.80)
    assert all(r > 0.0 for r in VDW_RADII)
    assert all(r == pytest.approx(1.70) for r in VDW_RADII[119:])


def test_interchain_cc_clash_and_explicit_bond_exclusions() -> None:
    # Two heavy carbons on different chains separated by 1.2 Å (< 1.7 + 1.7 - 1.5 = 1.9 Å).
    coords = torch.tensor([[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]])
    asym_id = torch.tensor([[0, 1]])
    atom_to_token = torch.tensor([[0, 1]])
    atom_mask = torch.tensor([[True, True]])
    ref_element = torch.tensor([[6, 6]])

    assert compute_has_clash(coords, asym_id, atom_to_token, atom_mask, ref_element).tolist() == [
        True
    ]

    # Excluded by atom_bonds in either direction.
    for src, dst in ((0, 1), (1, 0)):
        out = compute_has_clash(
            coords,
            asym_id,
            atom_to_token,
            atom_mask,
            ref_element,
            atom_bonds_src=torch.tensor([[src]]),
            atom_bonds_dst=torch.tensor([[dst]]),
            atom_bonds_mask=torch.tensor([[True]]),
        )
        assert out.tolist() == [False]

    # Masked-out atom bond must NOT exclude the clash.
    out_masked_atom = compute_has_clash(
        coords,
        asym_id,
        atom_to_token,
        atom_mask,
        ref_element,
        atom_bonds_src=torch.tensor([[0]]),
        atom_bonds_dst=torch.tensor([[1]]),
        atom_bonds_mask=torch.tensor([[False]]),
    )
    assert out_masked_atom.tolist() == [True]

    # Excluded by token_bonds in either direction.
    for src, dst in ((0, 1), (1, 0)):
        out = compute_has_clash(
            coords,
            asym_id,
            atom_to_token,
            atom_mask,
            ref_element,
            token_bonds_src=torch.tensor([[src]]),
            token_bonds_dst=torch.tensor([[dst]]),
            token_bonds_mask=torch.tensor([[True]]),
        )
        assert out.tolist() == [False]

    # Masked-out token bond must NOT exclude the clash.
    out_masked_tok = compute_has_clash(
        coords,
        asym_id,
        atom_to_token,
        atom_mask,
        ref_element,
        token_bonds_src=torch.tensor([[0]]),
        token_bonds_dst=torch.tensor([[1]]),
        token_bonds_mask=torch.tensor([[False]]),
    )
    assert out_masked_tok.tolist() == [True]


def test_disulfide_ss_uses_ss_min_dist_instead_of_vdw_overlap() -> None:
    asym_id = torch.tensor([[0, 1]])
    atom_to_token = torch.tensor([[0, 1]])
    atom_mask = torch.tensor([[True, True]])
    ref_element = torch.tensor([[16, 16]])

    near_disulfide = torch.tensor([[[0.0, 0.0, 0.0], [1.95, 0.0, 0.0]]])
    too_close_ss = torch.tensor([[[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]]])

    assert compute_has_clash(
        near_disulfide, asym_id, atom_to_token, atom_mask, ref_element
    ).tolist() == [False]
    assert compute_has_clash(
        too_close_ss, asym_id, atom_to_token, atom_mask, ref_element
    ).tolist() == [True]


def test_hydrogens_and_monomers_never_clash() -> None:
    asym_id = torch.tensor([[0, 1]])
    atom_to_token = torch.tensor([[0, 1]])
    atom_mask = torch.tensor([[True, True]])

    # Inter-chain H-C at 0.5 Å: ignored because hydrogen (elem == 1) is not a heavy atom.
    coords_h = torch.tensor([[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]])
    assert compute_has_clash(
        coords_h, asym_id, atom_to_token, atom_mask, torch.tensor([[1, 6]])
    ).tolist() == [False]

    # Same-chain overlapping carbons: monomer short-circuits to False.
    assert compute_has_clash(
        coords_h, torch.tensor([[0, 0]]), atom_to_token, atom_mask, torch.tensor([[6, 6]])
    ).tolist() == [False]


def test_tile_boundary_parity_and_multisample_broadcast() -> None:
    g = torch.Generator().manual_seed(42)
    B, S, A = 2, 3, 11
    coords = torch.randn(B * S, A, 3, generator=g) * 6.0
    # Force sample (b=0, s=1) and (b=1, s=2) to have an unbonded inter-chain clash.
    coords[1, 0] = torch.tensor([50.0, 0.0, 0.0])
    coords[1, 6] = torch.tensor([50.8, 0.0, 0.0])
    coords[5, 2] = torch.tensor([-50.0, 0.0, 0.0])
    coords[5, 9] = torch.tensor([-50.5, 0.0, 0.0])

    asym_id = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]])
    atom_to_token = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]] * B)
    atom_mask = torch.ones(B, A, dtype=torch.bool)
    atom_mask[0, 10] = False
    ref_element = torch.tensor([[6, 7, 8, 16, 1, 6, 6, 8, 16, 7, 6]] * B)
    tok_src = torch.tensor([[0], [2]])
    tok_dst = torch.tensor([[3], [4]])
    tok_mask = torch.tensor([[True], [True]])

    ref = compute_has_clash(
        coords,
        asym_id,
        atom_to_token,
        atom_mask,
        ref_element,
        token_bonds_src=tok_src,
        token_bonds_dst=tok_dst,
        token_bonds_mask=tok_mask,
        tile=1024,
    )
    tiled = compute_has_clash(
        coords,
        asym_id,
        atom_to_token,
        atom_mask,
        ref_element,
        token_bonds_src=tok_src,
        token_bonds_dst=tok_dst,
        token_bonds_mask=tok_mask,
        tile=3,
    )
    assert torch.equal(tiled, ref)
    assert ref[1].item() is True
    assert ref[5].item() is True


def test_compute_has_clash_validation() -> None:
    c = torch.zeros(1, 2, 3)
    a = torch.tensor([[0, 1]])
    m = torch.ones(1, 2, dtype=torch.bool)
    e = torch.tensor([[6, 6]])
    with pytest.raises(ValueError, match="overlap_tolerance"):
        compute_has_clash(c, a, a, m, e, overlap_tolerance=-0.1)
    with pytest.raises(ValueError, match="overlap_tolerance"):
        compute_has_clash(c, a, a, m, e, overlap_tolerance=float("nan"))
    with pytest.raises(ValueError, match="overlap_tolerance"):
        compute_has_clash(c, a, a, m, e, overlap_tolerance=float("inf"))
    with pytest.raises(ValueError, match="ss_min_dist"):
        compute_has_clash(c, a, a, m, e, ss_min_dist=0.0)
    with pytest.raises(ValueError, match="ss_min_dist"):
        compute_has_clash(c, a, a, m, e, ss_min_dist=float("nan"))
    with pytest.raises(ValueError, match="ss_min_dist"):
        compute_has_clash(c, a, a, m, e, ss_min_dist=float("inf"))
    with pytest.raises(ValueError, match="tile"):
        compute_has_clash(c, a, a, m, e, tile=0)
    with pytest.raises(ValueError, match="tile"):
        compute_has_clash(c, a, a, m, e, tile=True)
    with pytest.raises(ValueError, match="token_bonds"):
        compute_has_clash(c, a, a, m, e, token_bonds_src=torch.zeros(1, 1, dtype=torch.long))
    with pytest.raises(ValueError, match="atom_bonds"):
        compute_has_clash(c, a, a, m, e, atom_bonds_src=torch.zeros(1, 1, dtype=torch.long))

    # Empty (E == 0) bond tensors are handled cleanly.
    empty_idx = torch.zeros(1, 0, dtype=torch.long)
    empty_mask = torch.zeros(1, 0, dtype=torch.bool)
    assert compute_has_clash(
        c,
        a,
        a,
        m,
        e,
        token_bonds_src=empty_idx,
        token_bonds_dst=empty_idx,
        token_bonds_mask=empty_mask,
        atom_bonds_src=empty_idx,
        atom_bonds_dst=empty_idx,
        atom_bonds_mask=empty_mask,
    ).tolist() == [True]


def test_compute_complex_iplddt() -> None:
    # Batch 0: monomer -> 0.0 (even with NaN pLDDT on non-interface atoms).
    # Batch 1: chain 0 atoms at x=0 (pLDDT=0.2) and x=20 (pLDDT=NaN, non-interface),
    #          chain 1 atoms at x=5 (pLDDT=0.6) and x=50 (pLDDT=0.1).
    # Interface atoms (< 10 Å to another chain): x=0 (0.2) and x=5 (0.6) -> mean 0.4.
    coords = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [5.0, 0.0, 0.0], [50.0, 0.0, 0.0]],
        ]
    )
    plddt = torch.tensor([[float("nan"), 0.8, 0.8, 0.8], [0.2, float("nan"), 0.6, 0.1]])
    asym_id = torch.tensor([[0, 0, 0, 0], [0, 0, 1, 1]])
    atom_to_token = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    atom_mask = torch.ones(2, 4, dtype=torch.bool)

    got = compute_complex_iplddt(plddt, coords, asym_id, atom_to_token, atom_mask)
    assert got.dtype == torch.float32
    assert got[0].item() == 0.0
    assert got[1].item() == pytest.approx(0.4, abs=1e-6)

    # N = B * S broadcast (B=2, S=2 -> N=4).
    coords_s = coords.repeat_interleave(2, dim=0)
    plddt_s = plddt.repeat_interleave(2, dim=0)
    got_s = compute_complex_iplddt(plddt_s, coords_s, asym_id, atom_to_token, atom_mask)
    assert got_s.shape == (4,)
    assert got_s[0].item() == 0.0 and got_s[1].item() == 0.0
    assert got_s[2].item() == pytest.approx(0.4, abs=1e-6)
    assert got_s[3].item() == pytest.approx(0.4, abs=1e-6)


def test_metal_coordination_tolerance_and_severe_collapse() -> None:
    asym_id = torch.tensor([[0, 1]])
    atom_to_token = torch.tensor([[0, 1]])
    atom_mask = torch.tensor([[True, True]])

    for e_metal, e_donor, dist in (
        (30, 7, 2.05),  # Zn-N
        (20, 8, 2.28),  # Ca-O
        (19, 8, 2.65),  # K-O
        (26, 16, 2.25),  # Fe-S
        (11, 8, 2.25),  # Na-O
    ):
        coords = torch.tensor([[[0.0, 0.0, 0.0], [dist, 0.0, 0.0]]])
        assert compute_has_clash(
            coords, asym_id, atom_to_token, atom_mask, torch.tensor([[e_metal, e_donor]])
        ).tolist() == [False]
        assert compute_has_clash(
            coords, asym_id, atom_to_token, atom_mask, torch.tensor([[e_donor, e_metal]])
        ).tolist() == [False]

    collapse = torch.tensor([[[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]]])
    assert compute_has_clash(
        collapse, asym_id, atom_to_token, atom_mask, torch.tensor([[30, 7]])
    ).tolist() == [True]

    for bad in (0.0, -0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="metal_min_dist"):
            compute_has_clash(
                collapse,
                asym_id,
                atom_to_token,
                atom_mask,
                torch.tensor([[30, 7]]),
                metal_min_dist=bad,  # ty: ignore[invalid-argument-type]
            )


def test_clash_loss_exact_hinge_and_monotonic_heavy_atom_normalization() -> None:
    # Two C atoms (r=1.70) on distinct chains at 1.40 Å; default overlap_tolerance=1.2
    # gives thresh = 1.70 + 1.70 - 1.20 = 2.20 Å, N_heavy = 2 -> (2.20 - 1.40) / 2 = 0.40.
    coords_2 = torch.tensor([[[0.0, 0.0, 0.0], [1.40, 0.0, 0.0]]], requires_grad=True)
    asym_2 = torch.tensor([[0, 1]])
    a2t_2 = torch.tensor([[0, 1]])
    mask_2 = torch.tensor([[True, True]])
    elem_2 = torch.tensor([[6, 6]])

    loss_2 = clash_loss(coords_2, asym_2, a2t_2, mask_2, elem_2)
    assert loss_2.shape == (1,) and loss_2.dtype == torch.float32
    torch.testing.assert_close(loss_2, torch.tensor([0.40]), atol=1e-5, rtol=1e-5)
    loss_2.sum().backward()
    assert coords_2.grad is not None and torch.isfinite(coords_2.grad).all()
    # Repulsive gradient: atom 0 pushed in -x (positive grad), atom 1 pushed in +x (negative grad).
    assert float(coords_2.grad[0, 0, 0]) == pytest.approx(0.5, abs=1e-5)
    assert float(coords_2.grad[0, 1, 0]) == pytest.approx(-0.5, abs=1e-5)

    # Add a third C atom on chain 1 with a 0.10 Å overlap (2.10 Å from chain 0, 3.50 Å from
    # its chain-1 sibling): (0.80 + 0.10) / 3 = 0.30.
    asym_3 = torch.tensor([[0, 1, 1]])
    a2t_3 = torch.tensor([[0, 1, 2]])
    mask_3 = torch.tensor([[True, True, True]])
    elem_3 = torch.tensor([[6, 6, 6]])
    coords_3_near = torch.tensor([[[0.0, 0.0, 0.0], [1.40, 0.0, 0.0], [-2.10, 0.0, 0.0]]])
    loss_3_near = clash_loss(coords_3_near, asym_3, a2t_3, mask_3, elem_3)
    torch.testing.assert_close(loss_3_near, torch.tensor([0.30]), atol=1e-5, rtol=1e-5)

    # Moving that third atom out to 3.0 Å strictly decreases loss to 0.80 / 3 (monotonic).
    coords_3_far = torch.tensor([[[0.0, 0.0, 0.0], [1.40, 0.0, 0.0], [-3.00, 0.0, 0.0]]])
    loss_3_far = clash_loss(coords_3_far, asym_3, a2t_3, mask_3, elem_3)
    torch.testing.assert_close(loss_3_far, torch.tensor([0.80 / 3.0]), atol=1e-5, rtol=1e-5)
    assert float(loss_3_far.item()) < float(loss_3_near.item())

    # Adding a hydrogen (ref_element == 1) or masked-out (atom_mask == False) heavy atom near
    # chain 0 leaves both the numerator and N_heavy=2 unchanged (loss stays exact 0.40).
    coords_extra = torch.tensor([[[0.0, 0.0, 0.0], [1.40, 0.0, 0.0], [0.50, 0.0, 0.0]]])
    loss_with_h = clash_loss(coords_extra, asym_3, a2t_3, mask_3, torch.tensor([[6, 6, 1]]))
    torch.testing.assert_close(loss_with_h, torch.tensor([0.40]), atol=1e-5, rtol=1e-5)

    loss_with_masked_heavy = clash_loss(
        coords_extra, asym_3, a2t_3, torch.tensor([[True, True, False]]), elem_3
    )
    torch.testing.assert_close(loss_with_masked_heavy, torch.tensor([0.40]), atol=1e-5, rtol=1e-5)

    loss_with_both = clash_loss(
        torch.tensor([[[0.0, 0.0, 0.0], [1.40, 0.0, 0.0], [0.50, 0.0, 0.0], [0.40, 0.0, 0.0]]]),
        torch.tensor([[0, 1, 1, 1]]),
        torch.tensor([[0, 1, 2, 3]]),
        torch.tensor([[True, True, True, False]]),
        torch.tensor([[6, 6, 1, 6]]),
    )
    torch.testing.assert_close(loss_with_both, torch.tensor([0.40]), atol=1e-5, rtol=1e-5)


def test_clash_loss_thresholds_bonds_hydrogens_and_tile_parity() -> None:
    asym = torch.tensor([[0, 1]])
    a2t = torch.tensor([[0, 1]])
    mask = torch.tensor([[True, True]])

    # S-S (16, 16): uses ss_min_dist=1.03 rather than vdW overlap (2*1.80 - 1.2 = 2.40).
    elem_ss = torch.tensor([[16, 16]])
    torch.testing.assert_close(
        clash_loss(torch.tensor([[[0.0, 0.0, 0.0], [1.50, 0.0, 0.0]]]), asym, a2t, mask, elem_ss),
        torch.tensor([0.0]),
    )
    torch.testing.assert_close(
        clash_loss(torch.tensor([[[0.0, 0.0, 0.0], [0.80, 0.0, 0.0]]]), asym, a2t, mask, elem_ss),
        torch.tensor([(1.03 - 0.80) / 2.0]),
        atol=1e-5,
        rtol=1e-5,
    )

    # Zn-O (30, 8) and O-Zn (8, 30): uses metal_min_dist=1.30 rather than vdW overlap (1.71).
    for elem_m in (torch.tensor([[30, 8]]), torch.tensor([[8, 30]])):
        torch.testing.assert_close(
            clash_loss(
                torch.tensor([[[0.0, 0.0, 0.0], [1.95, 0.0, 0.0]]]), asym, a2t, mask, elem_m
            ),
            torch.tensor([0.0]),
        )
        torch.testing.assert_close(
            clash_loss(
                torch.tensor([[[0.0, 0.0, 0.0], [1.50, 0.0, 0.0]]]), asym, a2t, mask, elem_m
            ),
            torch.tensor([0.0]),
        )
        torch.testing.assert_close(
            clash_loss(
                torch.tensor([[[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]]]), asym, a2t, mask, elem_m
            ),
            torch.tensor([(1.30 - 1.10) / 2.0]),
            atol=1e-5,
            rtol=1e-5,
        )

    # H-C (1, 6) at 0.50 Å: hydrogen excluded -> 0.0.
    torch.testing.assert_close(
        clash_loss(
            torch.tensor([[[0.0, 0.0, 0.0], [0.50, 0.0, 0.0]]]),
            asym,
            a2t,
            mask,
            torch.tensor([[1, 6]]),
        ),
        torch.tensor([0.0]),
    )

    # Undirected atom_bonds_* and token_bonds_* exclusions (0.0 masked in, > 0 masked out).
    cc_coords = torch.tensor([[[0.0, 0.0, 0.0], [1.40, 0.0, 0.0]]])
    elem_cc = torch.tensor([[6, 6]])
    for src, dst in ((0, 1), (1, 0)):
        out_atom = clash_loss(
            cc_coords,
            asym,
            a2t,
            mask,
            elem_cc,
            atom_bonds_src=torch.tensor([[src]]),
            atom_bonds_dst=torch.tensor([[dst]]),
            atom_bonds_mask=torch.tensor([[True]]),
        )
        assert out_atom.item() == 0.0
        out_tok = clash_loss(
            cc_coords,
            asym,
            a2t,
            mask,
            elem_cc,
            token_bonds_src=torch.tensor([[src]]),
            token_bonds_dst=torch.tensor([[dst]]),
            token_bonds_mask=torch.tensor([[True]]),
        )
        assert out_tok.item() == 0.0

    out_atom_masked = clash_loss(
        cc_coords,
        asym,
        a2t,
        mask,
        elem_cc,
        atom_bonds_src=torch.tensor([[0]]),
        atom_bonds_dst=torch.tensor([[1]]),
        atom_bonds_mask=torch.tensor([[False]]),
    )
    assert float(out_atom_masked.item()) == pytest.approx(0.40, abs=1e-5)

    out_tok_masked = clash_loss(
        cc_coords,
        asym,
        a2t,
        mask,
        elem_cc,
        token_bonds_src=torch.tensor([[0]]),
        token_bonds_dst=torch.tensor([[1]]),
        token_bonds_mask=torch.tensor([[False]]),
    )
    assert float(out_tok_masked.item()) == pytest.approx(0.40, abs=1e-5)

    # Exact parity between tile=2 and tile=1024 across a multi-chain synthetic point cloud.
    g = torch.Generator().manual_seed(7)
    B, S, A = 2, 2, 15
    cloud = torch.randn(B * S, A, 3, generator=g) * 1.4
    asym_cloud = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2]])
    a2t_cloud = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 5]] * B)
    mask_cloud = torch.ones(B, A, dtype=torch.bool)
    mask_cloud[0, 14] = False
    mask_cloud[1, 3] = False
    elem_cloud = torch.tensor([[6, 7, 8, 16, 1, 6, 30, 8, 16, 7, 6, 8, 1, 6, 7]] * B)
    atom_src = torch.tensor([[0, 5], [2, 6]])
    atom_dst = torch.tensor([[5, 10], [7, 11]])
    atom_bmask = torch.tensor([[True, False], [True, True]])
    tok_src = torch.tensor([[1], [0]])
    tok_dst = torch.tensor([[4], [3]])
    tok_bmask = torch.tensor([[True], [False]])

    p_ref = cloud.clone().requires_grad_(True)
    ref = clash_loss(
        p_ref,
        asym_cloud,
        a2t_cloud,
        mask_cloud,
        elem_cloud,
        atom_bonds_src=atom_src,
        atom_bonds_dst=atom_dst,
        atom_bonds_mask=atom_bmask,
        token_bonds_src=tok_src,
        token_bonds_dst=tok_dst,
        token_bonds_mask=tok_bmask,
        tile=1024,
    )
    ref.sum().backward()

    p_tiled = cloud.clone().requires_grad_(True)
    tiled = clash_loss(
        p_tiled,
        asym_cloud,
        a2t_cloud,
        mask_cloud,
        elem_cloud,
        atom_bonds_src=atom_src,
        atom_bonds_dst=atom_dst,
        atom_bonds_mask=atom_bmask,
        token_bonds_src=tok_src,
        token_bonds_dst=tok_dst,
        token_bonds_mask=tok_bmask,
        tile=2,
    )
    tiled.sum().backward()

    assert (ref > 0.0).all()
    assert torch.equal(tiled, ref)
    assert p_ref.grad is not None and p_tiled.grad is not None
    assert torch.equal(p_tiled.grad, p_ref.grad)


def test_clash_loss_coincident_atoms_sample_mask_broadcast_and_empty_autograd() -> None:
    """Review Focus 1-4: coincident atoms, sample_mask, broadcast, empty/monomer/bf16, errors."""
    # Review Focus 1: coincident C-C atoms at [0, 0, 0] -> finite loss and finite non-NaN grad.
    coinc = torch.zeros(1, 2, 3, requires_grad=True)
    asym_1 = torch.tensor([[0, 1]])
    a2t_1 = torch.tensor([[0, 1]])
    mask_1 = torch.tensor([[True, True]])
    elem_1 = torch.tensor([[6, 6]])
    loss_coinc = clash_loss(coinc, asym_1, a2t_1, mask_1, elem_1)
    assert torch.isfinite(loss_coinc).all()
    torch.testing.assert_close(loss_coinc, torch.tensor([(2.20 - 1e-4) / 2.0]), atol=1e-4, rtol=0)
    loss_coinc.sum().backward()
    assert coinc.grad is not None and torch.isfinite(coinc.grad).all()

    # Review Focus 2: broadcast (B=2, ...) distinct chain/element layouts to (N=6, A=3, 3) coords
    # with active sample_mask rows in BOTH b=0 (rows 0, 1) and b=1 (row 4). Active rows 1 and 4
    # distinguish repeat_interleave ([b0, b0, b0, b1, b1, b1]) from repeat ([b0, b1, ...]):
    # - b=0: asym=[0, 1, 1], elem=[6, 6, 8] -> pair (0, 1) is inter-chain C-C (thresh=2.20), N=3
    # - b=1: asym=[0, 0, 1], elem=[7, 8, 8] -> pair (1, 2) is inter-chain O-O (thresh=1.84), N=3
    B, S = 2, 3
    N = B * S
    base_coords = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.40, 0.0, 0.0], [10.0, 0.0, 0.0]],  # b=0, s=0 (on):  0.80 / 3
            [[0.0, 0.0, 0.0], [1.00, 0.0, 0.0], [10.0, 0.0, 0.0]],  # b=0, s=1 (on):  1.20 / 3
            [[0.0, 0.0, 0.0], [1.00, 0.0, 0.0], [1.00, 0.0, 0.0]],  # b=0, s=2 (off): 0.0
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [1.00, 0.0, 0.0]],  # b=1, s=0 (off): 0.0
            [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.24, 0.0, 0.0]],  # b=1, s=1 (on):  0.60 / 3
            [[float("nan"), 0.0, 0.0], [float("inf"), 0.0, 0.0], [0.0, 0.0, 0.0]],  # b=1, s=2 off
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    asym_b2 = torch.tensor([[0, 1, 1], [0, 0, 1]])
    a2t_b2 = torch.tensor([[0, 1, 2], [0, 1, 2]])
    mask_b2 = torch.ones(B, 3, dtype=torch.bool)
    elem_b2 = torch.tensor([[6, 6, 8], [7, 8, 8]])
    sample_mask = torch.tensor([True, True, False, False, True, False])

    loss_sm = clash_loss(base_coords, asym_b2, a2t_b2, mask_b2, elem_b2, sample_mask=sample_mask)
    assert loss_sm.shape == (N,) and loss_sm.dtype == torch.float32
    expected_sm = torch.tensor([0.80 / 3.0, 0.40, 0.0, 0.0, 0.20, 0.0])
    torch.testing.assert_close(loss_sm, expected_sm, atol=1e-5, rtol=1e-5)
    for idx_off in (2, 3, 5):
        assert loss_sm[idx_off].item() == 0.0
    loss_sm.sum().backward()
    assert base_coords.grad is not None and torch.isfinite(base_coords.grad).all()
    for idx_on in (0, 1, 4):
        assert float(base_coords.grad[idx_on].abs().sum()) > 0.0
    for idx_off in (2, 3, 5):
        assert torch.equal(base_coords.grad[idx_off], torch.zeros_like(base_coords.grad[idx_off]))

    # Review Focus 3: all-False sample_mask, monomers, and A=0 stay attached with finite zero grad.
    p_all_false = base_coords.detach().clone().requires_grad_(True)
    loss_all_false = clash_loss(
        p_all_false,
        asym_b2,
        a2t_b2,
        mask_b2,
        elem_b2,
        sample_mask=torch.zeros(N, dtype=torch.bool),
    )
    assert loss_all_false.dtype == torch.float32 and torch.equal(loss_all_false, torch.zeros(N))
    loss_all_false.sum().backward()
    assert p_all_false.grad is not None and torch.equal(
        p_all_false.grad, torch.zeros_like(p_all_false)
    )

    p_mono = torch.tensor([[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]], requires_grad=True)
    loss_mono = clash_loss(p_mono, torch.tensor([[0, 0]]), a2t_1, mask_1, elem_1)
    assert loss_mono.dtype == torch.float32 and loss_mono.item() == 0.0
    loss_mono.sum().backward()
    assert p_mono.grad is not None and torch.equal(p_mono.grad, torch.zeros_like(p_mono))

    p_empty_a = torch.zeros(2, 0, 3, requires_grad=True)
    loss_empty_a = clash_loss(
        p_empty_a,
        asym_b2,
        torch.zeros(2, 0, dtype=torch.long),
        torch.zeros(2, 0, dtype=torch.bool),
        torch.zeros(2, 0, dtype=torch.long),
    )
    assert loss_empty_a.shape == (2,) and loss_empty_a.dtype == torch.float32
    assert torch.equal(loss_empty_a, torch.zeros(2))
    loss_empty_a.sum().backward()
    assert p_empty_a.grad is not None and p_empty_a.grad.shape == (2, 0, 3)

    # Review Focus 4: bf16 autocast returns float32 loss and finite grad.
    p_bf16 = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.40, 0.0, 0.0]]], dtype=torch.bfloat16, requires_grad=True
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss_bf16 = clash_loss(p_bf16, asym_1, a2t_1, mask_1, elem_1)
    assert loss_bf16.dtype == torch.float32
    torch.testing.assert_close(loss_bf16, torch.tensor([0.40]), atol=1e-2, rtol=1e-2)
    loss_bf16.sum().backward()
    assert p_bf16.grad is not None and torch.isfinite(p_bf16.grad).all()

    # Scalar & sample_mask validation errors.
    c_val = torch.zeros(1, 2, 3)
    for bad_tol in (-0.1, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="overlap_tolerance"):
            clash_loss(c_val, asym_1, a2t_1, mask_1, elem_1, overlap_tolerance=bad_tol)
    for bad_ss in (0.0, -0.5, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="ss_min_dist"):
            clash_loss(c_val, asym_1, a2t_1, mask_1, elem_1, ss_min_dist=bad_ss)
    for bad_metal in (0.0, -0.5, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="metal_min_dist"):
            clash_loss(c_val, asym_1, a2t_1, mask_1, elem_1, metal_min_dist=bad_metal)
    for bad_tile in (0, -1, True, False):
        with pytest.raises(ValueError, match="tile"):
            clash_loss(c_val, asym_1, a2t_1, mask_1, elem_1, tile=bad_tile)
    # compute_has_clash also rejects bool on overlap_tolerance / ss_min_dist.
    with pytest.raises(ValueError, match="overlap_tolerance"):
        compute_has_clash(c_val, asym_1, a2t_1, mask_1, elem_1, overlap_tolerance=True)
    with pytest.raises(ValueError, match="ss_min_dist"):
        compute_has_clash(c_val, asym_1, a2t_1, mask_1, elem_1, ss_min_dist=True)

    for bad_sm in (
        torch.ones(2, dtype=torch.bool),
        torch.ones(1, 1, dtype=torch.bool),
        torch.tensor(True),
    ):
        with pytest.raises(ValueError, match="sample_mask"):
            clash_loss(c_val, asym_1, a2t_1, mask_1, elem_1, sample_mask=bad_sm)
    # Base-batch (B=2) sample_mask must NOT broadcast to N=6.
    with pytest.raises(ValueError, match="sample_mask"):
        clash_loss(
            base_coords.detach(),
            asym_b2,
            a2t_b2,
            mask_b2,
            elem_b2,
            sample_mask=torch.ones(B, dtype=torch.bool),
        )
    # Bad sample_mask shape still raises even when A=0.
    with pytest.raises(ValueError, match="sample_mask"):
        clash_loss(
            p_empty_a.detach(),
            asym_b2,
            torch.zeros(2, 0, dtype=torch.long),
            torch.zeros(2, 0, dtype=torch.bool),
            torch.zeros(2, 0, dtype=torch.long),
            sample_mask=torch.ones(3, dtype=torch.bool),
        )
