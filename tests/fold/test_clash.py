"""Pure-PyTorch steric clash detection, element table, and complex interface pLDDT."""

from __future__ import annotations

import pytest
import torch

from oplm.fold.clash import (
    ELEMENT_SYMBOLS,
    VDW_RADII,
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
