"""Training crops: single-chain helpers and multi-chain atom-budgeted ``crop_complex``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from oplm.fold.data.complex import ChainInfo, MolecularComplex
from oplm.fold.data.crop import contiguous_crop, crop_chain, crop_complex, spatial_crop
from oplm.fold.data.vocab import MolType

if TYPE_CHECKING:
    from collections.abc import Callable


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_contiguous_crop_is_a_window_or_everything() -> None:
    assert contiguous_crop(10, 16, gen(0)).tolist() == list(range(10))
    starts = set()
    for seed in range(40):
        crop = contiguous_crop(46, 16, gen(seed))
        assert crop.shape == (16,) and np.array_equal(crop, np.arange(crop[0], crop[0] + 16))
        starts.add(int(crop[0]))
    assert len(starts) > 5 and min(starts) >= 0 and max(starts) <= 30


def test_spatial_crop_takes_the_nearest_tokens_to_a_resolved_center(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    c = parsed("1crn")
    tokens = c.chain_tokens(0)
    centers = c.atom_coords[c.token_center_atom[tokens]]
    valid = c.atom_resolved[c.token_center_atom[tokens]]
    crop = spatial_crop(centers, valid, 16, gen(3))
    assert crop.shape == (16,) and np.all(np.diff(crop) > 0)
    # Replay the draw to learn the center, then check the 16 nearest by CA distance.
    g = gen(3)
    pick = np.flatnonzero(valid)[int(torch.randint(0, int(valid.sum()), (1,), generator=g))]
    dist = np.linalg.norm(centers - centers[pick], axis=1)
    nearest = np.sort(np.lexsort((np.arange(len(dist)), dist))[:16])
    assert np.array_equal(crop, nearest) and pick in crop
    assert np.array_equal(crop, spatial_crop(centers, valid, 16, gen(3)))  # deterministic
    assert spatial_crop(centers, valid, 100, gen(0)).tolist() == list(range(46))


def test_spatial_crop_never_centers_on_unresolved_tokens(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    """2ds7: tokens 0-10 have no atoms; the center is always drawn from the 40 resolved tokens."""
    c = parsed("2ds7")
    tokens = c.chain_tokens(0)
    centers = c.atom_coords[c.token_center_atom[tokens]]
    valid = c.atom_resolved[c.token_center_atom[tokens]]
    assert valid.sum() == 40
    resolved = np.flatnonzero(valid)
    for seed in range(50):
        crop = spatial_crop(centers, valid, 8, gen(seed))
        pick = resolved[int(torch.randint(0, resolved.size, (1,), generator=gen(seed)))]
        dist = np.where(valid, np.linalg.norm(centers - centers[pick], axis=1), np.inf)
        nearest = np.sort(np.lexsort((np.arange(len(dist)), dist))[:8])
        assert pick in crop and np.array_equal(crop, nearest)


def test_spatial_crop_fills_with_unresolved_tokens_by_index(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    """Fewer resolved tokens than the crop: every resolved token, then unresolved by index."""
    c = parsed("2ds7")
    tokens = c.chain_tokens(0)
    centers = c.atom_coords[c.token_center_atom[tokens]]
    valid = c.atom_resolved[c.token_center_atom[tokens]]
    crop = spatial_crop(centers, valid, 48, gen(1))
    assert crop.shape == (48,)
    assert set(np.flatnonzero(valid)) <= set(crop.tolist())
    assert sorted(set(crop.tolist()) - set(np.flatnonzero(valid).tolist())) == list(range(8))


def test_spatial_crop_with_no_resolved_center_falls_back_to_contiguous() -> None:
    centers = np.zeros((20, 3), dtype=np.float32)
    valid = np.zeros(20, dtype=bool)
    crop = spatial_crop(centers, valid, 8, gen(0))
    assert np.array_equal(crop, contiguous_crop(20, 8, gen(0)))


@pytest.mark.parametrize("contiguous_prob", [0.0, 1.0])
def test_crop_chain_returns_a_one_chain_complex(
    parsed: Callable[[str], MolecularComplex], contiguous_prob: float
) -> None:
    c = parsed("4hhb")
    sub = crop_chain(c, 2, 16, contiguous_prob=contiguous_prob, generator=gen(5))
    assert sub.num_tokens == 16 and len(sub.chains) == 1 and sub.chains[0].chain_id == "C"
    assert sub.token_asym_id.tolist() == [0] * 16
    assert sub.token_entity_id.tolist() == [0] * 16 and sub.token_sym_id.tolist() == [1] * 16
    assert (
        sub.chains[0].protein_sequence == c.chains[2].protein_sequence
    )  # the full chain sequence survives
    residues = sub.token_residue_index
    if contiguous_prob == 1.0:
        assert np.array_equal(residues, np.arange(residues[0], residues[0] + 16))
    again = crop_chain(c, 2, 16, contiguous_prob=contiguous_prob, generator=gen(5))
    assert np.array_equal(again.token_residue_index, residues)
    other = crop_chain(c, 2, 16, contiguous_prob=contiguous_prob, generator=gen(6))
    assert not np.array_equal(other.token_residue_index, residues)


def test_crop_chain_short_chain_is_whole(parsed: Callable[[str], MolecularComplex]) -> None:
    c = parsed("1l2y")
    sub = crop_chain(c, 0, 384, contiguous_prob=0.5, generator=gen(0))
    assert sub.num_tokens == 20 and sub.num_atoms == c.num_atoms


def test_crop_size_must_be_positive() -> None:
    with pytest.raises(ValueError, match="crop_size"):
        contiguous_crop(10, 0, gen(0))
    with pytest.raises(ValueError, match="crop_size"):
        spatial_crop(np.zeros((10, 3), dtype=np.float32), np.ones(10, dtype=bool), -1, gen(0))


def _make_rna_ligand_complex(
    *,
    n_rna: int = 15,
    rna_atoms_per_tok: int = 23,
    n_lig: int = 12,
    lig_atoms_per_tok: int = 1,
) -> MolecularComplex:
    """Build a 15-residue RNA chain (23 atoms/tok) next to a 12-token ligand (shared uid)."""
    n_tok = n_rna + n_lig
    counts = np.array([rna_atoms_per_tok] * n_rna + [lig_atoms_per_tok] * n_lig, dtype=np.int32)
    starts = np.cumsum(counts, dtype=np.int32) - counts
    n_atoms = int(counts.sum())
    asym = np.array([0] * n_rna + [1] * n_lig, dtype=np.int32)
    mol_type = np.array([int(MolType.RNA)] * n_rna + [int(MolType.LIGAND)] * n_lig, dtype=np.int8)
    res_type = np.array([23] * n_rna + [22] * n_lig, dtype=np.int8)
    res_idx = np.array(list(range(n_rna)) + [0] * n_lig, dtype=np.int32)
    coords = np.zeros((n_atoms, 3), dtype=np.float32)
    ref_uid = np.zeros(n_atoms, dtype=np.int32)
    for i in range(n_rna):
        s, c = int(starts[i]), int(counts[i])
        coords[s : s + c] = np.array([float(i) * 3.0, 0.0, 0.0], dtype=np.float32)
        ref_uid[s : s + c] = i
    lig_uid = n_rna
    for j in range(n_lig):
        tok = n_rna + j
        s, c = int(starts[tok]), int(counts[tok])
        coords[s : s + c] = np.array(
            [float(n_rna // 2) * 3.0 + j * 0.4, 4.0, 0.0], dtype=np.float32
        )
        ref_uid[s : s + c] = lig_uid
    empty_i32 = np.zeros(0, dtype=np.int32)
    return MolecularComplex(
        id="rna_lig",
        is_distillation=False,
        token_res_type=res_type,
        token_mol_type=mol_type,
        token_asym_id=asym,
        token_entity_id=asym.copy(),
        token_sym_id=np.zeros(n_tok, dtype=np.int32),
        token_residue_index=res_idx,
        token_center_atom=starts.copy(),
        token_rep_atom=starts.copy(),
        token_atom_start=starts,
        token_atom_count=counts,
        token_frame_atoms=np.zeros((n_tok, 3), dtype=np.int32),
        token_frame_valid=np.zeros(n_tok, dtype=np.bool_),
        token_lm_pos=np.full(n_tok, -1, dtype=np.int32),
        atom_coords=coords,
        atom_resolved=np.ones(n_atoms, dtype=np.bool_),
        atom_plddt=np.ones(n_atoms, dtype=np.float32),
        atom_element=np.full(n_atoms, 6, dtype=np.uint8),
        atom_charge=np.zeros(n_atoms, dtype=np.int8),
        atom_name_chars=np.zeros((n_atoms, 4), dtype=np.uint8),
        atom_ref_pos=np.zeros((n_atoms, 3), dtype=np.float32),
        atom_ref_space_uid=ref_uid,
        token_bonds_src=empty_i32,
        token_bonds_dst=empty_i32,
        atom_bonds_src=empty_i32,
        atom_bonds_dst=empty_i32,
        chains=[
            ChainInfo("A", int(MolType.RNA), ""),
            ChainInfo("B", int(MolType.LIGAND), ""),
        ],
    )


def _make_modified_residue_complex() -> MolecularComplex:
    """Polymer chain with 10 standard residues (5 atoms each) + 1 6-token modified residue."""
    n_pre, n_mod, n_post = 5, 6, 5
    n_tok = n_pre + n_mod + n_post
    counts = np.array([5] * n_pre + [1] * n_mod + [5] * n_post, dtype=np.int32)
    starts = np.cumsum(counts, dtype=np.int32) - counts
    n_atoms = int(counts.sum())
    res_idx = np.array(
        list(range(n_pre)) + [n_pre] * n_mod + list(range(n_pre + 1, n_pre + 1 + n_post)),
        dtype=np.int32,
    )
    coords = np.zeros((n_atoms, 3), dtype=np.float32)
    ref_uid = np.zeros(n_atoms, dtype=np.int32)
    for i in range(n_tok):
        s, c = int(starts[i]), int(counts[i])
        coords[s : s + c] = np.array([float(i) * 2.0, 0.0, 0.0], dtype=np.float32)
        ref_uid[s : s + c] = int(res_idx[i])
    empty_i32 = np.zeros(0, dtype=np.int32)
    return MolecularComplex(
        id="mod_res",
        is_distillation=False,
        token_res_type=np.full(n_tok, 2, dtype=np.int8),
        token_mol_type=np.full(n_tok, int(MolType.PROTEIN), dtype=np.int8),
        token_asym_id=np.zeros(n_tok, dtype=np.int32),
        token_entity_id=np.zeros(n_tok, dtype=np.int32),
        token_sym_id=np.zeros(n_tok, dtype=np.int32),
        token_residue_index=res_idx,
        token_center_atom=starts.copy(),
        token_rep_atom=starts.copy(),
        token_atom_start=starts,
        token_atom_count=counts,
        token_frame_atoms=np.zeros((n_tok, 3), dtype=np.int32),
        token_frame_valid=np.zeros(n_tok, dtype=np.bool_),
        token_lm_pos=res_idx + 1,
        atom_coords=coords,
        atom_resolved=np.ones(n_atoms, dtype=np.bool_),
        atom_plddt=np.ones(n_atoms, dtype=np.float32),
        atom_element=np.full(n_atoms, 6, dtype=np.uint8),
        atom_charge=np.zeros(n_atoms, dtype=np.int8),
        atom_name_chars=np.zeros((n_atoms, 4), dtype=np.uint8),
        atom_ref_pos=np.zeros((n_atoms, 3), dtype=np.float32),
        atom_ref_space_uid=ref_uid,
        token_bonds_src=empty_i32,
        token_bonds_dst=empty_i32,
        atom_bonds_src=empty_i32,
        atom_bonds_dst=empty_i32,
        chains=[ChainInfo("A", int(MolType.PROTEIN), "A" * (n_pre + 1 + n_post))],
    )


def test_crop_complex_interface_picks_contacting_chains_and_falls_back_on_monomer(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    hhb = parsed("4hhb")  # 4-chain tetramer (574 tokens)
    sub = crop_complex(
        hhb,
        crop_size=64,
        atom_budget=64 * 24,
        contiguous_prob=0.0,
        spatial_prob=0.0,
        interface_prob=1.0,
        generator=gen(0),
    )
    assert sub.num_tokens == 64 and len(sub.chains) >= 2
    assert sub.num_atoms <= 64 * 24
    # Confirm at least one inter-chain center pair lies within the 15 Å interface cutoff.
    centers = sub.atom_coords[sub.token_center_atom]
    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    diff_chain = sub.token_asym_id[:, None] != sub.token_asym_id[None, :]
    assert bool(np.any(diff_chain & (dists < 15.0)))

    # Single-chain monomer falls back cleanly from interface -> spatial.
    crn = parsed("1crn")
    sub_mono = crop_complex(
        crn,
        crop_size=16,
        contiguous_prob=0.0,
        spatial_prob=0.0,
        interface_prob=1.0,
        generator=gen(0),
    )
    sub_spatial = crop_complex(
        crn,
        crop_size=16,
        contiguous_prob=0.0,
        spatial_prob=1.0,
        interface_prob=0.0,
        generator=gen(0),
    )
    assert sub_mono.num_tokens == 16
    assert np.array_equal(sub_mono.token_residue_index, sub_spatial.token_residue_index)


@pytest.mark.parametrize(
    "probs",
    [(0.2, 0.4, 0.4), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
)
def test_crop_complex_keeps_ligand_intact_and_enforces_atom_budget(
    probs: tuple[float, float, float],
) -> None:
    """Review Focus #2: never bisect a multi-token ligand and never exceed atom_budget."""
    cplx = _make_rna_ligand_complex()
    c_prob, s_prob, i_prob = probs
    for seed in range(50):
        sub = crop_complex(
            cplx,
            crop_size=16,
            atom_budget=200,
            contiguous_prob=c_prob,
            spatial_prob=s_prob,
            interface_prob=i_prob,
            generator=gen(seed),
        )
        assert 0 < sub.num_tokens <= 16
        assert sub.num_atoms <= 200
        n_lig = int(np.sum(sub.token_mol_type == int(MolType.LIGAND)))
        assert n_lig in (0, 12)

    # Oversized initial ligand (> crop_size) is skipped gracefully instead of returning 0 tokens.
    saw_nonempty = False
    for seed in range(50):
        sub = crop_complex(
            cplx,
            crop_size=10,
            atom_budget=200,
            contiguous_prob=0.0,
            spatial_prob=1.0,
            interface_prob=0.0,
            generator=gen(seed),
        )
        assert 0 < sub.num_tokens <= 10
        assert sub.num_atoms <= 200
        assert int(np.sum(sub.token_mol_type == int(MolType.LIGAND))) == 0
        saw_nonempty = True
    assert saw_nonempty


def test_crop_complex_keeps_modified_residue_intact() -> None:
    """Atom-tokenized modified residues sharing (asym_id, ref_space_uid) are never bisected."""
    cplx = _make_modified_residue_complex()
    for probs in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        for seed in range(50):
            sub = crop_complex(
                cplx,
                crop_size=8,
                atom_budget=24,
                contiguous_prob=probs[0],
                spatial_prob=probs[1],
                interface_prob=probs[2],
                generator=gen(seed),
            )
            assert 0 < sub.num_tokens <= 8
            assert sub.num_atoms <= 24
            n_mod = int(np.sum(sub.token_residue_index == 5))
            assert n_mod in (0, 6)


def test_crop_complex_contiguous_multichain_and_separated_interface_fallback(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    """Review Focus #4: separated chains fall back to spatial; contiguous spans chains."""
    hhb = parsed("4hhb")
    t0 = hhb.chain_tokens(0)
    t1 = hhb.chain_tokens(1)
    pair = hhb.select_tokens(np.concatenate([t0, t1]))
    # Shift chain 1 by +1000 Å along X so no inter-chain pair is within 15 Å.
    c1_atoms = pair.atom_coords[pair.token_center_atom[pair.chain_tokens(1)]]
    assert c1_atoms.size > 0
    for tok in pair.chain_tokens(1):
        s, c = int(pair.token_atom_start[tok]), int(pair.token_atom_count[tok])
        pair.atom_coords[s : s + c, 0] += 1000.0
    sub_iface = crop_complex(
        pair,
        crop_size=32,
        atom_budget=32 * 24,
        contiguous_prob=0.0,
        spatial_prob=0.0,
        interface_prob=1.0,
        generator=gen(7),
    )
    sub_spatial = crop_complex(
        pair,
        crop_size=32,
        atom_budget=32 * 24,
        contiguous_prob=0.0,
        spatial_prob=1.0,
        interface_prob=0.0,
        generator=gen(7),
    )
    assert sub_iface.num_tokens == 32
    assert np.array_equal(sub_iface.token_asym_id, sub_spatial.token_asym_id)
    assert np.array_equal(sub_iface.token_residue_index, sub_spatial.token_residue_index)

    # Contiguous multi-chain crop spans multiple chains while respecting atom_budget.
    saw_multichain = False
    for seed in range(20):
        sub = crop_complex(
            hhb,
            crop_size=64,
            atom_budget=64 * 12,
            contiguous_prob=1.0,
            spatial_prob=0.0,
            interface_prob=0.0,
            generator=gen(seed),
        )
        assert 0 < sub.num_tokens <= 64
        assert sub.num_atoms <= 64 * 12
        if len(sub.chains) >= 2:
            saw_multichain = True
    assert saw_multichain


def test_crop_complex_fast_path_and_tiled_interface(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    l2y = parsed("1l2y")
    assert crop_complex(l2y, crop_size=384, atom_budget=384 * 24, generator=gen(0)) is l2y

    # When tokens fit but atoms exceed atom_budget, fast path must NOT trigger.
    cropped = crop_complex(l2y, crop_size=384, atom_budget=40, generator=gen(0))
    assert 0 < cropped.num_tokens < l2y.num_tokens
    assert cropped.num_atoms <= 40

    # Small contact_tile matches large contact_tile bit-for-bit.
    hhb = parsed("4hhb")
    a = crop_complex(
        hhb,
        crop_size=64,
        contiguous_prob=0.0,
        spatial_prob=0.0,
        interface_prob=1.0,
        contact_tile=16,
        generator=gen(3),
    )
    b = crop_complex(
        hhb,
        crop_size=64,
        contiguous_prob=0.0,
        spatial_prob=0.0,
        interface_prob=1.0,
        contact_tile=1024,
        generator=gen(3),
    )
    assert np.array_equal(a.token_asym_id, b.token_asym_id)
    assert np.array_equal(a.token_residue_index, b.token_residue_index)


def test_crop_complex_validation_and_impossible_budget(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    l2y = parsed("1l2y")
    with pytest.raises(ValueError, match="crop_size"):
        crop_complex(l2y, crop_size=0, generator=gen(0))
    with pytest.raises(ValueError, match="atom_budget"):
        crop_complex(l2y, crop_size=16, atom_budget=0, generator=gen(0))
    with pytest.raises(ValueError, match="interface_cutoff"):
        crop_complex(l2y, crop_size=16, interface_cutoff=0.0, generator=gen(0))
    with pytest.raises(ValueError, match="contact_tile"):
        crop_complex(l2y, crop_size=16, contact_tile=0, generator=gen(0))
    with pytest.raises(ValueError, match="crop probabilities"):
        crop_complex(
            l2y,
            crop_size=16,
            contiguous_prob=0.0,
            spatial_prob=0.0,
            interface_prob=0.0,
            generator=gen(0),
        )
    for kw in (
        {"contiguous_prob": -0.1},
        {"spatial_prob": float("nan")},
        {"interface_prob": True},
    ):
        with pytest.raises(ValueError):
            crop_complex(l2y, crop_size=16, generator=gen(0), **kw)  # type: ignore[arg-type]

    # Every residue has > 1 atom -> impossible atom_budget=1 raises ValueError.
    with pytest.raises(ValueError, match="atom_budget"):
        crop_complex(
            l2y,
            crop_size=10,
            atom_budget=1,
            contiguous_prob=1.0,
            spatial_prob=0.0,
            interface_prob=0.0,
            generator=gen(0),
        )
    with pytest.raises(ValueError, match="atom_budget"):
        crop_complex(
            l2y,
            crop_size=10,
            atom_budget=1,
            contiguous_prob=0.0,
            spatial_prob=1.0,
            interface_prob=0.0,
            generator=gen(0),
        )

    # Spatial mode with no resolved center falls back cleanly to contiguous.
    unres = _make_rna_ligand_complex()
    unres.atom_resolved[:] = False
    sub = crop_complex(
        unres,
        crop_size=10,
        atom_budget=250,
        contiguous_prob=0.0,
        spatial_prob=1.0,
        interface_prob=0.0,
        generator=gen(0),
    )
    assert 0 < sub.num_tokens <= 10 and sub.num_atoms <= 250
