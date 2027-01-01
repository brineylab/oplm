"""Loss terms against the vendored Boltz-2 oracles, rigid-transform recovery, masks, edge cases."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch
from torch.nn import functional as F

from oplm.fold.data.collate import collate_examples
from oplm.fold.data.featurize import featurize_complex
from oplm.fold.data.vocab import MolType
from oplm.fold.diffusion import random_rotations
from oplm.fold.losses import (
    LossWeights,
    bond_loss,
    diffusion_mse,
    distogram_loss,
    edm_weight,
    express_in_frames,
    interface_atom_mask,
    modality_atom_weights,
    pae_loss,
    pair_distances,
    pde_loss,
    plddt_loss,
    resolve_symmetric_atoms,
    resolved_loss,
    smooth_lddt,
    token_frames,
)
from tests.fold.oracles import boltz2_confidence, boltz2_diffusion, boltz2_distogram

if TYPE_CHECKING:
    from collections.abc import Callable

    from oplm.fold.data.collate import FoldBatch
    from oplm.fold.data.complex import MolecularComplex

# The bin counts (BINS = 8 for distogram/PAE/PDE, 10 for pLDDT below) are kept small on purpose:
# parity at the production 50/64 bins fails on ~1-2 % of seeds, because the oracle's `cdist`
# matmul path tips distances across bin thresholds.
BINS = 8
MAX_DIST = 32.0


@pytest.fixture(scope="module")
def batch(parsed: Callable[[str], MolecularComplex]) -> FoldBatch:
    """1crn and 1ejg (46 residues each, 1ejg has unresolved atoms) collated at crop 64."""
    return collate_examples(
        [featurize_complex(parsed("1crn")), featurize_complex(parsed("1ejg"))], crop_size=64
    )


def _pred(batch: FoldBatch, noise: float = 0.5, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return batch.targets.coords + noise * torch.randn(batch.targets.coords.shape, generator=g)


def _boltz_feats(batch: FoldBatch) -> dict[str, torch.Tensor]:
    f, t = batch.features, batch.targets
    B, L, A = f.token_mask.shape[0], f.num_tokens, f.num_atoms
    atom_to_token = F.one_hot(f.atom_to_token, L).float() * f.atom_mask[..., None].float()
    token_to_rep = torch.zeros(B, L, A)
    token_to_rep[torch.arange(B)[:, None], torch.arange(L)[None], f.distogram_atom_idx] = 1.0
    token_to_rep = token_to_rep * f.token_mask[..., None].float()
    rep_resolved = torch.gather(t.resolved, 1, f.distogram_atom_idx) & f.token_mask
    frame_ok = f.token_mask.clone()
    for k in range(3):
        frame_ok &= torch.gather(t.resolved, 1, t.frame_atom_idx[..., k])
    return {
        "atom_to_token": atom_to_token,
        "token_to_rep_atom": token_to_rep,
        "r_set_to_rep_atom": token_to_rep,
        "token_pad_mask": f.token_mask.float(),
        "atom_pad_mask": f.atom_mask.float(),
        "mol_type": torch.zeros(B, L, dtype=torch.long),
        "asym_id": f.asym_id,
        "frames_idx": t.frame_atom_idx,
        "frame_resolved_mask": frame_ok.float(),
        "token_disto_mask": rep_resolved.float(),
        "atom_resolved_mask": t.resolved.float(),
    }


def test_edm_weight_matches_the_boltz_formula() -> None:
    sigma = torch.tensor([1.0, 16.0, 100.0])
    torch.testing.assert_close(edm_weight(sigma, 16.0), (sigma**2 + 256.0) / (sigma * 16.0) ** 2)


def test_diffusion_mse_matches_boltz(batch: FoldBatch) -> None:
    pred, true, res = _pred(batch), batch.targets.coords, batch.targets.resolved.float()
    ours = diffusion_mse(pred, true, res)
    aligned = boltz2_diffusion.weighted_rigid_align(true, pred, torch.ones_like(res), res)
    err = ((pred - aligned) ** 2).sum(-1)
    expected = (err * res).sum(-1) / ((3 * res).sum(-1) + 1e-5)
    torch.testing.assert_close(ours, expected, atol=1e-4, rtol=1e-4)


def test_diffusion_mse_recovers_a_rigid_transform(batch: FoldBatch) -> None:
    true = batch.targets.coords
    rot = random_rotations(
        2, device=true.device, dtype=true.dtype, generator=torch.Generator().manual_seed(1)
    )
    moved = torch.einsum("bad,bds->bas", true, rot) + torch.tensor([[[3.0, -2.0, 7.0]]])
    loss = diffusion_mse(moved, true, batch.targets.resolved.float())
    assert loss.shape == (2,) and (loss < 1e-6).all()


def test_rigid_align_with_fewer_than_three_points_is_finite(batch: FoldBatch) -> None:
    """Review Focus 3."""
    pred, true = _pred(batch), batch.targets.coords
    for n_points in (0, 1, 2):
        w = torch.zeros_like(batch.targets.resolved.float())
        w[:, :n_points] = 1.0
        loss = diffusion_mse(pred.clone().requires_grad_(True), true, w)
        assert torch.isfinite(loss).all()
        loss.sum().backward()


def test_smooth_lddt_matches_boltz(batch: FoldBatch) -> None:
    pred, true = _pred(batch), batch.targets.coords
    ours = smooth_lddt(pred, true, batch.targets.resolved)
    expected = boltz2_diffusion.smooth_lddt_loss(
        pred, true, torch.zeros(2, pred.shape[1]), coords_mask=batch.targets.resolved.float()
    )
    torch.testing.assert_close(ours.mean(), expected, atol=1e-4, rtol=1e-4)


def test_smooth_lddt_of_a_rigid_transform_is_the_sigmoid_constant(batch: FoldBatch) -> None:
    true = batch.targets.coords
    rot = random_rotations(
        2, device=true.device, dtype=true.dtype, generator=torch.Generator().manual_seed(2)
    )
    moved = torch.einsum("bad,bds->bas", true, rot) + 1.0
    expected = 1 - sum(torch.sigmoid(torch.tensor(t)) for t in (0.5, 1.0, 2.0, 4.0)) / 4
    torch.testing.assert_close(
        smooth_lddt(moved, true, batch.targets.resolved), expected.expand(2), atol=1e-4, rtol=0
    )


def test_distogram_matches_boltz(batch: FoldBatch) -> None:
    f, t = batch.features, batch.targets
    torch.manual_seed(0)
    logits = torch.randn(2, f.num_tokens, f.num_tokens, BINS)
    ours = distogram_loss(
        logits,
        t.coords,
        t.resolved,
        f.token_mask,
        f.distogram_atom_idx,
        min_dist=2.0,
        max_dist=22.0,
    )
    reps = torch.gather(t.coords, 1, f.distogram_atom_idx[..., None].expand(-1, -1, 3))
    bins = torch.bucketize(torch.cdist(reps, reps), torch.linspace(2.0, 22.0, BINS - 1))
    feats = _boltz_feats(batch)
    feats["disto_target"] = F.one_hot(bins, BINS).float()[:, :, :, None, :]
    expected, _ = boltz2_distogram.distogram_loss({"pdistogram": logits[:, :, :, None, :]}, feats)
    torch.testing.assert_close(ours.mean(), expected, atol=1e-5, rtol=1e-5)


def test_distogram_perfect_logits_give_near_zero_loss(batch: FoldBatch) -> None:
    f, t = batch.features, batch.targets
    reps = torch.gather(t.coords, 1, f.distogram_atom_idx[..., None].expand(-1, -1, 3))
    bins = torch.bucketize(pair_distances(reps), torch.linspace(2.0, 22.0, BINS - 1))
    logits = 50.0 * F.one_hot(bins, BINS).float()
    loss = distogram_loss(
        logits,
        t.coords,
        t.resolved,
        f.token_mask,
        f.distogram_atom_idx,
        min_dist=2.0,
        max_dist=22.0,
    )
    assert (loss < 1e-4).all()


def test_token_frames_and_pae_match_boltz(batch: FoldBatch) -> None:
    f, t = batch.features, batch.targets
    pred = _pred(batch, noise=1.0)
    torch.manual_seed(1)
    logits = torch.randn(2, f.num_tokens, f.num_tokens, BINS)
    ours = pae_loss(
        logits, pred, t.coords, t.resolved, f.token_mask, t.frame_atom_idx, max_dist=MAX_DIST
    )
    expected, _ = boltz2_confidence.pae_loss(
        logits, pred, _boltz_feats(batch), t.coords, t.resolved.float(), max_dist=MAX_DIST
    )
    torch.testing.assert_close(ours.mean(), expected, atol=1e-5, rtol=1e-5)
    frames, centers, ok = token_frames(t.coords, t.frame_atom_idx, t.resolved, f.token_mask)
    assert frames.shape == (2, f.num_tokens, 3, 3) and ok.dtype == torch.bool
    torch.testing.assert_close(
        torch.einsum("blij,blkj->blik", frames, frames)[ok],
        torch.eye(3).expand(int(ok.sum()), 3, 3),
        atol=1e-4,
        rtol=0,
    )
    assert express_in_frames(frames, centers).shape == (2, f.num_tokens, f.num_tokens, 3)


def test_pae_mask_drops_unresolved_and_collinear_frames(batch: FoldBatch) -> None:
    """Review Focus 2: a frame missing CA, and a collinear frame, drop out of the pair mask."""
    f, t = batch.features, batch.targets
    coords, resolved = t.coords.clone(), t.resolved.clone()
    resolved[0, t.frame_atom_idx[0, 3, 1]] = False  # token 3 of 1crn loses its CA
    n_idx, ca_idx, c_idx = (t.frame_atom_idx[0, 5, k] for k in range(3))
    coords[0, c_idx] = coords[0, ca_idx] + (
        coords[0, ca_idx] - coords[0, n_idx]
    )  # token 5: collinear
    _, _, ok = token_frames(coords, t.frame_atom_idx, resolved, f.token_mask)
    assert not ok[0, 3] and not ok[0, 5] and ok[0, 4]
    pred = _pred(batch, noise=1.0)
    torch.manual_seed(2)
    logits = torch.randn(2, f.num_tokens, f.num_tokens, BINS)

    def loss_of(x: torch.Tensor) -> torch.Tensor:
        return pae_loss(
            x, pred, coords, resolved, f.token_mask, t.frame_atom_idx, max_dist=MAX_DIST
        )

    base = loss_of(logits)
    # Bump one bin (a constant shift over all bins leaves cross-entropy unchanged).
    rows = logits.clone()
    rows[0, 3, :, 0] += 10.0  # unresolved CA frame row
    rows[0, 5, :, 0] += 10.0  # collinear frame row
    torch.testing.assert_close(loss_of(rows), base)
    column = logits.clone()
    column[0, :, 3, 0] += 10.0  # token 3's CA is unresolved: its column is masked too
    torch.testing.assert_close(loss_of(column), base)
    control = logits.clone()
    control[0, 4, :, 0] += 10.0  # a valid frame row must move the loss
    assert not torch.allclose(loss_of(control), base, atol=1e-3)


def test_pde_and_plddt_and_resolved_match_boltz(batch: FoldBatch) -> None:
    f, t = batch.features, batch.targets
    pred = _pred(batch, noise=1.0)
    feats = _boltz_feats(batch)
    torch.manual_seed(3)
    pde_logits = torch.randn(2, f.num_tokens, f.num_tokens, BINS)
    plddt_logits = torch.randn(2, f.num_atoms, 10)  # 10 bins: see the BINS note
    resolved_logits = torch.randn(2, f.num_atoms, 2)
    ours_pde = pde_loss(
        pde_logits,
        pred,
        t.coords,
        t.resolved,
        f.token_mask,
        f.distogram_atom_idx,
        max_dist=MAX_DIST,
    )
    exp_pde, _ = boltz2_confidence.pde_loss(
        pde_logits, pred, feats, t.coords, t.resolved.float(), max_dist=MAX_DIST
    )
    torch.testing.assert_close(ours_pde.mean(), exp_pde, atol=1e-5, rtol=1e-5)
    ours_plddt = plddt_loss(
        plddt_logits, pred, t.coords, t.resolved, f.atom_mask, f.token_mask, f.distogram_atom_idx
    )
    exp_plddt, _ = boltz2_confidence.plddt_loss(
        plddt_logits, pred, feats, t.coords, t.resolved.float(), token_level_confidence=False
    )
    torch.testing.assert_close(ours_plddt.mean(), exp_plddt, atol=1e-5, rtol=1e-5)
    ours_res = resolved_loss(resolved_logits, t.resolved, f.atom_mask)
    exp_res = boltz2_confidence.resolved_loss(resolved_logits, feats, t.resolved.float())
    torch.testing.assert_close(ours_res.mean(), exp_res, atol=1e-5, rtol=1e-5)


def test_confidence_targets_of_a_rigid_transform_are_bin_zero(batch: FoldBatch) -> None:
    f, t = batch.features, batch.targets
    rot = random_rotations(
        2, device=t.coords.device, dtype=t.coords.dtype, generator=torch.Generator().manual_seed(4)
    )
    moved = torch.einsum("bad,bds->bas", t.coords, rot) - 5.0
    zero_bin = torch.zeros(2, f.num_tokens, f.num_tokens, BINS)
    zero_bin[..., 0] = 50.0
    pae = pae_loss(
        zero_bin, moved, t.coords, t.resolved, f.token_mask, t.frame_atom_idx, max_dist=MAX_DIST
    )
    assert (pae < 1e-4).all()
    pde = pde_loss(
        zero_bin, moved, t.coords, t.resolved, f.token_mask, f.distogram_atom_idx, max_dist=MAX_DIST
    )
    assert (pde < 1e-4).all()
    top_bin = torch.zeros(2, f.num_atoms, 10)
    top_bin[..., -1] = 50.0  # lDDT 1.0 -> the last bin
    plddt = plddt_loss(
        top_bin, moved, t.coords, t.resolved, f.atom_mask, f.token_mask, f.distogram_atom_idx
    )
    assert (plddt < 1e-4).all()


def test_rollout_multiplicity_repeats_the_base_batch(batch: FoldBatch) -> None:
    f, t = batch.features, batch.targets
    # Two rollouts per example; rollout j of example b sits at row b·2 + j.
    logits = torch.randn(4, f.num_atoms, 2)
    losses = resolved_loss(logits, t.resolved, f.atom_mask)
    single = torch.cat(
        [
            resolved_loss(logits[2 * b : 2 * b + 2], t.resolved[b : b + 1], f.atom_mask[b : b + 1])
            for b in range(2)
        ]
    )
    torch.testing.assert_close(losses, single)


def test_losses_are_finite_with_no_resolved_atoms(batch: FoldBatch) -> None:
    """Review Focus 1."""
    f, t = batch.features, batch.targets
    none = torch.zeros_like(t.resolved)
    pred = _pred(batch).requires_grad_(True)
    torch.manual_seed(5)
    pair_logits = torch.randn(2, f.num_tokens, f.num_tokens, BINS, requires_grad=True)
    atom_logits = torch.randn(2, f.num_atoms, 10, requires_grad=True)
    res_logits = torch.randn(2, f.num_atoms, 2, requires_grad=True)
    terms = [
        diffusion_mse(pred, t.coords, none.float()),
        smooth_lddt(pred, t.coords, none),
        distogram_loss(
            pair_logits,
            t.coords,
            none,
            f.token_mask,
            f.distogram_atom_idx,
            min_dist=2.0,
            max_dist=22.0,
        ),
        pae_loss(
            pair_logits, pred, t.coords, none, f.token_mask, t.frame_atom_idx, max_dist=MAX_DIST
        ),
        pde_loss(
            pair_logits, pred, t.coords, none, f.token_mask, f.distogram_atom_idx, max_dist=MAX_DIST
        ),
        plddt_loss(
            atom_logits, pred, t.coords, none, f.atom_mask, f.token_mask, f.distogram_atom_idx
        ),
        resolved_loss(res_logits, none, torch.zeros_like(f.atom_mask)),
    ]
    total = sum(term.sum() for term in terms)
    assert torch.isfinite(total) and float(total.detach()) == 0.0
    total.backward()
    for leaf in (pred, pair_logits, atom_logits, res_logits):
        assert leaf.grad is not None and torch.isfinite(leaf.grad).all()


def test_loss_weights_defaults() -> None:
    w = LossWeights()
    assert (w.diffusion_mse, w.smooth_lddt, w.distogram, w.confidence, w.pae) == (
        4.0,
        1.0,
        0.03,
        1e-4,
        1.0,
    )
    assert math.isclose(LossWeights(pae=0.0).pae, 0.0)


def _atom_slot_index(atom_to_token: torch.Tensor, token: int, slot: int) -> int:
    start = int((atom_to_token == token).nonzero(as_tuple=True)[0][0].item())
    return start + slot


def test_resolve_symmetric_atoms_all_five_residues_and_rigid_transform(batch: FoldBatch) -> None:
    """Flipping all 5 C2 residues + rigid transform scores zero MSE, optimal lDDT, pLDDT 1.0."""
    from oplm.fold.data.ccd import PROTEIN_RES_TYPES, SYMMETRIC_SWAP_PAIRS
    from oplm.fold.losses import resolve_symmetric_atoms

    f, t = batch.features, batch.targets
    # 1crn (row 0) contains all 5 C2-symmetric amino acids: ARG, ASP, GLU, PHE, TYR.
    sym_ids = {PROTEIN_RES_TYPES[code]: pairs for code, pairs in SYMMETRIC_SWAP_PAIRS.items()}
    flipped = t.coords.clone()
    seen_types: set[int] = set()
    for b in range(2):
        for tok in range(f.num_tokens):
            if not f.token_mask[b, tok]:
                continue
            rt = int(f.res_type[b, tok].item())
            if rt not in sym_ids:
                continue
            seen_types.add(rt)
            for i_slot, j_slot in sym_ids[rt]:
                ai = _atom_slot_index(f.atom_to_token[b], tok, i_slot)
                aj = _atom_slot_index(f.atom_to_token[b], tok, j_slot)
                flipped[b, ai], flipped[b, aj] = flipped[b, aj].clone(), flipped[b, ai].clone()
    assert seen_types == set(sym_ids)

    rot = random_rotations(
        2, device=flipped.device, dtype=flipped.dtype, generator=torch.Generator().manual_seed(9)
    )
    pred = torch.einsum("bad,bds->bas", flipped, rot) + torch.tensor([[[12.0, -7.0, 4.0]]])

    # Unswapped target penalizes the equivalent rotamer.
    assert (diffusion_mse(pred, t.coords, t.resolved.float()) > 1e-2).all()

    t_sym = resolve_symmetric_atoms(
        pred, t.coords, t.resolved, f.res_type, f.token_mask, f.atom_to_token, f.atom_mask
    )
    assert not t_sym.requires_grad
    assert (diffusion_mse(pred, t_sym, t.resolved.float()) < 1e-5).all()

    optimal_smooth = smooth_lddt(t.coords, t.coords, t.resolved)
    torch.testing.assert_close(
        smooth_lddt(pred, t_sym, t.resolved), optimal_smooth, atol=1e-5, rtol=0
    )
    assert (smooth_lddt(pred, t.coords, t.resolved) > optimal_smooth + 1e-3).all()

    top_bin = torch.zeros(2, f.num_atoms, 10)
    top_bin[..., -1] = 50.0
    plddt = plddt_loss(
        top_bin, pred, t_sym, t.resolved, f.atom_mask, f.token_mask, t.frame_atom_idx[..., 1]
    )
    assert (plddt < 1e-4).all()


def test_resolve_symmetric_atoms_couples_phe_ring_and_skips_partial_resolved_asp(
    batch: FoldBatch,
) -> None:
    """PHE swaps CD+CE together; an ASP with unresolved OD2 at (0,0,0) must never swap."""
    from oplm.fold.data.ccd import PROTEIN_RES_TYPES
    from oplm.fold.losses import resolve_symmetric_atoms

    f, t = batch.features, batch.targets
    # 1. Partial non-physical PHE flip (CD1<->CD2 only, CE1/CE2 unswapped) cannot zero MSE.
    phe_id = PROTEIN_RES_TYPES["PHE"]
    phe_tok = int((f.res_type[0] == phe_id).nonzero(as_tuple=True)[0][0].item())
    partial_phe = t.coords[:1].clone()
    cd1 = _atom_slot_index(f.atom_to_token[0], phe_tok, 6)
    cd2 = _atom_slot_index(f.atom_to_token[0], phe_tok, 7)
    partial_phe[0, cd1], partial_phe[0, cd2] = (
        partial_phe[0, cd2].clone(),
        partial_phe[0, cd1].clone(),
    )
    sym_phe = resolve_symmetric_atoms(
        partial_phe,
        t.coords[:1],
        t.resolved[:1],
        f.res_type[:1],
        f.token_mask[:1],
        f.atom_to_token[:1],
        f.atom_mask[:1],
    )
    assert float(diffusion_mse(partial_phe, sym_phe, t.resolved[:1].float())) > 1e-2

    # 2. Partially resolved ASP: OD2 unresolved at (0,0,0) -> never swap OD1 with (0,0,0).
    asp_id = PROTEIN_RES_TYPES["ASP"]
    asp_tok = int((f.res_type[0] == asp_id).nonzero(as_tuple=True)[0][0].item())
    od1 = _atom_slot_index(f.atom_to_token[0], asp_tok, 6)
    od2 = _atom_slot_index(f.atom_to_token[0], asp_tok, 7)
    target = t.coords[:1].clone()
    mask = t.resolved[:1].clone()
    mask[0, od2] = False
    target[0, od2] = 0.0
    pred = target.clone()
    pred[0, od1] = torch.zeros(3)  # close to unresolved OD2 at (0,0,0)
    sym_asp = resolve_symmetric_atoms(
        pred,
        target,
        mask,
        f.res_type[:1],
        f.token_mask[:1],
        f.atom_to_token[:1],
        f.atom_mask[:1],
    )
    assert torch.equal(sym_asp, target)


def test_smooth_lddt_sparse_tiling_matches_dense_and_handles_edge_cases(
    batch: FoldBatch,
) -> None:
    pred_base = _pred(batch, noise=0.8)
    target = batch.targets.coords
    mask = batch.targets.resolved

    # Explicit dense reference formula (forward + backward on pred).
    p_ref = pred_base.detach().clone().requires_grad_(True)
    ref_vals = []
    for n in range(p_ref.shape[0]):
        idx = mask[n].nonzero(as_tuple=True)[0]
        d_true = pair_distances(target[n, idx].float())
        d_pred = pair_distances(p_ref[n, idx].float())
        pair = (d_true < 15.0) & ~torch.eye(idx.numel(), dtype=torch.bool)
        diff = (d_true - d_pred).abs()
        eps = sum(torch.sigmoid(t - diff) for t in (0.5, 1.0, 2.0, 4.0)) / 4.0
        ref_vals.append(1.0 - (eps * pair).sum() / (pair.sum() + 1e-5))
    ref = torch.stack(ref_vals)
    ref.sum().backward()

    p_got = pred_base.detach().clone().requires_grad_(True)
    got = smooth_lddt(p_got, target, mask, tile=17)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
    got.sum().backward()
    assert p_got.grad is not None and p_ref.grad is not None
    torch.testing.assert_close(p_got.grad, p_ref.grad, rtol=1e-5, atol=1e-5)

    # Edge cases: row 0 has 1 masked atom (< 2 -> 0.0), row 1 has 3 atoms 100 Å apart (-> 1.0).
    p_edge = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0]],
        ],
        requires_grad=True,
    )
    t_edge = p_edge.detach().clone()
    m_edge = torch.tensor([[True, False, False], [True, True, True]])
    edge_loss = smooth_lddt(p_edge, t_edge, m_edge, tile=2)
    torch.testing.assert_close(edge_loss, torch.tensor([0.0, 1.0]))
    edge_loss.sum().backward()
    assert p_edge.grad is not None and torch.isfinite(p_edge.grad).all()
    assert torch.equal(p_edge.grad, torch.zeros_like(p_edge))


def test_plddt_loss_compacted_matches_dense_grads_and_empty_neighbors(
    batch: FoldBatch,
) -> None:
    f, t = batch.features, batch.targets
    pred = _pred(batch, noise=1.0)
    torch.manual_seed(7)
    logits_base = torch.randn(2, f.num_atoms, 10)
    l_got = logits_base.clone().requires_grad_(True)
    ours = plddt_loss(
        l_got, pred, t.coords, t.resolved, f.atom_mask, f.token_mask, t.frame_atom_idx[..., 1]
    )
    ours.sum().backward()

    # Uncompacted dense reference for gradient parity.
    l_ref = logits_base.clone().requires_grad_(True)
    rep_idx = t.frame_atom_idx[..., 1]
    t_reps = torch.gather(t.coords.float(), 1, rep_idx[..., None].expand(-1, -1, 3))
    p_reps = torch.gather(pred.float(), 1, rep_idx[..., None].expand(-1, -1, 3))
    rep_ok = torch.gather(t.resolved, 1, rep_idx) & f.token_mask
    d_true = torch.sqrt(((t.coords.float()[:, :, None] - t_reps[:, None]) ** 2).sum(-1) + 1e-8)
    d_pred = torch.sqrt(((pred.float()[:, :, None] - p_reps[:, None]) ** 2).sum(-1) + 1e-8)
    own = rep_idx[:, None, :] == torch.arange(pred.shape[1])[None, :, None]
    scored = t.resolved[:, :, None] & rep_ok[:, None, :] & ~own & (d_true < 15.0)
    l1 = (d_true - d_pred).abs()
    score = sum((l1 < th).float() for th in (0.5, 1.0, 2.0, 4.0)) / 4.0
    n_scored = scored.float().sum(-1)
    lddt = (1e-10 + (score * scored).sum(-1)) * (1.0 / (1e-10 + n_scored))
    target_bin = torch.floor(lddt * 10.0).long().clamp(0, 9)
    ce = F.cross_entropy(l_ref.reshape(-1, 10), target_bin.reshape(-1), reduction="none").reshape(
        2, -1
    )
    sup = (t.resolved & f.atom_mask & (n_scored > 0)).float()
    ref = (ce * sup).sum(-1) / sup.sum(-1).clamp(min=1.0)
    ref.sum().backward()

    torch.testing.assert_close(ours, ref, rtol=1e-5, atol=1e-5)
    assert l_got.grad is not None and l_ref.grad is not None
    torch.testing.assert_close(l_got.grad, l_ref.grad, rtol=1e-5, atol=1e-5)

    # Zero-neighbor case: every atom separated by > 15 Å -> loss 0.0 and finite zero grad.
    far_coords = t.coords.clone()
    far_coords[:] = torch.arange(f.num_atoms, dtype=torch.float32)[None, :, None] * 100.0
    l_far = logits_base.clone().requires_grad_(True)
    far_loss = plddt_loss(
        l_far, far_coords, far_coords, t.resolved, f.atom_mask, f.token_mask, rep_idx
    )
    torch.testing.assert_close(far_loss, torch.zeros(2))
    far_loss.sum().backward()
    assert l_far.grad is not None and torch.equal(l_far.grad, torch.zeros_like(l_far))


def test_empty_mask_smooth_lddt_and_plddt_stay_fp32_and_ignore_masked_inf() -> None:
    pred_bf16 = torch.zeros(2, 4, 3, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        pred_bf16[0, 0, 0] = float("inf")
        pred_bf16[1, 0, 0] = float("nan")
    target = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0], [300.0, 0.0, 0.0]],
        ]
    )
    mask = torch.tensor([[False, False, False, False], [False, True, True, True]])
    s_loss = smooth_lddt(pred_bf16, target, mask)
    assert s_loss.dtype == torch.float32
    torch.testing.assert_close(s_loss, torch.tensor([0.0, 1.0]))
    s_loss.sum().backward()
    assert pred_bf16.grad is not None and torch.isfinite(pred_bf16.grad).all()

    logits_bf16 = torch.zeros(1, 4, 10, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        logits_bf16[0, 0, 0] = float("inf")
    p_loss = plddt_loss(
        logits_bf16,
        target[:1],
        target[:1],
        torch.zeros(1, 4, dtype=torch.bool),
        torch.ones(1, 4, dtype=torch.bool),
        torch.ones(1, 2, dtype=torch.bool),
        torch.tensor([[0, 2]]),
    )
    assert p_loss.dtype == torch.float32 and torch.equal(p_loss, torch.zeros(1))
    p_loss.sum().backward()
    assert logits_bf16.grad is not None and torch.isfinite(logits_bf16.grad).all()


def test_resolve_symmetric_atoms_ligand_csr_automorphism_invariance() -> None:
    """CSR ligand automorphisms pick the optimal perm, skip partial resolution, and broadcast."""
    # 5 asymmetric anchor atoms (0..4) + 4 symmetric ligand atoms (5..8).
    target = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [1.8, 0.2, 0.1],
                [0.4, 2.3, -0.3],
                [-1.1, 0.7, 1.9],
                [2.5, -1.4, 0.8],
                [5.0, 0.0, 0.0],
                [5.0, 2.4, 0.0],
                [6.4, 0.0, 0.5],
                [6.4, 2.4, 0.5],
            ]
        ],
        dtype=torch.float32,
    )
    mask = torch.ones(1, 9, dtype=torch.bool)
    res_type = torch.zeros(1, 2, dtype=torch.long)  # non-5-AA tokens (e.g. UNK / ligand)
    token_mask = torch.ones(1, 2, dtype=torch.bool)
    atom_to_token = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.long)
    atom_mask = torch.ones(1, 9, dtype=torch.bool)

    # 2 automorphisms on atoms [5, 6, 7, 8]: identity and (5<->6, 7<->8).
    groups = torch.tensor([5, 6, 7, 8, 6, 5, 8, 7], dtype=torch.int32)
    offsets = torch.tensor([0, 4, 2], dtype=torch.int32)

    permuted = target.clone()
    permuted[0, [5, 6, 7, 8]] = target[0, [6, 5, 8, 7]]
    rot = random_rotations(
        1, device=target.device, dtype=target.dtype, generator=torch.Generator().manual_seed(13)
    )
    pred = torch.einsum("bad,bds->bas", permuted, rot) + torch.tensor([[[-6.0, 3.5, 9.0]]])

    assert float(diffusion_mse(pred, target, mask.float())) > 1e-2

    # Empty / all-None sym_groups behave identically to None.
    for empty_sg in (None, [], [None]):
        out_none = resolve_symmetric_atoms(
            pred, target, mask, res_type, token_mask, atom_to_token, atom_mask, sym_groups=empty_sg
        )
        assert torch.equal(out_none, target)

    # Anchor atoms stay excluded from alignment while CSR picks the exact automorphism.
    resolved = resolve_symmetric_atoms(
        pred,
        target,
        mask,
        res_type,
        token_mask,
        atom_to_token,
        atom_mask,
        sym_groups=[(groups, offsets)],
    )
    assert resolved.dtype == torch.float32 and not resolved.requires_grad
    torch.testing.assert_close(resolved, permuted)
    assert float(diffusion_mse(pred, resolved, mask.float())) < 1e-5

    # Anchor exclusion: distort symmetric ligand coords in pred so rigid alignment on anchors
    # still aligns the frame exactly (whereas including ligand atoms would tilt the frame).
    distorted = permuted.clone()
    distorted[0, [5, 7]] += torch.tensor([0.0, 4.0, 0.0])
    pred_distorted = torch.einsum("bad,bds->bas", distorted, rot) + torch.tensor(
        [[[2.0, -1.0, 4.0]]]
    )
    out_distorted = resolve_symmetric_atoms(
        pred_distorted,
        target,
        mask,
        res_type,
        token_mask,
        atom_to_token,
        atom_mask,
        sym_groups=[(groups, offsets)],
    )
    torch.testing.assert_close(out_distorted, permuted)

    # Partial-resolution guard: unresolved atom 8 at (0,0,0) skips swap even if pred pulls atom 7.
    partial_target = target.clone()
    partial_mask = mask.clone()
    partial_mask[0, 8] = False
    partial_target[0, 8] = 0.0
    partial_pred = partial_target.clone()
    partial_pred[0, 7] = 0.0
    out_partial = resolve_symmetric_atoms(
        partial_pred,
        partial_target,
        partial_mask,
        res_type,
        token_mask,
        atom_to_token,
        atom_mask,
        sym_groups=[(groups, offsets)],
    )
    assert torch.equal(out_partial, partial_target)

    # A partially-resolved CSR group is still excluded from anchor_m so it cannot tilt alignment
    # of another resolved symmetric group (matching 5-AA swappable semantics).
    tilt_target = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 5.0, 0.0],
                [0.0, 6.0, 0.0],
                [1.0, 5.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.0, -1.0, 0.0],
                [2.0, 1.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    tilt_mask = torch.ones(1, 11, dtype=torch.bool)
    tilt_mask[0, 6] = False
    tilt_pred = tilt_target.clone()
    tilt_pred[0, 3] = torch.tensor([0.0, -10.0, 0.0])
    tilt_pred[0, 4] = torch.tensor([0.0, -11.0, 0.0])
    tilt_pred[0, 5] = torch.tensor([1.0, -10.0, 0.0])
    tilt_groups = torch.tensor(
        [3, 4, 5, 6, 4, 3, 6, 5, 7, 8, 9, 10, 8, 7, 10, 9], dtype=torch.int32
    )
    tilt_offsets = torch.tensor([0, 4, 2, 8, 4, 2], dtype=torch.int32)
    out_tilt = resolve_symmetric_atoms(
        tilt_pred,
        tilt_target,
        tilt_mask,
        torch.zeros(1, 3, dtype=torch.long),
        torch.ones(1, 3, dtype=torch.bool),
        torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]], dtype=torch.long),
        torch.ones(1, 11, dtype=torch.bool),
        sym_groups=[(tilt_groups, tilt_offsets)],
    )
    assert torch.equal(out_tilt[0, 3:7], tilt_target[0, 3:7])
    assert torch.equal(out_tilt[0, 7:11], tilt_target[0, 7:11])

    # Standalone symmetric ligand (0 anchors -> fallback alignment on m stays well-conditioned).
    lig_target = target[:, 5:]
    lig_permuted = permuted[:, 5:]
    lig_pred = torch.einsum("bad,bds->bas", lig_permuted, rot) + torch.tensor([[[1.0, 2.0, 3.0]]])
    lig_groups = torch.tensor([0, 1, 2, 3, 1, 0, 3, 2], dtype=torch.int32)
    lig_resolved = resolve_symmetric_atoms(
        lig_pred,
        lig_target,
        torch.ones(1, 4, dtype=torch.bool),
        torch.zeros(1, 1, dtype=torch.long),
        torch.ones(1, 1, dtype=torch.bool),
        torch.zeros(1, 4, dtype=torch.long),
        torch.ones(1, 4, dtype=torch.bool),
        sym_groups=[(lig_groups, offsets)],
    )
    assert torch.isfinite(lig_resolved).all()
    assert float(diffusion_mse(lig_pred, lig_resolved, torch.ones(1, 4))) < 1e-5

    # Multi-sample N = B * S broadcast (B=2, S=2 -> N=4; row 0 has CSR, row 1 has None).
    target_b2 = target.repeat(2, 1, 1)
    mask_b2 = mask.repeat(2, 1)
    res_b2 = res_type.repeat(2, 1)
    tok_b2 = token_mask.repeat(2, 1)
    a2t_b2 = atom_to_token.repeat(2, 1)
    am_b2 = atom_mask.repeat(2, 1)
    pred_n4 = torch.cat([pred, target, pred, target], dim=0)
    out_n4 = resolve_symmetric_atoms(
        pred_n4,
        target_b2,
        mask_b2,
        res_b2,
        tok_b2,
        a2t_b2,
        am_b2,
        sym_groups=[(groups, offsets), None],
    )
    torch.testing.assert_close(out_n4[0], permuted[0])
    torch.testing.assert_close(out_n4[1], target[0])
    torch.testing.assert_close(out_n4[2], target[0])  # row 1 of B=2 has sym_groups=None
    torch.testing.assert_close(out_n4[3], target[0])

    # Explicit N-length sym_groups (one entry per rollout) and n_perms=1 identity triplet.
    id_offsets = torch.tensor([0, 4, 1], dtype=torch.int32)
    out_n4_explicit = resolve_symmetric_atoms(
        pred_n4,
        target_b2,
        mask_b2,
        res_b2,
        tok_b2,
        a2t_b2,
        am_b2,
        sym_groups=[(groups, offsets), (groups[:4], id_offsets), None, (groups, offsets)],
    )
    torch.testing.assert_close(out_n4_explicit[0], permuted[0])
    torch.testing.assert_close(out_n4_explicit[1], target[0])  # n_perms=1 -> unchanged
    torch.testing.assert_close(out_n4_explicit[2], target[0])
    torch.testing.assert_close(out_n4_explicit[3], target[0])

    # Validation errors on bad sym_groups length and malformed CSR tuples.
    with pytest.raises(ValueError, match="sym_groups length"):
        resolve_symmetric_atoms(
            pred_n4,
            target_b2,
            mask_b2,
            res_b2,
            tok_b2,
            a2t_b2,
            am_b2,
            sym_groups=[None, None, None],
        )
    for bad_groups, bad_offsets in (
        (groups, torch.tensor([0, 4], dtype=torch.int32)),  # not divisible by 3
        (groups, torch.tensor([-1, 4, 2], dtype=torch.int32)),  # negative start
        (groups, torch.tensor([0, 0, 2], dtype=torch.int32)),  # n_atoms <= 0
        (groups, torch.tensor([0, 4, 0], dtype=torch.int32)),  # n_perms <= 0
        (groups, torch.tensor([2, 4, 2], dtype=torch.int32)),  # exceeds groups.numel()
        (torch.tensor([5, 6, 7, 9, 6, 5, 9, 7], dtype=torch.int32), offsets),  # OOB index
        (torch.tensor([5, 6, 7, -1, 6, 5, -1, 7], dtype=torch.int32), offsets),  # negative index
    ):
        with pytest.raises(ValueError):
            resolve_symmetric_atoms(
                pred,
                target,
                mask,
                res_type,
                token_mask,
                atom_to_token,
                atom_mask,
                sym_groups=[(bad_groups, bad_offsets)],
            )


def test_resolve_symmetric_atoms_combined_5aa_and_ligand_csr(batch: FoldBatch) -> None:
    """5-AA planar C2 swaps and ligand CSR automorphisms resolve together in one pass."""
    from oplm.fold.data.ccd import PROTEIN_RES_TYPES, SYMMETRIC_SWAP_PAIRS

    f, t = batch.features, batch.targets
    # Row 0 is 1crn (contains all 5 C2 amino acids); append 4 ligand atoms as a new token.
    A0 = f.num_atoms
    L0 = f.num_tokens
    lig_coords = torch.tensor(
        [[[10.0, 10.0, 10.0], [10.0, 12.4, 10.0], [11.4, 10.0, 10.5], [11.4, 12.4, 10.5]]]
    )
    coords = torch.cat([t.coords[:1], lig_coords], dim=1)
    mask = torch.cat([t.resolved[:1], torch.ones(1, 4, dtype=torch.bool)], dim=1)
    atom_mask = torch.cat([f.atom_mask[:1], torch.ones(1, 4, dtype=torch.bool)], dim=1)
    res_type = torch.cat([f.res_type[:1], torch.zeros(1, 1, dtype=torch.long)], dim=1)
    token_mask = torch.cat([f.token_mask[:1], torch.ones(1, 1, dtype=torch.bool)], dim=1)
    atom_to_token = torch.cat(
        [f.atom_to_token[:1], torch.full((1, 4), L0, dtype=torch.long)], dim=1
    )

    flipped = coords.clone()
    sym_ids = {PROTEIN_RES_TYPES[code]: pairs for code, pairs in SYMMETRIC_SWAP_PAIRS.items()}
    for tok in range(L0):
        if not f.token_mask[0, tok]:
            continue
        rt = int(f.res_type[0, tok].item())
        if rt not in sym_ids:
            continue
        for i_slot, j_slot in sym_ids[rt]:
            ai = _atom_slot_index(f.atom_to_token[0], tok, i_slot)
            aj = _atom_slot_index(f.atom_to_token[0], tok, j_slot)
            flipped[0, ai], flipped[0, aj] = flipped[0, aj].clone(), flipped[0, ai].clone()
    # Permute appended ligand atoms (A0..A0+3).
    flipped[0, [A0, A0 + 1, A0 + 2, A0 + 3]] = coords[0, [A0 + 1, A0, A0 + 3, A0 + 2]]

    rot = random_rotations(
        1, device=coords.device, dtype=coords.dtype, generator=torch.Generator().manual_seed(21)
    )
    pred = torch.einsum("bad,bds->bas", flipped, rot) + torch.tensor([[[-3.0, 8.0, -5.0]]])

    lig_groups = torch.tensor(
        [A0, A0 + 1, A0 + 2, A0 + 3, A0 + 1, A0, A0 + 3, A0 + 2], dtype=torch.int32
    )
    lig_offsets = torch.tensor([0, 4, 2], dtype=torch.int32)
    t_sym = resolve_symmetric_atoms(
        pred,
        coords,
        mask,
        res_type,
        token_mask,
        atom_to_token,
        atom_mask,
        sym_groups=[(lig_groups, lig_offsets)],
    )
    assert float(diffusion_mse(pred, t_sym, mask.float())) < 1e-5

    # Overlap guard: if a CSR group touches a 5-AA residue, CSR reads from original t_fp32
    # rather than double-permuting the 5-AA output.
    asp_id = PROTEIN_RES_TYPES["ASP"]
    asp_tok = int((f.res_type[0] == asp_id).nonzero(as_tuple=True)[0][0].item())
    od1 = _atom_slot_index(f.atom_to_token[0], asp_tok, 6)
    od2 = _atom_slot_index(f.atom_to_token[0], asp_tok, 7)
    overlap_groups = torch.tensor([od1, od2, od2, od1], dtype=torch.int32)
    overlap_offsets = torch.tensor([0, 2, 2], dtype=torch.int32)
    t_overlap = resolve_symmetric_atoms(
        pred,
        coords,
        mask,
        res_type,
        token_mask,
        atom_to_token,
        atom_mask,
        sym_groups=[(overlap_groups, overlap_offsets)],
    )
    torch.testing.assert_close(t_overlap[0, [od1, od2]], coords[0, [od2, od1]])


def test_bond_loss_exact_mse_and_empty_edges_connected_zero() -> None:
    """Exact masked bond MSE, OOB safety on masked edges, broadcast, and connected empty zero."""
    target = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    resolved = torch.tensor([[True, True, False], [True, False, False]])
    src = torch.tensor([[0, 0, 999], [0, 1, 2]], dtype=torch.long)
    dst = torch.tensor([[1, 2, -1], [1, 2, 0]], dtype=torch.long)
    bond_mask = torch.tensor([[True, True, False], [True, False, False]])

    # Row 0: bond (0,1) true=1.5, pred=2.0 -> (0.5)^2 = 0.25; (0,2) unresolved; (999,-1) masked.
    # Row 1: bond (0,1) unresolved -> exact 0.0.
    pred_b2 = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [9.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    loss_b2 = bond_loss(pred_b2, target, resolved, src, dst, bond_mask)
    assert loss_b2.shape == (2,) and loss_b2.dtype == torch.float32
    torch.testing.assert_close(loss_b2, torch.tensor([0.25, 0.0]), atol=1e-5, rtol=1e-5)
    loss_b2.sum().backward()
    assert pred_b2.grad is not None and torch.isfinite(pred_b2.grad).all()
    assert float(pred_b2.grad[0, 1, 0]) > 0.0
    assert torch.equal(pred_b2.grad[1], torch.zeros_like(pred_b2.grad[1]))

    # Broadcast B=2 base tensors to N=4 rollouts.
    pred_n4 = pred_b2.detach().repeat_interleave(2, dim=0)
    loss_n4 = bond_loss(pred_n4, target, resolved, src, dst, bond_mask)
    torch.testing.assert_close(loss_n4, torch.tensor([0.25, 0.25, 0.0, 0.0]), atol=1e-5, rtol=1e-5)

    # E_atom == 0 (Review Focus #5) returns finite fp32 zero still connected to pred.
    pred_empty = torch.zeros(2, 3, 3, dtype=torch.bfloat16, requires_grad=True)
    empty_idx = torch.zeros(2, 0, dtype=torch.long)
    empty_mask = torch.zeros(2, 0, dtype=torch.bool)
    loss_empty = bond_loss(pred_empty, target, resolved, empty_idx, empty_idx, empty_mask)
    assert loss_empty.shape == (2,) and loss_empty.dtype == torch.float32
    assert torch.equal(loss_empty, torch.zeros(2))
    loss_empty.sum().backward()
    assert pred_empty.grad is not None and torch.isfinite(pred_empty.grad).all()
    assert torch.equal(pred_empty.grad, torch.zeros_like(pred_empty))

    # A == 0 also returns finite fp32 zero still connected to pred.
    pred_zero_a = torch.zeros(2, 0, 3, dtype=torch.bfloat16, requires_grad=True)
    target_zero_a = torch.zeros(2, 0, 3, dtype=torch.float32)
    res_zero_a = torch.zeros(2, 0, dtype=torch.bool)
    loss_zero_a = bond_loss(pred_zero_a, target_zero_a, res_zero_a, src, dst, bond_mask)
    assert loss_zero_a.shape == (2,) and loss_zero_a.dtype == torch.float32
    assert torch.equal(loss_zero_a, torch.zeros(2))
    loss_zero_a.sum().backward()
    assert pred_zero_a.grad is not None and pred_zero_a.grad.shape == (2, 0, 3)


def test_bond_loss_ignores_nonfinite_coords_on_masked_edges() -> None:
    target = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [float("nan"), float("inf"), 0.0]]],
        dtype=torch.float32,
    )
    pred = torch.tensor(
        [[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [float("inf"), float("nan"), 0.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    resolved = torch.tensor([[True, True, False]])
    src = torch.tensor([[0, 0, 0]], dtype=torch.long)
    dst = torch.tensor([[1, 2, 2]], dtype=torch.long)
    bond_mask = torch.tensor([[True, True, False]])

    loss = bond_loss(pred, target, resolved, src, dst, bond_mask)
    assert torch.isfinite(loss).all()
    torch.testing.assert_close(loss, torch.tensor([0.25]), atol=1e-5, rtol=1e-5)
    loss.sum().backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert torch.equal(pred.grad[0, 2], torch.zeros(3))


def test_loss_weights_v1_defaults() -> None:
    w = LossWeights()
    assert (w.bond, w.interface_mse, w.protein_mse, w.dna_mse, w.rna_mse, w.ligand_mse) == (
        0.0,
        0.0,
        1.0,
        5.0,
        5.0,
        10.0,
    )


def test_modality_atom_weights_and_interface_mse_monomer_fallback() -> None:
    """Modality weights, tiled interface_atom_mask, multimer interface MSE, monomer fallback."""
    mol_type = torch.tensor(
        [[MolType.PROTEIN, MolType.DNA, MolType.RNA, MolType.LIGAND]], dtype=torch.int8
    )
    atom_to_token = torch.tensor([[0, 0, 1, 2, 3, 3]], dtype=torch.long)
    coord_mask = torch.tensor([[True, False, True, True, True, False]])
    w = modality_atom_weights(mol_type, atom_to_token, coord_mask)
    assert w.dtype == torch.float32
    torch.testing.assert_close(w, torch.tensor([[1.0, 0.0, 5.0, 5.0, 10.0, 0.0]]))

    # Broadcast (B=1, ...) base tensors to N=2 rows, plus custom weights.
    coord_mask_n2 = torch.tensor(
        [[True, True, True, True, True, True], [True, False, True, False, True, True]]
    )
    w_n2 = modality_atom_weights(
        mol_type,
        atom_to_token,
        coord_mask_n2,
        protein_weight=2.0,
        dna_weight=3.0,
        rna_weight=4.0,
        ligand_weight=8.0,
    )
    torch.testing.assert_close(
        w_n2,
        torch.tensor([[2.0, 2.0, 3.0, 4.0, 8.0, 8.0], [2.0, 0.0, 3.0, 0.0, 8.0, 8.0]]),
    )

    # Empty atom axis returns empty fp32 tensor; out-of-range active mol_type raises ValueError.
    empty = modality_atom_weights(mol_type, torch.zeros(1, 0, dtype=torch.long), torch.zeros(1, 0))
    assert empty.shape == (1, 0) and empty.dtype == torch.float32
    with pytest.raises(ValueError, match="mol_type"):
        modality_atom_weights(
            torch.tensor([[4, 0, 0, 0]], dtype=torch.int8), atom_to_token, coord_mask
        )
    # Invalid mol_type on masked-out padding atom is safely ignored and zeroed.
    w_masked_bad = modality_atom_weights(
        torch.tensor([[0, 99, 0, 0]], dtype=torch.int8),
        torch.tensor([[0, 1]], dtype=torch.long),
        torch.tensor([[True, False]]),
    )
    torch.testing.assert_close(w_masked_bad, torch.tensor([[1.0, 0.0]]))

    # interface_atom_mask: chain 0 atoms 0..4, chain 1 atoms 5..9; only atoms 4 and 5 are < 10 Å
    # across chains (distance 6.0 Å). Atom 6 is at exact cutoff 10.0 Å from atom 4 -> False.
    # Invalid atom 7 at distance 1.0 Å from atom 0 -> False.
    coords = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [10.0, 0.0, 0.0],
                [16.0, 0.0, 0.0],  # 6.0 Å from atom 4
                [20.0, 0.0, 0.0],  # 10.0 Å from atom 4 (strict < cutoff)
                [0.5, 0.0, 0.0],  # invalid, close to atom 0
                [40.0, 0.0, 0.0],
                [41.0, 0.0, 0.0],
            ],
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 3.0, 0.0],
                [1.0, 3.0, 0.0],
                [2.0, 3.0, 0.0],
                [3.0, 3.0, 0.0],
                [4.0, 3.0, 0.0],
                [5.0, 3.0, 0.0],
            ],
        ],
        dtype=torch.float32,
    )
    asym_id = torch.tensor([[0, 1], [0, 0]], dtype=torch.long)  # row 1 is a single-chain monomer
    a2t = torch.tensor(
        [[0, 0, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.long
    )
    valid = torch.tensor(
        [
            [True, True, True, True, True, True, True, False, True, True],
            [True] * 10,
        ]
    )
    expected_if = torch.tensor(
        [
            [False, False, False, False, True, True, False, False, False, False],
            [False] * 10,
        ]
    )
    if_large_tile = interface_atom_mask(coords, asym_id, a2t, valid, cutoff=10.0, tile=2048)
    if_small_tile = interface_atom_mask(coords, asym_id, a2t, valid, cutoff=10.0, tile=2)
    assert if_large_tile.dtype == torch.bool
    assert torch.equal(if_large_tile, expected_if)
    assert torch.equal(if_small_tile, expected_if)

    # Invalid tile / cutoff rejected.
    with pytest.raises(ValueError, match="tile"):
        interface_atom_mask(coords, asym_id, a2t, valid, tile=0)
    for bad_cutoff in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cutoff"):
            interface_atom_mask(coords, asym_id, a2t, valid, cutoff=bad_cutoff)

    # Broadcast base (B=2, ...) metadata onto N=4 rollout coords.
    coords_n4 = coords.repeat_interleave(2, dim=0)
    if_n4 = interface_atom_mask(coords_n4, asym_id, a2t, valid, cutoff=10.0, tile=3)
    assert torch.equal(if_n4, expected_if.repeat_interleave(2, dim=0))

    # diffusion_mse with interface_weight=2.0:
    # Row 0 (multimer): matches base + 2.0 * interface_mse under the single global alignment.
    # Row 1 (monomer, all-False interface_mask): exact base with finite gradients (Review Focus #4).
    g = torch.Generator().manual_seed(17)
    pred_base = coords + 0.7 * torch.randn(coords.shape, generator=g)
    weights = valid.float()
    weights[0, 5] = 10.0  # ligand interface atom gets higher weight in both base and interface MSE
    p_base = pred_base.clone().requires_grad_(True)
    loss_base = diffusion_mse(p_base, coords, weights)
    loss_base.sum().backward()

    p_if = pred_base.clone().requires_grad_(True)
    loss_if = diffusion_mse(
        p_if, coords, weights, interface_mask=if_large_tile, interface_weight=2.0
    )
    assert torch.isfinite(loss_if).all()
    assert float(loss_if[0].detach()) > float(loss_base[0].detach()) + 1e-4
    assert torch.equal(loss_if[1], loss_base[1])

    # Explicit verification of row 0's global alignment + weighted interface MSE.
    from oplm.fold.diffusion import weighted_rigid_align

    aligned = weighted_rigid_align(coords[:1], pred_base[:1].detach(), weights[:1]).detach()
    err0 = ((pred_base[:1] - aligned) ** 2).sum(-1)
    w_if0 = weights[:1] * if_large_tile[:1].float()
    expected_row0 = loss_base[0].detach() + 2.0 * (err0 * w_if0).sum(-1) / (3.0 * w_if0.sum(-1))
    torch.testing.assert_close(loss_if[:1], expected_row0, atol=1e-5, rtol=1e-5)

    loss_if.sum().backward()
    assert p_if.grad is not None and torch.isfinite(p_if.grad).all()
    assert p_base.grad is not None
    torch.testing.assert_close(p_if.grad[1], p_base.grad[1])

    # Broadcasting (B=2, A) interface_mask onto N=4 rollouts works; negative weight raises.
    loss_if_n4 = diffusion_mse(
        pred_base.repeat_interleave(2, dim=0),
        coords.repeat_interleave(2, dim=0),
        weights.repeat_interleave(2, dim=0),
        interface_mask=if_large_tile,
        interface_weight=2.0,
    )
    torch.testing.assert_close(loss_if_n4, loss_if.detach().repeat_interleave(2))
    for bad_weight in (-0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="interface_weight"):
            diffusion_mse(pred_base, coords, weights, interface_weight=bad_weight)


def test_smooth_lddt_and_plddt_use_30A_cutoff_for_nucleic_acids_and_15A_for_protein() -> None:
    """Two atoms 22 Å apart are ignored for PROTEIN/LIGAND (15 Å) and scored for DNA/RNA (30 Å)."""
    target = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [22.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [22.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [22.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [22.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    # Perturb atom 1 by +3 Å so d_pred = 25 Å, |Δd| = 3.0 Å.
    pred = target.clone()
    pred[:, 1, 0] = 25.0
    mask = torch.ones(4, 2, dtype=torch.bool)
    mol_types = torch.tensor(
        [
            [MolType.PROTEIN, MolType.PROTEIN],
            [MolType.DNA, MolType.DNA],
            [MolType.RNA, MolType.RNA],
            [MolType.LIGAND, MolType.LIGAND],
        ],
        dtype=torch.int8,
    )
    p_s = pred.clone().requires_grad_(True)
    s_loss = smooth_lddt(p_s, target, mask, tile=1, atom_mol_type=mol_types)
    s_loss.sum().backward()
    expected_eps = sum(torch.sigmoid(torch.tensor(t - 3.0)) for t in (0.5, 1.0, 2.0, 4.0)) / 4.0
    expected_na = 1.0 - expected_eps
    torch.testing.assert_close(s_loss[0], torch.tensor(1.0))  # PROTEIN: no pair < 15 Å
    torch.testing.assert_close(s_loss[1], expected_na, atol=1e-5, rtol=1e-5)  # DNA: < 30 Å
    torch.testing.assert_close(s_loss[2], expected_na, atol=1e-5, rtol=1e-5)  # RNA: < 30 Å
    torch.testing.assert_close(s_loss[3], torch.tensor(1.0))  # LIGAND: no pair < 15 Å
    assert p_s.grad is not None
    assert torch.equal(p_s.grad[0], torch.zeros_like(p_s.grad[0]))
    assert torch.equal(p_s.grad[3], torch.zeros_like(p_s.grad[3]))
    assert float(p_s.grad[1].abs().sum()) > 0.0
    assert float(p_s.grad[2].abs().sum()) > 0.0

    # Mixed DNA + PROTEIN pair 22 Å apart: DNA row scores the pair (30 Å); PROTEIN row does not.
    mixed_mol = torch.tensor([[MolType.DNA, MolType.PROTEIN]], dtype=torch.int8)
    p_mix = pred[:1].clone().requires_grad_(True)
    s_mix_1 = smooth_lddt(p_mix, target[:1], mask[:1], tile=1, atom_mol_type=mixed_mol)
    s_mix_full = smooth_lddt(pred[:1], target[:1], mask[:1], tile=2048, atom_mol_type=mixed_mol)
    torch.testing.assert_close(s_mix_1, expected_na.expand(1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_mix_full, s_mix_1, atol=1e-6, rtol=1e-6)

    # Broadcast atom_mol_type (B=1) to N=2 rollouts.
    s_bcast = smooth_lddt(pred[:2], target[:2], mask[:2], atom_mol_type=mixed_mol)
    torch.testing.assert_close(s_bcast, expected_na.expand(2), atol=1e-5, rtol=1e-5)

    # plddt_loss on the same 22 Å mixed DNA/PROTEIN pair:
    # DNA atom 0 sees center atom 1 at 22 Å (|Δd|=3.0 Å -> passes 4.0 Å -> lDDT=0.25 -> bin 2).
    # PROTEIN atom 1 sees nothing under 15 Å -> masked out (zero gradient).
    torch.manual_seed(11)
    logits = torch.randn(1, 2, 10, requires_grad=True)
    rep_idx = torch.tensor([[0, 1]], dtype=torch.long)
    tok_mask = torch.ones(1, 2, dtype=torch.bool)
    p_loss = plddt_loss(
        logits, pred[:1], target[:1], mask[:1], mask[:1], tok_mask, rep_idx, atom_mol_type=mixed_mol
    )
    expected_ce = F.cross_entropy(logits.detach()[0, 0:1], torch.tensor([2]))
    torch.testing.assert_close(p_loss, expected_ce.expand(1), atol=1e-5, rtol=1e-5)
    p_loss.sum().backward()
    assert logits.grad is not None
    assert float(logits.grad[0, 0].abs().sum()) > 0.0
    assert torch.equal(logits.grad[0, 1], torch.zeros_like(logits.grad[0, 1]))

    # All-PROTEIN pair 22 Å apart has no scored neighbors -> exact 0.0 loss and zero grad.
    logits_prot = logits.detach().clone().requires_grad_(True)
    p_prot = plddt_loss(
        logits_prot,
        pred[:1],
        target[:1],
        mask[:1],
        mask[:1],
        tok_mask,
        rep_idx,
        atom_mol_type=mol_types[:1],
    )
    torch.testing.assert_close(p_prot, torch.zeros(1))
    p_prot.sum().backward()
    assert logits_prot.grad is not None and torch.equal(
        logits_prot.grad, torch.zeros_like(logits_prot.grad)
    )


def test_pae_loss_and_plddt_loss_handle_single_atom_ion_with_frame_valid_false() -> None:
    """Review Focus #3: ion frame row is masked while column j scores center_atom_idx=3."""
    # Token 0: protein with valid non-collinear frame (atoms 0=N, 1=CA, 2=C), center=1.
    # Token 1: single-atom ion with frame_valid=False, frame_atom_idx=[0,0,0], center_atom_idx=3.
    target = torch.tensor(
        [
            [
                [-1.4, 0.0, 0.0],  # atom 0 (N)
                [0.0, 0.0, 0.0],  # atom 1 (CA)
                [0.5, 1.4, 0.0],  # atom 2 (C)
                [8.0, 0.0, 0.0],  # atom 3 (ion)
            ]
        ],
        dtype=torch.float32,
    )
    # Keep protein frame atoms identical; shift ion atom 3 by +10 Å so PAE(0, 1) == 10.0 Å
    # (if PAE mistakenly read fidx[1, 1] == 0, PAE(0, 1) would be 0.0 Å).
    pred = target.clone()
    pred[0, 3] = torch.tensor([18.0, 0.0, 0.0])

    resolved = torch.ones(1, 4, dtype=torch.bool)
    atom_mask = torch.ones(1, 4, dtype=torch.bool)
    token_mask = torch.ones(1, 2, dtype=torch.bool)
    frame_atom_idx = torch.tensor([[[0, 1, 2], [0, 0, 0]]], dtype=torch.long)
    frame_valid = torch.tensor([[True, False]])
    center_atom_idx = torch.tensor([[1, 3]], dtype=torch.long)

    # Check express_in_frames with explicit target_points distinct from frame centers.
    frames, centers, ok = token_frames(target, frame_atom_idx, resolved, token_mask & frame_valid)
    assert ok.tolist() == [[True, False]]
    pts = torch.gather(target, 1, center_atom_idx[..., None].expand(-1, -1, 3))
    in_frame = express_in_frames(frames, centers, pts)
    torch.testing.assert_close(in_frame[0, 0, 1].norm(), torch.tensor(8.0), atol=1e-4, rtol=1e-4)

    # BINS=8, MAX_DIST=32.0 -> 4.0 Å per bin:
    # pair (0, 0): error 0.0 Å -> bin 0
    # pair (0, 1): error 10.0 Å -> bin floor(10 * 8 / 32) = 2
    torch.manual_seed(19)
    logits = torch.randn(1, 2, 2, BINS, requires_grad=True)
    loss = pae_loss(
        logits,
        pred,
        target,
        resolved,
        token_mask,
        frame_atom_idx,
        max_dist=MAX_DIST,
        frame_valid=frame_valid,
        center_atom_idx=center_atom_idx,
    )
    expected_ce = 0.5 * (
        F.cross_entropy(logits.detach()[0, 0, 0:1], torch.tensor([0]))
        + F.cross_entropy(logits.detach()[0, 0, 1:2], torch.tensor([2]))
    )
    torch.testing.assert_close(loss, expected_ce.expand(1), atol=1e-5, rtol=1e-5)
    loss.sum().backward()
    assert logits.grad is not None
    assert torch.equal(logits.grad[0, 1], torch.zeros_like(logits.grad[0, 1]))
    assert float(logits.grad[0, 0, 1].abs().sum()) > 0.0

    # Perturbing ion logit row 1 leaves loss identical; perturbing (0, 1) moves the loss.
    bumped_row1 = logits.detach().clone()
    bumped_row1[0, 1, :, 0] += 10.0
    loss_row1 = pae_loss(
        bumped_row1,
        pred,
        target,
        resolved,
        token_mask,
        frame_atom_idx,
        max_dist=MAX_DIST,
        frame_valid=frame_valid,
        center_atom_idx=center_atom_idx,
    )
    torch.testing.assert_close(loss_row1, loss.detach())

    # Broadcast frame_valid and center_atom_idx from B=1 to N=2.
    loss_n2 = pae_loss(
        logits.detach().repeat(2, 1, 1, 1),
        pred.repeat(2, 1, 1),
        target,
        resolved,
        token_mask,
        frame_atom_idx,
        max_dist=MAX_DIST,
        frame_valid=frame_valid,
        center_atom_idx=center_atom_idx,
    )
    torch.testing.assert_close(loss_n2, loss.detach().repeat(2), atol=1e-5, rtol=1e-5)

    # plddt_loss using center_atom_idx=[1, 3] scores atom 3 against atom 1 (8 Å -> 18 Å, |Δd|=10 Å
    # -> lDDT=0.0 -> bin 0), while protein atoms 0..2 match each other (1.0 -> bin 9) except
    # penalized by atom 3 (18 Å vs 8 Å -> 0/4 on that neighbor).
    plddt_logits = torch.randn(1, 4, 10, requires_grad=True)
    p_loss = plddt_loss(
        plddt_logits, pred, target, resolved, atom_mask, token_mask, center_atom_idx
    )
    # Atom 3 has 1 neighbor (center atom 1 at 8.0 Å, Δ=10.0 Å) -> lDDT 0.0 -> bin 0.
    # Atom 1 has 1 neighbor (center atom 3 at 8.0 Å, Δ=10.0 Å; own center excluded) -> bin 0.
    # Atoms 0, 2 have 2 neighbors (center 1 unchanged=1.0, center 3 shifted=0.0) -> lDDT 0.5, bin 5.
    expected_bins = torch.tensor([5, 0, 5, 0], dtype=torch.long)
    expected_plddt = F.cross_entropy(plddt_logits.detach()[0], expected_bins)
    torch.testing.assert_close(p_loss, expected_plddt.expand(1), atol=1e-5, rtol=1e-5)


def test_enantiomer_reflection_penalized_by_chiral_losses_and_invariant_for_distance_losses(
    batch: FoldBatch,
) -> None:
    """Mirror reflection (det = -1) is penalized by diffusion_mse and pae_loss (right-handed
    frames), whereas distance-only smooth_lddt, pde_loss, and plddt_loss are O(3)-invariant."""
    f, t = batch.features, batch.targets
    rot = random_rotations(
        2, device=t.coords.device, dtype=t.coords.dtype, generator=torch.Generator().manual_seed(21)
    )
    reflected = torch.einsum(
        "bad,bds->bas", t.coords * torch.tensor([-1.0, 1.0, 1.0]), rot
    ) + torch.tensor([[[7.0, -4.0, 2.0]]])

    # SO(3)-aligned diffusion MSE strictly penalizes the mirror enantiomer of both chiral proteins.
    mse = diffusion_mse(reflected, t.coords, t.resolved.float())
    assert (mse > 1.0).all()

    # Right-handed (N, CA, C) frames invert e3 = e1 x e2 under det = -1, giving high PAE CE.
    zero_bin = torch.zeros(2, f.num_tokens, f.num_tokens, BINS)
    zero_bin[..., 0] = 50.0
    pae = pae_loss(
        zero_bin,
        reflected,
        t.coords,
        t.resolved,
        f.token_mask,
        t.frame_atom_idx,
        max_dist=MAX_DIST,
    )
    assert (pae > 10.0).all()

    # Pairwise-distance-only losses remain O(3)-invariant under mirror reflection.
    torch.testing.assert_close(
        smooth_lddt(reflected, t.coords, t.resolved),
        smooth_lddt(t.coords, t.coords, t.resolved),
        atol=1e-4,
        rtol=0,
    )
    pde = pde_loss(
        zero_bin,
        reflected,
        t.coords,
        t.resolved,
        f.token_mask,
        f.distogram_atom_idx,
        max_dist=MAX_DIST,
    )
    assert (pde < 1e-4).all()
    top_bin = torch.zeros(2, f.num_atoms, 10)
    top_bin[..., -1] = 50.0
    plddt = plddt_loss(
        top_bin,
        reflected,
        t.coords,
        t.resolved,
        f.atom_mask,
        f.token_mask,
        f.distogram_atom_idx,
    )
    assert (plddt < 1e-4).all()


def test_clash_and_losses_import_order_and_loss_weights_clash_validation() -> None:
    import subprocess
    import sys

    from oplm.fold import clash as clash_mod
    from oplm.fold import losses as losses_mod
    from oplm.fold.losses import LossWeights, clash_loss

    assert clash_loss is clash_mod.clash_loss
    assert "clash_loss" in clash_mod.__all__
    assert "clash_loss" in losses_mod.__all__

    # Verify both fresh-interpreter import orders succeed without circular import errors.
    for stmt in (
        "from oplm.fold.losses import LossWeights, clash_loss; import oplm.fold.clash",
        "from oplm.fold.clash import clash_loss, compute_complex_iplddt; import oplm.fold.losses",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", stmt],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Import failed for {stmt!r}: {proc.stderr}"

    assert LossWeights().clash == 0.0
    assert LossWeights(clash=0.25).clash == 0.25
    for bad in (-0.1, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="clash"):
            LossWeights(clash=bad)
