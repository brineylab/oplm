"""Training losses for the structure head (spec §6.2; addendum §5), checked against Boltz-2.

Every function runs in fp32 with any outer autocast disabled and returns one value per leading
row so the model can weight and reduce; masks are explicit and an empty mask gives a finite zero.
The conventions, recorded here because the oracle code (tests/fold/oracles/) encodes them
implicitly:

- Diffusion MSE: the reference is aligned onto the prediction (AF3 algorithm 28), detached, then
  ``Σ w |x − x_aligned|² / (3 Σ w)``; the EDM weight is ``(σ² + σ_d²) / (σ σ_d)²`` with
  ``σ_d = sigma_data``.
- Smooth lDDT: pairs with reference distance below ``cutoff`` (15 Å, protein), both atoms masked
  in, ``i ≠ j``; ``1 − mean(¼ Σ_{t ∈ {0.5, 1, 2, 4}} sigmoid(t − |Δd|))``.
- Distogram: representative-atom distances bucketized with ``bins − 1`` boundaries evenly spaced
  on ``[min_dist, max_dist]``; masked mean cross-entropy over pairs whose representative atoms are
  both resolved, ``i ≠ j``.
- pLDDT target: per-atom lDDT (thresholds 0.5, 1, 2, 4 Å) against the token CENTER atoms
  (``center_atom_idx``: CA for protein, C1' for NA, self atom for atom-tokenized ligands/ions)
  within ``cutoff`` in the reference, the atom's own center excluded; ``floor(lddt · bins)``
  clamped to the last bin; atoms without a scored neighbour are masked out.
- PAE target: token ``j``'s CA expressed in token ``i``'s (N, CA, C) frame, reference minus
  prediction, Euclidean norm; ``floor(d · bins / max_dist)`` clamped. A frame row is valid when its
  three atoms are resolved and non-collinear in the reference (|cos| < 0.9063, bond norms > 0.01 Å)
  and non-collinear in the prediction; the column needs a resolved CA.
- PDE target: ``|d_ref − d_pred|`` between representative atoms, binned like PAE, both resolved.
- Resolved: two-class cross-entropy per non-padding atom; class 0 means resolved.

Rollout tensors (``pred``, logits) have ``N = B · k`` rows for ``k`` rollouts of each of the
``B`` base examples, in the order ``b · k + j``; base-batch tensors are repeated inside, except by
``diffusion_mse`` and ``smooth_lddt``, which take ``N``-row inputs throughout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from oplm.fold.atoms import intra_token_index
from oplm.fold.clash import clash_loss
from oplm.fold.data.ccd import NUM_RES_TYPES, PROTEIN_RES_TYPES, SYMMETRIC_SWAP_PAIRS
from oplm.fold.data.vocab import MolType
from oplm.fold.diffusion import weighted_rigid_align
from oplm.fold.trunk import fp32_autocast_off

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

__all__ = [
    "LossWeights",
    "bond_loss",
    "clash_loss",
    "diffusion_mse",
    "distogram_loss",
    "edm_weight",
    "express_in_frames",
    "interface_atom_mask",
    "masked_mean",
    "modality_atom_weights",
    "pae_loss",
    "pair_distances",
    "pde_loss",
    "plddt_loss",
    "resolve_symmetric_atoms",
    "resolved_loss",
    "smooth_lddt",
    "token_frames",
]

_LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
_MAX_SYM_SLOT = 16


def _build_symmetry_tables() -> tuple[Tensor, Tensor, Tensor]:
    """Lookup tables keyed by ``(res_type, intra_token_slot)`` for planar C2 swaps."""
    swappable = torch.zeros(NUM_RES_TYPES, _MAX_SYM_SLOT, dtype=torch.bool)
    partner_offset = torch.zeros(NUM_RES_TYPES, _MAX_SYM_SLOT, dtype=torch.long)
    expected = torch.zeros(NUM_RES_TYPES, dtype=torch.long)
    for code, pairs in SYMMETRIC_SWAP_PAIRS.items():
        rt = PROTEIN_RES_TYPES[code]
        expected[rt] = 2 * len(pairs)
        for i_slot, j_slot in pairs:
            swappable[rt, i_slot] = True
            swappable[rt, j_slot] = True
            partner_offset[rt, i_slot] = j_slot - i_slot
            partner_offset[rt, j_slot] = i_slot - j_slot
    return swappable, partner_offset, expected


_SWAPPABLE_SLOT, _PARTNER_OFFSET, _EXPECTED_SWAPPABLE_COUNT = _build_symmetry_tables()


@dataclass(frozen=True)
class LossWeights:
    """Spec §6.2 starting weights; ``pae`` weights the PAE sub-term of the confidence composite."""

    diffusion_mse: float = 4.0
    smooth_lddt: float = 1.0
    distogram: float = 0.03
    confidence: float = 1e-4
    pae: float = 1.0
    bond: float = 0.0
    interaction_site: float = 0.0
    interaction_contact: float = 0.0
    interface_mse: float = 0.0
    protein_mse: float = 1.0
    dna_mse: float = 5.0
    rna_mse: float = 5.0
    ligand_mse: float = 10.0
    clash: float = 0.0

    def __post_init__(self) -> None:
        for name in ("interaction_site", "interaction_contact", "clash"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
                raise ValueError(f"LossWeights.{name} must be finite and >= 0; got {value!r}")


def modality_atom_weights(
    mol_type: Tensor,
    atom_to_token: Tensor,
    coord_mask: Tensor,
    *,
    protein_weight: float = 1.0,
    dna_weight: float = 5.0,
    rna_weight: float = 5.0,
    ligand_weight: float = 10.0,
) -> Tensor:
    """Per-atom fp32 modality weights ``(N, A)``; ``0.0`` where ``~coord_mask``.

    Broadcasts base-batch ``(B, ...)`` ``mol_type`` and ``atom_to_token`` to ``N =
    coord_mask.shape[0]`` and maps ``MolType`` values (0..3) via a 4-element lookup table.
    """
    with fp32_autocast_off(coord_mask.device):
        N, A = coord_mask.shape
        mt, a2t = _match_rows(N, mol_type, atom_to_token)
        if A == 0 or mt.shape[1] == 0:
            return torch.zeros((N, A), dtype=torch.float32, device=coord_mask.device)
        valid = coord_mask.bool()
        safe_a2t = torch.where(valid, a2t.long(), 0)
        atom_mol = mt.long().gather(1, safe_a2t)
        if bool((valid & ((atom_mol < 0) | (atom_mol > 3))).any()):
            raise ValueError("mol_type values for valid atoms must lie in [0, 3]")
        table = coord_mask.new_empty(4, dtype=torch.float32)
        table[int(MolType.PROTEIN)] = protein_weight
        table[int(MolType.DNA)] = dna_weight
        table[int(MolType.RNA)] = rna_weight
        table[int(MolType.LIGAND)] = ligand_weight
        return torch.where(valid, table[atom_mol.clamp(0, 3)], 0.0)


def interface_atom_mask(
    coords: Tensor,
    asym_id: Tensor,
    atom_to_token: Tensor,
    valid_mask: Tensor,
    *,
    cutoff: float = 10.0,
    tile: int = 2048,
) -> Tensor:
    """Boolean ``(N, A)`` mask marking valid atoms within ``< cutoff`` Å of another ``asym_id``.

    Runs under ``torch.no_grad()`` in row tiles over compacted valid atoms (``O(k · tile)`` peak
    memory, zero ``(A, A)`` allocation). Broadcasts base-batch ``(B, ...)`` tensors to
    ``N = coords.shape[0]``.
    """
    if tile < 1:
        raise ValueError(f"tile must be >= 1; got {tile!r}")
    if not math.isfinite(cutoff) or not (cutoff > 0.0):
        raise ValueError(f"cutoff must be finite and > 0; got {cutoff!r}")
    with fp32_autocast_off(coords.device), torch.no_grad():
        N, A, _ = coords.shape
        out = torch.zeros((N, A), dtype=torch.bool, device=coords.device)
        asym, a2t, valid = _match_rows(N, asym_id, atom_to_token, valid_mask)
        if A == 0 or asym.shape[1] == 0:
            return out
        valid_b = valid.bool()
        safe_a2t = torch.where(valid_b, a2t.long(), 0)
        atom_asym = asym.gather(1, safe_a2t)
        cutoff_sq = float(cutoff) * float(cutoff)
        for n in range(N):
            idx = valid_b[n].nonzero(as_tuple=True)[0]
            k = idx.numel()
            if k < 2:
                continue
            asym_c = atom_asym[n, idx]
            if bool(asym_c.min() == asym_c.max()):
                continue
            c = coords[n, idx].float()
            for start in range(0, k, tile):
                end = min(start + tile, k)
                d2 = ((c[start:end, None, :] - c[None, :, :]) ** 2).sum(-1)
                hit = (d2 < cutoff_sq) & (asym_c[start:end, None] != asym_c[None, :])
                out[n, idx[start:end]] = hit.any(dim=-1)
        return out


def edm_weight(sigma: Tensor, sigma_data: float) -> Tensor:
    """``(σ² + σ_d²) / (σ σ_d)²`` per sample."""
    return (sigma.float() ** 2 + sigma_data**2) / (sigma.float() * sigma_data) ** 2


def pair_distances(x: Tensor, eps: float = 1e-8) -> Tensor:
    """``(..., n, 3) -> (..., n, n)`` distances, with a finite gradient at zero distance."""
    return torch.sqrt(((x[..., :, None, :] - x[..., None, :, :]) ** 2).sum(-1) + eps)


def masked_mean(values: Tensor, mask: Tensor, dims: tuple[int, ...]) -> Tensor:
    """Mean of ``values`` over ``dims`` where ``mask``; exactly zero where the mask is empty."""
    m = mask.to(values.dtype)
    return (values * m).sum(dims) / m.sum(dims).clamp(min=1.0)


def _repeat(k: int, *tensors: Tensor) -> tuple[Tensor, ...]:
    return tuple(t.repeat_interleave(k, dim=0) for t in tensors)


def _match_rows(n: int, *tensors: Tensor) -> tuple[Tensor, ...]:
    matched: list[Tensor] = []
    for t in tensors:
        rows = t.shape[0]
        if rows == n:
            matched.append(t)
        elif rows > 0 and n % rows == 0:
            matched.append(t.repeat_interleave(n // rows, dim=0))
        else:
            raise ValueError(f"cannot broadcast leading dim {rows} to {n}")
    return tuple(matched)


def _gather_atoms(values: Tensor, index: Tensor) -> Tensor:
    """``values (N, A, ...)`` at ``index (N, L)`` -> ``(N, L, ...)``."""
    if values.ndim == 2:
        return torch.gather(values, 1, index)
    return torch.gather(values, 1, index[..., None].expand(-1, -1, values.shape[-1]))


def _parse_csr_sym_groups(
    groups: Tensor, offsets: Tensor, num_atoms: int, device: torch.device
) -> list[Tensor]:
    """Validate one CSR ``(groups, offsets)`` tuple and return ``(n_perms, n_atoms)`` tensors."""
    if offsets.numel() % 3 != 0:
        raise ValueError(f"sym_group_offsets length must be a multiple of 3, got {offsets.numel()}")
    if offsets.numel() == 0:
        return []
    groups_dev = groups.reshape(-1).to(device=device, dtype=torch.long)
    total_groups = groups_dev.numel()
    triplets = offsets.detach().cpu().reshape(-1).tolist()
    parsed: list[Tensor] = []
    for i in range(0, len(triplets), 3):
        start, n_atoms, n_perms = int(triplets[i]), int(triplets[i + 1]), int(triplets[i + 2])
        if start < 0 or n_atoms <= 0 or n_perms <= 0:
            raise ValueError(
                f"invalid sym_group triplet (start={start}, n_atoms={n_atoms}, n_perms={n_perms})"
            )
        end = start + n_perms * n_atoms
        if end > total_groups:
            raise ValueError(
                f"sym_group slice [{start}:{end}] exceeds groups length {total_groups}"
            )
        perms = groups_dev[start:end].view(n_perms, n_atoms)
        if bool(((perms < 0) | (perms >= num_atoms)).any()):
            raise ValueError(f"sym_group atom indices must lie in [0, {num_atoms})")
        parsed.append(perms)
    return parsed


def resolve_symmetric_atoms(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    res_type: Tensor,
    token_mask: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor,
    *,
    sym_groups: Sequence[tuple[Tensor, Tensor] | None] | None = None,
) -> Tensor:
    """Resolve planar C2 side-chain (ARG, ASP, GLU, PHE, TYR) and CSR ligand/glycan symmetries.

    Aligns ``target`` onto detached ``pred`` using non-swappable masked atoms (so rigid
    transformations and flipped rotamers do not perturb the frame; falls back to all masked atoms
    when fewer than 3 anchors exist) and independently chooses the minimum-error automorphism for
    each symmetric residue or CSR component. A residue or component may swap only when every atom
    in its permutations is masked-in, preventing a resolved atom from ever being paired with an
    unresolved ``(0, 0, 0)`` coordinate.

    ``sym_groups``, when non-empty, has length ``target.shape[0]`` (broadcast to ``N``) or ``N``,
    with each non-``None`` entry holding ``(groups, offsets)`` CSR tensors of ``(start, n_atoms,
    n_perms)`` triplets.

    Returns a detached ``(N, A, 3)`` fp32 copy of ``target`` in its original coordinate frame.
    """
    with fp32_autocast_off(pred.device), torch.no_grad():
        N, A, _ = pred.shape
        device = pred.device
        t_coords, m_in, r_type, tok_mask, a2t, a_mask = _match_rows(
            N, target, mask, res_type, token_mask, atom_to_token, atom_mask
        )
        t_fp32 = t_coords.float()
        L = r_type.shape[1]

        has_csr = False
        csr_by_sample: list[list[Tensor] | None] = []
        if sym_groups:
            sg_len = len(sym_groups)
            if sg_len not in (target.shape[0], N):
                raise ValueError(
                    f"sym_groups length {sg_len} must match target batch {target.shape[0]} "
                    f"or pred batch {N}"
                )
            if any(entry is not None for entry in sym_groups):
                parsed_entries = [
                    None if entry is None else _parse_csr_sym_groups(entry[0], entry[1], A, device)
                    for entry in sym_groups
                ]
                repeat = 1 if sg_len == N else N // sg_len
                csr_by_sample = [parsed_entries[n // repeat] for n in range(N)]
                has_csr = any(entries for entries in csr_by_sample)

        if A == 0 or L == 0:
            return t_fp32.detach()

        valid_atom = a_mask & tok_mask.gather(1, a2t)
        m = m_in & valid_atom
        slot = intra_token_index(a2t)
        in_range = slot < _MAX_SYM_SLOT
        slot_safe = slot.clamp(max=_MAX_SYM_SLOT - 1)
        atom_res = r_type.gather(1, a2t).clamp(0, NUM_RES_TYPES - 1)

        swappable = _SWAPPABLE_SLOT.to(device)[atom_res, slot_safe] & in_range & valid_atom
        masked_swappable_per_tok = torch.zeros(N, L, dtype=torch.long, device=device).scatter_add_(
            1, a2t, (swappable & m).long()
        )
        expected = _EXPECTED_SWAPPABLE_COUNT.to(device)[r_type.clamp(0, NUM_RES_TYPES - 1)]
        can_swap_tok = tok_mask & (expected > 0) & (masked_swappable_per_tok == expected)

        partner_offset = torch.where(
            swappable, _PARTNER_OFFSET.to(device)[atom_res, slot_safe], torch.zeros_like(slot)
        )
        partner_idx = (torch.arange(A, device=device)[None, :] + partner_offset).clamp(0, A - 1)

        csr_active: list[tuple[int, list[Tensor]]] = []
        if has_csr:
            csr_swappable = torch.zeros(N, A, dtype=torch.bool, device=device)
            for n, entries in enumerate(csr_by_sample):
                if not entries:
                    continue
                active_n: list[Tensor] = []
                for perms in entries:
                    if perms.shape[0] <= 1:
                        continue
                    csr_swappable[n, perms.reshape(-1)] = True
                    if not bool(m[n, perms].all()):
                        continue
                    active_n.append(perms)
                if active_n:
                    csr_active.append((n, active_n))
            anchor_m = m & ~(swappable | csr_swappable)
        else:
            anchor_m = m & ~swappable

        align_w = torch.where(anchor_m.sum(dim=-1, keepdim=True) >= 3, anchor_m, m).float()
        p_fp32 = pred.detach().float()
        t_aligned = weighted_rigid_align(t_fp32, p_fp32, align_w)
        t_aligned_swapped = _gather_atoms(t_aligned, partner_idx)
        t_swapped = _gather_atoms(t_fp32, partner_idx)

        err_keep_atom = ((p_fp32 - t_aligned) ** 2).sum(-1) * swappable.float()
        err_swap_atom = ((p_fp32 - t_aligned_swapped) ** 2).sum(-1) * swappable.float()
        err_keep_tok = torch.zeros(N, L, dtype=torch.float32, device=device).scatter_add_(
            1, a2t, err_keep_atom
        )
        err_swap_tok = torch.zeros(N, L, dtype=torch.float32, device=device).scatter_add_(
            1, a2t, err_swap_atom
        )
        do_swap_tok = can_swap_tok & (err_swap_tok < err_keep_tok)
        do_swap_atom = do_swap_tok.gather(1, a2t) & swappable
        t_out = torch.where(do_swap_atom[..., None], t_swapped, t_fp32)
        for n, active_groups in csr_active:
            for perms in active_groups:
                base_idx = perms[0]
                err = ((p_fp32[n, base_idx][None] - t_aligned[n, perms]) ** 2).sum((-1, -2))
                best = int(torch.argmin(err).item())
                t_out[n, base_idx] = t_fp32[n, perms[best]]
        return t_out.detach()


def bond_loss(
    pred: Tensor,
    target: Tensor,
    resolved: Tensor,
    src: Tensor,
    dst: Tensor,
    bond_mask: Tensor,
) -> Tensor:
    """Per-sample masked MSE between predicted and reference covalent bond lengths ``(N,)``.

    Broadcasts base-batch ``(B, ...)`` tensors to ``N = pred.shape[0]``. Returns a finite fp32
    zero still connected to ``pred`` when ``E == 0``, ``A == 0``, or no valid bond exists.
    """
    with fp32_autocast_off(pred.device):
        N, A, _ = pred.shape
        t_coords, res, s_idx, d_idx, b_mask = _match_rows(N, target, resolved, src, dst, bond_mask)
        zero_hook = pred[:, :0].sum(dim=(1, 2)).float()
        if b_mask.shape[1] == 0 or A == 0:
            return pred.new_zeros((N,), dtype=torch.float32) + zero_hook
        bm = b_mask.bool()
        safe_src = torch.where(bm, s_idx.long(), 0)
        safe_dst = torch.where(bm, d_idx.long(), 0)
        res_bool = res.bool()
        valid = bm & _gather_atoms(res_bool, safe_src) & _gather_atoms(res_bool, safe_dst)
        p_fp32 = pred.float()
        t_fp32 = t_coords.float()
        valid_xyz = valid[..., None]
        p_src = torch.where(valid_xyz, _gather_atoms(p_fp32, safe_src), 0.0)
        p_dst = torch.where(valid_xyz, _gather_atoms(p_fp32, safe_dst), 0.0)
        t_src = torch.where(valid_xyz, _gather_atoms(t_fp32, safe_src), 0.0)
        t_dst = torch.where(valid_xyz, _gather_atoms(t_fp32, safe_dst), 0.0)
        d_pred = torch.sqrt(((p_src - p_dst) ** 2).sum(-1) + 1e-8)
        d_true = torch.sqrt(((t_src - t_dst) ** 2).sum(-1) + 1e-8)
        sq_err = torch.where(valid, (d_pred - d_true) ** 2, torch.zeros_like(d_pred))
        return masked_mean(sq_err, valid, (-1,)) + zero_hook


def diffusion_mse(
    pred: Tensor,
    target: Tensor,
    weights: Tensor,
    *,
    interface_mask: Tensor | None = None,
    interface_weight: float = 0.0,
) -> Tensor:
    """Weighted MSE / 3 per sample after aligning ``target`` onto ``pred`` (detached): ``(N,)``.

    ``pred``, ``target``, and ``weights`` have ``N`` rows; ``interface_mask`` may be ``(B, A)``
    or ``(N, A)`` and adds ``interface_weight * interface_mse`` under the same global alignment
    (contributing exact ``0.0`` where a row has no masked interface weight).
    """
    if not math.isfinite(interface_weight) or not (interface_weight >= 0.0):
        raise ValueError(f"interface_weight must be finite and >= 0; got {interface_weight!r}")
    with fp32_autocast_off(pred.device):
        w = weights.float()
        aligned = weighted_rigid_align(target.float(), pred.detach().float(), w).detach()
        err = ((pred.float() - aligned) ** 2).sum(-1)
        base = (err * w).sum(-1) / (3.0 * w.sum(-1)).clamp(min=1e-5)
        if interface_weight > 0.0 and interface_mask is not None:
            (if_mask,) = _match_rows(pred.shape[0], interface_mask)
            w_if = w * if_mask.float()
            if_denom = w_if.sum(-1)
            if_mse = torch.where(
                if_denom > 0,
                (err * w_if).sum(-1) / (3.0 * if_denom).clamp(min=1e-5),
                torch.zeros_like(base),
            )
            return base + interface_weight * if_mse
        return base


def smooth_lddt(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    cutoff: float = 15.0,
    tile: int = 2048,
    atom_mol_type: Tensor | None = None,
    na_cutoff: float = 30.0,
) -> Tensor:
    """``1 − smooth lDDT`` per sample ``(N,)``; 0 for a sample with fewer than two masked atoms.

    ``pred``, ``target``, and ``mask`` have ``N`` rows; ``atom_mol_type`` may be ``(B, A)`` or
    ``(N, A)`` and selects ``na_cutoff`` (30 Å) for DNA/RNA row atoms and ``cutoff`` (15 Å)
    otherwise. A sample with two or more masked atoms but no pair under its cutoff returns 1.0
    (no gradient either way).

    Masked atoms are compacted per sample and ``< cutoff`` neighbor pairs are discovered in row
    tiles under ``torch.no_grad()`` (``O(k · tile)`` peak), so the autograd graph only
    materializes the sparse 1-D neighbor list rather than a dense ``(k, k)`` distance matrix.
    """
    if tile < 1:
        raise ValueError(f"tile must be >= 1; got {tile!r}")
    with fp32_autocast_off(pred.device):
        mol_all = None if atom_mol_type is None else _match_rows(pred.shape[0], atom_mol_type)[0]
        out = []
        zero_hook = pred[:, :0].sum(dim=(1, 2)).float()
        for n in range(pred.shape[0]):
            idx = mask[n].nonzero(as_tuple=True)[0]
            k = idx.numel()
            if k < 2:
                out.append(pred.new_zeros((), dtype=torch.float32) + zero_hook[n])
                continue
            t_c = target[n, idx].float()
            with torch.no_grad():
                row_cutoff: Tensor | None = None
                if mol_all is not None:
                    mol_c = mol_all[n, idx]
                    is_na = (mol_c == int(MolType.DNA)) | (mol_c == int(MolType.RNA))
                    row_cutoff = torch.where(
                        is_na, t_c.new_tensor(na_cutoff), t_c.new_tensor(cutoff)
                    )
                ii_chunks: list[Tensor] = []
                jj_chunks: list[Tensor] = []
                d_true_chunks: list[Tensor] = []
                col_ids = torch.arange(k, device=pred.device)
                for start in range(0, k, tile):
                    end = min(start + tile, k)
                    row_ids = torch.arange(start, end, device=pred.device)
                    d_tile = torch.sqrt(
                        ((t_c[start:end, None, :] - t_c[None, :, :]) ** 2).sum(-1) + 1e-8
                    )
                    dist_hit = (
                        d_tile < cutoff
                        if row_cutoff is None
                        else d_tile < row_cutoff[start:end, None]
                    )
                    hit = dist_hit & (row_ids[:, None] != col_ids[None, :])
                    ri, cj = hit.nonzero(as_tuple=True)
                    if ri.numel():
                        ii_chunks.append(ri + start)
                        jj_chunks.append(cj)
                        d_true_chunks.append(d_tile[ri, cj])
                ii = torch.cat(ii_chunks) if ii_chunks else None
                jj = torch.cat(jj_chunks) if jj_chunks else None
                d_true = torch.cat(d_true_chunks) if d_true_chunks else None
            if ii is None or jj is None or d_true is None:
                out.append(pred.new_ones((), dtype=torch.float32) + zero_hook[n])
                continue
            p_c = pred[n, idx].float()
            d_pred = torch.sqrt(((p_c[ii] - p_c[jj]) ** 2).sum(-1) + 1e-8)
            diff = (d_true - d_pred).abs()
            eps = sum(
                (torch.sigmoid(t - diff) for t in _LDDT_THRESHOLDS), diff.new_zeros(())
            ) / len(_LDDT_THRESHOLDS)
            out.append(1.0 - eps.sum() / (float(ii.numel()) + 1e-5))
        return torch.stack(out)


def distogram_loss(
    logits: Tensor,
    coords: Tensor,
    resolved: Tensor,
    token_mask: Tensor,
    rep_atom_idx: Tensor,
    *,
    min_dist: float,
    max_dist: float,
) -> Tensor:
    """Masked mean cross-entropy over representative-atom distance bins per example ``(B,)``."""
    with fp32_autocast_off(logits.device):
        B, L, bins = logits.shape[0], logits.shape[1], logits.shape[-1]
        reps = _gather_atoms(coords.float(), rep_atom_idx)
        rep_ok = _gather_atoms(resolved, rep_atom_idx) & token_mask
        boundaries = torch.linspace(min_dist, max_dist, bins - 1, device=logits.device)
        target = torch.bucketize(pair_distances(reps), boundaries)
        mask = rep_ok[:, :, None] & rep_ok[:, None, :]
        mask &= ~torch.eye(L, dtype=torch.bool, device=logits.device)
        ce = F.cross_entropy(logits.float().reshape(-1, bins), target.reshape(-1), reduction="none")
        return masked_mean(ce.reshape(B, L, L), mask, (-1, -2))


def token_frames(
    coords: Tensor, frame_atom_idx: Tensor, atom_valid: Tensor, token_mask: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Per-token frames ``(N, L, 3, 3)`` (rows e1, e2, e3), centers ``(N, L, 3)`` and validity.

    Boltz-2 basis: ``w1 = (N − CA)/|·|``, ``w2 = (C − CA)/|·|``, ``e1 ∝ w1 + w2``, ``e2 ∝ w2 − w1``,
    ``e3 = e1 × e2``. Valid where the token is real, its three atoms are ``atom_valid``,
    ``|cos(N−CA, C−CA)| < 0.9063`` and both bonds are longer than 0.01 Å.
    """
    with fp32_autocast_off(coords.device):
        a, b, c = (_gather_atoms(coords.float(), frame_atom_idx[..., k]) for k in range(3))
        a_ok, b_ok, c_ok = (_gather_atoms(atom_valid, frame_atom_idx[..., k]) for k in range(3))
        v1, v2 = a - b, c - b
        n1, n2 = v1.norm(dim=-1, keepdim=True), v2.norm(dim=-1, keepdim=True)
        w1, w2 = v1 / (n1 + 1e-5), v2 / (n2 + 1e-5)
        e1 = (w1 + w2) / ((w1 + w2).norm(dim=-1, keepdim=True) + 1e-5)
        e2 = (w2 - w1) / ((w2 - w1).norm(dim=-1, keepdim=True) + 1e-5)
        e3 = torch.linalg.cross(e1, e2)
        cos = ((v1 / (n1 + 1e-6)) * (v2 / (n2 + 1e-6))).sum(-1).abs()
        ok = (
            token_mask
            & a_ok
            & b_ok
            & c_ok
            & (cos < 0.9063)
            & (n1[..., 0] > 1e-2)
            & (n2[..., 0] > 1e-2)
        )
        return torch.stack([e1, e2, e3], dim=-2), b, ok


def express_in_frames(
    frames: Tensor, centers: Tensor, target_points: Tensor | None = None
) -> Tensor:
    """Point ``j`` in token ``i``'s frame: ``(N, L, L, 3)`` indexed ``[n, i, j]``.

    ``target_points`` defaults to ``centers`` (scoring token ``j``'s center atom).
    """
    pts = centers if target_points is None else target_points
    d = pts[:, None, :, :] - centers[:, :, None, :]
    return torch.einsum("bijd,bikd->bijk", d, frames)


def _binned_cross_entropy(logits: Tensor, values: Tensor, scale: float) -> Tensor:
    """Cross-entropy of ``floor(values · scale)`` (clamped to the last bin) against ``logits``."""
    bins = logits.shape[-1]
    target = torch.floor(values * scale).long().clamp(min=0, max=bins - 1)
    ce = F.cross_entropy(logits.float().reshape(-1, bins), target.reshape(-1), reduction="none")
    return ce.reshape(values.shape)


def plddt_loss(
    logits: Tensor,
    pred: Tensor,
    target: Tensor,
    resolved: Tensor,
    atom_mask: Tensor,
    token_mask: Tensor,
    rep_atom_idx: Tensor,
    *,
    cutoff: float = 15.0,
    atom_mol_type: Tensor | None = None,
    na_cutoff: float = 30.0,
) -> Tensor:
    """Per-rollout pLDDT cross-entropy ``(N,)`` (per-atom lDDT target, ``bins`` from the logits).

    ``rep_atom_idx`` picks the atom each token is scored against: the model passes
    ``center_atom_idx`` (CA for protein, C1' for NA, self atom for atom-tokenized ligands/ions).
    When ``atom_mol_type`` is given, DNA/RNA row
    atoms use ``na_cutoff`` (30 Å) and all other atoms use ``cutoff`` (15 Å). Target distances
    run under ``torch.no_grad()`` after compacting each row onto its resolved real atoms and valid
    center atoms.
    """
    with fp32_autocast_off(logits.device):
        t_coords, t_res, a_mask, tok, rep_idx = _match_rows(
            pred.shape[0], target, resolved, atom_mask, token_mask, rep_atom_idx
        )
        mol_all = None if atom_mol_type is None else _match_rows(pred.shape[0], atom_mol_type)[0]
        bins = float(logits.shape[-1])
        zero_hook = logits[:, :0].sum(dim=(1, 2)).float()
        out = []
        for n in range(pred.shape[0]):
            with torch.no_grad():
                active_atoms = (t_res[n] & a_mask[n]).nonzero(as_tuple=True)[0]
                rep_ok = t_res[n, rep_idx[n]] & tok[n]
                active_reps = rep_ok.nonzero(as_tuple=True)[0]
                sup_atoms: Tensor | None = None
                lddt: Tensor | None = None
                if active_atoms.numel() > 0 and active_reps.numel() > 0:
                    rep_atom_ids = rep_idx[n, active_reps]
                    t_a = t_coords[n, active_atoms].float()
                    p_a = pred[n, active_atoms].float()
                    t_r = t_coords[n, rep_atom_ids].float()
                    p_r = pred[n, rep_atom_ids].float()
                    d_true = torch.sqrt(((t_a[:, None] - t_r[None, :]) ** 2).sum(-1) + 1e-8)
                    d_pred = torch.sqrt(((p_a[:, None] - p_r[None, :]) ** 2).sum(-1) + 1e-8)
                    own = rep_atom_ids[None, :] == active_atoms[:, None]
                    if mol_all is None:
                        dist_hit = d_true < cutoff
                    else:
                        mol_a = mol_all[n, active_atoms]
                        is_na = (mol_a == int(MolType.DNA)) | (mol_a == int(MolType.RNA))
                        row_cutoff = torch.where(
                            is_na, t_a.new_tensor(na_cutoff), t_a.new_tensor(cutoff)
                        )
                        dist_hit = d_true < row_cutoff[:, None]
                    scored = ~own & dist_hit
                    n_scored = scored.float().sum(-1)
                    sup = n_scored > 0
                    if sup.any():
                        l1 = (d_true[sup] - d_pred[sup]).abs()
                        score = sum((l1 < t).float() for t in _LDDT_THRESHOLDS) / len(
                            _LDDT_THRESHOLDS
                        )
                        # Multiply by the reciprocal: reproduces Boltz-2's binning of exact-edge
                        # lDDT values (reciprocal lands one ulp low); do not revert to division.
                        lddt = (1e-10 + (score * scored[sup]).sum(-1)) * (
                            1.0 / (1e-10 + n_scored[sup])
                        )
                        sup_atoms = active_atoms[sup]
            if sup_atoms is None or lddt is None:
                out.append(logits.new_zeros((), dtype=torch.float32) + zero_hook[n])
                continue
            ce = _binned_cross_entropy(logits[n, sup_atoms], lddt, bins)
            out.append(ce.mean())
        return torch.stack(out)


def pae_loss(
    logits: Tensor,
    pred: Tensor,
    target: Tensor,
    resolved: Tensor,
    token_mask: Tensor,
    frame_atom_idx: Tensor,
    *,
    max_dist: float,
    frame_valid: Tensor | None = None,
    center_atom_idx: Tensor | None = None,
) -> Tensor:
    """Per-rollout PAE cross-entropy ``(N,)`` over valid (frame ``i``, resolved center ``j``) pairs.

    ``frame_valid`` masks out frame rows ``i`` lacking a 3-atom frame (e.g. single-atom ions),
    while ``center_atom_idx`` (defaulting to ``frame_atom_idx[..., 1]``) picks column ``j``'s
    scored atom.
    """
    with fp32_autocast_off(logits.device):
        t_coords, t_res, tok, fidx = _match_rows(
            pred.shape[0], target, resolved, token_mask, frame_atom_idx
        )
        fvalid = None if frame_valid is None else _match_rows(pred.shape[0], frame_valid)[0]
        cidx = None if center_atom_idx is None else _match_rows(pred.shape[0], center_atom_idx)[0]
        frame_tok_mask = tok if fvalid is None else (tok & fvalid.bool())
        true_frames, true_centers, true_ok = token_frames(t_coords, fidx, t_res, frame_tok_mask)
        pred_frames, pred_centers, pred_ok = token_frames(
            pred, fidx, torch.ones_like(t_res), frame_tok_mask
        )
        c_idx = fidx[..., 1] if cidx is None else cidx.long()
        true_pts = _gather_atoms(t_coords.float(), c_idx)
        pred_pts = _gather_atoms(pred.float(), c_idx)
        delta = express_in_frames(true_frames, true_centers, true_pts) - express_in_frames(
            pred_frames, pred_centers, pred_pts
        )
        dist = torch.sqrt((delta**2).sum(-1) + 1e-8)
        ca_ok = _gather_atoms(t_res, c_idx) & tok
        mask = (true_ok & pred_ok)[:, :, None] & ca_ok[:, None, :]
        return masked_mean(
            _binned_cross_entropy(logits, dist, logits.shape[-1] / max_dist), mask, (-1, -2)
        )


def pde_loss(
    logits: Tensor,
    pred: Tensor,
    target: Tensor,
    resolved: Tensor,
    token_mask: Tensor,
    rep_atom_idx: Tensor,
    *,
    max_dist: float,
) -> Tensor:
    """Per-rollout PDE cross-entropy ``(N,)`` over pairs of resolved representative atoms."""
    with fp32_autocast_off(logits.device):
        t_coords, t_res, tok, rep_idx = _match_rows(
            pred.shape[0], target, resolved, token_mask, rep_atom_idx
        )
        rep_ok = _gather_atoms(t_res, rep_idx) & tok
        err = (
            pair_distances(_gather_atoms(t_coords.float(), rep_idx))
            - pair_distances(_gather_atoms(pred.float(), rep_idx))
        ).abs()
        mask = rep_ok[:, :, None] & rep_ok[:, None, :]
        return masked_mean(
            _binned_cross_entropy(logits, err, logits.shape[-1] / max_dist), mask, (-1, -2)
        )


def resolved_loss(logits: Tensor, resolved: Tensor, atom_mask: Tensor) -> Tensor:
    """Per-rollout two-class cross-entropy ``(N,)``; class 0 is "resolved"."""
    with fp32_autocast_off(logits.device):
        res, am = _match_rows(logits.shape[0], resolved, atom_mask)
        ce = F.cross_entropy(
            logits.float().reshape(-1, 2), (~res).long().reshape(-1), reduction="none"
        )
        return masked_mean(ce.reshape(res.shape), am, (-1,))
