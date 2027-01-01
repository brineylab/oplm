"""Pure-PyTorch inter-chain steric clash detection, loss, element symbols, and interface pLDDT.

Standard Bondi (1964) / Mantina et al. (2009) / Alvarez (2013) van der Waals radii (Å) are used
for heavy-atom overlap checks (hydrogen and padding atoms are excluded). Unannotated disulfide
bonds (~2.03 Å) are permitted by checking S–S pairs against ``ss_min_dist`` (1.03 Å) rather than
the van der Waals overlap cutoff. Inter-chain pairs containing a metal atom are checked against
``metal_min_dist`` (1.30 Å) so coordination bonds pass while severe collapses are still flagged.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from oplm.fold.trunk import fp32_autocast_off

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "ELEMENT_SYMBOLS",
    "VDW_RADII",
    "clash_loss",
    "compute_complex_iplddt",
    "compute_has_clash",
    "element_symbol",
]

# IUPAC symbols indexed by atomic number (0 = unknown/padding, 1..118 = H..Og).
ELEMENT_SYMBOLS: tuple[str, ...] = (
    "X",
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra",
    "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)  # fmt: skip

# Bondi (1964) / Mantina et al. (2009) / Alvarez (2013) vdW radii (Å), padded to 128 with 1.70.
VDW_RADII: tuple[float, ...] = (
    1.70,
    1.20, 1.40, 1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54,
    2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88,
    2.75, 2.31, 2.11, 2.00, 2.00, 2.00, 2.00, 2.04, 2.00, 1.63, 1.40, 1.39,
    1.87, 2.11, 1.85, 1.90, 1.85, 2.02,
    3.03, 2.49, 2.19, 2.06, 2.07, 2.09, 2.00, 2.00, 2.00, 1.63, 1.72, 1.58,
    1.93, 2.17, 2.06, 2.06, 1.98, 2.16,
    3.43, 2.68,
    2.40, 2.35, 2.39, 2.29, 2.36, 2.29, 2.33, 2.37, 2.21, 2.29, 2.16, 2.35, 2.27, 2.42, 2.21,
    2.12, 2.17, 2.10, 2.05, 2.00, 2.00, 1.75, 1.66, 1.55, 1.96, 2.02, 2.07, 1.97, 2.02, 2.20,
    3.48, 2.83,
    2.47, 2.45, 2.43, 1.86, 2.46, 2.43, 2.44, 2.45, 2.44, 2.45, 2.45, 2.45, 2.46, 2.46, 2.46,
    2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00,
    1.70, 1.70, 1.70, 1.70, 1.70, 1.70, 1.70, 1.70, 1.70,
)  # fmt: skip

_METAL_ELEMENTS: frozenset[int] = frozenset(
    (
        3,
        4,
        11,
        12,
        13,
        19,
        20,
        *range(21, 31),
        37,
        38,
        *range(39, 49),
        55,
        56,
        *range(57, 72),
        *range(72, 81),
    )
)
_METAL_LOOKUP: tuple[bool, ...] = tuple(z in _METAL_ELEMENTS for z in range(len(VDW_RADII)))


def element_symbol(atomic_number: int) -> str:
    """Return the IUPAC element symbol for ``atomic_number``, or ``"X"`` if unknown."""
    if 1 <= atomic_number < len(ELEMENT_SYMBOLS):
        return ELEMENT_SYMBOLS[atomic_number]
    return "X"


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


def _validate_bond_triplet(
    name: str,
    src: Tensor | None,
    dst: Tensor | None,
    mask: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor] | None:
    given = (src is not None, dst is not None, mask is not None)
    if not any(given):
        return None
    if not all(given):
        raise ValueError(f"{name}_src, {name}_dst, and {name}_mask must all be given or all None")
    assert src is not None and dst is not None and mask is not None
    return src, dst, mask


def _sorted_undirected_keys(src: Tensor, dst: Tensor, mask: Tensor, stride: int) -> Tensor | None:
    valid = mask.bool()
    if not bool(valid.any()):
        return None
    s = src[valid].long()
    d = dst[valid].long()
    in_bounds = (s >= 0) & (s < stride) & (d >= 0) & (d < stride)
    if not bool(in_bounds.any()):
        return None
    s, d = s[in_bounds], d[in_bounds]
    keys = torch.minimum(s, d) * stride + torch.maximum(s, d)
    return torch.sort(keys).values


def _keys_in_sorted(cand_u: Tensor, cand_v: Tensor, sorted_keys: Tensor, stride: int) -> Tensor:
    cand = torch.minimum(cand_u, cand_v) * stride + torch.maximum(cand_u, cand_v)
    pos = torch.searchsorted(sorted_keys, cand)
    clamped = pos.clamp(max=sorted_keys.numel() - 1)
    return (pos < sorted_keys.numel()) & (sorted_keys[clamped] == cand)


def _validate_clash_params(
    overlap_tolerance: float,
    ss_min_dist: float,
    metal_min_dist: float,
    tile: int,
) -> None:
    if (
        isinstance(overlap_tolerance, bool)
        or not math.isfinite(overlap_tolerance)
        or overlap_tolerance < 0.0
    ):
        raise ValueError(f"overlap_tolerance must be finite and >= 0; got {overlap_tolerance!r}")
    if isinstance(ss_min_dist, bool) or not math.isfinite(ss_min_dist) or ss_min_dist <= 0.0:
        raise ValueError(f"ss_min_dist must be finite and > 0; got {ss_min_dist!r}")
    if (
        isinstance(metal_min_dist, bool)
        or not math.isfinite(metal_min_dist)
        or metal_min_dist <= 0.0
    ):
        raise ValueError(f"metal_min_dist must be finite and > 0; got {metal_min_dist!r}")
    if isinstance(tile, bool) or not isinstance(tile, int) or tile < 1:
        raise ValueError(f"tile must be >= 1; got {tile!r}")


def _find_sample_clashes(
    coords_n: Tensor,
    idx: Tensor,
    atom_asym_n: Tensor,
    elem_n: Tensor,
    safe_a2t_n: Tensor,
    vdw_table: Tensor,
    metal_table: Tensor,
    *,
    tol: float,
    ss_t: Tensor,
    metal_t: Tensor,
    atom_bonds_n: tuple[Tensor, Tensor, Tensor] | None,
    tok_bonds_n: tuple[Tensor, Tensor, Tensor] | None,
    stride_a: int,
    stride_l: int,
    tile: int,
    stop_on_first: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Find upper-triangle non-bonded inter-chain clashing heavy-atom pairs for one sample.

    Runs inside ``torch.no_grad()``. Returns ``(idx_i, idx_j, thresh_ij)`` with ``idx_i < idx_j``
    in ``[0, A)`` and fp32 thresholds ``thresh_ij``. When ``stop_on_first`` is ``True``, returns as
    soon as the first tile with any non-bonded clash is found.
    """
    device = coords_n.device
    empty_idx = torch.empty(0, dtype=torch.long, device=device)
    empty_t = torch.empty(0, dtype=torch.float32, device=device)
    k = idx.numel()
    if k < 2:
        return empty_idx, empty_idx, empty_t
    with torch.no_grad():
        asym_c = atom_asym_n[idx]
        if bool(asym_c.min() == asym_c.max()):
            return empty_idx, empty_idx, empty_t
        c = coords_n[idx].float()
        e_c = elem_n[idx]
        r_idx = torch.where(e_c < len(VDW_RADII), e_c, 0)
        r_c = vdw_table[r_idx]
        m_c = metal_table[r_idx]
        tok_c: Tensor | None = None
        keys_loaded = False
        atom_keys: Tensor | None = None
        tok_keys: Tensor | None = None
        ii_chunks: list[Tensor] = []
        jj_chunks: list[Tensor] = []
        t_chunks: list[Tensor] = []

        for i0 in range(0, k, tile):
            i1 = min(i0 + tile, k)
            ci, ai, ei, ri, mi = c[i0:i1], asym_c[i0:i1], e_c[i0:i1], r_c[i0:i1], m_c[i0:i1]
            for j0 in range(i0, k, tile):
                j1 = min(j0 + tile, k)
                cj, aj, ej, rj, mj = (
                    c[j0:j1],
                    asym_c[j0:j1],
                    e_c[j0:j1],
                    r_c[j0:j1],
                    m_c[j0:j1],
                )
                diff_chain = ai[:, None] != aj[None, :]
                if i0 == j0:
                    pos = torch.arange(i1 - i0, device=device)
                    diff_chain = diff_chain & (pos[:, None] < pos[None, :])
                if not bool(diff_chain.any()):
                    continue
                is_ss = (ei[:, None] == 16) & (ej[None, :] == 16)
                is_metal = mi[:, None] | mj[None, :]
                vdw_thresh = (ri[:, None] + rj[None, :] - tol).clamp(0.0)
                thresh = torch.where(is_ss, ss_t, torch.where(is_metal, metal_t, vdw_thresh))
                d2 = ((ci[:, None, :] - cj[None, :, :]) ** 2).sum(-1)
                hit = diff_chain & (d2 < thresh * thresh)
                if not bool(hit.any()):
                    continue
                hi_row, hj_col = hit.nonzero(as_tuple=True)
                gi = hi_row + i0
                gj = hj_col + j0
                if atom_bonds_n is not None or tok_bonds_n is not None:
                    if not keys_loaded:
                        if atom_bonds_n is not None:
                            atom_keys = _sorted_undirected_keys(
                                atom_bonds_n[0], atom_bonds_n[1], atom_bonds_n[2], stride_a
                            )
                        if tok_bonds_n is not None:
                            tok_keys = _sorted_undirected_keys(
                                tok_bonds_n[0], tok_bonds_n[1], tok_bonds_n[2], stride_l
                            )
                            tok_c = safe_a2t_n[idx]
                        keys_loaded = True
                    if atom_keys is not None or tok_keys is not None:
                        bonded = torch.zeros(gi.shape[0], dtype=torch.bool, device=device)
                        if atom_keys is not None:
                            bonded = bonded | _keys_in_sorted(idx[gi], idx[gj], atom_keys, stride_a)
                        if tok_keys is not None and tok_c is not None:
                            bonded = bonded | _keys_in_sorted(
                                tok_c[gi], tok_c[gj], tok_keys, stride_l
                            )
                        keep = ~bonded
                        if not bool(keep.any()):
                            continue
                        hi_row = hi_row[keep]
                        hj_col = hj_col[keep]
                        gi = gi[keep]
                        gj = gj[keep]
                pair_i = idx[gi]
                pair_j = idx[gj]
                pair_t = thresh[hi_row, hj_col]
                if stop_on_first:
                    return pair_i, pair_j, pair_t
                ii_chunks.append(pair_i)
                jj_chunks.append(pair_j)
                t_chunks.append(pair_t)

        if not ii_chunks:
            return empty_idx, empty_idx, empty_t
        idx_i = torch.cat(ii_chunks)
        idx_j = torch.cat(jj_chunks)
        thresh_ij = torch.cat(t_chunks)
        if len(ii_chunks) > 1:
            order = torch.argsort(idx_i * stride_a + idx_j)
            idx_i = idx_i[order]
            idx_j = idx_j[order]
            thresh_ij = thresh_ij[order]
        return idx_i, idx_j, thresh_ij


def compute_has_clash(
    coords: Tensor,
    asym_id: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor,
    ref_element: Tensor,
    *,
    token_bonds_src: Tensor | None = None,
    token_bonds_dst: Tensor | None = None,
    token_bonds_mask: Tensor | None = None,
    atom_bonds_src: Tensor | None = None,
    atom_bonds_dst: Tensor | None = None,
    atom_bonds_mask: Tensor | None = None,
    overlap_tolerance: float = 1.5,
    ss_min_dist: float = 1.03,
    metal_min_dist: float = 1.30,
    tile: int = 1024,
) -> Tensor:
    """Flag samples with any non-bonded inter-chain heavy-atom steric clash ``(N,) bool``.

    Checks upper-triangle tiled pairs of valid heavy atoms (``ref_element > 1``) on distinct
    chains (``asym_id``), avoiding any ``(N, A, A)`` or ``(N, L, L)`` allocation. A pair clashes
    when its distance is strictly below ``max(r_vdw_i + r_vdw_j - overlap_tolerance, 0)``,
    strictly below ``ss_min_dist`` when both atoms are sulfur (``atomic_number == 16``), or
    strictly below ``metal_min_dist`` when either atom is a metal (with ``ss_min_dist`` taking
    precedence for S–S pairs), unless excluded by an explicit masked-in bond in ``atom_bonds_*``
    or ``token_bonds_*`` (undirected). Base-batch ``(B, ...)`` tensors are broadcast to
    ``N = coords.shape[0]``.
    """
    _validate_clash_params(overlap_tolerance, ss_min_dist, metal_min_dist, tile)
    tok_triplet = _validate_bond_triplet(
        "token_bonds", token_bonds_src, token_bonds_dst, token_bonds_mask
    )
    atom_triplet = _validate_bond_triplet(
        "atom_bonds", atom_bonds_src, atom_bonds_dst, atom_bonds_mask
    )
    with fp32_autocast_off(coords.device), torch.no_grad():
        N, A, _ = coords.shape
        device = coords.device
        out = torch.zeros(N, dtype=torch.bool, device=device)
        asym, a2t, valid, elem = _match_rows(N, asym_id, atom_to_token, atom_mask, ref_element)
        L = asym.shape[1]
        tok_bonds = None if tok_triplet is None else _match_rows(N, *tok_triplet)
        atom_bonds = None if atom_triplet is None else _match_rows(N, *atom_triplet)
        if N == 0 or A == 0 or L == 0:
            return out
        elem_l = elem.long()
        valid_heavy = valid.bool() & (elem_l > 1)
        safe_a2t = torch.where(valid_heavy, a2t.long(), 0)
        atom_asym = asym.gather(1, safe_a2t)
        vdw_table = torch.tensor(VDW_RADII, dtype=torch.float32, device=device)
        metal_table = torch.tensor(_METAL_LOOKUP, dtype=torch.bool, device=device)
        ss_t = torch.tensor(float(ss_min_dist), dtype=torch.float32, device=device)
        metal_t = torch.tensor(float(metal_min_dist), dtype=torch.float32, device=device)
        tol = float(overlap_tolerance)
        stride_a = max(A, 1)
        stride_l = max(L, 1)

        for n in range(N):
            idx = valid_heavy[n].nonzero(as_tuple=True)[0]
            atom_bonds_n = (
                None
                if atom_bonds is None
                else (atom_bonds[0][n], atom_bonds[1][n], atom_bonds[2][n])
            )
            tok_bonds_n = (
                None if tok_bonds is None else (tok_bonds[0][n], tok_bonds[1][n], tok_bonds[2][n])
            )
            idx_i, _, _ = _find_sample_clashes(
                coords[n],
                idx,
                atom_asym[n],
                elem_l[n],
                safe_a2t[n],
                vdw_table,
                metal_table,
                tol=tol,
                ss_t=ss_t,
                metal_t=metal_t,
                atom_bonds_n=atom_bonds_n,
                tok_bonds_n=tok_bonds_n,
                stride_a=stride_a,
                stride_l=stride_l,
                tile=tile,
                stop_on_first=True,
            )
            out[n] = idx_i.numel() > 0
        return out


def clash_loss(
    coords: Tensor,
    asym_id: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor,
    ref_element: Tensor,
    *,
    token_bonds_src: Tensor | None = None,
    token_bonds_dst: Tensor | None = None,
    token_bonds_mask: Tensor | None = None,
    atom_bonds_src: Tensor | None = None,
    atom_bonds_dst: Tensor | None = None,
    atom_bonds_mask: Tensor | None = None,
    overlap_tolerance: float = 1.2,
    ss_min_dist: float = 1.03,
    metal_min_dist: float = 1.30,
    sample_mask: Tensor | None = None,
    tile: int = 1024,
) -> Tensor:
    """Per-sample differentiable inter-chain heavy-atom steric clash hinge loss ``(N,) float32``.

    Discovers all upper-triangle non-bonded inter-chain clashing heavy-atom pairs under
    ``torch.no_grad()`` via tiled scans (same element/S–S/metal/bond rules as
    :func:`compute_has_clash`, with default ``overlap_tolerance=1.2`` Å) and evaluates
    ``sum_{(i, j) in C_n} relu(thresh_ij - sqrt(||x_i - x_j||^2 + 1e-8)) / max(N_heavy(n), 1)``
    in fp32 with outer autocast disabled. Rows with ``sample_mask[n] == False`` skip pair
    discovery and return exact ``0.0`` while keeping the output attached to ``coords``.
    Base-batch ``(B, ...)`` tensors are broadcast to ``N = coords.shape[0]``; ``sample_mask``,
    when provided, must have exact shape ``(N,)``.
    """
    _validate_clash_params(overlap_tolerance, ss_min_dist, metal_min_dist, tile)
    tok_triplet = _validate_bond_triplet(
        "token_bonds", token_bonds_src, token_bonds_dst, token_bonds_mask
    )
    atom_triplet = _validate_bond_triplet(
        "atom_bonds", atom_bonds_src, atom_bonds_dst, atom_bonds_mask
    )
    with fp32_autocast_off(coords.device):
        N, A, _ = coords.shape
        device = coords.device
        if sample_mask is not None and sample_mask.shape != (N,):
            raise ValueError(f"sample_mask must have shape ({N},); got {tuple(sample_mask.shape)}")
        zero_hook = coords[:, :0].sum(dim=(1, 2)).float()
        with torch.no_grad():
            asym, a2t, valid, elem = _match_rows(N, asym_id, atom_to_token, atom_mask, ref_element)
            L = asym.shape[1]
            tok_bonds = None if tok_triplet is None else _match_rows(N, *tok_triplet)
            atom_bonds = None if atom_triplet is None else _match_rows(N, *atom_triplet)
            sample_flags = (
                None if sample_mask is None else sample_mask.bool().detach().cpu().tolist()
            )
        if N == 0 or A == 0 or L == 0 or (sample_flags is not None and not any(sample_flags)):
            return coords.new_zeros((N,), dtype=torch.float32) + zero_hook
        with torch.no_grad():
            elem_l = elem.long()
            valid_heavy = valid.bool() & (elem_l > 1)
            safe_a2t = torch.where(valid_heavy, a2t.long(), 0)
            atom_asym = asym.gather(1, safe_a2t)
            vdw_table = torch.tensor(VDW_RADII, dtype=torch.float32, device=device)
            metal_table = torch.tensor(_METAL_LOOKUP, dtype=torch.bool, device=device)
            ss_t = torch.tensor(float(ss_min_dist), dtype=torch.float32, device=device)
            metal_t = torch.tensor(float(metal_min_dist), dtype=torch.float32, device=device)
            tol = float(overlap_tolerance)
            stride_a = max(A, 1)
            stride_l = max(L, 1)

        out: list[Tensor] = []
        for n in range(N):
            if sample_flags is not None and not sample_flags[n]:
                out.append(coords.new_zeros((), dtype=torch.float32) + zero_hook[n])
                continue
            idx = valid_heavy[n].nonzero(as_tuple=True)[0]
            atom_bonds_n = (
                None
                if atom_bonds is None
                else (atom_bonds[0][n], atom_bonds[1][n], atom_bonds[2][n])
            )
            tok_bonds_n = (
                None if tok_bonds is None else (tok_bonds[0][n], tok_bonds[1][n], tok_bonds[2][n])
            )
            idx_i, idx_j, thresh_ij = _find_sample_clashes(
                coords[n],
                idx,
                atom_asym[n],
                elem_l[n],
                safe_a2t[n],
                vdw_table,
                metal_table,
                tol=tol,
                ss_t=ss_t,
                metal_t=metal_t,
                atom_bonds_n=atom_bonds_n,
                tok_bonds_n=tok_bonds_n,
                stride_a=stride_a,
                stride_l=stride_l,
                tile=tile,
                stop_on_first=False,
            )
            if idx_i.numel() == 0:
                out.append(coords.new_zeros((), dtype=torch.float32) + zero_hook[n])
                continue
            p_i = coords[n, idx_i].float()
            p_j = coords[n, idx_j].float()
            d = torch.sqrt(((p_i - p_j) ** 2).sum(-1) + 1e-8)
            out.append(F.relu(thresh_ij - d).sum() / float(max(idx.numel(), 1)) + zero_hook[n])
        return torch.stack(out)


def compute_complex_iplddt(
    plddt_per_atom: Tensor,
    coords: Tensor,
    asym_id: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor,
    *,
    cutoff: float = 10.0,
    tile: int = 1024,
) -> Tensor:
    """Mean ``plddt_per_atom`` over inter-chain interface atoms ``(N,) float32``.

    Reuses :func:`oplm.fold.losses.interface_atom_mask`; returns ``0.0`` when a sample has no
    interface atoms (e.g. a monomer or all-padded row).
    """
    from oplm.fold.losses import interface_atom_mask

    with fp32_autocast_off(coords.device), torch.no_grad():
        iface = interface_atom_mask(
            coords, asym_id, atom_to_token, atom_mask, cutoff=cutoff, tile=tile
        )
        m = iface.float()
        vals = torch.where(iface, plddt_per_atom.float(), 0.0)
        return vals.sum(-1) / m.sum(-1).clamp(min=1.0)
