"""Training crops: single-chain helpers and multi-chain atom-budgeted ``crop_complex``.

``crop_complex`` implements AF3/Boltz multi-chain contiguous, spatial, and spatial-interface
cropping while keeping multi-token ligands, glycans, and atom-tokenized modified residues intact
and enforcing a hard atom budget. ``contiguous_crop``, ``spatial_crop``, and ``crop_chain`` are
retained for single-chain callers. Randomness comes from the caller's ``torch.Generator`` so a
resumed run restores the exact same crop.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from oplm.fold.data.vocab import MolType

if TYPE_CHECKING:
    from oplm.fold.data.complex import MolecularComplex

__all__ = ["contiguous_crop", "crop_chain", "crop_complex", "spatial_crop"]


def contiguous_crop(n: int, crop_size: int, generator: torch.Generator) -> np.ndarray:
    """Positions of a random ``crop_size`` window of ``range(n)``, or all of it when it fits.

    Raises:
        ValueError: ``crop_size`` is less than 1.
    """
    if crop_size < 1:
        raise ValueError(f"crop_size must be >= 1; got {crop_size!r}")
    if n <= crop_size:
        return np.arange(n)
    start = int(torch.randint(0, n - crop_size + 1, (1,), generator=generator))
    return np.arange(start, start + crop_size)


def spatial_crop(
    centers: np.ndarray, valid: np.ndarray, crop_size: int, generator: torch.Generator
) -> np.ndarray:
    """Sorted positions of the ``crop_size`` tokens nearest a random resolved center.

    Args:
        centers: ``(n, 3)`` center-atom coordinates.
        valid: ``(n,)`` whether each center atom is resolved.
        crop_size: Tokens to keep; everything when ``n <= crop_size``.
        generator: Draws the center (and the window when no center is resolved).

    Raises:
        ValueError: ``crop_size`` is less than 1.
    """
    if crop_size < 1:
        raise ValueError(f"crop_size must be >= 1; got {crop_size!r}")
    n = centers.shape[0]
    if n <= crop_size:
        return np.arange(n)
    candidates = np.flatnonzero(valid)
    if candidates.size == 0:
        return contiguous_crop(n, crop_size, generator)
    pick = candidates[int(torch.randint(0, candidates.size, (1,), generator=generator))]
    dist = np.linalg.norm(centers - centers[pick], axis=1)
    dist = np.where(valid, dist, np.inf)
    order = np.lexsort((np.arange(n), dist))  # distance, then index
    return np.sort(order[:crop_size])


def crop_chain(
    complex: MolecularComplex,
    chain: int,
    crop_size: int,
    *,
    contiguous_prob: float,
    generator: torch.Generator,
) -> MolecularComplex:
    """Crop chain ``chain`` of ``complex`` to a one-chain complex of at most ``crop_size`` tokens.

    Draws the crop type first (contiguous with probability ``contiguous_prob``, else spatial)
    so the generator sequence is fixed per example.
    """
    tokens = complex.chain_tokens(chain)
    center_atoms = complex.token_center_atom[tokens]
    use_contiguous = bool(torch.rand((), generator=generator) < contiguous_prob)
    if use_contiguous:
        local = contiguous_crop(tokens.size, crop_size, generator)
    else:
        local = spatial_crop(
            complex.atom_coords[center_atoms],
            complex.atom_resolved[center_atoms],
            crop_size,
            generator,
        )
    return complex.select_tokens(tokens[local])


def _validate_crop_complex_args(
    crop_size: int,
    atom_budget: int | None,
    contiguous_prob: float,
    spatial_prob: float,
    interface_prob: float,
    interface_cutoff: float,
    contact_tile: int,
) -> float:
    if isinstance(crop_size, bool) or crop_size < 1:
        raise ValueError(f"crop_size must be >= 1; got {crop_size!r}")
    if atom_budget is not None and (isinstance(atom_budget, bool) or atom_budget < 1):
        raise ValueError(f"atom_budget must be >= 1 or None; got {atom_budget!r}")
    if (
        isinstance(interface_cutoff, bool)
        or not math.isfinite(interface_cutoff)
        or interface_cutoff <= 0.0
    ):
        raise ValueError(f"interface_cutoff must be finite and > 0; got {interface_cutoff!r}")
    if isinstance(contact_tile, bool) or contact_tile < 1:
        raise ValueError(f"contact_tile must be >= 1; got {contact_tile!r}")
    for name, value in (
        ("contiguous_prob", contiguous_prob),
        ("spatial_prob", spatial_prob),
        ("interface_prob", interface_prob),
    ):
        if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and >= 0; got {value!r}")
    total = float(contiguous_prob) + float(spatial_prob) + float(interface_prob)
    if total <= 0.0:
        raise ValueError(
            "crop probabilities (contiguous_prob, spatial_prob, interface_prob) must sum to > 0"
        )
    return total


def _fits(
    n_tok: int,
    n_atoms: int,
    add_tok: int,
    add_atoms: int,
    crop_size: int,
    atom_budget: int | None,
) -> bool:
    return (n_tok + add_tok <= crop_size) and (
        atom_budget is None or n_atoms + add_atoms <= atom_budget
    )


def _build_atomic_units(
    complex: MolecularComplex,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Group tokens sharing ``(asym_id, ref_space_uid)`` so components stay intact.

    Covers multi-token ligands, glycans, and atom-tokenized modified residues while leaving
    standard 1-token polymer residues as singleton units.
    """
    n = complex.num_tokens
    groups: dict[tuple[int, int], list[int]] = {}
    units: list[np.ndarray] = []
    asym = complex.token_asym_id
    atom_start = complex.token_atom_start
    atom_count = complex.token_atom_count
    ref_uid = complex.atom_ref_space_uid
    for i in range(n):
        if int(atom_count[i]) <= 0:
            units.append(np.array([i], dtype=np.int64))
            continue
        key = (int(asym[i]), int(ref_uid[int(atom_start[i])]))
        groups.setdefault(key, []).append(i)
    units.extend(np.asarray(idxs, dtype=np.int64) for idxs in groups.values())
    units.sort(key=lambda u: int(u[0]))
    unit_atoms = np.array([int(atom_count[u].sum()) for u in units], dtype=np.int64)
    token_to_unit = np.empty(n, dtype=np.int64)
    for uid, u in enumerate(units):
        token_to_unit[u] = uid
    return units, unit_atoms, token_to_unit


def _contiguous_select(
    complex: MolecularComplex,
    units: list[np.ndarray],
    unit_atoms: np.ndarray,
    token_to_unit: np.ndarray,
    crop_size: int,
    atom_budget: int | None,
    generator: torch.Generator,
) -> np.ndarray:
    """AF3 SI §2.7 multi-chain contiguous crop respecting atomic units and ``atom_budget``."""
    n_chains = len(complex.chains)
    chain_toks = [complex.chain_tokens(c) for c in range(n_chains)]
    remaining = sum(int(t.size) for t in chain_toks)
    order = torch.randperm(n_chains, generator=generator).tolist()
    selected: list[int] = []
    selected_units: set[int] = set()
    n_tok = 0
    n_atoms = 0
    for chain_idx in order:
        toks = chain_toks[chain_idx]
        chain_len = int(toks.size)
        remaining -= chain_len
        if chain_len == 0 or n_tok >= crop_size:
            continue
        ch = complex.chains[chain_idx]
        is_ligand = (ch.mol_type == int(MolType.LIGAND)) or bool(
            np.all(complex.token_mol_type[toks] == int(MolType.LIGAND))
        )
        if is_ligand:
            seen_local: set[int] = set()
            for tok_idx in toks:
                uid = int(token_to_unit[tok_idx])
                if uid in seen_local or uid in selected_units:
                    continue
                seen_local.add(uid)
                u = units[uid]
                ua = int(unit_atoms[uid])
                if _fits(n_tok, n_atoms, int(u.size), ua, crop_size, atom_budget):
                    selected.extend(u.tolist())
                    selected_units.add(uid)
                    n_tok += int(u.size)
                    n_atoms += ua
            continue

        crop_size_max = min(crop_size - n_tok, chain_len)
        crop_size_min = min(chain_len, max(0, crop_size - (n_tok + remaining)))
        sub_len = int(torch.randint(crop_size_min, crop_size_max + 1, (1,), generator=generator))
        if sub_len == 0:
            continue
        start = int(torch.randint(0, chain_len - sub_len + 1, (1,), generator=generator))
        window = toks[start : start + sub_len]
        seen_local = set()
        chain_added = False
        for tok_idx in window:
            uid = int(token_to_unit[tok_idx])
            if uid in seen_local or uid in selected_units:
                continue
            seen_local.add(uid)
            u = units[uid]
            ua = int(unit_atoms[uid])
            if _fits(n_tok, n_atoms, int(u.size), ua, crop_size, atom_budget):
                selected.extend(u.tolist())
                selected_units.add(uid)
                n_tok += int(u.size)
                n_atoms += ua
                chain_added = True
            elif chain_added:
                break

    if not selected:
        for uid, u in enumerate(units):
            ua = int(unit_atoms[uid])
            if _fits(n_tok, n_atoms, int(u.size), ua, crop_size, atom_budget):
                selected.extend(u.tolist())
                n_tok += int(u.size)
                n_atoms += ua
    if not selected:
        raise ValueError(
            f"{complex.id}: no atomic unit fits crop_size={crop_size} and atom_budget={atom_budget}"
        )
    return np.sort(np.asarray(selected, dtype=np.int64))


def _spatial_select(
    complex: MolecularComplex,
    units: list[np.ndarray],
    unit_atoms: np.ndarray,
    token_to_unit: np.ndarray,
    pick: int,
    crop_size: int,
    atom_budget: int | None,
) -> np.ndarray:
    """Nearest atomic units around ``pick`` within ``crop_size`` and ``atom_budget``."""
    centers = complex.atom_coords[complex.token_center_atom]
    valid = complex.atom_resolved[complex.token_center_atom]
    dist = np.linalg.norm(centers - centers[pick], axis=1)
    dist = np.where(valid, dist, np.inf)
    order = np.lexsort((np.arange(complex.num_tokens), dist))
    selected: list[int] = []
    seen_units: set[int] = set()
    n_tok = 0
    n_atoms = 0
    for tok_idx in order:
        uid = int(token_to_unit[tok_idx])
        if uid in seen_units:
            continue
        seen_units.add(uid)
        u = units[uid]
        ua = int(unit_atoms[uid])
        if _fits(n_tok, n_atoms, int(u.size), ua, crop_size, atom_budget):
            selected.extend(u.tolist())
            n_tok += int(u.size)
            n_atoms += ua
        elif selected:
            break
    if not selected:
        raise ValueError(
            f"{complex.id}: no atomic unit fits crop_size={crop_size} and atom_budget={atom_budget}"
        )
    return np.sort(np.asarray(selected, dtype=np.int64))


def _interface_tokens(
    complex: MolecularComplex, interface_cutoff: float, contact_tile: int
) -> np.ndarray:
    """Tokens participating in an inter-chain contact closer than ``interface_cutoff`` Å."""
    valid = complex.atom_resolved[complex.token_center_atom]
    resolved_idx = np.flatnonzero(valid)
    if resolved_idx.size < 2:
        return np.zeros(0, dtype=np.int64)
    asym = complex.token_asym_id[resolved_idx]
    if bool(np.all(asym == asym[0])):
        return np.zeros(0, dtype=np.int64)
    coords = complex.atom_coords[complex.token_center_atom[resolved_idx]].astype(
        np.float32, copy=False
    )
    cutoff_sq = float(interface_cutoff) * float(interface_cutoff)
    n_res = int(resolved_idx.size)
    is_iface = np.zeros(n_res, dtype=np.bool_)
    for start in range(0, n_res, contact_tile):
        end = min(start + contact_tile, n_res)
        diff = coords[start:end, None, :] - coords[None, :, :]
        dist_sq = np.sum(diff * diff, axis=-1)
        diff_chain = asym[start:end, None] != asym[None, :]
        hits = diff_chain & (dist_sq < cutoff_sq)
        if np.any(hits):
            is_iface[start:end] |= np.any(hits, axis=1)
    return resolved_idx[is_iface]


def crop_complex(
    complex: MolecularComplex,
    crop_size: int,
    *,
    atom_budget: int | None = None,
    contiguous_prob: float = 0.2,
    spatial_prob: float = 0.4,
    interface_prob: float = 0.4,
    interface_cutoff: float = 15.0,
    contact_tile: int = 1024,
    generator: torch.Generator,
) -> MolecularComplex:
    """Crop a multi-chain all-atom complex while keeping components intact and within budgets.

    Draws one mode from ``(contiguous_prob, spatial_prob, interface_prob)`` normalized by their
    sum. Multi-token ligands, glycans, and atom-tokenized modified residues sharing
    ``(asym_id, ref_space_uid)`` are treated as indivisible atomic units. Single-chain complexes
    or complexes with no inter-chain contact below ``interface_cutoff`` fall back cleanly from
    interface mode to spatial mode; complexes with no resolved center fall back from spatial to
    contiguous mode.

    Raises:
        ValueError: Invalid arguments, all-zero crop probabilities, or every atomic unit exceeds
            ``crop_size`` or ``atom_budget``.
    """
    total = _validate_crop_complex_args(
        crop_size,
        atom_budget,
        contiguous_prob,
        spatial_prob,
        interface_prob,
        interface_cutoff,
        contact_tile,
    )
    if complex.num_tokens == 0:
        return complex
    if complex.num_tokens <= crop_size and (
        atom_budget is None or complex.num_atoms <= atom_budget
    ):
        return complex

    units, unit_atoms, token_to_unit = _build_atomic_units(complex)
    u = float(torch.rand((), generator=generator)) * total
    if u < contiguous_prob:
        mode = "contiguous"
    elif interface_prob == 0.0 or u < contiguous_prob + spatial_prob:
        mode = "spatial"
    else:
        mode = "interface"

    def _spatial_or_contiguous() -> np.ndarray:
        candidates = np.flatnonzero(complex.atom_resolved[complex.token_center_atom])
        if candidates.size == 0:
            return _contiguous_select(
                complex, units, unit_atoms, token_to_unit, crop_size, atom_budget, generator
            )
        pick = int(candidates[int(torch.randint(0, candidates.size, (1,), generator=generator))])
        return _spatial_select(
            complex, units, unit_atoms, token_to_unit, pick, crop_size, atom_budget
        )

    if mode == "contiguous":
        chosen = _contiguous_select(
            complex, units, unit_atoms, token_to_unit, crop_size, atom_budget, generator
        )
    elif mode == "spatial" or len(complex.chains) < 2:
        chosen = _spatial_or_contiguous()
    else:
        iface = _interface_tokens(complex, interface_cutoff, contact_tile)
        if iface.size == 0:
            chosen = _spatial_or_contiguous()
        else:
            pick = int(iface[int(torch.randint(0, iface.size, (1,), generator=generator))])
            chosen = _spatial_select(
                complex, units, unit_atoms, token_to_unit, pick, crop_size, atom_budget
            )
    return complex.select_tokens(chosen)
