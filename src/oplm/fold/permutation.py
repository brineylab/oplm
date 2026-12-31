"""Uncropped homomer reference metadata for chain-permutation alignment."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from oplm.fold.trunk import fp32_autocast_off

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from oplm.fold.data.complex import MolecularComplex

__all__ = [
    "HomomerChainRef",
    "HomomerReference",
    "align_chain_permutations",
    "build_homomer_reference",
    "linear_sum_assignment",
]


@dataclass
class HomomerChainRef:
    """Uncropped ground-truth atom references across all physical copies of one homomer chain."""

    entity_id: int
    orig_copy: int
    num_copies: int
    crop_atom_indices: Tensor  # (A_r,) long
    copy_coords: Tensor  # (K, A_r, 3) float32
    copy_resolved: Tensor  # (K, A_r) bool
    copy_plddt: Tensor  # (K, A_r) float32

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> HomomerChainRef:
        """Return a copy with every tensor on ``device``."""
        return HomomerChainRef(
            entity_id=self.entity_id,
            orig_copy=self.orig_copy,
            num_copies=self.num_copies,
            crop_atom_indices=self.crop_atom_indices.to(device, non_blocking=non_blocking),
            copy_coords=self.copy_coords.to(device, non_blocking=non_blocking),
            copy_resolved=self.copy_resolved.to(device, non_blocking=non_blocking),
            copy_plddt=self.copy_plddt.to(device, non_blocking=non_blocking),
        )

    def pin_memory(self) -> HomomerChainRef:
        """Return a copy with every tensor in pinned host memory."""
        return HomomerChainRef(
            entity_id=self.entity_id,
            orig_copy=self.orig_copy,
            num_copies=self.num_copies,
            crop_atom_indices=self.crop_atom_indices.pin_memory(),
            copy_coords=self.copy_coords.pin_memory(),
            copy_resolved=self.copy_resolved.pin_memory(),
            copy_plddt=self.copy_plddt.pin_memory(),
        )

    def __getstate__(
        self,
    ) -> tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.entity_id,
            self.orig_copy,
            self.num_copies,
            self.crop_atom_indices.detach().cpu().contiguous().numpy(),
            self.copy_coords.detach().cpu().contiguous().numpy(),
            self.copy_resolved.detach().cpu().contiguous().numpy(),
            self.copy_plddt.detach().cpu().contiguous().numpy(),
        )

    def __setstate__(
        self,
        state: tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        (
            self.entity_id,
            self.orig_copy,
            self.num_copies,
            crop_idx,
            coords,
            resolved,
            plddt,
        ) = state
        self.crop_atom_indices = torch.from_numpy(crop_idx)
        self.copy_coords = torch.from_numpy(coords)
        self.copy_resolved = torch.from_numpy(resolved)
        self.copy_plddt = torch.from_numpy(plddt)


@dataclass
class HomomerReference:
    """Per-example homomer reference bundle stored on :class:`FoldTargets`."""

    chains: list[HomomerChainRef]

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> HomomerReference:
        """Return a copy with every chain reference on ``device``."""
        return HomomerReference(
            chains=[ch.to(device, non_blocking=non_blocking) for ch in self.chains]
        )

    def pin_memory(self) -> HomomerReference:
        """Return a copy with every chain reference in pinned host memory."""
        return HomomerReference(chains=[ch.pin_memory() for ch in self.chains])


@dataclass(frozen=True)
class _IndexedCopy:
    chain_id: str
    sym_id: int
    named_residues: set[int]
    res_token_counts: dict[int, int]
    name_map: dict[tuple[int, bytes], int]
    pos_map: dict[tuple[int, int, int], int]


def _index_chain_atoms(complex: MolecularComplex, chain_idx: int) -> _IndexedCopy:
    toks = complex.chain_tokens(chain_idx)
    res_groups: dict[int, list[int]] = defaultdict(list)
    for tok in toks:
        res_groups[int(complex.token_residue_index[tok])].append(int(tok))

    named_residues: set[int] = set()
    name_map: dict[tuple[int, bytes], int] = {}
    pos_map: dict[tuple[int, int, int], int] = {}

    for res_idx, res_toks in res_groups.items():
        local_names: dict[tuple[int, bytes], int] = {}
        seen_names: set[bytes] = set()
        names_valid = True
        for tok_offset, tok in enumerate(res_toks):
            start = int(complex.token_atom_start[tok])
            count = int(complex.token_atom_count[tok])
            for slot in range(count):
                atom = start + slot
                pos_map[(res_idx, tok_offset, slot)] = atom
                if names_valid:
                    raw_name = complex.atom_name_chars[atom]
                    if not bool(raw_name.any()):
                        names_valid = False
                    else:
                        name_bytes = bytes(raw_name)
                        if name_bytes in seen_names:
                            names_valid = False
                        else:
                            seen_names.add(name_bytes)
                            local_names[(res_idx, name_bytes)] = atom
        if names_valid and local_names:
            named_residues.add(res_idx)
            name_map.update(local_names)

    return _IndexedCopy(
        chain_id=complex.chains[chain_idx].chain_id,
        sym_id=int(complex.token_sym_id[toks[0]]),
        named_residues=named_residues,
        res_token_counts={res_idx: len(res_toks) for res_idx, res_toks in res_groups.items()},
        name_map=name_map,
        pos_map=pos_map,
    )


def build_homomer_reference(
    cropped: MolecularComplex, full_complex: MolecularComplex
) -> HomomerReference | None:
    """Build uncropped per-copy references for cropped chains belonging to repeated entities.

    Returns ``None`` when ``full_complex`` has no ``entity_id`` with at least two non-empty chains
    or when ``cropped`` contains no atoms from any repeated entity.
    """
    entity_chains: dict[int, list[int]] = defaultdict(list)
    for c_full in range(len(full_complex.chains)):
        toks = full_complex.chain_tokens(c_full)
        if toks.size == 0:
            continue
        ent = int(full_complex.token_entity_id[toks[0]])
        entity_chains[ent].append(c_full)

    repeated = {ent: idxs for ent, idxs in entity_chains.items() if len(idxs) >= 2}
    if not repeated:
        return None

    indexed_entities: dict[int, list[_IndexedCopy]] = {}
    id_sym_lookup: dict[int, dict[tuple[str, int], int]] = {}
    id_lookup: dict[int, dict[str, list[int]]] = {}
    ref_chains: list[HomomerChainRef] = []

    for c_crop in range(len(cropped.chains)):
        crop_toks = cropped.chain_tokens(c_crop)
        if crop_toks.size == 0:
            continue
        ent = int(cropped.token_entity_id[crop_toks[0]])
        if ent not in repeated:
            continue

        if ent not in indexed_entities:
            copies = [_index_chain_atoms(full_complex, c_full) for c_full in repeated[ent]]
            indexed_entities[ent] = copies
            by_id_sym: dict[tuple[str, int], int] = {}
            by_id: dict[str, list[int]] = defaultdict(list)
            for k, copy_info in enumerate(copies):
                key = (copy_info.chain_id, copy_info.sym_id)
                if key in by_id_sym:
                    raise ValueError(
                        f"duplicate (chain_id={copy_info.chain_id!r}, sym_id={copy_info.sym_id}) "
                        f"within entity {ent} of full complex {full_complex.id!r}"
                    )
                by_id_sym[key] = k
                by_id[copy_info.chain_id].append(k)
            id_sym_lookup[ent] = by_id_sym
            id_lookup[ent] = by_id

        crop_chain_id = cropped.chains[c_crop].chain_id
        crop_sym_id = int(cropped.token_sym_id[crop_toks[0]])
        orig_copy = id_sym_lookup[ent].get((crop_chain_id, crop_sym_id))
        if orig_copy is None:
            candidates = id_lookup[ent].get(crop_chain_id, [])
            if len(candidates) == 1:
                orig_copy = candidates[0]
            else:
                raise ValueError(
                    f"cannot match cropped chain ({crop_chain_id!r}, sym_id={crop_sym_id}) "
                    f"of entity {ent} to full complex {full_complex.id!r}"
                )

        crop_atoms: list[int] = []
        atom_keys: list[tuple[int, bool, bytes, int, int]] = []
        orig_info = indexed_entities[ent][orig_copy]
        orig_named = orig_info.named_residues
        tok_offset_by_res: dict[int, int] = defaultdict(int)
        for tok in crop_toks:
            tok_i = int(tok)
            res_idx = int(cropped.token_residue_index[tok_i])
            tok_offset = tok_offset_by_res[res_idx]
            tok_offset_by_res[res_idx] = tok_offset + 1
            start = int(cropped.token_atom_start[tok_i])
            count = int(cropped.token_atom_count[tok_i])
            for slot in range(count):
                atom = start + slot
                raw_name = cropped.atom_name_chars[atom]
                use_name = (res_idx in orig_named) and bool(raw_name.any())
                crop_atoms.append(atom)
                atom_keys.append((res_idx, use_name, bytes(raw_name), tok_offset, slot))

        if not crop_atoms:
            continue

        for res_idx, use_name, _name_bytes, _tok_offset, _slot in atom_keys:
            if not use_name and tok_offset_by_res[res_idx] != orig_info.res_token_counts.get(
                res_idx
            ):
                raise ValueError(
                    f"partially sliced residue {res_idx} on chain {crop_chain_id!r} "
                    f"(kept {tok_offset_by_res[res_idx]} of "
                    f"{orig_info.res_token_counts.get(res_idx, 0)} tokens) lacks distinct "
                    "non-zero atom_name_chars; crop multi-token unnamed components intact "
                    "or provide distinct atom_name_chars"
                )

        copies = indexed_entities[ent]
        num_copies = len(copies)
        n_atoms = len(crop_atoms)
        copy_coords = np.zeros((num_copies, n_atoms, 3), dtype=np.float32)
        copy_resolved = np.zeros((num_copies, n_atoms), dtype=np.bool_)
        copy_plddt = np.zeros((num_copies, n_atoms), dtype=np.float32)

        for k, copy_info in enumerate(copies):
            for i, (res_idx, use_name, name_bytes, tok_offset, slot) in enumerate(atom_keys):
                if use_name:
                    a_full = (
                        copy_info.name_map.get((res_idx, name_bytes))
                        if res_idx in copy_info.named_residues
                        else None
                    )
                else:
                    a_full = copy_info.pos_map.get((res_idx, tok_offset, slot))
                if a_full is not None:
                    copy_coords[k, i] = full_complex.atom_coords[a_full]
                    copy_resolved[k, i] = full_complex.atom_resolved[a_full]
                    copy_plddt[k, i] = full_complex.atom_plddt[a_full]

        ref_chains.append(
            HomomerChainRef(
                entity_id=ent,
                orig_copy=orig_copy,
                num_copies=num_copies,
                crop_atom_indices=torch.from_numpy(np.asarray(crop_atoms, dtype=np.int64)),
                copy_coords=torch.from_numpy(copy_coords),
                copy_resolved=torch.from_numpy(copy_resolved),
                copy_plddt=torch.from_numpy(copy_plddt),
            )
        )

    if not ref_chains:
        return None
    return HomomerReference(chains=ref_chains)


def linear_sum_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve the rectangular linear sum assignment problem without ``scipy``.

    Uses the potential-based ``O(m^2 K)`` Kuhn-Munkres (Hungarian) algorithm for an ``m x K``
    cost matrix with ``m <= K``. Rejects ``NaN`` and ``-inf`` entries; ``+inf`` entries are
    replaced with a finite ceiling guaranteed to prefer any finite assignment when one exists.

    Returns:
        ``(row_ind, col_ind)`` of dtype ``int64`` where ``row_ind = [0, ..., m - 1]`` and
        ``col_ind`` contains ``m`` distinct column indices minimizing
        ``cost[row_ind, col_ind].sum()``.
    """
    arr = np.asarray(cost, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"cost matrix must be 2D; got shape {arr.shape}")
    m, k = arr.shape
    if m == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if m > k:
        raise ValueError(f"cost matrix must satisfy rows <= cols; got shape {arr.shape}")
    if np.isnan(arr).any():
        raise ValueError("cost matrix must not contain NaN")
    if np.isneginf(arr).any():
        raise ValueError("cost matrix must not contain -inf")
    if np.isposinf(arr).any():
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            arr = np.zeros_like(arr)
        else:
            f_min = float(finite.min())
            f_max = float(finite.max())
            span = max(f_max - f_min, 1.0)
            ceiling = f_max + span * (m + 1) + 1.0
            arr = np.where(np.isposinf(arr), ceiling, arr)

    u = np.zeros(m + 1, dtype=np.float64)
    v = np.zeros(k + 1, dtype=np.float64)
    p = np.zeros(k + 1, dtype=np.int64)
    way = np.zeros(k + 1, dtype=np.int64)

    for i in range(1, m + 1):
        p[0] = i
        j0 = 0
        minv = np.full(k + 1, np.inf, dtype=np.float64)
        used = np.zeros(k + 1, dtype=np.bool_)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            unused = ~used[1:]
            cur = arr[i0 - 1] - u[i0] - v[1:]
            better = unused & (cur < minv[1:])
            minv[1:] = np.where(better, cur, minv[1:])
            way[1:] = np.where(better, j0, way[1:])
            masked_minv = np.where(unused, minv[1:], np.inf)
            j1 = int(np.argmin(masked_minv)) + 1
            delta = float(masked_minv[j1 - 1])
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_ind = np.empty(m, dtype=np.int64)
    for j in range(1, k + 1):
        row = int(p[j])
        if row != 0:
            col_ind[row - 1] = j - 1
    return np.arange(m, dtype=np.int64), col_ind


def _broadcast_tensor(n: int, tensor: Tensor) -> Tensor:
    rows = tensor.shape[0]
    if rows == n:
        return tensor
    if rows > 0 and n % rows == 0:
        return tensor.repeat_interleave(n // rows, dim=0)
    raise ValueError(f"cannot broadcast leading dim {rows} to {n}")


def _rigid_transform(src: Tensor, dst: Tensor, weights: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Weighted Kabsch transform in fp32 matching ``weighted_rigid_align`` conventions.

    Returns ``(R, src_mean, dst_mean)`` such that ``(src - src_mean) @ R.T + dst_mean`` aligns
    ``src`` onto ``dst`` with proper SO(3) rotation ``R``. Falls back to identity rotation when
    total weight is ``< 1e-8`` (returning zero centroids) or fewer than 3 points have positive
    weight (returning weighted centroids only).
    """
    with fp32_autocast_off(src.device):
        src_f = src.float()
        dst_f = dst.float()
        w = weights.float()
        w_sum = w.sum()
        if float(w_sum.item()) < 1e-8:
            zeros = torch.zeros(3, device=src.device, dtype=torch.float32)
            return torch.eye(3, device=src.device, dtype=torch.float32), zeros, zeros
        w_col = w[:, None]
        src_mean = (src_f * w_col).sum(dim=0) / w_sum
        dst_mean = (dst_f * w_col).sum(dim=0) / w_sum
        if int((w > 0).sum().item()) < 3:
            return torch.eye(3, device=src.device, dtype=torch.float32), src_mean, dst_mean
        src_c = src_f - src_mean
        dst_c = dst_f - dst_mean
        h = (w_col * dst_c).T @ src_c
        u, _, vh = torch.linalg.svd(h, driver="gesvd" if h.is_cuda else None)
        det = torch.linalg.det(u @ vh)
        d = torch.ones(3, device=h.device, dtype=h.dtype)
        d[2] = torch.where(det < 0, -1.0, 1.0)
        rot = u @ torch.diag(d) @ vh
        return rot, src_mean, dst_mean


def align_chain_permutations(
    pred: Tensor,
    target_coords: Tensor,
    target_resolved: Tensor,
    target_plddt: Tensor,
    homomer_refs: Sequence[HomomerReference | None] | None,
    *,
    is_distillation: Tensor | None = None,
    min_distillation_plddt: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Select minimum-MSE physical copy assignments for repeated homomer/ligand entities.

    Runs in fp32 under ``torch.no_grad()`` and broadcasts ``(B, ...)`` targets and
    ``homomer_refs`` to ``N = pred.shape[0]`` rows (so sample ``n`` uses base example
    ``b = n // (N // B)``). Short-circuits in O(1) when no entry carries a non-empty
    :class:`HomomerReference`.

    When ``is_distillation`` is provided and true for row ``n``, atoms with
    ``plddt < min_distillation_plddt`` are excluded from anchor selection, Kabsch alignment,
    copy-assignment costs, and candidate MSE scoring, while the returned ``(coords, resolved,
    plddt)`` still carry the winning copy's raw tensors.

    When a sample has at least 3 resolved unique (non-repeated) atoms, those atoms anchor a
    single rigid alignment before solving optimal copy assignment per repeated entity. Otherwise
    (all-repeated complexes), the anchor chain is selected by resolvedness tier first (``>= 3``
    resolved atoms, then ``1..2``, then ``0``), breaking ties by fewest physical copies and then
    largest resolved atom count; it is anchored against every physical copy that has at least one
    resolved atom, and the candidate minimizing total MSE over all resolved atoms wins.
    """
    with fp32_autocast_off(pred.device), torch.no_grad():
        n_rows = pred.shape[0]
        t_coords = _broadcast_tensor(n_rows, target_coords).float()
        t_res = _broadcast_tensor(n_rows, target_resolved)
        t_plddt = _broadcast_tensor(n_rows, target_plddt).float()

        if is_distillation is not None and (
            is_distillation.ndim != 1
            or is_distillation.shape[0] not in (target_coords.shape[0], n_rows)
        ):
            raise ValueError(
                f"is_distillation must be 1D with length matching target batch size "
                f"({target_coords.shape[0]}) or pred batch size ({n_rows}); "
                f"got shape {tuple(is_distillation.shape)}"
            )

        if homomer_refs is None or len(homomer_refs) == 0:
            return t_coords.detach(), t_res.detach(), t_plddt.detach()

        b_refs = len(homomer_refs)
        if b_refs not in (target_coords.shape[0], n_rows):
            raise ValueError(
                f"homomer_refs length ({b_refs}) must match target batch size "
                f"({target_coords.shape[0]}) or pred batch size ({n_rows})"
            )
        if all(r is None or len(r.chains) == 0 for r in homomer_refs):
            return t_coords.detach(), t_res.detach(), t_plddt.detach()

        device = pred.device
        is_distill = (
            None
            if is_distillation is None
            else _broadcast_tensor(n_rows, is_distillation.to(device=device, dtype=torch.bool))
        )
        out_coords: Tensor | None = None
        out_res: Tensor | None = None
        out_plddt: Tensor | None = None
        samples_per_ref = n_rows // b_refs if n_rows > 0 else 1

        for n in range(n_rows):
            ref = homomer_refs[n // samples_per_ref]
            if ref is None or len(ref.chains) == 0:
                continue

            entity_groups: dict[int, list[int]] = defaultdict(list)
            for ref_idx, ch in enumerate(ref.chains):
                entity_groups[ch.entity_id].append(ref_idx)
            for ent, ref_indices in entity_groups.items():
                num_copies = ref.chains[ref_indices[0]].num_copies
                if any(ref.chains[r].num_copies != num_copies for r in ref_indices):
                    raise ValueError(
                        f"inconsistent num_copies across cropped chains of entity {ent}"
                    )
                if len(ref_indices) > num_copies:
                    raise ValueError(
                        f"entity {ent} has {len(ref_indices)} cropped chains but only "
                        f"{num_copies} physical copies"
                    )

            pred_n = pred[n].float()
            use_plddt = is_distill is not None and bool(is_distill[n].item())
            ref_atom_indices = [
                ch.crop_atom_indices.to(device=device, dtype=torch.long) for ch in ref.chains
            ]
            ref_coords = [
                ch.copy_coords.to(device=device, dtype=torch.float32) for ch in ref.chains
            ]
            ref_resolved = [
                ch.copy_resolved.to(device=device, dtype=torch.bool) for ch in ref.chains
            ]
            ref_plddt = [ch.copy_plddt.to(device=device, dtype=torch.float32) for ch in ref.chains]
            ref_align_resolved = [
                cr & (cp >= min_distillation_plddt) if use_plddt else cr
                for cr, cp in zip(ref_resolved, ref_plddt, strict=True)
            ]

            unique_mask = t_res[n].bool().clone()
            for idx in ref_atom_indices:
                unique_mask[idx] = False
            unique_align_mask = (
                unique_mask & (t_plddt[n] >= min_distillation_plddt) if use_plddt else unique_mask
            )
            unique_count = int(unique_align_mask.sum().item())

            candidates: list[tuple[Tensor, Tensor, Tensor, tuple[int, int] | None]] = []
            if unique_count >= 3:
                u_w = torch.ones(unique_count, device=device, dtype=torch.float32)
                rot, src_mean, dst_mean = _rigid_transform(
                    pred_n[unique_align_mask], t_coords[n, unique_align_mask], u_w
                )
                candidates.append((rot, src_mean, dst_mean, None))
            else:
                anchor_idx = 0
                best_key: tuple[int, int, int, int] | None = None
                for ref_idx, ch in enumerate(ref.chains):
                    cr = ref_align_resolved[ref_idx]
                    max_res = int(cr.sum(dim=1).max().item()) if cr.shape[0] > 0 else 0
                    key = (
                        -(1 if max_res >= 3 else 0),
                        -(1 if max_res > 0 else 0),
                        ch.num_copies,
                        -max_res,
                    )
                    if best_key is None or key < best_key:
                        best_key = key
                        anchor_idx = ref_idx
                a_src = pred_n[ref_atom_indices[anchor_idx]]
                a_coords = ref_coords[anchor_idx]
                a_res = ref_align_resolved[anchor_idx]
                for k_anchor in range(ref.chains[anchor_idx].num_copies):
                    w_k = a_res[k_anchor].float()
                    if float(w_k.sum().item()) == 0.0:
                        continue
                    rot, src_mean, dst_mean = _rigid_transform(a_src, a_coords[k_anchor], w_k)
                    candidates.append((rot, src_mean, dst_mean, (anchor_idx, k_anchor)))

            if not candidates:
                continue

            best_mse = float("inf")
            best_assignment: dict[int, int] | None = None

            for rot, src_mean, dst_mean, fixed in candidates:
                pred_aligned = (pred_n - src_mean) @ rot.T + dst_mean
                assignment: dict[int, int] = {}
                total_sq_err = 0.0
                total_res_atoms = 0

                if unique_count > 0:
                    u_diff = pred_aligned[unique_align_mask] - t_coords[n, unique_align_mask]
                    total_sq_err += float((u_diff * u_diff).sum().item())
                    total_res_atoms += unique_count

                for ref_indices in entity_groups.values():
                    num_copies = ref.chains[ref_indices[0]].num_copies
                    rem_rows = list(ref_indices)
                    rem_cols = list(range(num_copies))

                    if fixed is not None and fixed[0] in rem_rows:
                        r_fix, k_fix = fixed
                        assignment[r_fix] = k_fix
                        rem_rows.remove(r_fix)
                        rem_cols.remove(k_fix)
                        fix_res = ref_align_resolved[r_fix][k_fix]
                        fix_count = int(fix_res.sum().item())
                        if fix_count > 0:
                            f_diff = (
                                pred_aligned[ref_atom_indices[r_fix]][fix_res]
                                - ref_coords[r_fix][k_fix][fix_res]
                            )
                            total_sq_err += float((f_diff * f_diff).sum().item())
                            total_res_atoms += fix_count

                    if not rem_rows:
                        continue

                    rem_cols_t = torch.tensor(rem_cols, device=device, dtype=torch.long)
                    cost_np = np.empty((len(rem_rows), len(rem_cols)), dtype=np.float64)
                    sq_sums_np = np.empty((len(rem_rows), len(rem_cols)), dtype=np.float64)
                    counts_np = np.empty((len(rem_rows), len(rem_cols)), dtype=np.int64)

                    for ri, ref_idx in enumerate(rem_rows):
                        p_r = pred_aligned[ref_atom_indices[ref_idx]]
                        c_coords = ref_coords[ref_idx][rem_cols_t]
                        c_res = ref_align_resolved[ref_idx][rem_cols_t]
                        sq = ((p_r[None] - c_coords) ** 2).sum(dim=-1)
                        masked_sq_sum = (sq * c_res.float()).sum(dim=-1)
                        counts = c_res.sum(dim=-1)
                        row_costs = torch.where(
                            counts > 0,
                            masked_sq_sum / counts.clamp(min=1).float(),
                            torch.full_like(masked_sq_sum, float("inf")),
                        )
                        cost_np[ri] = row_costs.cpu().numpy()
                        sq_sums_np[ri] = masked_sq_sum.cpu().numpy()
                        counts_np[ri] = counts.cpu().numpy()

                    row_ind, col_ind = linear_sum_assignment(cost_np)
                    for ri_np, ci_np in zip(row_ind, col_ind, strict=True):
                        ri_i = int(ri_np)
                        ci_i = int(ci_np)
                        assignment[rem_rows[ri_i]] = rem_cols[ci_i]
                        c_count = int(counts_np[ri_i, ci_i])
                        if c_count > 0:
                            total_sq_err += float(sq_sums_np[ri_i, ci_i])
                            total_res_atoms += c_count

                if total_res_atoms == 0:
                    continue
                mse = total_sq_err / total_res_atoms
                if mse < best_mse:
                    best_mse = mse
                    best_assignment = assignment

            if best_assignment is None:
                continue

            if out_coords is None or out_res is None or out_plddt is None:
                out_coords = t_coords.clone()
                out_res = t_res.clone()
                out_plddt = t_plddt.clone()

            for ref_idx, best_k in best_assignment.items():
                idx = ref_atom_indices[ref_idx]
                out_coords[n, idx] = ref_coords[ref_idx][best_k]
                out_res[n, idx] = ref_resolved[ref_idx][best_k]
                out_plddt[n, idx] = ref_plddt[ref_idx][best_k]

        if out_coords is None or out_res is None or out_plddt is None:
            return t_coords.detach(), t_res.detach(), t_plddt.detach()
        return out_coords.detach(), out_res.detach(), out_plddt.detach()
