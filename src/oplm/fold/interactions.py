"""Trunk SITE/CONTACT interaction constraints: embedding, sampling, and hinge losses.

Encodes three binary pair channels strictly block-locally on ``row_slice`` (zero ``(B, L, L)``
allocation): ``[SITE_forward, SITE_transpose, CONTACT_symmetric]``. Both linear projections in
:class:`InteractionConstraintEmbedder` are zero-initialized (tagged ``_init_zero = True``) and
executed unconditionally on every forward pass so DDP ``find_unused_parameters=False`` remains safe
even on ``mode="none"`` batches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F

from oplm.fold.data.vocab import MolType
from oplm.fold.pair import token_bond_rows
from oplm.fold.trunk import fp32_autocast_off

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "InteractionConstraintEmbedder",
    "InteractionConstraints",
    "empty_interaction_constraints",
    "interaction_constraint_rows",
    "interaction_contact_loss",
    "interaction_site_loss",
    "sample_interaction_constraints",
    "validate_interaction_probs",
]

_SITE_ROW_CHUNK = 64
_LOSS_SRC_CHUNK = 64


def validate_interaction_probs(
    none_prob: float,
    single_site_prob: float,
    random_site_prob: float,
    contact_prob: float,
    *,
    prefix: str = "",
) -> None:
    """Validate that the four mutually exclusive interaction mode probabilities sum to 1.0."""
    entries = (
        ("interaction_none_prob", none_prob),
        ("interaction_single_site_prob", single_site_prob),
        ("interaction_random_site_prob", random_site_prob),
        ("interaction_contact_prob", contact_prob),
    )
    total = 0.0
    for name, value in entries:
        if isinstance(value, bool) or not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"{prefix}{name} must be finite and in [0, 1], got {value!r}")
        total += float(value)
    if abs(total - 1.0) > 1e-5:
        raise ValueError(
            f"{prefix}interaction mode probabilities must sum to 1.0 (got {total:.6g})"
        )


@dataclass
class InteractionConstraints:
    """Batched sparse ``SITE`` and ``CONTACT`` obligations aligned with ``FoldFeatures``."""

    site_src_tokens: Tensor  # (B, S_site) long, source token index in 0..L-1
    site_partner_asym: Tensor  # (B, S_site) long, partner physical chain asym_id
    site_mask: Tensor  # (B, S_site) bool, active entries
    site_group_id: Tensor  # (B, S_site) long, obligation group ID (min over group in L_SITE)
    contact_tok_a: Tensor  # (B, S_c) long, first token index in 0..L-1
    contact_tok_b: Tensor  # (B, S_c) long, second token index in 0..L-1
    contact_mask: Tensor  # (B, S_c) bool, active entries

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> InteractionConstraints:
        """Return a copy with every tensor on ``device``."""
        return InteractionConstraints(
            site_src_tokens=self.site_src_tokens.to(device, non_blocking=non_blocking),
            site_partner_asym=self.site_partner_asym.to(device, non_blocking=non_blocking),
            site_mask=self.site_mask.to(device, non_blocking=non_blocking),
            site_group_id=self.site_group_id.to(device, non_blocking=non_blocking),
            contact_tok_a=self.contact_tok_a.to(device, non_blocking=non_blocking),
            contact_tok_b=self.contact_tok_b.to(device, non_blocking=non_blocking),
            contact_mask=self.contact_mask.to(device, non_blocking=non_blocking),
        )

    def pin_memory(self) -> InteractionConstraints:
        """Return a copy in pinned host memory."""
        return InteractionConstraints(
            site_src_tokens=self.site_src_tokens.pin_memory(),
            site_partner_asym=self.site_partner_asym.pin_memory(),
            site_mask=self.site_mask.pin_memory(),
            site_group_id=self.site_group_id.pin_memory(),
            contact_tok_a=self.contact_tok_a.pin_memory(),
            contact_tok_b=self.contact_tok_b.pin_memory(),
            contact_mask=self.contact_mask.pin_memory(),
        )

    def __getstate__(self) -> dict[str, Any]:
        return {
            f.name: getattr(self, f.name).detach().cpu().contiguous().numpy() for f in fields(self)
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        for name, arr in state.items():
            setattr(self, name, torch.from_numpy(arr))


def empty_interaction_constraints(
    batch_size: int, *, device: torch.device | None = None
) -> InteractionConstraints:
    """Create empty ``(B, 0)`` interaction constraints."""
    empty_long = torch.zeros((batch_size, 0), dtype=torch.long, device=device)
    empty_bool = torch.zeros((batch_size, 0), dtype=torch.bool, device=device)
    return InteractionConstraints(
        site_src_tokens=empty_long,
        site_partner_asym=empty_long.clone(),
        site_mask=empty_bool,
        site_group_id=empty_long.clone(),
        contact_tok_a=empty_long.clone(),
        contact_tok_b=empty_long.clone(),
        contact_mask=empty_bool.clone(),
    )


def interaction_constraint_rows(
    constraints: InteractionConstraints | None,
    asym_id: Tensor,
    n_tokens: int,
    row_slice: slice = slice(None),
    *,
    token_mask: Tensor | None = None,
) -> Tensor:
    """Block-local binary channels ``[SITE_forward, SITE_transpose, CONTACT_symmetric]``.

    Returns float32 ``(B, I, n_tokens, 3)`` computed strictly on ``row_slice`` without ever
    allocating a ``(B, n_tokens, n_tokens)`` tensor.
    """
    batch = asym_id.shape[0]
    start, stop, step = row_slice.indices(n_tokens)
    if step != 1:
        raise ValueError(f"interaction_constraint_rows requires slice step == 1; got {row_slice!r}")
    row_count = max(0, stop - start)
    if constraints is None or batch == 0 or row_count == 0 or n_tokens == 0:
        return torch.zeros(
            (batch, row_count, n_tokens, 3), device=asym_id.device, dtype=torch.float32
        )

    device = asym_id.device
    asym_l = asym_id.long()
    tok_ok = (
        torch.ones((batch, n_tokens), dtype=torch.bool, device=device)
        if token_mask is None
        else token_mask.bool()
    )

    ch0 = torch.zeros((batch, row_count, n_tokens), device=device, dtype=torch.float32)
    ch1 = torch.zeros((batch, row_count, n_tokens), device=device, dtype=torch.float32)
    n_site = int(constraints.site_src_tokens.shape[1])
    if n_site > 0:
        row_asym = asym_l[:, start:stop]
        row_tok_ok = tok_ok[:, start:stop]
        for c_start in range(0, n_site, _SITE_ROW_CHUNK):
            c_end = min(c_start + _SITE_ROW_CHUNK, n_site)
            src_c = constraints.site_src_tokens[:, c_start:c_end].long()
            partner_c = constraints.site_partner_asym[:, c_start:c_end].long()
            mask_c = constraints.site_mask[:, c_start:c_end].bool()

            # Channel 0: (b, u - start, j) for u in [start, stop) and asym_id[b, j] == partner.
            in_rows = mask_c & (src_c >= start) & (src_c < stop)
            col_match = (asym_l[:, None, :] == partner_c[:, :, None]) & tok_ok[:, None, :]
            vals0 = (in_rows[:, :, None] & col_match).to(torch.float32)
            row_idx = torch.where(in_rows, src_c - start, 0)
            ch0.scatter_add_(1, row_idx[:, :, None].expand(-1, -1, n_tokens), vals0)

            # Channel 1: (b, i - start, u) for i in [start, stop), asym_id[b, i] == partner.
            src_ok = mask_c & (src_c >= 0) & (src_c < n_tokens)
            row_match = (row_asym[:, :, None] == partner_c[:, None, :]) & row_tok_ok[:, :, None]
            vals1 = (row_match & src_ok[:, None, :]).to(torch.float32)
            col_idx = torch.where(src_ok, src_c, 0)
            ch1.scatter_add_(2, col_idx[:, None, :].expand(-1, row_count, -1), vals1)

        ch0.clamp_(0.0, 1.0)
        ch1.clamp_(0.0, 1.0)

    ch2 = token_bond_rows(
        constraints.contact_tok_a,
        constraints.contact_tok_b,
        constraints.contact_mask,
        n_tokens,
        row_slice,
    )
    return torch.cat([ch0.unsqueeze(-1), ch1.unsqueeze(-1), ch2], dim=-1)


class InteractionConstraintEmbedder(nn.Module):
    """Zero-initialized linear projections of ``[SITE_fwd, SITE_tr]`` and ``CONTACT_sym``."""

    def __init__(self, pair_width: int) -> None:
        super().__init__()
        self.site_proj = nn.Linear(2, pair_width, bias=False)
        nn.init.zeros_(self.site_proj.weight)
        self.site_proj._init_zero = True  # ty: ignore[unresolved-attribute]  # read by _init_weights
        self.contact_proj = nn.Linear(1, pair_width, bias=False)
        nn.init.zeros_(self.contact_proj.weight)
        self.contact_proj._init_zero = True  # ty: ignore[unresolved-attribute]  # read by _init_weights

    def forward(self, rows_3ch: Tensor) -> Tensor:
        # Never short-circuit on all-zero rows: both weights must enter autograd on every rank.
        x = rows_3ch.to(self.site_proj.weight.dtype)
        return self.site_proj(x[..., :2]) + self.contact_proj(x[..., 2:3])


def _sample_mode(
    none_prob: float,
    single_site_prob: float,
    random_site_prob: float,
    contact_prob: float,
    generator: torch.Generator | None,
) -> str:
    gen_device = torch.device("cpu") if generator is None else generator.device
    modes = (
        ("none", none_prob),
        ("single_site", single_site_prob),
        ("random_site", random_site_prob),
        ("contact", contact_prob),
    )
    active = [(name, p) for name, p in modes if p > 0.0]
    r = float(torch.rand((), device=gen_device, generator=generator).item())
    cum = 0.0
    for name, p in active[:-1]:
        cum += p
        if r < cum:
            return name
    return active[-1][0]


def _sample_subset_indices(n: int, max_k: int, generator: torch.Generator | None) -> list[int]:
    gen_device = torch.device("cpu") if generator is None else generator.device
    upper = min(n, max_k)
    k = int(torch.randint(1, upper + 1, (1,), device=gen_device, generator=generator).item())
    perm = torch.randperm(n, device=gen_device, generator=generator)[:k]
    return [int(i) for i in perm.cpu().tolist()]


def _contacting_token_pairs(
    coords_b: Tensor,
    valid_b: Tensor,
    atom_to_token_b: Tensor,
    asym_id_b: Tensor,
    n_tokens: int,
    *,
    cutoff: float,
    tile: int,
) -> list[tuple[int, int]]:
    idx = valid_b.nonzero(as_tuple=True)[0]
    k = idx.numel()
    if k < 2:
        return []
    atom_tok = atom_to_token_b[idx].long()
    atom_asym = asym_id_b[atom_tok].long()
    if bool(atom_asym.min() == atom_asym.max()):
        return []
    c = coords_b[idx].float()
    cutoff_sq = float(cutoff) * float(cutoff)
    encoded_chunks: list[Tensor] = []
    for start in range(0, k, tile):
        end = min(start + tile, k)
        d2 = ((c[start:end, None, :] - c[None, :, :]) ** 2).sum(-1)
        hit = (d2 <= cutoff_sq) & (atom_asym[start:end, None] != atom_asym[None, :])
        ri, cj = hit.nonzero(as_tuple=True)
        if ri.numel() > 0:
            ta = atom_tok[ri + start]
            tb = atom_tok[cj]
            lo = torch.minimum(ta, tb)
            hi = torch.maximum(ta, tb)
            encoded_chunks.append(torch.unique(lo * n_tokens + hi))
    if not encoded_chunks:
        return []
    unique_enc = torch.unique(torch.cat(encoded_chunks)).cpu().tolist()
    return [(int(e // n_tokens), int(e % n_tokens)) for e in unique_enc]


@torch.no_grad()
def sample_interaction_constraints(
    coords: Tensor,
    resolved: Tensor,
    asym_id: Tensor,
    residue_index: Tensor,
    mol_type: Tensor,
    atom_to_token: Tensor,
    token_mask: Tensor,
    *,
    ref_element: Tensor | None = None,
    none_prob: float = 0.5,
    single_site_prob: float = 0.2,
    random_site_prob: float = 0.2,
    contact_prob: float = 0.1,
    cutoff: float = 4.5,
    max_sites: int = 32,
    max_contacts: int = 16,
    tile: int = 1024,
    generator: torch.Generator | None = None,
) -> InteractionConstraints:
    """Sample mutually exclusive trunk ``SITE`` / ``CONTACT`` obligations from GT heavy atoms."""
    validate_interaction_probs(none_prob, single_site_prob, random_site_prob, contact_prob)
    if not math.isfinite(cutoff) or cutoff <= 0.0:
        raise ValueError(f"cutoff must be finite and > 0; got {cutoff!r}")
    if max_sites < 1 or max_contacts < 1 or tile < 1:
        raise ValueError(
            "max_sites, max_contacts, and tile must be >= 1; "
            f"got {max_sites}, {max_contacts}, {tile}"
        )

    with fp32_autocast_off(coords.device):
        B, A, _ = coords.shape
        L = int(asym_id.shape[1])
        device = coords.device
        if B == 0 or A == 0 or L == 0:
            return empty_interaction_constraints(B, device=device)

        valid = resolved.bool()
        if ref_element is not None:
            valid = valid & (ref_element.long() > 1)
        safe_a2t = torch.where(valid, atom_to_token.long().clamp(0, L - 1), 0)
        valid = valid & token_mask.bool().gather(1, safe_a2t)

        gen_device = torch.device("cpu") if generator is None else generator.device
        per_site_src: list[list[int]] = []
        per_site_partner: list[list[int]] = []
        per_site_group: list[list[int]] = []
        per_contact_a: list[list[int]] = []
        per_contact_b: list[list[int]] = []

        for b in range(B):
            src_list: list[int] = []
            partner_list: list[int] = []
            group_list: list[int] = []
            ca_list: list[int] = []
            cb_list: list[int] = []
            mode = _sample_mode(
                none_prob, single_site_prob, random_site_prob, contact_prob, generator
            )
            if mode != "none":
                pairs = _contacting_token_pairs(
                    coords[b],
                    valid[b],
                    safe_a2t[b],
                    asym_id[b],
                    L,
                    cutoff=cutoff,
                    tile=tile,
                )
                if pairs:
                    if mode == "contact":
                        chosen = _sample_subset_indices(len(pairs), max_contacts, generator)
                        for idx in sorted(chosen):
                            u, v = pairs[idx]
                            ca_list.append(u)
                            cb_list.append(v)
                    else:
                        asym_cpu = asym_id[b].long().cpu().tolist()
                        res_cpu = residue_index[b].long().cpu().tolist()
                        mol_cpu = mol_type[b].long().cpu().tolist()
                        tok_mask_cpu = token_mask[b].bool().cpu().tolist()

                        polymer_units: dict[tuple[int, int], list[int]] = {}
                        for tok_i in range(L):
                            if tok_mask_cpu[tok_i] and mol_cpu[tok_i] != int(MolType.LIGAND):
                                key = (asym_cpu[tok_i], res_cpu[tok_i])
                                polymer_units.setdefault(key, []).append(tok_i)

                        def unit_tokens(
                            tok_i: int,
                            _mol: list[int] = mol_cpu,
                            _asym: list[int] = asym_cpu,
                            _res: list[int] = res_cpu,
                            _units: dict[tuple[int, int], list[int]] = polymer_units,
                        ) -> tuple[int, ...]:
                            if _mol[tok_i] == int(MolType.LIGAND):
                                return (tok_i,)
                            return tuple(_units[(_asym[tok_i], _res[tok_i])])

                        if mode == "single_site":
                            chain_pairs = sorted(
                                {
                                    pair
                                    for u, v in pairs
                                    for pair in (
                                        (asym_cpu[u], asym_cpu[v]),
                                        (asym_cpu[v], asym_cpu[u]),
                                    )
                                }
                            )
                            cp_idx = int(
                                torch.randint(
                                    len(chain_pairs), (1,), device=gen_device, generator=generator
                                ).item()
                            )
                            src_asym, dst_asym = chain_pairs[cp_idx]
                            units = sorted(
                                {
                                    unit_tokens(u if asym_cpu[u] == src_asym else v)
                                    for u, v in pairs
                                    if (asym_cpu[u] == src_asym and asym_cpu[v] == dst_asym)
                                    or (asym_cpu[v] == src_asym and asym_cpu[u] == dst_asym)
                                }
                            )
                            chosen = _sample_subset_indices(len(units), max_sites, generator)
                            for gid, idx in enumerate(sorted(chosen)):
                                for tok_i in units[idx]:
                                    src_list.append(tok_i)
                                    partner_list.append(dst_asym)
                                    group_list.append(gid)
                        else:  # random_site
                            obligations = sorted(
                                {
                                    ob
                                    for u, v in pairs
                                    for ob in (
                                        (unit_tokens(u), asym_cpu[v]),
                                        (unit_tokens(v), asym_cpu[u]),
                                    )
                                }
                            )
                            chosen = _sample_subset_indices(len(obligations), max_sites, generator)
                            for gid, idx in enumerate(sorted(chosen)):
                                toks, dst_asym = obligations[idx]
                                for tok_i in toks:
                                    src_list.append(tok_i)
                                    partner_list.append(dst_asym)
                                    group_list.append(gid)

            per_site_src.append(src_list)
            per_site_partner.append(partner_list)
            per_site_group.append(group_list)
            per_contact_a.append(ca_list)
            per_contact_b.append(cb_list)

        max_s = max((len(x) for x in per_site_src), default=0)
        max_c = max((len(x) for x in per_contact_a), default=0)
        site_src = torch.zeros((B, max_s), dtype=torch.long, device=device)
        site_partner = torch.zeros((B, max_s), dtype=torch.long, device=device)
        site_mask = torch.zeros((B, max_s), dtype=torch.bool, device=device)
        site_group = torch.zeros((B, max_s), dtype=torch.long, device=device)
        contact_a = torch.zeros((B, max_c), dtype=torch.long, device=device)
        contact_b = torch.zeros((B, max_c), dtype=torch.long, device=device)
        contact_mask = torch.zeros((B, max_c), dtype=torch.bool, device=device)

        for b in range(B):
            ns = len(per_site_src[b])
            if ns > 0:
                site_src[b, :ns] = torch.tensor(per_site_src[b], dtype=torch.long, device=device)
                site_partner[b, :ns] = torch.tensor(
                    per_site_partner[b], dtype=torch.long, device=device
                )
                site_mask[b, :ns] = True
                site_group[b, :ns] = torch.tensor(
                    per_site_group[b], dtype=torch.long, device=device
                )
            nc = len(per_contact_a[b])
            if nc > 0:
                contact_a[b, :nc] = torch.tensor(per_contact_a[b], dtype=torch.long, device=device)
                contact_b[b, :nc] = torch.tensor(per_contact_b[b], dtype=torch.long, device=device)
                contact_mask[b, :nc] = True

        return InteractionConstraints(
            site_src_tokens=site_src,
            site_partner_asym=site_partner,
            site_mask=site_mask,
            site_group_id=site_group,
            contact_tok_a=contact_a,
            contact_tok_b=contact_b,
            contact_mask=contact_mask,
        )


def _match_leading(n: int, *tensors: Tensor) -> tuple[Tensor, ...]:
    out: list[Tensor] = []
    for t in tensors:
        rows = t.shape[0]
        if rows == n:
            out.append(t)
        elif rows > 0 and n % rows == 0:
            out.append(t.repeat_interleave(n // rows, dim=0))
        else:
            raise ValueError(f"cannot broadcast leading dim {rows} to {n}")
    return tuple(out)


def _min_pair_distance(p_n: Tensor, src_idx: Tensor, dst_idx: Tensor) -> Tensor:
    best: Tensor | None = None
    n_src = int(src_idx.numel())
    for start in range(0, n_src, _LOSS_SRC_CHUNK):
        end = min(start + _LOSS_SRC_CHUNK, n_src)
        diff = p_n[src_idx[start:end], None, :] - p_n[None, dst_idx, :]
        chunk_min = torch.sqrt((diff**2).sum(-1) + 1e-12).min()
        best = chunk_min if best is None else torch.minimum(best, chunk_min)
    assert best is not None
    return best


def interaction_site_loss(
    pred: Tensor,
    atom_mask: Tensor,
    atom_to_token: Tensor,
    asym_id: Tensor,
    constraints: InteractionConstraints | None,
    *,
    ref_element: Tensor | None = None,
    cutoff: float = 4.5,
) -> Tensor:
    """Per-sample normalized ``SITE`` hinge loss ``mean_g relu(d_min(g) - cutoff) / cutoff``.

    Always connects back to ``pred`` via a zero-hook so ``loss.backward()`` stays valid on empty
    obligations.
    """
    if not math.isfinite(cutoff) or cutoff <= 0.0:
        raise ValueError(f"cutoff must be finite and > 0; got {cutoff!r}")
    with fp32_autocast_off(pred.device):
        N, A, _ = pred.shape
        device = pred.device
        zero_hook = pred[:, :0].sum(dim=(1, 2)).float()
        if constraints is None or constraints.site_mask.shape[1] == 0 or A == 0:
            return pred.new_zeros((N,), dtype=torch.float32) + zero_hook

        am, a2t, asym = _match_leading(N, atom_mask, atom_to_token, asym_id)
        valid = am.bool()
        if ref_element is not None:
            (elem,) = _match_leading(N, ref_element)
            valid = valid & (elem.long() > 1)
        L = int(asym.shape[1])
        safe_a2t = torch.where(valid, a2t.long().clamp(0, max(L - 1, 0)), 0)
        atom_asym = asym.long().gather(1, safe_a2t)

        B_c = int(constraints.site_mask.shape[0])
        if B_c == N:
            repeat = 1
        elif B_c > 0 and N % B_c == 0:
            repeat = N // B_c
        else:
            raise ValueError(f"cannot broadcast constraints batch {B_c} to {N}")

        groups_by_b: list[list[tuple[list[int], int]]] = []
        for b in range(B_c):
            m_b = constraints.site_mask[b].bool()
            if not bool(m_b.any()):
                groups_by_b.append([])
                continue
            src_b = constraints.site_src_tokens[b, m_b].long().cpu().tolist()
            partner_b = constraints.site_partner_asym[b, m_b].long().cpu().tolist()
            gid_b = constraints.site_group_id[b, m_b].long().cpu().tolist()
            grouped: dict[tuple[int, int], list[int]] = {}
            for tok_i, p_asym, gid in zip(src_b, partner_b, gid_b, strict=True):
                if 0 <= tok_i < L:
                    grouped.setdefault((gid, p_asym), []).append(tok_i)
            groups_by_b.append([(toks, p_asym) for (_, p_asym), toks in sorted(grouped.items())])

        out: list[Tensor] = []
        for n in range(N):
            obs = groups_by_b[n // repeat]
            if not obs:
                out.append(pred.new_zeros((), dtype=torch.float32) + zero_hook[n])
                continue
            p_n = pred[n].float()
            valid_n = valid[n]
            a2t_n = safe_a2t[n]
            atom_asym_n = atom_asym[n]
            penalties: list[Tensor] = []
            for src_toks, partner_a in obs:
                tok_hit = torch.zeros(L, dtype=torch.bool, device=device)
                tok_hit[torch.tensor(src_toks, dtype=torch.long, device=device)] = True
                src_atoms = (valid_n & tok_hit[a2t_n]).nonzero(as_tuple=True)[0]
                dst_atoms = (valid_n & (atom_asym_n == partner_a)).nonzero(as_tuple=True)[0]
                if src_atoms.numel() == 0 or dst_atoms.numel() == 0:
                    continue
                d_min = _min_pair_distance(p_n, src_atoms, dst_atoms)
                penalties.append(F.relu(d_min - cutoff) / cutoff)
            if not penalties:
                out.append(pred.new_zeros((), dtype=torch.float32) + zero_hook[n])
            else:
                out.append(torch.stack(penalties).mean() + zero_hook[n])
        return torch.stack(out)


def interaction_contact_loss(
    pred: Tensor,
    atom_mask: Tensor,
    atom_to_token: Tensor,
    constraints: InteractionConstraints | None,
    *,
    ref_element: Tensor | None = None,
    cutoff: float = 4.5,
) -> Tensor:
    """Per-sample ``CONTACT`` hinge loss ``mean_(a,b) relu(d_min(a, b) - cutoff)``.

    Always connects back to ``pred`` via a zero-hook so ``loss.backward()`` stays valid on empty
    obligations.
    """
    if not math.isfinite(cutoff) or cutoff <= 0.0:
        raise ValueError(f"cutoff must be finite and > 0; got {cutoff!r}")
    with fp32_autocast_off(pred.device):
        N, A, _ = pred.shape
        zero_hook = pred[:, :0].sum(dim=(1, 2)).float()
        if constraints is None or constraints.contact_mask.shape[1] == 0 or A == 0:
            return pred.new_zeros((N,), dtype=torch.float32) + zero_hook

        am, a2t = _match_leading(N, atom_mask, atom_to_token)
        valid = am.bool()
        if ref_element is not None:
            (elem,) = _match_leading(N, ref_element)
            valid = valid & (elem.long() > 1)
        safe_a2t = torch.where(valid, a2t.long().clamp(min=0), 0)

        B_c = int(constraints.contact_mask.shape[0])
        if B_c == N:
            repeat = 1
        elif B_c > 0 and N % B_c == 0:
            repeat = N // B_c
        else:
            raise ValueError(f"cannot broadcast constraints batch {B_c} to {N}")

        contacts_by_b: list[list[tuple[int, int]]] = []
        for b in range(B_c):
            m_b = constraints.contact_mask[b].bool()
            if not bool(m_b.any()):
                contacts_by_b.append([])
                continue
            ta = constraints.contact_tok_a[b, m_b].long().cpu().tolist()
            tb = constraints.contact_tok_b[b, m_b].long().cpu().tolist()
            contacts_by_b.append(list(zip(ta, tb, strict=True)))

        out: list[Tensor] = []
        for n in range(N):
            pairs = contacts_by_b[n // repeat]
            if not pairs:
                out.append(pred.new_zeros((), dtype=torch.float32) + zero_hook[n])
                continue
            p_n = pred[n].float()
            valid_n = valid[n]
            a2t_n = safe_a2t[n]
            penalties: list[Tensor] = []
            for tok_a, tok_b in pairs:
                atoms_a = (valid_n & (a2t_n == tok_a)).nonzero(as_tuple=True)[0]
                atoms_b = (valid_n & (a2t_n == tok_b)).nonzero(as_tuple=True)[0]
                if atoms_a.numel() == 0 or atoms_b.numel() == 0:
                    continue
                d_min = _min_pair_distance(p_n, atoms_a, atoms_b)
                penalties.append(F.relu(d_min - cutoff))
            if not penalties:
                out.append(pred.new_zeros((), dtype=torch.float32) + zero_hook[n])
            else:
                out.append(torch.stack(penalties).mean() + zero_hook[n])
        return torch.stack(out)
