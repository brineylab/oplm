"""Confidence head (pLDDT, PAE, PDE, resolved, pTM/ipTM) and the symmetrised distogram readout.

Ported from Biohub's ESMFold2 ``ConfidenceHead``, ``RowAttentionPooling``, ``_categorical_mean``
and the pTM/ipTM code (esm/models/esmfold2/{model,layers}.py, Apache-2.0; see
THIRD_PARTY_NOTICES.md), with the released checkpoint's names (``confidence_head.{boundaries,
dist_bin_pairwise_embed, input_embedder.*, folding_trunk, row_attention_pooling,
{plddt,pae,pde,resolved}_layernorm, plddt_weight, pae_head, pde_head, resolved_weight}``).
Modifications: the distance binning is the block-local ``distance_bins`` (spec §4.6); the
pair trunk's residual quirk (``pair + Trunk(pair)`` although ``Trunk`` already carries its own
residuals) is reproduced deliberately; unused upstream modules (``s_norm``,
``s_inputs_to_single``, ``s_input_to_s``) are not ported. pLDDT is on the 0–1 scale, PAE/PDE in Å
(64 bins over 0–32 Å by default).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from oplm.fold.atoms import intra_token_index, scatter_atom_to_token_mean
from oplm.fold.clash import compute_complex_iplddt, compute_has_clash
from oplm.fold.ffn import make_fold_norm
from oplm.fold.pair import distance_bins
from oplm.fold.triattn import build_triattn_kv_lengths
from oplm.fold.trunk import (
    PairStack,
    cuda_bf16_autocast,
    fp32_autocast_off,
    map_rows,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from oplm.fold.configuration_fold import FoldConfig

__all__ = [
    "ConfidenceHead",
    "ConfidenceInputEmbedder",
    "ConfidenceOutput",
    "RowAttentionPooling",
    "categorical_mean",
    "symmetrized_distogram",
    "tm_scores",
]

_EPS = 1e-6


def _project_pair_rows(norm: nn.Module, head: nn.Module, pair: Tensor, chunk: int | None) -> Tensor:
    """Apply ``head(norm(pair[:, sl].float()))`` in row chunks so bf16 CUDA pair stays 1 unit."""
    return map_rows(lambda sl: head(norm(pair[:, sl].float())), pair.shape[1], chunk)


def symmetrized_distogram(head: nn.Linear, z: Tensor) -> Tensor:
    """``distogram_head(z + zᵀ)`` on the fp32 final pair (upstream reads the symmetrised pair)."""
    return head(z + z.transpose(1, 2))


def categorical_mean(logits: Tensor, start: float, end: float) -> Tensor:
    """Expected value over equal-width bins spanning ``[start, end]`` (bin centers)."""
    n_bins = logits.shape[-1]
    edges = torch.linspace(start, end, n_bins + 1, device=logits.device, dtype=torch.float32)
    centers = (edges[:-1] + edges[1:]) / 2
    return logits.float().softmax(dim=-1) @ centers


def tm_scores(
    pae_logits: Tensor, token_mask: Tensor, asym_id: Tensor, *, max_dist: float = 32.0
) -> tuple[Tensor, Tensor, Tensor]:
    """pTM, ipTM and per-chain-pair ipTM from PAE logits (upstream ``model.py:340-386``).

    ``d0 = 1.24 (max(N, 19) − 15)^(1/3) − 1.8`` with ``N`` the valid-token count; pTM is the
    max over frame rows of the masked mean of the expected TM term; ipTM restricts columns to
    other chains (0 for a single chain); ``pair_chains_iptm[c1, c2]`` is the max over rows in
    chain ``c2`` of the mean over columns in chain ``c1``.
    """
    n_bins = pae_logits.shape[-1]
    bin_width = max_dist / n_bins
    centers = torch.arange(0.5 * bin_width, max_dist, bin_width, device=pae_logits.device)
    mask_f = token_mask.float()
    n_res = mask_f.sum(dim=-1, keepdim=True)
    d0 = 1.24 * (n_res.clamp(min=19) - 15) ** (1 / 3) - 1.8
    tm_per_bin = 1 / (1 + (centers[None, :] / d0) ** 2)
    tm_expected = (pae_logits.float().softmax(dim=-1) * tm_per_bin[:, None, None, :]).sum(-1)
    pair = mask_f[:, :, None] * mask_f[:, None, :]
    ptm = ((tm_expected * pair).sum(-1) / (pair.sum(-1) + _EPS)).max(-1).values
    inter = (asym_id[:, :, None] != asym_id[:, None, :]).float() * pair
    iptm = ((tm_expected * inter).sum(-1) / (inter.sum(-1) + _EPS)).max(-1).values
    n_chains = int(asym_id.max().item()) + 1
    chains = torch.zeros(pae_logits.shape[0], n_chains, n_chains, device=pae_logits.device)
    for c1 in range(n_chains):
        cols = (asym_id == c1).float() * mask_f
        row_vals = (tm_expected * cols[:, None, :]).sum(-1) / (cols[:, None, :].sum(-1) + _EPS)
        for c2 in range(n_chains):
            rows = (asym_id == c2) & token_mask
            masked = row_vals.masked_fill(~rows, float("-inf")).max(-1).values
            chains[:, c1, c2] = masked.clamp(min=0.0)
    return ptm, iptm, chains


class ConfidenceInputEmbedder(nn.Module):
    """Checkpoint ``confidence_head.input_embedder``: the pair the confidence trunk starts from."""

    def __init__(self, config: FoldConfig) -> None:
        super().__init__()
        s_in, p, eps = config.single_inputs_width, config.pair_width, config.layer_norm_eps
        self.single_inputs_norm = make_fold_norm(s_in, norm_type=config.norm_type, eps=eps)
        self.pair_norm = make_fold_norm(p, norm_type=config.norm_type, eps=eps)
        self.single_to_pair = nn.Linear(s_in, p, bias=False)
        self.single_to_pair_transpose = nn.Linear(s_in, p, bias=False)
        self.single_to_pair_prod_in1 = nn.Linear(s_in, p, bias=False)
        self.single_to_pair_prod_in2 = nn.Linear(s_in, p, bias=False)
        self.single_to_pair_prod_out = nn.Linear(p, p, bias=False)
        self.row_chunk_size = config.inference_chunk_size
        self.gradient_checkpointing = False

    def forward(
        self, s_inputs: Tensor, z: Tensor, relpos: Tensor | Callable[[slice], Tensor]
    ) -> Tensor:
        """Initial confidence pair; bf16 on CUDA under ``no_grad``, fp32 otherwise."""

        def _impl(s_in: Tensor, z_in: Tensor) -> Tensor:
            s = self.single_inputs_norm(s_in)
            cols = self.single_to_pair_transpose(s)[:, None, :, :]
            prod_cols = self.single_to_pair_prod_in2(s)[:, None, :, :]
            out_dtype = (
                torch.bfloat16 if (z_in.is_cuda and not torch.is_grad_enabled()) else torch.float32
            )

            def rows(sl: slice) -> Tensor:
                si = s[:, sl]
                rp = relpos[:, sl] if isinstance(relpos, torch.Tensor) else relpos(sl)
                zr = self.pair_norm(z_in[:, sl].float()) + rp.float()
                zr = zr + self.single_to_pair(si)[:, :, None, :]
                zr = zr + cols
                zr = zr + self.single_to_pair_prod_out(
                    self.single_to_pair_prod_in1(si)[:, :, None, :] * prod_cols
                )
                return zr.to(out_dtype)

            return map_rows(rows, z_in.shape[1], self.row_chunk_size)

        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(_impl, s_inputs, z, use_reentrant=False)
        return _impl(s_inputs, z)


class RowAttentionPooling(nn.Module):
    """Softmax over columns of a learned score, masked at padded columns, then a projection."""

    def __init__(self, pair_width: int, single_width: int) -> None:
        super().__init__()
        self.attn_proj = nn.Linear(pair_width, 1, bias=False)
        self.out_proj = nn.Linear(pair_width, single_width, bias=False)

    def forward(
        self, z: Tensor, token_mask: Tensor, *, row_chunk_size: int | None = None
    ) -> Tensor:
        mask_bias = torch.where(token_mask[:, None, :], 0.0, -1e9)

        def rows(sl: slice) -> Tensor:
            zr = z[:, sl].float()
            scores = self.attn_proj(zr).squeeze(-1) + mask_bias
            weights = torch.softmax(scores, dim=-1)
            return self.out_proj(torch.einsum("bnm,bnmd->bnd", weights, zr))

        return map_rows(rows, z.shape[1], row_chunk_size)


@dataclass
class ConfidenceOutput:
    """Per-sample confidence tensors; leading dim is ``B · num_samples``."""

    plddt_logits: Tensor  # (N, A, plddt_bins)
    plddt_per_atom: Tensor  # (N, A) in [0, 1]
    plddt: Tensor  # (N, L) masked mean over each token's atoms
    pae_logits: Tensor | None  # (N, L, L, pae_bins); None when return_pair_logits=False
    pae: Tensor  # (N, L, L) Å
    pde_logits: Tensor | None  # (N, L, L, pde_bins); None when return_pair_logits=False
    pde: Tensor
    resolved_logits: Tensor  # (N, A, 2)
    ptm: Tensor  # (N,)
    iptm: Tensor  # (N,)
    pair_chains_iptm: Tensor  # (N, C, C)
    complex_plddt: Tensor  # (N,) mean over valid atoms
    complex_iplddt: Tensor  # (N,) mean over inter-chain interface atoms
    has_clash: Tensor  # (N,) bool steric clash flag


class ConfidenceHead(nn.Module):
    """Checkpoint ``confidence_head``."""

    s_init_proj: nn.Linear | None
    row_attention_pooling: RowAttentionPooling | None

    def __init__(self, config: FoldConfig) -> None:
        super().__init__()
        self.config = config
        self.is_pairformer = config.confidence_block_type == "pairformer"
        self.single_residual = config.confidence_single_residual
        p, eps = config.pair_width, config.layer_norm_eps
        single = config.single_width if self.is_pairformer else config.inputs_token_width
        self.register_buffer(
            "boundaries",
            torch.linspace(
                config.confidence_min_dist,
                config.confidence_max_dist,
                config.confidence_dist_bins - 1,
            ),
        )
        self.dist_bin_pairwise_embed = nn.Embedding(config.confidence_dist_bins, p)
        self.input_embedder = ConfidenceInputEmbedder(config)
        self.folding_trunk = PairStack.from_config(
            config.confidence_blocks,
            config,
            block_type=config.confidence_block_type,
            force_dense_ffn=True,
        )
        if self.is_pairformer:
            self.s_init_proj = nn.Linear(
                config.single_inputs_width, config.single_width, bias=False
            )
            self.row_attention_pooling = None
        else:
            self.s_init_proj = None
            self.row_attention_pooling = RowAttentionPooling(p, config.inputs_token_width)
        self.plddt_layernorm = make_fold_norm(single, norm_type=config.norm_type, eps=eps)
        self.plddt_weight = nn.Parameter(
            torch.zeros(config.max_atoms_per_token, single, config.plddt_bins)
        )
        self.pae_layernorm = make_fold_norm(p, norm_type=config.norm_type, eps=eps)
        self.pae_head = nn.Linear(p, config.pae_bins, bias=False)
        self.pae_head._is_output_head = True  # ty: ignore[unresolved-attribute]  # read by optim
        self.pde_layernorm = make_fold_norm(p, norm_type=config.norm_type, eps=eps)
        self.pde_head = nn.Linear(p, config.pde_bins, bias=False)
        self.pde_head._is_output_head = True  # ty: ignore[unresolved-attribute]  # read by optim
        self.resolved_layernorm = make_fold_norm(single, norm_type=config.norm_type, eps=eps)
        self.resolved_weight = nn.Parameter(torch.zeros(config.max_atoms_per_token, single, 2))

    def forward(
        self,
        *,
        s_inputs: Tensor,
        z: Tensor | list[Tensor],
        relpos: Tensor | Callable[[slice], Tensor],
        coords: Tensor,
        distogram_atom_idx: Tensor,
        token_mask: Tensor,
        atom_to_token: Tensor,
        atom_mask: Tensor,
        asym_id: Tensor,
        return_pair_logits: bool = True,
        ref_element: Tensor | None = None,
        token_bonds_src: Tensor | None = None,
        token_bonds_dst: Tensor | None = None,
        token_bonds_mask: Tensor | None = None,
        atom_bonds_src: Tensor | None = None,
        atom_bonds_dst: Tensor | None = None,
        atom_bonds_mask: Tensor | None = None,
    ) -> ConfidenceOutput:
        """Score ``coords (B·S, A, 3)`` against the base-batch trunk tensors, per sample.

        Row ``b · S + j`` of every output is sample ``j`` of example ``b``. The pair embedding
        that does not depend on coordinates is computed once; each sample then runs the pair
        trunk on its own, so memory does not grow with the sample count. Pass a 1-element
        ``[z]`` list to transfer sole ownership so ``z`` is freed immediately after
        ``input_embedder`` (even while ``nn.Module.__call__`` holds ``kwargs``), and pass
        ``return_pair_logits=False`` at inference to discard ``pae_logits`` and ``pde_logits``
        as soon as their summary metrics are computed.

        Raises:
            ValueError: ``coords.shape[0]`` is not a multiple of the trunk batch ``z.shape[0]``.
        """
        z_t = z if isinstance(z, torch.Tensor) else z.pop()
        del z
        if coords.shape[0] % z_t.shape[0]:
            raise ValueError(
                f"coords batch {coords.shape[0]} is not a multiple of "
                f"the trunk batch {z_t.shape[0]}"
            )
        num_samples = coords.shape[0] // z_t.shape[0]
        device = z_t.device
        with fp32_autocast_off(device):  # logits and scores stay fp32 (spec §5.4)
            base = self.input_embedder(s_inputs, z_t, relpos)
            del z_t  # drop sole-owner caller reference before scoring samples
            per_sample = [
                self._score(
                    base,
                    coords[j::num_samples],
                    distogram_atom_idx,
                    token_mask,
                    atom_to_token,
                    atom_mask,
                    asym_id,
                    s_inputs=s_inputs,
                    return_pair_logits=return_pair_logits,
                    ref_element=ref_element,
                    token_bonds_src=token_bonds_src,
                    token_bonds_dst=token_bonds_dst,
                    token_bonds_mask=token_bonds_mask,
                    atom_bonds_src=atom_bonds_src,
                    atom_bonds_dst=atom_bonds_dst,
                    atom_bonds_mask=atom_bonds_mask,
                )
                for j in range(num_samples)
            ]
        stacked: dict[str, Tensor | None] = {}
        for f in fields(ConfidenceOutput):
            vals = [getattr(o, f.name) for o in per_sample]
            stacked[f.name] = None if vals[0] is None else torch.stack(vals, 1).flatten(0, 1)
        return ConfidenceOutput(**stacked)  # ty: ignore[invalid-argument-type]  # dataclass fields match stacked keys

    def _atom_readouts(self, single: Tensor, atom_to_token: Tensor) -> tuple[Tensor, Tensor]:
        """Contract ``plddt_weight`` and ``resolved_weight`` at token resolution, then gather."""
        k_max = self.plddt_weight.shape[0]
        slot = intra_token_index(atom_to_token).clamp(max=k_max - 1)
        flat_idx = atom_to_token * k_max + slot  # (B, A)
        plddt_tok = torch.einsum("nlc,kcb->nlkb", self.plddt_layernorm(single), self.plddt_weight)
        plddt_logits = plddt_tok.flatten(1, 2).gather(
            1, flat_idx[..., None].expand(-1, -1, self.plddt_weight.shape[-1])
        )
        resolved_tok = torch.einsum(
            "nlc,kcb->nlkb", self.resolved_layernorm(single), self.resolved_weight
        )
        resolved_logits = resolved_tok.flatten(1, 2).gather(
            1, flat_idx[..., None].expand(-1, -1, self.resolved_weight.shape[-1])
        )
        return plddt_logits, resolved_logits

    def _score(
        self,
        base: Tensor,
        coords: Tensor,
        distogram_atom_idx: Tensor,
        token_mask: Tensor,
        atom_to_token: Tensor,
        atom_mask: Tensor,
        asym_id: Tensor,
        *,
        s_inputs: Tensor | None = None,
        return_pair_logits: bool = True,
        ref_element: Tensor | None = None,
        token_bonds_src: Tensor | None = None,
        token_bonds_dst: Tensor | None = None,
        token_bonds_mask: Tensor | None = None,
        atom_bonds_src: Tensor | None = None,
        atom_bonds_dst: Tensor | None = None,
        atom_bonds_mask: Tensor | None = None,
    ) -> ConfidenceOutput:
        """One sample per example: ``base`` and ``coords`` share the batch dimension."""
        if self.is_pairformer and s_inputs is None:
            raise ValueError("Pairformer ConfidenceHead requires s_inputs.")
        rep_coords = torch.gather(
            coords.float(), 1, distogram_atom_idx[..., None].expand(-1, -1, 3)
        )
        pair_mask = token_mask[:, :, None].float() * token_mask[:, None, :].float()
        triattn_kv_lengths = build_triattn_kv_lengths(token_mask) if self.is_pairformer else None
        chunk = self.input_embedder.row_chunk_size
        n_tok = base.shape[1]
        s_conf: Tensor | None = None
        if not torch.is_grad_enabled():
            trunk_dtype = torch.bfloat16 if base.is_cuda else base.dtype
            boundaries = self.boundaries
            assert isinstance(boundaries, torch.Tensor)

            def add_dist_rows(sl: slice) -> Tensor:
                d = torch.cdist(
                    rep_coords[:, sl], rep_coords, compute_mode="donot_use_mm_for_euclid_dist"
                )
                bins = (d.unsqueeze(-1) > boundaries).sum(-1).long()
                return (base[:, sl].float() + self.dist_bin_pairwise_embed(bins).float()).to(
                    trunk_dtype
                )

            trunk_in = map_rows(add_dist_rows, n_tok, chunk)
            with cuda_bf16_autocast(base.is_cuda):
                if self.is_pairformer:
                    assert self.s_init_proj is not None and s_inputs is not None
                    s_init = self.s_init_proj(s_inputs.float()).to(trunk_in.dtype)
                    delta, s_conf = self.folding_trunk(
                        trunk_in,
                        pair_mask,
                        s=s_init,
                        token_mask=token_mask,
                        triattn_kv_lengths=triattn_kv_lengths,
                    )
                else:
                    delta = self.folding_trunk(trunk_in, pair_mask)
            if self.single_residual:
                scored = delta
                del trunk_in, delta
            else:
                # In-place residual on freshly allocated trunk_in (ESMFold2 double-residual parity);
                # stays bf16 on CUDA to avoid a 2-unit fp32 pair copy.
                scored = trunk_in.add_(delta.to(trunk_in.dtype))
                del trunk_in, delta
        else:
            bins = distance_bins(
                rep_coords,
                self.boundaries,  # ty: ignore[invalid-argument-type]  # registered buffer
            )
            pair = base + self.dist_bin_pairwise_embed(bins)
            with cuda_bf16_autocast(pair.is_cuda):
                # bf16 pair stream on CUDA, as the main trunk; an fp32 input would run the fused
                # trimul in fp32 at twice the memory (docs/fold.md, *Inference memory and maximum
                # length*). Training and inference both come through here.
                trunk_in = pair.to(torch.bfloat16) if pair.is_cuda else pair
                if self.single_residual:
                    del pair
                if self.is_pairformer:
                    assert self.s_init_proj is not None and s_inputs is not None
                    s_init = self.s_init_proj(s_inputs.float()).to(trunk_in.dtype)
                    delta, s_conf = self.folding_trunk(
                        trunk_in,
                        pair_mask,
                        s=s_init,
                        token_mask=token_mask,
                        triattn_kv_lengths=triattn_kv_lengths,
                    )
                else:
                    delta = self.folding_trunk(trunk_in, pair_mask)
            if self.single_residual:
                scored = delta.float()
                del trunk_in, delta
            else:
                scored = pair + delta.float()
                del pair, trunk_in, delta

        if self.is_pairformer:
            assert s_conf is not None
            single = s_conf.float()
        else:
            assert self.row_attention_pooling is not None
            single = self.row_attention_pooling(scored, token_mask, row_chunk_size=chunk)
        pae_logits_t = _project_pair_rows(self.pae_layernorm, self.pae_head, scored, chunk)
        pae = categorical_mean(pae_logits_t, 0.0, self.config.pae_max_dist)
        ptm, iptm, pair_chains_iptm = tm_scores(
            pae_logits_t, token_mask, asym_id, max_dist=self.config.pae_max_dist
        )
        pae_logits: Tensor | None = pae_logits_t
        del pae_logits_t
        if not return_pair_logits:
            del pae_logits
            pae_logits = None

        pde_logits_t = _project_pair_rows(self.pde_layernorm, self.pde_head, scored, chunk)
        del scored
        pde = categorical_mean(pde_logits_t, 0.0, self.config.pae_max_dist)
        pde_logits: Tensor | None = pde_logits_t
        del pde_logits_t
        if not return_pair_logits:
            del pde_logits
            pde_logits = None

        plddt_logits, resolved_logits = self._atom_readouts(single, atom_to_token)
        plddt_per_atom = categorical_mean(plddt_logits, 0.0, 1.0)
        plddt = scatter_atom_to_token_mean(
            plddt_per_atom[..., None], atom_to_token, n_tok, atom_mask
        )[..., 0]
        atom_f = atom_mask.float()
        complex_plddt = (plddt_per_atom * atom_f).sum(-1) / atom_f.sum(-1).clamp(min=1.0)
        complex_iplddt = compute_complex_iplddt(
            plddt_per_atom, coords, asym_id, atom_to_token, atom_mask
        )
        has_clash = (
            compute_has_clash(
                coords,
                asym_id,
                atom_to_token,
                atom_mask,
                ref_element,
                token_bonds_src=token_bonds_src,
                token_bonds_dst=token_bonds_dst,
                token_bonds_mask=token_bonds_mask,
                atom_bonds_src=atom_bonds_src,
                atom_bonds_dst=atom_bonds_dst,
                atom_bonds_mask=atom_bonds_mask,
            )
            if ref_element is not None
            else torch.zeros(coords.shape[0], dtype=torch.bool, device=coords.device)
        )
        return ConfidenceOutput(
            plddt_logits=plddt_logits,
            plddt_per_atom=plddt_per_atom,
            plddt=plddt,
            pae_logits=pae_logits,
            pae=pae,
            pde_logits=pde_logits,
            pde=pde,
            resolved_logits=resolved_logits,
            ptm=ptm,
            iptm=iptm,
            pair_chains_iptm=pair_chains_iptm,
            complex_plddt=complex_plddt,
            complex_iplddt=complex_iplddt,
            has_clash=has_clash,
        )
