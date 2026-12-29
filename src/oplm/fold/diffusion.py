"""Diffusion structure head: conditioning, adaptive-norm pair-bias blocks, EDM denoiser, sampler.

Ported from Biohub's ESMFold2 ``FourierEmbedding``, ``AdaptiveLayerNorm``, ``AttentionPairBias``,
``ConditionedTransitionBlock``, ``DiffusionTransformer``, ``DiffusionConditioning``,
``DiffusionModule`` and ``DiffusionStructureHead`` (esm/models/esmfold2/layers.py, Apache-2.0;
see THIRD_PARTY_NOTICES.md). Names follow the released checkpoint: one
``token_transformer.layers.N`` holds the attention and transition halves of a block
(``input_layernorm``/``post_attention_layernorm`` adaptive norms, ``attn_gate``/``mlp_gate``
output gates, ``self_attn.{q,k,v,gate,o}_proj``, ``pair_norm``, ``pair_bias_proj``, ``mlp``).
Modifications: attention is milestone 0's ``pair_biased_attention`` (FlexAttention / dense
oracle) with a precomputed block mask, and padded query rows are zeroed; the denoiser takes the
conditioned pair and the atom conditioning as arguments so the sampler computes them once; the
sampler takes a ``torch.Generator``; the sigma cap truncates the schedule exactly as upstream.
Precision (spec §5.4): coordinates, preconditioning, alignment and the sampler are fp32 whatever
the caller's autocast (``prepare``, ``denoise``, ``sample``, the augmentation and the alignment
disable it locally); the pair-conditioning transitions re-enable bf16 autocast on CUDA as upstream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from oplm.fold.atoms import AtomDecoder, AtomEncoder, build_3d_rope
from oplm.fold.attention import (
    pair_bias_block_mask,
    pair_biased_attention,
    resolve_attention_backend,
    sliding_window_block_mask,
)
from oplm.fold.ffn import Transition, make_fold_ffn, make_fold_norm, map_rows
from oplm.fold.moe import modality_1d_groups, moe_checkpoint_context
from oplm.fold.trunk import cuda_bf16_autocast, fp32_autocast_off

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor
    from torch.nn.attention.flex_attention import BlockMask

    from oplm.fold.attention import AttentionBackend
    from oplm.fold.configuration_fold import FoldConfig

__all__ = [
    "AdaptiveLayerNorm",
    "DenoiserInputs",
    "DiffusionBlock",
    "DiffusionConditioning",
    "DiffusionTransformer",
    "FourierEmbedding",
    "PairBiasAttention",
    "StructureHead",
    "center_random_augmentation",
    "mask_unresolved_coords",
    "random_rotations",
    "weighted_rigid_align",
]


class FourierEmbedding(nn.Module):
    """``cos(2π (t · w + b))``; ``frequencies``/``phases`` are random persistent buffers (ckpt)."""

    frequencies: Tensor
    phases: Tensor

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer("frequencies", torch.randn(dim))
        self.register_buffer("phases", torch.randn(dim))

    def forward(self, t: Tensor) -> Tensor:
        return torch.cos(2 * math.pi * (t[:, None] * self.frequencies + self.phases))


class AdaptiveLayerNorm(nn.Module):
    """``sigmoid(gate(LN_w(s))) · LN(a) + shift(LN_w(s))``; children are checkpoint-named."""

    def __init__(
        self,
        width: int,
        cond_width: int,
        *,
        norm_type: str = "layernorm",
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.cond_norm = make_fold_norm(cond_width, norm_type=norm_type, eps=eps, bias=False)
        self.gate_proj = nn.Linear(cond_width, width, bias=True)
        self.gate_proj._is_adaln = True  # ty: ignore[unresolved-attribute]  # read by optim
        self.shift_proj = nn.Linear(cond_width, width, bias=False)
        self.shift_proj._is_adaln = True  # ty: ignore[unresolved-attribute]  # read by optim

    def forward(self, a: Tensor, s: Tensor) -> Tensor:
        a_norm = F.layer_norm(a, (a.shape[-1],), eps=self.eps)
        s_norm = self.cond_norm(s)
        return torch.sigmoid(self.gate_proj(s_norm)) * a_norm + self.shift_proj(s_norm)


def _output_gate(width: int) -> nn.Linear:
    """Zero-weight, −2-bias gate (spec §5.4); tags keep ``_init_weights`` from overwriting it."""
    gate = nn.Linear(width, width, bias=True)
    gate._init_zero = True  # ty: ignore[unresolved-attribute]  # read by _init_weights
    gate._init_bias = -2.0  # ty: ignore[unresolved-attribute]  # read by _init_weights
    gate._is_sigmoid_gate = True  # ty: ignore[unresolved-attribute]  # read by optim
    nn.init.zeros_(gate.weight)
    nn.init.constant_(gate.bias, -2.0)
    return gate


class PairBiasAttention(nn.Module):
    """Multi-head attention with an additive per-head pair bias and a sigmoid value gate."""

    def __init__(self, width: int, heads: int, *, backend: AttentionBackend = "auto") -> None:
        super().__init__()
        self.heads, self.head_dim, self.backend = heads, width // heads, backend
        self.q_proj = nn.Linear(width, width, bias=True)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.gate_proj = nn.Linear(width, width, bias=False)
        self.gate_proj._is_sigmoid_gate = True  # ty: ignore[unresolved-attribute]  # read by optim
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(
        self, x: Tensor, bias: Tensor, key_mask: Tensor, block_mask: BlockMask | None = None
    ) -> Tensor:
        B, L, _ = x.shape

        def heads(t: Tensor) -> Tensor:
            return t.view(B, L, self.heads, self.head_dim).transpose(1, 2)

        q, k, v = heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x))
        g = torch.sigmoid(heads(self.gate_proj(x)))
        ctx = pair_biased_attention(
            q, k, v, bias, key_mask, backend=self.backend, block_mask=block_mask
        )
        return self.o_proj((g * ctx).transpose(1, 2).reshape(B, L, -1))


class DiffusionBlock(nn.Module):
    """One ``token_transformer.layers.N``: gated pair-bias attention then a gated transition."""

    def __init__(self, config: FoldConfig) -> None:
        super().__init__()
        w, p, eps = config.token_width, config.pair_width, config.layer_norm_eps
        self.input_layernorm = AdaptiveLayerNorm(w, w, norm_type=config.norm_type, eps=eps)
        self.self_attn = PairBiasAttention(
            w, config.diffusion_heads, backend=config.attention_backend
        )
        self.pair_norm = make_fold_norm(p, norm_type=config.norm_type, eps=eps)
        self.pair_bias_proj = nn.Linear(p, config.diffusion_heads, bias=False)
        self.attn_gate = _output_gate(w)
        self.post_attention_layernorm = AdaptiveLayerNorm(w, w, norm_type=config.norm_type, eps=eps)
        self._mlp_is_moe = config.diffusion_ffn_type == "moe"
        self.mlp = make_fold_ffn(
            w,
            config.diffusion_transition_multiplier * w,
            ffn_type=config.diffusion_ffn_type,
            moe_kwargs=config.moe_kwargs(num_groups=4) if self._mlp_is_moe else None,
        )
        self.mlp_gate = _output_gate(w)

    def project_pair_bias(self, z: Tensor) -> Tensor:
        """Project conditioned pair ``(B, I, L, P)`` -> ``(B, H, I, L)``."""
        return self.pair_bias_proj(self.pair_norm(z)).permute(0, 3, 1, 2)

    def forward(
        self,
        a: Tensor,
        s: Tensor,
        z: Tensor | None,
        token_mask: Tensor,
        block_mask: BlockMask | None = None,
        *,
        pair_bias: Tensor | None = None,
        mol_type: Tensor | None = None,
    ) -> Tensor:
        if pair_bias is None:
            if z is None:
                raise ValueError("either z or pair_bias must be provided")
            bias = self.project_pair_bias(z)
        else:
            bias = pair_bias
        x = self.input_layernorm(a, s)
        attn = self.self_attn(x, bias, token_mask, block_mask) * token_mask[..., None].to(a.dtype)
        a = a + torch.sigmoid(self.attn_gate(s)) * attn
        x = self.post_attention_layernorm(a, s)
        if self._mlp_is_moe:
            group_ids = modality_1d_groups(mol_type) if mol_type is not None else None
            mlp_out = self.mlp(x, group_ids=group_ids, valid_mask=token_mask)
        else:
            mlp_out = self.mlp(x)
        return a + torch.sigmoid(self.mlp_gate(s)) * mlp_out


class DiffusionTransformer(nn.Module):
    """Checkpoint ``token_transformer``."""

    def __init__(self, config: FoldConfig) -> None:
        super().__init__()
        self.heads = config.diffusion_heads
        self.row_chunk_size = config.inference_chunk_size
        self.has_moe: bool = config.diffusion_ffn_type == "moe"
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList(
            [DiffusionBlock(config) for _ in range(config.diffusion_blocks)]
        )

    def project_pair_biases(self, z: Tensor) -> Tensor:
        """Project conditioned pair ``(B, L, L, P)`` -> ``(num_layers, B, H, L, L)``.

        Stored in ``bfloat16`` on CUDA (62% smaller than fp32 ``z`` at width 256 / 16 heads)
        and ``float32`` on CPU. Under ``no_grad``, pre-allocates one output tensor and fills
        ``row_chunk_size`` query-row slices directly with zero stack/permute copies.
        """
        out_dtype = torch.bfloat16 if z.is_cuda else torch.float32
        num_layers = len(self.layers)
        b, n, _, _ = z.shape
        if not torch.is_grad_enabled():
            out = z.new_empty((num_layers, b, self.heads, n, n), dtype=out_dtype)
            step = self.row_chunk_size or n
            for i in range(0, n, step):
                sl = slice(i, min(i + step, n))
                zc = z[:, sl]
                for idx, layer in enumerate(self.layers):
                    assert isinstance(layer, DiffusionBlock)
                    out[idx, :, :, sl, :] = layer.project_pair_bias(zc).to(out_dtype)
            return out
        use_ckpt = self.gradient_checkpointing and self.training
        biases = []
        for layer in self.layers:
            assert isinstance(layer, DiffusionBlock)
            pb = (
                checkpoint(layer.project_pair_bias, z, use_reentrant=False)
                if use_ckpt
                else layer.project_pair_bias(z)
            )
            biases.append(pb.to(out_dtype))
        return torch.stack(biases, dim=0)

    def forward(
        self,
        a: Tensor,
        s: Tensor,
        z: Tensor | None,
        token_mask: Tensor,
        block_mask: BlockMask | None = None,
        *,
        pair_biases: Tensor | None = None,
        mol_type: Tensor | None = None,
    ) -> Tensor:
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for idx, layer in enumerate(self.layers):
            pb = pair_biases[idx] if pair_biases is not None else None
            if use_ckpt:

                def _block(
                    a_in: Tensor,
                    s_in: Tensor,
                    z_in: Tensor | None,
                    pb_in: Tensor | None,
                    blk: nn.Module = layer,
                ) -> Tensor:
                    return blk(
                        a_in,
                        s_in,
                        z_in,
                        token_mask,
                        block_mask,
                        pair_bias=pb_in,
                        mol_type=mol_type,
                    )

                if self.has_moe:
                    a = checkpoint(
                        _block,
                        a,
                        s,
                        z,
                        pb,
                        use_reentrant=False,
                        context_fn=moe_checkpoint_context,
                    )
                else:
                    a = checkpoint(_block, a, s, z, pb, use_reentrant=False)
            else:
                a = layer(a, s, z, token_mask, block_mask, pair_bias=pb, mol_type=mol_type)
        return a


class DiffusionConditioning(nn.Module):
    """Checkpoint ``conditioning``: pair conditioning (once per call) and noise-aware single."""

    def __init__(self, config: FoldConfig) -> None:
        super().__init__()
        self.is_pairformer = config.trunk_block_type == "pairformer"
        p, w = config.pair_width, config.token_width
        s_in = (
            config.single_width + config.single_inputs_width
            if self.is_pairformer
            else config.single_inputs_width
        )
        mult, eps, nt = (
            config.diffusion_transition_multiplier,
            config.layer_norm_eps,
            config.norm_type,
        )
        self.sigma_data = config.sigma_data
        self.fourier = FourierEmbedding(config.fourier_dim)
        self.pair_input_norm = make_fold_norm(2 * p, norm_type=nt, eps=eps)
        self.pair_proj = nn.Linear(2 * p, p, bias=False)
        self.row_chunk_size = config.inference_chunk_size
        self.pair_transition_0 = Transition(p, mult, norm_type=nt, eps=eps)
        self.pair_transition_1 = Transition(p, mult, norm_type=nt, eps=eps)
        self.single_input_norm = make_fold_norm(s_in, norm_type=nt, eps=eps)
        self.single_proj = nn.Linear(s_in, w, bias=False)
        self.single_transition_0 = Transition(w, mult, norm_type=nt, eps=eps)
        self.single_transition_1 = Transition(w, mult, norm_type=nt, eps=eps)
        self.noise_norm = make_fold_norm(config.fourier_dim, norm_type=nt, eps=eps)
        self.noise_proj = nn.Linear(config.fourier_dim, w, bias=False)
        self.gradient_checkpointing = False

    def pair(self, z_trunk: Tensor, relpos: Tensor | Callable[[slice], Tensor]) -> Tensor:
        """``cat[z_trunk, relpos] -> LN -> proj -> two residual transitions`` (fp32 out).

        Per position, so at inference it runs ``inference_chunk_size`` rows at a time
        (:func:`~oplm.fold.trunk.map_rows`).
        """

        def _pair_impl(z_in: Tensor) -> Tensor:
            def rows(sl: slice) -> Tensor:
                rp = relpos[:, sl] if isinstance(relpos, torch.Tensor) else relpos(sl)
                z = self.pair_proj(
                    self.pair_input_norm(torch.cat([z_in[:, sl].float(), rp.float()], -1))
                )
                with cuda_bf16_autocast(z.is_cuda):
                    z = z + self.pair_transition_0(z)
                    z = z + self.pair_transition_1(z)
                return z.float()

            return map_rows(rows, z_in.shape[1], self.row_chunk_size)

        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(_pair_impl, z_trunk, use_reentrant=False)
        return _pair_impl(z_trunk)

    def single(self, s_inputs: Tensor, t_hat: Tensor, *, s_trunk: Tensor | None = None) -> Tensor:
        """``proj(LN(s_cat)) + noise_proj(LN(fourier(0.25 log(t/σ_d))))``, two transitions."""
        if self.is_pairformer:
            if s_trunk is None:
                raise ValueError("Pairformer DiffusionConditioning requires s_trunk.")
            s_cat = torch.cat([s_trunk.float(), s_inputs.float()], dim=-1)
        else:
            s_cat = s_inputs.float()
        s = self.single_proj(self.single_input_norm(s_cat))
        c_noise = 0.25 * torch.log((t_hat.float() / self.sigma_data).clamp(min=1e-20))
        n = self.noise_proj(self.noise_norm(self.fourier(c_noise)))
        s = s + n[:, None, :]
        s = s + self.single_transition_0(s)
        return s + self.single_transition_1(s)


@dataclass
class DenoiserInputs:
    """Everything that is constant across the denoising steps of one sampling call.

    All tensors except ``pair_biases`` are already expanded to ``B · num_samples`` rows.
    """

    s_inputs: Tensor
    pair_biases: Tensor  # (num_layers, B, H, L, L) precomputed DiT biases, base batch
    c: Tensor  # (B·S, A, atom) atom conditioning
    rope: tuple[Tensor, Tensor]
    atom_mask: Tensor  # (B·S, A) bool
    atom_to_token: Tensor
    token_mask: Tensor  # (B·S, L) bool
    s_trunk: Tensor | None = None  # (B·S, L, single_width) for pairformer trunks
    mol_type: Tensor | None = None  # (B·S, L) modality IDs for MoE routing
    token_block_mask: BlockMask | None = None
    atom_block_mask: BlockMask | None = None


def random_rotations(
    n: int, *, device: torch.device, dtype: torch.dtype, generator: torch.Generator | None = None
) -> Tensor:
    """``(n, 3, 3)`` rotations from sign-normalised random quaternions (upstream)."""
    q = torch.randn((n, 4), dtype=dtype, device=device, generator=generator)
    scale = torch.sqrt((q * q).sum(dim=1))
    signs = torch.where(q[:, 0] < 0, -scale, scale)
    q = q / signs[:, None]
    r, i, j, k = torch.unbind(q, dim=-1)
    two_s = 2.0 / (q * q).sum(dim=-1)
    return torch.stack(
        [
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ],
        dim=-1,
    ).reshape(n, 3, 3)


def center_random_augmentation(
    x: Tensor, atom_mask: Tensor, *, generator: torch.Generator | None = None
) -> Tensor:
    """Masked centering, a random rotation per sample, then a ``N(0, I)`` translation (Å)."""
    with fp32_autocast_off(x.device):
        mask = atom_mask[..., None].to(x.dtype)
        x = x - (x * mask).sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        rot = random_rotations(x.shape[0], device=x.device, dtype=x.dtype, generator=generator)
        x = torch.einsum("bmd,bds->bms", x, rot)
        shift = torch.randn((x.shape[0], 1, 3), dtype=x.dtype, device=x.device, generator=generator)
        return x + shift


def mask_unresolved_coords(x_aug: Tensor, resolved: Tensor) -> Tensor:
    """Replace unresolved coordinates with the sample's augmented resolved centroid (fp32).

    Prevents unresolved atoms (which sit at ``(0, 0, 0)`` in the target tensor while still
    having ``atom_mask == True``) from being carried to ``-R * mu_res + shift`` by
    :func:`center_random_augmentation` and leaking the crystallographic offset into the denoiser.
    Samples with no resolved atoms map to zeros.
    """
    with fp32_autocast_off(x_aug.device):
        x = x_aug.float()
        w = resolved[..., None].to(x.dtype)
        mu = (x * w).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp(min=1.0)
        return torch.where(resolved[..., None], x, mu)


def weighted_rigid_align(x: Tensor, x_gt: Tensor, weights: Tensor) -> Tensor:
    """Weighted Kabsch in fp32: ``x`` superposed onto ``x_gt`` (upstream)."""
    with fp32_autocast_off(x.device):
        w = weights[..., None].float()
        denom = w.sum(dim=1, keepdim=True).clamp(min=1e-8)
        mu = (x.float() * w).sum(dim=1, keepdim=True) / denom
        mu_gt = (x_gt.float() * w).sum(dim=1, keepdim=True) / denom
        x_c, gt_c = x.float() - mu, x_gt.float() - mu_gt
        h = torch.einsum("bni,bnj->bij", w * gt_c, x_c)
        u, _, vh = torch.linalg.svd(h, driver="gesvd" if h.is_cuda else None)
        det = torch.linalg.det(u @ vh)
        d = torch.ones(h.shape[0], 3, device=h.device, dtype=h.dtype)
        d[:, 2] = det
        rot = u @ torch.diag_embed(d) @ vh
        return x_c @ rot.transpose(-1, -2) + mu_gt


class StructureHead(nn.Module):
    """Checkpoint ``structure_head``: the EDM denoiser and the Karras sampler."""

    edr_norm: nn.Module | None
    edr_proj: nn.Linear | None

    def __init__(self, config: FoldConfig) -> None:
        super().__init__()
        self.config = config
        self.sigma_data = config.sigma_data
        eps, nt = config.layer_norm_eps, config.norm_type
        diff_atom_w = config.resolved_diffusion_atom_width
        atom_ffn_type = (
            "swiglu" if config.diffusion_ffn_type == "moe" else config.diffusion_ffn_type
        )
        self.conditioning = DiffusionConditioning(config)
        self.coords_linear = nn.Linear(3, diff_atom_w, bias=False)
        self.atom_encoder = AtomEncoder(
            config,
            out_width=config.token_width,
            num_blocks=config.diffusion_atom_blocks,
            heads=config.diffusion_atom_heads,
            atom_width=diff_atom_w,
            atom_attn_dtype=config.atom_attn_dtype,
            ffn_hidden=config.atom_ffn_hidden_size,
            ffn_type=atom_ffn_type,
            norm_type=nt,
        )
        self.single_to_token = nn.Linear(config.token_width, config.token_width, bias=False)
        self.single_to_token._init_zero = True  # ty: ignore[unresolved-attribute]  # read by _init_weights
        nn.init.zeros_(self.single_to_token.weight)
        self.single_step_norm = make_fold_norm(config.token_width, norm_type=nt, eps=eps)
        if config.edr_enabled:
            self.edr_norm = make_fold_norm(config.token_width, norm_type=nt, eps=eps, bias=False)
            self.edr_proj = nn.Linear(config.token_width, config.token_width, bias=False)
            self.edr_proj._init_zero = True  # ty: ignore[unresolved-attribute]  # read by _init_weights
            nn.init.zeros_(self.edr_proj.weight)
        else:
            self.edr_norm = None
            self.edr_proj = None
        self.token_transformer = DiffusionTransformer(config)
        self.token_norm = make_fold_norm(config.token_width, norm_type=nt, eps=eps)
        self.atom_decoder = AtomDecoder(
            config,
            num_blocks=config.diffusion_atom_blocks,
            heads=config.diffusion_atom_heads,
            atom_width=diff_atom_w,
            atom_attn_dtype=config.atom_attn_dtype,
            ffn_hidden=config.atom_ffn_hidden_size,
            ffn_type=atom_ffn_type,
            norm_type=nt,
        )

    def prepare(
        self,
        *,
        s_inputs: Tensor,
        z_trunk: Tensor,
        relpos: Tensor | Callable[[slice], Tensor],
        atom_features: Tensor,
        rope: tuple[Tensor, Tensor],
        atom_mask: Tensor,
        atom_to_token: Tensor,
        token_mask: Tensor,
        num_samples: int,
        s_trunk: Tensor | None = None,
        mol_type: Tensor | None = None,
        ref_pos: Tensor | None = None,
        ref_space_uid: Tensor | None = None,
    ) -> DenoiserInputs:
        """Condition the pair, embed the atoms, then :meth:`expand` to ``num_samples`` rows."""
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1; got {num_samples!r}")
        cfg = self.config
        if cfg.trunk_block_type == "pairformer" and s_trunk is None:
            raise ValueError("Pairformer StructureHead requires s_trunk.")
        in_head_dim = cfg.resolved_input_atom_width // cfg.resolved_input_atom_heads
        diff_head_dim = cfg.resolved_diffusion_atom_width // cfg.diffusion_atom_heads
        if diff_head_dim != in_head_dim and (ref_pos is None or ref_space_uid is None):
            raise ValueError(
                "ref_pos and ref_space_uid are required when diffusion atom head_dim "
                f"({diff_head_dim}) differs from input atom head_dim ({in_head_dim})."
            )
        with fp32_autocast_off(s_inputs.device):
            if diff_head_dim != in_head_dim:
                assert ref_pos is not None and ref_space_uid is not None
                diff_rope = build_3d_rope(
                    ref_pos,
                    ref_space_uid,
                    head_dim=diff_head_dim,
                    spatial_pairs_per_axis=cfg.spatial_rope_pairs_per_axis,
                    uid_pairs=cfg.uid_rope_pairs,
                    spatial_base=cfg.spatial_rope_base,
                    uid_base=cfg.uid_rope_base,
                    atom_attn_dtype=cfg.atom_attn_dtype,
                )
            else:
                diff_rope = rope
            z_cond = self.conditioning.pair(z_trunk, relpos)
            pair_biases = self.token_transformer.project_pair_biases(z_cond)
            del z_cond
            c = self.atom_encoder.embed(atom_features)
            flex = resolve_attention_backend(pair_biases, cfg.attention_backend) == "flex"
            base = DenoiserInputs(
                s_inputs=s_inputs,
                pair_biases=pair_biases,
                c=c,
                rope=diff_rope,
                atom_mask=atom_mask,
                atom_to_token=atom_to_token,
                token_mask=token_mask,
                s_trunk=s_trunk if cfg.trunk_block_type == "pairformer" else None,
                mol_type=mol_type,
                token_block_mask=pair_bias_block_mask(token_mask) if flex else None,
                atom_block_mask=(
                    sliding_window_block_mask(atom_mask, cfg.atom_window // 2) if flex else None
                ),
            )
        return self.expand(base, num_samples)

    def expand(self, inp: DenoiserInputs, num_samples: int) -> DenoiserInputs:
        """Repeat every per-sample tensor of a one-sample ``DenoiserInputs`` ``num_samples`` times.

        ``pair_biases`` stays at the base batch (broadcast inside attention); the block masks are
        rebuilt for the expanded masks. Returns ``inp`` itself for ``num_samples == 1``.
        """
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1; got {num_samples!r}")
        if num_samples == 1:
            return inp

        def rep(t: Tensor) -> Tensor:
            return t.repeat_interleave(num_samples, dim=0)

        with fp32_autocast_off(inp.pair_biases.device):
            atom_mask_s, token_mask_s = rep(inp.atom_mask), rep(inp.token_mask)
            flex = (
                resolve_attention_backend(inp.pair_biases, self.config.attention_backend) == "flex"
            )
            return DenoiserInputs(
                s_inputs=rep(inp.s_inputs),
                pair_biases=inp.pair_biases,
                c=rep(inp.c),
                rope=(rep(inp.rope[0]), rep(inp.rope[1])),
                atom_mask=atom_mask_s,
                atom_to_token=rep(inp.atom_to_token),
                token_mask=token_mask_s,
                s_trunk=None if inp.s_trunk is None else rep(inp.s_trunk),
                mol_type=None if inp.mol_type is None else rep(inp.mol_type),
                token_block_mask=pair_bias_block_mask(token_mask_s) if flex else None,
                atom_block_mask=(
                    sliding_window_block_mask(atom_mask_s, self.config.atom_window // 2)
                    if flex
                    else None
                ),
            )

    def denoise(
        self,
        x_noisy: Tensor,
        t_hat: Tensor,
        inp: DenoiserInputs,
        *,
        edr_passes: int | None = None,
    ) -> Tensor:
        """EDM-preconditioned denoiser: ``c_skip · x + c_out · F(c_in · x, c_noise)`` (fp32)."""
        with fp32_autocast_off(x_noisy.device):
            sigma = self.sigma_data
            t = t_hat.float().reshape(-1)
            if t.numel() == 1:
                t = t.expand(x_noisy.shape[0])
            x_noisy = x_noisy.float()
            s = self.conditioning.single(inp.s_inputs, t, s_trunk=inp.s_trunk)
            r_noisy = x_noisy / torch.sqrt(t * t + sigma * sigma)[:, None, None]
            q = inp.c + self.coords_linear(r_noisy.to(inp.c.dtype))
            n_tokens = inp.token_mask.shape[1]
            a, q_skip = self.atom_encoder(
                q,
                inp.c,
                *inp.rope,
                inp.atom_mask,
                inp.atom_to_token,
                n_tokens,
                block_mask=inp.atom_block_mask,
            )
            initial = a + self.single_to_token(self.single_step_norm(s))
            if not self.config.edr_enabled:
                a = self.token_transformer(
                    initial,
                    s,
                    None,
                    inp.token_mask,
                    inp.token_block_mask,
                    pair_biases=inp.pair_biases,
                    mol_type=inp.mol_type,
                )
            else:
                assert self.edr_norm is not None and self.edr_proj is not None
                passes = self.config.edr_eval_passes if edr_passes is None else edr_passes
                if passes < 1:
                    raise ValueError(f"edr_passes must be >= 1; got {passes!r}")
                previous = torch.zeros_like(initial)
                if passes > 1:
                    high = (t >= self.config.edr_sigma_threshold)[:, None, None]
                    if bool(high.any()):
                        with torch.no_grad():
                            for _ in range(passes - 1):
                                recycled = initial + self.edr_proj(self.edr_norm(previous))
                                out_p = self.token_transformer(
                                    recycled,
                                    s,
                                    None,
                                    inp.token_mask,
                                    inp.token_block_mask,
                                    pair_biases=inp.pair_biases,
                                    mol_type=inp.mol_type,
                                )
                                previous = torch.where(high, out_p, torch.zeros_like(out_p))
                # Unconditional final pass keeps edr_norm/edr_proj connected under DDP even when
                # all samples have t < threshold (previous == 0 yields exact zero gradients).
                a = self.token_transformer(
                    initial + self.edr_proj(self.edr_norm(previous)),
                    s,
                    None,
                    inp.token_mask,
                    inp.token_block_mask,
                    pair_biases=inp.pair_biases,
                    mol_type=inp.mol_type,
                )
            a = self.token_norm(a)
            r_update = self.atom_decoder(
                a,
                q_skip,
                inp.c,
                *inp.rope,
                inp.atom_mask,
                inp.atom_to_token,
                block_mask=inp.atom_block_mask,
            )
            c_skip = (sigma * sigma / (sigma * sigma + t * t))[:, None, None]
            c_out = (sigma * t / torch.sqrt(sigma * sigma + t * t))[:, None, None]
            return c_skip * x_noisy + c_out * r_update.float()

    def noise_schedule(self, num_steps: int, device: torch.device) -> Tensor:
        """Karras ``σ_d · (s_max^(1/ρ) + k/(n-1) (s_min^(1/ρ) − s_max^(1/ρ)))^ρ``, trailing 0."""
        cfg = self.config
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1; got {num_steps!r}")
        if num_steps == 1:
            return torch.tensor([cfg.inference_sigma_max * self.sigma_data, 0.0], device=device)
        rho = cfg.inference_rho
        inv = 1.0 / rho
        k = torch.arange(num_steps, device=device, dtype=torch.float32)
        base = cfg.inference_sigma_max**inv + (k / (num_steps - 1)) * (
            cfg.inference_sigma_min**inv - cfg.inference_sigma_max**inv
        )
        return F.pad(self.sigma_data * base.pow(rho), (0, 1), value=0.0)

    def sample(
        self,
        inp: DenoiserInputs,
        *,
        num_steps: int | None = None,
        sigma_cap: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        edr_passes: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Upstream ``DiffusionStructureHead.sample``: churned Euler steps with per-step alignment.

        RNG draw order per upstream: initial noise; then per step a rotation quaternion, a
        translation and the churn noise (drawn even when ``noise_scale == 0``). The sigma cap
        truncates the schedule (``schedule[schedule <= cap]`` prefixed by ``cap``) without
        re-inflating the step count, and the churn gamma is keyed on the *next* sigma.
        """
        cfg = self.config
        steps = cfg.inference_num_steps if num_steps is None else num_steps
        cap = cfg.inference_sigma_cap if sigma_cap is None else sigma_cap
        lam = cfg.noise_scale if noise_scale is None else noise_scale
        eta = cfg.step_scale if step_scale is None else step_scale
        device = inp.pair_biases.device
        with fp32_autocast_off(device):
            schedule = self.noise_schedule(steps, device)
            schedule = F.pad(schedule[schedule <= cap], (1, 0), value=cap)
            sigmas = schedule.tolist()
            gammas = [cfg.gamma_0 if s > cfg.gamma_min else 0.0 for s in sigmas]
            n, n_atoms = inp.atom_mask.shape
            atom_mask = inp.atom_mask.float()
            x = sigmas[0] * torch.randn(n, n_atoms, 3, device=device, generator=generator)
            for sigma_tm, sigma_t, gamma in zip(sigmas[:-1], sigmas[1:], gammas[1:], strict=True):
                x = center_random_augmentation(x, atom_mask, generator=generator)
                t_hat = sigma_tm * (1.0 + gamma)
                eps_std = lam * max(t_hat**2 - sigma_tm**2, 0.0) ** 0.5
                x_noisy = x + eps_std * torch.randn(x.shape, device=device, generator=generator)
                if edr_passes is None:
                    x_denoised = self.denoise(x_noisy, torch.full((n,), t_hat, device=device), inp)
                else:
                    x_denoised = self.denoise(
                        x_noisy,
                        torch.full((n,), t_hat, device=device),
                        inp,
                        edr_passes=edr_passes,
                    )
                x_noisy = weighted_rigid_align(x_noisy, x_denoised, atom_mask)
                x = x_noisy + eta * (sigma_t - t_hat) * (x_noisy - x_denoised) / t_hat
            return x
