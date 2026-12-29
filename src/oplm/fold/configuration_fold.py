"""FoldConfig — PretrainedConfig for the OPLM structure prediction head.

Defaults are the released ``biohub/ESMFold2-Fast`` configuration so its weights load for
parity; training experiments override explicitly. The frozen language model is not part of
the fold model's parameters; this config records which LM the head was built against
(spec §6.6) and the shape facts the shim needs.
"""

from __future__ import annotations

import math
from typing import Any

from transformers import PretrainedConfig

__all__ = ["FoldConfig"]

_VALID_TRIMUL_BACKENDS = ("auto", "reference")
_VALID_ATTENTION_BACKENDS = ("auto", "dense", "flex")
_VALID_TRUNK_BLOCK_TYPES = ("pair_only", "pairformer")
_VALID_CONFIDENCE_BLOCK_TYPES = ("pair_only", "pairformer")
_VALID_NORM_TYPES = ("layernorm", "rmsnorm")
_VALID_DROPOUT_MODES = ("row_shared", "line", "none")
_VALID_FFN_TYPES = ("swiglu", "geglu", "relu2", "moe")
_VALID_RECURRENCE_TYPES = ("contractive", "residual", "none")
_VALID_RECURRENCE_DISTRIBUTIONS = ("poisson", "uniform")
_VALID_LM_MIX_TYPES = ("static_softmax", "input_gated", "last_layer")
_VALID_ATOM_ATTN_DTYPES = ("bf16", "fp32")


class FoldConfig(PretrainedConfig):
    """Configuration for :class:`~oplm.fold.modeling_fold.OplmForFolding`.

    Widths and block counts follow ESMFold2-Fast (docs/FOLD.md, *Model and prediction*) with
    modular overrides for all-atom capacity (``max_atoms_per_token=24``), asymmetric triangular
    multiplication (``trimul_hidden_width``), Pairformer trunks (``trunk_block_type``),
    decoupled input/diffusion atom encoders (``input_atom_width``, ``input_atom_heads``,
    ``diffusion_atom_width``, ``diffusion_atom_heads``, ``inputs_token_width``), recurrence mode,
    optional LM-free operation (``use_lm``), early diffusion recycling (``edr_*``), and
    confidence head architecture. ``lm_*`` fields describe the frozen LM: ``lm_num_hidden_states``
    is the number of per-layer states the shim mixes (OPLM: ``len(layer_execution_order) + 1``;
    ESMC-6B: 81). ``pair_dropout`` is the per-loop elementwise dropout on the LM pair (upstream
    ``lm_dropout``, training only in this port); ``trunk_dropout`` is the residual dropout inside
    every pair-update block. ``inference_num_loops`` counts iterations executed (upstream's
    ``num_loops + 1``; spec default 10, the release runs 21). ``distogram_{min,max}_dist`` are the
    training target's bin range (AF3/Boltz: 64 bins over 2-22 Å); they do not change the released
    head. ``inference_chunk_size`` is how many pair rows the per-position work processes at a time
    when gradients are off (``None``: whole tensor); it bounds inference memory and does not change
    results (docs/FOLD.md, *Inference memory and maximum length*).
    """

    model_type = "oplm_fold"

    def __init__(
        self,
        *,
        lm_name_or_path: str | None = None,
        lm_revision: str | None = None,
        lm_hidden_size: int = 768,
        lm_num_hidden_states: int = 25,
        lm_max_chain_length: int | None = None,
        lm_pad_token_id: int = 1,
        lm_bos_token_id: int = 0,
        lm_eos_token_id: int = 2,
        lm_mask_token_id: int = 32,
        lm_input_mask_fraction: float = 0.1,
        use_lm: bool = True,
        lm_mix_type: str = "static_softmax",
        num_res_types: int = 33,
        max_atomic_number: int = 128,
        atom_name_chars: int = 4,
        atom_name_vocab: int = 64,
        atom_pad_multiple: int = 32,
        max_atoms_per_token: int = 24,
        pair_width: int = 256,
        trimul_hidden_width: int | None = None,
        trunk_block_type: str = "pair_only",
        single_width: int = 384,
        single_heads: int = 16,
        tri_attn_heads: int = 4,
        tri_attn_head_dim: int = 32,
        norm_type: str = "layernorm",
        dropout_mode: str = "row_shared",
        pair_ffn_type: str = "swiglu",
        single_ffn_type: str = "swiglu",
        diffusion_ffn_type: str = "swiglu",
        moe_num_shared: int = 1,
        moe_num_routed: int = 8,
        moe_top_k: int = 2,
        moe_expert_hidden_size: int | None = None,
        moe_diversity_floor: float = 4.0,
        moe_bias_lr_global: float = 1e-3,
        moe_bias_lr_group: float = 1e-4,
        moe_bias_leak: float = 0.99,
        moe_bias_clip: float = 0.05,
        token_width: int = 768,
        inputs_token_width: int | None = None,
        atom_width: int = 128,
        input_atom_width: int | None = None,
        input_atom_heads: int | None = None,
        diffusion_atom_width: int | None = None,
        atom_ffn_hidden_size: int | None = None,
        atom_attn_dtype: str = "bf16",
        atom_encoder_blocks: int = 3,
        atom_encoder_heads: int = 4,
        atom_window: int = 128,
        spatial_rope_base: float = 20.0,
        spatial_rope_pairs_per_axis: int = 2,
        uid_rope_pairs: int = 10,
        uid_rope_base: float = 10000.0,
        relpos_r_max: int = 32,
        relpos_s_max: int = 2,
        trunk_blocks: int = 24,
        lm_encoder_blocks: int = 4,
        coda_blocks: int = 2,
        transition_expansion: int = 4,
        pair_dropout: float = 0.25,
        trunk_dropout: float = 0.0,
        recurrence_type: str = "contractive",
        recurrence_distribution: str = "poisson",
        recurrence_poisson_mean: float = 3.0,
        recurrence_min_loops: int = 1,
        recurrence_max_loops: int = 6,
        recurrence_grad_loops: int = 2,
        inference_num_loops: int = 10,
        sigma_data: float = 16.0,
        fourier_dim: int = 256,
        diffusion_blocks: int = 12,
        diffusion_heads: int = 16,
        diffusion_transition_multiplier: int = 2,
        diffusion_atom_blocks: int = 3,
        diffusion_atom_heads: int = 4,
        edr_enabled: bool = False,
        edr_sigma_threshold: float = 16.0,
        edr_train_max_passes: int = 10,
        edr_eval_passes: int = 2,
        interaction_constraints_enabled: bool = False,
        train_noise_log_mean: float = -1.2,
        train_noise_log_std: float = 1.5,
        inference_num_steps: int = 14,
        inference_sigma_max: float = 160.0,
        inference_sigma_min: float = 4e-4,
        inference_rho: float = 7.0,
        inference_sigma_cap: float = 256.0,
        gamma_0: float = 0.8,
        gamma_min: float = 1.0,
        noise_scale: float = 1.003,
        step_scale: float = 1.5,
        inference_num_samples: int = 1,
        distogram_bins: int = 64,
        distogram_min_dist: float = 2.0,
        distogram_max_dist: float = 22.0,
        confidence_enabled: bool = True,
        confidence_block_type: str = "pair_only",
        confidence_single_residual: bool = True,
        confidence_blocks: int = 4,
        plddt_bins: int = 50,
        pae_bins: int = 64,
        pde_bins: int = 64,
        pae_max_dist: float = 32.0,
        confidence_dist_bins: int = 39,
        confidence_min_dist: float = 3.25,
        confidence_max_dist: float = 50.75,
        trimul_backend: str = "auto",
        trimul_chunk_size: int | None = 64,
        inference_chunk_size: int | None = 128,
        attention_backend: str = "auto",
        layer_norm_eps: float = 1e-5,
        **kwargs: Any,
    ) -> None:
        self.lm_name_or_path = lm_name_or_path
        self.lm_revision = lm_revision
        self.lm_hidden_size = int(lm_hidden_size)
        self.lm_num_hidden_states = int(lm_num_hidden_states)
        self.lm_max_chain_length = None if lm_max_chain_length is None else int(lm_max_chain_length)
        self.lm_pad_token_id = int(lm_pad_token_id)
        self.lm_bos_token_id = int(lm_bos_token_id)
        self.lm_eos_token_id = int(lm_eos_token_id)
        self.lm_mask_token_id = int(lm_mask_token_id)
        self.lm_input_mask_fraction = float(lm_input_mask_fraction)
        self.use_lm = use_lm
        self.lm_mix_type = str(lm_mix_type)
        self.num_res_types = int(num_res_types)
        self.max_atomic_number = int(max_atomic_number)
        self.atom_name_chars = int(atom_name_chars)
        self.atom_name_vocab = int(atom_name_vocab)
        self.atom_pad_multiple = int(atom_pad_multiple)
        self.max_atoms_per_token = int(max_atoms_per_token)
        self.pair_width = int(pair_width)
        self.trimul_hidden_width = None if trimul_hidden_width is None else int(trimul_hidden_width)
        self.trunk_block_type = str(trunk_block_type)
        self.single_width = int(single_width)
        self.single_heads = int(single_heads)
        self.tri_attn_heads = int(tri_attn_heads)
        self.tri_attn_head_dim = int(tri_attn_head_dim)
        self.norm_type = str(norm_type)
        self.dropout_mode = str(dropout_mode)
        self.pair_ffn_type = str(pair_ffn_type)
        self.single_ffn_type = str(single_ffn_type)
        self.diffusion_ffn_type = str(diffusion_ffn_type)
        self.moe_num_shared = moe_num_shared
        self.moe_num_routed = moe_num_routed
        self.moe_top_k = moe_top_k
        self.moe_expert_hidden_size = moe_expert_hidden_size
        self.moe_diversity_floor = moe_diversity_floor
        self.moe_bias_lr_global = moe_bias_lr_global
        self.moe_bias_lr_group = moe_bias_lr_group
        self.moe_bias_leak = moe_bias_leak
        self.moe_bias_clip = moe_bias_clip
        self.token_width = int(token_width)
        self.inputs_token_width: int = (
            self.token_width // 2 if inputs_token_width is None else int(inputs_token_width)
        )
        self.atom_width = int(atom_width)
        self.input_atom_width = None if input_atom_width is None else int(input_atom_width)
        self.input_atom_heads = None if input_atom_heads is None else int(input_atom_heads)
        self.diffusion_atom_width = (
            None if diffusion_atom_width is None else int(diffusion_atom_width)
        )
        self.atom_ffn_hidden_size = (
            None if atom_ffn_hidden_size is None else int(atom_ffn_hidden_size)
        )
        self.atom_attn_dtype = str(atom_attn_dtype)
        self.atom_encoder_blocks = int(atom_encoder_blocks)
        self.atom_encoder_heads = int(atom_encoder_heads)
        self.atom_window = int(atom_window)
        self.spatial_rope_base = float(spatial_rope_base)
        self.spatial_rope_pairs_per_axis = int(spatial_rope_pairs_per_axis)
        self.uid_rope_pairs = int(uid_rope_pairs)
        self.uid_rope_base = float(uid_rope_base)
        self.relpos_r_max = int(relpos_r_max)
        self.relpos_s_max = int(relpos_s_max)
        self.trunk_blocks = int(trunk_blocks)
        self.lm_encoder_blocks = int(lm_encoder_blocks)
        self.coda_blocks = coda_blocks
        self.transition_expansion = int(transition_expansion)
        self.pair_dropout = float(pair_dropout)
        self.trunk_dropout = float(trunk_dropout)
        self.recurrence_type = str(recurrence_type)
        self.recurrence_distribution = str(recurrence_distribution)
        self.recurrence_poisson_mean = float(recurrence_poisson_mean)
        self.recurrence_min_loops = int(recurrence_min_loops)
        self.recurrence_max_loops = int(recurrence_max_loops)
        self.recurrence_grad_loops = int(recurrence_grad_loops)
        self.inference_num_loops = int(inference_num_loops)
        self.sigma_data = float(sigma_data)
        self.fourier_dim = int(fourier_dim)
        self.diffusion_blocks = int(diffusion_blocks)
        self.diffusion_heads = int(diffusion_heads)
        self.diffusion_transition_multiplier = int(diffusion_transition_multiplier)
        self.diffusion_atom_blocks = int(diffusion_atom_blocks)
        self.diffusion_atom_heads = int(diffusion_atom_heads)
        self.edr_enabled = edr_enabled
        self.edr_sigma_threshold = float(edr_sigma_threshold)
        self.edr_train_max_passes = int(edr_train_max_passes)
        self.edr_eval_passes = int(edr_eval_passes)
        self.interaction_constraints_enabled = interaction_constraints_enabled
        self.train_noise_log_mean = float(train_noise_log_mean)
        self.train_noise_log_std = float(train_noise_log_std)
        self.inference_num_steps = int(inference_num_steps)
        self.inference_sigma_max = float(inference_sigma_max)
        self.inference_sigma_min = float(inference_sigma_min)
        self.inference_rho = float(inference_rho)
        self.inference_sigma_cap = float(inference_sigma_cap)
        self.gamma_0 = float(gamma_0)
        self.gamma_min = float(gamma_min)
        self.noise_scale = float(noise_scale)
        self.step_scale = float(step_scale)
        self.inference_num_samples = int(inference_num_samples)
        self.distogram_bins = int(distogram_bins)
        self.distogram_min_dist = float(distogram_min_dist)
        self.distogram_max_dist = float(distogram_max_dist)
        self.confidence_enabled = confidence_enabled
        self.confidence_block_type = str(confidence_block_type)
        self.confidence_single_residual = confidence_single_residual
        self.confidence_blocks = int(confidence_blocks)
        self.plddt_bins = int(plddt_bins)
        self.pae_bins = int(pae_bins)
        self.pde_bins = int(pde_bins)
        self.pae_max_dist = float(pae_max_dist)
        self.confidence_dist_bins = int(confidence_dist_bins)
        self.confidence_min_dist = float(confidence_min_dist)
        self.confidence_max_dist = float(confidence_max_dist)
        self.trimul_backend = str(trimul_backend)
        self.trimul_chunk_size = None if trimul_chunk_size is None else int(trimul_chunk_size)
        self.inference_chunk_size = (
            None if inference_chunk_size is None else int(inference_chunk_size)
        )
        self.attention_backend = str(attention_backend)
        self.layer_norm_eps = float(layer_norm_eps)
        self._validate()
        super().__init__(**kwargs)

    @property
    def resolved_trimul_hidden_width(self) -> int:
        """Inner projection width for triangle multiplication (defaults to ``pair_width``)."""
        return self.pair_width if self.trimul_hidden_width is None else self.trimul_hidden_width

    @property
    def resolved_inputs_token_width(self) -> int:
        """Width of the inputs-embedder atom aggregation (defaults to ``token_width // 2``)."""
        return self.inputs_token_width

    @property
    def resolved_input_atom_width(self) -> int:
        """Width of the input atom encoder (defaults to ``atom_width``)."""
        return self.atom_width if self.input_atom_width is None else self.input_atom_width

    @property
    def resolved_input_atom_heads(self) -> int:
        """Attention heads in the input atom encoder (defaults to ``atom_encoder_heads``)."""
        return self.atom_encoder_heads if self.input_atom_heads is None else self.input_atom_heads

    @property
    def resolved_diffusion_atom_width(self) -> int:
        """Width of the diffusion atom encoder/decoder (defaults to ``atom_width``)."""
        return self.atom_width if self.diffusion_atom_width is None else self.diffusion_atom_width

    # Derived widths: 384 + 33 = 417; 3 + 1 + 1 + 128 + 4 * 64 = 389;
    # 2 * (2 * 32 + 2) + 1 + (2 * 2 + 2) = 139.
    @property
    def single_inputs_width(self) -> int:
        """Width of ``s_inputs``: atom aggregation + residue-type one-hot."""
        return self.inputs_token_width + self.num_res_types

    @property
    def atom_feature_dim(self) -> int:
        """Width of the per-atom reference features."""
        return 3 + 1 + 1 + self.max_atomic_number + self.atom_name_chars * self.atom_name_vocab

    @property
    def relpos_feature_dim(self) -> int:
        """Width of the relative-position one-hot features."""
        return 2 * (2 * self.relpos_r_max + 2) + 1 + (2 * self.relpos_s_max + 2)

    def moe_kwargs(self, *, num_groups: int) -> dict[str, Any]:
        """Keyword arguments for :class:`~oplm.fold.moe.GeometricMoE`."""
        return {
            "num_shared": self.moe_num_shared,
            "num_routed": self.moe_num_routed,
            "top_k": self.moe_top_k,
            "expert_hidden": self.moe_expert_hidden_size,
            "num_groups": num_groups,
            "diversity_floor": self.moe_diversity_floor,
            "bias_lr_global": self.moe_bias_lr_global,
            "bias_lr_group": self.moe_bias_lr_group,
            "bias_leak": self.moe_bias_leak,
            "bias_clip": self.moe_bias_clip,
        }

    def _validate(self) -> None:
        if self.pair_width <= 0 or self.pair_width % 32:
            raise ValueError(
                f"pair_width must be a positive multiple of 32; got {self.pair_width!r}."
            )
        if self.resolved_trimul_hidden_width < 1:
            raise ValueError(
                f"trimul_hidden_width must be >= 1; got {self.resolved_trimul_hidden_width!r}."
            )
        if self.diffusion_heads < 1:
            raise ValueError(f"diffusion_heads must be >= 1; got {self.diffusion_heads!r}.")
        if self.token_width % 2 or self.token_width % self.diffusion_heads:
            raise ValueError(
                "token_width must be even and divisible by diffusion_heads; "
                f"got {self.token_width!r} / {self.diffusion_heads!r}."
            )
        if self.inputs_token_width < 1:
            raise ValueError(f"inputs_token_width must be >= 1; got {self.inputs_token_width!r}.")
        if self.single_width < 1:
            raise ValueError(f"single_width must be >= 1; got {self.single_width!r}.")
        if self.single_heads < 1:
            raise ValueError(f"single_heads must be >= 1; got {self.single_heads!r}.")
        if self.single_width % self.single_heads:
            raise ValueError(
                f"single_width must be divisible by single_heads; "
                f"got {self.single_width!r} / {self.single_heads!r}."
            )

        rope_pairs = 3 * self.spatial_rope_pairs_per_axis + self.uid_rope_pairs
        in_atom_w = self.resolved_input_atom_width
        in_atom_h = self.resolved_input_atom_heads
        in_w_name = "input_atom_width" if self.input_atom_width is not None else "atom_width"
        in_h_name = (
            "input_atom_heads" if self.input_atom_heads is not None else "atom_encoder_heads"
        )
        if in_atom_w < 1:
            raise ValueError(f"{in_w_name} must be >= 1; got {in_atom_w!r}.")
        if in_atom_h < 1:
            raise ValueError(f"{in_h_name} must be >= 1; got {in_atom_h!r}.")
        if in_atom_w % in_atom_h:
            raise ValueError(
                f"{in_w_name} must be divisible by {in_h_name}; got {in_atom_w!r} / {in_atom_h!r}."
            )
        in_head_dim = in_atom_w // in_atom_h
        if rope_pairs > in_head_dim // 2:
            raise ValueError(
                "3 * spatial_rope_pairs_per_axis + uid_rope_pairs must fit input head_dim // 2 "
                f"({in_head_dim // 2})."
            )

        diff_atom_w = self.resolved_diffusion_atom_width
        diff_w_name = (
            "diffusion_atom_width" if self.diffusion_atom_width is not None else "atom_width"
        )
        if diff_atom_w < 1:
            raise ValueError(f"{diff_w_name} must be >= 1; got {diff_atom_w!r}.")
        if self.diffusion_atom_heads < 1:
            raise ValueError(
                f"diffusion_atom_heads must be >= 1; got {self.diffusion_atom_heads!r}."
            )
        if diff_atom_w % self.diffusion_atom_heads:
            raise ValueError(
                f"{diff_w_name} must be divisible by diffusion_atom_heads; "
                f"got {diff_atom_w!r} / {self.diffusion_atom_heads!r}."
            )
        diff_head_dim = diff_atom_w // self.diffusion_atom_heads
        if rope_pairs > diff_head_dim // 2:
            raise ValueError(
                "3 * spatial_rope_pairs_per_axis + uid_rope_pairs must fit diffusion head_dim // 2"
                f" ({diff_head_dim // 2})."
            )

        for name in (
            "use_lm",
            "edr_enabled",
            "interaction_constraints_enabled",
            "confidence_enabled",
            "confidence_single_residual",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool; got {getattr(self, name)!r}.")
        for name in (
            "lm_hidden_size",
            "lm_num_hidden_states",
            "atom_window",
            "tri_attn_heads",
            "tri_attn_head_dim",
            "trunk_blocks",
            "lm_encoder_blocks",
            "transition_expansion",
            "recurrence_min_loops",
            "recurrence_max_loops",
            "recurrence_grad_loops",
            "inference_num_loops",
            "fourier_dim",
            "diffusion_blocks",
            "diffusion_atom_blocks",
            "edr_train_max_passes",
            "edr_eval_passes",
            "inference_num_steps",
            "inference_num_samples",
            "distogram_bins",
            "confidence_blocks",
            "plddt_bins",
            "pae_bins",
            "pde_bins",
            "confidence_dist_bins",
            "atom_pad_multiple",
            "max_atoms_per_token",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1; got {getattr(self, name)!r}.")
        if (
            isinstance(self.coda_blocks, bool)
            or not isinstance(self.coda_blocks, int)
            or self.coda_blocks < 0
        ):
            raise ValueError(f"coda_blocks must be >= 0; got {self.coda_blocks!r}.")
        self.coda_blocks = int(self.coda_blocks)
        if self.recurrence_max_loops < self.recurrence_min_loops:
            raise ValueError("recurrence_max_loops must be >= recurrence_min_loops.")
        for name in ("pair_dropout", "trunk_dropout", "lm_input_mask_fraction"):
            if not 0.0 <= getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be in [0, 1); got {getattr(self, name)!r}.")
        for name in (
            "sigma_data",
            "edr_sigma_threshold",
            "inference_sigma_max",
            "inference_sigma_min",
            "inference_rho",
            "inference_sigma_cap",
            "step_scale",
            "pae_max_dist",
            "layer_norm_eps",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0; got {getattr(self, name)!r}.")
        for name in ("gamma_0", "gamma_min", "noise_scale", "recurrence_poisson_mean"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0; got {getattr(self, name)!r}.")
        if not 0 < self.distogram_min_dist < self.distogram_max_dist:
            raise ValueError("distogram_min_dist must be positive and below distogram_max_dist.")
        if not 0 < self.confidence_min_dist < self.confidence_max_dist:
            raise ValueError("confidence_min_dist must be positive and below confidence_max_dist.")
        for name in ("trimul_chunk_size", "inference_chunk_size", "atom_ffn_hidden_size"):
            if getattr(self, name) is not None and getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1 or None; got {getattr(self, name)!r}.")
        for name, valid in (
            ("trimul_backend", _VALID_TRIMUL_BACKENDS),
            ("attention_backend", _VALID_ATTENTION_BACKENDS),
            ("trunk_block_type", _VALID_TRUNK_BLOCK_TYPES),
            ("confidence_block_type", _VALID_CONFIDENCE_BLOCK_TYPES),
            ("norm_type", _VALID_NORM_TYPES),
            ("dropout_mode", _VALID_DROPOUT_MODES),
            ("pair_ffn_type", _VALID_FFN_TYPES),
            ("single_ffn_type", _VALID_FFN_TYPES),
            ("diffusion_ffn_type", _VALID_FFN_TYPES),
            ("recurrence_type", _VALID_RECURRENCE_TYPES),
            ("recurrence_distribution", _VALID_RECURRENCE_DISTRIBUTIONS),
            ("lm_mix_type", _VALID_LM_MIX_TYPES),
            ("atom_attn_dtype", _VALID_ATOM_ATTN_DTYPES),
        ):
            if getattr(self, name) not in valid:
                raise ValueError(f"{name} must be one of {valid}; got {getattr(self, name)!r}.")
        for name, min_val in (("moe_num_shared", 0), ("moe_num_routed", 1), ("moe_top_k", 1)):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
                raise ValueError(f"{name} must be an integer >= {min_val}; got {val!r}.")
        if self.moe_top_k > self.moe_num_routed:
            raise ValueError(
                f"moe_top_k must be <= moe_num_routed ({self.moe_num_routed}); "
                f"got {self.moe_top_k!r}."
            )
        if self.moe_expert_hidden_size is not None and (
            isinstance(self.moe_expert_hidden_size, bool)
            or not isinstance(self.moe_expert_hidden_size, int)
            or self.moe_expert_hidden_size < 1
        ):
            raise ValueError(
                "moe_expert_hidden_size must be an integer >= 1 or None; "
                f"got {self.moe_expert_hidden_size!r}."
            )
        for name, min_val, strict_min, max_val in (
            ("moe_diversity_floor", 0.0, True, None),
            ("moe_bias_lr_global", 0.0, False, None),
            ("moe_bias_lr_group", 0.0, False, None),
            ("moe_bias_leak", 0.0, True, 1.0),
            ("moe_bias_clip", 0.0, True, None),
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{name} must be a finite float; got {val!r}.")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"{name} must be finite; got {val!r}.")
            if strict_min and fval <= min_val:
                raise ValueError(f"{name} must be > {min_val}; got {val!r}.")
            if not strict_min and fval < min_val:
                raise ValueError(f"{name} must be >= {min_val}; got {val!r}.")
            if max_val is not None and fval > max_val:
                raise ValueError(f"{name} must be <= {max_val}; got {val!r}.")
            setattr(self, name, fval)
