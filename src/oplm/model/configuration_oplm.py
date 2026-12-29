"""OplmConfig — PretrainedConfig subclass carrying every model hyperparameter."""

from __future__ import annotations

import math
import warnings
from typing import Any

from transformers import PretrainedConfig

# When loading custom code from a local directory with trust_remote_code=True,
# HuggingFace copies only a module's *direct* relative imports (depth-1; see
# transformers.dynamic_module_utils.get_cached_module_file). `conv` imports
# `canon_kernel` and `masking` transitively, so import them directly here to
# guarantee they are bundled alongside this file. Referenced in
# `_REMOTE_CODE_DEPS` to mark them used.
from .canon_kernel import TRITON_AVAILABLE
from .conv import resolve_canon_kernel_sizes
from .ffn import round_up_to
from .looping import (
    LoopSchedule,
    resolve_layer_execution_order,
    resolve_loop_schedule,
    validate_loop_extensions,
)
from .masking import prepare_attention_mask

_REMOTE_CODE_DEPS = (
    TRITON_AVAILABLE,
    prepare_attention_mask,
    LoopSchedule,
    resolve_loop_schedule,
    validate_loop_extensions,
)

__all__ = ["OplmConfig"]


_VALID_NORM_TYPES = ("layernorm", "rmsnorm")
_VALID_NORM_STRATEGIES = ("pre", "sandwich", "hybrid", "post_sdpa")
_VALID_QK_NORM_MODES = ("channel", "l2", "full")
_VALID_RESIDUAL_SCALINGS = ("sqrt_num_layers", "esmc", "none")
_VALID_RESIDUAL_GATES = ("none", "scalar", "channel")
_VALID_ATTN_OUTPUT_GATES = ("none", "sigmoid", "silu")
_VALID_VALUE_RESIDUALS = ("none", "fixed", "learnable")
_VALID_FFN_ACTIVATIONS = ("swiglu", "geglu", "relu2")
_VALID_MLM_HEAD_ACTIVATIONS = ("gelu", "silu", "relu")
_VALID_CANON_ACTIVATIONS = ("none", "silu", "gelu")
_VALID_CLASSIFIER_POOLS = ("mean", "cls")
_VALID_CANON_POSITIONS = frozenset({"A", "B", "C", "D"})
_VALID_GRADIENT_CHECKPOINTING_MODES = ("full", "selective")
_VALID_PACKED_ATTENTIONS = ("sdpa", "flex", "varlen")

_DEFAULT_VOCAB_SIZE = 33


class OplmConfig(PretrainedConfig):
    """Configuration for the OPLM family of encoder-only protein language models.

    Maps 1:1 to the `model:` block of the project YAML schema and to the
    constructor kwargs of every `Oplm*` class. See
    `docs/config.md` (Model fields, Derived and validated fields) for the field
    reference and validation rules.
    """

    model_type = "oplm"

    def __init__(
        self,
        *,
        vocab_size: int = _DEFAULT_VOCAB_SIZE,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_loops: int = 1,
        loop_strategy: str = "stack",
        loop_start: int = 0,
        loop_end: int | None = None,
        loop_input_injection: str = "none",
        loop_gate: str = "none",
        loop_gate_init: float = 1.0,
        loop_untie_norms: bool = False,
        loop_step_conditioning: str = "none",
        num_attention_heads: int = 12,
        head_dim: int | None = None,
        intermediate_size: int | None = None,
        max_position_embeddings: int = 1024,
        rope_theta: float = 10000.0,
        rope_fraction: float | None = None,
        rope_dim: int | None = None,
        nope_dim: int | None = None,
        norm_type: str = "layernorm",
        norm_eps: float = 1e-6,
        norm_strategy: str = "pre",
        qk_norm: bool = True,
        qk_norm_mode: str = "channel",
        qk_norm_l2_scale_init: float | None = None,
        post_embed_norm: bool = False,
        mask_dropout: bool = False,
        mask_dropout_reference_ratio: float = 0.12,
        residual_scaling: str = "sqrt_num_layers",
        residual_gate: str = "none",
        residual_gate_init: float = 1.0,
        attn_output_gate: str = "none",
        value_residual: str = "none",
        value_residual_lambda_init: float = 0.5,
        init_scale_output_projections: bool = True,
        ffn_activation: str = "swiglu",
        ffn_bias: bool = False,
        attention_dropout: float = 0.0,
        hidden_dropout: float = 0.0,
        packed_attention: str = "sdpa",
        tie_word_embeddings: bool = False,
        mlm_head_activation: str = "gelu",
        canon_enabled: bool = False,
        canon_residual: bool = True,
        canon_positions: list[str] | None = None,
        canon_kernel_sizes: int | list[int] | dict[str, Any] = 4,
        canon_activation: str = "none",
        initializer_range: float = 0.02,
        # μP off by default at the library level (bare OplmConfig() / from_pretrained
        # of configs that omit it). OPLM's production training default enables μP via
        # configs/model/base.yaml; existing checkpoints carry their own value. See docs/mup-lr.md.
        mup_enable: bool = False,
        mup_base_width: int = 512,
        mup_output_mult: float = 1.0,
        classifier_pool: str = "mean",
        classifier_dropout: float = 0.0,
        num_labels: int = 2,
        pre_head_norm: bool = False,
        gradient_checkpointing: bool = False,
        gradient_checkpointing_mode: str = "full",
        evo_enabled: bool = False,
        evo_cond_dim: int = 128,
        evo_t_min: float = 0.005,
        evo_t_max: float = 2.5,
        evo_prior_sub_rate: float = 0.5,
        evo_prior_indel_rate: float = 0.05,
        evo_max_rate: float = 500.0,
        pad_token_id: int = 1,
        bos_token_id: int = 0,
        eos_token_id: int = 2,
        unk_token_id: int = 3,
        mask_token_id: int = 32,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_loops = num_loops
        self.loop_strategy = loop_strategy
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.loop_input_injection = loop_input_injection
        self.loop_gate = loop_gate
        self.loop_gate_init = loop_gate_init
        self.loop_untie_norms = loop_untie_norms
        self.loop_step_conditioning = loop_step_conditioning
        self.num_attention_heads = int(num_attention_heads)
        self.head_dim = head_dim if head_dim is None else int(head_dim)
        self.intermediate_size = (
            intermediate_size if intermediate_size is None else int(intermediate_size)
        )
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rope_fraction = rope_fraction if rope_fraction is None else float(rope_fraction)
        self.rope_dim = rope_dim if rope_dim is None else int(rope_dim)
        self.nope_dim = nope_dim if nope_dim is None else int(nope_dim)
        self.norm_type = norm_type
        self.norm_eps = float(norm_eps)
        self.norm_strategy = norm_strategy
        self.qk_norm = bool(qk_norm)
        self.qk_norm_mode = qk_norm_mode
        self.qk_norm_l2_scale_init = (
            qk_norm_l2_scale_init if qk_norm_l2_scale_init is None else float(qk_norm_l2_scale_init)
        )
        self.post_embed_norm = bool(post_embed_norm)
        self.mask_dropout = bool(mask_dropout)
        self.mask_dropout_reference_ratio = float(mask_dropout_reference_ratio)
        self.residual_scaling = residual_scaling
        self.residual_gate = residual_gate
        self.residual_gate_init = float(residual_gate_init)
        self.attn_output_gate = attn_output_gate
        self.value_residual = value_residual
        self.value_residual_lambda_init = float(value_residual_lambda_init)
        self.init_scale_output_projections = bool(init_scale_output_projections)
        self.ffn_activation = ffn_activation
        self.ffn_bias = bool(ffn_bias)
        self.attention_dropout = float(attention_dropout)
        self.hidden_dropout = float(hidden_dropout)
        self.packed_attention = str(packed_attention)
        self.mlm_head_activation = mlm_head_activation
        self.canon_enabled = bool(canon_enabled)
        self.canon_residual = bool(canon_residual)
        self.canon_positions = list(canon_positions) if canon_positions is not None else []
        self.canon_kernel_sizes = canon_kernel_sizes
        self.canon_activation = canon_activation
        self.initializer_range = float(initializer_range)
        self.mup_enable = bool(mup_enable)
        self.mup_base_width = int(mup_base_width)
        self.mup_output_mult = float(mup_output_mult)
        self.classifier_pool = classifier_pool
        self.classifier_dropout = float(classifier_dropout)
        # `num_labels` is a property on PretrainedConfig that derives from
        # `id2label` (set in super().__init__). Forward it via kwargs below
        # instead of assigning here.
        self.pre_head_norm = bool(pre_head_norm)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.gradient_checkpointing_mode = str(gradient_checkpointing_mode)
        self.evo_enabled = bool(evo_enabled)
        self.evo_cond_dim = int(evo_cond_dim)
        self.evo_t_min = float(evo_t_min)
        self.evo_t_max = float(evo_t_max)
        self.evo_prior_sub_rate = float(evo_prior_sub_rate)
        self.evo_prior_indel_rate = float(evo_prior_indel_rate)
        self.evo_max_rate = float(evo_max_rate)
        self.unk_token_id = int(unk_token_id)
        self.mask_token_id = int(mask_token_id)

        self._resolve_derived_fields()
        self._validate()

        # `num_labels` is a property on PretrainedConfig backed by
        # `id2label`/`label2id`; forward through kwargs (not as a direct attr)
        # so the base class's bookkeeping stays consistent.
        kwargs.setdefault("num_labels", int(num_labels))

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Derived-field resolution
    # ------------------------------------------------------------------

    def _resolve_derived_fields(self) -> None:
        """Fill in any `None` derived fields from the source dimensions."""
        if self.head_dim is None:
            if self.num_attention_heads == 0:
                raise ValueError("num_attention_heads must be > 0.")
            self.head_dim = self.hidden_size // self.num_attention_heads

        if self.intermediate_size is None:
            self.intermediate_size = self._derive_intermediate_size(
                self.hidden_size, self.ffn_activation
            )

        if self.rope_fraction is not None and (
            not math.isfinite(self.rope_fraction) or not (0.0 <= self.rope_fraction <= 1.0)
        ):
            raise ValueError(
                f"rope_fraction must be a finite float in [0.0, 1.0]; got {self.rope_fraction}."
            )

        if self.rope_dim is None and self.nope_dim is None:
            if self.rope_fraction is None or self.rope_fraction == 1.0:
                self.rope_dim = self.head_dim
            elif self.rope_fraction == 0.0:
                self.rope_dim = 0
            else:
                max_even = self.head_dim - (self.head_dim % 2)
                self.rope_dim = min(max_even, 2 * round(self.head_dim * self.rope_fraction / 2))
            self.nope_dim = self.head_dim - self.rope_dim
        elif self.rope_dim is None:
            assert self.nope_dim is not None
            self.rope_dim = self.head_dim - self.nope_dim
        elif self.nope_dim is None:
            self.nope_dim = self.head_dim - self.rope_dim

    @staticmethod
    def _derive_intermediate_size(hidden_size: int, ffn_activation: str) -> int:
        """Default FFN inner width for a hidden size, rounded to a multiple of 256.

        `relu2` (non-gated, 2 projections) uses ~4·D so total FFN params (~8·D²)
        stay at parity with the gated `swiglu`/`geglu` variants (~8/3·D). Shared
        by `_resolve_derived_fields` and `mup_base_intermediate_size` so the μP
        base FFN fan-in follows the exact same rounding.
        """
        if ffn_activation == "relu2":
            return round_up_to(4 * hidden_size, 256)
        return round_up_to(int(8 * hidden_size / 3), 256)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate(self) -> None:
        """Raise `ValueError` on any field combination the model cannot handle."""
        resolve_layer_execution_order(
            self.num_hidden_layers,
            num_loops=self.num_loops,
            loop_strategy=self.loop_strategy,
            loop_start=self.loop_start,
            loop_end=self.loop_end,
        )
        validate_loop_extensions(
            num_loops=self.num_loops,
            loop_strategy=self.loop_strategy,
            loop_input_injection=self.loop_input_injection,
            loop_gate=self.loop_gate,
            loop_gate_init=self.loop_gate_init,
            loop_untie_norms=self.loop_untie_norms,
            loop_step_conditioning=self.loop_step_conditioning,
        )
        self.loop_gate_init = float(self.loop_gate_init)
        if self.num_attention_heads <= 0:
            raise ValueError(f"num_attention_heads must be > 0; got {self.num_attention_heads}.")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_attention_heads "
                f"({self.num_attention_heads})."
            )
        if self.head_dim * self.num_attention_heads != self.hidden_size:
            raise ValueError(
                f"head_dim ({self.head_dim}) * num_attention_heads "
                f"({self.num_attention_heads}) must equal hidden_size ({self.hidden_size})."
            )

        assert self.rope_dim is not None and self.nope_dim is not None
        if self.rope_dim < 0:
            raise ValueError(f"rope_dim must be >= 0; got {self.rope_dim}.")
        if self.nope_dim < 0:
            raise ValueError(f"nope_dim must be >= 0; got {self.nope_dim}.")
        if self.rope_dim + self.nope_dim != self.head_dim:
            raise ValueError(
                f"rope_dim ({self.rope_dim}) + nope_dim ({self.nope_dim}) must equal "
                f"head_dim ({self.head_dim})."
            )
        if self.rope_dim % 2 != 0:
            raise ValueError(
                f"rope_dim must be even (each RoPE rotation consumes a channel pair); "
                f"got {self.rope_dim}."
            )
        if self.head_dim > 0:
            self.rope_fraction = self.rope_dim / self.head_dim

        if self.norm_type not in _VALID_NORM_TYPES:
            raise ValueError(
                f"norm_type must be one of {_VALID_NORM_TYPES}; got {self.norm_type!r}."
            )
        if self.norm_strategy not in _VALID_NORM_STRATEGIES:
            raise ValueError(
                f"norm_strategy must be one of {_VALID_NORM_STRATEGIES}; "
                f"got {self.norm_strategy!r}."
            )
        if self.qk_norm_mode not in _VALID_QK_NORM_MODES:
            raise ValueError(
                f"qk_norm_mode must be one of {_VALID_QK_NORM_MODES}; got {self.qk_norm_mode!r}."
            )
        if self.qk_norm_l2_scale_init is not None and self.qk_norm_l2_scale_init <= 0:
            raise ValueError(
                f"qk_norm_l2_scale_init must be positive when set; "
                f"got {self.qk_norm_l2_scale_init}."
            )
        if not 0 <= self.mask_dropout_reference_ratio < 1:
            raise ValueError(
                f"mask_dropout_reference_ratio must satisfy 0 <= ratio < 1; "
                f"got {self.mask_dropout_reference_ratio}."
            )
        if self.residual_scaling not in _VALID_RESIDUAL_SCALINGS:
            raise ValueError(
                f"residual_scaling must be one of {_VALID_RESIDUAL_SCALINGS}; "
                f"got {self.residual_scaling!r}."
            )
        if self.residual_gate not in _VALID_RESIDUAL_GATES:
            raise ValueError(
                f"residual_gate must be one of {_VALID_RESIDUAL_GATES}; got {self.residual_gate!r}."
            )
        if not math.isfinite(self.residual_gate_init):
            raise ValueError(f"residual_gate_init must be finite; got {self.residual_gate_init}.")
        if self.attn_output_gate not in _VALID_ATTN_OUTPUT_GATES:
            raise ValueError(
                f"attn_output_gate must be one of {_VALID_ATTN_OUTPUT_GATES}; "
                f"got {self.attn_output_gate!r}."
            )
        if self.value_residual not in _VALID_VALUE_RESIDUALS:
            raise ValueError(
                f"value_residual must be one of {_VALID_VALUE_RESIDUALS}; "
                f"got {self.value_residual!r}."
            )
        if not math.isfinite(self.value_residual_lambda_init):
            raise ValueError(
                f"value_residual_lambda_init must be finite; got {self.value_residual_lambda_init}."
            )
        if self.ffn_activation not in _VALID_FFN_ACTIVATIONS:
            raise ValueError(
                f"ffn_activation must be one of {_VALID_FFN_ACTIVATIONS}; "
                f"got {self.ffn_activation!r}."
            )
        if self.mlm_head_activation not in _VALID_MLM_HEAD_ACTIVATIONS:
            raise ValueError(
                f"mlm_head_activation must be one of {_VALID_MLM_HEAD_ACTIVATIONS}; "
                f"got {self.mlm_head_activation!r}."
            )
        if self.canon_activation not in _VALID_CANON_ACTIVATIONS:
            raise ValueError(
                f"canon_activation must be one of {_VALID_CANON_ACTIVATIONS}; "
                f"got {self.canon_activation!r}."
            )
        if self.classifier_pool not in _VALID_CLASSIFIER_POOLS:
            raise ValueError(
                f"classifier_pool must be one of {_VALID_CLASSIFIER_POOLS}; "
                f"got {self.classifier_pool!r}."
            )
        if self.gradient_checkpointing_mode not in _VALID_GRADIENT_CHECKPOINTING_MODES:
            raise ValueError(
                f"gradient_checkpointing_mode must be one of "
                f"{_VALID_GRADIENT_CHECKPOINTING_MODES}; "
                f"got {self.gradient_checkpointing_mode!r}."
            )
        if self.packed_attention not in _VALID_PACKED_ATTENTIONS:
            raise ValueError(
                f"packed_attention must be one of {_VALID_PACKED_ATTENTIONS}; "
                f"got {self.packed_attention!r}."
            )
        if self.packed_attention in {"flex", "varlen"} and self.attention_dropout > 0:
            raise ValueError(
                f"packed_attention={self.packed_attention!r} has no attention dropout; "
                f"set attention_dropout=0.0 (got {self.attention_dropout}) or use "
                "packed_attention='sdpa'."
            )

        if self.mup_base_width < 1:
            raise ValueError(f"mup_base_width must be >= 1; got {self.mup_base_width}.")
        if self.mup_output_mult <= 0:
            raise ValueError(f"mup_output_mult must be > 0; got {self.mup_output_mult}.")
        if self.evo_cond_dim <= 0:
            raise ValueError(f"evo_cond_dim must be > 0; got {self.evo_cond_dim}.")
        if not (
            math.isfinite(self.evo_t_min)
            and math.isfinite(self.evo_t_max)
            and 0.0 < self.evo_t_min < self.evo_t_max
        ):
            raise ValueError(
                f"evo_t_min and evo_t_max must be finite and satisfy 0 < evo_t_min < evo_t_max; "
                f"got evo_t_min={self.evo_t_min}, evo_t_max={self.evo_t_max}."
            )
        if not (math.isfinite(self.evo_prior_sub_rate) and self.evo_prior_sub_rate > 0.0):
            raise ValueError(
                f"evo_prior_sub_rate must be finite and > 0; got {self.evo_prior_sub_rate}."
            )
        if not (math.isfinite(self.evo_prior_indel_rate) and self.evo_prior_indel_rate > 0.0):
            raise ValueError(
                f"evo_prior_indel_rate must be finite and > 0; got {self.evo_prior_indel_rate}."
            )
        if not (math.isfinite(self.evo_max_rate) and self.evo_max_rate > 0.0):
            raise ValueError(f"evo_max_rate must be finite and > 0; got {self.evo_max_rate}.")

        if self.canon_enabled:
            if not self.canon_positions:
                raise ValueError("canon_positions must be non-empty when canon_enabled=True.")
            # Canon-A acts on the attention pre-norm stream, which exists under
            # pre/sandwich/post_sdpa (their post-norms sit downstream of every
            # Canon insertion point and leave A/C unchanged). hybrid suppresses
            # the outer attention pre-norm (QKV-norm moves inside attention), so
            # Canon-A has no defined insertion point there.
            if self.norm_strategy == "hybrid":
                raise ValueError(
                    "Canon is not supported with norm_strategy='hybrid' (it has no "
                    "outer attention pre-norm for Canon-A); use 'pre', 'sandwich', "
                    "or 'post_sdpa'. See docs/architecture.md, Canon semantics."
                )
            bad_positions = [p for p in self.canon_positions if p not in _VALID_CANON_POSITIONS]
            if bad_positions:
                raise ValueError(
                    f"canon_positions entries must be a subset of "
                    f"{sorted(_VALID_CANON_POSITIONS)}; got invalid entries {bad_positions}."
                )
            if len(set(self.canon_positions)) != len(self.canon_positions):
                raise ValueError(
                    f"canon_positions must not contain duplicates; got {self.canon_positions}."
                )
            # Cache the resolved per-layer list back onto the field so downstream
            # code (OplmBlock) can index it directly without re-resolving.
            self.canon_kernel_sizes = resolve_canon_kernel_sizes(
                self.canon_kernel_sizes, self.num_hidden_layers
            )

        if self.vocab_size != _DEFAULT_VOCAB_SIZE:
            warnings.warn(
                f"vocab_size={self.vocab_size} differs from the OPLM default "
                f"({_DEFAULT_VOCAB_SIZE}); custom vocabularies are not yet supported.",
                UserWarning,
                stacklevel=3,
            )

    # ------------------------------------------------------------------
    # μP (maximal update parametrization) helpers
    # ------------------------------------------------------------------

    def mup_width_mult(self) -> float:
        """Hidden-fan-in width multiplier `m = hidden_size / mup_base_width`.

        Returns `1.0` when μP is disabled (a no-op), so callers can multiply by
        it unconditionally. This is the single quantity that every hidden-fan-in
        matrix (attention/MLP/`lm_head.dense`) scales its init/LR by, and that the
        readout output-logit multiplier divides by. `down_proj` uses
        `intermediate_size / mup_base_intermediate_size()` instead — see
        `docs/mup-lr.md` ("Parameterization") for the per-matrix fan-in rule.
        """
        if not self.mup_enable:
            return 1.0
        return self.hidden_size / self.mup_base_width

    def mup_base_intermediate_size(self) -> int:
        """FFN inner width of the μP base model (a model of width `mup_base_width`).

        Derived from `mup_base_width` via the same rounding as the live
        `intermediate_size` (`_derive_intermediate_size`), so `down_proj`'s fan-in
        multiplier `intermediate_size / mup_base_intermediate_size()` absorbs the
        `round_up_to` rounding exactly instead of approximating it with `m`.
        """
        return self._derive_intermediate_size(self.mup_base_width, self.ffn_activation)

    @property
    def has_loop_extensions(self) -> bool:
        """Whether any Step 2 loop-boundary or pass-symmetry extension is enabled."""
        return (
            self.loop_input_injection != "none"
            or self.loop_gate != "none"
            or self.loop_untie_norms
            or self.loop_step_conditioning != "none"
        )

    def mup_fanin_mult(self, fan_in: int) -> float:
        """Per-matrix μP fan-in multiplier `m_W = fan_in / fan_in_base`.

        The single scaling quantity of the μP recipe (see `docs/mup-lr.md`, "Parameterization"): a
        matrix's live `fan_in` divided by its fan-in at the base width
        `mup_base_width`. Hidden-fan-in matrices (`q/k/v/o_proj`, `gate/up_proj`,
        `lm_head.dense`, the readout) map to `mup_base_width`; `down_proj`
        (fan-in = `intermediate_size`) maps to `mup_base_intermediate_size()`, so
        FFN rounding is absorbed exactly rather than approximated by the hidden
        multiplier `m`; and `concat_proj` (fan-in = `2 * hidden_size`) maps to
        `2 * mup_base_width`, i.e., `m`. Returns `1.0` when μP is disabled or at
        the base width (a no-op). Single source of truth shared by width-aware
        init (model) and per-group LR scaling (training).

        Args:
            fan_in: The matrix's input dimension (`nn.Linear.in_features`). For a
                real config `intermediate_size != hidden_size`, so matching on
                `intermediate_size` unambiguously selects `down_proj`.
        """
        if not self.mup_enable:
            return 1.0
        if fan_in == self.intermediate_size:
            return fan_in / self.mup_base_intermediate_size()
        if fan_in == 2 * self.hidden_size:
            return self.mup_width_mult()
        return fan_in / self.mup_base_width
