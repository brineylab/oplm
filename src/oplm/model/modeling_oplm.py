"""All public Oplm* model classes — single file for trust_remote_code compatibility.

The architecture doc keeps every public model class in one module so that
`auto_map` + `trust_remote_code` loading works without chasing imports across
files. Internal building blocks live in their own modules and are imported here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import (
    BaseModelOutput,
    MaskedLMOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
)

# A few of these relative imports (`attention`, `canon_kernel`, `conv`, `ffn`, `masking`, `rope`)
# are not used directly here — they are reached transitively via `transformer`.
# They are imported anyway so that loading custom code from a local directory
# with trust_remote_code=True bundles every helper file: HuggingFace copies only
# a module's *direct* relative imports (depth-1; see
# transformers.dynamic_module_utils.get_cached_module_file). `_REMOTE_CODE_DEPS`
# references the otherwise-unused names so linters don't flag them.
from .attention import OplmAttention
from .canon_kernel import TRITON_AVAILABLE
from .configuration_oplm import _VALID_GRADIENT_CHECKPOINTING_MODES, OplmConfig
from .conv import CanonConv
from .embedding import cls_pool, mean_pool
from .evo_modules import (
    EVO_AA_ORDER,
    EVO_AA_TO_INDEX,
    EVO_AA_TOKEN_IDS,
    EvoBlockModulator,
    EvoConditioner,
    EvoCTMCHead,
    EvoRateOutputs,
    inverse_softplus,
)
from .ffn import GEGLU, SwiGLU
from .loop_modules import LoopCycleGate, LoopInputInjector, LoopStepConditioner
from .looping import (
    LoopSchedule,
    resolve_layer_execution_order,
    resolve_loop_schedule,
    validate_loop_extensions,
)
from .masking import prepare_attention_mask
from .norm import OplmLayerNorm, OplmRMSNorm, make_norm
from .outputs import LogitsConfig, LogitsOutput
from .rope import RotaryEmbedding
from .transformer import OplmBlock, OplmStack

_REMOTE_CODE_DEPS = (
    LoopSchedule,
    resolve_layer_execution_order,
    resolve_loop_schedule,
    validate_loop_extensions,
    LoopInputInjector,
    LoopCycleGate,
    LoopStepConditioner,
    TRITON_AVAILABLE,
    OplmAttention,
    CanonConv,
    SwiGLU,
    GEGLU,
    prepare_attention_mask,
    RotaryEmbedding,
    EVO_AA_ORDER,
    EVO_AA_TO_INDEX,
    EVO_AA_TOKEN_IDS,
    EvoBlockModulator,
    inverse_softplus,
)

if TYPE_CHECKING:
    from pathlib import Path

    from transformers.tokenization_utils_base import BatchEncoding, PreTrainedTokenizerBase

__all__ = [
    "OplmPreTrainedModel",
    "OplmBaseModelOutput",
    "OplmMaskedLMOutput",
    "OplmEvoOutput",
    "OplmModel",
    "OplmForMaskedLM",
    "OplmForSequenceClassification",
    "OplmForTokenClassification",
    "OplmMLMHead",
    "EsmcCompatMixin",
]


@dataclass
class OplmBaseModelOutput(BaseModelOutput):
    """BaseModelOutput carrying optional post-RoPE ``(q, k)`` pairs for selected layers."""

    qk_states: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None


@dataclass
class OplmMaskedLMOutput(MaskedLMOutput):
    """MaskedLMOutput carrying optional post-RoPE ``(q, k)`` pairs for selected layers."""

    qk_states: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None


@dataclass
class OplmEvoOutput(OplmMaskedLMOutput):
    """OplmMaskedLMOutput carrying optional CTMC rate predictions from ``EvoCTMCHead``."""

    evo_rates: EvoRateOutputs | None = None


_MLM_HEAD_ACTIVATIONS = {"gelu": F.gelu, "silu": F.silu, "relu": F.relu}


class OplmPreTrainedModel(PreTrainedModel):
    """Abstract base for every OPLM model: weight init, gradient checkpointing, tokenizer attach."""

    config_class = OplmConfig
    base_model_prefix = "oplm"
    main_input_name = "input_ids"
    supports_gradient_checkpointing = True
    _no_split_modules = ["OplmBlock"]
    _supports_sdpa = True
    _supports_flash_attn_2 = False

    def mark_tied_weights_as_initialized(self, loading_info: Any) -> None:
        """Preserve absent tied aliases until Transformers resolves their source.

        This handles input-embedding/MLM-head sharing (tie_word_embeddings=True);
        looped blocks reuse their module directly and do not need this workaround.

        Reproduced with Transformers 5.3.0: a checkpoint may store only one name
        for the shared parameter. The parent hook marks the absent alias initialized,
        then its remote-code module-sharing heuristic removes that alias from
        missing_keys. The later tie_weights call consequently treats both names as
        loaded and skips tying, potentially leaving the head on the meta device or
        with uninitialized values. Preserve the missing names across that hook so
        normal tying can resolve the saved alias and still report both aliases absent.
        """
        # Upgrade note: this depends on Transformers internals: the hook running
        # before tie_weights, all_tied_weights_keys being a target-to-source mapping,
        # and loading_info.missing_keys being a mutable set. Future loader changes
        # may break this workaround or make it redundant. Before adapting/removing
        # it, check the upstream loading/initialization order and rerun
        # tests/model/test_save_load.py, tests/model/test_push_to_hub.py, and
        # tests/training/test_initialization.py (including missing tied aliases).
        tied_names = self.all_tied_weights_keys.keys() | self.all_tied_weights_keys.values()
        missing_tied = loading_info.missing_keys & tied_names
        super().mark_tied_weights_as_initialized(loading_info)
        loading_info.missing_keys.update(missing_tied)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize weights per §15.1 of the architecture doc.

        Residual-stream-writing projections (attention `o_proj`, FFN
        `down_proj`) are marked `_is_residual_writer = True` in their parent
        modules; when `config.init_scale_output_projections` is set, their std
        is shrunk by `1/sqrt(2 * num_hidden_layers)` to keep the residual
        stream variance stable with depth.

        Under μP (`config.mup_enable`), hidden weight matrices additionally
        shrink their std by `1/sqrt(m_W)`, where `m_W` is the per-matrix fan-in
        multiplier `fan_in / fan_in_base` (`OplmConfig.mup_fanin_mult`). μP
        readouts (`lm_head.decoder`, the `classifier` heads; tagged
        `_is_readout = True`), fixed-width auxiliary linears (tagged
        `_mup_fixed_width = True`, e.g. `EvoConditioner` / `EvoBlockModulator`),
        and embeddings (μP input weights) keep a width-independent std `σ` and
        never receive the `1/sqrt(m_W)` factor. Every μP factor is a no-op
        (`m_W = 1`) at the base width or when μP is disabled, so init is
        bit-for-bit identical to the non-μP path there.
        """
        std = self.config.initializer_range

        if isinstance(module, nn.Linear):
            init_bias = float(getattr(module, "_init_bias", 0.0))
            if getattr(module, "_init_zero", False):
                nn.init.zeros_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, init_bias)
                return
            if getattr(module, "_is_readout", False) or getattr(module, "_mup_fixed_width", False):
                # μP readout or width-independent auxiliary linear: constant std, no 1/sqrt(m_W).
                module_std = std
            else:
                module_std = std / math.sqrt(self.config.mup_fanin_mult(module.in_features))
                if getattr(module, "_is_residual_writer", False) and (
                    self.config.init_scale_output_projections
                ):
                    module_std /= math.sqrt(2 * self.config.num_hidden_layers)
            nn.init.trunc_normal_(
                module.weight, mean=0.0, std=module_std, a=-2 * module_std, b=2 * module_std
            )
            if module.bias is not None:
                nn.init.constant_(module.bias, init_bias)
        elif isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-2 * std, b=2 * std)
            # HF convention: do NOT zero the <pad> row.
        elif isinstance(module, nn.Conv1d):
            nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-2 * std, b=2 * std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (OplmLayerNorm, OplmRMSNorm)):
            if getattr(module, "weight", None) is not None:
                nn.init.ones_(module.weight)
            if getattr(module, "bias", None) is not None:
                # nn.Module.__getattr__ types `.bias` as Tensor | Module; it is a Tensor here.
                nn.init.zeros_(module.bias)  # ty: ignore[invalid-argument-type]
        elif isinstance(module, LoopInputInjector):
            module.reset_parameters()
        elif isinstance(module, EvoConditioner):
            for param in (module.null_sub_embed, module.null_indel_embed):
                if not getattr(param, "_is_hf_initialized", False):
                    nn.init.normal_(param, mean=0.0, std=std)
        elif isinstance(module, OplmStack):
            if module.evo_lock_embed is not None and not getattr(
                module.evo_lock_embed, "_is_hf_initialized", False
            ):
                nn.init.zeros_(module.evo_lock_embed)
        elif isinstance(module, EvoCTMCHead):
            if not module._aa_token_ids.is_meta:
                with torch.no_grad():
                    device = module._aa_token_ids.device
                    module._aa_token_ids.copy_(
                        torch.tensor(module.aa_token_ids, dtype=torch.long, device=device)
                    )
                    token_to_aa = torch.full(
                        (module._token_to_aa_idx.numel(),), -1, dtype=torch.long, device=device
                    )
                    for idx, tid in enumerate(module.aa_token_ids):
                        token_to_aa[tid] = idx
                    module._token_to_aa_idx.copy_(token_to_aa)
        elif isinstance(module, nn.ParameterList):
            init_const = getattr(module, "_init_const", None)
            if init_const is not None:
                init_val = float(init_const)
                with torch.no_grad():
                    for param in module:
                        if not getattr(param, "_is_hf_initialized", False):
                            param.fill_(init_val)

    # ------------------------------------------------------------------
    # Gradient checkpointing — propagate the toggle to every OplmBlock.
    # ------------------------------------------------------------------

    def _set_gradient_checkpointing(self, value: bool, mode: str | None = None) -> None:
        self.gradient_checkpointing = value
        for module in self.modules():
            if isinstance(module, OplmBlock | OplmStack):
                module.gradient_checkpointing = value
                if mode is not None:
                    module.gradient_checkpointing_mode = mode

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
        """Enable activation checkpointing on every transformer block.

        Honors an optional ``{"mode": "full" | "selective"}`` entry in
        ``gradient_checkpointing_kwargs``; when absent, falls back to
        ``config.gradient_checkpointing_mode`` (default ``"full"``). ``"selective"``
        keeps matmul/SDPA outputs resident and recomputes only cheap ops, trading
        less memory savings for substantially less recompute than ``"full"``.
        """
        mode = (gradient_checkpointing_kwargs or {}).get("mode")
        if mode is None:
            mode = getattr(self.config, "gradient_checkpointing_mode", "full")
        if mode not in _VALID_GRADIENT_CHECKPOINTING_MODES:
            raise ValueError(
                f"gradient_checkpointing mode must be one of "
                f"{_VALID_GRADIENT_CHECKPOINTING_MODES}; got {mode!r}."
            )
        self._set_gradient_checkpointing(True, mode=mode)

    def gradient_checkpointing_disable(self) -> None:
        """Disable activation checkpointing on every transformer block."""
        self._set_gradient_checkpointing(False)

    # ------------------------------------------------------------------
    # Tokenizer auto-attachment.
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | Path | None, *args: Any, **kwargs: Any
    ) -> Any:
        """Load the model and best-effort attach the saved tokenizer.

        If no tokenizer files sit next to the weights (scratch models, offline
        workflows, tests), `model.tokenizer` stays `None` and any call to
        `tokenize`/`encode`/`logits` raises with an actionable message.
        With `output_loading_info=True`, preserve the framework's `(model, info)` return.
        """
        result = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        model = result[0] if isinstance(result, tuple) else result
        try:
            from transformers import AutoTokenizer

            model.tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path,
                trust_remote_code=kwargs.get("trust_remote_code", False),
                local_files_only=kwargs.get("local_files_only", False),
            )
        except (OSError, ValueError):
            model.tokenizer = None
        return result


class EsmcCompatMixin:
    """ESM-C-style convenience API (`tokenize`, `encode`, `logits`).

    Holds an optional `self.tokenizer`. There is deliberately no lazy
    `AutoTokenizer.from_pretrained` fallback — that pattern silently breaks for
    scratch models, offline workflows, and tests where tokenizer files do not
    exist next to the config. Attach a tokenizer either by loading through
    `Oplm*.from_pretrained(<path-with-tokenizer-files>)` or by assigning
    `model.tokenizer = AutoTokenizer.from_pretrained(...)`.
    """

    # NOTE: no class-level type annotation on `tokenizer` — transformers'
    # `PreTrainedModel.__init_subclass__` eagerly resolves class-body
    # annotations via `get_type_hints`, which would force a runtime import of
    # `PreTrainedTokenizerBase`. The plain default keeps that import deferrable.
    tokenizer = None

    def tokenize(self, seqs: list[str], **tokenizer_kwargs) -> BatchEncoding:
        """Tokenize `seqs` with the attached tokenizer and move to the model device."""
        tok = self._require_tokenizer()
        defaults = {"return_tensors": "pt", "padding": True}
        defaults.update(tokenizer_kwargs)
        batch = tok(seqs, **defaults)
        try:
            # EsmcCompatMixin is always mixed into an nn.Module subclass.
            device = next(self.parameters()).device  # ty: ignore[unresolved-attribute]
        except StopIteration:
            device = torch.device("cpu")
        return batch.to(device)

    def encode(self, seqs: list[str], **tokenizer_kwargs) -> torch.Tensor:
        """ESM-C-compatible: return the padded `input_ids` only.

        Warning:
            This returns input IDs **without** the attention mask. If you feed
            the result into `forward()` without also passing `attention_mask`,
            pad tokens are treated as real input. Prefer `tokenize()` (returns
            the full `BatchEncoding`) or `logits()` (handles the mask plumbing
            internally).
        """
        return self.tokenize(seqs, **tokenizer_kwargs).input_ids

    def logits(self, seqs: list[str], config: LogitsConfig | None = None) -> LogitsOutput:
        """Run the model on `seqs` and return a structured `LogitsOutput`."""
        cfg = config or LogitsConfig()
        batch = self.tokenize(seqs)
        out = self(  # ty: ignore[call-non-callable]  # mixin is always mixed into nn.Module
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            output_hidden_states=(cfg.return_hidden_states or cfg.return_embeddings),
            output_attentions=cfg.return_attentions,
            return_dict=True,
        )
        embeddings = None
        if cfg.return_embeddings:
            # `OplmModel` exposes the post-final-norm state directly; task heads
            # only carry the per-layer tuple, so fall back to its last entry.
            embeddings = getattr(out, "last_hidden_state", None)
            if embeddings is None:
                embeddings = out.hidden_states[-1]
        return LogitsOutput(
            sequence_logits=getattr(out, "logits", None) if cfg.sequence else None,
            embeddings=embeddings,
            hidden_states=out.hidden_states if cfg.return_hidden_states else None,
            attentions=out.attentions if cfg.return_attentions else None,
        )

    def _require_tokenizer(self) -> PreTrainedTokenizerBase:
        if getattr(self, "tokenizer", None) is None:
            raise RuntimeError(
                "No tokenizer attached. Either load via "
                "`Oplm*.from_pretrained(<path-with-tokenizer-files>)` "
                "or assign one manually with "
                "`model.tokenizer = AutoTokenizer.from_pretrained(...)`."
            )
        # Narrowed non-None by the guard above; ty does not track it through getattr.
        return self.tokenizer  # ty: ignore[invalid-return-type]


class OplmModel(OplmPreTrainedModel, EsmcCompatMixin):
    """The OPLM encoder backbone — token embedding, N × OplmBlock, final norm.

    Returns a `BaseModelOutput`. Has no task head, so `logits()` returns
    `sequence_logits=None` (there is no `logits` attribute on the output).
    """

    def __init__(self, config: OplmConfig) -> None:
        super().__init__(config)
        self.backbone = OplmStack(config)
        self.tokenizer = None
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.backbone.embed_tokens.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.backbone.embed_tokens.embed_tokens = value

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        segment_ids: torch.Tensor | None = None,
        return_qk_layers: tuple[int, ...] | None = None,
        return_hidden_layers: tuple[int, ...] | None = None,
        cu_seqlens: torch.Tensor | None = None,
        evo_time: torch.Tensor | None = None,
        sub_budget: torch.Tensor | None = None,
        has_sub_budget: torch.Tensor | None = None,
        indel_budget: torch.Tensor | None = None,
        has_indel_budget: torch.Tensor | None = None,
        locked_mask: torch.Tensor | None = None,
    ) -> BaseModelOutput | tuple:
        output_attentions = (
            output_attentions if output_attentions is not None else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        backbone_out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            segment_ids=segment_ids,
            return_qk_layers=return_qk_layers,
            return_hidden_layers=return_hidden_layers,
            cu_seqlens=cu_seqlens,
            evo_time=evo_time,
            sub_budget=sub_budget,
            has_sub_budget=has_sub_budget,
            indel_budget=indel_budget,
            has_indel_budget=has_indel_budget,
            locked_mask=locked_mask,
        )
        if return_qk_layers is not None:
            last_hidden, hidden_states, attentions, qk_states = backbone_out
            if not return_dict:
                return tuple(
                    v for v in (last_hidden, hidden_states, attentions, qk_states) if v is not None
                )
            return OplmBaseModelOutput(
                last_hidden_state=last_hidden,
                hidden_states=hidden_states,
                attentions=attentions,
                qk_states=qk_states,
            )
        last_hidden, hidden_states, attentions = backbone_out

        if not return_dict:
            return tuple(v for v in (last_hidden, hidden_states, attentions) if v is not None)
        return BaseModelOutput(
            last_hidden_state=last_hidden,
            hidden_states=hidden_states,
            attentions=attentions,
        )


class OplmMLMHead(nn.Module):
    """Masked-language-model head: dense -> activation -> norm -> decoder."""

    def __init__(self, config: OplmConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.act = _MLM_HEAD_ACTIVATIONS[config.mlm_head_activation]
        self.norm = make_norm(config.norm_type, config.hidden_size, eps=config.norm_eps)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=True)
        # The decoder writes to vocab space, NOT the residual stream: no 1/sqrt(2L) scaling.
        self.decoder._is_residual_writer = False  # ty: ignore[unresolved-attribute]  # nn.Module setattr
        # μP readout: width-independent init (constant σ, no 1/sqrt(m)); consumed
        # by _init_weights (Phase 2) and the coord-check labeling.
        self.decoder._is_readout = True  # ty: ignore[unresolved-attribute]  # nn.Module setattr
        # μP output-logit multiplier: mup_output_mult / m (m = hidden-fan-in width
        # mult, the decoder's fan-in). 1.0 when μP is off, so this is a no-op.
        # Applied to the decoder *input* in forward so logits are Θ(1/√m) at init
        # with the correct update scale — matching mup.MuReadout.
        self.output_mult = config.mup_output_mult / config.mup_width_mult()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Scale the decoder *input* (matmul path only), not its output, so the
        # additive decoder.bias is left untouched.
        return self.decoder(self.output_mult * self.norm(self.act(self.dense(x))))


class OplmForMaskedLM(OplmPreTrainedModel, EsmcCompatMixin):
    """OPLM with a masked-language-model head."""

    _tied_weights_keys = {
        "lm_head.decoder.weight": "oplm.backbone.embed_tokens.embed_tokens.weight"
    }

    def __init__(self, config: OplmConfig) -> None:
        super().__init__(config)
        self.oplm = OplmModel(config)
        self.lm_head = OplmMLMHead(config)
        self.evo_head: EvoCTMCHead | None = EvoCTMCHead(config) if config.evo_enabled else None
        self.tokenizer = None
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.oplm.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.oplm.set_input_embeddings(value)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head.decoder

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head.decoder = new_embeddings

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        segment_ids: torch.Tensor | None = None,
        return_qk_layers: tuple[int, ...] | None = None,
        return_hidden_layers: tuple[int, ...] | None = None,
        cu_seqlens: torch.Tensor | None = None,
        evo_time: torch.Tensor | None = None,
        sub_budget: torch.Tensor | None = None,
        has_sub_budget: torch.Tensor | None = None,
        indel_budget: torch.Tensor | None = None,
        has_indel_budget: torch.Tensor | None = None,
        locked_mask: torch.Tensor | None = None,
        return_evo_rates: bool = False,
    ) -> MaskedLMOutput | tuple:
        # segment_ids: (B, T) for a packed batch (several sequences per row): 1..n per
        # sequence, 0 at pads. Each sequence then sees only itself, as if it had its own row.
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        want_evo_rates = evo_time is not None or return_evo_rates
        if want_evo_rates:
            if self.evo_head is None:
                raise ValueError(
                    "evo_time and return_evo_rates require evo_enabled=True on OplmConfig."
                )
            if input_ids is None:
                raise ValueError(
                    "evo_time and return_evo_rates require input_ids for self-substitution masking."
                )

        outputs = self.oplm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            segment_ids=segment_ids,
            return_qk_layers=return_qk_layers,
            return_hidden_layers=return_hidden_layers,
            cu_seqlens=cu_seqlens,
            evo_time=evo_time,
            sub_budget=sub_budget,
            has_sub_budget=has_sub_budget,
            indel_budget=indel_budget,
            has_indel_budget=has_indel_budget,
            locked_mask=locked_mask,
        )
        logits = self.lm_head(outputs.last_hidden_state).float()

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )

        if want_evo_rates:
            assert self.evo_head is not None
            assert input_ids is not None
            evo_rates = self.evo_head(outputs.last_hidden_state, logits, input_ids)
            qk_states = getattr(outputs, "qk_states", None)
            if not return_dict:
                output = (logits, outputs.hidden_states, outputs.attentions, qk_states, evo_rates)
                output = tuple(v for v in output if v is not None)
                return ((loss,) + output) if loss is not None else output
            return OplmEvoOutput(
                loss=loss,  # ty: ignore[invalid-argument-type]
                logits=logits,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                qk_states=qk_states,
                evo_rates=evo_rates,
            )

        if return_qk_layers is not None:
            qk_states = getattr(outputs, "qk_states", None)
            if not return_dict:
                output = (logits, outputs.hidden_states, outputs.attentions, qk_states)
                output = tuple(v for v in output if v is not None)
                return ((loss,) + output) if loss is not None else output
            return OplmMaskedLMOutput(
                loss=loss,  # ty: ignore[invalid-argument-type]
                logits=logits,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                qk_states=qk_states,
            )

        if not return_dict:
            output = (logits, outputs.hidden_states, outputs.attentions)
            output = tuple(v for v in output if v is not None)
            return ((loss,) + output) if loss is not None else output
        return MaskedLMOutput(
            # transformers stubs annotate loss as FloatTensor; torch ops return Tensor.
            loss=loss,  # ty: ignore[invalid-argument-type]
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class OplmForSequenceClassification(OplmPreTrainedModel, EsmcCompatMixin):
    """OPLM with a pooled sequence-classification head."""

    def __init__(self, config: OplmConfig) -> None:
        super().__init__(config)
        self.num_labels = config.num_labels
        self.oplm = OplmModel(config)
        if config.pre_head_norm:
            self.pre_head_norm: nn.Module = make_norm(
                config.norm_type, config.hidden_size, eps=config.norm_eps
            )
        else:
            self.pre_head_norm = nn.Identity()
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels, bias=True)
        # μP readout: width-independent init (constant σ, never σ/sqrt(m)).
        # See docs/mup-lr.md, "Parameterization".
        self.classifier._is_readout = True  # ty: ignore[unresolved-attribute]  # nn.Module setattr
        self.tokenizer = None
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.oplm.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.oplm.set_input_embeddings(value)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
    ) -> SequenceClassifierOutput | tuple:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.oplm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        last_hidden = outputs.last_hidden_state

        if self.config.classifier_pool == "cls":
            pooled = cls_pool(last_hidden)
        else:
            pooled_mask = self._pooling_mask(attention_mask, last_hidden)
            pooled = mean_pool(last_hidden, pooled_mask)

        pooled = self.pre_head_norm(pooled)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled).float()

        loss = self._compute_loss(logits, labels)

        if not return_dict:
            output = (logits, outputs.hidden_states, outputs.attentions)
            output = tuple(v for v in output if v is not None)
            return ((loss,) + output) if loss is not None else output
        return SequenceClassifierOutput(
            # transformers stubs annotate loss as FloatTensor; torch ops return Tensor.
            loss=loss,  # ty: ignore[invalid-argument-type]
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    @staticmethod
    def _pooling_mask(attention_mask: torch.Tensor | None, hidden: torch.Tensor) -> torch.Tensor:
        if attention_mask is not None:
            return attention_mask
        return hidden.new_ones(hidden.shape[:2], dtype=torch.long)

    def _compute_loss(
        self, logits: torch.Tensor, labels: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Loss with HF-style `problem_type` inference (regression / classification)."""
        if labels is None:
            return None

        problem_type = self.config.problem_type
        if problem_type is None:
            if self.num_labels == 1:
                problem_type = "regression"
            elif labels.dtype in (torch.long, torch.int):
                problem_type = "single_label_classification"
            else:
                problem_type = "multi_label_classification"
            self.config.problem_type = problem_type

        if problem_type == "regression":
            if self.num_labels == 1:
                return F.mse_loss(logits.squeeze(-1), labels.squeeze(-1))
            return F.mse_loss(logits, labels)
        if problem_type == "single_label_classification":
            return F.cross_entropy(logits.view(-1, self.num_labels), labels.view(-1))
        return F.binary_cross_entropy_with_logits(logits, labels.float())


class OplmForTokenClassification(OplmPreTrainedModel, EsmcCompatMixin):
    """OPLM with a per-token classification head."""

    def __init__(self, config: OplmConfig) -> None:
        super().__init__(config)
        self.num_labels = config.num_labels
        self.oplm = OplmModel(config)
        if config.pre_head_norm:
            self.pre_head_norm: nn.Module = make_norm(
                config.norm_type, config.hidden_size, eps=config.norm_eps
            )
        else:
            self.pre_head_norm = nn.Identity()
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels, bias=True)
        # μP readout: width-independent init (constant σ, never σ/sqrt(m)).
        # See docs/mup-lr.md, "Parameterization".
        self.classifier._is_readout = True  # ty: ignore[unresolved-attribute]  # nn.Module setattr
        self.tokenizer = None
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.oplm.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.oplm.set_input_embeddings(value)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
    ) -> TokenClassifierOutput | tuple:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.oplm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        hidden = self.pre_head_norm(outputs.last_hidden_state)
        hidden = self.dropout(hidden)
        logits = self.classifier(hidden).float()

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.num_labels),
                labels.view(-1),
                ignore_index=-100,
            )

        if not return_dict:
            output = (logits, outputs.hidden_states, outputs.attentions)
            output = tuple(v for v in output if v is not None)
            return ((loss,) + output) if loss is not None else output
        return TokenClassifierOutput(
            # transformers stubs annotate loss as FloatTensor; torch ops return Tensor.
            loss=loss,  # ty: ignore[invalid-argument-type]
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
