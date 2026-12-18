"""Evolutionary conditioning and CTMC rate head modules for OPLM.evo."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from .norm import make_norm

if TYPE_CHECKING:
    from .configuration_oplm import OplmConfig

__all__ = [
    "EVO_AA_ORDER",
    "EVO_AA_TOKEN_IDS",
    "EVO_AA_TO_INDEX",
    "EvoBlockModulator",
    "EvoCTMCHead",
    "EvoConditioner",
    "EvoRateOutputs",
    "inverse_softplus",
]

# Canonical 20 amino acids matching VOCAB IDs 4..23 in tokenization_oplm.py.
EVO_AA_ORDER: str = "LAGVSERTIDPKQNFYMHWC"
EVO_AA_TOKEN_IDS: tuple[int, ...] = tuple(range(4, 24))
EVO_AA_TO_INDEX: dict[str, int] = {aa: idx for idx, aa in enumerate(EVO_AA_ORDER)}

_MLM_HEAD_ACTIVATIONS = {"gelu": F.gelu, "silu": F.silu, "relu": F.relu}
_MIN_RATE: float = 1e-5


def inverse_softplus(y: float) -> float:
    """Compute the inverse softplus ``log(exp(y) - 1)`` for positive ``y``."""
    if y <= 0.0:
        raise ValueError(f"inverse_softplus requires y > 0; got {y}.")
    if y > 30.0:
        return float(y)
    return math.log(math.expm1(y))


def _fourier_features(u: torch.Tensor, dim: int, max_freq: float = 1000.0) -> torch.Tensor:
    """Compute ``(..., dim)`` fp32 sinusoidal Fourier features for ``u in [0, 1]``."""
    half = dim // 2
    freqs = (
        2.0
        * math.pi
        * torch.exp(
            torch.linspace(0.0, math.log(max_freq), half, device=u.device, dtype=torch.float32)
        )
    )
    args = u.float().unsqueeze(-1) * freqs
    emb = torch.cat((torch.sin(args), torch.cos(args)), dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class EvoConditioner(nn.Module):
    """Per-token evolutionary conditioning MLP over remaining time and optional budgets.

    Encodes log-normalized ``evo_time`` with 64-dim fp32 Fourier features and optional
    ``sub_budget`` / ``indel_budget`` scalars paired with learned null embeddings so
    dropped Mode 1b conditioning (``has_*_budget == 0``) is distinct from explicit
    zero-budget engineering (``indel_budget == 0, has_indel_budget == 1``).
    """

    _FOURIER_DIM: int = 64
    _BUDGET_DIM: int = 16

    def __init__(
        self,
        cond_dim: int,
        t_min: float = 0.005,
        t_max: float = 2.5,
        norm_type: str = "layernorm",
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if cond_dim <= 0:
            raise ValueError(f"cond_dim must be > 0; got {cond_dim}.")
        if not (math.isfinite(t_min) and math.isfinite(t_max) and 0.0 < t_min < t_max):
            raise ValueError(
                f"t_min and t_max must satisfy 0 < t_min < t_max; got {t_min}, {t_max}."
            )
        self.cond_dim = int(cond_dim)
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self._log_t_min = math.log(self.t_min)
        self._log_t_span = math.log(self.t_max) - self._log_t_min

        self.sub_proj = nn.Linear(1, self._BUDGET_DIM, bias=True)
        self.indel_proj = nn.Linear(1, self._BUDGET_DIM, bias=True)
        self.null_sub_embed = nn.Parameter(torch.randn(self._BUDGET_DIM) * 0.02)
        self.null_indel_embed = nn.Parameter(torch.randn(self._BUDGET_DIM) * 0.02)

        in_dim = self._FOURIER_DIM + 2 * (self._BUDGET_DIM + 1)
        self.fc1 = nn.Linear(in_dim, self.cond_dim, bias=True)
        self.fc2 = nn.Linear(self.cond_dim, self.cond_dim, bias=True)
        for linear in (self.sub_proj, self.indel_proj, self.fc1, self.fc2):
            # Fixed-width conditioning linears do not scale with hidden_size under μP.
            linear._mup_fixed_width = True  # ty: ignore[unresolved-attribute]  # _init_weights
        self.norm: nn.Module = make_norm(norm_type, self.cond_dim, eps=norm_eps)

    @staticmethod
    def _resolve_budget(
        ref: torch.Tensor,
        budget: torch.Tensor | None,
        has_budget: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if budget is None:
            val = torch.zeros_like(ref)
            mask = torch.zeros_like(ref) if has_budget is None else has_budget.float()
        else:
            val = budget.float().clamp(0.0, 1.0)
            mask = torch.ones_like(ref) if has_budget is None else has_budget.float()
        return val, mask

    def forward(
        self,
        evo_time: torch.Tensor,
        sub_budget: torch.Tensor | None = None,
        has_sub_budget: torch.Tensor | None = None,
        indel_budget: torch.Tensor | None = None,
        has_indel_budget: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``(B, T, cond_dim)`` conditioning vectors from per-token scalars."""
        t_f = evo_time.float().clamp(min=self.t_min, max=self.t_max)
        u_t = (torch.log(t_f) - self._log_t_min) / self._log_t_span
        t_emb = _fourier_features(u_t, self._FOURIER_DIM)

        sub_val, sub_mask = self._resolve_budget(t_f, sub_budget, has_sub_budget)
        indel_val, indel_mask = self._resolve_budget(t_f, indel_budget, has_indel_budget)

        sub_mask_e = sub_mask.unsqueeze(-1)
        indel_mask_e = indel_mask.unsqueeze(-1)
        sub_proj = self.sub_proj(sub_val.unsqueeze(-1).to(self.sub_proj.weight.dtype)).float()
        indel_proj = self.indel_proj(
            indel_val.unsqueeze(-1).to(self.indel_proj.weight.dtype)
        ).float()

        sub_emb = sub_mask_e * sub_proj + (1.0 - sub_mask_e) * self.null_sub_embed.float()
        indel_emb = indel_mask_e * indel_proj + (1.0 - indel_mask_e) * self.null_indel_embed.float()

        feats = torch.cat((t_emb, sub_emb, sub_mask_e, indel_emb, indel_mask_e), dim=-1).to(
            self.fc1.weight.dtype
        )
        return self.norm(self.fc2(F.silu(self.fc1(feats))))


class EvoBlockModulator(nn.Module):
    """Low-rank zero-initialized FiLM modulator producing attention/FFN scales and shifts."""

    def __init__(self, cond_dim: int, hidden_size: int, rank: int = 64) -> None:
        super().__init__()
        if cond_dim <= 0 or hidden_size <= 0 or rank <= 0:
            raise ValueError(
                f"cond_dim, hidden_size, and rank must be > 0; "
                f"got cond_dim={cond_dim}, hidden_size={hidden_size}, rank={rank}."
            )
        inner_dim = min(int(rank), int(cond_dim))
        self.down = nn.Linear(cond_dim, inner_dim, bias=False)
        self.down._mup_fixed_width = True  # ty: ignore[unresolved-attribute]  # _init_weights
        self.proj = nn.Linear(inner_dim, 4 * hidden_size, bias=True)
        self.proj._init_zero = True  # ty: ignore[unresolved-attribute]  # read by _init_weights
        self.proj._mup_fixed_width = True  # ty: ignore[unresolved-attribute]  # _init_weights
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self, evo_cond: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project ``evo_cond`` into ``(scale_attn, shift_attn, scale_ffn, shift_ffn)``."""
        mod = self.proj(self.down(evo_cond))
        scale_attn, shift_attn, scale_ffn, shift_ffn = mod.chunk(4, dim=-1)
        return scale_attn, shift_attn, scale_ffn, shift_ffn


@dataclass
class EvoRateOutputs:
    """Factorized CTMC rate head outputs in fp32."""

    sub_rate: torch.Tensor
    sub_log_probs: torch.Tensor
    del_rate: torch.Tensor
    ins_rate: torch.Tensor
    ins_log_probs: torch.Tensor


def _make_rate_proj(hidden_size: int, prior_rate: float) -> nn.Linear:
    proj = nn.Linear(hidden_size, 1, bias=True)
    init_bias = inverse_softplus(prior_rate)
    proj._init_zero = True  # ty: ignore[unresolved-attribute]  # read by _init_weights
    proj._is_readout = True  # ty: ignore[unresolved-attribute]  # read by _init_weights / mup
    proj._init_bias = init_bias  # ty: ignore[unresolved-attribute]  # read by optim / reset
    nn.init.zeros_(proj.weight)
    nn.init.constant_(proj.bias, init_bias)
    return proj


class EvoCTMCHead(nn.Module):
    """Factorized Edit-Flow CTMC rate and amino-acid distribution head."""

    _aa_token_ids: torch.Tensor
    _token_to_aa_idx: torch.Tensor

    def __init__(
        self,
        config: OplmConfig,
        aa_token_ids: tuple[int, ...] = EVO_AA_TOKEN_IDS,
    ) -> None:
        super().__init__()
        if len(aa_token_ids) != len(EVO_AA_ORDER):
            raise ValueError(
                f"aa_token_ids must have length {len(EVO_AA_ORDER)}; got {len(aa_token_ids)}."
            )
        if len(set(aa_token_ids)) != len(aa_token_ids):
            raise ValueError(f"aa_token_ids must not contain duplicates; got {aa_token_ids}.")
        if any(tid < 0 or tid >= config.vocab_size for tid in aa_token_ids):
            raise ValueError(
                f"aa_token_ids must lie in [0, {config.vocab_size}); got {aa_token_ids}."
            )

        self.aa_token_ids: tuple[int, ...] = tuple(aa_token_ids)
        self.vocab_size: int = int(config.vocab_size)
        self.min_rate = _MIN_RATE
        self.max_rate = float(config.evo_max_rate)
        self.width_mult = config.mup_width_mult()
        self.output_mult = config.mup_output_mult / self.width_mult

        aa_ids_t, token_to_aa_t = self._build_lookup_tables(device=None)
        self.register_buffer("_aa_token_ids", aa_ids_t, persistent=True)
        self.register_buffer("_token_to_aa_idx", token_to_aa_t, persistent=True)
        # Under HF/accelerate meta-device init, buffers materialize later via to_empty()
        # with uninitialized memory; rebuild deterministically before first use.
        self._tables_initialized: bool = not self._aa_token_ids.is_meta

        self.sub_rate_proj = _make_rate_proj(config.hidden_size, config.evo_prior_sub_rate)
        self.del_rate_proj = _make_rate_proj(config.hidden_size, config.evo_prior_indel_rate)
        self.ins_rate_proj = _make_rate_proj(config.hidden_size, config.evo_prior_indel_rate)

        self.ins_dense = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.ins_act = _MLM_HEAD_ACTIVATIONS[config.mlm_head_activation]
        self.ins_norm: nn.Module = make_norm(
            config.norm_type, config.hidden_size, eps=config.norm_eps
        )
        self.ins_decoder = nn.Linear(config.hidden_size, len(self.aa_token_ids), bias=True)
        self.ins_decoder._is_residual_writer = False  # ty: ignore[unresolved-attribute]  # readout
        self.ins_decoder._is_readout = True  # ty: ignore[unresolved-attribute]  # readout

    def reset_rate_biases(self) -> None:
        """Reset rate projection biases to ``inverse_softplus(prior)``."""
        with torch.no_grad():
            for proj in (self.sub_rate_proj, self.del_rate_proj, self.ins_rate_proj):
                init_bias = float(getattr(proj, "_init_bias", 0.0))
                if proj.bias is not None:
                    nn.init.constant_(proj.bias, init_bias)

    def _build_lookup_tables(
        self, device: torch.device | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        aa_ids = torch.tensor(self.aa_token_ids, dtype=torch.long, device=device)
        token_to_aa = torch.full((self.vocab_size,), -1, dtype=torch.long, device=device)
        for idx, tid in enumerate(self.aa_token_ids):
            token_to_aa[tid] = idx
        return aa_ids, token_to_aa

    def _ensure_tables(self, device: torch.device) -> None:
        if device.type == "meta":
            return
        if (
            self._tables_initialized
            and not self._aa_token_ids.is_meta
            and not self._token_to_aa_idx.is_meta
            and self._aa_token_ids.device == device
            and self._token_to_aa_idx.device == device
        ):
            return
        with torch.inference_mode(False), torch.no_grad():
            aa_ids, token_to_aa = self._build_lookup_tables(device=device)
            if self._aa_token_ids.is_meta or self._aa_token_ids.device != device:
                self._aa_token_ids = aa_ids
            else:
                self._aa_token_ids.copy_(aa_ids)
            if self._token_to_aa_idx.is_meta or self._token_to_aa_idx.device != device:
                self._token_to_aa_idx = token_to_aa
            else:
                self._token_to_aa_idx.copy_(token_to_aa)
        self._tables_initialized = True

    def warm_start_from_mlm_head(self, lm_head: nn.Module) -> None:
        """Copy ``lm_head`` dense, norm, and AA-restricted decoder into the insertion head."""
        dense: nn.Linear = lm_head.dense  # ty: ignore[invalid-assignment]  # OplmMLMHead attr
        norm: nn.Module = lm_head.norm  # ty: ignore[invalid-assignment]  # OplmMLMHead attr
        decoder: nn.Linear = lm_head.decoder  # ty: ignore[invalid-assignment]  # OplmMLMHead attr
        self._ensure_tables(self.ins_decoder.weight.device)
        aa_ids = self._aa_token_ids.to(device=decoder.weight.device)
        with torch.no_grad():
            self.ins_dense.weight.copy_(dense.weight)
            if self.ins_dense.bias is not None and dense.bias is not None:
                self.ins_dense.bias.copy_(dense.bias)
            norm_w = getattr(norm, "weight", None)
            ins_norm_w = getattr(self.ins_norm, "weight", None)
            if isinstance(norm_w, torch.Tensor) and isinstance(ins_norm_w, torch.Tensor):
                ins_norm_w.copy_(norm_w)
            norm_b = getattr(norm, "bias", None)
            ins_norm_b = getattr(self.ins_norm, "bias", None)
            if isinstance(norm_b, torch.Tensor) and isinstance(ins_norm_b, torch.Tensor):
                ins_norm_b.copy_(norm_b)
            self.ins_decoder.weight.copy_(decoder.weight.index_select(0, aa_ids))
            if self.ins_decoder.bias is not None and decoder.bias is not None:
                self.ins_decoder.bias.copy_(decoder.bias.index_select(0, aa_ids))

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_logits: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> EvoRateOutputs:
        """Compute fp32 substitution, deletion, and insertion rates and AA log-probabilities."""
        rate_in = hidden_states if self.width_mult == 1.0 else hidden_states / self.width_mult
        sub_rate = F.softplus(self.sub_rate_proj(rate_in).squeeze(-1).float()).clamp(
            min=self.min_rate, max=self.max_rate
        )
        del_rate = F.softplus(self.del_rate_proj(rate_in).squeeze(-1).float()).clamp(
            min=self.min_rate, max=self.max_rate
        )
        ins_rate = F.softplus(self.ins_rate_proj(rate_in).squeeze(-1).float()).clamp(
            min=self.min_rate, max=self.max_rate
        )

        self._ensure_tables(lm_logits.device)
        sub_logits = lm_logits.index_select(-1, self._aa_token_ids).float()
        vocab_size = self._token_to_aa_idx.numel()
        in_bounds = (input_ids >= 0) & (input_ids < vocab_size)
        safe_ids = input_ids.clamp(min=0, max=vocab_size - 1)
        aa_idx = torch.where(in_bounds, self._token_to_aa_idx[safe_ids], -1)
        is_aa = aa_idx >= 0
        self_mask = F.one_hot(aa_idx.clamp(min=0), num_classes=len(self.aa_token_ids)).bool()
        self_mask = self_mask & is_aa.unsqueeze(-1)
        sub_log_probs = F.log_softmax(sub_logits.masked_fill(self_mask, float("-inf")), dim=-1)

        ins_hidden = self.ins_norm(self.ins_act(self.ins_dense(hidden_states)))
        ins_logits = self.ins_decoder(self.output_mult * ins_hidden).float()
        ins_log_probs = F.log_softmax(ins_logits, dim=-1)

        return EvoRateOutputs(
            sub_rate=sub_rate,
            sub_log_probs=sub_log_probs,
            del_rate=del_rate,
            ins_rate=ins_rate,
            ins_log_probs=ins_log_probs,
        )
