"""Language-model shim: per-layer LayerNorm + projection, softmax layer mix, single-to-pair.

Ported from Biohub's ESMFold2 ``LanguageModelShim`` and ``SingleToPair``
(esm/models/esmfold2/layers.py, Apache-2.0; see THIRD_PARTY_NOTICES.md), with the released
checkpoint's names (``language_model.{layer_weights, pair_input_norm, pair_proj,
single_to_pair.{downproject, output_fc1, output_fc2}, pair_output_norm}``). Modifications: the
layer mix is an explicit einsum (upstream's ``weights @ x`` + ``squeeze(-2)`` breaks at
``L == 1``); the pair product is block-local (spec §4.6); the hidden states come from any
LM that exposes a ``(B, L, K, D)`` stack — the OPLM runner here feeds every chain as its own
batch row with BOS/EOS (spec §4.5) instead of one packed row per complex.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from oplm.fold.data.vocab import MolType
from oplm.fold.ffn import make_fold_norm
from oplm.fold.pair import outer_product_difference
from oplm.fold.trunk import map_rows
from oplm.model import OplmModel

if TYPE_CHECKING:
    from torch import Tensor

    from oplm.fold.configuration_fold import FoldConfig
    from oplm.fold.data.featurize import FoldFeatures

__all__ = [
    "LanguageModelShim",
    "SingleToPair",
    "frozen_lm_hidden_states",
    "lm_state_count",
    "mask_lm_inputs",
]


class SingleToPair(nn.Module):
    """``fc2(gelu(fc1(cat[x_i * x_j, x_i - x_j])))`` after a biased down-projection."""

    def __init__(self, width: int, hidden: int, out_width: int) -> None:
        super().__init__()
        self.downproject = nn.Linear(width, width, bias=True)
        self.output_fc1 = nn.Linear(2 * width, hidden, bias=True)
        self.output_fc2 = nn.Linear(hidden, out_width, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.downproject(x)
        return self.output_fc2(F.gelu(self.output_fc1(outer_product_difference(x))))


class LanguageModelShim(nn.Module):
    """LM states ``(B, L, K, D)`` -> pair ``(B, I, J, pair)`` (checkpoint ``language_model``)."""

    layer_weights: nn.Parameter | None
    layer_gate: nn.Linear | None

    def __init__(self, config: FoldConfig) -> None:
        super().__init__()
        self.mix_type = config.lm_mix_type
        self.layer_weights = None
        self.layer_gate = None
        if self.mix_type == "static_softmax":
            self.layer_weights = nn.Parameter(torch.zeros(config.lm_num_hidden_states))
        elif self.mix_type == "input_gated":
            self.layer_gate = nn.Linear(
                config.lm_hidden_size, config.lm_num_hidden_states, bias=True
            )
            self.layer_gate._is_output_head = True  # ty: ignore[unresolved-attribute]  # read by optim
        elif self.mix_type != "last_layer":
            raise ValueError(
                f"Unknown lm_mix_type {self.mix_type!r}; "
                "expected 'static_softmax', 'input_gated', or 'last_layer'."
            )
        self.pair_input_norm = make_fold_norm(
            config.lm_hidden_size, norm_type=config.norm_type, eps=config.layer_norm_eps
        )
        self.pair_proj = nn.Linear(config.lm_hidden_size, config.pair_width, bias=False)
        self.single_to_pair = SingleToPair(config.pair_width, config.pair_width, config.pair_width)
        self.pair_output_norm = make_fold_norm(
            config.pair_width, norm_type=config.norm_type, eps=config.layer_norm_eps
        )
        self.row_chunk_size = config.inference_chunk_size
        self.gradient_checkpointing = False

    def mix(self, hidden_states: Tensor) -> Tensor:
        """Per-state norm, configured layer mix, then bias-free projection."""
        if self.mix_type == "last_layer":
            return self.pair_proj(self.pair_input_norm(hidden_states[:, :, -1, :]))
        normed = self.pair_input_norm(hidden_states)
        if self.mix_type == "static_softmax":
            assert self.layer_weights is not None
            weights = torch.softmax(self.layer_weights.float(), dim=0).to(normed.dtype)
            mixed = torch.einsum("k,blkd->bld", weights, normed)
        else:
            assert self.layer_gate is not None
            logits = self.layer_gate(normed[:, :, -1, :]).float()
            weights = torch.softmax(logits, dim=-1).to(normed.dtype)
            mixed = torch.einsum("blk,blkd->bld", weights, normed)
        return self.pair_proj(mixed)

    def _forward_impl(self, hidden_states: Tensor) -> Tensor:
        x = self.single_to_pair.downproject(self.mix(hidden_states))
        out_dtype = (
            torch.get_autocast_dtype("cuda")
            if hidden_states.is_cuda and torch.is_autocast_enabled("cuda")
            else x.dtype
        )

        def rows(sl: slice) -> Tensor:
            xi = x[:, sl, None, :]
            xj = x[:, None, :, :]
            pair = torch.cat([xi * xj, xi - xj], dim=-1)
            y = self.single_to_pair.output_fc2(F.gelu(self.single_to_pair.output_fc1(pair)))
            return self.pair_output_norm(y).to(out_dtype)

        return map_rows(rows, x.shape[1], self.row_chunk_size)

    def forward(self, hidden_states: Tensor) -> Tensor:
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward_impl, hidden_states, use_reentrant=False)
        return self._forward_impl(hidden_states)


def lm_state_count(lm: nn.Module) -> int:
    """Number of hidden states ``lm`` returns.

    A module that declares ``num_hidden_states`` (the ESM-C adapter) is believed; an
    ``OplmModel`` returns its executed blocks plus the embedding output.
    """
    declared = getattr(lm, "num_hidden_states", None)
    if declared is not None:
        return int(declared)
    return len(lm.backbone.layer_execution_order) + 1  # ty: ignore[unresolved-attribute, invalid-argument-type]  # nn.Module attrs are Tensor | Module


def frozen_lm_hidden_states(
    lm: nn.Module, features: FoldFeatures, *, dtype: torch.dtype | None = None
) -> Tensor:
    """Run the frozen LM on the per-chain rows and gather every state per token: ``(B, L, K, D)``.

    ``features.lm_rows`` names each token's row in the batch-wide LM stack (the collator offsets
    it per example) and ``lm_positions`` its position inside that row. ``out.hidden_states`` may
    be a sequence of ``(C, T, D)`` tensors (OPLM) or one ``(K, C, T, D)`` tensor (ESM-C). The LM
    must already be in eval mode on the features' device. When ``features.lm_input_ids`` has zero
    rows (no protein chains in the batch), returns zeros without invoking ``lm``. Padded,
    non-protein, and out-of-window protein tokens (``lm_positions == 0``) are strictly zero. Runs
    under ``torch.no_grad`` (not inference mode: the OPLM RoPE cache re-assigns buffers lazily).
    """
    if features.lm_input_ids.shape[0] == 0:
        batch, n_tok = features.token_mask.shape
        n_states = lm_state_count(lm)
        lm_cfg = getattr(lm, "config", None)
        hidden = getattr(lm_cfg, "hidden_size", None)
        if hidden is None:
            hidden = getattr(lm, "hidden_size", None)
        if hidden is None:
            raise ValueError("Cannot determine LM hidden size for zero-protein batch.")
        if dtype is not None:
            out_dtype = dtype
        else:
            first_param = next(lm.parameters(), None)
            out_dtype = first_param.dtype if first_param is not None else torch.float32
        return torch.zeros(
            (batch, n_tok, n_states, int(hidden)),
            device=features.token_mask.device,
            dtype=out_dtype,
        )
    if isinstance(lm, OplmModel):
        seq_len = int(features.lm_input_ids.shape[1])
        max_pos = int(lm.config.max_position_embeddings)
        if seq_len > max_pos:
            raise ValueError(
                f"LM input length {seq_len} (chain + BOS/EOS) exceeds OplmModel "
                f"max_position_embeddings ({max_pos}); lower fold.lm_max_chain_length to <= "
                f"{max_pos - 2} or use an LM with a longer context window"
            )
    with torch.no_grad():
        out = lm(
            input_ids=features.lm_input_ids,
            attention_mask=features.lm_attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
    # Gather per layer before stacking so full padded chain states across all layers are
    # never simultaneously materialized as one (C, T, K, D) tensor.
    per_layer = []
    for layer_state in out.hidden_states:
        s = layer_state[features.lm_rows, features.lm_positions]
        if dtype is not None:
            s = s.to(dtype)
        per_layer.append(s)
    del out
    gathered = torch.stack(per_layer, dim=2)  # (B, L, K, D)
    protein_mask = (
        features.token_mask
        & (features.mol_type == int(MolType.PROTEIN))
        & (features.lm_positions > 0)
    )
    return gathered * protein_mask[..., None, None].to(gathered.dtype)


def mask_lm_inputs(features: FoldFeatures, fraction: float, mask_id: int) -> FoldFeatures:
    """Replace a ``fraction`` of inner residue ids on every LM row with ``mask_id`` (spec §6.1).

    BOS (position 0), EOS (the last attended position) and padding are never masked. Draws from
    the global torch RNG, which the Trainer seeds and ``FoldTask`` offsets per rank.
    ``fraction <= 0`` or an empty LM row stack returns ``features`` unchanged.
    """
    if fraction <= 0 or features.lm_input_ids.numel() == 0:
        return features
    ids, attended = features.lm_input_ids, features.lm_attention_mask.bool()
    inner = attended.clone()
    inner[:, 0] = False
    last = attended.sum(dim=1) - 1
    inner[torch.arange(ids.shape[0], device=ids.device), last] = False
    draw = torch.rand(ids.shape, device=ids.device) < fraction
    masked = torch.where(inner & draw, torch.full_like(ids, mask_id), ids)
    return replace(features, lm_input_ids=masked)
