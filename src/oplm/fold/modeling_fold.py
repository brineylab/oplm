"""OplmForFolding — the HF model that owns the heads and a frozen, unregistered language model.

Composition and data flow follow Biohub's ESMFold2 ``EsmFold2Model.forward``
(esm/models/esmfold2/model.py, Apache-2.0; see THIRD_PARTY_NOTICES.md); parameter names are
the released checkpoint's (``input_embedder``, ``language_model``, ``lm_encoder``,
``folding_trunk``, ``parcae``, ``distogram_head``, ``structure_head``, ``confidence_head``).
Modifications: the LM is any ``OplmModel`` (or precomputed hidden states) held *outside* the
module tree (spec §6.6); loop count, gradient loops, initial state and the sampler RNG are
explicit; per-loop LM-pair dropout is training-only; the generic HF init respects the port's
zero/identity/−2 initialisations through module tags (spec §5.4).

Training branch (spec §6.1): ``forward(features, targets=..., train=TrainSettings(...))`` runs
the same prefix as inference (steps 1-3: in-model LM-input masking of ``lm_input_mask_fraction``
inner residues, a clamped Poisson loop count — supplied via ``num_loops`` by ``FoldTask`` from a
rank-identical step-indexed generator, or drawn from the global RNG when omitted — the recurrent
trunk with truncated gradients, the distogram head) and then, instead of sampling: (4) denoises
``diffusion_samples`` noised copies of the ground truth per example in microbatches; when
``diffusion_microbatch < diffusion_samples`` each denoiser call runs under activation
checkpointing so only one chunk is live at a time; (5) rolls the sampler out under ``no_grad``
from the shared conditioning and runs the confidence head on detached trunk outputs and the
rollout; (6) returns the weighted sum of the diffusion, smooth-lDDT, distogram and confidence
losses with per-term metrics. The branch runs whenever ``targets`` is given; train-mode
behaviour (dropout, masking, the Poisson draw) still follows ``self.training``.

Loading a fold checkpoint requires ``oplm`` to be installed (``import oplm.fold`` registers
``oplm_fold`` with the Auto classes); ``trust_remote_code`` bundling is not provided in this
milestone.
"""

from __future__ import annotations

import contextlib
import copy
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, PreTrainedModel

from oplm.fold.atoms import InputsEmbedder
from oplm.fold.attention import (
    ensure_flex_recompile_limit,
    resolve_attention_backend,
    sliding_window_block_mask,
)
from oplm.fold.confidence import ConfidenceHead, ConfidenceOutput, symmetrized_distogram
from oplm.fold.configuration_fold import FoldConfig
from oplm.fold.diffusion import (
    StructureHead,
    center_random_augmentation,
    mask_unresolved_coords,
)
from oplm.fold.esmc import parse_esmc_name
from oplm.fold.interactions import (
    interaction_contact_loss,
    interaction_site_loss,
    sample_interaction_constraints,
    validate_interaction_probs,
)
from oplm.fold.lm_shim import (
    LanguageModelShim,
    frozen_lm_hidden_states,
    lm_state_count,
    mask_lm_inputs,
)
from oplm.fold.losses import (
    LossWeights,
    bond_loss,
    clash_loss,
    diffusion_mse,
    distogram_loss,
    edm_weight,
    interface_atom_mask,
    masked_mean,
    modality_atom_weights,
    pae_loss,
    pde_loss,
    plddt_loss,
    resolve_symmetric_atoms,
    resolved_loss,
    smooth_lddt,
)
from oplm.fold.moe import moe_checkpoint
from oplm.fold.permutation import align_chain_permutations
from oplm.fold.triattn import build_triattn_kv_lengths
from oplm.fold.trunk import (
    PairStack,
    Recurrence,
    ResidualRecurrence,
    fp32_autocast_off,
    make_recurrence,
)
from oplm.model import OplmModel

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from torch import Tensor

    from oplm.fold.atoms import InputsEmbedding
    from oplm.fold.data.featurize import FoldFeatures, FoldTargets
    from oplm.fold.diffusion import DenoiserInputs

__all__ = [
    "FoldOutput",
    "FoldTrainOutput",
    "OplmFoldPreTrainedModel",
    "OplmForFolding",
    "TrainSettings",
    "draw_num_loops",
    "load_frozen_lm",
]


class OplmFoldPreTrainedModel(PreTrainedModel):
    """HF plumbing for fold models: config class, init policy, checkpointing hooks."""

    config_class = FoldConfig
    base_model_prefix = "oplm_fold"
    main_input_name = "lm_input_ids"
    supports_gradient_checkpointing = True
    _no_split_modules = ["PairOnlyBlock", "PairformerBlock", "DiffusionBlock", "AtomBlock"]

    def _init_weights(self, module: nn.Module) -> None:
        """Generic init plus the port's tagged exceptions; never touches loaded tensors."""
        if isinstance(module, nn.Linear):
            if getattr(module, "_init_zero", False):
                nn.init.zeros_(module.weight)
            elif not getattr(module, "_init_identity", False):  # identity is applied by its owner
                nn.init.trunc_normal_(module.weight, std=0.02, a=-0.04, b=0.04)
            if module.bias is not None:
                nn.init.constant_(module.bias, float(getattr(module, "_init_bias", 0.0)))
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(module.weight, std=0.02, a=-0.04, b=0.04)
        elif isinstance(module, (Recurrence, ResidualRecurrence)):
            module.reset_parameters()
        elif isinstance(module, LanguageModelShim):
            layer_weights = getattr(module, "layer_weights", None)
            if layer_weights is not None:
                nn.init.zeros_(layer_weights)
        elif isinstance(module, ConfidenceHead):
            nn.init.zeros_(module.plddt_weight)
            nn.init.zeros_(module.resolved_weight)


@dataclass
class FoldOutput:
    """What one forward pass produces (``coords``/``confidence`` have ``B · num_samples`` rows)."""

    distogram_logits: (
        Tensor | None
    )  # (B, L, L, bins) fp32, symmetric; None when return_pair_logits=False
    coords: Tensor  # (B·S, A, 3) Å, padded atoms meaningless
    confidence: ConfidenceOutput | None  # None when config.confidence_enabled is False
    s_inputs: Tensor  # (B, L, single_inputs_width)
    pair: Tensor | None  # (B, L, L, pair) fp32 final pair; None when return_pair_logits=False


@dataclass(frozen=True)
class TrainSettings:
    """Per-run training knobs the forward pass needs (the ``fold:`` block; addendum §5)."""

    diffusion_samples: int = 8
    diffusion_microbatch: int | None = None  # samples per denoiser call; None = all at once
    confidence_rollout_steps: int = 20
    weights: LossWeights = LossWeights()
    min_distillation_plddt: float = 0.7
    # Skip trunk gradients and noisy diffusion training; pair with model.set_freeze_trunk(True)
    # so frozen submodules also stay in .eval() (disabling trunk_dropout).
    freeze_trunk: bool = False
    interaction_none_prob: float = 0.5
    interaction_single_site_prob: float = 0.2
    interaction_random_site_prob: float = 0.2
    interaction_contact_prob: float = 0.1
    clash_sigma_threshold: float = 1.5
    clash_overlap_tolerance: float = 1.2

    def __post_init__(self) -> None:
        if self.diffusion_samples < 1 or self.confidence_rollout_steps < 1:
            raise ValueError("diffusion_samples and confidence_rollout_steps must be >= 1")
        if self.diffusion_microbatch is not None and self.diffusion_microbatch < 1:
            raise ValueError("diffusion_microbatch must be >= 1 or None")
        if (
            isinstance(self.min_distillation_plddt, bool)
            or not 0.0 <= self.min_distillation_plddt <= 1.0
        ):
            raise ValueError("min_distillation_plddt must be in [0, 1]")
        if not isinstance(self.freeze_trunk, bool):
            raise ValueError("freeze_trunk must be a bool")
        validate_interaction_probs(
            self.interaction_none_prob,
            self.interaction_single_site_prob,
            self.interaction_random_site_prob,
            self.interaction_contact_prob,
        )
        if (
            isinstance(self.clash_sigma_threshold, bool)
            or not math.isfinite(self.clash_sigma_threshold)
            or self.clash_sigma_threshold <= 0.0
        ):
            raise ValueError(
                f"clash_sigma_threshold must be finite and > 0, got {self.clash_sigma_threshold!r}"
            )
        if (
            isinstance(self.clash_overlap_tolerance, bool)
            or not math.isfinite(self.clash_overlap_tolerance)
            or self.clash_overlap_tolerance < 0.0
        ):
            raise ValueError(
                "clash_overlap_tolerance must be finite and >= 0, "
                f"got {self.clash_overlap_tolerance!r}"
            )


@dataclass
class FoldTrainOutput:
    """What the training branch returns: the loss to backpropagate and the Trainer's accounting."""

    loss: Tensor
    metrics: dict[str, float]
    tokens: int
    chains: int


def draw_num_loops(
    mean: float,
    min_loops: int,
    max_loops: int,
    *,
    generator: torch.Generator | None = None,
) -> int:
    """One clamped Poisson draw (spec §5.1: mean 3, clamped to 1-6)."""
    draw = int(torch.poisson(torch.tensor(float(mean)), generator=generator).item())
    return max(min_loops, min(max_loops, draw))


def load_frozen_lm(
    name_or_path: str | Path,
    *,
    revision: str | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Load a frozen encoder: ``esmc:<name>`` loads the frozen ESM-C adapter; OPLM paths and Hub
    ids load the bare encoder.

    Raises:
        ImportError: ``name_or_path`` has the ``esmc:`` prefix but the ``esm`` package is
            missing (install ``oplm[esmc]`` on Python >= 3.12).
    """
    esmc_name = parse_esmc_name(str(name_or_path))
    if esmc_name is not None:
        from oplm.fold.esmc import load_esmc

        return load_esmc(esmc_name, revision=revision, device=device, dtype=dtype)
    lm = OplmModel.from_pretrained(str(name_or_path), revision=revision)
    if dtype is not None:
        lm = lm.to(dtype)
    if device is not None:
        lm = lm.to(device)
    lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    return lm


def _constant(value: Tensor) -> Callable[[int], Tensor]:
    """``inject`` for a loop-invariant injection; the closure is the tensor's only owner."""
    return lambda _t: value


def _make_lm_inject(
    lm_encoder: PairStack,
    z_init: Tensor,
    lm_z: Tensor,
    pair_mask: Tensor,
    drop: float,
) -> Callable[[int], Tensor]:
    """Per-loop injection closure; owns ``z_init`` and ``lm_z`` so ``del inject`` frees both."""

    def inject(_t: int) -> Tensor:
        lm_t = F.dropout(lm_z, drop, training=True) if drop > 0 else lm_z
        return z_init + lm_encoder(lm_t.to(z_init.dtype), pair_mask)

    return inject


_FROZEN_TRUNK_SUBMODULES = (
    "input_embedder",
    "language_model",
    "lm_encoder",
    "folding_trunk",
    "parcae",
    "s_init_proj",
    "distogram_head",
    "structure_head",
)


class OplmForFolding(OplmFoldPreTrainedModel):
    """Frozen LM -> shim -> recurrent pair trunk -> distogram, diffusion and confidence heads."""

    language_model: LanguageModelShim | None
    lm_encoder: PairStack | None
    s_init_proj: nn.Linear | None
    confidence_head: ConfidenceHead | None
    _lm: nn.Module | None
    _lm_auto_managed: bool
    _lm_resolved_source: str | None
    _lm_resolved_revision: str | None

    def __init__(self, config: FoldConfig) -> None:
        super().__init__(config)
        self.input_embedder = InputsEmbedder(config)
        self.language_model = LanguageModelShim(config) if config.use_lm else None
        self.lm_encoder = (
            PairStack.from_config(
                config.lm_encoder_blocks, config, force_pair_only=True, force_dense_ffn=True
            )
            if config.use_lm
            else None
        )
        self.folding_trunk = PairStack.from_config(config.trunk_blocks, config)
        self.parcae = make_recurrence(config)
        self.s_init_proj = (
            nn.Linear(config.single_inputs_width, config.single_width, bias=False)
            if config.trunk_block_type == "pairformer"
            else None
        )
        self.distogram_head = nn.Linear(config.pair_width, config.distogram_bins, bias=True)
        self.distogram_head._is_output_head = True  # ty: ignore[unresolved-attribute]  # read by optim
        self.structure_head = StructureHead(config)
        self.confidence_head = ConfidenceHead(config) if config.confidence_enabled else None
        self._freeze_trunk = False
        object.__setattr__(self, "_lm", None)  # bypass nn.Module registration (spec §6.6)
        object.__setattr__(self, "_lm_auto_managed", False)
        object.__setattr__(self, "_lm_resolved_source", None)
        object.__setattr__(self, "_lm_resolved_revision", None)
        self.post_init()

    # --- frozen LM ownership -------------------------------------------------------------

    @property
    def lm(self) -> nn.Module | None:
        """The attached frozen LM, or ``None``."""
        return self._lm

    def attach_lm(
        self, lm: nn.Module, *, name_or_path: str | None = None, revision: str | None = None
    ) -> None:
        """Attach a frozen LM after checking it against the config's shape contract.

        The caller owns an explicitly attached LM's device and dtype: it is frozen and put in eval
        mode but never moved or cast across ``.to()`` / ``.cuda()`` / ``.cpu()`` calls on the head
        (``forward`` runs it where it lives). In contrast, an LM auto-resolved by
        :meth:`from_pretrained` tracks the head's device (``bf16`` on CUDA, ``fp32`` on CPU).

        Raises:
            ValueError: ``config.use_lm`` is ``False``, or ``lm.config.hidden_size`` / its
                hidden-state count disagrees with ``lm_hidden_size`` / ``lm_num_hidden_states``.
        """
        if not self.config.use_lm:
            raise ValueError("cannot attach a language model when config.use_lm is False")
        hidden = int(lm.config.hidden_size)  # ty: ignore[unresolved-attribute, invalid-argument-type]  # nn.Module attrs are Tensor | Module
        if hidden != self.config.lm_hidden_size:
            raise ValueError(
                f"lm_hidden_size mismatch: config expects {self.config.lm_hidden_size}, "
                f"LM has {hidden}"
            )
        states = lm_state_count(lm)
        if states != self.config.lm_num_hidden_states:
            raise ValueError(
                "lm_num_hidden_states mismatch: config expects "
                f"{self.config.lm_num_hidden_states}, LM produces {states}"
            )
        if isinstance(lm, OplmModel) and self.config.lm_max_chain_length is not None:
            needed = self.config.lm_max_chain_length + 2
            max_pos = int(lm.config.max_position_embeddings)
            if needed > max_pos:
                raise ValueError(
                    f"fold.lm_max_chain_length + 2 ({needed}, including BOS/EOS) exceeds "
                    f"OplmModel max_position_embeddings ({max_pos}); set "
                    f"fold.lm_max_chain_length <= {max_pos - 2}"
                )
        lm.eval()
        for p in lm.parameters():
            p.requires_grad_(False)
        object.__setattr__(self, "_lm", lm)
        object.__setattr__(self, "_lm_auto_managed", False)
        object.__setattr__(self, "_lm_resolved_source", None)
        object.__setattr__(self, "_lm_resolved_revision", None)
        if name_or_path is not None:
            self.config.lm_name_or_path = name_or_path
        if revision is not None:
            self.config.lm_revision = revision

    def _sync_auto_lm(self, target_device: torch.device) -> None:
        """Keep an auto-resolved frozen LM aligned with the head's device and target dtype."""
        if not self._lm_auto_managed or self._lm is None or target_device.type == "meta":
            return
        lm_param = next(self._lm.parameters(), None)
        if lm_param is None:
            return
        target_dtype = torch.bfloat16 if target_device.type == "cuda" else torch.float32
        if lm_param.device == target_device and lm_param.dtype == target_dtype:
            return
        source = self._lm_resolved_source
        if (
            source is not None
            and parse_esmc_name(source) is not None
            and lm_param.device.type != target_device.type
        ):
            reloaded = load_frozen_lm(
                source,
                revision=self._lm_resolved_revision,
                device=target_device,
                dtype=target_dtype,
            )
            reloaded = reloaded.to(device=target_device, dtype=target_dtype)
            reloaded.eval()
            for p in reloaded.parameters():
                p.requires_grad_(False)
            object.__setattr__(self, "_lm", reloaded)
            return
        moved = self._lm.to(device=target_device, dtype=target_dtype)
        moved.eval()
        object.__setattr__(self, "_lm", moved)

    def _apply(self, fn: Any, recurse: bool = True) -> OplmForFolding:
        super()._apply(fn, recurse=recurse)
        if self._lm_auto_managed and self._lm is not None:
            head_param = next(self.parameters(), None)
            if head_param is not None and head_param.device.type != "meta":
                self._sync_auto_lm(head_param.device)
        return self

    def set_freeze_trunk(self, enabled: bool = True) -> None:
        """Freeze every non-confidence submodule and keep it in eval mode across ``train()``."""
        if enabled and self.confidence_head is None:
            raise ValueError("freeze_trunk requires confidence_enabled=True")
        self._freeze_trunk = bool(enabled)
        for name, param in self.named_parameters():
            param.requires_grad_(not self._freeze_trunk or name.startswith("confidence_head."))
        self.train(self.training)

    def train(self, mode: bool = True) -> OplmForFolding:
        super().train(mode)
        if self._lm is not None:
            self._lm.eval()
        if self._freeze_trunk:
            for attr in _FROZEN_TRUNK_SUBMODULES:
                mod = getattr(self, attr, None)
                if mod is not None:
                    mod.eval()
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> OplmForFolding:
        """Deep-copy the head; share the frozen LM (``build_ema`` must not duplicate it)."""
        clone = self.__class__.__new__(self.__class__)
        memo[id(self)] = clone
        for name, value in self.__dict__.items():
            if name == "_lm":
                copied = value
            elif name == "_lm_auto_managed":
                copied = False
            else:
                copied = copy.deepcopy(value, memo)
            object.__setattr__(clone, name, copied)
        return clone

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path | None,
        *args: Any,
        lm: nn.Module | None = None,
        lm_name_or_path: str | Path | None = None,
        lm_revision: str | None = None,
        device: torch.device | str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Load the head, then attach ``lm`` or resolve the LM from the config (override wins).

        Pass ``device`` (mutually exclusive with ``device_map``) to place the head and load any
        auto-resolved frozen LM directly onto that device (in ``bf16`` on CUDA, selecting CUDA
        kernels at load time for ``esmc:*``). No LM is attached when ``config.use_lm`` is
        ``False``, or when neither is given and ``config.lm_name_or_path`` is unset; call
        :meth:`attach_lm` or pass ``lm_hidden_states`` to ``forward``. An auto-resolved LM tracks
        subsequent ``.to()`` / ``.cuda()`` / ``.cpu()`` device moves on the head (``bf16`` on CUDA,
        ``fp32`` on CPU); an ``lm`` passed in keeps the caller's device and dtype.
        """
        if device is not None and kwargs.get("device_map") is not None:
            raise ValueError("cannot specify both device and device_map")
        result = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        model = result[0] if isinstance(result, tuple) else result
        if not model.config.use_lm:
            if lm is not None or lm_name_or_path is not None:
                raise ValueError("cannot attach a language model when config.use_lm is False")
            if device is not None:
                model.to(device)
            return result
        if device is not None:
            model.to(device)
        source = lm_name_or_path or model.config.lm_name_or_path
        if lm is not None:
            model.attach_lm(lm)
        elif source is not None:
            revision = lm_revision or (
                model.config.lm_revision if lm_name_or_path is None else None
            )
            dtype = torch.bfloat16 if model.device.type == "cuda" else None
            model.attach_lm(
                load_frozen_lm(source, revision=revision, device=model.device, dtype=dtype)
            )
            object.__setattr__(model, "_lm_auto_managed", True)
            object.__setattr__(model, "_lm_resolved_source", str(source))
            object.__setattr__(model, "_lm_resolved_revision", revision)
        return result

    # --- forward -------------------------------------------------------------------------

    def forward(
        self,
        features: FoldFeatures,
        *,
        targets: FoldTargets | None = None,
        train: TrainSettings | None = None,
        lm_hidden_states: Tensor | None = None,
        num_loops: int | None = None,
        num_samples: int | None = None,
        num_steps: int | None = None,
        edr_passes: int | None = None,
        z0: Tensor | None = None,
        generator: torch.Generator | None = None,
        return_pair_logits: bool = True,
    ) -> FoldOutput | FoldTrainOutput:
        """Predict a structure, or with ``targets`` run the training branch.

        Args:
            features: Output of :func:`oplm.fold.featurize` or a collated batch.
            targets: Supervision aligned with ``features``; selects the training branch, which
                returns :class:`FoldTrainOutput`. ``train`` supplies its settings (defaults
                otherwise) and is ignored without ``targets``.
            train: Sample count, microbatch, rollout steps and loss weights.
            lm_hidden_states: ``(B, L, K, D)`` precomputed LM states (skips the attached LM; in
                train mode the LM-input masking still consumes the global RNG). Ignored when
                ``config.use_lm`` is ``False``.
            num_loops: Recurrence iterations; default ``config.inference_num_loops`` in eval mode
                and a clamped Poisson draw in train mode.
            num_samples: Diffusion samples (inference); default ``config.inference_num_samples``.
            num_steps: Sampler steps before the sigma cap; default ``config.inference_num_steps``.
                Ignored when ``targets`` is given (``train.confidence_rollout_steps`` applies).
            edr_passes: Early Diffusion Recycling passes for high-noise draws when
                ``config.edr_enabled`` is ``True`` (defaults to ``config.edr_eval_passes``).
            z0: Initial pair state; drawn from ``generator`` when ``None``.
            generator: RNG for the initial state and the samplers (deterministic when set);
                must live on the model's device (a CPU generator fails with CUDA tensors).

        Raises:
            RuntimeError: ``config.use_lm`` is ``True`` but no LM is attached and
                ``lm_hidden_states`` is ``None``.
        """
        cfg = self.config
        if cfg.edr_enabled and edr_passes is not None and edr_passes < 1:
            raise ValueError(f"edr_passes must be >= 1; got {edr_passes!r}")
        freeze = self._freeze_trunk or (train is not None and train.freeze_trunk)
        f = features.to(self.device)
        train_cfg = (train or TrainSettings()) if targets is not None else None
        t_dev = targets.to(self.device) if targets is not None else None
        if (
            self.training
            and not freeze
            and t_dev is not None
            and train_cfg is not None
            and cfg.interaction_constraints_enabled
            and f.interactions is None
        ):
            sample_mask = (
                t_dev.resolved
                & f.atom_mask
                & (
                    ~t_dev.is_distillation[:, None]
                    | (t_dev.plddt >= train_cfg.min_distillation_plddt)
                )
            )
            constraints = sample_interaction_constraints(
                t_dev.coords,
                sample_mask,
                f.asym_id,
                f.residue_index,
                f.mol_type,
                f.atom_to_token,
                f.token_mask,
                ref_element=f.ref_element,
                none_prob=train_cfg.interaction_none_prob,
                single_site_prob=train_cfg.interaction_single_site_prob,
                random_site_prob=train_cfg.interaction_random_site_prob,
                contact_prob=train_cfg.interaction_contact_prob,
                generator=generator,
            )
            f = replace(f, interactions=constraints)
        if cfg.use_lm:
            if self.training and not freeze:
                f = mask_lm_inputs(f, cfg.lm_input_mask_fraction, cfg.lm_mask_token_id)
            if lm_hidden_states is None:
                if self._lm is None:
                    raise RuntimeError(
                        "no language model attached: call attach_lm(), load with lm_name_or_path, "
                        "or pass lm_hidden_states"
                    )
                lm_device = next(self._lm.parameters()).device
                lm_dtype = torch.bfloat16 if lm_device.type == "cuda" else None
                lm_hidden_states = frozen_lm_hidden_states(
                    self._lm, f.to(lm_device), dtype=lm_dtype
                )
            lm_hidden_states = lm_hidden_states.to(self.device)
        else:
            lm_hidden_states = None
        if num_loops is not None:
            loops = num_loops
        elif self.training:
            loops = draw_num_loops(
                cfg.recurrence_poisson_mean, cfg.recurrence_min_loops, cfg.recurrence_max_loops
            )
        else:
            loops = cfg.inference_num_loops
        on_cuda = self.device.type == "cuda"
        if on_cuda:
            ensure_flex_recompile_limit()
        flex = on_cuda and resolve_attention_backend(f.ref_pos, cfg.attention_backend) == "flex"
        atom_block_mask = (
            sliding_window_block_mask(f.atom_mask, cfg.atom_window // 2) if flex else None
        )
        pair_mask = f.token_mask[:, :, None].float() * f.token_mask[:, None, :].float()
        triattn_kv_lengths = (
            build_triattn_kv_lengths(f.token_mask) if self.folding_trunk.is_pairformer else None
        )

        trunk_grad = torch.no_grad() if freeze else contextlib.nullcontext()
        with trunk_grad:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=on_cuda):
                emb = self.input_embedder(f, block_mask=atom_block_mask)
                assert emb.z_init is not None
                z_init = emb.z_init
                z_dtype = z_init.dtype
                emb.z_init = None
                if cfg.use_lm:
                    assert self.language_model is not None and self.lm_encoder is not None
                    assert lm_hidden_states is not None
                    lm_z: Tensor | None = self.language_model(lm_hidden_states)
                    del lm_hidden_states
                else:
                    lm_z = None
                drop = cfg.pair_dropout if (self.training and not freeze and cfg.use_lm) else 0.0
                if lm_z is None:
                    if z0 is None:
                        z0 = self.parcae.init_state(z_init, generator=generator)
                    inject = _constant(z_init)
                    del z_init
                elif drop == 0 and not torch.is_grad_enabled():
                    # Loop-invariant without dropout or gradients: encode once, free lm_z before
                    # allocating z0, and accumulate in-place into z_init.
                    assert self.lm_encoder is not None
                    lm_enc = self.lm_encoder(lm_z.to(z_dtype), pair_mask)
                    del lm_z
                    inj_pair = z_init.add_(lm_enc)
                    del lm_enc, z_init
                    if z0 is None:
                        z0 = self.parcae.init_state(inj_pair, generator=generator)
                    inject = _constant(inj_pair)
                    del inj_pair
                else:
                    assert self.lm_encoder is not None
                    if z0 is None:
                        z0 = self.parcae.init_state(z_init, generator=generator)
                    inject = _make_lm_inject(self.lm_encoder, z_init, lm_z, pair_mask, drop)
                    del z_init, lm_z

                s_init: Tensor | None = (
                    self.s_init_proj(emb.s_inputs).to(z_dtype)
                    if self.s_init_proj is not None
                    else None
                )
                z, s_trunk = self.parcae.run(
                    self.folding_trunk,
                    inject,
                    z0=z0.to(z_dtype),
                    s_init=s_init,
                    pair_mask=pair_mask,
                    token_mask=f.token_mask,
                    mol_type=f.mol_type,
                    asym_id=f.asym_id,
                    triattn_kv_lengths=triattn_kv_lengths,
                    num_loops=loops,
                    grad_loops=cfg.recurrence_grad_loops
                    if (self.training and not freeze)
                    else None,
                )
                del inject, z0, s_init  # the injection and initial states are not read again
                z = self.parcae.readout(z, pair_mask)
            if targets is not None or return_pair_logits:
                z = z.float()
                # accelerate's outer autocast would otherwise make logits bf16 (spec §5.4: fp32)
                with fp32_autocast_off(self.device):
                    distogram_logits: Tensor | None = symmetrized_distogram(self.distogram_head, z)
            else:
                distogram_logits = None
        if t_dev is not None:
            assert distogram_logits is not None and train_cfg is not None
            return self._train_branch(
                f,
                t_dev,
                train_cfg,
                emb,
                z,
                s_trunk,
                distogram_logits,
                loops,
                generator,
                edr_passes=edr_passes,
            )
        samples = cfg.inference_num_samples if num_samples is None else num_samples
        inp = self.structure_head.prepare(
            s_inputs=emb.s_inputs,
            z_trunk=z,
            relpos=emb.relpos_fn,
            atom_features=emb.atom_features,
            rope=emb.rope,
            atom_mask=f.atom_mask,
            atom_to_token=f.atom_to_token,
            token_mask=f.token_mask,
            num_samples=samples,
            s_trunk=s_trunk,
            mol_type=f.mol_type,
            ref_pos=f.ref_pos,
            ref_space_uid=f.ref_space_uid,
        )
        if edr_passes is None:
            coords = self.structure_head.sample(inp, num_steps=num_steps, generator=generator)
        else:
            coords = self.structure_head.sample(
                inp, num_steps=num_steps, edr_passes=edr_passes, generator=generator
            )
        del inp  # the conditioning pair biases are not needed by the confidence head
        if self.confidence_head is None:
            confidence: ConfidenceOutput | None = None
            pair_out: Tensor | None = z if return_pair_logits else None
            if not return_pair_logits:
                del z
        elif return_pair_logits:
            confidence = self.confidence_head(
                s_inputs=emb.s_inputs,
                z=z,
                relpos=emb.relpos_fn,
                coords=coords,
                distogram_atom_idx=f.distogram_atom_idx,
                token_mask=f.token_mask,
                atom_to_token=f.atom_to_token,
                atom_mask=f.atom_mask,
                asym_id=f.asym_id,
                return_pair_logits=True,
                ref_element=f.ref_element,
                token_bonds_src=f.token_bonds_src,
                token_bonds_dst=f.token_bonds_dst,
                token_bonds_mask=f.token_bonds_mask,
            )
            pair_out = z
        else:
            # Transfer sole ownership of z into confidence_head via a 1-element list so
            # nn.Module.__call__ holds an empty list once confidence_head pops and frees z.
            z_holder = [z]
            del z
            confidence = self.confidence_head(
                s_inputs=emb.s_inputs,
                z=z_holder,
                relpos=emb.relpos_fn,
                coords=coords,
                distogram_atom_idx=f.distogram_atom_idx,
                token_mask=f.token_mask,
                atom_to_token=f.atom_to_token,
                atom_mask=f.atom_mask,
                asym_id=f.asym_id,
                return_pair_logits=False,
                ref_element=f.ref_element,
                token_bonds_src=f.token_bonds_src,
                token_bonds_dst=f.token_bonds_dst,
                token_bonds_mask=f.token_bonds_mask,
            )
            pair_out = None
        return FoldOutput(
            distogram_logits=distogram_logits,
            coords=coords,
            confidence=confidence,
            s_inputs=emb.s_inputs,
            pair=pair_out,
        )

    def _train_branch(
        self,
        f: FoldFeatures,
        targets: FoldTargets,
        s: TrainSettings,
        emb: InputsEmbedding,
        z: Tensor,
        s_trunk: Tensor | None,
        distogram_logits: Tensor,
        loops: int,
        generator: torch.Generator | None,
        *,
        edr_passes: int | None = None,
    ) -> FoldTrainOutput:
        """Spec §6.1 steps 3-6 on the shared prefix (see the module docstring for the design).

        The pLDDT target scores each atom against the token centre atoms (``f.center_atom_idx``;
        CA for protein, C1' for nucleic acids, self for atom-tokens), while the PDE and distogram
        targets use the representative atom (``f.distogram_atom_idx``).
        """
        cfg, w = self.config, s.weights
        device = z.device
        B = z.shape[0]
        t = targets
        freeze = self._freeze_trunk or s.freeze_trunk
        run_conf = (
            cfg.confidence_enabled and w.confidence > 0.0 and self.confidence_head is not None
        )
        if freeze and not run_conf:
            raise ValueError(
                "freeze_trunk requires confidence training to be enabled "
                "(confidence_enabled=True and weights.confidence > 0)"
            )
        resolved_edr_passes = cfg.edr_eval_passes if edr_passes is None else edr_passes
        with fp32_autocast_off(device):
            resolved = t.resolved & f.atom_mask
            coord_mask = resolved & (
                ~t.is_distillation[:, None] | (t.plddt >= s.min_distillation_plddt)
            )
            atom_mol_type = f.mol_type.gather(1, f.atom_to_token)
            has_homomers = any(r is not None for r in t.homomer_refs)
            sym_groups = t.sym_groups if any(g is not None for g in t.sym_groups) else None
            supervise_resolved = ~t.is_distillation
            with torch.no_grad() if freeze else contextlib.nullcontext():
                disto = distogram_loss(
                    distogram_logits,
                    t.coords,
                    coord_mask,
                    f.token_mask,
                    f.distogram_atom_idx,
                    min_dist=cfg.distogram_min_dist,
                    max_dist=cfg.distogram_max_dist,
                )
                base = self.structure_head.prepare(
                    s_inputs=emb.s_inputs,
                    z_trunk=z,
                    relpos=emb.relpos_fn,
                    atom_features=emb.atom_features,
                    rope=emb.rope,
                    atom_mask=f.atom_mask,
                    atom_to_token=f.atom_to_token,
                    token_mask=f.token_mask,
                    num_samples=1,
                    s_trunk=s_trunk,
                    mol_type=f.mol_type,
                    ref_pos=f.ref_pos,
                    ref_space_uid=f.ref_space_uid,
                )
            if freeze:
                diffusion_term = z.new_zeros(())
                lddt_term = z.new_zeros(())
                bond_term = z.new_zeros(())
                bond_val = 0.0
                clash_term = z.new_zeros(())
                clash_val = 0.0
                site_term = z.new_zeros(())
                contact_term = z.new_zeros(())
                site_val = 0.0
                contact_val = 0.0
                sigma_mean = 0.0
            else:
                # Diffusion: S samples per example, rows b·S + j; one denoiser call per microbatch
                # of samples, checkpointed so only one chunk's activations are live at a time.
                S = s.diffusion_samples
                micro = S if s.diffusion_microbatch is None else min(s.diffusion_microbatch, S)
                x_gt = t.coords.float().repeat_interleave(S, 0)
                res_aug = coord_mask.repeat_interleave(S, 0)
                w_aug = modality_atom_weights(
                    f.mol_type,
                    f.atom_to_token,
                    coord_mask,
                    protein_weight=w.protein_mse,
                    dna_weight=w.dna_mse,
                    rna_weight=w.rna_mse,
                    ligand_weight=w.ligand_mse,
                ).repeat_interleave(S, 0)
                x_aug = mask_unresolved_coords(center_random_augmentation(x_gt, w_aug), res_aug)
                sigma = cfg.sigma_data * torch.exp(
                    cfg.train_noise_log_mean
                    + cfg.train_noise_log_std * torch.randn(B * S, device=device)
                )
                x_noisy = x_aug + sigma[:, None, None] * torch.randn_like(x_aug)
                if cfg.edr_enabled:
                    order = torch.argsort(sigma.view(B, S), dim=1)
                    sorted_flat = (torch.arange(B, device=device)[:, None] * S + order).reshape(-1)
                    sigma = sigma[sorted_flat]
                    x_aug = x_aug[sorted_flat]
                    x_noisy = x_noisy[sorted_flat]
                x_den = torch.zeros_like(x_noisy)
                use_ckpt = self.training and torch.is_grad_enabled() and micro < S
                for start in range(0, S, micro):
                    m = min(micro, S - start)
                    inp = self.structure_head.expand(base, m)
                    index = (
                        torch.arange(B, device=device)[:, None] * S
                        + torch.arange(start, start + m, device=device)[None]
                    ).reshape(-1)
                    if cfg.edr_enabled:
                        sigma_chunk = sigma[index]
                        chunk_passes = (
                            1
                            if bool((sigma_chunk < cfg.edr_sigma_threshold).all())
                            else resolved_edr_passes
                        )

                        def run(
                            x: Tensor,
                            tt: Tensor,
                            inp: DenoiserInputs = inp,
                            passes: int = chunk_passes,
                        ) -> Tensor:
                            return self.structure_head.denoise(x, tt, inp, edr_passes=passes)
                    else:

                        def run(x: Tensor, tt: Tensor, inp: DenoiserInputs = inp) -> Tensor:
                            return self.structure_head.denoise(x, tt, inp)

                    pred = (
                        moe_checkpoint(
                            run,
                            x_noisy[index],
                            sigma[index],
                            has_moe=cfg.diffusion_ffn_type == "moe",
                        )
                        if use_ckpt
                        else run(x_noisy[index], sigma[index])
                    )
                    x_den = x_den.index_put((index,), pred)
                if has_homomers:
                    t_perm_coords, t_perm_res, t_perm_plddt = align_chain_permutations(
                        x_den,
                        t.coords,
                        resolved,
                        t.plddt,
                        t.homomer_refs,
                        is_distillation=t.is_distillation,
                        min_distillation_plddt=s.min_distillation_plddt,
                    )
                    res_s = (
                        t_perm_res
                        & f.atom_mask.repeat_interleave(S, 0)
                        & (
                            ~t.is_distillation.repeat_interleave(S, 0)[:, None]
                            | (t_perm_plddt >= s.min_distillation_plddt)
                        )
                    )
                    t_target = t_perm_coords
                else:
                    t_target = x_aug
                    res_s = res_aug
                w_s = modality_atom_weights(
                    f.mol_type,
                    f.atom_to_token,
                    res_s,
                    protein_weight=w.protein_mse,
                    dna_weight=w.dna_mse,
                    rna_weight=w.rna_mse,
                    ligand_weight=w.ligand_mse,
                )
                sym_groups_s = (
                    None if sym_groups is None else [g for g in sym_groups for _ in range(S)]
                )
                x_gt_sym = resolve_symmetric_atoms(
                    x_den,
                    t_target,
                    res_s,
                    f.res_type,
                    f.token_mask,
                    f.atom_to_token,
                    f.atom_mask,
                    sym_groups=sym_groups_s,
                )
                if_mask = (
                    interface_atom_mask(x_gt_sym, f.asym_id, f.atom_to_token, res_s)
                    if w.interface_mse > 0.0
                    else None
                )
                mse = diffusion_mse(
                    x_den,
                    x_gt_sym,
                    w_s,
                    interface_mask=if_mask,
                    interface_weight=w.interface_mse,
                )
                lddt = smooth_lddt(x_den, x_gt_sym, res_s, atom_mol_type=atom_mol_type)
                if w.bond > 0.0:
                    bond_term = bond_loss(
                        x_den,
                        x_gt_sym,
                        res_s,
                        t.atom_bonds_src,
                        t.atom_bonds_dst,
                        t.atom_bonds_mask,
                    ).mean()
                    bond_val = bond_term.item()
                else:
                    bond_term = z.new_zeros(())
                    bond_val = 0.0
                if w.clash > 0.0:
                    low_sigma = sigma <= s.clash_sigma_threshold
                    # Use coord_mask: mask_unresolved_coords collapses ~coord_mask to centroid.
                    clash_per_sample = clash_loss(
                        x_den,
                        f.asym_id,
                        f.atom_to_token,
                        coord_mask,
                        f.ref_element,
                        token_bonds_src=f.token_bonds_src,
                        token_bonds_dst=f.token_bonds_dst,
                        token_bonds_mask=f.token_bonds_mask,
                        atom_bonds_src=t.atom_bonds_src,
                        atom_bonds_dst=t.atom_bonds_dst,
                        atom_bonds_mask=t.atom_bonds_mask,
                        overlap_tolerance=s.clash_overlap_tolerance,
                        sample_mask=low_sigma,
                    )
                    clash_term = (clash_per_sample * low_sigma.float()).mean()
                    clash_val = clash_term.item()
                else:
                    clash_term = z.new_zeros(())
                    clash_val = 0.0
                if (
                    cfg.interaction_constraints_enabled
                    or w.interaction_site > 0.0
                    or w.interaction_contact > 0.0
                ):
                    site_term = interaction_site_loss(
                        x_den,
                        coord_mask,
                        f.atom_to_token,
                        f.asym_id,
                        f.interactions,
                        ref_element=f.ref_element,
                    ).mean()
                    contact_term = interaction_contact_loss(
                        x_den,
                        coord_mask,
                        f.atom_to_token,
                        f.interactions,
                        ref_element=f.ref_element,
                    ).mean()
                    site_val = site_term.item()
                    contact_val = contact_term.item()
                else:
                    site_term = z.new_zeros(())
                    contact_term = z.new_zeros(())
                    site_val = 0.0
                    contact_val = 0.0
                diffusion_term = (edm_weight(sigma, cfg.sigma_data) * mse).mean()
                lddt_term = lddt.mean()
                sigma_mean = sigma.mean().item()
            if run_conf:
                assert self.confidence_head is not None
                # Confidence: a no-grad rollout using eval EDR passes (not the training draw),
                # then the head on detached trunk outputs.
                with torch.no_grad():
                    rollout = self.structure_head.sample(
                        base, num_steps=s.confidence_rollout_steps, generator=generator
                    )
                conf = self.confidence_head(
                    s_inputs=emb.s_inputs.detach(),
                    z=z.detach(),
                    relpos=lambda sl: emb.relpos_fn(sl).detach(),
                    coords=rollout,
                    distogram_atom_idx=f.distogram_atom_idx,
                    token_mask=f.token_mask,
                    atom_to_token=f.atom_to_token,
                    atom_mask=f.atom_mask,
                    asym_id=f.asym_id,
                    ref_element=f.ref_element,
                    token_bonds_src=f.token_bonds_src,
                    token_bonds_dst=f.token_bonds_dst,
                    token_bonds_mask=f.token_bonds_mask,
                    atom_bonds_src=t.atom_bonds_src,
                    atom_bonds_dst=t.atom_bonds_dst,
                    atom_bonds_mask=t.atom_bonds_mask,
                )
                k_rollout = rollout.shape[0] // B
                if has_homomers:
                    t_r_coords, t_r_res, t_r_plddt = align_chain_permutations(
                        rollout,
                        t.coords,
                        resolved,
                        t.plddt,
                        t.homomer_refs,
                        is_distillation=t.is_distillation,
                        min_distillation_plddt=s.min_distillation_plddt,
                    )
                    t_r_res_valid = t_r_res & f.atom_mask.repeat_interleave(k_rollout, 0)
                    r_coord_mask = t_r_res_valid & (
                        ~t.is_distillation.repeat_interleave(k_rollout, 0)[:, None]
                        | (t_r_plddt >= s.min_distillation_plddt)
                    )
                else:
                    t_r_coords = t.coords
                    t_r_res_valid = resolved
                    r_coord_mask = coord_mask
                sym_groups_r = (
                    None
                    if sym_groups is None
                    else [g for g in sym_groups for _ in range(k_rollout)]
                )
                t_rollout_sym = resolve_symmetric_atoms(
                    rollout,
                    t_r_coords,
                    r_coord_mask,
                    f.res_type,
                    f.token_mask,
                    f.atom_to_token,
                    f.atom_mask,
                    sym_groups=sym_groups_r,
                )
                plddt = plddt_loss(
                    conf.plddt_logits,
                    rollout,
                    t_rollout_sym,
                    r_coord_mask,
                    f.atom_mask,
                    f.token_mask,
                    f.center_atom_idx,
                    atom_mol_type=atom_mol_type,
                )
                assert conf.pde_logits is not None and conf.pae_logits is not None
                pde = pde_loss(
                    conf.pde_logits,
                    rollout,
                    t_rollout_sym,
                    r_coord_mask,
                    f.token_mask,
                    f.distogram_atom_idx,
                    max_dist=cfg.pae_max_dist,
                )
                pae = pae_loss(
                    conf.pae_logits,
                    rollout,
                    t_rollout_sym,
                    r_coord_mask,
                    f.token_mask,
                    t.frame_atom_idx,
                    max_dist=cfg.pae_max_dist,
                    frame_valid=t.frame_valid,
                    center_atom_idx=f.center_atom_idx,
                )
                res = resolved_loss(conf.resolved_logits, t_r_res_valid, f.atom_mask)
                res_term = masked_mean(
                    res, supervise_resolved.repeat_interleave(res.shape[0] // B, 0), (0,)
                )
                confidence = plddt.mean() + pde.mean() + res_term + w.pae * pae.mean()
                conf_val = confidence.item()
                plddt_val = plddt.mean().item()
                pde_val = pde.mean().item()
                pae_val = pae.mean().item()
                res_val = res_term.item()
            else:
                confidence = z.new_zeros(())
                conf_val = 0.0
                plddt_val = 0.0
                pde_val = 0.0
                pae_val = 0.0
                res_val = 0.0
            if freeze:
                loss = w.confidence * confidence
            else:
                loss = (
                    w.diffusion_mse * diffusion_term
                    + w.smooth_lddt * lddt_term
                    + w.distogram * disto.mean()
                    + w.bond * bond_term
                    + w.clash * clash_term
                    + w.interaction_site * site_term
                    + w.interaction_contact * contact_term
                    + (w.confidence * confidence if run_conf else 0.0)
                )
        metrics = {
            "diffusion_mse": diffusion_term.item(),
            "smooth_lddt": lddt_term.item(),
            "distogram": disto.mean().item(),
            "confidence": conf_val,
            "plddt": plddt_val,
            "pde": pde_val,
            "pae": pae_val,
            "resolved": res_val,
            "bond": bond_val,
            "clash": clash_val,
            "interaction_site": site_val,
            "interaction_contact": contact_val,
            "loops": float(loops),
            "sigma_mean": sigma_mean,
        }
        # chains == B counts complexes/examples in StepResult.samples (existing field name).
        return FoldTrainOutput(loss=loss, metrics=metrics, tokens=int(f.token_mask.sum()), chains=B)


AutoConfig.register("oplm_fold", FoldConfig, exist_ok=True)
AutoModel.register(FoldConfig, OplmForFolding, exist_ok=True)
