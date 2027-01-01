"""Structured configuration system for OPLM.

Uses OmegaConf for YAML serialization, CLI overrides, and type-safe merging.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf

AVAILABLE_PRESETS = ("50M", "170M", "400M", "600M", "800M", "1B", "3B", "6B", "12B")


_VALID_SCHEDULERS = (
    "warmup_linear",
    "warmup_cosine",
    "wsd_linear",
    "wsd_cosine",
    "wsd_sqrt",
    "wsd_power",
)
_VALID_OPTIMIZERS = ("adamw", "muon")
_VALID_MIXED_PRECISION = ("bf16", "fp16", "no")
_VALID_PARALLELISM = ("ddp", "hsdp")
_VALID_COMPILE_MODES = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)
_VALID_MUON_ADJUST_LR_FNS = ("match_rms_adamw", "original")

# Effective default for ``train.eval_every`` when left null. The field itself
# defaults to None (not this mapping) so an override replaces it cleanly:
# OmegaConf deep-merges dicts, so a non-null ``{steps: N}`` default would linger
# and collide with a ``{tokens: M}`` override (two units → parse error). The
# Evaluator coalesces None → this constant. See parse_schedule_block.
DEFAULT_EVAL_CADENCE = {"steps": 10_000}


@dataclass
class TrainConfig:
    """Training configuration."""

    # Duration
    max_steps: int = 50_000
    max_epochs: int | None = None

    # Batch
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    # Token mode (set both, or neither): global token capacity per optimizer step, and each
    # process's micro-batch capacity (rows x model.max_position_embeddings). Micro-batches are
    # then fixed (rows, width) packed batches and gradient_accumulation_steps is derived at
    # startup from the world size. train.batch_size still sizes eval batches.
    tokens_per_step: int | None = None
    batch_tokens: int | None = None
    # Optional token-indexed batch-size ramp (token mode only): list of
    # {tokens: <cumulative_tokens>, tokens_per_step: <new_global_tokens>} entries
    # with strictly increasing `tokens > 0`. Each milestone takes effect on the
    # optimizer step immediately after `tokens_seen >= tokens` by updating
    # gradient_accumulation_steps. None (or empty) keeps `tokens_per_step` fixed.
    batch_schedule: Any = None

    # Optimizer.
    # NOTE: these are conservative *library* fallbacks for bare TrainConfig() /
    # direct construction. OPLM's production training default (what `oplm train`
    # loads) is μP + Muon — see configs/train/base.yaml and docs/mup-lr.md, "Recipe".
    optimizer: str = "adamw"
    lr: float = 1e-4
    min_lr: float = 0.0
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    adam_eps: float = 1e-8
    muon_adjust_lr_fn: str = "match_rms_adamw"
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    # Per-Head Muon (Kimi K3, arXiv:2607.24653 §2.5): orthogonalize attention Q/K/V
    # projections independently per head instead of as one (hidden, hidden) matrix.
    # DDP only (incompatible with train.parallelism="hsdp").
    muon_per_head: bool = False
    mup_depth_lr_exponent: float = 0.0
    mup_depth_reference_layers: int = 24
    # Multiplier on the AdamW-side LR only (embeddings, head, norms, biases, gates,
    # Canon kernels under Muon; every group under optimizer=adamw). Muon groups are
    # untouched. 1.0 keeps today's behavior, where the AdamW groups inherit `lr`.
    adamw_lr_mult: float = 1.0
    # Decoupled weight decay on the AdamW-side params that `weight_decay` skips (0 keeps them
    # undecayed). `embedding_weight_decay` pulls the token embedding toward 0;
    # `weight_decay_to_init` pulls norm gains toward 1, residual gates toward
    # model.residual_gate_init and biases toward 0. Value-residual lambdas and L2 QK scales are
    # never decayed. Each step moves a param lr * wd of the way to its target (lr: its group's).
    embedding_weight_decay: float = 0.0
    weight_decay_to_init: float = 0.0
    max_grad_norm: float = 1.0

    # Scheduler
    scheduler: str = "warmup_linear"
    warmup_steps: int = 5_000
    stable_steps: int = 0
    # Power-law WSD pre-decay parameters (scheduler="wsd_power", Shen et al. 2024):
    # after linear warmup, LR decays as (1 + elapsed / scale)**(-wsd_power_alpha)
    # during `stable_steps`, then decays linearly to min_lr over the remaining steps.
    # When wsd_power_tokens is set, elapsed and scale are measured in cumulative tokens
    # (batch-size invariant); when None, they fall back to steps / max(1, warmup_steps).
    wsd_power_alpha: float = 0.5
    wsd_power_tokens: int | None = None

    # Logging
    log_every: int = 10
    # Default eval cadence for datasets that omit `every`. Same grammar as a
    # data.eval.<name>.every block: exactly one of {steps, tokens}. Defaults to
    # None so a CLI/config override replaces it cleanly (OmegaConf deep-merges
    # dicts); the Evaluator coalesces None → DEFAULT_EVAL_CADENCE and parses it
    # into a ScheduleSpec via oplm.config.parse_schedule_block.
    eval_every: Any = None
    wandb_project: str = "oplm"
    wandb_run_name: str | None = None
    wandb_enabled: bool = True

    # Checkpointing
    save_every: int = 10_000
    save_total_limit: int = 3
    # Always write a checkpoint when training completes, even if the final step
    # is not a multiple of save_every. The save is skipped only when the final
    # step already triggered a periodic save (avoids a redundant re-write).
    save_final: bool = True
    # Local HF weights for a fresh stage; a resolved resume takes precedence.
    init_from: str | None = None
    resume_from: str | None = None
    # Branch a new run off a checkpoint: restores model + optimizer state, step
    # counters, and the data position exactly like resume_from, but takes the LR,
    # weight decay, and schedule from THIS config instead of the checkpoint's (the
    # WSD decay branch / LR-experiment workflow). Must point at a checkpoint dir
    # (not its hf/ export) and use a fresh output_dir; a resolved resume_from /
    # auto_resume checkpoint in output_dir takes precedence, so a requeued branch
    # continues as a normal resume of itself.
    branch_from: str | None = None
    # Time-based checkpoint cadence: also save every N wall-clock minutes, in
    # addition to (not instead of) the step-based save_every cadence. None
    # disables it (checkpoints only happen on the save_every step cadence).
    save_every_minutes: int | None = None
    # Retain (never rotate away) every checkpoint whose step is a multiple of
    # this value, in addition to the rolling save_total_limit window. None
    # disables this exemption (all checkpoints are subject to rotation).
    keep_every_n_steps: int | None = None
    # Retain (never rotate away) a checkpoint at least this many wall-clock
    # hours after the previous permanent checkpoint. None disables this
    # exemption. Enforced by the trainer via checkpoint.mark_permanent.
    keep_every_n_hours: float | None = None
    # Automatically resume from the latest committed checkpoint under
    # output_dir at trainer start, without an explicit --resume_from.
    auto_resume: bool = False
    # When resuming, also restore the data-loader position (sampler/shard
    # offsets) so training resumes from the same data point rather than
    # restarting the data stream from the beginning of the current epoch.
    resume_data_position: bool = True
    # Timeout (minutes) for the process-group / distributed backend, passed to
    # Accelerator's InitProcessGroupKwargs. Longer timeouts tolerate slow
    # checkpoint writes or requeue delays without triggering a collective abort.
    dist_timeout_minutes: int = 15
    # Optional remote URI (e.g. s3://bucket/prefix) that committed checkpoints
    # are additionally synced to, for durability beyond local/shared storage.
    # None disables remote sync.
    remote_checkpoint_uri: str | None = None

    # Exponential moving average of the trainable weights (fold stages set 0.999).
    # None = off (MLM runs unchanged). Updated once per successful optimizer step;
    # every checkpoint then also writes ema.pt + hf_ema/ (docs/training.md, "Fault tolerance").
    ema_decay: float | None = None

    # Parallelism strategy.
    #   "ddp"  — one full model replica per rank, gradients all-reduced (default;
    #            what every run did before Phase 5).
    #   "hsdp" — FSDP2 (`fully_shard`) over a 2-D device mesh: shard within a node,
    #            replicate across nodes. Required before ~24B; needs world size > 1.
    # Checkpoints are parallelism-agnostic (DCP `get_state_dict`), so the same
    # checkpoint resumes under either setting -- see docs/training.md, "Fault tolerance".
    parallelism: str = "ddp"
    # Optional DistributedDataParallel gradient bucket cap in MB (PyTorch default: 25 MB).
    # Larger buckets (e.g. 256) avoid NCCL small-message latency cliffs and reduce
    # DDPOptimizer compiled subgraph count on large multi-node DDP runs. Ignored under hsdp.
    ddp_bucket_cap_mb: int | None = None

    # Infrastructure
    seed: int = 42
    output_dir: str = "outputs"
    # Provenance field populated by ``load_config()`` when a YAML file is used.
    config_path: str | None = None
    mixed_precision: str = "bf16"
    # torch.compile
    # Compiles the model with torch.compile before DDP wrapping. Requires an
    # initial compilation step on the first forward pass (may take several minutes
    # for large models). Disabled by default.
    # compile_dynamic controls the ``dynamic`` argument to torch.compile:
    #   True  — single dynamic graph (variable shapes without recompilation; default).
    #   False — static graph per shape (best with pad_to_multiple_of to limit shapes).
    #   None  — Dynamo auto-selects (single-element tensors → static, others → dynamic).
    compile: bool = False
    # Compilation mode passed to torch.compile(mode=...).
    # "default"                     — balanced; safe for all hardware.
    # "reduce-overhead"             — uses CUDA graphs to reduce kernel-launch overhead;
    #                                 best for small batch sizes.
    # "max-autotune"                — autotunes matmuls/Triton kernels + CUDA graphs;
    #                                 incompatible with gradient accumulation.
    # "max-autotune-no-cudagraphs"  — full Inductor/Triton/GEMM autotuning without CUDA
    #                                 graphs; safe with gradient accumulation, varlen,
    #                                 and multi-GPU DDP (best peak throughput on Blackwell).
    compile_mode: str = "default"
    # dynamic flag for torch.compile: True (one dynamic graph), False (static per
    # shape — pair with pad_to_multiple_of to bound the shape space), None (auto).
    compile_dynamic: bool | None = True

    # Throughput / MFU logging
    # Steps to exclude from steady-state throughput (compile/warmup transient).
    throughput_warmup_steps: int = 50
    # Device peak TFLOPs for MFU calculation. None → log achieved TFLOPs only.
    peak_tflops: float | None = None

    # Training-stability diagnostics (see docs/mup-lr.md, "Stability diagnostics").
    # When True, the Trainer attaches a StabilityDiagnosticsCallback. It logs the
    # pre-clip global grad norm every training log (free, no hooks), and every
    # `stability_probe_every` logs runs one eager diagnostic forward on the
    # unwrapped model recording per-depth residual-stream RMS, output-logit RMS,
    # and attention entropy under `diag/*`. Off by default; enable it for the deep
    # stability probe and control runs.
    stability_diagnostics: bool = False
    # Cadence (in training-log emissions) of the diagnostic probe forward. The
    # probe runs eagerly on the *unwrapped* model, off the compiled training step,
    # so `torch.compile` stays on (there are no forward hooks). 0 logs only the
    # grad norm. Consulted only when stability_diagnostics is True.
    stability_probe_every: int = 25
    # Weight-norm diagnostics cadence (optimizer steps): every N steps log per-group
    # weight RMS and update-RMS / weight-RMS under diag/* (see
    # oplm.training.diagnostics). 0 disables. Should be a multiple of log_every.
    # DDP only (main process reads replicated weights; no collectives).
    weight_diag_every: int = 0
    # Opt-in profiling (oplm.training.profiling): with profile_start set, time all-reduces
    # at train start, CUDA-sync-time each phase of steps [profile_start, +profile_steps),
    # then torch.profiler-trace the next profile_steps steps; results go to
    # <output_dir>/profile/. None disables.
    profile_start: int | None = None
    profile_steps: int = 20
    # Opt-in rank-synchronized Python cyclic GC cadence (optimizer steps): disables
    # automatic GC in the training process and runs gc.collect(1) every N steps plus
    # full gc.collect(2) at eval/checkpoint boundaries and every 10*N steps. None = off
    # (bare TrainConfig() fallback; configs/train/base.yaml sets 500).
    gc_collect_every: int | None = None

    def __post_init__(self) -> None:
        """Validate training configuration."""
        if self.optimizer not in _VALID_OPTIMIZERS:
            raise ValueError(
                f"optimizer must be one of {_VALID_OPTIMIZERS}, got {self.optimizer!r}"
            )
        if self.muon_adjust_lr_fn not in _VALID_MUON_ADJUST_LR_FNS:
            raise ValueError(
                f"muon_adjust_lr_fn must be one of {_VALID_MUON_ADJUST_LR_FNS}, "
                f"got {self.muon_adjust_lr_fn!r}"
            )
        if self.scheduler not in _VALID_SCHEDULERS:
            raise ValueError(
                f"scheduler must be one of {_VALID_SCHEDULERS}, got {self.scheduler!r}"
            )
        if self.mixed_precision not in _VALID_MIXED_PRECISION:
            raise ValueError(
                f"mixed_precision must be one of {_VALID_MIXED_PRECISION}, "
                f"got {self.mixed_precision!r}"
            )
        if self.compile_mode not in _VALID_COMPILE_MODES:
            raise ValueError(
                f"compile_mode must be one of {_VALID_COMPILE_MODES}, got {self.compile_mode!r}"
            )
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.min_lr < 0:
            raise ValueError(f"min_lr must be >= 0, got {self.min_lr}")
        if self.min_lr > self.lr:
            raise ValueError(f"min_lr ({self.min_lr}) must be <= lr ({self.lr})")
        if self.muon_momentum < 0:
            raise ValueError(f"muon_momentum must be >= 0, got {self.muon_momentum}")
        if self.muon_ns_steps < 1:
            raise ValueError(f"muon_ns_steps must be >= 1, got {self.muon_ns_steps}")
        if self.stable_steps < 0:
            raise ValueError(f"stable_steps must be >= 0, got {self.stable_steps}")
        if not math.isfinite(self.wsd_power_alpha) or self.wsd_power_alpha <= 0:
            raise ValueError(f"wsd_power_alpha must be finite and > 0, got {self.wsd_power_alpha}")
        if self.wsd_power_tokens is not None and (
            isinstance(self.wsd_power_tokens, bool)
            or not isinstance(self.wsd_power_tokens, int)
            or self.wsd_power_tokens <= 0
        ):
            raise ValueError(
                f"wsd_power_tokens must be an int > 0 when set, got {self.wsd_power_tokens!r}"
            )
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}"
            )
        if (self.tokens_per_step is None) != (self.batch_tokens is None):
            raise ValueError(
                "train.tokens_per_step and train.batch_tokens must be set together (token mode) "
                f"or both left unset; got tokens_per_step={self.tokens_per_step}, "
                f"batch_tokens={self.batch_tokens}"
            )
        if self.tokens_per_step is not None and self.batch_tokens is not None:
            if self.tokens_per_step < 1 or self.batch_tokens < 1:
                raise ValueError(
                    "train.tokens_per_step and train.batch_tokens must be >= 1, got "
                    f"{self.tokens_per_step} and {self.batch_tokens}"
                )
            if self.tokens_per_step % self.batch_tokens:
                raise ValueError(
                    f"train.tokens_per_step ({self.tokens_per_step}) must be a multiple of "
                    f"train.batch_tokens ({self.batch_tokens})"
                )
            if self.max_epochs is not None:
                raise ValueError(
                    "token mode (train.batch_tokens) needs train.max_steps: sequences per step "
                    "vary, so train.max_epochs cannot be converted to steps"
                )
        milestones = parse_batch_schedule(self.batch_schedule, batch_tokens=self.batch_tokens)
        self.batch_schedule = (
            [{"tokens": m.tokens, "tokens_per_step": m.tokens_per_step} for m in milestones]
            if milestones
            else None
        )
        if self.throughput_warmup_steps < 0:
            raise ValueError(
                f"throughput_warmup_steps must be >= 0, got {self.throughput_warmup_steps}"
            )
        if self.peak_tflops is not None and self.peak_tflops <= 0:
            raise ValueError(f"peak_tflops must be > 0, got {self.peak_tflops}")
        if not math.isfinite(self.mup_depth_lr_exponent) or self.mup_depth_lr_exponent < 0:
            raise ValueError(
                f"mup_depth_lr_exponent must be finite and >= 0, got {self.mup_depth_lr_exponent}"
            )
        if self.mup_depth_reference_layers < 1:
            raise ValueError(
                f"mup_depth_reference_layers must be >= 1, got {self.mup_depth_reference_layers}"
            )
        if self.stability_probe_every < 0:
            raise ValueError(
                f"stability_probe_every must be >= 0, got {self.stability_probe_every}"
            )
        if self.weight_diag_every < 0:
            raise ValueError(f"weight_diag_every must be >= 0, got {self.weight_diag_every}")
        if self.profile_start is not None and self.profile_start < 1:
            raise ValueError(f"profile_start must be >= 1, got {self.profile_start}")
        if self.profile_steps < 1:
            raise ValueError(f"profile_steps must be >= 1, got {self.profile_steps}")
        if self.gc_collect_every is not None and (
            isinstance(self.gc_collect_every, bool)
            or not isinstance(self.gc_collect_every, int)
            or self.gc_collect_every <= 0
        ):
            raise ValueError(
                f"gc_collect_every must be an int > 0 when set, got {self.gc_collect_every!r}"
            )
        if self.ddp_bucket_cap_mb is not None and (
            isinstance(self.ddp_bucket_cap_mb, bool)
            or not isinstance(self.ddp_bucket_cap_mb, int)
            or self.ddp_bucket_cap_mb <= 0
        ):
            raise ValueError(
                f"ddp_bucket_cap_mb must be an int > 0 when set, got {self.ddp_bucket_cap_mb!r}"
            )
        if not math.isfinite(self.adamw_lr_mult) or self.adamw_lr_mult <= 0:
            raise ValueError(f"adamw_lr_mult must be finite and > 0, got {self.adamw_lr_mult}")
        for name in ("embedding_weight_decay", "weight_decay_to_init"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0, got {value}")
        if self.branch_from is not None and (
            self.resume_from is not None or self.init_from is not None
        ):
            raise ValueError("branch_from is mutually exclusive with resume_from and init_from")
        if self.save_every_minutes is not None and self.save_every_minutes <= 0:
            raise ValueError(
                f"save_every_minutes must be > 0 when set, got {self.save_every_minutes}"
            )
        if self.keep_every_n_steps is not None and self.keep_every_n_steps <= 0:
            raise ValueError(
                f"keep_every_n_steps must be > 0 when set, got {self.keep_every_n_steps}"
            )
        if self.keep_every_n_hours is not None and self.keep_every_n_hours <= 0:
            raise ValueError(
                f"keep_every_n_hours must be > 0 when set, got {self.keep_every_n_hours}"
            )
        if self.ema_decay is not None and not (0.0 < self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0, 1) when set, got {self.ema_decay}")
        if self.dist_timeout_minutes <= 0:
            raise ValueError(f"dist_timeout_minutes must be > 0, got {self.dist_timeout_minutes}")
        if self.parallelism not in _VALID_PARALLELISM:
            raise ValueError(
                f"parallelism must be one of {_VALID_PARALLELISM}, got {self.parallelism!r}"
            )
        if self.muon_per_head and self.optimizer == "muon" and self.parallelism == "hsdp":
            raise ValueError(
                "train.muon_per_head=true is not supported with train.parallelism='hsdp' "
                "(HSDP uses torch.optim.Muon directly)"
            )
        if self.parallelism == "hsdp" and self.mixed_precision == "fp16":
            # Under FSDP2 every gradient is a sharded DTensor, and torch.amp.GradScaler's
            # unscale_/inf-check runs per rank over local shards without a cross-rank
            # reduction -- ranks can then disagree about whether to skip a step, which
            # desynchronizes the run (a hang or silently divergent replicas, not a clean
            # failure). bf16, the default, needs no scaler; fully_shard's own
            # MixedPrecisionPolicy handles the param/reduce dtypes.
            raise ValueError(
                "parallelism='hsdp' does not support mixed_precision='fp16': the fp16 "
                "GradScaler's inf-check is not shard-aware and would let ranks diverge. "
                "Use mixed_precision='bf16' (default) or 'no'."
            )
        if self.parallelism == "hsdp" and self.ema_decay is not None:
            # The EMA copy and its ema.pt sidecar are built from full replicated (DDP)
            # parameters on every rank; under FSDP2 they are DTensor shards.
            raise ValueError(
                "parallelism='hsdp' is incompatible with ema_decay: the EMA tracker and its "
                "ema.pt sidecar are built from replicated (DDP) parameters, not FSDP2 shards."
            )
        if self.parallelism == "hsdp" and self.weight_diag_every:
            # The weight diagnostics read full parameters on the main process only; under
            # FSDP2 they are DTensor shards and any full-tensor reduction is a collective.
            raise ValueError(
                "parallelism='hsdp' is incompatible with weight_diag_every > 0: the weight "
                "diagnostics run on the main process over replicated (DDP) parameters."
            )
        if self.parallelism == "hsdp" and self.stability_diagnostics and self.stability_probe_every:
            # StabilityDiagnosticsCallback's probe forward is deliberately main-process
            # only, on the documented assumption that "the extra forward has no
            # collectives" -- true under DDP, false under FSDP2, where every forward
            # all-gathers sharded parameters. Running it on rank 0 alone would hang every
            # other rank until dist_timeout_minutes, then crash-loop through the requeue.
            # Refuse up front instead (grad-norm-only diagnostics stay available via
            # stability_probe_every=0).
            raise ValueError(
                "parallelism='hsdp' is incompatible with stability_diagnostics=true and "
                "stability_probe_every > 0: the diagnostic probe runs a main-process-only "
                "forward, which under FSDP2 issues an all-gather that would hang every "
                "other rank. Set train.stability_probe_every=0 to keep the (collective-free) "
                "grad-norm diagnostic, or run the probe under train.parallelism='ddp'."
            )


@dataclass
class TrainDatasetEntry:
    """Parsed configuration for a single training dataset.

    Populated by :func:`oplm.data.config.parse_train_configs`, not directly from YAML.
    """

    name: str
    path: str
    fraction: float
    # False | True ("uniform") | "uniform" | "subcluster" | "subcluster_rep"
    sample_members: bool | str = False


_VALID_SCHEDULE_UNITS = ("steps", "tokens")  # "epochs" deferred (docs/evaluation.md)
_SCHEDULE_KEYS = frozenset({*_VALID_SCHEDULE_UNITS, "at_start", "at_end"})


@dataclass(frozen=True)
class ScheduleSpec:
    """Parsed, behavior-free eval cadence built from an ``every: {unit: N}`` block.

    Carries no behavior so it can live in ``oplm.config`` without importing
    ``oplm.eval``. The eval harness turns it into a concrete ``Schedule`` via
    ``oplm.eval.schedule.build_schedule``.
    """

    unit: str  # one of _VALID_SCHEDULE_UNITS
    n: int  # positive
    at_start: bool = False
    at_end: bool = True


def parse_schedule_block(raw: Any, label: str) -> ScheduleSpec:
    """Parse an ``every: {unit: N, at_start?, at_end?}`` mapping into a ScheduleSpec.

    Args:
        raw: The cadence mapping (a dataset's ``every`` or ``train.eval_every``).
        label: Human-readable source used in error messages.

    Raises:
        ValueError: If ``raw`` is not a mapping, names ``epochs`` (deferred), does not
            name exactly one valid unit, has unknown keys, the unit value is not a
            positive int, or ``at_start`` / ``at_end`` are not actual bools.
    """
    if not isinstance(raw, dict):
        raise ValueError(
            f"{label}: cadence must be a mapping like {{steps: N}} or {{tokens: N}}, "
            f"got {type(raw).__name__}"
        )
    if "epochs" in raw:
        raise ValueError(
            f"{label}: epoch cadence is not yet supported (see docs/evaluation.md, "
            f"Scheduling during training); use {{steps: N}} or {{tokens: N}}"
        )
    unknown = [k for k in raw if k not in _SCHEDULE_KEYS]
    if unknown:
        raise ValueError(f"{label}: unknown keys in cadence block: {sorted(unknown)}")
    unit_keys = [k for k in raw if k in _VALID_SCHEDULE_UNITS]
    if len(unit_keys) != 1:
        raise ValueError(
            f"{label}: cadence must name exactly one of {list(_VALID_SCHEDULE_UNITS)}, "
            f"got {sorted(unit_keys)}"
        )
    unit = unit_keys[0]
    n = raw[unit]
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(f"{label}: cadence {unit!r} must be a positive int, got {n!r}")
    # The schema says bools; parse them strictly. bool(raw.get(...)) would coerce the
    # YAML string "false" to True, silently inverting the flag — validate the type.
    at_start = raw.get("at_start", False)
    at_end = raw.get("at_end", True)
    for flag_name, flag_value in (("at_start", at_start), ("at_end", at_end)):
        if not isinstance(flag_value, bool):
            raise ValueError(
                f"{label}: {flag_name!r} must be a bool, got {flag_value!r} "
                f"({type(flag_value).__name__})"
            )
    return ScheduleSpec(unit=unit, n=n, at_start=at_start, at_end=at_end)


@dataclass
class EvalDatasetEntry:
    """Parsed configuration for a single evaluation dataset.

    Populated by :func:`oplm.data.config.parse_eval_configs`, not directly from YAML.
    """

    name: str
    path: str
    type: str  # registry key: "sequence", "structure", ...
    schedule: ScheduleSpec  # was: eval_every: int | None
    metrics: list[str] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DataConfig:
    """Data configuration for training datasets and loading."""

    # Training dataset(s). Accepts a str path (single dataset) or a dict of
    # {name: {path, fraction}} (multiple datasets). Parsed at runtime via
    # oplm.data.config.parse_train_configs(). See configs/data/base.yaml for syntax.
    train: Any = None

    # Evaluation dataset(s). Accepts a dict of {name: {path, type, ...}}.
    # Parsed at runtime via oplm.data.config.parse_eval_configs().
    eval: Any = None

    # Optional anchor dataset(s) for EvoTask (MLM or 1D+2D distillation anchor).
    # Accepts the same str/dict shapes as data.train or a list of {path, fraction?, ...} dicts.
    anchor_train: Any = None

    # Sequence masking (see docs/data.md, Masking)
    mask_prob: float = 0.15  # fraction of eligible positions selected for masking
    mask_token_prob: float = 0.8  # of masked positions -> <mask>
    random_token_prob: float = 0.1  # of masked positions -> random canonical AA
    # Honor the masking_weights column when True (docs/data.md, Masking).
    weighted_masking: bool = False

    # Collation padding: None = pad to batch-longest sequence; N = pad to the
    # smallest multiple of N that is >= batch-longest. Useful for compile+static
    # regimes (dynamic=False) to reduce unique shapes and improve throughput.
    pad_to_multiple_of: int | None = None

    # Training batches only: pack each batch's sequences back to back into as few rows of
    # at most model.max_position_embeddings tokens as fit, instead of one padded row per
    # sequence. The model keeps sequences apart (block-diagonal attention mask, Canon taps
    # stop at sequence boundaries), so the loss is the same; fewer pad tokens are computed.
    # Batch size still counts sequences. Evaluation batches are never packed.
    pack_sequences: bool = False

    # DataLoader settings
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 4

    # Shard iteration behavior (only affects sharded parquet directories)
    shuffle_shards: bool = True
    shuffle_rows: bool = True
    # A mixed source sampled above its row share runs out mid-epoch and is read again:
    # True gives each such pass its own order; False replays the epoch's order every pass
    # (the behavior before October 2026, kept for replaying older runs' data streams).
    reshuffle_on_refill: bool = True
    # True gives every (rank, worker) stream the same number of rows per epoch (dropping
    # the remainder, fewer than world_size * num_workers rows) and drops each worker's
    # partial last batch, so every rank runs the same number of full batches per epoch.
    # False is the earlier behavior: up to one extra row per stream and short tail batches.
    drop_last: bool = True

    def __post_init__(self) -> None:
        """Validate the masking-split probabilities and padding config."""
        if self.pad_to_multiple_of is not None:
            # Reject bool explicitly: isinstance(True, int) is True in Python, so
            # a bare int check would silently accept True/False.
            if isinstance(self.pad_to_multiple_of, bool):
                raise ValueError(
                    f"pad_to_multiple_of must be an int, got bool ({self.pad_to_multiple_of!r})"
                )
            if not isinstance(self.pad_to_multiple_of, int):
                got = type(self.pad_to_multiple_of).__name__
                raise ValueError(f"pad_to_multiple_of must be an int, got {got}")
            if self.pad_to_multiple_of < 1:
                raise ValueError(f"pad_to_multiple_of must be >= 1, got {self.pad_to_multiple_of}")
        if not 0.0 <= self.mask_token_prob <= 1.0:
            raise ValueError(f"mask_token_prob must be in [0, 1], got {self.mask_token_prob}")
        if not 0.0 <= self.random_token_prob <= 1.0:
            raise ValueError(f"random_token_prob must be in [0, 1], got {self.random_token_prob}")
        # The remainder (1 - mask_token_prob - random_token_prob) keeps the
        # original token, so the two probabilities must not exceed 1 together.
        if self.mask_token_prob + self.random_token_prob > 1.0 + 1e-9:
            raise ValueError(
                "mask_token_prob + random_token_prob must be <= 1, got "
                f"{self.mask_token_prob} + {self.random_token_prob} = "
                f"{self.mask_token_prob + self.random_token_prob}"
            )


@dataclass
class FoldRunConfig:
    """The ``fold:`` block of a structure-head run (docs/fold.md, *Losses and training*).

    ``model`` holds ``FoldConfig`` overrides (``pair_width``, ``trunk_blocks``, ...); the
    ``lm_*`` shape fields are inferred from the loaded LM unless given. ``lm=None`` disables the
    frozen LM for LM-free baseline runs. Loss weights are spec §6.2's starting values; ``loss_pae``
    weights the PAE sub-term of the confidence composite.
    """

    lm: str | None = "esmc:esmc_600m"
    lm_revision: str | None = None
    lm_max_chain_length: int = 1024
    model: Any = field(default_factory=dict)
    crop_size: int = 384
    contiguous_prob: float = 0.2
    spatial_prob: float = 0.4
    interface_prob: float = 0.4
    atoms_per_token_budget: int = 24
    atom_bucket_multiple: int | None = 512
    pad_tokens_to_multiple: int | None = None
    diffusion_samples: int = 8
    diffusion_microbatch: int | None = 4
    confidence_rollout_steps: int = 20
    loss_diffusion_mse: float = 4.0
    loss_smooth_lddt: float = 1.0
    loss_distogram: float = 0.03
    loss_confidence: float = 1e-4
    loss_pae: float = 1.0
    loss_bond: float = 0.0
    loss_clash: float = 0.0
    clash_sigma_threshold: float = 1.5
    clash_overlap_tolerance: float = 1.2
    loss_interaction_site: float = 0.0
    loss_interaction_contact: float = 0.0
    interaction_none_prob: float = 0.5
    interaction_single_site_prob: float = 0.2
    interaction_random_site_prob: float = 0.2
    interaction_contact_prob: float = 0.1
    interface_mse_weight: float = 0.0
    protein_mse_weight: float = 1.0
    dna_mse_weight: float = 5.0
    rna_mse_weight: float = 5.0
    ligand_mse_weight: float = 10.0
    min_distillation_plddt: float = 0.7
    freeze_trunk: bool = False
    use_sampling_weights: bool = True

    def __post_init__(self) -> None:
        """Validate the block (LM name, crop size, bucketing, probabilities, counts, weights)."""
        if self.lm is not None and not str(self.lm).strip():
            raise ValueError(
                "fold.lm must name a language model (esmc:<name>, a path or a Hub id) or be null"
            )
        if self.lm_max_chain_length < 1:
            raise ValueError(
                f"fold.lm_max_chain_length must be >= 1, got {self.lm_max_chain_length}"
            )
        if self.crop_size < 1:
            raise ValueError(f"fold.crop_size must be >= 1, got {self.crop_size}")
        for name in ("contiguous_prob", "spatial_prob", "interface_prob"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"fold.{name} must be finite and in [0, 1], got {value!r}")
        if self.contiguous_prob + self.spatial_prob + self.interface_prob <= 0.0:
            raise ValueError(
                "fold crop probabilities (contiguous_prob, spatial_prob, interface_prob) "
                "must sum to > 0"
            )
        if self.atoms_per_token_budget < 1:
            raise ValueError(
                f"fold.atoms_per_token_budget must be >= 1, got {self.atoms_per_token_budget}"
            )
        for name in ("atom_bucket_multiple", "pad_tokens_to_multiple"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"fold.{name} must be an int >= 1 or null, got {value!r}")
        if self.diffusion_samples < 1:
            raise ValueError(f"fold.diffusion_samples must be >= 1, got {self.diffusion_samples}")
        if self.diffusion_microbatch is not None and self.diffusion_microbatch < 1:
            raise ValueError(
                f"fold.diffusion_microbatch must be >= 1 or null, got {self.diffusion_microbatch}"
            )
        if self.confidence_rollout_steps < 1:
            raise ValueError(
                f"fold.confidence_rollout_steps must be >= 1, got {self.confidence_rollout_steps}"
            )
        for name in (
            "loss_diffusion_mse",
            "loss_smooth_lddt",
            "loss_distogram",
            "loss_confidence",
            "loss_pae",
            "loss_bond",
            "loss_clash",
            "clash_overlap_tolerance",
            "loss_interaction_site",
            "loss_interaction_contact",
            "interface_mse_weight",
            "protein_mse_weight",
            "dna_mse_weight",
            "rna_mse_weight",
            "ligand_mse_weight",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"fold.{name} must be finite and >= 0, got {value!r}")
        if (
            isinstance(self.clash_sigma_threshold, bool)
            or not math.isfinite(self.clash_sigma_threshold)
            or self.clash_sigma_threshold <= 0
        ):
            raise ValueError(
                "fold.clash_sigma_threshold must be finite and > 0, "
                f"got {self.clash_sigma_threshold!r}"
            )
        if (
            isinstance(self.min_distillation_plddt, bool)
            or not math.isfinite(self.min_distillation_plddt)
            or not 0.0 <= self.min_distillation_plddt <= 1.0
        ):
            raise ValueError(
                "fold.min_distillation_plddt must be finite and in [0, 1], "
                f"got {self.min_distillation_plddt!r}"
            )
        if not isinstance(self.freeze_trunk, bool):
            raise ValueError(f"fold.freeze_trunk must be a bool, got {self.freeze_trunk!r}")
        if not isinstance(self.use_sampling_weights, bool):
            raise ValueError(
                f"fold.use_sampling_weights must be a bool, got {self.use_sampling_weights!r}"
            )
        if self.freeze_trunk and self.loss_confidence <= 0.0:
            raise ValueError(
                "fold.freeze_trunk=true requires fold.loss_confidence > 0 "
                f"(got {self.loss_confidence})"
            )
        interaction_sum = 0.0
        for name in (
            "interaction_none_prob",
            "interaction_single_site_prob",
            "interaction_random_site_prob",
            "interaction_contact_prob",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"fold.{name} must be finite and in [0, 1], got {value!r}")
            interaction_sum += float(value)
        if abs(interaction_sum - 1.0) > 1e-5:
            raise ValueError(
                f"fold interaction mode probabilities must sum to 1.0 (got {interaction_sum:.6g})"
            )


_CANONICAL_AMINO_ACIDS = frozenset("LAGVSERTIDPKQNFYMHWC")
_VALID_DISTILL_LOSS_TYPES = ("forward_kl", "reverse_kl", "js")
_VALID_DISTILL_CONTACT_HEADS = ("attention", "pair")
_VALID_DISTILL_CONTACT_HEAD_NORMS = ("l2", "l1")


@dataclass
class DistillConfig:
    """The ``distill:`` block for optional 1D teacher-logit and 2D contact distillation.

    Blends standard masked-LM cross-entropy with a temperature-scaled divergence loss
    against precomputed 20-channel teacher logits on ``<mask>``-replaced canonical
    residues, and optionally adds a 2D soft-BCE loss against precomputed teacher Cβ
    contact probabilities via a discarded auxiliary head (``contact_weight > 0``).
    ``None`` on :class:`OplmConfig` disables distillation completely.
    """

    alpha: float = 0.5
    temperature: float = 1.5
    loss_type: str = "forward_kl"
    teacher_alphabet: str = "ARNDCEQGHILKMFPSTWYV"
    min_neff: float | None = None
    min_neff_sqrt_l: float | None = None
    contact_weight: float = 0.0
    contact_head: str = "attention"
    contact_layers: int = 6
    contact_layer_frac: float | None = None
    contact_min_sep: int = 6
    contact_pos_weight: float = 1.0
    contact_pair_dim: int = 128
    contact_head_lr: float = 1e-3
    contact_head_warmup_steps: int = 200
    contact_head_nonneg: bool = False
    contact_head_norm: str = "l2"
    contact_head_max_norm: float | None = None
    contact_max_chunk_pairs: int = 2_000_000
    contact_max_residues: int | None = None

    def __post_init__(self) -> None:
        """Validate 1D logit and 2D contact distillation settings."""
        if (
            isinstance(self.alpha, bool)
            or not math.isfinite(self.alpha)
            or not (0.0 <= self.alpha <= 1.0)
        ):
            raise ValueError(f"distill.alpha must be finite and in [0, 1], got {self.alpha!r}")
        if (
            isinstance(self.temperature, bool)
            or not math.isfinite(self.temperature)
            or self.temperature <= 0.0
        ):
            raise ValueError(
                f"distill.temperature must be finite and > 0, got {self.temperature!r}"
            )
        if self.loss_type not in _VALID_DISTILL_LOSS_TYPES:
            raise ValueError(
                f"distill.loss_type must be one of {_VALID_DISTILL_LOSS_TYPES}, "
                f"got {self.loss_type!r}"
            )
        if (
            not isinstance(self.teacher_alphabet, str)
            or len(self.teacher_alphabet) != 20
            or set(self.teacher_alphabet) != _CANONICAL_AMINO_ACIDS
        ):
            raise ValueError(
                "distill.teacher_alphabet must be a 20-character permutation of the "
                f"uppercase canonical amino acids, got {self.teacher_alphabet!r}"
            )
        for name in ("min_neff", "min_neff_sqrt_l"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not math.isfinite(value) or value < 0.0
            ):
                raise ValueError(f"distill.{name} must be finite and >= 0, got {value!r}")
        if (
            isinstance(self.contact_weight, bool)
            or not math.isfinite(self.contact_weight)
            or self.contact_weight < 0.0
        ):
            raise ValueError(
                f"distill.contact_weight must be finite and >= 0, got {self.contact_weight!r}"
            )
        if self.contact_head not in _VALID_DISTILL_CONTACT_HEADS:
            raise ValueError(
                f"distill.contact_head must be one of {_VALID_DISTILL_CONTACT_HEADS}, "
                f"got {self.contact_head!r}"
            )
        for name, floor in (
            ("contact_layers", 1),
            ("contact_min_sep", 1),
            ("contact_pair_dim", 16),
            ("contact_head_warmup_steps", 0),
            ("contact_max_chunk_pairs", 10_000),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < floor:
                raise ValueError(f"distill.{name} must be an int >= {floor}, got {value!r}")
        for name in ("contact_pos_weight", "contact_head_lr"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"distill.{name} must be finite and > 0, got {value!r}")
        if not isinstance(self.contact_head_nonneg, bool):
            raise ValueError(
                f"distill.contact_head_nonneg must be a bool, got {self.contact_head_nonneg!r}"
            )
        if (
            not isinstance(self.contact_head_norm, str)
            or self.contact_head_norm not in _VALID_DISTILL_CONTACT_HEAD_NORMS
        ):
            raise ValueError(
                f"distill.contact_head_norm must be one of "
                f"{_VALID_DISTILL_CONTACT_HEAD_NORMS}, got {self.contact_head_norm!r}"
            )
        if self.contact_head_max_norm is not None and (
            isinstance(self.contact_head_max_norm, bool)
            or not math.isfinite(self.contact_head_max_norm)
            or self.contact_head_max_norm <= 0.0
        ):
            raise ValueError(
                "distill.contact_head_max_norm must be finite and > 0 or null, "
                f"got {self.contact_head_max_norm!r}"
            )
        if self.contact_head_norm != "l2" and self.contact_head_max_norm is None:
            raise ValueError(
                f"distill.contact_head_norm={self.contact_head_norm!r} requires "
                "distill.contact_head_max_norm to be set"
            )
        if (
            self.contact_head_nonneg
            or self.contact_head_max_norm is not None
            or self.contact_head_norm != "l2"
        ) and self.contact_head != "attention":
            raise ValueError(
                "distill.contact_head_nonneg, distill.contact_head_norm, and "
                "distill.contact_head_max_norm are only supported with "
                f"distill.contact_head='attention', got {self.contact_head!r}"
            )
        if self.contact_layer_frac is not None and (
            isinstance(self.contact_layer_frac, bool)
            or not math.isfinite(self.contact_layer_frac)
            or not (0.0 < self.contact_layer_frac <= 1.0)
        ):
            raise ValueError(
                "distill.contact_layer_frac must be finite and in (0, 1] or null, "
                f"got {self.contact_layer_frac!r}"
            )
        if self.contact_max_residues is not None and (
            isinstance(self.contact_max_residues, bool)
            or not isinstance(self.contact_max_residues, int)
            or self.contact_max_residues <= self.contact_min_sep
        ):
            raise ValueError(
                f"distill.contact_max_residues must be an int > contact_min_sep "
                f"({self.contact_min_sep}) or null, got {self.contact_max_residues!r}"
            )

    def resolve_contact_layers(self, effective_depth: int) -> int:
        """Resolve the number of final executed layers tapped by the 2D contact head.

        Uses ``max(1, round(contact_layer_frac * effective_depth))`` when
        ``contact_layer_frac`` is set, otherwise returns ``contact_layers`` after
        verifying it does not exceed ``effective_depth``.
        """
        if effective_depth < 1:
            raise ValueError(f"effective_depth must be >= 1, got {effective_depth!r}")
        if self.contact_layer_frac is not None:
            return max(1, min(effective_depth, round(self.contact_layer_frac * effective_depth)))
        if self.contact_layers > effective_depth:
            raise ValueError(
                f"distill.contact_layers ({self.contact_layers}) exceeds model "
                f"effective depth ({effective_depth})"
            )
        return self.contact_layers


_VALID_EVO_ANCHOR_MODES = ("none", "mlm", "distill")


@dataclass
class EvoRunConfig:
    """The ``evo:`` block for continuous-time CTMC evolutionary annealing."""

    anchor_mode: str = "none"
    anchor_fraction: float = 0.0
    anchor_loss_weight: float = 1.0
    evo_head_lr_mult: float = 2.0
    distill_aux_init_from: str | None = None
    p_flip: float = 0.5
    p_drop_budget: float = 0.50
    p_indel_only_budget: float = 0.15
    p_sub_only_budget: float = 0.10
    p_lock: float = 0.50
    t_min: float = 0.005
    eps_u: float = 0.02
    diag_every: int = 100

    def __post_init__(self) -> None:
        """Validate evolutionary annealing and bridge-sampling settings."""
        if self.anchor_mode not in _VALID_EVO_ANCHOR_MODES:
            raise ValueError(
                f"evo.anchor_mode must be one of {_VALID_EVO_ANCHOR_MODES}, "
                f"got {self.anchor_mode!r}"
            )
        if (
            isinstance(self.anchor_fraction, bool)
            or not math.isfinite(self.anchor_fraction)
            or not (0.0 <= self.anchor_fraction < 1.0)
        ):
            raise ValueError(
                f"evo.anchor_fraction must be finite and in [0, 1), got {self.anchor_fraction!r}"
            )
        if (
            isinstance(self.anchor_loss_weight, bool)
            or not math.isfinite(self.anchor_loss_weight)
            or self.anchor_loss_weight < 0.0
        ):
            raise ValueError(
                f"evo.anchor_loss_weight must be finite and >= 0, got {self.anchor_loss_weight!r}"
            )
        if (
            isinstance(self.evo_head_lr_mult, bool)
            or not math.isfinite(self.evo_head_lr_mult)
            or self.evo_head_lr_mult <= 0.0
        ):
            raise ValueError(
                f"evo.evo_head_lr_mult must be finite and > 0, got {self.evo_head_lr_mult!r}"
            )
        if self.distill_aux_init_from is not None and (
            not isinstance(self.distill_aux_init_from, str)
            or not self.distill_aux_init_from.strip()
        ):
            raise ValueError(
                "evo.distill_aux_init_from must be a non-empty path string or null, "
                f"got {self.distill_aux_init_from!r}"
            )
        for name in (
            "p_flip",
            "p_drop_budget",
            "p_indel_only_budget",
            "p_sub_only_budget",
            "p_lock",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"evo.{name} must be finite and in [0, 1], got {val!r}")
        total_budget_prob = self.p_drop_budget + self.p_indel_only_budget + self.p_sub_only_budget
        if total_budget_prob > 1.0 + 1e-9:
            raise ValueError(
                "evo.p_drop_budget + evo.p_indel_only_budget + evo.p_sub_only_budget "
                f"must be <= 1.0, got {self.p_drop_budget} + {self.p_indel_only_budget} + "
                f"{self.p_sub_only_budget} = {total_budget_prob}"
            )
        if isinstance(self.t_min, bool) or not math.isfinite(self.t_min) or self.t_min <= 0.0:
            raise ValueError(f"evo.t_min must be finite and > 0, got {self.t_min!r}")
        if (
            isinstance(self.eps_u, bool)
            or not math.isfinite(self.eps_u)
            or not (0.0 < self.eps_u < 1.0)
        ):
            raise ValueError(f"evo.eps_u must be finite and in (0, 1), got {self.eps_u!r}")
        if (
            isinstance(self.diag_every, bool)
            or not isinstance(self.diag_every, int)
            or self.diag_every < 0
        ):
            raise ValueError(f"evo.diag_every must be an int >= 0, got {self.diag_every!r}")


@dataclass
class OplmConfig:
    """Root configuration composing model, training, and data configs."""

    # Resolved into oplm.model.OplmConfig (the HF PretrainedConfig) by
    # load_config. Untyped so OmegaConf can carry arbitrary HF field keys,
    # mirroring how DataConfig.train/.eval are Any.
    model: Any = field(default_factory=dict)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    fold: FoldRunConfig | None = None
    distill: DistillConfig | None = None
    evo: EvoRunConfig | None = None


def validate_distill_compat(cfg: OplmConfig) -> None:
    """Reject invalid distillation combinations across config sections.

    Called from :func:`load_config` and again in ``Trainer.__init__``, mirroring
    :func:`validate_parallelism_compat` and :func:`validate_token_batching`.

    Raises:
        ValueError: Both ``cfg.fold`` and ``cfg.distill`` are set, or
            ``cfg.distill.contact_layers`` exceeds the model's executed depth when
            2D contact distillation is active.
    """
    if cfg.fold is not None and cfg.distill is not None:
        raise ValueError(
            "fold and distill cannot be set together: distill only applies to MLM training"
        )
    if cfg.distill is not None and cfg.distill.contact_weight > 0.0:
        if cfg.train.mixed_precision == "fp16":
            raise ValueError(
                "train.mixed_precision='fp16' is not supported when distill.contact_weight > 0 "
                "(the auxiliary contact head's standalone optimizer is outside Accelerate's "
                "GradScaler); use 'bf16' or 'no'."
            )
        from oplm.model.looping import resolve_layer_execution_order

        model = cfg.model
        if isinstance(model, dict):
            num_layers = model.get("num_hidden_layers")
            num_loops = model.get("num_loops", 1)
            loop_strategy = model.get("loop_strategy", "stack")
            loop_start = model.get("loop_start", 0)
            loop_end = model.get("loop_end")
        else:
            num_layers = getattr(model, "num_hidden_layers", None)
            num_loops = getattr(model, "num_loops", 1)
            loop_strategy = getattr(model, "loop_strategy", "stack")
            loop_start = getattr(model, "loop_start", 0)
            loop_end = getattr(model, "loop_end", None)
        if num_layers is not None:
            effective_depth = len(
                resolve_layer_execution_order(
                    int(num_layers),
                    num_loops=int(num_loops),
                    loop_strategy=str(loop_strategy),
                    loop_start=int(loop_start),
                    loop_end=int(loop_end) if loop_end is not None else None,
                )
            )
            cfg.distill.resolve_contact_layers(effective_depth)


def validate_fold_compat(cfg: OplmConfig) -> None:
    """Reject cross-section config combinations that fold training does not support.

    Called from :func:`load_config` and again in ``Trainer.__init__``, mirroring
    :func:`validate_parallelism_compat` and :func:`validate_distill_compat`. A no-op
    when ``cfg.fold is None``.

    Raises:
        ValueError: ``cfg.fold`` is combined with an unsupported optimizer or token mode
            (``train.batch_tokens``).
    """
    if cfg.fold is None:
        return
    if cfg.train.optimizer not in _VALID_OPTIMIZERS:
        raise ValueError(
            f"fold runs require train.optimizer in {_VALID_OPTIMIZERS} "
            f"(got {cfg.train.optimizer!r})"
        )
    if cfg.train.batch_tokens is not None:
        raise ValueError(
            "fold runs do not support token mode (train.batch_tokens); "
            "size batches with train.batch_size and fold.crop_size instead"
        )


def validate_evo_compat(cfg: OplmConfig) -> None:
    """Reject cross-section config combinations that OPLM.evo runs do not support.

    Called from :func:`load_config` and again in ``Trainer.__init__``, mirroring
    :func:`validate_distill_compat` and :func:`validate_fold_compat`. A no-op when
    ``cfg.evo is None``.

    Raises:
        ValueError: ``cfg.evo`` is combined with ``cfg.fold``, ``model.evo_enabled`` is
            false, ``anchor_mode`` and ``anchor_fraction`` disagree,
            ``anchor_fraction > 0`` lacks ``data.anchor_train``, or
            ``anchor_mode == "distill"`` lacks ``cfg.distill``.
    """
    if cfg.evo is None:
        return
    if cfg.fold is not None:
        raise ValueError("evo and fold cannot be set together")
    model = cfg.model
    evo_enabled = (
        bool(model.get("evo_enabled", False))
        if isinstance(model, dict)
        else bool(getattr(model, "evo_enabled", False))
    )
    if not evo_enabled:
        raise ValueError("evo runs require model.evo_enabled=true")
    if cfg.evo.anchor_mode == "none" and cfg.evo.anchor_fraction > 0.0:
        raise ValueError("evo.anchor_fraction > 0 requires evo.anchor_mode != 'none' (got 'none')")
    if cfg.evo.anchor_mode != "none" and cfg.evo.anchor_fraction <= 0.0:
        raise ValueError(
            f"evo.anchor_mode={cfg.evo.anchor_mode!r} requires evo.anchor_fraction > 0 "
            f"(got {cfg.evo.anchor_fraction})"
        )
    if cfg.evo.anchor_fraction > 0.0:
        from oplm.data.config import parse_anchor_train_configs

        if not parse_anchor_train_configs(cfg.data.anchor_train):
            raise ValueError("evo.anchor_fraction > 0 requires data.anchor_train to be configured")
    if cfg.evo.anchor_mode == "distill" and cfg.distill is None:
        raise ValueError("evo.anchor_mode='distill' requires the distill: config block")


def validate_parallelism_compat(cfg: OplmConfig) -> None:
    """Reject cross-section config combinations that would deadlock under HSDP.

    ``TrainConfig.__post_init__`` validates everything inside ``train.*``; this covers the
    one incompatibility that spans sections, so it needs both ``cfg.train`` and
    ``cfg.data``. Called from :func:`load_config` (so a CLI/YAML mistake fails at parse
    time) and again at the top of ``Trainer.__init__`` (so a directly-constructed config --
    tests, sweeps, notebooks -- cannot bypass it). Idempotent and pure; no collectives, and
    its inputs are rank-identical, so every rank raises identically.

    **Eval under HSDP deadlocks.** ``fully_shard`` mutates the module in place, so
    ``accelerator.unwrap_model`` hands the evaluator the ``FSDPModule`` itself, and every
    eval forward all-gathers sharded parameters. The eval tasks stripe their work across
    ranks (``[rank::world_size]``), so ranks run *different numbers* of forwards -- the
    ranks that finish early never issue the matching all-gathers and the group wedges until
    ``dist_timeout_minutes``, then crash-loops through the requeue. Making eval
    HSDP-safe (rank-padded forward counts, or gathering the model once into an unsharded
    eval copy) is follow-up work; until then this refuses the combination up front rather
    than letting a multi-node run hang at its first eval.

    Args:
        cfg: The fully resolved root config.

    Raises:
        ValueError: ``train.parallelism="hsdp"`` with any eval dataset configured.
    """
    if cfg.train.parallelism == "hsdp" and cfg.data.eval is not None:
        raise ValueError(
            "train.parallelism='hsdp' is incompatible with configured eval datasets "
            "(data.eval): eval tasks stripe their forwards across ranks, but under FSDP2 "
            "every forward all-gathers sharded parameters -- ranks with fewer forwards "
            "stop issuing all-gathers and the whole group hangs until dist_timeout_minutes. "
            "Run eval as a separate ddp job against the checkpoint, or set "
            "train.parallelism='ddp'. See oplm.training.parallel for the limitation and "
            "the planned fix."
        )


def validate_token_batching(cfg: OplmConfig) -> None:
    """Reject token-mode configs whose train, data and model sections disagree.

    ``TrainConfig.__post_init__`` checks the train-only rules; these need ``cfg.model`` and
    ``cfg.data`` too. Called from :func:`load_config` and again in ``Trainer.__init__``, like
    :func:`validate_parallelism_compat`. A no-op outside token mode.

    Raises:
        ValueError: ``train.batch_tokens`` is not a multiple of ``model.max_position_embeddings``,
            or ``data.pack_sequences`` is off.
    """
    if cfg.train.batch_tokens is None:
        return
    width = int(cfg.model.max_position_embeddings)
    if cfg.train.batch_tokens % width:
        raise ValueError(
            f"train.batch_tokens ({cfg.train.batch_tokens}) must be a multiple of "
            f"model.max_position_embeddings ({width}): each micro-batch is "
            "batch_tokens / max_position_embeddings rows of that width"
        )
    if not cfg.data.pack_sequences:
        raise ValueError("token mode (train.batch_tokens) requires data.pack_sequences=true")


def resolve_token_accumulation(train: TrainConfig, world_size: int) -> int:
    """Gradient accumulation that makes ``batch_tokens x world_size x accumulation`` equal
    ``tokens_per_step``.

    Accepts a configured ``gradient_accumulation_steps`` of 1 or of the derived value (a token
    run's saved ``config.yaml`` records the value it used), and rejects anything else.

    Raises:
        ValueError: ``tokens_per_step`` is not a multiple of ``batch_tokens x world_size``, or the
            configured accumulation is neither 1 nor the derived value.
    """
    assert train.tokens_per_step is not None and train.batch_tokens is not None
    per_step = train.batch_tokens * world_size
    if train.tokens_per_step % per_step:
        raise ValueError(
            f"train.tokens_per_step ({train.tokens_per_step}) must be a multiple of "
            f"train.batch_tokens x world size ({train.batch_tokens} x {world_size} = {per_step}); "
            "change tokens_per_step, batch_tokens or the number of processes"
        )
    accumulation = train.tokens_per_step // per_step
    if train.gradient_accumulation_steps not in (1, accumulation):
        raise ValueError(
            "token mode derives train.gradient_accumulation_steps "
            f"({accumulation} = tokens_per_step / (batch_tokens x world size)); leave it at 1 "
            f"(got {train.gradient_accumulation_steps})"
        )
    return accumulation


@dataclass(frozen=True)
class BatchMilestone:
    """One token-indexed batch-size step-up milestone."""

    tokens: int
    tokens_per_step: int


@dataclass(frozen=True)
class BatchStage:
    """One resolved token-mode batch stage for a concrete world size.

    ``tokens`` is the cumulative-token threshold at which the stage activates
    (``0`` for the base stage from ``train.tokens_per_step``).
    """

    tokens: int
    tokens_per_step: int
    gradient_accumulation_steps: int


def parse_batch_schedule(raw: Any, *, batch_tokens: int | None) -> tuple[BatchMilestone, ...]:
    """Validate and parse ``train.batch_schedule`` into :class:`BatchMilestone` entries.

    Args:
        raw: ``None`` or a sequence of ``{"tokens": int, "tokens_per_step": int}``
            mappings (plain dicts or OmegaConf containers). An empty sequence parses to
            ``()``.
        batch_tokens: Configured ``train.batch_tokens`` (``None`` outside token mode).

    Returns:
        Tuple of validated milestones ordered by strictly increasing ``tokens``.

    Raises:
        ValueError: Non-empty schedule outside token mode, malformed entries, non-positive
            or non-increasing ``tokens``, or a ``tokens_per_step`` not divisible by
            ``batch_tokens``.
    """
    if raw is None:
        return ()
    if OmegaConf.is_config(raw):
        raw = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(raw, (list, tuple)):
        raise ValueError(
            "train.batch_schedule must be a list of {tokens, tokens_per_step} mappings, "
            f"got {type(raw).__name__}"
        )
    if not raw:
        return ()
    if batch_tokens is None:
        raise ValueError(
            "train.batch_schedule requires token mode "
            "(set train.tokens_per_step and train.batch_tokens)"
        )

    milestones: list[BatchMilestone] = []
    prev_tokens = 0
    expected_keys = {"tokens", "tokens_per_step"}
    for idx, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"train.batch_schedule[{idx}] must be a {{tokens, tokens_per_step}} mapping, "
                f"got {type(entry).__name__}"
            )
        keys = set(entry.keys())
        if keys != expected_keys:
            raise ValueError(
                f"train.batch_schedule[{idx}] must have exactly keys "
                f"{sorted(expected_keys)}, got {sorted(keys)}"
            )
        tokens = entry["tokens"]
        tps = entry["tokens_per_step"]
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
            raise ValueError(
                f"train.batch_schedule[{idx}].tokens must be an int > 0, got {tokens!r}"
            )
        if isinstance(tps, bool) or not isinstance(tps, int) or tps < 1:
            raise ValueError(
                f"train.batch_schedule[{idx}].tokens_per_step must be an int >= 1, got {tps!r}"
            )
        if tokens <= prev_tokens:
            raise ValueError(
                f"train.batch_schedule[{idx}].tokens ({tokens}) must be strictly greater than "
                f"previous milestone ({prev_tokens})"
            )
        if tps % batch_tokens:
            raise ValueError(
                f"train.batch_schedule[{idx}].tokens_per_step ({tps}) must be a multiple of "
                f"train.batch_tokens ({batch_tokens})"
            )
        milestones.append(BatchMilestone(tokens=tokens, tokens_per_step=tps))
        prev_tokens = tokens
    return tuple(milestones)


def resolve_batch_schedule(train: TrainConfig, world_size: int) -> tuple[BatchStage, ...]:
    """Resolve the base token budget and any ``batch_schedule`` milestones for ``world_size``.

    Validates every milestone up front so a divisibility error fails at startup rather than
    hours into a training run.

    Args:
        train: Validated token-mode :class:`TrainConfig`.
        world_size: Number of training processes (``accelerator.num_processes``).

    Returns:
        Non-empty tuple of :class:`BatchStage` starting with ``tokens=0`` (the base
        ``train.tokens_per_step``) followed by each milestone in strictly increasing token
        order.

    Raises:
        ValueError: Base or milestone ``tokens_per_step`` is not divisible by
            ``batch_tokens x world_size``, or ``gradient_accumulation_steps`` conflicts
            with the derived base accumulation.
    """
    base_accum = resolve_token_accumulation(train, world_size)
    assert train.tokens_per_step is not None and train.batch_tokens is not None
    per_step = train.batch_tokens * world_size
    stages = [
        BatchStage(
            tokens=0,
            tokens_per_step=train.tokens_per_step,
            gradient_accumulation_steps=base_accum,
        )
    ]
    for idx, milestone in enumerate(
        parse_batch_schedule(train.batch_schedule, batch_tokens=train.batch_tokens)
    ):
        if milestone.tokens_per_step % per_step:
            raise ValueError(
                f"train.batch_schedule[{idx}].tokens_per_step ({milestone.tokens_per_step}) "
                f"at tokens={milestone.tokens} must be a multiple of "
                f"train.batch_tokens x world size ({train.batch_tokens} x {world_size} = "
                f"{per_step}); change the milestone, batch_tokens or the number of processes"
            )
        stages.append(
            BatchStage(
                tokens=milestone.tokens,
                tokens_per_step=milestone.tokens_per_step,
                gradient_accumulation_steps=milestone.tokens_per_step // per_step,
            )
        )
    return tuple(stages)


def active_batch_stage(stages: tuple[BatchStage, ...], tokens_seen: int) -> BatchStage:
    """Return the :class:`BatchStage` active for ``tokens_seen``.

    Args:
        stages: Non-empty tuple returned by :func:`resolve_batch_schedule`.
        tokens_seen: Cumulative global tokens processed so far.

    Returns:
        The last stage whose ``tokens`` threshold is ``<= tokens_seen``.
    """
    active = stages[0]
    for stage in stages[1:]:
        if tokens_seen >= stage.tokens:
            active = stage
        else:
            break
    return active


def get_preset_config(preset: str) -> DictConfig:
    """Load a model size preset by name.

    Args:
        preset: One of ``"50M"``, ``"170M"``, ``"400M"``, ``"600M"``, ``"800M"``, ``"1B"``,
            ``"3B"``, ``"6B"``, ``"12B"``.

    Returns:
        DictConfig loaded from the preset YAML.

    Raises:
        ValueError: If the preset name is not recognized.
    """
    if preset not in AVAILABLE_PRESETS:
        raise ValueError(
            f"Unknown preset {preset!r}. Available presets: {', '.join(AVAILABLE_PRESETS)}"
        )
    preset_dir = files("oplm.configs.model.presets")
    yaml_text = preset_dir.joinpath(f"{preset}.yaml").read_text()
    return cast("DictConfig", OmegaConf.create(yaml_text))


# Per-concern default layers, merged at the config root in this order. Each
# file is section-wrapped (top-level `model:` / `train:` / `data:`).
_BASE_CONFIG_LAYERS = (
    ("oplm.configs.model", "base.yaml"),
    ("oplm.configs.train", "base.yaml"),
    ("oplm.configs.data", "base.yaml"),
)


def _load_packaged_yaml(package: str, filename: str) -> DictConfig:
    """Load a YAML resource shipped inside the package as a DictConfig."""
    text = files(package).joinpath(filename).read_text()
    return cast("DictConfig", OmegaConf.create(text))


_NESTED_VALUE_MISSING = object()


def _lookup_nested_mapping_value(mapping: Any, path: tuple[str, ...]) -> Any:
    """Return a nested mapping value or a sentinel when the path is absent."""
    current = mapping
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return _NESTED_VALUE_MISSING
        current = current[key]
    return current


def _reject_removed_sequence_length_alias(override_dicts: list[Any]) -> None:
    """Reject removed sequence-length overrides before merging them into the config."""
    has_removed_alias = any(
        _lookup_nested_mapping_value(ov, ("data", "max_length")) is not _NESTED_VALUE_MISSING
        for ov in override_dicts
    )
    if has_removed_alias:
        raise ValueError(
            "`data.max_length` has been removed. Use `model.max_position_embeddings` "
            "as the sequence-length setting."
        )


def _reject_unknown_model_keys(model_dict: dict[str, Any], model_config_cls: type) -> None:
    """Raise on `model.*` keys that no `OplmConfig` field or HF metadata accepts.

    `PretrainedConfig.__init__` silently absorbs unknown `**kwargs`, so a typo
    like `model.cannon_enabled=true` would otherwise be retained while the real
    `canon_enabled` stays at its default — silently disabling an ablation. The
    allowed set is the constructor signature plus the HF metadata keys a default
    instance emits via `to_dict()` (so serialized configs still round-trip).

    Args:
        model_dict: The merged `model` subtree about to construct the HF config.
        model_config_cls: The `OplmConfig` (HF `PretrainedConfig`) class.

    Raises:
        ValueError: If `model_dict` contains any key outside the allowed set.
    """
    params = inspect.signature(model_config_cls.__init__).parameters
    allowed = {
        name
        for name, p in params.items()
        if name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    }
    # HF metadata keys (model_type, transformers_version, architectures, dtype,
    # id2label, ...) are not constructor params but round-trip through a
    # serialized config; a default instance enumerates exactly that set.
    allowed |= set(model_config_cls().to_dict())

    unknown = sorted(set(model_dict) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown model config key(s): {unknown}. Check for typos "
            "(e.g. 'canon_enabled', not 'cannon_enabled'); valid keys come from "
            "OplmConfig.__init__ and HuggingFace PretrainedConfig metadata."
        )


def _reject_unknown_fold_model_keys(fold_model_dict: dict[str, Any], fold_config_cls: type) -> None:
    """Raise on ``fold.model.*`` keys not accepted by ``FoldConfig.__init__``."""
    params = inspect.signature(fold_config_cls.__init__).parameters
    allowed = {
        name
        for name, p in params.items()
        if name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    }
    unknown = sorted(set(fold_model_dict) - allowed, key=str)
    if unknown:
        raise ValueError(f"unknown FoldConfig key(s) in fold.model: {unknown}")


def load_config(argv: list[str]) -> OplmConfig:
    """Load config from defaults, optional preset, optional YAML file, and CLI overrides.

    Merge order (later overrides earlier): defaults → preset → YAML file → CLI overrides.

    Args:
        argv: Command-line arguments (e.g. sys.argv[1:]).
            Supports ``--preset <name>`` for size presets, ``--config <path>``
            for YAML files, ``--name <run>`` for the W&B run name, and dotlist
            overrides like ``model.num_hidden_layers=32``.

    Returns:
        Fully resolved and validated OplmConfig. If a YAML file was used,
        ``cfg.train.config_path`` is populated with its absolute path. ``--name``
        sets ``cfg.train.wandb_run_name`` unless that field was explicitly set in
        the YAML or via a CLI override (an explicit value always wins); when both
        are unset it stays ``None`` (W&B assigns a random name). ``--name`` also
        seeds ``cfg.train.output_dir`` to ``./<name>`` unless ``train.output_dir``
        was explicitly set in the YAML or via a CLI override.
    """
    base: DictConfig = OmegaConf.structured(OplmConfig)

    # Disable struct mode to allow dynamic keys under data.train
    # (data.train can be a string path or a nested dict of datasets).
    OmegaConf.set_struct(base, False)

    # Authoritative YAML defaults layer (model → train → data). These are the
    # human-editable home for defaults and override the dataclass fallbacks.
    for package, filename in _BASE_CONFIG_LAYERS:
        base = cast("DictConfig", OmegaConf.merge(base, _load_packaged_yaml(package, filename)))

    # Extract --config, --preset, and --name flags
    config_path: str | None = None
    preset: str | None = None
    run_name: str | None = None
    remaining: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--config" and i + 1 < len(argv):
            config_path = str(Path(argv[i + 1]).expanduser().resolve())
            i += 2
        elif argv[i] == "--preset" and i + 1 < len(argv):
            preset = argv[i + 1]
            i += 2
        elif argv[i] == "--name" and i + 1 < len(argv):
            run_name = argv[i + 1]
            i += 2
        else:
            remaining.append(argv[i])
            i += 1

    # Collect user overrides (preset → --config → CLI dotlist), applied on top
    # of the authoritative base layer.
    overrides: list[DictConfig] = []
    if preset is not None:
        overrides.append(get_preset_config(preset))
    if config_path is not None:
        overrides.append(cast("DictConfig", OmegaConf.load(config_path)))
    if remaining:
        overrides.append(OmegaConf.from_dotlist(remaining))

    override_dicts = [OmegaConf.to_container(ov, resolve=True) for ov in overrides]
    _reject_removed_sequence_length_alias(override_dicts)

    # Whether the user explicitly set the W&B run name (YAML or CLI override).
    # An explicit value — even ``null`` — wins over the ``--name`` flag below.
    user_set_run_name = any(
        _lookup_nested_mapping_value(ov, ("train", "wandb_run_name")) is not _NESTED_VALUE_MISSING
        for ov in override_dicts
    )

    # Whether the user explicitly set the output directory (YAML or CLI override).
    # An explicit value wins over the ``--name``-derived default below.
    user_set_output_dir = any(
        _lookup_nested_mapping_value(ov, ("train", "output_dir")) is not _NESTED_VALUE_MISSING
        for ov in override_dicts
    )

    # Layer packaged fold defaults between train/base.yaml and user overrides
    # whenever the overrides activate a non-null `fold:` section (so MLM runs stay
    # untouched and every user YAML/CLI override wins cleanly).
    fold_active = False
    for ov in override_dicts:
        if isinstance(ov, dict) and "fold" in ov:
            fold_active = ov["fold"] is not None
    if fold_active:
        base = cast(
            "DictConfig",
            OmegaConf.merge(base, _load_packaged_yaml("oplm.configs.fold", "base.yaml")),
        )

    # Merge all overrides into base
    for ov in overrides:
        base = cast("DictConfig", OmegaConf.merge(base, ov))

    # Build train/data dataclasses (triggers their __post_init__ validation);
    # `model` is an Any field so it round-trips as a plain dict here.
    cfg: OplmConfig = OmegaConf.to_object(base)  # ty: ignore[invalid-assignment]  # OmegaConf union

    # ``fold`` and ``distill`` are optional structured nodes: ``to_object`` yields the
    # dataclass or None. A plain dict can appear if OmegaConf typed the node loosely;
    # normalize it so __post_init__ validation always runs.
    if isinstance(cfg.fold, dict):
        cfg.fold = FoldRunConfig(**cast("dict[str, Any]", cfg.fold))
    if isinstance(cfg.distill, dict):
        cfg.distill = DistillConfig(**cast("dict[str, Any]", cfg.distill))
    if isinstance(cfg.evo, dict):
        cfg.evo = EvoRunConfig(**cast("dict[str, Any]", cfg.evo))

    if cfg.fold is not None:
        from oplm.fold.configuration_fold import FoldConfig as FoldModelConfig

        fold_model_dict = {} if cfg.fold.model is None else cfg.fold.model
        if not isinstance(fold_model_dict, dict):
            raise ValueError(
                "fold.model must be a mapping of FoldConfig overrides, "
                f"got {type(fold_model_dict).__name__}"
            )
        cfg.fold.model = fold_model_dict
        _reject_unknown_fold_model_keys(fold_model_dict, FoldModelConfig)

    # Instantiate the HF model config from the merged `model` subtree. HF owns
    # derivation (head_dim, intermediate_size, rope_dim/nope_dim) and validation.
    # Derived fields are omitted unless set, resolving to None → derived inside
    # OplmModelConfig.__init__. Unknown / mistyped `model.*` keys are rejected
    # here (run-config path) rather than silently absorbed into
    # PretrainedConfig **kwargs; from_pretrained() stays permissive for
    # checkpoint compatibility.
    from oplm.model import OplmConfig as OplmModelConfig

    model_dict = cast("dict[str, Any]", OmegaConf.to_container(base.model, resolve=True) or {})
    _reject_unknown_model_keys(model_dict, OplmModelConfig)
    cfg.model = OplmModelConfig(**model_dict)

    # Cross-config divisibility check: pad_to_multiple_of must evenly divide
    # max_position_embeddings so padded lengths can never overflow position IDs.
    # This is the only place both cfg.data and the resolved cfg.model are available.
    if cfg.data.pad_to_multiple_of is not None:
        max_pos = cfg.model.max_position_embeddings
        ptm = cfg.data.pad_to_multiple_of
        if max_pos % ptm != 0:
            raise ValueError(
                f"pad_to_multiple_of ({ptm}) must evenly divide "
                f"model.max_position_embeddings ({max_pos}); "
                f"{max_pos} % {ptm} = {max_pos % ptm}"
            )

    # Cross-section compatibility (train.parallelism vs data.eval, fold vs distill,
    # fold compat, token mode); also re-checked at Trainer.__init__ for configs built
    # without load_config.
    validate_parallelism_compat(cfg)
    validate_distill_compat(cfg)
    validate_fold_compat(cfg)
    validate_evo_compat(cfg)
    validate_token_batching(cfg)

    cfg.train.config_path = config_path

    # Propagate --name to the W&B run name unless explicitly set in YAML/CLI.
    if run_name is not None and not user_set_run_name:
        cfg.train.wandb_run_name = run_name

    # Propagate --name to the output directory (./<name>) unless explicitly set.
    if run_name is not None and not user_set_output_dir:
        cfg.train.output_dir = run_name

    return cfg


def serialize_config(cfg: OplmConfig, *, gradient_checkpointing: bool | None = None) -> str:
    """Serialize a resolved :class:`OplmConfig` to reloadable YAML text.

    The ``model`` subtree is an HF ``OplmConfig`` (serialized via ``to_dict``);
    ``train``, ``data``, ``fold`` (when present), and ``distill`` (when present) are
    dataclasses. The result round-trips through ``load_config(["--config", <path>])``. Shared by the
    top-level run config dump and the per-checkpoint ``config.yaml``.

    ``gradient_checkpointing``, when given, overrides ``model.gradient_checkpointing``: once
    a model is built, transformers has deleted that flag from the shared ``cfg.model``, so
    a checkpoint passes the live model's setting instead.
    """
    from dataclasses import asdict

    model_dict = cfg.model.to_dict()
    # `auto_map` is HF `register_for_auto_class`/`save_pretrained` plumbing for
    # trust_remote_code loading (see oplm/__init__.py's registration calls), not
    # something a user ever sets. `PretrainedConfig.register_for_auto_class` stamps
    # it onto the config instance *in place* the first time any `save_pretrained`
    # call runs against it -- e.g. this very checkpoint's own `hf/` export just
    # below in `save_checkpoint`, or an earlier checkpoint's, since `cfg.model` is
    # one shared, mutable object across every checkpoint in a run. Once stamped, it
    # sticks for the rest of the process, so every checkpoint after the first one
    # saved would otherwise carry it into config.yaml -- and fail to round-trip
    # through `load_config` (`_reject_unknown_model_keys` rejects it: a freshly
    # constructed default instance's own `to_dict()` never has it either, since it
    # is only ever added by `save_pretrained`, not by construction).
    model_dict.pop("auto_map", None)
    if gradient_checkpointing is not None:
        model_dict["gradient_checkpointing"] = gradient_checkpointing

    config_dict = {
        "model": model_dict,
        "train": asdict(cfg.train),
        "data": asdict(cfg.data),
    }
    if cfg.fold is not None:
        config_dict["fold"] = asdict(cfg.fold)
    if cfg.distill is not None:
        config_dict["distill"] = asdict(cfg.distill)
    if cfg.evo is not None:
        config_dict["evo"] = asdict(cfg.evo)
    return OmegaConf.to_yaml(OmegaConf.create(config_dict))
