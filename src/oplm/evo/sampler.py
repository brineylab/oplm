"""Continuous-time adaptive tau-leaping evolutionary sampler for OPLM.evo."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from oplm.data.sequence.collate import tokenize_and_pad
from oplm.model.evo_modules import EVO_AA_ORDER, EvoRateOutputs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from oplm.model import OplmForMaskedLM, OplmTokenizerFast

__all__ = [
    "EvolveConfig",
    "EvolveResult",
    "evolve_batch",
    "evolve_sequence",
]

_DT_ADAPTIVE_TARGET = 0.25
_DT_RATE_EPS = 1e-6
_T_REM_EPS = 1e-12


@dataclass(frozen=True)
class EvolveConfig:
    """Configuration for continuous-time adaptive tau-leaping sequence evolution.

    Attributes:
        target_t: Total evolutionary time horizon ``T >= 0``.
        dt_max: Maximum tau-leaping step size (default ``0.05``).
        max_total_steps: Hard upper bound on adaptive steps per trajectory.
        sub_budget: Optional Mode 1a target substitution fraction (``>= 0``).
        indel_budget: Optional Mode 1a target indel fraction (``>= 0``; ``0.0``
            strictly disables insertions and deletions).
        lock_flanking_indels: If ``True``, also disallow insertions immediately
            flanking any locked residue; by default only interior slots between
            adjacent locked residues are locked.
        temperature: Softmax sampling temperature ``tau > 0`` for substitutions and
            insertions.
        max_len: Maximum evolved residue length (also capped by
            ``model.config.max_position_embeddings - 2``).
        min_len: Minimum evolved residue length (``>= 1``).
        seed: Optional integer seed for deterministic per-trajectory RNGs.
    """

    target_t: float
    dt_max: float = 0.05
    max_total_steps: int = 512
    sub_budget: float | None = None
    indel_budget: float | None = None
    lock_flanking_indels: bool = False
    temperature: float = 1.0
    max_len: int = 2046
    min_len: int = 10
    seed: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.target_t) or self.target_t < 0.0:
            raise ValueError(f"target_t must be finite and >= 0; got {self.target_t}.")
        if not math.isfinite(self.dt_max) or self.dt_max <= 0.0:
            raise ValueError(f"dt_max must be finite and > 0; got {self.dt_max}.")
        if isinstance(self.max_total_steps, bool) or self.max_total_steps < 1:
            raise ValueError(f"max_total_steps must be >= 1; got {self.max_total_steps}.")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0; got {self.temperature}.")
        if isinstance(self.min_len, bool) or isinstance(self.max_len, bool):
            raise ValueError("min_len and max_len must be integers.")
        if self.min_len < 1 or self.max_len < self.min_len:
            raise ValueError(
                f"min_len and max_len must satisfy 1 <= min_len <= max_len; "
                f"got min_len={self.min_len}, max_len={self.max_len}."
            )
        if self.sub_budget is not None and (
            not math.isfinite(self.sub_budget) or self.sub_budget < 0.0
        ):
            raise ValueError(f"sub_budget must be finite and >= 0; got {self.sub_budget}.")
        if self.indel_budget is not None and (
            not math.isfinite(self.indel_budget) or self.indel_budget < 0.0
        ):
            raise ValueError(f"indel_budget must be finite and >= 0; got {self.indel_budget}.")
        if self.seed is not None and (isinstance(self.seed, bool) or self.seed < 0):
            raise ValueError(f"seed must be a non-negative integer or None; got {self.seed}.")


@dataclass(frozen=True)
class EvolveResult:
    """Output trajectory summary from :func:`evolve_sequence` or :func:`evolve_batch`."""

    sequence: str
    n_sub: int
    n_ins: int
    n_del: int
    n_steps: int
    locked_positions: tuple[int, ...]
    sub_aa_counts: tuple[int, ...] = ()


@dataclass
class _TrajectoryState:
    """Mutable state for one active evolutionary trajectory."""

    seq: str
    locked: list[bool]
    t_rem: float
    rem_sub_budget: float | None
    rem_indel_budget: float | None
    rng: np.random.Generator
    n_sub: int = 0
    n_ins: int = 0
    n_del: int = 0
    n_steps: int = 0
    sub_aa_counts: list[int] = field(default_factory=lambda: [0] * len(EVO_AA_ORDER))

    def is_done(self, max_total_steps: int) -> bool:
        return self.t_rem <= 0.0 or self.n_steps >= max_total_steps

    def to_result(self) -> EvolveResult:
        return EvolveResult(
            sequence=self.seq,
            n_sub=self.n_sub,
            n_ins=self.n_ins,
            n_del=self.n_del,
            n_steps=self.n_steps,
            locked_positions=tuple(idx for idx, flag in enumerate(self.locked) if flag),
            sub_aa_counts=tuple(self.sub_aa_counts),
        )


def _resolve_device(model: OplmForMaskedLM, device: torch.device | None) -> torch.device:
    if device is not None:
        return device
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _effective_max_len(model: OplmForMaskedLM, cfg: EvolveConfig) -> int:
    max_pos = int(getattr(model.config, "max_position_embeddings", cfg.max_len + 2))
    eff_max_len = min(int(cfg.max_len), max_pos - 2)
    if eff_max_len < 1:
        raise ValueError(
            f"Model max_position_embeddings={max_pos} leaves no room for residue tokens."
        )
    return eff_max_len


def _extract_evo_rates(output: Any) -> EvoRateOutputs:
    evo_rates = (
        output["evo_rates"] if isinstance(output, dict) else getattr(output, "evo_rates", None)
    )
    if evo_rates is None:
        raise RuntimeError("OplmForMaskedLM returned evo_rates=None when return_evo_rates=True.")
    return evo_rates


def _draw_aa_indices(
    probs: np.ndarray,
    rng: np.random.Generator,
    *,
    size: int = 1,
) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    p = np.where(np.isfinite(p) & (p > 0.0), p, 0.0)
    total = float(p.sum())
    p = np.full(p.shape, 1.0 / len(p), dtype=np.float64) if total <= 0.0 else p / total
    return rng.choice(len(p), size=size, replace=True, p=p)


def _build_batch_inputs(
    active_states: Sequence[_TrajectoryState],
    tokenizer: OplmTokenizerFast,
    cfg: EvolveConfig,
    eff_max_len: int,
    device: torch.device,
) -> dict[str, torch.Tensor | None]:
    tok_batch = tokenize_and_pad(
        [st.seq for st in active_states],
        tokenizer,
        max_length=eff_max_len + 2,
    )
    input_ids = tok_batch["input_ids"].to(device=device, dtype=torch.long)
    attention_mask = tok_batch["attention_mask"].to(device=device, dtype=torch.long)
    bsz, width = input_ids.shape
    attn_f = attention_mask.to(dtype=torch.float32)

    t_vals = torch.tensor([st.t_rem for st in active_states], dtype=torch.float32, device=device)
    evo_time = attn_f * t_vals.unsqueeze(1)

    locked_mask = torch.zeros((bsz, width), dtype=torch.long, device=device)
    for row_idx, st in enumerate(active_states):
        seq_len = len(st.seq)
        if seq_len > 0 and any(st.locked):
            locked_mask[row_idx, 1 : seq_len + 1] = torch.tensor(
                st.locked, dtype=torch.long, device=device
            )

    sub_budget: torch.Tensor | None = None
    has_sub_budget: torch.Tensor | None = None
    if cfg.sub_budget is not None:
        sub_vals = torch.tensor(
            [
                float(st.rem_sub_budget) if st.rem_sub_budget is not None else 0.0
                for st in active_states
            ],
            dtype=torch.float32,
            device=device,
        )
        sub_budget = attn_f * sub_vals.unsqueeze(1)
        has_sub_budget = attn_f

    indel_budget: torch.Tensor | None = None
    has_indel_budget: torch.Tensor | None = None
    if cfg.indel_budget is not None:
        indel_vals = torch.tensor(
            [
                float(st.rem_indel_budget) if st.rem_indel_budget is not None else 0.0
                for st in active_states
            ],
            dtype=torch.float32,
            device=device,
        )
        indel_budget = attn_f * indel_vals.unsqueeze(1)
        has_indel_budget = attn_f

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "evo_time": evo_time,
        "sub_budget": sub_budget,
        "has_sub_budget": has_sub_budget,
        "indel_budget": indel_budget,
        "has_indel_budget": has_indel_budget,
        "locked_mask": locked_mask,
    }


def _step_trajectory(
    state: _TrajectoryState,
    *,
    sub_r: np.ndarray,
    del_r: np.ndarray,
    ins_r: np.ndarray,
    sub_probs: np.ndarray,
    ins_probs: np.ndarray,
    cfg: EvolveConfig,
    eff_max_len: int,
    dt_floor: float,
) -> None:
    seq_len = len(state.seq)
    rng = state.rng

    sub_r = np.array(sub_r, dtype=np.float64, copy=True)
    del_r = np.array(del_r, dtype=np.float64, copy=True)
    ins_r = np.array(ins_r, dtype=np.float64, copy=True)

    locked_arr = np.asarray(state.locked, dtype=np.bool_)
    sub_r[locked_arr] = 0.0
    del_r[locked_arr] = 0.0

    # Slot i (0..L) sits immediately right of token i, with <bos>=0 and <eos>=L+1 unlocked.
    tok_lock = np.zeros(seq_len + 2, dtype=np.bool_)
    tok_lock[1 : seq_len + 1] = locked_arr
    if cfg.lock_flanking_indels:
        slot_locked = tok_lock[:-1] | tok_lock[1:]
    else:
        slot_locked = tok_lock[:-1] & tok_lock[1:]
    ins_r[slot_locked] = 0.0

    if cfg.indel_budget == 0.0:
        del_r.fill(0.0)
        ins_r.fill(0.0)
    if cfg.sub_budget == 0.0:
        sub_r.fill(0.0)

    if seq_len <= cfg.min_len:
        del_r.fill(0.0)
    if seq_len >= eff_max_len:
        ins_r.fill(0.0)

    max_ins_rate = float(ins_r.max()) if ins_r.size > 0 else 0.0
    dt_raw = min(
        cfg.dt_max,
        state.t_rem,
        _DT_ADAPTIVE_TARGET / (max_ins_rate + _DT_RATE_EPS),
    )
    dt = max(dt_raw, min(state.t_rem, dt_floor))
    if state.n_steps + 1 >= cfg.max_total_steps or (state.t_rem - dt) <= _T_REM_EPS:
        dt = state.t_rem

    total_leave = np.maximum(sub_r + del_r, 0.0)
    event_prob = -np.expm1(-total_leave * dt)
    u_leave = rng.random(seq_len)
    active_res = np.flatnonzero((total_leave > 0.0) & (u_leave < event_prob))

    del_positions: list[int] = []
    sub_actions: dict[int, str] = {}
    if active_res.size > 0:
        u_kind = rng.random(active_res.size)
        for pos_idx, u_val in zip(active_res.tolist(), u_kind.tolist(), strict=True):
            p_del = del_r[pos_idx] / total_leave[pos_idx]
            if u_val < p_del:
                del_positions.append(pos_idx)
            else:
                aa_idx = int(_draw_aa_indices(sub_probs[pos_idx], rng, size=1)[0])
                sub_actions[pos_idx] = EVO_AA_ORDER[aa_idx]
                state.sub_aa_counts[aa_idx] += 1

    lam_dt = np.maximum(ins_r * dt, 0.0)
    ins_counts = np.where(lam_dt > 0.0, rng.poisson(lam_dt), 0)

    # Enforce hard length floor (min_len) before capping insertions against eff_max_len.
    max_dels = max(0, seq_len - cfg.min_len)
    if len(del_positions) > max_dels:
        if max_dels == 0:
            del_positions = []
        else:
            keep = sorted(rng.choice(len(del_positions), size=max_dels, replace=False).tolist())
            del_positions = [del_positions[idx] for idx in keep]
    del_set = set(del_positions)

    len_after_del = seq_len - len(del_set)
    max_ins = max(0, eff_max_len - len_after_del)
    total_ins = int(ins_counts.sum())
    if total_ins > max_ins:
        if max_ins == 0:
            ins_counts.fill(0)
        else:
            expanded_slots = np.repeat(np.arange(seq_len + 1), ins_counts)
            kept_indices = rng.choice(len(expanded_slots), size=max_ins, replace=False)
            ins_counts = np.bincount(expanded_slots[kept_indices], minlength=seq_len + 1)

    slot_insertions: dict[int, list[str]] = {}
    for slot_idx in np.flatnonzero(ins_counts).tolist():
        count = int(ins_counts[slot_idx])
        aa_indices = _draw_aa_indices(ins_probs[slot_idx], rng, size=count)
        slot_insertions[slot_idx] = [EVO_AA_ORDER[int(idx)] for idx in aa_indices]

    new_chars: list[str] = []
    new_locked: list[bool] = []
    if 0 in slot_insertions:
        ins_zero = slot_insertions[0]
        new_chars.extend(ins_zero)
        new_locked.extend([False] * len(ins_zero))

    for pos_idx in range(seq_len):
        if pos_idx not in del_set:
            if pos_idx in sub_actions:
                new_chars.append(sub_actions[pos_idx])
                new_locked.append(False)
            else:
                new_chars.append(state.seq[pos_idx])
                new_locked.append(state.locked[pos_idx])
        slot_after = pos_idx + 1
        if slot_after in slot_insertions:
            ins_after = slot_insertions[slot_after]
            new_chars.extend(ins_after)
            new_locked.extend([False] * len(ins_after))

    new_seq = "".join(new_chars)
    new_len = len(new_seq)
    step_sub = len(sub_actions)
    step_del = len(del_set)
    step_ins = sum(len(chars) for chars in slot_insertions.values())

    state.seq = new_seq
    state.locked = new_locked
    state.n_sub += step_sub
    state.n_del += step_del
    state.n_ins += step_ins
    state.n_steps += 1
    state.t_rem = max(0.0, state.t_rem - dt)
    if state.n_steps >= cfg.max_total_steps:
        state.t_rem = 0.0

    if state.rem_sub_budget is not None:
        rem_sub_edits = max(0.0, state.rem_sub_budget * seq_len - step_sub)
        state.rem_sub_budget = rem_sub_edits / new_len
    if state.rem_indel_budget is not None:
        rem_indel_edits = max(0.0, state.rem_indel_budget * seq_len - (step_del + step_ins))
        state.rem_indel_budget = rem_indel_edits / new_len


def evolve_batch(
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    sequences: Sequence[str],
    cfg: EvolveConfig,
    *,
    locked_positions_list: Sequence[Sequence[int]] | None = None,
    device: torch.device | None = None,
) -> list[EvolveResult]:
    """Evolve a batch of sequences concurrently under adaptive tau-leaping.

    Batches all active trajectories into one padded model forward pass per step,
    retires finished trajectories dynamically, and preserves exact locked-residue
    indices across upstream and downstream indels.
    """
    if not sequences:
        if locked_positions_list is not None and len(locked_positions_list) != 0:
            raise ValueError(
                f"locked_positions_list length {len(locked_positions_list)} != len(sequences) 0."
            )
        return []

    if locked_positions_list is None:
        resolved_locks: list[Sequence[int]] = [() for _ in sequences]
    else:
        if len(locked_positions_list) != len(sequences):
            raise ValueError(
                f"locked_positions_list length {len(locked_positions_list)} != "
                f"len(sequences) {len(sequences)}."
            )
        resolved_locks = list(locked_positions_list)

    if not getattr(model.config, "evo_enabled", False):
        raise ValueError("evolve_batch requires evo_enabled=True on model.config.")

    eff_max_len = _effective_max_len(model, cfg)
    resolved_device = _resolve_device(model, device)

    if cfg.seed is None:
        rngs = [np.random.default_rng() for _ in sequences]
    else:
        children = np.random.SeedSequence(cfg.seed).spawn(len(sequences))
        rngs = [np.random.default_rng(child) for child in children]

    states: list[_TrajectoryState] = []
    for seq_idx, (seq, lock_positions, rng) in enumerate(
        zip(sequences, resolved_locks, rngs, strict=True)
    ):
        if not seq:
            raise ValueError(f"Sequence at index {seq_idx} must not be empty.")
        if len(seq) > eff_max_len:
            raise ValueError(
                f"Sequence at index {seq_idx} has length {len(seq)} > "
                f"effective max_len {eff_max_len}."
            )
        locked = [False] * len(seq)
        for pos in lock_positions:
            if pos < 0 or pos >= len(seq):
                raise ValueError(
                    f"Locked position {pos} out of bounds [0, {len(seq)}) at index {seq_idx}."
                )
            locked[pos] = True
        states.append(
            _TrajectoryState(
                seq=seq,
                locked=locked,
                t_rem=float(cfg.target_t),
                rem_sub_budget=cfg.sub_budget,
                rem_indel_budget=cfg.indel_budget,
                rng=rng,
            )
        )

    if cfg.target_t == 0.0:
        return [st.to_result() for st in states]

    dt_floor = cfg.target_t / cfg.max_total_steps
    active_indices = [idx for idx, st in enumerate(states) if not st.is_done(cfg.max_total_steps)]

    while active_indices:
        active_states = [states[idx] for idx in active_indices]
        fwd_inputs = _build_batch_inputs(
            active_states, tokenizer, cfg, eff_max_len, resolved_device
        )

        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if resolved_device.type == "cuda" and torch.cuda.is_bf16_supported()
            else contextlib.nullcontext()
        )
        with torch.inference_mode():
            with autocast_ctx:
                outputs = model(
                    input_ids=fwd_inputs["input_ids"],
                    attention_mask=fwd_inputs["attention_mask"],
                    evo_time=fwd_inputs["evo_time"],
                    sub_budget=fwd_inputs["sub_budget"],
                    has_sub_budget=fwd_inputs["has_sub_budget"],
                    indel_budget=fwd_inputs["indel_budget"],
                    has_indel_budget=fwd_inputs["has_indel_budget"],
                    locked_mask=fwd_inputs["locked_mask"],
                    return_evo_rates=True,
                )
            rates = _extract_evo_rates(outputs)
            inv_temp = 1.0 / cfg.temperature
            sub_probs_t = torch.softmax(rates.sub_log_probs * inv_temp, dim=-1)
            ins_probs_t = torch.softmax(rates.ins_log_probs * inv_temp, dim=-1)

        sub_rates_np = rates.sub_rate.detach().cpu().numpy()
        del_rates_np = rates.del_rate.detach().cpu().numpy()
        ins_rates_np = rates.ins_rate.detach().cpu().numpy()
        sub_probs_np = sub_probs_t.detach().cpu().numpy()
        ins_probs_np = ins_probs_t.detach().cpu().numpy()

        next_active: list[int] = []
        for row_idx, traj_idx in enumerate(active_indices):
            st = states[traj_idx]
            seq_len = len(st.seq)
            _step_trajectory(
                st,
                sub_r=sub_rates_np[row_idx, 1 : seq_len + 1],
                del_r=del_rates_np[row_idx, 1 : seq_len + 1],
                ins_r=ins_rates_np[row_idx, 0 : seq_len + 1],
                sub_probs=sub_probs_np[row_idx, 1 : seq_len + 1],
                ins_probs=ins_probs_np[row_idx, 0 : seq_len + 1],
                cfg=cfg,
                eff_max_len=eff_max_len,
                dt_floor=dt_floor,
            )
            if not st.is_done(cfg.max_total_steps):
                next_active.append(traj_idx)
        active_indices = next_active

    return [st.to_result() for st in states]


def evolve_sequence(
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    sequence: str,
    cfg: EvolveConfig,
    *,
    locked_positions: Sequence[int] = (),
    device: torch.device | None = None,
) -> EvolveResult:
    """Evolve a single protein sequence to evolutionary time ``cfg.target_t``."""
    return evolve_batch(
        model,
        tokenizer,
        [sequence],
        cfg,
        locked_positions_list=[locked_positions],
        device=device,
    )[0]
