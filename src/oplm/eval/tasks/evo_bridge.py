"""In-training Layer 2 evolutionary bridge evaluation task (Tier 1).

Evaluates held-out Layer 2 Parquet shards (single file, directory, or nested
``{short,medium,deep}/shard-*.parquet`` tree) on a fixed deterministic seed and
reports Bregman loss breakdowns, rate calibration, Mode 1a budget MAE, and
Chapman-Kolmogorov (0.6 vs 2 x 0.3) rollout consistency metrics.
"""

from __future__ import annotations

import contextlib
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pyarrow.parquet as pq
import torch

from oplm.data import get_tokenizer
from oplm.data.sequence.collate import tokenize_and_pad
from oplm.eval.registry import register_eval_task
from oplm.eval.tasks.base import EvalTask
from oplm.eval.tasks.variant_scoring import gather_objects, resolved_max_position_embeddings
from oplm.evo.bridge import BridgeSample, sample_evo_bridge
from oplm.evo.data import collate_evo_batch
from oplm.evo.sampler import EvolveConfig, evolve_batch
from oplm.model.evo_modules import EVO_AA_ORDER, EvoRateOutputs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from accelerate import Accelerator

    from oplm.config import EvalDatasetEntry, OplmConfig
    from oplm.model import OplmForMaskedLM, OplmTokenizerFast

logger = logging.getLogger(__name__)

_PARQUET_SUFFIXES = frozenset({".parquet", ".parq", ".pq"})
_REQUIRED_PAIR_COLUMNS = ("seq_a", "seq_b", "cigar", "distance_t")
_MIN_T_REM = 1e-6
_MIN_RATE = 1e-12
_SHORT_MAX_T = 0.20
_MEDIUM_MAX_T = 0.70


@dataclass(frozen=True)
class EvoBridgeTaskConfig:
    """Typed ``evo_bridge`` eval knobs parsed from ``EvalDatasetEntry.extra``."""

    seed: int = 42
    max_pairs: int | None = None
    batch_size: int = 32
    ck_num_sequences: int = 256
    ck_dt_max: float = 0.05

    @classmethod
    def from_extra(cls, extra: dict[str, Any]) -> EvoBridgeTaskConfig:
        """Build and validate ``EvoBridgeTaskConfig`` from ``extra``."""
        for key in ("seed", "max_pairs", "batch_size", "ck_num_sequences"):
            if key in extra and extra[key] is not None and isinstance(extra[key], bool):
                raise ValueError(f"evo_bridge {key!r} must be an integer, got bool")

        raw_max_pairs = extra.get("max_pairs")
        cfg = cls(
            seed=int(extra.get("seed", 42)),
            max_pairs=int(raw_max_pairs) if raw_max_pairs is not None else None,
            batch_size=int(extra.get("batch_size", 32)),
            ck_num_sequences=int(extra.get("ck_num_sequences", 256)),
            ck_dt_max=float(extra.get("ck_dt_max", 0.05)),
        )
        if cfg.seed < 0:
            raise ValueError(f"evo_bridge 'seed' must be >= 0, got {cfg.seed}")
        if cfg.max_pairs is not None and cfg.max_pairs < 0:
            raise ValueError(f"evo_bridge 'max_pairs' must be >= 0, got {cfg.max_pairs}")
        if not 1 <= cfg.batch_size <= 1024:
            raise ValueError(f"evo_bridge 'batch_size' must be in [1, 1024], got {cfg.batch_size}")
        if cfg.ck_num_sequences < 0:
            raise ValueError(
                f"evo_bridge 'ck_num_sequences' must be >= 0, got {cfg.ck_num_sequences}"
            )
        if not math.isfinite(cfg.ck_dt_max) or cfg.ck_dt_max <= 0.0:
            raise ValueError(f"evo_bridge 'ck_dt_max' must be finite and > 0, got {cfg.ck_dt_max}")
        return cfg


def _discover_pair_shards(path: Path) -> list[Path]:
    """Discover Parquet shards recursively (supports nested short/medium/deep trees)."""
    if path.is_file():
        if path.suffix.lower() not in _PARQUET_SUFFIXES:
            raise FileNotFoundError(f"expected a parquet file or directory of shards, got {path}")
        return [path]
    if path.is_dir():
        shards = sorted(
            p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in _PARQUET_SUFFIXES
        )
        if not shards:
            raise FileNotFoundError(f"no parquet shards found under directory {path}")
        return shards
    raise FileNotFoundError(f"evo_bridge path not found: {path}")


def _load_pair_rows(
    path: Path,
    *,
    max_pairs: int | None,
    seed: int,
) -> list[tuple[str, str, str, float]]:
    """Deterministically load Layer 2 pairs (seq_a, seq_b, cigar, distance_t)."""
    if max_pairs == 0:
        return []
    shards = _discover_pair_shards(path)
    shard_counts: list[int] = []
    for shard in shards:
        pf = pq.ParquetFile(shard)
        schema_names = set(pf.schema_arrow.names)
        missing = [c for c in _REQUIRED_PAIR_COLUMNS if c not in schema_names]
        if missing:
            raise ValueError(f"evo_bridge shard {shard} missing required columns {missing}")
        shard_counts.append(pf.metadata.num_rows)

    total_rows = sum(shard_counts)
    if total_rows == 0:
        return []

    selected: set[int] | None = None
    if max_pairs is not None and total_rows > max_pairs:
        rng = np.random.default_rng(seed)
        selected = set(rng.choice(total_rows, size=max_pairs, replace=False).tolist())

    rows: list[tuple[str, str, str, float]] = []
    global_offset = 0
    columns = list(_REQUIRED_PAIR_COLUMNS)
    for shard, n_rows in zip(shards, shard_counts, strict=True):
        if selected is not None:
            local_needed = {
                idx - global_offset
                for idx in range(global_offset, global_offset + n_rows)
                if idx in selected
            }
            if not local_needed:
                global_offset += n_rows
                continue
        else:
            local_needed = None

        pf = pq.ParquetFile(shard)
        rg_offset = 0
        for rg_idx in range(pf.metadata.num_row_groups):
            rg_rows = pf.metadata.row_group(rg_idx).num_rows
            if rg_rows == 0:
                continue
            if local_needed is not None and not any(
                (rg_offset + i) in local_needed for i in range(rg_rows)
            ):
                rg_offset += rg_rows
                continue
            table = pf.read_row_group(rg_idx, columns=columns)
            seq_a_list = table.column("seq_a").to_pylist()
            seq_b_list = table.column("seq_b").to_pylist()
            cigar_list = table.column("cigar").to_pylist()
            dist_list = table.column("distance_t").to_pylist()
            for i in range(rg_rows):
                if local_needed is not None and (rg_offset + i) not in local_needed:
                    continue
                seq_a = seq_a_list[i]
                seq_b = seq_b_list[i]
                cigar = cigar_list[i]
                dist_t = dist_list[i]
                if seq_a is None or seq_b is None or cigar is None:
                    raise ValueError(
                        f"{shard} row {rg_offset + i}: null value in required pair column"
                    )
                if dist_t is None:
                    continue
                dist_val = float(dist_t)
                if not math.isfinite(dist_val) or dist_val < 0.0:
                    continue
                rows.append((str(seq_a), str(seq_b), str(cigar), dist_val))
            rg_offset += rg_rows
        global_offset += n_rows
    return rows


def _extract_evo_rates(output: Any) -> EvoRateOutputs:
    evo_rates = (
        output["evo_rates"] if isinstance(output, dict) else getattr(output, "evo_rates", None)
    )
    if evo_rates is None:
        raise RuntimeError("OplmForMaskedLM returned evo_rates=None when return_evo_rates=True.")
    return evo_rates


def _flat_indices(indices: torch.Tensor | None, width: int, device: torch.device) -> torch.Tensor:
    if indices is None or indices.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    idx = indices.to(device=device, dtype=torch.long)
    if idx.ndim == 2 and idx.shape[1] == 2:
        return idx[:, 0] * width + idx[:, 1]
    return idx.reshape(-1)


def _compute_batch_stats(
    rates: EvoRateOutputs,
    batch: dict[str, Any],
    samples: Sequence[BridgeSample],
) -> dict[str, float | int]:
    """Compute exact per-sequence sums and scalar counts for one eval batch."""
    sub_rate = rates.sub_rate.float()
    sub_log_probs = rates.sub_log_probs.float()
    del_rate = rates.del_rate.float()
    ins_rate = rates.ins_rate.float()
    ins_log_probs = rates.ins_log_probs.float()

    _, width = sub_rate.shape
    device = sub_rate.device

    res_mask = batch["res_mask"].to(device=device, dtype=torch.bool)
    slot_mask = batch["slot_mask"].to(device=device, dtype=torch.bool)
    locked_mask = batch["locked_mask"].to(device=device, dtype=torch.bool)
    slot_locked = batch["slot_locked"].to(device=device, dtype=torch.bool)
    evo_time = batch["evo_time"].to(device=device, dtype=torch.float32)

    unlocked_res = res_mask & ~locked_mask
    unlocked_slot = slot_mask & ~slot_locked

    seq_idx = batch["seq_idx"].to(device=device, dtype=torch.long)
    seq_lengths = batch["seq_lengths"].to(device=device, dtype=torch.float32).clamp(min=1.0)
    num_seqs = int(seq_lengths.numel())
    seq_distance_t = batch["seq_distance_t"].to(device=device, dtype=torch.float32).reshape(-1)

    flat_seq_idx = seq_idx.reshape(-1)
    flat_t = evo_time.reshape(-1).clamp(min=_MIN_T_REM)
    flat_sub_rate = sub_rate.reshape(-1).clamp(min=_MIN_RATE)
    flat_del_rate = del_rate.reshape(-1).clamp(min=_MIN_RATE)
    flat_ins_rate = ins_rate.reshape(-1).clamp(min=_MIN_RATE)

    res_pos = unlocked_res.reshape(-1) & (flat_seq_idx >= 0)
    slot_pos = unlocked_slot.reshape(-1) & (flat_seq_idx >= 0)

    res_seqs = flat_seq_idx[res_pos]
    t_res = flat_t[res_pos]
    int_sub_seq = sub_rate.new_zeros((num_seqs,)).index_add(
        0, res_seqs, t_res * flat_sub_rate[res_pos]
    )
    int_del_seq = del_rate.new_zeros((num_seqs,)).index_add(
        0, res_seqs, t_res * flat_del_rate[res_pos]
    )

    slot_seqs = flat_seq_idx[slot_pos]
    t_slot = flat_t[slot_pos]
    int_ins_seq = ins_rate.new_zeros((num_seqs,)).index_add(
        0, slot_seqs, t_slot * flat_ins_rate[slot_pos]
    )

    sub_idx = _flat_indices(batch.get("sub_indices"), width, device)
    del_idx = _flat_indices(batch.get("del_indices"), width, device)
    ins_idx = _flat_indices(batch.get("ins_indices"), width, device)

    if sub_idx.numel() > 0:
        sub_seqs = flat_seq_idx[sub_idx]
        sub_targets = batch["sub_targets"].to(device=device, dtype=torch.long).reshape(-1)
        q_sub_lp = sub_log_probs.reshape(-1, sub_log_probs.shape[-1])[sub_idx, sub_targets]
        term_sub = -(torch.log(flat_t[sub_idx] * flat_sub_rate[sub_idx]) + q_sub_lp)
        pos_sub_seq = sub_rate.new_zeros((num_seqs,)).index_add(0, sub_seqs, term_sub)
    else:
        pos_sub_seq = sub_rate.new_zeros((num_seqs,))

    if del_idx.numel() > 0:
        del_seqs = flat_seq_idx[del_idx]
        term_del = -torch.log(flat_t[del_idx] * flat_del_rate[del_idx])
        pos_del_seq = del_rate.new_zeros((num_seqs,)).index_add(0, del_seqs, term_del)
    else:
        pos_del_seq = del_rate.new_zeros((num_seqs,))

    obs_ins_count = 0
    if ins_idx.numel() > 0:
        ins_seqs = flat_seq_idx[ins_idx]
        ins_counts = batch["ins_counts"].to(device=device, dtype=torch.float32).reshape(-1)
        ins_targets = batch["ins_targets"].to(device=device, dtype=torch.long).reshape(-1)
        q_ins_lp = ins_log_probs.reshape(-1, ins_log_probs.shape[-1])[ins_idx, ins_targets]
        term_ins = -(ins_counts * torch.log(flat_t[ins_idx] * flat_ins_rate[ins_idx]) + q_ins_lp)
        pos_ins_seq = ins_rate.new_zeros((num_seqs,)).index_add(0, ins_seqs, term_ins)
        obs_ins_count = int(ins_counts.sum().item())
    else:
        pos_ins_seq = ins_rate.new_zeros((num_seqs,))

    inv_len = 1.0 / seq_lengths
    loss_sub_seq = (int_sub_seq + pos_sub_seq) * inv_len
    loss_del_seq = (int_del_seq + pos_del_seq) * inv_len
    loss_ins_seq = (int_ins_seq + pos_ins_seq) * inv_len
    loss_seq = loss_sub_seq + loss_del_seq + loss_ins_seq

    short_mask = seq_distance_t <= _SHORT_MAX_T
    medium_mask = (seq_distance_t > _SHORT_MAX_T) & (seq_distance_t <= _MEDIUM_MAX_T)
    deep_mask = seq_distance_t > _MEDIUM_MAX_T

    pred_sub_budgets = (int_sub_seq * inv_len).detach().cpu().tolist()
    pred_indel_budgets = ((int_del_seq + int_ins_seq) * inv_len).detach().cpu().tolist()
    mode1a_err_sum = 0.0
    mode1a_count = 0
    for idx, sample in enumerate(samples):
        if sample.has_sub_budget and sample.has_indel_budget:
            mode1a_err_sum += abs(float(pred_sub_budgets[idx]) - sample.sub_budget)
            mode1a_err_sum += abs(float(pred_indel_budgets[idx]) - sample.indel_budget)
            mode1a_count += 1

    return {
        "loss_sum": float(loss_seq.sum().item()),
        "loss_sub_sum": float(loss_sub_seq.sum().item()),
        "loss_del_sum": float(loss_del_seq.sum().item()),
        "loss_ins_sum": float(loss_ins_seq.sum().item()),
        "seq_count": num_seqs,
        "short_sum": float(loss_seq[short_mask].sum().item()) if bool(short_mask.any()) else 0.0,
        "short_count": int(short_mask.sum().item()),
        "medium_sum": (
            float(loss_seq[medium_mask].sum().item()) if bool(medium_mask.any()) else 0.0
        ),
        "medium_count": int(medium_mask.sum().item()),
        "deep_sum": float(loss_seq[deep_mask].sum().item()) if bool(deep_mask.any()) else 0.0,
        "deep_count": int(deep_mask.sum().item()),
        "total_del_rate": float(flat_del_rate[res_pos].sum().item())
        if bool(res_pos.any())
        else 0.0,
        "total_ins_rate": (
            float(flat_ins_rate[slot_pos].sum().item()) if bool(slot_pos.any()) else 0.0
        ),
        "pred_events": float((int_sub_seq + int_del_seq + int_ins_seq).sum().item()),
        "obs_events": float(sub_idx.numel() + del_idx.numel() + obs_ins_count),
        "mode1a_err_sum": mode1a_err_sum,
        "mode1a_count": mode1a_count,
    }


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (nats) between non-negative vectors ``p`` and ``q``."""
    p_sum = float(p.sum())
    q_sum = float(q.sum())
    p_norm = (p / p_sum) if p_sum > 0.0 else np.full_like(p, 1.0 / len(p))
    q_norm = (q / q_sum) if q_sum > 0.0 else np.full_like(q, 1.0 / len(q))
    mid = 0.5 * (p_norm + q_norm)
    div = 0.0
    for arr in (p_norm, q_norm):
        mask = arr > 0.0
        div += 0.5 * float(np.sum(arr[mask] * np.log(arr[mask] / mid[mask])))
    return max(0.0, div)


def _forward_mode1b_rates(
    sequences: Sequence[str],
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    device: torch.device,
    *,
    t_val: float,
    max_pos: int,
) -> EvoRateOutputs:
    """Run one batched Mode 1b forward pass at ``evo_time == t_val``."""
    tok_batch = tokenize_and_pad(sequences, tokenizer, max_length=max_pos)
    input_ids = tok_batch["input_ids"].to(device=device, dtype=torch.long)
    attention_mask = tok_batch["attention_mask"].to(device=device, dtype=torch.long)
    evo_time = attention_mask.to(dtype=torch.float32) * float(t_val)
    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else contextlib.nullcontext()
    )
    with torch.inference_mode(), autocast_ctx:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            evo_time=evo_time,
            sub_budget=None,
            has_sub_budget=None,
            indel_budget=None,
            has_indel_budget=None,
            locked_mask=None,
            return_evo_rates=True,
        )
    return _extract_evo_rates(outputs)


@register_eval_task("evo_bridge")
class EvoBridgeEvalTask(EvalTask["OplmForMaskedLM"]):
    """Held-out Layer 2 bridge, calibration, budget, and Chapman-Kolmogorov evaluation."""

    default_metrics: ClassVar[list[str]] = [
        "loss",
        "loss_short",
        "loss_medium",
        "loss_deep",
        "loss_sub",
        "loss_del",
        "loss_ins",
        "ins_del_ratio",
        "rate_calibration_ratio",
        "mode1a_budget_mae",
        "ck_consistency_jsd",
        "ck_rate_error",
    ]

    def __init__(self, entry: EvalDatasetEntry, cfg: OplmConfig) -> None:
        super().__init__(entry, cfg)
        self.tcfg = EvoBridgeTaskConfig.from_extra(entry.extra)
        self._pairs: list[tuple[str, str, str, float]] | None = None
        self._tokenizer: OplmTokenizerFast | None = None

    def _run_bridge_batches(
        self,
        indexed_pairs: Sequence[tuple[int, tuple[str, str, str, float]]],
        model: OplmForMaskedLM,
        tokenizer: OplmTokenizerFast,
        device: torch.device,
        *,
        max_pos: int,
        t_min: float,
        seed_tag: int,
        p_drop_budget: float = 0.50,
        p_indel_only_budget: float = 0.15,
        p_lock: float = 0.50,
    ) -> dict[str, float | int]:
        max_seq_len = max_pos - 2
        totals: dict[str, float | int] = {
            "loss_sum": 0.0,
            "loss_sub_sum": 0.0,
            "loss_del_sum": 0.0,
            "loss_ins_sum": 0.0,
            "seq_count": 0,
            "short_sum": 0.0,
            "short_count": 0,
            "medium_sum": 0.0,
            "medium_count": 0,
            "deep_sum": 0.0,
            "deep_count": 0,
            "total_del_rate": 0.0,
            "total_ins_rate": 0.0,
            "pred_events": 0.0,
            "obs_events": 0.0,
            "mode1a_err_sum": 0.0,
            "mode1a_count": 0,
        }

        samples: list[BridgeSample] = []
        for pair_idx, (seq_a, seq_b, cigar, distance_t) in indexed_pairs:
            if not seq_a or not seq_b or (len(seq_a) > max_seq_len and len(seq_b) > max_seq_len):
                continue
            pair_rng = np.random.default_rng(
                np.random.SeedSequence([self.tcfg.seed, seed_tag, pair_idx])
            )
            samples.append(
                sample_evo_bridge(
                    seq_a,
                    seq_b,
                    cigar,
                    distance_t,
                    rng=pair_rng,
                    max_seq_len=max_seq_len,
                    t_min=t_min,
                    p_drop_budget=p_drop_budget,
                    p_indel_only_budget=p_indel_only_budget,
                    p_lock=p_lock,
                )
            )

        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else contextlib.nullcontext()
        )
        for start in range(0, len(samples), self.tcfg.batch_size):
            chunk = samples[start : start + self.tcfg.batch_size]
            batch = collate_evo_batch(chunk, tokenizer, max_len=max_pos, pack=False)
            with torch.inference_mode():
                with autocast_ctx:
                    outputs = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                        evo_time=batch["evo_time"].to(device),
                        sub_budget=batch["sub_budget"].to(device),
                        has_sub_budget=batch["has_sub_budget"].to(device),
                        indel_budget=batch["indel_budget"].to(device),
                        has_indel_budget=batch["has_indel_budget"].to(device),
                        locked_mask=batch["locked_mask"].to(device),
                        return_evo_rates=True,
                    )
                rates = _extract_evo_rates(outputs)
                stats = _compute_batch_stats(rates, batch, chunk)
            for key, val in stats.items():
                totals[key] = totals[key] + val
        return totals

    def _run_ck_rollout(
        self,
        ck_seqs: Sequence[str],
        model: OplmForMaskedLM,
        tokenizer: OplmTokenizerFast,
        device: torch.device,
        *,
        max_pos: int,
        rank: int,
    ) -> dict[str, Any]:
        max_seq_len = max_pos - 2
        n_aa = len(EVO_AA_ORDER)
        sum_r_direct = 0.0
        sum_r_rollout = 0.0
        mass_direct = np.zeros(n_aa, dtype=np.float64)
        mass_rollout = np.zeros(n_aa, dtype=np.float64)
        ck_count = 0

        for chunk_idx, start in enumerate(range(0, len(ck_seqs), self.tcfg.batch_size)):
            chunk = ck_seqs[start : start + self.tcfg.batch_size]
            rates_06 = _forward_mode1b_rates(
                chunk, model, tokenizer, device, t_val=0.6, max_pos=max_pos
            )
            for row_idx, seq_0 in enumerate(chunk):
                l_0 = len(seq_0)
                sub_r = rates_06.sub_rate[row_idx, 1 : l_0 + 1].float()
                del_r = rates_06.del_rate[row_idx, 1 : l_0 + 1].float()
                ins_r = rates_06.ins_rate[row_idx, 0 : l_0 + 1].float()
                sub_p = rates_06.sub_log_probs[row_idx, 1 : l_0 + 1].float().exp()
                total_r = float((sub_r.sum() + del_r.sum() + ins_r.sum()).item())
                sum_r_direct += 0.6 * total_r / l_0
                mass_direct += (0.6 * (sub_r.unsqueeze(-1) * sub_p).sum(dim=0)).cpu().numpy()

            evo_cfg = EvolveConfig(
                target_t=0.3,
                dt_max=self.tcfg.ck_dt_max,
                max_len=max_seq_len,
                min_len=1,
                seed=self.tcfg.seed + rank * 100_000 + chunk_idx,
            )
            evolved = evolve_batch(model, tokenizer, chunk, evo_cfg, device=device)
            mid_seqs = [res.sequence for res in evolved]
            rates_03 = _forward_mode1b_rates(
                mid_seqs, model, tokenizer, device, t_val=0.3, max_pos=max_pos
            )
            for row_idx, (seq_0, res) in enumerate(zip(chunk, evolved, strict=True)):
                l_0 = len(seq_0)
                l_1 = len(res.sequence)
                step1_edits = float(res.n_sub + res.n_ins + res.n_del)
                if res.sub_aa_counts:
                    if len(res.sub_aa_counts) != n_aa:
                        raise ValueError(
                            f"Expected length-{n_aa} EvolveResult.sub_aa_counts; "
                            f"got {len(res.sub_aa_counts)}."
                        )
                    mass_rollout += np.asarray(res.sub_aa_counts, dtype=np.float64)

                sub_r2 = rates_03.sub_rate[row_idx, 1 : l_1 + 1].float()
                del_r2 = rates_03.del_rate[row_idx, 1 : l_1 + 1].float()
                ins_r2 = rates_03.ins_rate[row_idx, 0 : l_1 + 1].float()
                sub_p2 = rates_03.sub_log_probs[row_idx, 1 : l_1 + 1].float().exp()
                step2_edits = 0.3 * float((sub_r2.sum() + del_r2.sum() + ins_r2.sum()).item())
                sum_r_rollout += (step1_edits + step2_edits) / l_0
                mass_rollout += (0.3 * (sub_r2.unsqueeze(-1) * sub_p2).sum(dim=0)).cpu().numpy()

            ck_count += len(chunk)

        return {
            "sum_r_direct": sum_r_direct,
            "sum_r_rollout": sum_r_rollout,
            "mass_direct": mass_direct.tolist(),
            "mass_rollout": mass_rollout.tolist(),
            "ck_count": ck_count,
        }

    def evaluate(
        self,
        model: OplmForMaskedLM,
        accelerator: Accelerator,
    ) -> dict[str, float]:
        """Evaluate held-out Layer 2 pairs and return exact global metrics."""
        if not getattr(model.config, "evo_enabled", False):
            raise ValueError("evo_bridge eval task requires model.config.evo_enabled=True.")

        if self._pairs is None:
            self._pairs = _load_pair_rows(
                Path(self.path),
                max_pairs=self.tcfg.max_pairs,
                seed=self.tcfg.seed,
            )
        if self._tokenizer is None:
            self._tokenizer = get_tokenizer()

        if not self._pairs:
            logger.warning("No Layer 2 pairs loaded from %s", self.path)
            return {m: 0.0 for m in self.metrics}

        max_pos = resolved_max_position_embeddings(self.cfg.model.max_position_embeddings, model)
        max_seq_len = max_pos - 2
        t_min = float(getattr(model.config, "evo_t_min", 0.005))

        rank = accelerator.process_index
        world_size = accelerator.num_processes
        device = accelerator.device

        indexed_pairs = [(idx, pair) for idx, pair in enumerate(self._pairs)]
        rank_pairs = indexed_pairs[rank::world_size]

        local_stats = self._run_bridge_batches(
            rank_pairs,
            model,
            self._tokenizer,
            device,
            max_pos=max_pos,
            t_min=t_min,
            seed_tag=0,
        )
        gathered_stats = gather_objects([local_stats], accelerator)
        global_stats: dict[str, float] = {k: 0.0 for k in local_stats}
        for rank_dict in gathered_stats:
            for key, val in rank_dict.items():
                global_stats[key] += float(val)

        if "mode1a_budget_mae" in self.metrics and global_stats["mode1a_count"] == 0.0:
            local_m1a = self._run_bridge_batches(
                rank_pairs,
                model,
                self._tokenizer,
                device,
                max_pos=max_pos,
                t_min=t_min,
                seed_tag=1,
                p_drop_budget=0.0,
                p_indel_only_budget=0.0,
                p_lock=0.0,
            )
            gathered_m1a = gather_objects([local_m1a], accelerator)
            global_stats["mode1a_err_sum"] = sum(float(d["mode1a_err_sum"]) for d in gathered_m1a)
            global_stats["mode1a_count"] = sum(float(d["mode1a_count"]) for d in gathered_m1a)

        seq_count = global_stats["seq_count"]
        short_count = global_stats["short_count"]
        medium_count = global_stats["medium_count"]
        deep_count = global_stats["deep_count"]
        mode1a_count = global_stats["mode1a_count"]

        results: dict[str, float] = {
            "loss": global_stats["loss_sum"] / seq_count if seq_count > 0.0 else 0.0,
            "loss_short": global_stats["short_sum"] / short_count if short_count > 0.0 else 0.0,
            "loss_medium": global_stats["medium_sum"] / medium_count if medium_count > 0.0 else 0.0,
            "loss_deep": global_stats["deep_sum"] / deep_count if deep_count > 0.0 else 0.0,
            "loss_sub": global_stats["loss_sub_sum"] / seq_count if seq_count > 0.0 else 0.0,
            "loss_del": global_stats["loss_del_sum"] / seq_count if seq_count > 0.0 else 0.0,
            "loss_ins": global_stats["loss_ins_sum"] / seq_count if seq_count > 0.0 else 0.0,
            "ins_del_ratio": (
                global_stats["total_ins_rate"] / global_stats["total_del_rate"]
                if global_stats["total_del_rate"] > 0.0
                else 0.0
            ),
            "rate_calibration_ratio": (
                global_stats["pred_events"] / global_stats["obs_events"]
                if global_stats["obs_events"] > 0.0
                else 0.0
            ),
            "mode1a_budget_mae": (
                global_stats["mode1a_err_sum"] / (2.0 * mode1a_count) if mode1a_count > 0.0 else 0.0
            ),
        }

        if "ck_consistency_jsd" in self.metrics or "ck_rate_error" in self.metrics:
            unique_seqs = list(
                dict.fromkeys(
                    seq_a for seq_a, _, _, _ in self._pairs if 1 <= len(seq_a) <= max_seq_len
                )
            )
            if self.tcfg.ck_num_sequences == 0 or not unique_seqs:
                results["ck_consistency_jsd"] = 0.0
                results["ck_rate_error"] = 0.0
            else:
                if len(unique_seqs) > self.tcfg.ck_num_sequences:
                    ck_rng = np.random.default_rng(self.tcfg.seed)
                    chosen = sorted(
                        ck_rng.choice(
                            len(unique_seqs), size=self.tcfg.ck_num_sequences, replace=False
                        ).tolist()
                    )
                    unique_seqs = [unique_seqs[i] for i in chosen]

                rank_ck = unique_seqs[rank::world_size]
                local_ck = self._run_ck_rollout(
                    rank_ck,
                    model,
                    self._tokenizer,
                    device,
                    max_pos=max_pos,
                    rank=rank,
                )
                gathered_ck = gather_objects([local_ck], accelerator)
                total_ck = sum(int(d["ck_count"]) for d in gathered_ck)
                if total_ck == 0:
                    results["ck_consistency_jsd"] = 0.0
                    results["ck_rate_error"] = 0.0
                else:
                    tot_direct = sum(float(d["sum_r_direct"]) for d in gathered_ck)
                    tot_rollout = sum(float(d["sum_r_rollout"]) for d in gathered_ck)
                    tot_mass_d = np.sum(
                        [np.asarray(d["mass_direct"], dtype=np.float64) for d in gathered_ck],
                        axis=0,
                    )
                    tot_mass_r = np.sum(
                        [np.asarray(d["mass_rollout"], dtype=np.float64) for d in gathered_ck],
                        axis=0,
                    )
                    results["ck_rate_error"] = abs(tot_direct - tot_rollout) / total_ck
                    results["ck_consistency_jsd"] = _jsd(tot_mass_d, tot_mass_r)

        return {k: v for k, v in results.items() if k in self.metrics}
