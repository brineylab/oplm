"""Exact time-scaled CTMC Bregman loss for OPLM.evo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping

    from oplm.model.evo_modules import EvoRateOutputs

__all__ = ["EvoLossBreakdown", "compute_evo_bregman_loss"]

_MIN_T_REM = 1e-6
_MIN_RATE = 1e-12
_SHORT_MAX_T = 0.20
_MEDIUM_MAX_T = 0.70


@dataclass
class EvoLossBreakdown:
    """Loss tensor and detached diagnostic scalars from :func:`compute_evo_bregman_loss`."""

    loss: torch.Tensor
    metrics: dict[str, float]


def _flat_indices(indices: torch.Tensor | None, width: int, device: torch.device) -> torch.Tensor:
    if indices is None or indices.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    idx = indices.to(device=device, dtype=torch.long)
    if idx.ndim == 2 and idx.shape[1] == 2:
        return idx[:, 0] * width + idx[:, 1]
    return idx.reshape(-1)


def compute_evo_bregman_loss(
    rates: EvoRateOutputs,
    batch: Mapping[str, Any],
) -> EvoLossBreakdown:
    """Compute exact time-scaled CTMC Bregman divergence in ``fp32``.

    Normalizes each sequence by ``1 / L_u`` before averaging across the batch so
    packed and unpacked batches yield identical per-sequence losses. Strictly
    masks ``<bos>`` out of substitution/deletion rates, ``<eos>`` and pads out of
    all events, ``locked_mask`` out of substitution/deletion rates, and
    ``slot_locked`` out of insertion rates.
    """
    sub_rate = rates.sub_rate.float()
    sub_log_probs = rates.sub_log_probs.float()
    del_rate = rates.del_rate.float()
    ins_rate = rates.ins_rate.float()
    ins_log_probs = rates.ins_log_probs.float()

    batch_rows, width = sub_rate.shape
    device = sub_rate.device

    res_mask = batch["res_mask"].to(device=device, dtype=torch.bool)
    slot_mask = batch["slot_mask"].to(device=device, dtype=torch.bool)
    locked_mask = (
        batch["locked_mask"].to(device=device, dtype=torch.bool)
        if "locked_mask" in batch and batch["locked_mask"] is not None
        else torch.zeros_like(res_mask)
    )
    slot_locked = (
        batch["slot_locked"].to(device=device, dtype=torch.bool)
        if "slot_locked" in batch and batch["slot_locked"] is not None
        else torch.zeros_like(slot_mask)
    )
    evo_time = batch["evo_time"].to(device=device, dtype=torch.float32)

    unlocked_res = res_mask & ~locked_mask
    unlocked_slot = slot_mask & ~slot_locked

    if "seq_idx" in batch and "seq_lengths" in batch:
        seq_idx = batch["seq_idx"].to(device=device, dtype=torch.long)
        seq_lengths = batch["seq_lengths"].to(device=device, dtype=torch.float32).clamp(min=1.0)
        num_seqs = int(seq_lengths.numel())
        raw_dt = batch.get("seq_distance_t", batch.get("distance_t"))
        seq_distance_t = (
            raw_dt.to(device=device, dtype=torch.float32).reshape(-1)
            if raw_dt is not None
            else None
        )
    else:
        num_seqs = batch_rows
        seq_idx = torch.where(
            res_mask | slot_mask,
            torch.arange(batch_rows, device=device, dtype=torch.long)[:, None].expand(
                batch_rows, width
            ),
            -1,
        )
        seq_lengths = res_mask.float().sum(dim=1).clamp(min=1.0)
        raw_dt = batch.get("seq_distance_t", batch.get("distance_t"))
        seq_distance_t = (
            raw_dt.to(device=device, dtype=torch.float32).reshape(-1)
            if raw_dt is not None
            else None
        )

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
        flat_sub_lp = sub_log_probs.reshape(-1, sub_log_probs.shape[-1])
        q_sub_lp = flat_sub_lp[sub_idx, sub_targets]
        term_sub = -(torch.log(flat_t[sub_idx] * flat_sub_rate[sub_idx]) + q_sub_lp)
        pos_sub_seq = sub_rate.new_zeros((num_seqs,)).index_add(0, sub_seqs, term_sub)
        shift_sub_seq = sub_rate.new_zeros((num_seqs,)).index_add(
            0, sub_seqs, torch.full_like(term_sub, -1.0)
        )
        obs_sub_seq = sub_rate.new_zeros((num_seqs,)).index_add(
            0, sub_seqs, torch.ones_like(term_sub)
        )
    else:
        pos_sub_seq = sub_rate.new_zeros((num_seqs,))
        shift_sub_seq = sub_rate.new_zeros((num_seqs,))
        obs_sub_seq = sub_rate.new_zeros((num_seqs,))

    if del_idx.numel() > 0:
        del_seqs = flat_seq_idx[del_idx]
        term_del = -torch.log(flat_t[del_idx] * flat_del_rate[del_idx])
        pos_del_seq = del_rate.new_zeros((num_seqs,)).index_add(0, del_seqs, term_del)
        shift_del_seq = del_rate.new_zeros((num_seqs,)).index_add(
            0, del_seqs, torch.full_like(term_del, -1.0)
        )
        obs_del_seq = del_rate.new_zeros((num_seqs,)).index_add(
            0, del_seqs, torch.ones_like(term_del)
        )
    else:
        pos_del_seq = del_rate.new_zeros((num_seqs,))
        shift_del_seq = del_rate.new_zeros((num_seqs,))
        obs_del_seq = del_rate.new_zeros((num_seqs,))

    if ins_idx.numel() > 0:
        ins_seqs = flat_seq_idx[ins_idx]
        ins_counts = batch["ins_counts"].to(device=device, dtype=torch.float32).reshape(-1)
        ins_targets = batch["ins_targets"].to(device=device, dtype=torch.long).reshape(-1)
        flat_ins_lp = ins_log_probs.reshape(-1, ins_log_probs.shape[-1])
        q_ins_lp = flat_ins_lp[ins_idx, ins_targets]
        term_ins = -(ins_counts * torch.log(flat_t[ins_idx] * flat_ins_rate[ins_idx]) + q_ins_lp)
        pos_ins_seq = ins_rate.new_zeros((num_seqs,)).index_add(0, ins_seqs, term_ins)
        shift_ins = ins_counts * (torch.log(ins_counts.clamp(min=1.0)) - 1.0)
        shift_ins_seq = ins_rate.new_zeros((num_seqs,)).index_add(0, ins_seqs, shift_ins)
        obs_ins_seq = ins_rate.new_zeros((num_seqs,)).index_add(0, ins_seqs, ins_counts)
        obs_ins_count_t = ins_counts.sum().detach()
    else:
        pos_ins_seq = ins_rate.new_zeros((num_seqs,))
        shift_ins_seq = ins_rate.new_zeros((num_seqs,))
        obs_ins_seq = ins_rate.new_zeros((num_seqs,))
        obs_ins_count_t = ins_rate.new_zeros(())

    inv_len = 1.0 / seq_lengths
    loss_sub_seq = (int_sub_seq + pos_sub_seq) * inv_len
    loss_del_seq = (int_del_seq + pos_del_seq) * inv_len
    loss_ins_seq = (int_ins_seq + pos_ins_seq) * inv_len
    loss_seq = loss_sub_seq + loss_del_seq + loss_ins_seq

    # Keep all rate and AA distribution heads connected for DDP find_unused_parameters=False.
    zero_sub_lp = torch.where(torch.isfinite(sub_log_probs), sub_log_probs, 0.0).sum() * 0.0
    zero_ins_lp = torch.where(torch.isfinite(ins_log_probs), ins_log_probs, 0.0).sum() * 0.0
    zero_rates = (sub_rate.sum() + del_rate.sum() + ins_rate.sum()) * 0.0
    loss = loss_seq.mean() + zero_sub_lp + zero_ins_lp + zero_rates

    loss_seq_det = loss_seq.detach()
    shift_seq = (shift_sub_seq + shift_del_seq + shift_ins_seq).detach() * inv_len
    total_del_rate_t = torch.where(res_pos, flat_del_rate, 0.0).sum().detach()
    total_ins_rate_t = torch.where(slot_pos, flat_ins_rate, 0.0).sum().detach()

    pred_sub_t = int_sub_seq.sum().detach()
    pred_del_t = int_del_seq.sum().detach()
    pred_ins_t = int_ins_seq.sum().detach()
    pred_events_seq = (int_sub_seq + int_del_seq + int_ins_seq).detach()
    obs_events_seq = (obs_sub_seq + obs_del_seq + obs_ins_seq).detach()

    flat_sub_lp_det = sub_log_probs.detach().reshape(-1, sub_log_probs.shape[-1])
    sub_lp_finite = torch.isfinite(flat_sub_lp_det)
    sub_lp_safe = torch.where(sub_lp_finite, flat_sub_lp_det, 0.0)
    sub_ent_pos = torch.where(sub_lp_finite, sub_lp_safe.exp() * (-sub_lp_safe), 0.0).sum(dim=-1)
    sub_ent_sum_t = torch.where(res_pos, sub_ent_pos, 0.0).sum()
    res_pos_count_t = res_pos.to(dtype=torch.float32).sum()

    flat_ins_lp_det = ins_log_probs.detach().reshape(-1, ins_log_probs.shape[-1])
    ins_lp_finite = torch.isfinite(flat_ins_lp_det)
    ins_lp_safe = torch.where(ins_lp_finite, flat_ins_lp_det, 0.0)
    ins_ent_pos = torch.where(ins_lp_finite, ins_lp_safe.exp() * (-ins_lp_safe), 0.0).sum(dim=-1)
    ins_ent_sum_t = torch.where(slot_pos, ins_ent_pos, 0.0).sum()
    slot_pos_count_t = slot_pos.to(dtype=torch.float32).sum()

    # Pack all detached diagnostic scalars (plus loss) into one host transfer per micro-batch.
    scalars: list[torch.Tensor] = [
        loss.detach(),
        loss_sub_seq.detach().mean(),
        loss_del_seq.detach().mean(),
        loss_ins_seq.detach().mean(),
        (loss_seq_det + shift_seq).mean(),
        total_del_rate_t,
        total_ins_rate_t,
        pred_sub_t,
        pred_del_t,
        pred_ins_t,
        obs_ins_count_t,
        sub_ent_sum_t,
        res_pos_count_t,
        ins_ent_sum_t,
        slot_pos_count_t,
    ]
    has_dist = seq_distance_t is not None and seq_distance_t.numel() == num_seqs
    if has_dist:
        assert seq_distance_t is not None
        short_mask = seq_distance_t <= _SHORT_MAX_T
        medium_mask = (seq_distance_t > _SHORT_MAX_T) & (seq_distance_t <= _MEDIUM_MAX_T)
        deep_mask = seq_distance_t > _MEDIUM_MAX_T
        scalars.extend(
            (
                torch.where(short_mask, loss_seq_det, 0.0).sum(),
                short_mask.to(dtype=torch.float32).sum(),
                torch.where(short_mask, pred_events_seq, 0.0).sum(),
                torch.where(short_mask, obs_events_seq, 0.0).sum(),
                torch.where(medium_mask, loss_seq_det, 0.0).sum(),
                medium_mask.to(dtype=torch.float32).sum(),
                torch.where(medium_mask, pred_events_seq, 0.0).sum(),
                torch.where(medium_mask, obs_events_seq, 0.0).sum(),
                torch.where(deep_mask, loss_seq_det, 0.0).sum(),
                deep_mask.to(dtype=torch.float32).sum(),
                torch.where(deep_mask, pred_events_seq, 0.0).sum(),
                torch.where(deep_mask, obs_events_seq, 0.0).sum(),
            )
        )

    values = [float(v) for v in torch.stack(scalars).tolist()]
    (
        loss_val,
        loss_sub_val,
        loss_del_val,
        loss_ins_val,
        bregman_shifted_val,
        total_del_rate,
        total_ins_rate,
        pred_sub,
        pred_del,
        pred_ins,
        obs_ins_count,
        sub_ent_sum,
        res_pos_count,
        ins_ent_sum,
        slot_pos_count,
    ) = values[:15]

    metrics: dict[str, float] = {
        "loss": loss_val,
        "loss_sub": loss_sub_val,
        "loss_del": loss_del_val,
        "loss_ins": loss_ins_val,
    }
    if has_dist:
        (
            short_sum,
            short_count,
            short_pred_events,
            short_obs_events,
            medium_sum,
            medium_count,
            medium_pred_events,
            medium_obs_events,
            deep_sum,
            deep_count,
            deep_pred_events,
            deep_obs_events,
        ) = values[15:]
        if short_count > 0.0:
            metrics["loss_short"] = short_sum / short_count
        if medium_count > 0.0:
            metrics["loss_medium"] = medium_sum / medium_count
        if deep_count > 0.0:
            metrics["loss_deep"] = deep_sum / deep_count
        if short_obs_events > 0.0:
            metrics["rate_cal_short"] = short_pred_events / short_obs_events
        if medium_obs_events > 0.0:
            metrics["rate_cal_medium"] = medium_pred_events / medium_obs_events
        if deep_obs_events > 0.0:
            metrics["rate_cal_deep"] = deep_pred_events / deep_obs_events

    if total_del_rate > 0.0:
        metrics["ins_del_ratio"] = total_ins_rate / total_del_rate

    obs_sub = float(sub_idx.numel())
    obs_del = float(del_idx.numel())
    obs_ins = float(obs_ins_count)
    if obs_sub > 0.0:
        metrics["rate_cal_sub"] = pred_sub / obs_sub
    if obs_del > 0.0:
        metrics["rate_cal_del"] = pred_del / obs_del
    if obs_ins > 0.0:
        metrics["rate_cal_ins"] = pred_ins / obs_ins

    pred_events = pred_sub + pred_del + pred_ins
    obs_events = obs_sub + obs_del + obs_ins
    if obs_events > 0.0:
        metrics["rate_calibration_ratio"] = pred_events / obs_events

    if res_pos_count > 0.0:
        metrics["sub_aa_entropy"] = sub_ent_sum / res_pos_count
    if slot_pos_count > 0.0:
        metrics["ins_aa_entropy"] = ins_ent_sum / slot_pos_count

    metrics["bregman_shifted"] = bregman_shifted_val

    return EvoLossBreakdown(loss=loss, metrics=metrics)
