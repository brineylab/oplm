"""Tests for 2D contact-pair distillation heads, masked APC, chunking, and aux optimizer."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from oplm.config import DistillConfig, TrainConfig
from oplm.data.sequence.collate import encode_teacher_contacts
from oplm.eval.metrics.contact import apply_apc
from oplm.training.contact_distill import (
    AttentionContactHead,
    AuxContactManager,
    PairContactHead,
    chunk_contact_segments,
    compute_contact_distill_loss,
    masked_apc,
)
from oplm.training.optim import PowerScheduleState


def test_masked_apc_matches_eval_apply_apc() -> None:
    torch.manual_seed(0)
    lens = [8, 12, 5]
    l_max = max(lens)
    raw = torch.rand(3, 4, l_max, l_max)
    # Symmetrize & mask out padding
    valid = torch.zeros(3, l_max, dtype=torch.bool)
    for b, length in enumerate(lens):
        valid[b, :length] = True
    pair_mask = valid[:, :, None] & valid[:, None, :]
    mat = 0.5 * (raw + raw.transpose(-1, -2)) * pair_mask[:, None, :, :]

    out = masked_apc(mat, lens)
    for b, length in enumerate(lens):
        for h in range(4):
            expected = apply_apc(mat[b, h, :length, :length])
            torch.testing.assert_close(out[b, h, :length, :length], expected, atol=1e-5, rtol=1e-5)
        # Padding positions must be strictly zero
        if length < l_max:
            assert out[b, :, length:, :].abs().max().item() == 0.0
            assert out[b, :, :, length:].abs().max().item() == 0.0


def test_attention_contact_head_chunking_symmetry_and_scale() -> None:
    torch.manual_seed(2)
    # Packed row of length 60 holding 3 segments: L=10 (@0), L=12 (@12), L=16 (@26)
    num_layers, num_heads, head_dim = 2, 3, 8
    qk_states = tuple(
        (
            torch.randn(1, num_heads, 60, head_dim, requires_grad=True),
            torch.randn(1, num_heads, 60, head_dim, requires_grad=True),
        )
        for _ in range(num_layers)
    )
    attn_scales = (1.0 / (head_dim**0.5), 1.0)  # mixed channel + L2 scale check
    head = AttentionContactHead(num_layers=num_layers, num_heads=num_heads, attn_scales=attn_scales)
    assert head.proj.bias.item() == pytest.approx(-3.0)

    rng = np.random.default_rng(42)
    segments_info = [(0, 0, 10, 10), (0, 12, 12, 12), (0, 26, 16, 16)]
    chunks = []
    meta = []
    offset = 0
    for row, start, seg_len, c_len in segments_info:
        p = rng.uniform(0.0, 1.0, (c_len, c_len)).astype(np.float32)
        p = 0.5 * (p + p.T)
        raw = encode_teacher_contacts(p, min_sep=6)
        arr = np.frombuffer(raw[4:], dtype=np.uint8).copy()
        meta.append((row, start, seg_len, c_len, offset))
        chunks.append(arr)
        offset += len(arr)
    values = torch.from_numpy(np.concatenate(chunks))

    # Compare single large chunk vs forced 1-segment-per-chunk
    loss_batched, pos_batched = compute_contact_distill_loss(
        head=head,
        qk_states=qk_states,
        hidden_states=None,
        contact_meta=meta,
        contact_values=values,
        contact_min_sep=6,
        pos_weight=1.0,
        max_chunk_pairs=10_000_000,
    )
    loss_single, pos_single = compute_contact_distill_loss(
        head=head,
        qk_states=qk_states,
        hidden_states=None,
        contact_meta=meta,
        contact_values=values,
        contact_min_sep=6,
        pos_weight=1.0,
        max_chunk_pairs=1,
    )
    torch.testing.assert_close(loss_batched, loss_single, atol=1e-5, rtol=1e-5)
    assert pos_batched == pytest.approx(pos_single, abs=1e-6)

    # Check symmetry directly from head.forward_chunk
    chunk_logits = head.forward_chunk(qk_states, meta)
    torch.testing.assert_close(chunk_logits, chunk_logits.transpose(-1, -2), atol=1e-6, rtol=1e-6)

    # Gradients flow to q, k and head weights
    loss_batched.backward()
    for q, k in qk_states:
        assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0
        assert k.grad is not None and torch.isfinite(k.grad).all() and k.grad.abs().sum() > 0
    assert head.proj.weight.grad is not None and head.proj.weight.grad.abs().sum() > 0


def test_pair_contact_head_symmetry_and_gradients() -> None:
    torch.manual_seed(4)
    num_layers, hidden_size, pair_dim = 2, 32, 16
    hidden_states = tuple(torch.randn(1, 40, hidden_size, requires_grad=True) for _ in range(3))
    head = PairContactHead(num_layers=num_layers, hidden_size=hidden_size, pair_dim=pair_dim)
    assert head.fc2.bias.item() == pytest.approx(-3.0)

    # Two segments (including one prefix-cropped: seg_res_len=14, contact_len=10)
    meta = [(0, 0, 14, 10, 0), (0, 16, 12, 12, 10)]
    logits = head.forward_chunk(hidden_states[-num_layers:], meta)
    assert logits.shape == (2, 12, 12)
    torch.testing.assert_close(logits, logits.transpose(-1, -2), atol=1e-6, rtol=1e-6)

    values = torch.full((10 + 21,), 128, dtype=torch.uint8)
    loss, pos_rate = compute_contact_distill_loss(
        head=head,
        qk_states=None,
        hidden_states=hidden_states[-num_layers:],
        contact_meta=meta,
        contact_values=values,
        contact_min_sep=6,
        pos_weight=1.0,
        max_chunk_pairs=1_000_000,
    )
    assert pos_rate == pytest.approx(128.0 / 255.0, abs=1e-5)
    loss.backward()
    assert hidden_states[-1].grad is not None and hidden_states[-1].grad.abs().sum() > 0
    assert hidden_states[-2].grad is not None and hidden_states[-2].grad.abs().sum() > 0
    assert head.fc2.weight.grad is not None


def test_soft_bce_per_sequence_averaging_and_pos_weight() -> None:
    # One short segment (L=10 -> 10 pairs, target=1) and one long (L=30 -> 300 pairs, target=0).
    # Per-sequence mean must weight both 50/50 rather than by pair count.
    class _ZeroHead(torch.nn.Module):
        def forward_chunk(self, inputs, chunk_meta):
            l_max = max(m[3] for m in chunk_meta)
            return torch.zeros(len(chunk_meta), l_max, l_max)

    n_short = (10 - 6) * (10 - 5) // 2  # 10
    n_long = (30 - 6) * (30 - 5) // 2  # 300
    meta = [(0, 0, 10, 10, 0), (0, 12, 30, 30, n_short)]
    vals = torch.cat(
        [
            torch.full((n_short,), 255, dtype=torch.uint8),
            torch.zeros((n_long,), dtype=torch.uint8),
        ]
    )
    loss_w2, _ = compute_contact_distill_loss(
        head=_ZeroHead(),
        qk_states=(),
        hidden_states=None,
        contact_meta=meta,
        contact_values=vals,
        contact_min_sep=6,
        pos_weight=3.0,
        max_chunk_pairs=1_000_000,
    )
    # At logit=0: bce(0, 1)=ln(2) * 3.0 and bce(0, 0)=ln(2) * 1.0 -> mean = 2.0 * ln(2).
    expected = 2.0 * float(F.softplus(torch.tensor(0.0)).item())
    assert loss_w2.item() == pytest.approx(expected, rel=1e-5)


def test_chunk_contact_segments_respects_budget() -> None:
    # Lengths 10, 12, 100 with budget 500: (10, 12) fits (2 * 14^2 = 392 <= 500), 100 splits alone.
    meta = [(0, 0, 10, 10, 0), (0, 12, 12, 12, 10), (0, 26, 100, 100, 31)]
    chunks = chunk_contact_segments(meta, max_chunk_pairs=500)
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 1


def test_aux_contact_manager_branch_warmup_and_decay() -> None:
    head = AttentionContactHead(num_layers=2, num_heads=4, attn_scales=(0.25, 0.25))
    distill_cfg = DistillConfig(
        contact_weight=1.0,
        contact_head="attention",
        contact_layers=2,
        contact_head_lr=1e-3,
        contact_head_warmup_steps=200,
    )
    train_cfg = TrainConfig(
        scheduler="wsd_linear",
        lr=2e-3,
        min_lr=0.0,
        warmup_steps=2000,
        stable_steps=998_000,
        max_steps=1_025_000,
    )
    mgr = AuxContactManager(head, distill_cfg, train_cfg, total_steps=1_025_000)
    mgr.sync_schedule(global_step=1_000_000, fresh_start=True)
    assert mgr.aux_start_step == 1_000_000
    # Step 1,000,000: backbone mult=1.0, warmup ramp=1/200
    assert mgr.current_lr == pytest.approx(1e-3 / 200.0, rel=1e-5)
    # Step 1,000,199: ramp=200/200=1.0, backbone decay progress=199/25000
    lr_end_warmup = mgr.lr_for_step(1_000_199)
    assert lr_end_warmup == pytest.approx(1e-3 * (1.0 - 199.0 / 25_000.0), rel=1e-5)
    # Step 1,012,500: halfway through decay
    assert mgr.lr_for_step(1_012_500) == pytest.approx(0.5e-3, rel=1e-5)
    # Step 1,025,000: decayed cleanly to 0.0 (never stuck on stable_steps)
    assert mgr.lr_for_step(1_025_000) == pytest.approx(0.0, abs=1e-12)


def test_aux_contact_manager_wsd_power_token_indexed_and_branch_normalization() -> None:
    """Aux contact head follows token-indexed wsd_power and normalizes on mid-run branches."""
    head = AttentionContactHead(num_layers=2, num_heads=4, attn_scales=(0.25, 0.25))
    distill_cfg = DistillConfig(
        contact_weight=1.0,
        contact_head="attention",
        contact_layers=2,
        contact_head_lr=1e-3,
        contact_head_warmup_steps=200,
    )
    train_cfg = TrainConfig(
        scheduler="wsd_power",
        lr=3e-3,
        min_lr=0.0,
        warmup_steps=2000,
        stable_steps=398_000,
        max_steps=450_000,
        wsd_power_alpha=0.5,
        wsd_power_tokens=200_000_000_000,
    )

    # 1) Fresh start from step 0 follows token-indexed wsd_power (not step-indexed fallback).
    state_from_zero = PowerScheduleState(tokens_seen=0)
    mgr_zero = AuxContactManager(
        head, distill_cfg, train_cfg, total_steps=450_000, power_state=state_from_zero
    )
    mgr_zero.sync_schedule(global_step=0, fresh_start=True)
    assert mgr_zero.aux_start_mult == pytest.approx(1.0)
    state_from_zero.tokens_seen = 8_290_000_000
    assert mgr_zero.lr_for_step(2000) == pytest.approx(1e-3, rel=1e-5)
    assert state_from_zero.warmup_end_tokens == 8_290_000_000
    # +1.0T tokens past warmup = 5x wsd_power_tokens -> (1 + 5)^(-0.5) = 6^(-0.5),
    # whereas the step-indexed fallback at step 200k would wrongly yield 100^(-0.5) = 0.1.
    state_from_zero.tokens_seen = 1_008_290_000_000
    expected_mid = 1e-3 * (6.0**-0.5)
    assert mgr_zero.lr_for_step(200_000) == pytest.approx(expected_mid, rel=1e-5)

    # 2) Branching into the decay tail normalizes by the backbone's live wsd_power multiplier
    # so the new contact head warms up to contact_head_lr and tracks relative decay to 0.
    tokens_at_branch = 4_133_000_000_000
    warmup_end = 8_290_000_000
    expected_branch_mult = (1.0 + (tokens_at_branch - warmup_end) / 200_000_000_000) ** -0.5
    state_branch = PowerScheduleState(tokens_seen=tokens_at_branch, warmup_end_tokens=warmup_end)
    mgr_branch = AuxContactManager(
        head, distill_cfg, train_cfg, total_steps=450_000, power_state=state_branch
    )
    mgr_branch.sync_schedule(global_step=400_000, fresh_start=True)
    assert mgr_branch.aux_start_step == 400_000
    assert mgr_branch.aux_start_mult == pytest.approx(expected_branch_mult, rel=1e-5)
    assert mgr_branch.current_lr == pytest.approx(1e-3 / 200.0, rel=1e-5)
    assert mgr_branch.lr_for_step(400_199) == pytest.approx(
        1e-3 * (1.0 - 199.0 / 50_000.0), rel=1e-5
    )
    assert mgr_branch.lr_for_step(425_000) == pytest.approx(0.5e-3, rel=1e-5)
    assert mgr_branch.lr_for_step(450_000) == pytest.approx(0.0, abs=1e-12)

    # 3) state_dict round-trips aux_start_mult; legacy sidecars default safely to 1.0.
    saved = mgr_branch.state_dict()
    assert saved["aux_start_mult"] == pytest.approx(expected_branch_mult, rel=1e-5)
    mgr_restored = AuxContactManager(
        head, distill_cfg, train_cfg, total_steps=450_000, power_state=state_branch
    )
    mgr_restored.load_state_dict(saved)
    assert mgr_restored.aux_start_mult == pytest.approx(expected_branch_mult, rel=1e-5)
    mgr_restored.sync_schedule(global_step=425_000, fresh_start=False)
    assert mgr_restored.current_lr == pytest.approx(0.5e-3, rel=1e-5)

    legacy = dict(saved)
    legacy.pop("aux_start_mult")
    mgr_restored.load_state_dict(legacy)
    assert mgr_restored.aux_start_mult == pytest.approx(1.0)


def test_contact_heads_emit_fp32_under_bf16_autocast_and_skip_zero_pair_segments() -> None:
    torch.manual_seed(4)
    attn_head = AttentionContactHead(num_layers=1, num_heads=2, attn_scales=(0.5,))
    pair_head = PairContactHead(num_layers=1, hidden_size=8, pair_dim=4)
    q = torch.randn(1, 2, 10, 4)
    k = torch.randn(1, 2, 10, 4)
    h = torch.randn(1, 10, 8)
    meta_ok = [(0, 0, 8, 8, 0)]
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        assert attn_head.forward_chunk([(q, k)], meta_ok).dtype == torch.float32
        assert pair_head.forward_chunk([h], meta_ok).dtype == torch.float32

    # Direct call with contact_len <= contact_min_sep produces finite 0.0 (never NaN).
    loss_empty, pos_rate = compute_contact_distill_loss(
        head=attn_head,
        qk_states=[(q, k)],
        hidden_states=None,
        contact_meta=[(0, 0, 6, 6, 0)],
        contact_values=torch.empty((0,), dtype=torch.uint8),
        contact_min_sep=6,
        pos_weight=1.0,
        max_chunk_pairs=1_000_000,
    )
    assert torch.isfinite(loss_empty)
    assert loss_empty.item() == 0.0
    assert pos_rate == 0.0


def test_fast_contact_loss_matches_naive_reference_fwd_and_bwd() -> None:
    """Vectorized gather + single-pass APC + dense chunk BCE match naive reference fwd & bwd."""
    torch.manual_seed(31)
    bsz, n_heads, seq_len, head_dim, k_layers = 3, 4, 64, 8, 2
    d_model = n_heads * head_dim
    # Three segments across rows, including one prefix-cropped (seg_res_len=18, contact_len=14)
    # and forced multi-chunk splitting plus non-contiguous offsets (like _canon_self_check).
    seg_specs = [
        (0, 0, 10, 10),
        (2, 5, 18, 14),
        (1, 10, 20, 20),
    ]
    min_sep = 6
    meta: list[tuple[int, int, int, int, int]] = []
    val_parts: list[torch.Tensor] = []
    offset = 0
    for r, s, seg_l, c_l in seg_specs:
        # Insert a 7-byte gap between segments to also test non-contiguous offsets
        if offset > 0:
            val_parts.append(torch.full((7,), 123, dtype=torch.uint8))
            offset += 7
        n_pairs = (c_l - min_sep) * (c_l - min_sep + 1) // 2
        meta.append((r, s, seg_l, c_l, offset))
        val_parts.append(torch.randint(0, 256, (n_pairs,), dtype=torch.uint8))
        offset += n_pairs
    contact_values = torch.cat(val_parts)

    # --- Reference naive AttentionContactHead + per-segment triu BCE ---
    attn_head = AttentionContactHead(k_layers, n_heads, attn_scales=(0.35, 0.5))
    qks_fast = [
        (
            torch.randn(bsz, n_heads, seq_len, head_dim, requires_grad=True),
            torch.randn(bsz, n_heads, seq_len, head_dim, requires_grad=True),
        )
        for _ in range(k_layers)
    ]
    qks_ref = [
        (q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True))
        for q, k in qks_fast
    ]

    loss_fast, pos_fast = compute_contact_distill_loss(
        head=attn_head,
        qk_states=qks_fast,
        hidden_states=None,
        contact_meta=meta,
        contact_values=contact_values,
        contact_min_sep=min_sep,
        pos_weight=2.5,
        max_chunk_pairs=600,  # forces multiple chunks
    )
    loss_fast.backward()
    fast_w_grad = attn_head.proj.weight.grad.detach().clone()
    fast_b_grad = attn_head.proj.bias.grad.detach().clone()
    fast_qk_grads = [(q.grad.detach().clone(), k.grad.detach().clone()) for q, k in qks_fast]
    attn_head.zero_grad()

    # Naive reference: one segment at a time with explicit softmax, full masked_apc, triu_indices
    ref_losses: list[torch.Tensor] = []
    pos_sum = 0.0
    total_pairs = 0
    for r, s, seg_l, c_l, off in meta:
        tok_l = seg_l + 2
        maps = []
        for (q_all, k_all), sc in zip(qks_ref, attn_head.attn_scales, strict=True):
            q_s = q_all[r : r + 1, :, s : s + tok_l].float()
            k_s = k_all[r : r + 1, :, s : s + tok_l].float()
            att = F.softmax(torch.matmul(q_s, k_s.transpose(-2, -1)) * sc, dim=-1)
            res = att[:, :, 1 : c_l + 1, 1 : c_l + 1]
            sym = 0.5 * (res + res.transpose(-1, -2))
            maps.append(masked_apc(sym, [c_l]))
        stacked = torch.cat(maps, dim=1)
        logits = attn_head.proj(stacked.permute(0, 2, 3, 1)).squeeze(-1)[0]
        ii, jj = torch.triu_indices(c_l, c_l, offset=min_sep)
        n_p = int(ii.numel())
        tgt = contact_values[off : off + n_p].float() / 255.0
        bce = F.binary_cross_entropy_with_logits(logits[ii, jj], tgt, reduction="none")
        bce = bce * (1.0 + (2.5 - 1.0) * tgt)
        ref_losses.append(bce.mean())
        pos_sum += float(tgt.sum().item())
        total_pairs += n_p
    loss_ref = torch.stack(ref_losses).mean()
    loss_ref.backward()

    assert loss_fast.item() == pytest.approx(loss_ref.item(), rel=1e-5, abs=1e-6)
    assert pos_fast == pytest.approx(pos_sum / total_pairs, rel=1e-5, abs=1e-6)
    torch.testing.assert_close(fast_w_grad, attn_head.proj.weight.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fast_b_grad, attn_head.proj.bias.grad, atol=1e-5, rtol=1e-5)
    for (fq, fk), (rq, rk) in zip(fast_qk_grads, qks_ref, strict=True):
        torch.testing.assert_close(fq, rq.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(fk, rk.grad, atol=1e-5, rtol=1e-5)

    # --- Same parity check for PairContactHead ---
    pair_head = PairContactHead(k_layers, d_model, pair_dim=16)
    hs_fast = [torch.randn(bsz, seq_len, d_model, requires_grad=True) for _ in range(k_layers)]
    hs_ref = [h.detach().clone().requires_grad_(True) for h in hs_fast]

    ploss_fast, ppos_fast = compute_contact_distill_loss(
        head=pair_head,
        qk_states=None,
        hidden_states=hs_fast,
        contact_meta=meta,
        contact_values=contact_values,
        contact_min_sep=min_sep,
        pos_weight=2.5,
        max_chunk_pairs=600,
    )
    ploss_fast.backward()
    fast_p_grads = {n: p.grad.detach().clone() for n, p in pair_head.named_parameters()}
    fast_h_grads = [h.grad.detach().clone() for h in hs_fast]
    pair_head.zero_grad()

    pref_losses = []
    for r, s, _seg_l, c_l, off in meta:
        stacked = torch.stack([h[r : r + 1, s + 1 : s + 1 + c_l].float() for h in hs_ref], dim=2)
        proj = pair_head.proj(pair_head.input_norm(stacked))
        w = F.softmax(pair_head.layer_weights.float(), dim=0)
        u = torch.einsum("k,blkc->blc", w, proj)
        ui, uj = u[:, :, None, :], u[:, None, :, :]
        pair = torch.cat([ui * uj, (ui - uj).abs()], dim=-1)
        logits = pair_head.fc2(F.gelu(pair_head.fc1(pair))).squeeze(-1)[0]
        ii, jj = torch.triu_indices(c_l, c_l, offset=min_sep)
        n_p = int(ii.numel())
        tgt = contact_values[off : off + n_p].float() / 255.0
        bce = F.binary_cross_entropy_with_logits(logits[ii, jj], tgt, reduction="none")
        bce = bce * (1.0 + (2.5 - 1.0) * tgt)
        pref_losses.append(bce.mean())
    ploss_ref = torch.stack(pref_losses).mean()
    ploss_ref.backward()

    assert ploss_fast.item() == pytest.approx(ploss_ref.item(), rel=1e-5, abs=1e-6)
    assert ppos_fast == pytest.approx(pos_sum / total_pairs, rel=1e-5, abs=1e-6)
    for n, p in pair_head.named_parameters():
        torch.testing.assert_close(fast_p_grads[n], p.grad, atol=1e-5, rtol=1e-5)
    for fh, rh in zip(fast_h_grads, hs_ref, strict=True):
        torch.testing.assert_close(fh, rh.grad, atol=1e-5, rtol=1e-5)


def test_chunk_contact_segments_uses_subsampled_length_for_budget() -> None:
    orig_idx = np.arange(0, 100, 10, dtype=np.int32)
    meta = [
        (0, 0, 100, 10, 0, orig_idx),
        (1, 0, 100, 10, 45, orig_idx),
        (2, 0, 100, 100, 90),
    ]
    chunks = chunk_contact_segments(meta, max_chunk_pairs=400)
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 1


def test_subsampled_contact_loss_matches_naive_reference_and_isolates_grads() -> None:
    """Mixed un-subsampled + subsampled (incl. prefix-cropped) fwd/bwd parity & grad isolation."""
    torch.manual_seed(41)
    rng = np.random.default_rng(41)
    bsz, n_heads, seq_len, head_dim, k_layers = 2, 4, 80, 8, 2
    d_model = n_heads * head_dim
    min_sep = 6
    pos_weight = 2.5

    # Segment 0: un-subsampled (row 0, start 0, seg=12, c_len=12) -> occupies [0..13]
    # Segment 1: subsampled full (row 0, start 20, seg=24, c_len=10) -> occupies [20..45]
    #   orig_idx has both orig_sep < 6 (0,1,2) and adjacent b-a==1 with orig_sep >= 6 (2->8, 9->15)
    # Segment 2: subsampled prefix-cropped (row 1, start 5, seg=28, stored=22, c_len=10)
    #   -> occupies [5..34], <cls> at 5, <eos> at 34 (= 5 + 28 + 1)
    orig_1 = np.array([0, 1, 2, 8, 9, 15, 16, 20, 22, 23], dtype=np.int32)
    orig_2 = np.array([1, 3, 7, 10, 12, 14, 16, 18, 20, 21], dtype=np.int32)

    val_parts: list[torch.Tensor] = []
    meta: list[tuple[int, int, int, int, int] | tuple[int, int, int, int, int, np.ndarray]] = []
    offset = 0

    # Seg 0 (un-subsampled)
    n_p0 = (12 - min_sep) * (12 - min_sep + 1) // 2
    vals_0 = torch.randint(0, 256, (n_p0,), dtype=torch.uint8)
    meta.append((0, 0, 12, 12, offset))
    val_parts.append(vals_0)
    offset += n_p0

    # Insert a 5-byte gap to exercise non-contiguous offsets
    val_parts.append(torch.full((5,), 77, dtype=torch.uint8))
    offset += 5

    # Helper to build k=1 upper-triangle values with 255 sentinels on orig_sep < min_sep
    def _subsampled_vals(orig_idx: np.ndarray) -> torch.Tensor:
        m_len = len(orig_idx)
        aa, bb = np.triu_indices(m_len, k=1)
        arr = np.full(aa.size, 255, dtype=np.uint8)  # sentinel on invalid pairs
        valid = (orig_idx[bb] - orig_idx[aa]) >= min_sep
        arr[valid] = rng.integers(0, 256, size=int(valid.sum()), dtype=np.uint8)
        return torch.from_numpy(arr)

    vals_1 = _subsampled_vals(orig_1)
    meta.append((0, 20, 24, len(orig_1), offset, orig_1))
    val_parts.append(vals_1)
    offset += int(vals_1.numel())

    val_parts.append(torch.full((5,), 88, dtype=torch.uint8))
    offset += 5

    vals_2 = _subsampled_vals(orig_2)
    meta.append((1, 5, 28, len(orig_2), offset, orig_2))
    val_parts.append(vals_2)
    contact_values = torch.cat(val_parts)

    # --- AttentionContactHead parity + gradient isolation ---
    attn_head = AttentionContactHead(k_layers, n_heads, attn_scales=(0.35, 0.5))
    qks_fast = [
        (
            torch.randn(bsz, n_heads, seq_len, head_dim, requires_grad=True),
            torch.randn(bsz, n_heads, seq_len, head_dim, requires_grad=True),
        )
        for _ in range(k_layers)
    ]
    qks_ref = [
        (q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True))
        for q, k in qks_fast
    ]

    chunk_budget = 400
    planned_chunks = chunk_contact_segments(meta, max_chunk_pairs=chunk_budget)
    assert [len(c) for c in planned_chunks] == [2, 1]
    assert {len(m) for m in planned_chunks[0]} == {5, 6}

    loss_fast, pos_fast = compute_contact_distill_loss(
        head=attn_head,
        qk_states=qks_fast,
        hidden_states=None,
        contact_meta=meta,
        contact_values=contact_values,
        contact_min_sep=min_sep,
        pos_weight=pos_weight,
        max_chunk_pairs=chunk_budget,
    )
    loss_fast.backward()
    fast_w_grad = attn_head.proj.weight.grad.detach().clone()
    fast_b_grad = attn_head.proj.bias.grad.detach().clone()
    fast_qk_grads = [(q.grad.detach().clone(), k.grad.detach().clone()) for q, k in qks_fast]
    attn_head.zero_grad()

    # Naive reference: gather exact positions per segment & score orig_j - orig_i >= min_sep
    ref_losses: list[torch.Tensor] = []
    pos_sum = 0.0
    total_pairs = 0
    for m in meta:
        r, s, seg_l, c_l, off = m[0], m[1], m[2], m[3], m[4]
        orig_idx = m[5] if len(m) == 6 else None
        if orig_idx is None:
            pos_list = list(range(s, s + seg_l + 2))
            orig_coords = np.arange(c_l, dtype=np.int64)
            storage_k = min_sep
        else:
            pos_list = [s, *(s + 1 + int(x) for x in orig_idx), s + seg_l + 1]
            orig_coords = orig_idx.astype(np.int64)
            storage_k = 1
        pos_t = torch.tensor(pos_list, dtype=torch.long)
        maps = []
        for (q_all, k_all), sc in zip(qks_ref, attn_head.attn_scales, strict=True):
            q_s = q_all[r : r + 1, :, pos_t].float()
            k_s = k_all[r : r + 1, :, pos_t].float()
            att = F.softmax(torch.matmul(q_s, k_s.transpose(-2, -1)) * sc, dim=-1)
            res = att[:, :, 1 : c_l + 1, 1 : c_l + 1]
            sym = 0.5 * (res + res.transpose(-1, -2))
            maps.append(masked_apc(sym, [c_l]))
        stacked = torch.cat(maps, dim=1)
        logits = attn_head.proj(stacked.permute(0, 2, 3, 1)).squeeze(-1)[0]
        aa, bb = np.triu_indices(c_l, k=storage_k)
        valid = (orig_coords[bb] - orig_coords[aa]) >= min_sep
        ii = torch.from_numpy(aa[valid])
        jj = torch.from_numpy(bb[valid])
        span = c_l - storage_k
        flat_rel = (
            aa[valid] * span
            - (aa[valid] * (aa[valid] - 1)) // 2
            + (bb[valid] - aa[valid] - storage_k)
        )
        tgt = contact_values[off + torch.from_numpy(flat_rel)].float() / 255.0
        bce = F.binary_cross_entropy_with_logits(logits[ii, jj], tgt, reduction="none")
        bce = bce * (1.0 + (pos_weight - 1.0) * tgt)
        ref_losses.append(bce.mean())
        pos_sum += float(tgt.sum().item())
        total_pairs += int(ii.numel())
    loss_ref = torch.stack(ref_losses).mean()
    loss_ref.backward()

    assert loss_fast.item() == pytest.approx(loss_ref.item(), rel=1e-5, abs=1e-6)
    assert pos_fast == pytest.approx(pos_sum / total_pairs, rel=1e-5, abs=1e-6)
    torch.testing.assert_close(fast_w_grad, attn_head.proj.weight.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fast_b_grad, attn_head.proj.bias.grad, atol=1e-5, rtol=1e-5)
    for (fq, fk), (rq, rk) in zip(fast_qk_grads, qks_ref, strict=True):
        torch.testing.assert_close(fq, rq.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(fk, rk.grad, atol=1e-5, rtol=1e-5)

    # Gradient isolation on prefix-cropped segment 2 (row 1, start=5, seg_res_len=28):
    # only <cls>@5, sampled residues @(5+1+orig_2), and <eos>@34 may receive gradient.
    sampled_attn_pos = {5, 34, *(6 + int(x) for x in orig_2)}
    for fq, fk in fast_qk_grads:
        for p_idx in range(seq_len):
            q_norm = fq[1, :, p_idx].abs().sum().item()
            k_norm = fk[1, :, p_idx].abs().sum().item()
            if p_idx in sampled_attn_pos:
                assert q_norm > 0.0 or k_norm > 0.0
            else:
                assert q_norm == 0.0
                assert k_norm == 0.0
        # Confirm <eos>@34 specifically receives gradient (not 5+22+1=28 or 5+10+1=16)
        assert fk[1, :, 34].abs().sum().item() > 0.0

    # --- PairContactHead parity + gradient isolation ---
    pair_head = PairContactHead(k_layers, d_model, pair_dim=16)
    hs_fast = [torch.randn(bsz, seq_len, d_model, requires_grad=True) for _ in range(k_layers)]
    hs_ref = [h.detach().clone().requires_grad_(True) for h in hs_fast]

    ploss_fast, ppos_fast = compute_contact_distill_loss(
        head=pair_head,
        qk_states=None,
        hidden_states=hs_fast,
        contact_meta=meta,
        contact_values=contact_values,
        contact_min_sep=min_sep,
        pos_weight=pos_weight,
        max_chunk_pairs=chunk_budget,
    )
    ploss_fast.backward()
    fast_p_grads = {n: p.grad.detach().clone() for n, p in pair_head.named_parameters()}
    fast_h_grads = [h.grad.detach().clone() for h in hs_fast]
    pair_head.zero_grad()

    pref_losses = []
    for m in meta:
        r, s, _seg_l, c_l, off = m[0], m[1], m[2], m[3], m[4]
        orig_idx = m[5] if len(m) == 6 else None
        if orig_idx is None:
            pos_t = torch.arange(s + 1, s + 1 + c_l, dtype=torch.long)
            orig_coords = np.arange(c_l, dtype=np.int64)
            storage_k = min_sep
        else:
            pos_t = torch.tensor([s + 1 + int(x) for x in orig_idx], dtype=torch.long)
            orig_coords = orig_idx.astype(np.int64)
            storage_k = 1
        stacked = torch.stack([h[r : r + 1, pos_t].float() for h in hs_ref], dim=2)
        proj = pair_head.proj(pair_head.input_norm(stacked))
        w = F.softmax(pair_head.layer_weights.float(), dim=0)
        u = torch.einsum("k,blkc->blc", w, proj)
        ui, uj = u[:, :, None, :], u[:, None, :, :]
        pair = torch.cat([ui * uj, (ui - uj).abs()], dim=-1)
        logits = pair_head.fc2(F.gelu(pair_head.fc1(pair))).squeeze(-1)[0]
        aa, bb = np.triu_indices(c_l, k=storage_k)
        valid = (orig_coords[bb] - orig_coords[aa]) >= min_sep
        ii = torch.from_numpy(aa[valid])
        jj = torch.from_numpy(bb[valid])
        span = c_l - storage_k
        flat_rel = (
            aa[valid] * span
            - (aa[valid] * (aa[valid] - 1)) // 2
            + (bb[valid] - aa[valid] - storage_k)
        )
        tgt = contact_values[off + torch.from_numpy(flat_rel)].float() / 255.0
        bce = F.binary_cross_entropy_with_logits(logits[ii, jj], tgt, reduction="none")
        bce = bce * (1.0 + (pos_weight - 1.0) * tgt)
        pref_losses.append(bce.mean())
    ploss_ref = torch.stack(pref_losses).mean()
    ploss_ref.backward()

    assert ploss_fast.item() == pytest.approx(ploss_ref.item(), rel=1e-5, abs=1e-6)
    assert ppos_fast == pytest.approx(pos_sum / total_pairs, rel=1e-5, abs=1e-6)
    for n, p in pair_head.named_parameters():
        torch.testing.assert_close(fast_p_grads[n], p.grad, atol=1e-5, rtol=1e-5)
    for fh, rh in zip(fast_h_grads, hs_ref, strict=True):
        torch.testing.assert_close(fh, rh.grad, atol=1e-5, rtol=1e-5)

    sampled_pair_pos = {6 + int(x) for x in orig_2}
    for fh in fast_h_grads:
        for p_idx in range(seq_len):
            h_norm = fh[1, p_idx].abs().sum().item()
            if p_idx in sampled_pair_pos:
                assert h_norm > 0.0
            else:
                assert h_norm == 0.0

    # Manual 6-tuple with zero valid pairs returns finite 0.0 (never NaN)
    zero_loss, zero_pos = compute_contact_distill_loss(
        head=attn_head,
        qk_states=qks_fast,
        hidden_states=None,
        contact_meta=[(0, 0, 20, 3, 0, np.array([2, 3, 4], dtype=np.int32))],
        contact_values=torch.zeros((3,), dtype=torch.uint8),
        contact_min_sep=6,
        pos_weight=1.0,
        max_chunk_pairs=10_000,
    )
    assert torch.isfinite(zero_loss) and zero_loss.item() == 0.0
    assert zero_pos == 0.0

    # Custom forward_chunk fallback branch supports 6-tuple subsampled meta
    class _ZeroHead(torch.nn.Module):
        def forward_chunk(self, inputs, chunk_meta):
            l_max = max(m[3] for m in chunk_meta)
            return torch.zeros(len(chunk_meta), l_max, l_max)

    fb_vals = torch.full((6,), 255, dtype=torch.uint8)
    # orig=[0, 1, 8, 10] -> valid (>=6): (0,8),(0,10),(1,8),(1,10); (0,1),(8,10) masked
    fb_orig = np.array([0, 1, 8, 10], dtype=np.int32)
    fb_vals[0] = 0  # invalid pair (0, 1) -> must be ignored even if 0 vs 255
    fb_vals[5] = 0  # invalid pair (8, 10) -> must be ignored
    fb_loss, fb_pos = compute_contact_distill_loss(
        head=_ZeroHead(),
        qk_states=(),
        hidden_states=None,
        contact_meta=[(0, 0, 12, 4, 0, fb_orig)],
        contact_values=fb_vals,
        contact_min_sep=6,
        pos_weight=1.0,
        max_chunk_pairs=10_000,
    )
    assert fb_pos == pytest.approx(1.0, abs=1e-6)
    assert fb_loss.item() == pytest.approx(float(F.softplus(torch.tensor(0.0)).item()), rel=1e-5)

    # Mixed single chunk where a 6-tuple (t=12) precedes a prefix-cropped 5-tuple (t=22 > M+2)
    pref_5_n = (12 - min_sep) * (12 - min_sep + 1) // 2
    pref_5_vals = torch.randint(0, 256, (pref_5_n,), dtype=torch.uint8)
    rev_meta = [
        (0, 20, 24, len(orig_1), 0, orig_1),
        (1, 0, 20, 12, int(vals_1.numel())),
    ]
    rev_vals = torch.cat([vals_1, pref_5_vals])
    assert len(chunk_contact_segments(rev_meta, max_chunk_pairs=10_000)) == 1
    rev_batched, rev_pos_b = compute_contact_distill_loss(
        head=attn_head,
        qk_states=qks_fast,
        hidden_states=None,
        contact_meta=rev_meta,
        contact_values=rev_vals,
        contact_min_sep=min_sep,
        pos_weight=pos_weight,
        max_chunk_pairs=10_000,
    )
    rev_single, rev_pos_s = compute_contact_distill_loss(
        head=attn_head,
        qk_states=qks_fast,
        hidden_states=None,
        contact_meta=rev_meta,
        contact_values=rev_vals,
        contact_min_sep=min_sep,
        pos_weight=pos_weight,
        max_chunk_pairs=1,
    )
    torch.testing.assert_close(rev_batched, rev_single, atol=1e-5, rtol=1e-5)
    assert rev_pos_b == pytest.approx(rev_pos_s, abs=1e-6)


def test_contact_distill_accepts_default_convert_tensor_orig_idx() -> None:
    """default_convert turns ContactMeta tuples into lists and orig_idx into a Tensor."""
    from torch.utils.data._utils.collate import default_convert

    torch.manual_seed(31)
    bsz, n_heads, seq_len, head_dim, hidden_dim = 1, 2, 40, 8, 16
    min_sep = 6
    orig = np.array([0, 2, 5, 9, 13, 18, 22, 27], dtype=np.int32)
    n_pairs = len(orig) * (len(orig) - 1) // 2
    vals = torch.randint(0, 256, (n_pairs,), dtype=torch.uint8)
    meta_np = [(0, 0, 30, len(orig), 0, orig)]
    meta_converted = default_convert(meta_np)
    assert isinstance(meta_converted[0], list)
    assert isinstance(meta_converted[0][5], torch.Tensor)

    qk = [
        (
            torch.randn(bsz, n_heads, seq_len, head_dim),
            torch.randn(bsz, n_heads, seq_len, head_dim),
        )
    ]
    attn_head = AttentionContactHead(num_layers=1, num_heads=n_heads, attn_scales=[head_dim**-0.5])
    loss_np, pos_np = compute_contact_distill_loss(
        head=attn_head,
        qk_states=qk,
        hidden_states=None,
        contact_meta=meta_np,
        contact_values=vals,
        contact_min_sep=min_sep,
        pos_weight=1.0,
        max_chunk_pairs=10_000,
    )
    loss_t, pos_t = compute_contact_distill_loss(
        head=attn_head,
        qk_states=qk,
        hidden_states=None,
        contact_meta=meta_converted,
        contact_values=vals,
        contact_min_sep=min_sep,
        pos_weight=1.0,
        max_chunk_pairs=10_000,
    )
    torch.testing.assert_close(loss_t, loss_np, atol=1e-6, rtol=1e-6)
    assert pos_t == pytest.approx(pos_np, abs=1e-6)

    hs = [torch.randn(bsz, seq_len, hidden_dim)]
    pair_head = PairContactHead(num_layers=1, hidden_size=hidden_dim, pair_dim=8)
    ploss_np, ppos_np = compute_contact_distill_loss(
        head=pair_head,
        qk_states=None,
        hidden_states=hs,
        contact_meta=meta_np,
        contact_values=vals,
        contact_min_sep=min_sep,
        pos_weight=1.0,
        max_chunk_pairs=10_000,
    )
    ploss_t, ppos_t = compute_contact_distill_loss(
        head=pair_head,
        qk_states=None,
        hidden_states=hs,
        contact_meta=meta_converted,
        contact_values=vals,
        contact_min_sep=min_sep,
        pos_weight=1.0,
        max_chunk_pairs=10_000,
    )
    torch.testing.assert_close(ploss_t, ploss_np, atol=1e-6, rtol=1e-6)
    assert ppos_t == pytest.approx(ppos_np, abs=1e-6)


def test_contact_head_constraint_config_validation() -> None:
    cfg = DistillConfig(
        contact_weight=4.0,
        contact_head="attention",
        contact_head_nonneg=True,
        contact_head_max_norm=8.0,
    )
    assert cfg.contact_head_nonneg is True
    assert cfg.contact_head_max_norm == pytest.approx(8.0)

    for bad_kwargs in (
        {"contact_head_nonneg": 1},
        {"contact_head_max_norm": 0.0},
        {"contact_head_max_norm": -2.0},
        {"contact_head_max_norm": float("nan")},
        {"contact_head_max_norm": True},
        {"contact_head": "pair", "contact_head_nonneg": True},
        {"contact_head": "pair", "contact_head_max_norm": 5.0},
    ):
        with pytest.raises(ValueError):
            DistillConfig(contact_weight=1.0, **bad_kwargs)


def test_aux_contact_manager_enforces_nonneg_and_max_norm() -> None:
    class _DummyAccelerator:
        optimizer_step_was_skipped = False

    head = AttentionContactHead(num_layers=2, num_heads=4, attn_scales=(0.25, 0.25), nonneg=True)
    assert float(head.proj.weight.min().item()) >= 0.0

    distill_cfg = DistillConfig(
        contact_weight=4.0,
        contact_head="attention",
        contact_layers=2,
        contact_head_lr=0.5,
        contact_head_warmup_steps=0,
        contact_head_nonneg=True,
        contact_head_max_norm=2.0,
    )
    train_cfg = TrainConfig(scheduler="wsd_linear", warmup_steps=1, stable_steps=100, max_steps=110)
    mgr = AuxContactManager(head, distill_cfg, train_cfg, total_steps=110)
    mgr.sync_schedule(0, fresh_start=True)

    # Push some weights strongly positive, others strongly negative, and push bias strongly negative
    grad_w = torch.tensor([[-5.0, -5.0, 5.0, 5.0, -5.0, 5.0, -5.0, 5.0]])
    for step in range(10):
        head.proj.weight.grad = grad_w.clone()
        head.proj.bias.grad = torch.tensor([5.0])
        mgr.step(_DummyAccelerator(), max_grad_norm=0.0, global_step=step)  # type: ignore[arg-type]

    w = head.proj.weight.detach().view(-1)
    assert float(w.min().item()) >= 0.0
    assert float(w.norm().item()) == pytest.approx(2.0, rel=1e-5)
    assert mgr.weight_norm == pytest.approx(2.0, rel=1e-5)
    # Negative-pushed entries hit 0; positive-pushed entries are strictly > 0
    assert float(w[2].item()) == 0.0 and float(w[0].item()) > 0.0
    # Bias remains unconstrained and moved well past max_norm
    assert float(head.proj.bias.item()) < -5.0

    # Branching from an unconstrained saved checkpoint with reset_hparams=True projects immediately
    unconstrained = mgr.state_dict()
    unconstrained["head"]["proj.weight"] = torch.tensor(
        [[10.0, -8.0, 10.0, -4.0, 0.0, 0.0, 0.0, 0.0]]
    )
    unconstrained["head"]["proj.bias"] = torch.tensor([-6.5])
    mgr.load_state_dict(unconstrained, reset_hparams=True)
    w_loaded = head.proj.weight.detach().view(-1)
    assert float(w_loaded.min().item()) >= 0.0
    assert float(w_loaded.norm().item()) == pytest.approx(2.0, rel=1e-5)
    assert float(head.proj.bias.item()) == pytest.approx(-6.5)


def test_contact_layer_frac_validation_and_resolution() -> None:
    from oplm.config import OplmConfig, validate_distill_compat

    cfg = DistillConfig(contact_weight=4.0, contact_layer_frac=0.25)
    assert cfg.resolve_contact_layers(24) == 6
    assert cfg.resolve_contact_layers(32) == 8
    assert cfg.resolve_contact_layers(36) == 9
    assert cfg.resolve_contact_layers(50) == 12
    assert cfg.resolve_contact_layers(2) == 1
    assert DistillConfig(contact_weight=4.0, contact_layer_frac=1.0).resolve_contact_layers(8) == 8

    # Setting contact_layer_frac allows shallow models even when default contact_layers=6 > depth
    shallow = OplmConfig(model={"num_hidden_layers": 2}, distill=cfg)
    validate_distill_compat(shallow)

    # Without contact_layer_frac, integer contact_layers > depth still raises
    with pytest.raises(ValueError, match="exceeds model effective depth"):
        validate_distill_compat(
            OplmConfig(model={"num_hidden_layers": 2}, distill=DistillConfig(contact_weight=4.0))
        )

    for bad in (0.0, -0.25, 1.05, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="contact_layer_frac"):
            DistillConfig(contact_weight=1.0, contact_layer_frac=bad)  # type: ignore[arg-type]


def test_aux_contact_manager_honors_wsd_power_and_shared_power_state() -> None:
    head = AttentionContactHead(num_layers=1, num_heads=2, attn_scales=(0.5,))
    distill_cfg = DistillConfig(
        contact_weight=1.0,
        contact_head="attention",
        contact_layers=1,
        contact_head_lr=1e-3,
        contact_head_warmup_steps=0,
    )

    # 1. Step-indexed wsd_power with custom wsd_power_alpha
    step_cfg = TrainConfig(
        scheduler="wsd_power",
        lr=2e-3,
        min_lr=0.0,
        warmup_steps=10,
        stable_steps=20,
        max_steps=40,
        wsd_power_alpha=0.75,
        wsd_power_tokens=None,
    )
    mgr_step = AuxContactManager(head, distill_cfg, step_cfg, total_steps=40)
    expected_s20 = 1e-3 * (1.0 + 10.0 / 10.0) ** (-0.75)
    assert mgr_step.lr_for_step(20) == pytest.approx(expected_s20, rel=1e-6)
    start_mult = (1.0 + 20.0 / 10.0) ** (-0.75)
    assert mgr_step.lr_for_step(35) == pytest.approx(1e-3 * start_mult * 0.5, rel=1e-6)

    # 2. Token-indexed wsd_power reading shared PowerScheduleState
    power_state = PowerScheduleState(tokens_seen=0)
    tok_cfg = TrainConfig(
        scheduler="wsd_power",
        lr=2e-3,
        min_lr=0.0,
        warmup_steps=4,
        stable_steps=6,
        max_steps=14,
        wsd_power_alpha=0.5,
        wsd_power_tokens=1000,
    )
    mgr_tok = AuxContactManager(head, distill_cfg, tok_cfg, total_steps=14, power_state=power_state)
    assert mgr_tok.lr_for_step(2) == pytest.approx(1e-3 * 0.5, rel=1e-6)
    power_state.tokens_seen = 400
    assert mgr_tok.lr_for_step(4) == pytest.approx(1e-3, rel=1e-6)
    assert power_state.warmup_end_tokens == 400
    power_state.tokens_seen = 1400
    assert mgr_tok.lr_for_step(8) == pytest.approx(1e-3 * (2.0 ** (-0.5)), rel=1e-6)
    power_state.tokens_seen = 3400  # elapsed = 3000 -> (1 + 3)^(-0.5) = 0.5
    assert mgr_tok.lr_for_step(10) == pytest.approx(1e-3 * 0.5, rel=1e-6)
    assert mgr_tok.lr_for_step(12) == pytest.approx(1e-3 * 0.25, rel=1e-6)
    assert mgr_tok.lr_for_step(14) == pytest.approx(0.0, abs=1e-12)


def test_contact_head_l1_config_validation() -> None:
    default_cfg = DistillConfig(contact_weight=4.0, contact_head="attention")
    assert default_cfg.contact_head_norm == "l2"

    for nonneg in (True, False):
        cfg = DistillConfig(
            contact_weight=4.0,
            contact_head="attention",
            contact_head_nonneg=nonneg,
            contact_head_norm="l1",
            contact_head_max_norm=68.0,
        )
        assert cfg.contact_head_norm == "l1"
        assert cfg.contact_head_max_norm == pytest.approx(68.0)

    for bad_kwargs in (
        {"contact_head_norm": "linf", "contact_head_max_norm": 10.0},
        {"contact_head_norm": 1, "contact_head_max_norm": 10.0},
        {"contact_head_norm": "l1"},  # requires contact_head_max_norm
        {"contact_head": "pair", "contact_head_norm": "l1", "contact_head_max_norm": 10.0},
    ):
        with pytest.raises(ValueError):
            DistillConfig(contact_weight=1.0, **bad_kwargs)  # type: ignore[arg-type]


def test_l1_and_simplex_projection_exact_kkt() -> None:
    train_cfg = TrainConfig(scheduler="wsd_linear", warmup_steps=1, stable_steps=10, max_steps=20)

    # 1. Non-negative simplex {w >= 0, sum(w) <= C}
    head = AttentionContactHead(num_layers=2, num_heads=3, attn_scales=(0.25, 0.25), nonneg=True)
    mgr = AuxContactManager(
        head,
        DistillConfig(
            contact_weight=4.0,
            contact_head="attention",
            contact_layers=2,
            contact_head_nonneg=True,
            contact_head_norm="l1",
            contact_head_max_norm=6.0,
        ),
        train_cfg,
        total_steps=20,
    )

    # Interior non-negative point stays unchanged
    with torch.no_grad():
        head.proj.weight.copy_(torch.tensor([[1.0, 2.0, 0.5, 0.0, 1.5, 0.5]]))
    mgr._enforce_weight_constraints()
    torch.testing.assert_close(
        head.proj.weight.detach(),
        torch.tensor([[1.0, 2.0, 0.5, 0.0, 1.5, 0.5]]),
    )

    # Negatives clamped when remaining positive sum <= C
    with torch.no_grad():
        head.proj.weight.copy_(torch.tensor([[2.0, -3.0, 1.0, -0.5, 0.0, 2.5]]))
    mgr._enforce_weight_constraints()
    torch.testing.assert_close(
        head.proj.weight.detach(),
        torch.tensor([[2.0, 0.0, 1.0, 0.0, 0.0, 2.5]]),
    )

    # Exceeding budget: u=[5, 3, 1, 0, 0.2, 4] -> sorted [5, 4, 3, 1, 0.2, 0], rho=3, theta=2.0
    # Exact Euclidean projection onto {w >= 0, sum(w) <= 6}: [3, 1, 0, 0, 0, 2]
    with torch.no_grad():
        head.proj.weight.copy_(torch.tensor([[5.0, 3.0, 1.0, -2.0, 0.2, 4.0]]))
    mgr._enforce_weight_constraints()
    expected = torch.tensor([[3.0, 1.0, 0.0, 0.0, 0.0, 2.0]])
    torch.testing.assert_close(head.proj.weight.detach(), expected, atol=1e-6, rtol=1e-6)
    assert mgr.weight_l1 == pytest.approx(6.0, rel=1e-6)
    assert mgr.weight_norm == pytest.approx(math.sqrt(14.0), rel=1e-6)
    assert mgr.weight_eff_heads == pytest.approx(36.0 / 14.0, rel=1e-6)

    # All-negative input projects to zero with finite 0.0 stats (no NaN)
    with torch.no_grad():
        head.proj.weight.copy_(torch.tensor([[-1.0, -2.0, 0.0, -0.5, -3.0, -0.1]]))
    mgr._enforce_weight_constraints()
    torch.testing.assert_close(head.proj.weight.detach(), torch.zeros(1, 6))
    assert mgr.weight_l1 == pytest.approx(0.0)
    assert mgr.weight_eff_heads == pytest.approx(0.0)

    # 2. Signed L1 ball {||w||_1 <= C} (nonneg=False)
    head_signed = AttentionContactHead(
        num_layers=2, num_heads=3, attn_scales=(0.25, 0.25), nonneg=False
    )
    mgr_signed = AuxContactManager(
        head_signed,
        DistillConfig(
            contact_weight=4.0,
            contact_head="attention",
            contact_layers=2,
            contact_head_nonneg=False,
            contact_head_norm="l1",
            contact_head_max_norm=6.0,
        ),
        train_cfg,
        total_steps=20,
    )
    with torch.no_grad():
        head_signed.proj.weight.copy_(torch.tensor([[5.0, -3.0, 1.0, -4.0, 0.2, -0.5]]))
    mgr_signed._enforce_weight_constraints()
    torch.testing.assert_close(
        head_signed.proj.weight.detach(),
        torch.tensor([[3.0, -1.0, 0.0, -2.0, 0.0, 0.0]]),
        atol=1e-6,
        rtol=1e-6,
    )
    assert mgr_signed.weight_l1 == pytest.approx(6.0, rel=1e-6)

    # 3. Randomized KKT check on 72-head simplex (including ties, negatives, and bf16)
    gen = torch.Generator().manual_seed(42)
    head72 = AttentionContactHead(num_layers=6, num_heads=12, attn_scales=(0.25,) * 6, nonneg=True)
    mgr72 = AuxContactManager(
        head72,
        DistillConfig(
            contact_weight=4.0,
            contact_head="attention",
            contact_layers=6,
            contact_head_nonneg=True,
            contact_head_norm="l1",
            contact_head_max_norm=34.0,
        ),
        train_cfg,
        total_steps=20,
    )
    for _ in range(20):
        v = torch.randn(1, 72, generator=gen) * 3.0 + 1.0
        with torch.no_grad():
            head72.proj.weight.copy_(v)
        mgr72._enforce_weight_constraints()
        w = head72.proj.weight.detach().view(-1)
        vf = v.view(-1)
        assert float(w.min().item()) >= 0.0
        assert float(w.sum().item()) <= 34.0 + 1e-4
        if float(vf.clamp(min=0.0).sum().item()) > 34.0:
            assert float(w.sum().item()) == pytest.approx(34.0, rel=1e-5)
            active = w > 0
            theta = (vf[active] - w[active]).mean()
            assert float(theta.item()) >= -1e-5
            torch.testing.assert_close(
                vf[active] - w[active], theta.expand_as(vf[active]), atol=1e-5, rtol=1e-5
            )
            if bool((~active).any()):
                assert float((vf[~active] - theta).max().item()) <= 1e-5

    # bf16 weight stays finite and satisfies simplex constraint
    head_bf16 = AttentionContactHead(
        num_layers=2, num_heads=4, attn_scales=(0.25, 0.25), nonneg=True
    ).to(torch.bfloat16)
    mgr_bf16 = AuxContactManager(
        head_bf16,
        DistillConfig(
            contact_weight=4.0,
            contact_head="attention",
            contact_layers=2,
            contact_head_nonneg=True,
            contact_head_norm="l1",
            contact_head_max_norm=5.0,
        ),
        train_cfg,
        total_steps=20,
    )
    with torch.no_grad():
        head_bf16.proj.weight.copy_(torch.tensor([[4.0, -1.0, 3.0, 2.0, 1.0, 0.5, 2.5, -0.5]]))
    mgr_bf16._enforce_weight_constraints()
    wb = head_bf16.proj.weight.detach().float().view(-1)
    assert torch.isfinite(wb).all()
    assert float(wb.min().item()) >= 0.0
    assert float(wb.sum().item()) == pytest.approx(5.0, abs=0.05)


def test_aux_contact_manager_l1_step_and_pair_stats() -> None:
    class _DummyAccelerator:
        optimizer_step_was_skipped = False

    head = AttentionContactHead(num_layers=2, num_heads=4, attn_scales=(0.25, 0.25), nonneg=True)
    train_cfg = TrainConfig(scheduler="wsd_linear", warmup_steps=1, stable_steps=100, max_steps=110)
    mgr = AuxContactManager(
        head,
        DistillConfig(
            contact_weight=4.0,
            contact_head="attention",
            contact_layers=2,
            contact_head_lr=0.5,
            contact_head_warmup_steps=0,
            contact_head_nonneg=True,
            contact_head_norm="l1",
            contact_head_max_norm=6.0,
        ),
        train_cfg,
        total_steps=110,
    )
    mgr.sync_schedule(0, fresh_start=True)

    # Push 3 heads strongly positive, 5 heads negative, and bias negative
    grad_w = torch.tensor([[-5.0, -5.0, 5.0, 5.0, -5.0, 5.0, 5.0, 5.0]])
    for step in range(12):
        head.proj.weight.grad = grad_w.clone()
        head.proj.bias.grad = torch.tensor([5.0])
        mgr.step(_DummyAccelerator(), max_grad_norm=0.0, global_step=step)  # type: ignore[arg-type]

    w = head.proj.weight.detach().view(-1)
    assert float(w.min().item()) >= 0.0
    assert float(w.abs().sum().item()) == pytest.approx(6.0, rel=1e-5)
    assert mgr.weight_l1 == pytest.approx(6.0, rel=1e-5)
    assert mgr.weight_eff_heads == pytest.approx(3.0, abs=0.05)
    assert float(w[2].item()) == 0.0
    assert float(head.proj.bias.item()) < -5.0

    # PairContactHead reports None for all AttentionContactHead weight stats
    pair_head = PairContactHead(num_layers=2, hidden_size=16, pair_dim=16)
    pair_mgr = AuxContactManager(
        pair_head,
        DistillConfig(contact_weight=4.0, contact_head="pair", contact_layers=2),
        train_cfg,
        total_steps=110,
    )
    assert pair_mgr.weight_norm is None
    assert pair_mgr.weight_l1 is None
    assert pair_mgr.weight_eff_heads is None
