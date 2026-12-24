"""Tests for CIGAR bridge sampler, time-scaled CTMC Bregman loss, and packed Layer 2 dataloader."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

from oplm.config import DataConfig, TrainConfig
from oplm.config import OplmConfig as RunOplmConfig
from oplm.data.sequence.dataset import InterleavedDataset
from oplm.data.tokenizer import get_tokenizer
from oplm.evo.bridge import BridgeSample, flip_cigar, sample_evo_bridge
from oplm.evo.data import EvoPairDataset, build_evo_dataloader, collate_evo_batch
from oplm.evo.loss import EvoLossBreakdown, compute_evo_bregman_loss
from oplm.model import OplmConfig, OplmForMaskedLM
from oplm.model.evo_modules import EVO_AA_ORDER, EVO_AA_TO_INDEX, EvoRateOutputs
from oplm.model.masking import segment_cu_seqlens

if TYPE_CHECKING:
    from pathlib import Path


def _write_pair_shard(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("pair_id", pa.string()),
            ("seq_a", pa.string()),
            ("seq_b", pa.string()),
            ("cigar", pa.string()),
            ("distance_t", pa.float32()),
            ("source", pa.string()),
            ("family_id", pa.string()),
            ("c30_cluster_id", pa.string()),
            ("db_source", pa.string()),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path, row_group_size=max(1, len(rows) // 2))


def test_flip_cigar_roundtrip_and_validation() -> None:
    assert flip_cigar("30D50=30I") == "30I50=30D"
    assert flip_cigar("10=2X3I4D5=") == "10=2X3D4I5="
    cigar = "4I12=1X3D8="
    assert flip_cigar(flip_cigar(cigar)) == cigar

    for bad in ("", "10M5Z", "abc", "10", "0=5="):
        with pytest.raises(ValueError):
            flip_cigar(bad)


def test_bridge_locked_motif_invariant_and_length_overshoot_guard() -> None:
    rng = np.random.default_rng(0)
    # Pair with simultaneous 30 deletions and 30 insertions near max_seq_len=80
    seq_a = "A" * 30 + "C" * 50
    seq_b = "C" * 50 + "D" * 30
    cigar = "30D50=30I"
    for _ in range(100):
        s = sample_evo_bridge(seq_a, seq_b, cigar, 0.5, rng=rng, max_seq_len=80, p_lock=1.0)
        assert isinstance(s, BridgeSample)
        l_u = len(s.seq_u)
        assert 1 <= l_u <= 80
        assert len(s.locked_mask) == l_u + 2
        assert s.locked_mask[0] == 0 and s.locked_mask[-1] == 0
        assert len(s.slot_locked) == l_u + 1
        assert s.slot_locked == [s.locked_mask[i] & s.locked_mask[i + 1] for i in range(l_u + 1)]
        # Locked residues never have remaining sub or del;
        # locked interior slots never have remaining ins.
        locked_res = {i for i, v in enumerate(s.locked_mask) if v}
        assert locked_res.isdisjoint({pos for pos, _ in s.sub_edits})
        assert locked_res.isdisjoint(set(s.del_indices))
        for pos, aa_idx in s.sub_edits:
            assert 1 <= pos <= l_u
            assert 0 <= aa_idx < 20
            assert EVO_AA_ORDER[aa_idx] != s.seq_u[pos - 1]
        for pos in s.del_indices:
            assert 1 <= pos <= l_u
        for slot, count, aa_idx in s.ins_edits:
            assert 0 <= slot <= l_u
            assert s.slot_locked[slot] == 0 and count >= 1
            assert 0 <= aa_idx < 20


def test_bridge_terminal_insertions_budgets_and_noncanonical_aa() -> None:
    rng = np.random.default_rng(123)
    # N-terminal and C-terminal insertions + substitution + deletion
    seq_a = "L" + "A" * 10 + "G"
    seq_b = "VVV" + "S" + "A" * 10 + "PPP"
    cigar = "3I1X10=1D3I"

    n_term_seen = False
    c_term_seen = False
    modes_seen: set[tuple[bool, bool]] = set()
    for _ in range(400):
        s = sample_evo_bridge(
            seq_a,
            seq_b,
            cigar,
            0.4,
            rng=rng,
            p_flip=0.0,
            p_drop_budget=0.50,
            p_indel_only_budget=0.15,
            p_sub_only_budget=0.10,
            p_lock=0.50,
        )
        modes_seen.add((s.has_sub_budget, s.has_indel_budget))
        if not s.has_sub_budget:
            assert s.sub_budget == 0.0
        if not s.has_indel_budget:
            assert s.indel_budget == 0.0
        for slot, count, aa_idx in s.ins_edits:
            if slot == 0:
                n_term_seen = True
                assert aa_idx == EVO_AA_TO_INDEX["V"] or count < 3
            if slot == len(s.seq_u):
                c_term_seen = True
                assert aa_idx == EVO_AA_TO_INDEX["P"] or count < 3
    assert n_term_seen and c_term_seen
    assert modes_seen == {(False, False), (False, True), (True, False), (True, True)}

    # Explicit p_sub_only_budget=0.0 disables (True, False) and invalid sums raise ValueError.
    no_sub_only_modes = {
        (s.has_sub_budget, s.has_indel_budget)
        for s in (
            sample_evo_bridge(
                seq_a,
                seq_b,
                cigar,
                0.4,
                rng=rng,
                p_flip=0.0,
                p_drop_budget=0.50,
                p_indel_only_budget=0.15,
                p_sub_only_budget=0.0,
                p_lock=0.0,
            )
            for _ in range(150)
        )
    }
    assert (True, False) not in no_sub_only_modes
    with pytest.raises(ValueError, match="p_sub_only_budget"):
        sample_evo_bridge(seq_a, seq_b, cigar, 0.4, rng=rng, p_sub_only_budget=-0.05)
    with pytest.raises(ValueError, match="sum to <= 1.0"):
        sample_evo_bridge(
            seq_a,
            seq_b,
            cigar,
            0.4,
            rng=rng,
            p_drop_budget=0.50,
            p_indel_only_budget=0.30,
            p_sub_only_budget=0.30,
        )

    # Ambiguous residue 'X' in seq_a/seq_b should never crash or emit out-of-range AA index
    s_noncan = sample_evo_bridge(
        "LAXGV",
        "LAAGXP",
        "2=1X1=1X1I",
        0.5,
        rng=rng,
        p_flip=0.0,
        p_lock=0.0,
    )
    for _, aa_idx in s_noncan.sub_edits:
        assert 0 <= aa_idx < 20
    for _, count, aa_idx in s_noncan.ins_edits:
        assert count >= 1 and 0 <= aa_idx < 20


def test_bregman_loss_recovers_constant_rates_and_stays_finite_at_t_min() -> None:
    rng = np.random.default_rng(7)
    tok = get_tokenizer()
    true_sub = 0.4
    true_del = 0.08
    true_ins = 0.08

    samples: list[BridgeSample] = []
    # Build synthetic constant-rate CTMC/Poisson samples spanning short/medium/deep bins
    base_seq = "LAGVSERTIDPKQNFYMHWC" * 3  # length 60
    for idx in range(1200):
        l_u = 45 + (idx % 16)
        seq_u = base_seq[:l_u]
        distance_t = (0.12, 0.45, 1.10)[idx % 3]
        t_rem = float(rng.uniform(0.02, 0.12))

        locked_mask = [0] * (l_u + 2)
        if idx % 2 == 0:
            for p in range(2, min(8, l_u)):
                locked_mask[p] = 1
        slot_locked = [locked_mask[i] & locked_mask[i + 1] for i in range(l_u + 1)]

        sub_edits: list[tuple[int, int]] = []
        del_indices: list[int] = []
        ins_edits: list[tuple[int, int, int]] = []

        # Sample competing sub/del events over short t_rem on unlocked residues
        total_site_rate = true_sub + true_del
        p_event = 1.0 - math.exp(-total_site_rate * t_rem)
        for pos in range(1, l_u + 1):
            if locked_mask[pos]:
                continue
            if rng.random() < p_event:
                if rng.random() < true_del / total_site_rate:
                    del_indices.append(pos)
                else:
                    cur_idx = EVO_AA_TO_INDEX[seq_u[pos - 1]]
                    choices = [a for a in range(20) if a != cur_idx]
                    sub_edits.append((pos, int(rng.choice(choices))))

        for slot in range(l_u + 1):
            if slot_locked[slot]:
                continue
            r_ins = int(rng.poisson(true_ins * t_rem))
            if r_ins >= 1:
                ins_edits.append((slot, r_ins, int(rng.integers(0, 20))))

        samples.append(
            BridgeSample(
                seq_u=seq_u,
                t_rem=t_rem,
                distance_t=distance_t,
                sub_budget=len(sub_edits) / l_u,
                has_sub_budget=True,
                indel_budget=min(1.0, (len(del_indices) + sum(c for _, c, _ in ins_edits)) / l_u),
                has_indel_budget=True,
                locked_mask=locked_mask,
                slot_locked=slot_locked,
                sub_edits=sub_edits,
                del_indices=del_indices,
                ins_edits=ins_edits,
            )
        )

    batch = collate_evo_batch(samples, tok, max_len=256, pack=True)
    b, t = batch["input_ids"].shape

    # Optimize 3 scalar logits against compute_evo_bregman_loss
    logit_sub = torch.nn.Parameter(torch.tensor(-1.5))
    logit_del = torch.nn.Parameter(torch.tensor(-1.5))
    logit_ins = torch.nn.Parameter(torch.tensor(-1.5))
    opt = torch.optim.Adam([logit_sub, logit_del, logit_ins], lr=0.03)

    uniform_sub_lp = torch.full((b, t, 20), -math.log(19.0), dtype=torch.float32)
    uniform_ins_lp = torch.full((b, t, 20), -math.log(20.0), dtype=torch.float32)

    breakdown: EvoLossBreakdown | None = None
    for _ in range(400):
        opt.zero_grad()
        rates = EvoRateOutputs(
            sub_rate=F.softplus(logit_sub).expand(b, t),
            sub_log_probs=uniform_sub_lp,
            del_rate=F.softplus(logit_del).expand(b, t),
            ins_rate=F.softplus(logit_ins).expand(b, t),
            ins_log_probs=uniform_ins_lp,
        )
        breakdown = compute_evo_bregman_loss(rates, batch)
        breakdown.loss.backward()
        opt.step()

    assert breakdown is not None
    recovered_sub = float(F.softplus(logit_sub).item())
    recovered_del = float(F.softplus(logit_del).item())
    recovered_ins = float(F.softplus(logit_ins).item())

    assert abs(recovered_sub - true_sub) / true_sub < 0.10
    assert abs(recovered_del - true_del) / true_del < 0.10
    assert abs(recovered_ins - true_ins) / true_ins < 0.10
    assert 0.90 <= breakdown.metrics["rate_calibration_ratio"] <= 1.10
    assert breakdown.metrics["bregman_shifted"] >= 0.0
    for key in (
        "loss_sub",
        "loss_del",
        "loss_ins",
        "loss_short",
        "loss_medium",
        "loss_deep",
        "ins_del_ratio",
        "rate_calibration_ratio",
        "rate_cal_sub",
        "rate_cal_del",
        "rate_cal_ins",
        "rate_cal_short",
        "rate_cal_medium",
        "rate_cal_deep",
        "sub_aa_entropy",
        "ins_aa_entropy",
        "bregman_shifted",
    ):
        assert key in breakdown.metrics and math.isfinite(breakdown.metrics[key])
    assert 0.90 <= breakdown.metrics["rate_cal_sub"] <= 1.10
    assert 0.90 <= breakdown.metrics["rate_cal_del"] <= 1.10
    assert 0.90 <= breakdown.metrics["rate_cal_ins"] <= 1.10
    assert 0.85 <= breakdown.metrics["rate_cal_short"] <= 1.15
    assert 0.85 <= breakdown.metrics["rate_cal_medium"] <= 1.15
    assert 0.85 <= breakdown.metrics["rate_cal_deep"] <= 1.15

    # Verify exact finiteness & bounded grad norm at t_rem == 0.005
    # and on 0-edit samples with a real model (including bf16 rate inputs -> fp32 loss)
    cfg = OplmConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        evo_enabled=True,
    )
    model = OplmForMaskedLM(cfg).train()
    zero_sample = BridgeSample(
        seq_u="LAGVSERTID",
        t_rem=0.005,
        distance_t=0.01,
        sub_budget=0.0,
        has_sub_budget=True,
        indel_budget=0.0,
        has_indel_budget=True,
        locked_mask=[0] * 12,
        slot_locked=[0] * 11,
        sub_edits=[],
        del_indices=[],
        ins_edits=[],
    )
    edit_sample = BridgeSample(
        seq_u="LAGVSERTID",
        t_rem=0.005,
        distance_t=0.01,
        sub_budget=0.1,
        has_sub_budget=True,
        indel_budget=0.2,
        has_indel_budget=True,
        locked_mask=[0] * 12,
        slot_locked=[0] * 11,
        sub_edits=[(2, EVO_AA_TO_INDEX["W"])],
        del_indices=[5],
        ins_edits=[(0, 3, EVO_AA_TO_INDEX["G"])],
    )
    for test_samples in ([zero_sample], [zero_sample, edit_sample]):
        model.zero_grad(set_to_none=True)
        b_t = collate_evo_batch(test_samples, tok, max_len=64, pack=True)
        out = model(
            input_ids=b_t["input_ids"],
            attention_mask=b_t["attention_mask"],
            segment_ids=b_t["segment_ids"],
            evo_time=b_t["evo_time"],
            sub_budget=b_t["sub_budget"],
            has_sub_budget=b_t["has_sub_budget"],
            indel_budget=b_t["indel_budget"],
            has_indel_budget=b_t["has_indel_budget"],
            locked_mask=b_t["locked_mask"],
        )
        assert out.evo_rates is not None
        res = compute_evo_bregman_loss(out.evo_rates, b_t)
        assert res.loss.dtype == torch.float32
        assert torch.isfinite(res.loss)
        bf16_rates = EvoRateOutputs(
            sub_rate=out.evo_rates.sub_rate.bfloat16(),
            sub_log_probs=out.evo_rates.sub_log_probs.bfloat16(),
            del_rate=out.evo_rates.del_rate.bfloat16(),
            ins_rate=out.evo_rates.ins_rate.bfloat16(),
            ins_log_probs=out.evo_rates.ins_log_probs.bfloat16(),
        )
        bf16_res = compute_evo_bregman_loss(bf16_rates, b_t)
        assert bf16_res.loss.dtype == torch.float32
        assert torch.isfinite(bf16_res.loss)
        assert res.metrics["bregman_shifted"] >= 0.0
        assert all(math.isfinite(v) for v in res.metrics.values())
        res.loss.backward()
        total_sq = 0.0
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"missing grad on {name} (DDP safety)"
                assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
                total_sq += float(p.grad.float().pow(2).sum().item())
        assert math.sqrt(total_sq) < 1e4


def test_bregman_loss_strict_masking_and_packed_vs_unpacked_parity() -> None:
    torch.manual_seed(11)
    tok = get_tokenizer()
    cfg = OplmConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        norm_strategy="pre",
        evo_enabled=True,
        packed_attention="sdpa",
    )
    model = OplmForMaskedLM(cfg).eval()
    with torch.no_grad():
        for layer in model.oplm.backbone.layers:
            layer.evo_film.proj.weight.normal_(0.0, 0.05)
            layer.evo_film.proj.bias.normal_(0.0, 0.02)
        model.oplm.backbone.evo_lock_embed.normal_(0.0, 0.1)

    s1 = BridgeSample(
        seq_u="LAGVSERT",
        t_rem=0.08,
        distance_t=0.15,  # short
        sub_budget=1 / 8,
        has_sub_budget=True,
        indel_budget=0.0,
        has_indel_budget=True,
        locked_mask=[0, 1, 1, 0, 0, 0, 0, 0, 0, 0],  # residues 1, 2 locked -> slot 1 locked
        slot_locked=[0, 1, 0, 0, 0, 0, 0, 0, 0],
        sub_edits=[(4, EVO_AA_TO_INDEX["W"])],
        del_indices=[],
        ins_edits=[],
    )
    s2 = BridgeSample(
        seq_u="IDPKQNFYMHW",
        t_rem=0.32,
        distance_t=0.50,  # medium
        sub_budget=0.0,
        has_sub_budget=False,
        indel_budget=3 / 11,
        has_indel_budget=True,
        locked_mask=[0] * 13,
        slot_locked=[0] * 12,
        sub_edits=[],
        del_indices=[3],
        ins_edits=[(0, 2, EVO_AA_TO_INDEX["A"]), (11, 1, EVO_AA_TO_INDEX["C"])],
    )
    s3 = BridgeSample(
        seq_u="CWHMYF",
        t_rem=0.95,
        distance_t=1.20,  # deep
        sub_budget=0.0,
        has_sub_budget=False,
        indel_budget=0.0,
        has_indel_budget=False,
        locked_mask=[0, 0, 1, 0, 0, 0, 0, 0],
        slot_locked=[0] * 7,
        sub_edits=[(1, EVO_AA_TO_INDEX["G"])],
        del_indices=[6],
        ins_edits=[(3, 3, EVO_AA_TO_INDEX["L"])],
    )

    unpacked_losses: list[torch.Tensor] = []
    with torch.no_grad():
        for s in (s1, s2, s3):
            b_u = collate_evo_batch([s], tok, max_len=64, pack=False)
            out_u = model(
                input_ids=b_u["input_ids"],
                attention_mask=b_u["attention_mask"],
                segment_ids=b_u["segment_ids"],
                evo_time=b_u["evo_time"],
                sub_budget=b_u["sub_budget"],
                has_sub_budget=b_u["has_sub_budget"],
                indel_budget=b_u["indel_budget"],
                has_indel_budget=b_u["has_indel_budget"],
                locked_mask=b_u["locked_mask"],
            )
            assert out_u.evo_rates is not None
            unpacked_losses.append(compute_evo_bregman_loss(out_u.evo_rates, b_u).loss)

        b_p = collate_evo_batch([s1, s2, s3], tok, max_len=64, pack=True)
        out_p = model(
            input_ids=b_p["input_ids"],
            attention_mask=b_p["attention_mask"],
            segment_ids=b_p["segment_ids"],
            evo_time=b_p["evo_time"],
            sub_budget=b_p["sub_budget"],
            has_sub_budget=b_p["has_sub_budget"],
            indel_budget=b_p["indel_budget"],
            has_indel_budget=b_p["has_indel_budget"],
            locked_mask=b_p["locked_mask"],
        )
        assert out_p.evo_rates is not None
        packed_res = compute_evo_bregman_loss(out_p.evo_rates, b_p)

    expected_mean = torch.stack(unpacked_losses).mean()
    torch.testing.assert_close(packed_res.loss, expected_mean, atol=1e-5, rtol=1e-5)
    assert packed_res.metrics["loss_short"] == pytest.approx(float(unpacked_losses[0]), abs=1e-5)
    assert packed_res.metrics["loss_medium"] == pytest.approx(float(unpacked_losses[1]), abs=1e-5)
    assert packed_res.metrics["loss_deep"] == pytest.approx(float(unpacked_losses[2]), abs=1e-5)

    # Strict masking check: perturbing masked-out sub/del/ins rates leaves loss bit-identical
    b_single = collate_evo_batch([s1], tok, max_len=16, pack=False)  # L_u=8 -> padded to 10 (or 10)
    # Add an extra pad column to test pad masking explicitly too
    r_pad, t_pad = b_single["input_ids"].shape
    assert t_pad == 10  # <bos> + 8 + <eos>
    b_padded = {
        k: (
            F.pad(v, (0, 2), value=1 if k == "input_ids" else (-1 if k == "seq_idx" else 0))
            if isinstance(v, torch.Tensor) and v.ndim == 2
            else v
        )
        for k, v in b_single.items()
    }
    base_rates = EvoRateOutputs(
        sub_rate=torch.full((r_pad, t_pad + 2), 0.5),
        sub_log_probs=torch.full((r_pad, t_pad + 2, 20), -math.log(19.0)),
        del_rate=torch.full((r_pad, t_pad + 2), 0.2),
        ins_rate=torch.full((r_pad, t_pad + 2), 0.3),
        ins_log_probs=torch.full((r_pad, t_pad + 2, 20), -math.log(20.0)),
    )
    base_loss = compute_evo_bregman_loss(base_rates, b_padded).loss

    # Perturb <bos>(0), locked res (1,2), <eos>(9), pads(10,11) for sub/del;
    # and locked slot (1), <eos>(9), pads(10,11) for ins.
    mod_sub = base_rates.sub_rate.clone()
    mod_del = base_rates.del_rate.clone()
    mod_ins = base_rates.ins_rate.clone()
    for pos in (0, 1, 2, 9, 10, 11):
        mod_sub[0, pos] = 99.0
        mod_del[0, pos] = 99.0
    for pos in (1, 9, 10, 11):
        mod_ins[0, pos] = 99.0
    mod_rates = EvoRateOutputs(
        sub_rate=mod_sub,
        sub_log_probs=base_rates.sub_log_probs,
        del_rate=mod_del,
        ins_rate=mod_ins,
        ins_log_probs=base_rates.ins_log_probs,
    )
    mod_loss = compute_evo_bregman_loss(mod_rates, b_padded).loss
    assert torch.equal(base_loss, mod_loss)


def test_packed_collator_segment_boundaries_and_dataset_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    short_dir = tmp_path / "pairs" / "short"
    medium_dir = tmp_path / "pairs" / "medium"
    short_rows = [
        {
            "pair_id": f"s_{i}",
            "seq_a": "LAGVSERTID",
            "seq_b": "LAGWSERTID",
            "cigar": "3=1X6=",
            "distance_t": 0.10,
            "source": "trrosetta",
            "family_id": f"fam_{i}",
            "c30_cluster_id": f"c30_{i}",
            "db_source": "trrosetta",
        }
        for i in range(6)
    ]
    medium_rows = [
        {
            "pair_id": f"m_{i}",
            "seq_a": "PKQNFYMHWCLAGV",
            "seq_b": "AAAPKQNFYHWCLAGV",
            "cigar": "3I6=1D7=",
            "distance_t": 0.45,
            "source": "trrosetta",
            "family_id": f"fam_m_{i}",
            "c30_cluster_id": f"c30_m_{i}",
            "db_source": "trrosetta",
        }
        for i in range(6)
    ]
    _write_pair_shard(short_dir / "shard-000.parquet", short_rows)
    _write_pair_shard(medium_dir / "shard-000.parquet", medium_rows)

    # 1. EvoPairDataset epoch/resume/state_dict round-trip
    ds = EvoPairDataset(short_dir, seed=42)
    ds.set_epoch(0)
    full = list(ds)
    assert len(full) == 6

    ds_part = EvoPairDataset(short_dir, seed=42)
    ds_part.set_epoch(0)
    it = iter(ds_part)
    first_two = [next(it), next(it)]
    state = ds_part.state_dict()

    ds_resumed = EvoPairDataset(short_dir, seed=42)
    ds_resumed.load_state_dict(state)
    rest = list(ds_resumed)
    assert [r["pair_id"] for r in first_two + rest] == [r["pair_id"] for r in full]

    # Rank striping check
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    r0 = [r["pair_id"] for r in EvoPairDataset(short_dir, seed=42)]
    monkeypatch.setenv("RANK", "1")
    r1 = [r["pair_id"] for r in EvoPairDataset(short_dir, seed=42)]
    assert len(r0) == 3 and len(r1) == 3 and set(r0).isdisjoint(r1)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    # 2. Mixing multiple Layer 2 bin dirs via InterleavedDataset -> collate_evo_batch(pack=True)
    mix = InterleavedDataset(
        [EvoPairDataset(short_dir, seed=0), EvoPairDataset(medium_dir, seed=0)],
        [0.5, 0.5],
        num_samples=4,
        seed=0,
    )
    mix.set_epoch(0)
    rng = np.random.default_rng(1)
    bridged = [
        sample_evo_bridge(
            str(r["seq_a"]), str(r["seq_b"]), str(r["cigar"]), float(r["distance_t"]), rng=rng
        )
        for r in mix
    ]
    tok = get_tokenizer()
    packed = collate_evo_batch(bridged, tok, max_len=128, pack=True)
    assert packed["mode"] == "evo"
    assert packed["num_sequences"] == 4
    assert packed["cu_seqlens"].dtype == torch.int32
    assert torch.equal(packed["cu_seqlens"], segment_cu_seqlens(packed["segment_ids"]))
    assert packed["valid_tokens"] == int(packed["attention_mask"].sum().item())

    # Pack two segments into 1 row explicitly and assert exact boundary masks:
    # <eos> of seg 1 has res_mask==0 and slot_mask==0; <bos> of seg 2 has res_mask==0, slot_mask==1
    two_seg = collate_evo_batch(bridged[:2], tok, max_len=128, pack=True)
    assert two_seg["input_ids"].shape[0] == 1
    seg_ids = two_seg["segment_ids"][0]
    seg1_end = int((seg_ids == 1).sum().item())
    eos_seg1 = seg1_end - 1
    bos_seg2 = seg1_end
    assert two_seg["input_ids"][0, eos_seg1] == tok.eos_token_id
    assert two_seg["input_ids"][0, bos_seg2] == tok.cls_token_id
    assert two_seg["res_mask"][0, eos_seg1] == 0
    assert two_seg["slot_mask"][0, eos_seg1] == 0
    assert two_seg["res_mask"][0, bos_seg2] == 0
    assert two_seg["slot_mask"][0, bos_seg2] == 1

    # 3. build_evo_dataloader in sequence mode & token mode (before cfg.evo exists -> Ruling 2)
    seq_cfg = RunOplmConfig(
        model=OplmConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=64,
            evo_enabled=True,
        ),
        train=TrainConfig(batch_size=3, seed=5),
        data=DataConfig(
            train={
                "short": {"path": str(short_dir), "fraction": 0.4},
                "medium": {"path": str(medium_dir), "fraction": 0.6},
            },
            pack_sequences=True,
            num_workers=0,
            pin_memory=False,
            drop_last=False,
        ),
    )
    seq_loader = build_evo_dataloader(seq_cfg)
    seq_batch = next(iter(seq_loader))
    assert seq_batch["mode"] == "evo"
    assert seq_batch["num_sequences"] == 3

    tok_cfg = RunOplmConfig(
        model=OplmConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=64,
            evo_enabled=True,
        ),
        train=TrainConfig(
            tokens_per_step=128,
            batch_tokens=128,
            seed=5,
        ),
        data=DataConfig(
            train={
                "short": {"path": str(short_dir), "fraction": 0.4},
                "medium": {"path": str(medium_dir), "fraction": 0.6},
            },
            pack_sequences=True,
            num_workers=0,
            pin_memory=False,
            drop_last=False,
        ),
    )
    tok_loader = build_evo_dataloader(tok_cfg)
    tok_batch = next(iter(tok_loader))
    assert tok_batch["mode"] == "evo"
    assert tok_batch["input_ids"].shape == (2, 64)
    assert "stream_position" in tok_batch

    # 4. Multi-worker DataLoader (num_workers=2) in token mode with forward + loss
    mw_cfg = RunOplmConfig(
        model=OplmConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=64,
            evo_enabled=True,
        ),
        train=TrainConfig(tokens_per_step=128, batch_tokens=128, seed=9),
        data=DataConfig(
            train={
                "short": {"path": str(short_dir), "fraction": 0.5},
                "medium": {"path": str(medium_dir), "fraction": 0.5},
            },
            pack_sequences=True,
            num_workers=2,
            prefetch_factor=2,
            pin_memory=False,
            drop_last=False,
        ),
    )
    mw_batches = list(build_evo_dataloader(mw_cfg))
    assert len(mw_batches) >= 2
    model = OplmForMaskedLM(mw_cfg.model).eval()
    with torch.no_grad():
        for b_mw in mw_batches:
            assert b_mw["input_ids"].shape == (2, 64)
            out = model(
                input_ids=b_mw["input_ids"],
                attention_mask=b_mw["attention_mask"],
                segment_ids=b_mw["segment_ids"],
                evo_time=b_mw["evo_time"],
                sub_budget=b_mw["sub_budget"],
                has_sub_budget=b_mw["has_sub_budget"],
                indel_budget=b_mw["indel_budget"],
                has_indel_budget=b_mw["has_indel_budget"],
                locked_mask=b_mw["locked_mask"],
            )
            assert out.evo_rates is not None
            loss_out = compute_evo_bregman_loss(out.evo_rates, b_mw)
            assert torch.isfinite(loss_out.loss)


def test_bregman_loss_and_evo_step_single_host_transfer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify compute_evo_bregman_loss and EvoTask._step_evo issue zero .item() calls."""
    from oplm.config import EvoRunConfig
    from oplm.evo.training import EvoTask
    from oplm.model.modeling_oplm import OplmEvoOutput

    tok = get_tokenizer()
    sample = BridgeSample(
        seq_u="LAGVSERTID",
        t_rem=0.25,
        distance_t=0.40,
        sub_budget=0.1,
        has_sub_budget=True,
        indel_budget=0.2,
        has_indel_budget=True,
        locked_mask=[0] * 12,
        slot_locked=[0] * 11,
        sub_edits=[(2, EVO_AA_TO_INDEX["W"])],
        del_indices=[5],
        ins_edits=[(3, 2, EVO_AA_TO_INDEX["G"])],
    )
    batch = collate_evo_batch([sample], tok, max_len=32, pack=True)
    b, t = batch["input_ids"].shape
    rates = EvoRateOutputs(
        sub_rate=torch.full((b, t), 0.5, dtype=torch.float32),
        sub_log_probs=torch.full((b, t, 20), -math.log(19.0), dtype=torch.float32),
        del_rate=torch.full((b, t), 0.1, dtype=torch.float32),
        ins_rate=torch.full((b, t), 0.1, dtype=torch.float32),
        ins_log_probs=torch.full((b, t, 20), -math.log(20.0), dtype=torch.float32),
    )

    class _StubModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = OplmConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4)

        def forward(self, **kwargs: Any) -> OplmEvoOutput:
            _ = kwargs
            return OplmEvoOutput(logits=torch.zeros((b, t, 33)), evo_rates=rates)

    item_calls = 0
    tolist_calls = 0
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist

    def _counting_item(self: torch.Tensor) -> Any:
        nonlocal item_calls
        item_calls += 1
        return orig_item(self)

    def _counting_tolist(self: torch.Tensor) -> Any:
        nonlocal tolist_calls
        tolist_calls += 1
        return orig_tolist(self)

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _counting_item)
        mp.setattr(torch.Tensor, "tolist", _counting_tolist)
        breakdown = compute_evo_bregman_loss(rates, batch)
        assert item_calls == 0
        assert tolist_calls == 1
        assert "loss" in breakdown.metrics

        item_calls = 0
        tolist_calls = 0
        task = EvoTask(EvoRunConfig())
        step_res = task.step(_StubModel(), batch)
        assert item_calls == 0
        assert tolist_calls == 1
        assert step_res.metrics["evo/loss"] == pytest.approx(breakdown.metrics["loss"], abs=1e-7)


def test_bregman_loss_analytical_calibration_and_aa_entropies() -> None:
    """Verify exact per-op/per-bin calibration ratios and masked AA entropies."""
    tok = get_tokenizer()
    # Two sequences: short (distance_t=0.10, L=4, 1 sub + 1 del, no ins) and
    # deep (distance_t=1.20, L=4, 0 sub + 0 del, 2 ins); no medium seqs.
    s_short = BridgeSample(
        seq_u="LAGV",
        t_rem=0.5,
        distance_t=0.10,
        sub_budget=0.25,
        has_sub_budget=True,
        indel_budget=0.25,
        has_indel_budget=True,
        locked_mask=[0] * 6,
        slot_locked=[0] * 5,
        sub_edits=[(1, EVO_AA_TO_INDEX["W"])],
        del_indices=[2],
        ins_edits=[],
    )
    s_deep = BridgeSample(
        seq_u="SERT",
        t_rem=1.0,
        distance_t=1.20,
        sub_budget=0.0,
        has_sub_budget=False,
        indel_budget=0.5,
        has_indel_budget=True,
        locked_mask=[0] * 6,
        slot_locked=[0] * 5,
        sub_edits=[],
        del_indices=[],
        ins_edits=[(0, 2, EVO_AA_TO_INDEX["A"])],
    )
    batch = collate_evo_batch([s_short, s_deep], tok, max_len=32, pack=False)
    b, width = batch["input_ids"].shape

    # Constant synthetic rates: sub=0.5, del=0.25, ins=0.20
    # s_short (t=0.5, 4 res, 5 slots): int_sub=1.0, int_del=0.5, int_ins=0.5 -> pred=2.0, obs=2
    # s_deep  (t=1.0, 4 res, 5 slots): int_sub=2.0, int_del=1.0, int_ins=1.0 -> pred=4.0, obs=2
    # Total: pred_sub=3.0 (obs=1) -> 3.0; pred_del=1.5 (obs=1) -> 1.5; pred_ins=1.5 (obs=2) -> 0.75
    # Short bin: 2.0 / 2 = 1.0; Deep bin: 4.0 / 2 = 2.0; Medium bin omitted.
    sub_logits = torch.zeros((b, width, 20), dtype=torch.float32)
    # Mask current residue channel 0 to -inf on every position -> exact uniform over 19 AAs.
    sub_logits[:, :, 0] = float("-inf")
    sub_lp = torch.log_softmax(sub_logits, dim=-1)
    ins_lp = torch.full((b, width, 20), -math.log(20.0), dtype=torch.float32)

    rates = EvoRateOutputs(
        sub_rate=torch.full((b, width), 0.5, dtype=torch.float32),
        sub_log_probs=sub_lp,
        del_rate=torch.full((b, width), 0.25, dtype=torch.float32),
        ins_rate=torch.full((b, width), 0.20, dtype=torch.float32),
        ins_log_probs=ins_lp,
    )
    res = compute_evo_bregman_loss(rates, batch)

    assert res.metrics["rate_cal_sub"] == pytest.approx(3.0, abs=1e-6)
    assert res.metrics["rate_cal_del"] == pytest.approx(1.5, abs=1e-6)
    assert res.metrics["rate_cal_ins"] == pytest.approx(0.75, abs=1e-6)
    assert res.metrics["rate_cal_short"] == pytest.approx(1.0, abs=1e-6)
    assert "rate_cal_medium" not in res.metrics
    assert res.metrics["rate_cal_deep"] == pytest.approx(2.0, abs=1e-6)
    assert res.metrics["rate_calibration_ratio"] == pytest.approx(6.0 / 4.0, abs=1e-6)
    assert res.metrics["sub_aa_entropy"] == pytest.approx(math.log(19.0), abs=1e-5)
    assert res.metrics["ins_aa_entropy"] == pytest.approx(math.log(20.0), abs=1e-5)

    # Zero-event sample omits all rate_cal_* keys while still reporting exact finite entropies.
    zero_only = BridgeSample(
        seq_u="LAGV",
        t_rem=0.5,
        distance_t=0.45,
        sub_budget=0.0,
        has_sub_budget=False,
        indel_budget=0.0,
        has_indel_budget=False,
        locked_mask=[0] * 6,
        slot_locked=[0] * 5,
        sub_edits=[],
        del_indices=[],
        ins_edits=[],
    )
    b_zero = collate_evo_batch([zero_only], tok, max_len=16, pack=False)
    bz, wz = b_zero["input_ids"].shape
    z_sub_logits = torch.zeros((bz, wz, 20), dtype=torch.float32)
    z_sub_logits[:, :, 0] = float("-inf")
    z_rates = EvoRateOutputs(
        sub_rate=torch.full((bz, wz), 0.5, dtype=torch.float32),
        sub_log_probs=torch.log_softmax(z_sub_logits, dim=-1),
        del_rate=torch.full((bz, wz), 0.1, dtype=torch.float32),
        ins_rate=torch.full((bz, wz), 0.1, dtype=torch.float32),
        ins_log_probs=torch.full((bz, wz, 20), -math.log(20.0), dtype=torch.float32),
    )
    z_res = compute_evo_bregman_loss(z_rates, b_zero)
    for omitted in (
        "rate_calibration_ratio",
        "rate_cal_sub",
        "rate_cal_del",
        "rate_cal_ins",
        "rate_cal_short",
        "rate_cal_medium",
        "rate_cal_deep",
    ):
        assert omitted not in z_res.metrics
    assert z_res.metrics["sub_aa_entropy"] == pytest.approx(math.log(19.0), abs=1e-5)
    assert z_res.metrics["ins_aa_entropy"] == pytest.approx(math.log(20.0), abs=1e-5)
