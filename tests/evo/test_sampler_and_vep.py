"""Tests for adaptive tau-leaping sampler and bidirectional CTMC zero-shot VEP."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import torch

from oplm.data.tokenizer import get_tokenizer
from oplm.evo.sampler import EvolveConfig, EvolveResult, evolve_batch, evolve_sequence
from oplm.evo.vep import extract_variant_edits, score_variants_ctmc
from oplm.model import OplmConfig, OplmForMaskedLM
from oplm.model.evo_modules import EVO_AA_ORDER, EVO_AA_TO_INDEX, EVO_AA_TOKEN_IDS, EvoRateOutputs
from oplm.model.modeling_oplm import OplmEvoOutput


@dataclass
class _StubRatesConfig:
    sub_rate: float = 0.0
    del_rate: float = 0.0
    ins_rate: float = 0.0
    slot_zero_only_ins: bool = False
    max_position_embeddings: int = 2048
    evo_enabled: bool = True


class _StubEvoModel:
    """Minimal deterministic evo-rate model stub for sampler unit tests."""

    def __init__(
        self,
        *,
        sub_rate: float = 0.0,
        del_rate: float = 0.0,
        ins_rate: float = 0.0,
        slot_zero_only_ins: bool = False,
        max_position_embeddings: int = 2048,
        evo_enabled: bool = True,
    ) -> None:
        self.config = _StubRatesConfig(
            sub_rate=sub_rate,
            del_rate=del_rate,
            ins_rate=ins_rate,
            slot_zero_only_ins=slot_zero_only_ins,
            max_position_embeddings=max_position_embeddings,
            evo_enabled=evo_enabled,
        )
        self.history: list[dict[str, Any]] = []
        self._param = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def parameters(self) -> Any:
        return iter((self._param,))

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        evo_time: torch.Tensor | None = None,
        sub_budget: torch.Tensor | None = None,
        has_sub_budget: torch.Tensor | None = None,
        indel_budget: torch.Tensor | None = None,
        has_indel_budget: torch.Tensor | None = None,
        locked_mask: torch.Tensor | None = None,
        return_evo_rates: bool = False,
    ) -> OplmEvoOutput:
        _ = return_evo_rates
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        self.history.append(
            {
                "shape": (bsz, seq_len),
                "evo_time": None if evo_time is None else evo_time.detach().clone(),
                "sub_budget": None if sub_budget is None else sub_budget.detach().clone(),
                "has_sub_budget": (
                    None if has_sub_budget is None else has_sub_budget.detach().clone()
                ),
                "indel_budget": None if indel_budget is None else indel_budget.detach().clone(),
                "has_indel_budget": (
                    None if has_indel_budget is None else has_indel_budget.detach().clone()
                ),
                "locked_mask": None if locked_mask is None else locked_mask.detach().clone(),
                "attention_mask": (
                    None if attention_mask is None else attention_mask.detach().clone()
                ),
            }
        )

        sub_r = torch.full((bsz, seq_len), self.config.sub_rate, dtype=torch.float32, device=device)
        del_r = torch.full((bsz, seq_len), self.config.del_rate, dtype=torch.float32, device=device)
        if self.config.slot_zero_only_ins:
            ins_r = torch.zeros((bsz, seq_len), dtype=torch.float32, device=device)
            ins_r[:, 0] = self.config.ins_rate
        else:
            ins_r = torch.full(
                (bsz, seq_len), self.config.ins_rate, dtype=torch.float32, device=device
            )

        # Build valid sub_log_probs (self-masked) and uniform ins_log_probs.
        aa_ids = torch.tensor(EVO_AA_TOKEN_IDS, dtype=torch.long, device=device)
        is_self = input_ids.unsqueeze(-1) == aa_ids.view(1, 1, -1)
        sub_logits = torch.zeros(
            (bsz, seq_len, len(EVO_AA_ORDER)), dtype=torch.float32, device=device
        )
        sub_logits = sub_logits.masked_fill(is_self, float("-inf"))
        sub_lp = torch.log_softmax(sub_logits, dim=-1)
        ins_lp = torch.full(
            (bsz, seq_len, len(EVO_AA_ORDER)),
            -np.log(len(EVO_AA_ORDER)),
            dtype=torch.float32,
            device=device,
        )

        rates = EvoRateOutputs(
            sub_rate=sub_r,
            sub_log_probs=sub_lp,
            del_rate=del_r,
            ins_rate=ins_r,
            ins_log_probs=ins_lp,
        )
        return OplmEvoOutput(
            loss=None,
            logits=torch.zeros((bsz, seq_len, 33), dtype=torch.float32, device=device),
            evo_rates=rates,
        )


def test_evolve_config_validation_and_zero_time_noop() -> None:
    with pytest.raises(ValueError):
        EvolveConfig(target_t=-0.1)
    with pytest.raises(ValueError):
        EvolveConfig(target_t=float("nan"))
    with pytest.raises(ValueError):
        EvolveConfig(target_t=0.2, dt_max=0.0)
    with pytest.raises(ValueError):
        EvolveConfig(target_t=0.2, max_total_steps=0)
    with pytest.raises(ValueError):
        EvolveConfig(target_t=0.2, temperature=0.0)
    with pytest.raises(ValueError):
        EvolveConfig(target_t=0.2, min_len=0)
    with pytest.raises(ValueError):
        EvolveConfig(target_t=0.2, min_len=20, max_len=10)
    with pytest.raises(ValueError):
        EvolveConfig(target_t=0.2, sub_budget=-0.01)
    with pytest.raises(ValueError):
        EvolveConfig(target_t=0.2, indel_budget=-0.01)
    with pytest.raises(ValueError):
        EvolveConfig(target_t=0.2, seed=-1)

    tok = get_tokenizer()
    stub = _StubEvoModel(sub_rate=10.0, del_rate=10.0, ins_rate=10.0)
    seq = "MKTAYIAKQRQISFVK"
    res = evolve_sequence(
        stub,  # type: ignore[arg-type]
        tok,
        seq,
        EvolveConfig(target_t=0.0),
        locked_positions=(5, 2, 5),
    )
    assert res == EvolveResult(
        sequence=seq,
        n_sub=0,
        n_ins=0,
        n_del=0,
        n_steps=0,
        locked_positions=(2, 5),
        sub_aa_counts=(0,) * len(EVO_AA_ORDER),
    )
    assert len(stub.history) == 0

    with pytest.raises(ValueError):
        evolve_sequence(stub, tok, "", EvolveConfig(target_t=0.1))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evolve_sequence(
            stub,  # type: ignore[arg-type]
            tok,
            seq,
            EvolveConfig(target_t=0.1),
            locked_positions=(len(seq),),
        )
    with pytest.raises(ValueError):
        evolve_sequence(
            stub,  # type: ignore[arg-type]
            tok,
            seq,
            EvolveConfig(target_t=0.1),
            locked_positions=(-1,),
        )


def test_evolve_sequence_preserves_locked_residues_across_indels_and_respects_indel_zero() -> None:
    tok = get_tokenizer()
    wt = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"
    # Contiguous locked motif [10..14] plus non-adjacent locked anchors 3 and 25.
    locked = (3, 10, 11, 12, 13, 14, 25)

    # 1) High sub, del, and ins rates everywhere: verify 0.0% mutation/deletion of locked positions
    #    even as indels shift coordinates upstream and downstream.
    stub_heavy = _StubEvoModel(sub_rate=4.0, del_rate=3.0, ins_rate=3.5)
    shifted_observed = False
    for seed in range(5):
        res = evolve_sequence(
            stub_heavy,  # type: ignore[arg-type]
            tok,
            wt,
            EvolveConfig(target_t=0.4, dt_max=0.05, min_len=10, max_len=120, seed=seed),
            locked_positions=locked,
        )
        assert res.n_sub > 0
        assert res.n_del > 0
        assert res.n_ins > 0
        assert len(res.locked_positions) == len(locked)
        for orig_pos, final_pos in zip(locked, res.locked_positions, strict=True):
            assert res.sequence[final_pos] == wt[orig_pos]
        # Contiguous locked motif [10..14] must remain strictly contiguous (interior slots locked).
        motif_final = res.locked_positions[1:6]
        assert list(motif_final) == list(range(motif_final[0], motif_final[0] + 5))
        if res.locked_positions != locked:
            shifted_observed = True
    assert shifted_observed

    # 2) Hard indel_budget=0.0 produces n_ins == 0, n_del == 0, len(out) == len(wt)
    res_sub_only = evolve_sequence(
        stub_heavy,  # type: ignore[arg-type]
        tok,
        wt,
        EvolveConfig(target_t=0.4, indel_budget=0.0, seed=11),
        locked_positions=locked,
    )
    assert res_sub_only.n_ins == 0
    assert res_sub_only.n_del == 0
    assert len(res_sub_only.sequence) == len(wt)
    assert res_sub_only.n_sub > 0
    assert res_sub_only.locked_positions == locked
    for pos in locked:
        assert res_sub_only.sequence[pos] == wt[pos]

    # 3) Adaptive sub-stepping allows >15-aa insertion at T=0.4 when lambda_ins is high
    stub_high_ins = _StubEvoModel(ins_rate=120.0, slot_zero_only_ins=True)
    res_long_ins = evolve_sequence(
        stub_high_ins,  # type: ignore[arg-type]
        tok,
        wt,
        EvolveConfig(target_t=0.4, dt_max=0.05, max_total_steps=512, max_len=300, seed=7),
    )
    assert res_long_ins.n_ins > 15
    assert res_long_ins.n_steps > 8
    assert len(res_long_ins.sequence) == len(wt) + res_long_ins.n_ins


def test_evolve_sequence_lock_flanking_indels_and_length_bounds() -> None:
    tok = get_tokenizer()
    wt = "MKTAYIAKQRQISFV"  # len 15

    # Lock all residues: with lock_flanking_indels=False, slots 0 and L are unlocked;
    # with lock_flanking_indels=True, every slot including <bos> (0) and <eos> (L) is locked.
    all_locked = tuple(range(len(wt)))
    stub_ins = _StubEvoModel(ins_rate=25.0)

    res_unlocked_flanks = evolve_sequence(
        stub_ins,  # type: ignore[arg-type]
        tok,
        wt,
        EvolveConfig(target_t=0.4, lock_flanking_indels=False, seed=3),
        locked_positions=all_locked,
    )
    assert res_unlocked_flanks.n_ins > 0
    first_lock = res_unlocked_flanks.locked_positions[0]
    assert list(res_unlocked_flanks.locked_positions) == list(
        range(first_lock, first_lock + len(wt))
    )
    assert res_unlocked_flanks.sequence[first_lock : first_lock + len(wt)] == wt

    res_locked_flanks = evolve_sequence(
        stub_ins,  # type: ignore[arg-type]
        tok,
        wt,
        EvolveConfig(target_t=0.4, lock_flanking_indels=True, seed=3),
        locked_positions=all_locked,
    )
    assert res_locked_flanks.n_ins == 0
    assert res_locked_flanks.sequence == wt
    assert res_locked_flanks.locked_positions == all_locked

    # Enforce min_len against overwhelming deletion rate
    stub_del = _StubEvoModel(del_rate=80.0)
    res_min = evolve_sequence(
        stub_del,  # type: ignore[arg-type]
        tok,
        wt,
        EvolveConfig(target_t=0.4, min_len=12, seed=5),
    )
    assert len(res_min.sequence) >= 12
    assert len(res_min.sequence) == len(wt) - res_min.n_del

    # Enforce max_len and model.config.max_position_embeddings - 2 cap
    stub_cap = _StubEvoModel(ins_rate=80.0, max_position_embeddings=24)
    res_max = evolve_sequence(
        stub_cap,  # type: ignore[arg-type]
        tok,
        wt,
        EvolveConfig(target_t=0.4, max_len=2046, seed=9),
    )
    assert len(res_max.sequence) <= 22  # 24 - 2 (<bos>/<eos>)
    assert len(res_max.sequence) == len(wt) + res_max.n_ins


def test_evolve_sequence_tracks_mode1a_budgets_and_clamps_at_zero() -> None:
    tok = get_tokenizer()
    wt = "MKTAYIAKQRQISFVKSHFS"  # len 20
    stub = _StubEvoModel(sub_rate=10.0, del_rate=5.0, ins_rate=5.0)
    evolve_sequence(
        stub,  # type: ignore[arg-type]
        tok,
        wt,
        EvolveConfig(target_t=0.4, sub_budget=0.10, indel_budget=0.10, seed=1),
    )
    assert len(stub.history) >= 2
    sub_vals: list[float] = []
    indel_vals: list[float] = []
    for rec in stub.history:
        assert rec["has_sub_budget"] is not None
        assert rec["has_indel_budget"] is not None
        assert torch.all(rec["has_sub_budget"] == 1.0)
        assert torch.all(rec["has_indel_budget"] == 1.0)
        sub_b = float(rec["sub_budget"][0, 0].item())
        ind_b = float(rec["indel_budget"][0, 0].item())
        assert sub_b >= 0.0
        assert ind_b >= 0.0
        sub_vals.append(sub_b)
        indel_vals.append(ind_b)
    assert sub_vals[0] == pytest.approx(0.10)
    assert indel_vals[0] == pytest.approx(0.10)
    assert sub_vals[-1] < sub_vals[0]
    assert indel_vals[-1] < indel_vals[0]


def test_evolve_batch_parity_deterministic_seeding_and_real_model() -> None:
    model_cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        max_position_embeddings=128,
        evo_enabled=True,
        evo_prior_sub_rate=2.0,
        evo_prior_indel_rate=1.0,
    )
    model = OplmForMaskedLM(model_cfg).eval()
    tok = get_tokenizer()

    seq_short = "MKTAYIAKQRQISFV"
    seq_long = "GIVEQCCTSICSLYQLENYCNFVNQHLCGSHLVEALYLVCGERGFFYTPK"
    cfg = EvolveConfig(target_t=0.25, dt_max=0.05, seed=42)

    single_short = evolve_sequence(
        model,
        tok,
        seq_short,
        cfg,
        locked_positions=(1, 2, 3),
        device=torch.device("cpu"),
    )
    batch_res = evolve_batch(
        model,
        tok,
        [seq_short, seq_long],
        cfg,
        locked_positions_list=[(1, 2, 3), (10, 11)],
        device=torch.device("cpu"),
    )
    assert len(batch_res) == 2
    assert batch_res[0] == single_short

    # Repeated batch call with the same seed is identical, and identical sequences
    # in the same batch receive independent per-sequence RNG streams.
    batch_same = evolve_batch(
        model,
        tok,
        [seq_short, seq_short],
        EvolveConfig(target_t=0.5, dt_max=0.05, seed=99),
        device=torch.device("cpu"),
    )
    batch_repeat = evolve_batch(
        model,
        tok,
        [seq_short, seq_short],
        EvolveConfig(target_t=0.5, dt_max=0.05, seed=99),
        device=torch.device("cpu"),
    )
    assert batch_same == batch_repeat
    assert batch_same[0].sequence != batch_same[1].sequence

    assert evolve_batch(model, tok, [], cfg) == []
    with pytest.raises(ValueError):
        evolve_batch(model, tok, [seq_short], cfg, locked_positions_list=[(0,), (1,)])


def test_evolve_batch_retires_finished_trajectories_independently() -> None:
    tok = get_tokenizer()
    x_id = tok.convert_tokens_to_ids("X")

    class _SeqDependentStub(_StubEvoModel):
        def __call__(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            *,
            evo_time: torch.Tensor | None = None,
            sub_budget: torch.Tensor | None = None,
            has_sub_budget: torch.Tensor | None = None,
            indel_budget: torch.Tensor | None = None,
            has_indel_budget: torch.Tensor | None = None,
            locked_mask: torch.Tensor | None = None,
            return_evo_rates: bool = False,
        ) -> OplmEvoOutput:
            out = super().__call__(
                input_ids,
                attention_mask,
                evo_time=evo_time,
                sub_budget=sub_budget,
                has_sub_budget=has_sub_budget,
                indel_budget=indel_budget,
                has_indel_budget=has_indel_budget,
                locked_mask=locked_mask,
                return_evo_rates=return_evo_rates,
            )
            assert out.evo_rates is not None
            # Row containing sentinel 'X' gets high slot-0 insertion rate; others stay at 0.
            is_slow_adaptive = (input_ids == x_id).any(dim=1)
            out.evo_rates.ins_rate.zero_()
            out.evo_rates.ins_rate[is_slow_adaptive, 0] = 100.0
            return out

    stub = _SeqDependentStub(sub_rate=0.0, del_rate=0.0)
    seq_fast = "AKTAYIAKQRQISFV"  # ins_rate=0 -> 5 steps of dt=0.05 at T=0.25
    seq_slow = "MKTAYXAKQRQISFV"  # ins_rate=100 -> ~100 adaptive steps of dt=0.0025
    cfg = EvolveConfig(target_t=0.25, dt_max=0.05, max_len=200, seed=17)

    # First row finishes early while second row continues; verify batch shapes shrink to 1.
    res = evolve_batch(stub, tok, [seq_fast, seq_slow], cfg)  # type: ignore[arg-type]
    assert res[0].n_steps == 5
    assert res[0].n_ins == 0
    assert res[1].n_steps > 20
    assert res[1].n_ins > 5
    assert stub.history[0]["shape"][0] == 2
    assert stub.history[-1]["shape"][0] == 1

    # Also verify exact parity against running seq_fast alone.
    single_fast = evolve_sequence(stub, tok, seq_fast, cfg)  # type: ignore[arg-type]
    assert res[0] == single_fast


def test_extract_variant_edits_covers_subs_indels_and_termini() -> None:
    wt = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"

    assert extract_variant_edits(wt, wt) == ([], [], [])
    assert extract_variant_edits(wt, wt[:10] + "W" + wt[11:]) == ([(10, "Q", "W")], [], [])
    assert extract_variant_edits(wt, wt[:15] + wt[18:]) == ([], [(15, "KSH")], [])
    assert extract_variant_edits(wt, "GG" + wt) == ([], [], [(0, "GG")])
    assert extract_variant_edits(wt, wt + "PPP") == ([], [], [(len(wt), "PPP")])
    assert extract_variant_edits(wt, wt[3:]) == ([], [(0, "MKT")], [])
    assert extract_variant_edits(wt, wt[:-4]) == ([], [(len(wt) - 4, "LSRV")], [])

    compound = wt[:5] + "A" + wt[6:15] + "GG" + wt[15:25] + wt[28:]
    subs, dels, ins = extract_variant_edits(wt, compound)
    assert subs == [(5, "I", "A")]
    assert ins == [(15, "GG")]
    assert dels == [(25, wt[25:28])]


def test_score_variants_ctmc_antisymmetry_and_terminal_compound_indels() -> None:
    cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        evo_enabled=True,
    )
    model = OplmForMaskedLM(cfg).eval()
    tok = get_tokenizer()
    wt = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"
    variants = [
        wt,  # identical -> 0.0
        wt[:10] + "W" + wt[11:],  # point sub
        wt[:3] + "D" + wt[4:10] + "W" + wt[11:],  # multi-sub
        wt[:15] + wt[18:],  # 3-aa internal deletion
        wt[2:],  # N-terminal deletion
        wt[:-3],  # C-terminal deletion
        "GG" + wt,  # N-terminal insertion (slot 0)
        wt + "PPP",  # C-terminal insertion (slot L)
        wt[:5] + "A" + wt[6:20] + "SS" + wt[22:],  # compound sub + replacement
        wt[:5] + "A" + wt[6:15] + "GG" + wt[15:25] + wt[28:],  # compound sub + ins + del
    ]
    fwd = score_variants_ctmc(wt, variants, model, tok, torch.device("cpu"), t_vep=0.05)
    assert fwd.dtype == np.float64
    assert fwd.shape == (len(variants),)
    assert np.all(np.isfinite(fwd))
    assert fwd[0] == 0.0
    for v, s_fwd in zip(variants, fwd, strict=True):
        s_rev = score_variants_ctmc(v, [wt], model, tok, torch.device("cpu"), t_vep=0.05)[0]
        assert s_fwd == pytest.approx(-s_rev, abs=1e-4)

    # Homopolymer / tandem-repeat indels must also obey exact antisymmetry.
    repeat_pairs = [
        ("MAAAAAK", "MAAAK"),
        ("MAAAAAK", "MAAAAAAK"),
        ("MKTACDCDCDLV", "MKTACDCDLV"),
        ("GKTAYIAKQRQ", "GGGKTAYIAKQRQ"),
    ]
    for seq_a, seq_b in repeat_pairs:
        s_ab = score_variants_ctmc(seq_a, [seq_b], model, tok, torch.device("cpu"), t_vep=0.05)[0]
        s_ba = score_variants_ctmc(seq_b, [seq_a], model, tok, torch.device("cpu"), t_vep=0.05)[0]
        assert s_ab == pytest.approx(-s_ba, abs=1e-4)

    # Length-entropy normalization adds (len(mut) - len(wt)) * ln(20), leaves equal-length
    # variants unchanged, and preserves exact (wt, mut) antisymmetry.
    fwd_norm = score_variants_ctmc(
        wt, variants, model, tok, torch.device("cpu"), t_vep=0.05, length_normalize=True
    )
    expected_offset = np.array(
        [(len(v) - len(wt)) * math.log(len(EVO_AA_ORDER)) for v in variants], dtype=np.float64
    )
    np.testing.assert_allclose(fwd_norm, fwd + expected_offset, atol=1e-6)
    assert fwd_norm[0] == 0.0
    assert fwd_norm[1] == pytest.approx(fwd[1], abs=1e-12)
    for v, s_fwd in zip(variants, fwd_norm, strict=True):
        s_rev = score_variants_ctmc(
            v, [wt], model, tok, torch.device("cpu"), t_vep=0.05, length_normalize=True
        )[0]
        assert s_fwd == pytest.approx(-s_rev, abs=1e-4)
    with pytest.raises(ValueError, match="length_normalize"):
        score_variants_ctmc(
            wt,
            variants,
            model,
            tok,
            torch.device("cpu"),
            length_normalize="yes",  # type: ignore[arg-type]
        )


def test_score_variants_ctmc_batching_caching_and_validation() -> None:
    cfg = OplmConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=33,
        max_position_embeddings=64,
        evo_enabled=True,
    )
    model = OplmForMaskedLM(cfg).eval()
    tok = get_tokenizer()
    wt = "MKTAYIAKQRQISFVKSHFSRQ"
    variants = [
        wt,
        wt[:5] + "W" + wt[6:],
        "GGG" + wt,
        wt[:10] + wt[13:],
        wt + "AA",
    ]

    forward_calls = 0
    orig_forward = model.forward

    def _counting_forward(*args: Any, **kwargs: Any) -> Any:
        nonlocal forward_calls
        forward_calls += 1
        return orig_forward(*args, **kwargs)

    model.forward = _counting_forward  # type: ignore[method-assign]
    scores_b2 = score_variants_ctmc(
        wt, variants, model, tok, torch.device("cpu"), t_vep=0.05, batch_size=2
    )
    # 1 cached WT forward + ceil(4 non-WT / 2) = 3 total forward calls
    assert forward_calls == 3

    model.forward = orig_forward  # type: ignore[method-assign]
    scores_b1 = score_variants_ctmc(
        wt, variants, model, tok, torch.device("cpu"), t_vep=0.05, batch_size=1
    )
    scores_b32 = score_variants_ctmc(
        wt, variants, model, tok, torch.device("cpu"), t_vep=0.05, batch_size=32
    )
    np.testing.assert_allclose(scores_b1, scores_b2, atol=1e-5)
    np.testing.assert_allclose(scores_b1, scores_b32, atol=1e-5)

    # Empty mutant list returns empty float64 array
    empty = score_variants_ctmc(wt, [], model, tok, torch.device("cpu"))
    assert empty.dtype == np.float64
    assert empty.shape == (0,)

    # Unchanged non-canonical 'X' is tolerated, but mutating into 'X' raises ValueError
    wt_x = "MKTXYIAKQRQ"
    mut_x_same = "MKTXWIAKQRQ"
    s_x = score_variants_ctmc(wt_x, [mut_x_same], model, tok, torch.device("cpu"))
    assert np.isfinite(s_x[0])
    with pytest.raises(ValueError):
        score_variants_ctmc(wt, [wt[:4] + "X" + wt[5:]], model, tok, torch.device("cpu"))

    with pytest.raises(ValueError):
        score_variants_ctmc(wt, variants, model, tok, torch.device("cpu"), t_vep=0.0)
    with pytest.raises(ValueError):
        score_variants_ctmc(wt, variants, model, tok, torch.device("cpu"), batch_size=0)
    with pytest.raises(ValueError):
        score_variants_ctmc("", variants, model, tok, torch.device("cpu"))
    with pytest.raises(ValueError):
        score_variants_ctmc(wt, [""], model, tok, torch.device("cpu"))
    with pytest.raises(ValueError):
        score_variants_ctmc(wt, ["A" * 63], model, tok, torch.device("cpu"))

    # Verify EVO_AA_TO_INDEX sanity
    assert len(EVO_AA_TO_INDEX) == 20


def test_evolve_result_sub_aa_counts_matches_sampled_substitutions() -> None:
    class _FixedTargetSubStub(_StubEvoModel):
        def __init__(self, target_aa: str) -> None:
            super().__init__(sub_rate=2.0, del_rate=0.0, ins_rate=0.0)
            self._target_idx = EVO_AA_TO_INDEX[target_aa]

        def __call__(self, input_ids: torch.Tensor, attention_mask=None, **kwargs: Any) -> Any:
            out = super().__call__(input_ids, attention_mask, **kwargs)
            assert out.evo_rates is not None
            bsz, seq_len, n_aa = out.evo_rates.sub_log_probs.shape
            lp = torch.full((bsz, seq_len, n_aa), float("-inf"))
            lp[..., self._target_idx] = 0.0
            out.evo_rates.sub_log_probs = lp
            return out

    tok = get_tokenizer()
    target_aa = "W"
    stub = _FixedTargetSubStub(target_aa)
    res = evolve_sequence(
        stub,  # type: ignore[arg-type]
        tok,
        "AAAAAAAAAAAA",  # no 'W' initially, so every sub writes 'W'
        EvolveConfig(target_t=0.5, dt_max=0.05, seed=7),
    )
    assert len(res.sub_aa_counts) == len(EVO_AA_ORDER)
    assert sum(res.sub_aa_counts) == res.n_sub
    assert res.n_sub > 0
    w_idx = EVO_AA_TO_INDEX[target_aa]
    assert res.sub_aa_counts[w_idx] == res.n_sub
    assert all(cnt == 0 for idx, cnt in enumerate(res.sub_aa_counts) if idx != w_idx)

    # Also check general model evolution keeps sum(sub_aa_counts) == n_sub across indels.
    general_stub = _StubEvoModel(sub_rate=1.5, del_rate=0.3, ins_rate=0.3)
    res_gen = evolve_sequence(
        general_stub,  # type: ignore[arg-type]
        tok,
        "MKTAYIAKQRQISFVKSHFSRQ",
        EvolveConfig(target_t=0.4, dt_max=0.05, seed=19),
    )
    assert len(res_gen.sub_aa_counts) == len(EVO_AA_ORDER)
    assert sum(res_gen.sub_aa_counts) == res_gen.n_sub
    assert all(isinstance(c, int) and c >= 0 for c in res_gen.sub_aa_counts)
