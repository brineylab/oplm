"""LanguageModelShim against the transcribed upstream math; the per-chain frozen-LM runner."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from oplm.fold.configuration_fold import FoldConfig
from oplm.fold.data.collate import collate_examples
from oplm.fold.data.featurize import ChainSpec, FoldExample, featurize
from oplm.fold.lm_shim import (
    LanguageModelShim,
    SingleToPair,
    frozen_lm_hidden_states,
    lm_state_count,
    mask_lm_inputs,
)
from oplm.model.tokenization_oplm import VOCAB
from tests.fold.helpers import dummy_targets, tiny_lm


def test_single_to_pair_matches_upstream_transcription() -> None:
    torch.manual_seed(0)
    stp = SingleToPair(16, 16, 16)
    x = torch.randn(2, 5, 16)
    h = stp.downproject(x)
    pair = torch.cat([h.unsqueeze(2) * h.unsqueeze(1), h.unsqueeze(2) - h.unsqueeze(1)], dim=3)
    expected = stp.output_fc2(F.gelu(stp.output_fc1(pair)))
    torch.testing.assert_close(stp(x), expected)
    assert stp.output_fc1.weight.shape == (16, 32) and stp.downproject.bias is not None


def test_shim_mixes_states_with_softmax_weights_and_names() -> None:
    cfg = FoldConfig(lm_hidden_size=24, lm_num_hidden_states=4, pair_width=32)
    torch.manual_seed(0)
    shim = LanguageModelShim(cfg)
    assert set(shim.state_dict()) == {
        "layer_weights",
        "pair_input_norm.weight",
        "pair_input_norm.bias",
        "pair_proj.weight",
        "single_to_pair.downproject.weight",
        "single_to_pair.downproject.bias",
        "single_to_pair.output_fc1.weight",
        "single_to_pair.output_fc1.bias",
        "single_to_pair.output_fc2.weight",
        "single_to_pair.output_fc2.bias",
        "pair_output_norm.weight",
        "pair_output_norm.bias",
    }
    assert shim.layer_weights.shape == (4,) and shim.pair_proj.weight.shape == (32, 24)
    hs = torch.randn(1, 6, 4, 24)
    with torch.no_grad():
        shim.layer_weights.copy_(torch.tensor([0.0, 50.0, 0.0, 0.0]))  # ~one-hot on state 1
        mixed = shim.mix(hs)
        expected = shim.pair_proj(shim.pair_input_norm(hs[:, :, 1]))
        torch.testing.assert_close(mixed, expected, atol=1e-5, rtol=1e-5)
        out = shim(hs)
        torch.testing.assert_close(out, shim.pair_output_norm(shim.single_to_pair(mixed)))
    assert out.shape == (1, 6, 6, 32)


def test_shim_handles_a_single_token() -> None:
    cfg = FoldConfig(lm_hidden_size=8, lm_num_hidden_states=3, pair_width=32)
    out = LanguageModelShim(cfg)(torch.randn(1, 1, 3, 8))
    assert out.shape == (1, 1, 1, 32) and torch.isfinite(out).all()


def test_frozen_lm_hidden_states_gathers_per_chain_rows() -> None:
    lm = tiny_lm()
    f = featurize([ChainSpec("MKVLA", "A"), ChainSpec("GG", "B")], pad_tokens_to=8)
    assert lm_state_count(lm) == 3
    hs = frozen_lm_hidden_states(lm, f, dtype=torch.float32)
    assert hs.shape == (1, 8, 3, 32) and not hs.requires_grad
    with torch.no_grad():
        direct = lm(
            input_ids=f.lm_input_ids,
            attention_mask=f.lm_attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
    stacked = torch.stack(direct.hidden_states, dim=2)  # (C, T, K, D)
    torch.testing.assert_close(hs[0, 0], stacked[0, 1])  # chain A, residue 1 (after BOS)
    torch.testing.assert_close(hs[0, 6], stacked[1, 2])  # chain B, residue 2
    assert hs[0, 7:].abs().sum() == 0  # padded tokens are zero


def test_state_count_follows_the_executed_depth() -> None:
    assert lm_state_count(tiny_lm(num_loops=2)) == 5  # 2 layers x 2 loops + embedding


def test_frozen_lm_states_gather_a_batch_like_single_examples() -> None:
    lm = tiny_lm()
    a = featurize([ChainSpec("MKVLA", "A")])
    b = featurize([ChainSpec("GGS", "B"), ChainSpec("WW", "C")])
    batch = collate_examples(
        [FoldExample("a", a, dummy_targets(a)), FoldExample("b", b, dummy_targets(b))], crop_size=8
    )
    states = frozen_lm_hidden_states(lm, batch.features)
    assert states.shape == (2, 8, 3, 32)
    torch.testing.assert_close(states[0, :5], frozen_lm_hidden_states(lm, a)[0])
    torch.testing.assert_close(states[1, :5], frozen_lm_hidden_states(lm, b)[0])
    assert states[:, 5:].abs().sum() == 0  # padded tokens are zero


def test_frozen_lm_states_accept_a_stacked_hidden_state_tensor() -> None:
    class _Stacked(nn.Module):
        num_hidden_states = 3

        def forward(
            self, input_ids, attention_mask=None, output_hidden_states=True, return_dict=True
        ):
            x = torch.ones(*input_ids.shape, 4) * input_ids[..., None].float()
            return type("Out", (), {"hidden_states": torch.stack([x, 2 * x, 3 * x])})()

    f = featurize([ChainSpec("MKV", "A")])
    states = frozen_lm_hidden_states(_Stacked(), f)
    assert states.shape == (1, 3, 3, 4) and lm_state_count(_Stacked()) == 3
    torch.testing.assert_close(states[0, 0, 1], 2 * f.lm_input_ids[0, 1].float() * torch.ones(4))


def test_lm_input_masking_touches_only_inner_positions() -> None:
    """Review Focus 5: BOS, EOS and padding are never masked; fraction 0 is the identity."""
    f = featurize([ChainSpec("MKVLAG", "A"), ChainSpec("WW", "B")])
    torch.manual_seed(0)
    masked = mask_lm_inputs(f, 1.0, VOCAB["<mask>"])
    ids, mask = masked.lm_input_ids, f.lm_attention_mask.bool()
    lengths = mask.sum(1)
    for row in range(ids.shape[0]):
        assert ids[row, 0] == VOCAB["<cls>"] and ids[row, lengths[row] - 1] == VOCAB["<eos>"]
        assert (ids[row, 1 : lengths[row] - 1] == VOCAB["<mask>"]).all()
        assert torch.equal(ids[row, lengths[row] :], f.lm_input_ids[row, lengths[row] :])
    assert torch.equal(mask_lm_inputs(f, 0.0, VOCAB["<mask>"]).lm_input_ids, f.lm_input_ids)
    assert masked.token_mask is f.token_mask  # everything but the ids is shared


def test_frozen_lm_hidden_states_rejects_chain_exceeding_oplm_context() -> None:
    import pytest

    lm = tiny_lm(max_position_embeddings=8)
    ok_f = featurize([ChainSpec("ACDEFG", "A")])  # 6 + BOS + EOS = 8
    assert frozen_lm_hidden_states(lm, ok_f).shape == (1, 6, 3, 32)
    too_long = featurize([ChainSpec("ACDEFGH", "A")])  # 7 + BOS + EOS = 9 > 8
    with pytest.raises(ValueError, match="max_position_embeddings"):
        frozen_lm_hidden_states(lm, too_long)


def test_shim_row_chunking_and_commuted_mix_match_whole() -> None:
    torch.manual_seed(0)
    whole = LanguageModelShim(
        FoldConfig(
            lm_hidden_size=24, lm_num_hidden_states=4, pair_width=32, inference_chunk_size=None
        )
    )
    chunked = LanguageModelShim(
        FoldConfig(lm_hidden_size=24, lm_num_hidden_states=4, pair_width=32, inference_chunk_size=3)
    )
    chunked.load_state_dict(whole.state_dict())
    assert chunked.row_chunk_size == 3

    seen_shapes: list[tuple[int, ...]] = []
    chunked.pair_proj.register_forward_pre_hook(lambda _m, args: seen_shapes.append(args[0].shape))
    hs = torch.randn(2, 7, 4, 24)
    with torch.no_grad():
        # Commuted mix projects (B, L, D_lm) once instead of (B, L, K, D_lm).
        mixed = chunked.mix(hs)
        assert seen_shapes == [(2, 7, 24)]
        w = torch.softmax(whole.layer_weights.float(), dim=0)
        uncommuted = torch.einsum("k,blkc->blc", w, whole.pair_proj(whole.pair_input_norm(hs)))
        torch.testing.assert_close(mixed, uncommuted, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(chunked(hs), whole(hs), atol=1e-5, rtol=1e-5)
