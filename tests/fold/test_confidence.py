"""Confidence head against the transcribed upstream forward; pTM/ipTM edge cases; distogram."""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from oplm.fold.atoms import gather_token_to_atom, intra_token_index
from oplm.fold.confidence import (
    ConfidenceHead,
    ConfidenceOutput,
    categorical_mean,
    symmetrized_distogram,
    tm_scores,
)
from oplm.fold.data.featurize import ChainSpec, featurize
from tests.fold.helpers import tiny_fold_config

if TYPE_CHECKING:
    from oplm.fold.configuration_fold import FoldConfig


def _cfg() -> FoldConfig:
    return tiny_fold_config(plddt_bins=10, pae_bins=8, pde_bins=8, confidence_dist_bins=5)


def test_names_and_shapes() -> None:
    cfg = _cfg()
    head = ConfidenceHead(cfg)
    names = set(head.state_dict())
    assert {
        "boundaries",
        "dist_bin_pairwise_embed.weight",
        "input_embedder.single_inputs_norm.weight",
        "input_embedder.pair_norm.bias",
        "input_embedder.single_to_pair.weight",
        "input_embedder.single_to_pair_transpose.weight",
        "input_embedder.single_to_pair_prod_in1.weight",
        "input_embedder.single_to_pair_prod_in2.weight",
        "input_embedder.single_to_pair_prod_out.weight",
        "folding_trunk.layers.0.tri_mul_out.proj_in_signal.weight",
        "folding_trunk.layers.0.tri_mul_out.proj_in_gate.weight",
        "row_attention_pooling.attn_proj.weight",
        "row_attention_pooling.out_proj.weight",
        "plddt_layernorm.weight",
        "plddt_weight",
        "pae_layernorm.bias",
        "pae_head.weight",
        "pde_layernorm.weight",
        "pde_head.weight",
        "resolved_layernorm.bias",
        "resolved_weight",
    } <= names
    assert len(names) == 25 + 20  # 25 head tensors + one PairUpdateBlock (20)
    assert head.boundaries.shape == (4,)
    assert torch.equal(head.boundaries, torch.linspace(3.25, 50.75, 4))
    assert head.dist_bin_pairwise_embed.weight.shape == (5, 32)
    assert head.plddt_weight.shape == (24, 32, 10) and head.plddt_weight.abs().sum() == 0
    assert head.resolved_weight.shape == (24, 32, 2)
    assert head.row_attention_pooling.out_proj.weight.shape == (32, 32)  # token_width // 2
    assert head.pae_head.weight.shape == (8, 32) and head.pae_head.bias is None


def _run(
    head: ConfidenceHead,
    cfg: FoldConfig,
    chains: list[ChainSpec],
    num_samples: int,
    pad: int | None = None,
):
    f = featurize(chains, pad_tokens_to=pad)
    g = torch.Generator().manual_seed(0)
    L, A = f.num_tokens, f.num_atoms
    s_inputs = torch.randn(1, L, cfg.single_inputs_width, generator=g)
    z = torch.randn(1, L, L, cfg.pair_width, generator=g)
    relpos = torch.randn(1, L, L, cfg.pair_width, generator=g)
    coords = torch.randn(num_samples, A, 3, generator=g) * 5
    with torch.no_grad():
        out = head(
            s_inputs=s_inputs,
            z=z,
            relpos=relpos,
            coords=coords,
            distogram_atom_idx=f.distogram_atom_idx,
            token_mask=f.token_mask,
            atom_to_token=f.atom_to_token,
            atom_mask=f.atom_mask,
            asym_id=f.asym_id,
        )
    return f, (s_inputs, z, relpos, coords), out


def test_forward_rejects_coords_that_are_not_whole_samples_of_the_batch() -> None:
    head, t = ConfidenceHead(_cfg()), torch.zeros(1)
    with pytest.raises(ValueError, match="3 .* 2"):
        head(
            s_inputs=t,
            z=torch.zeros(2, 4, 4, 32),
            relpos=t,
            coords=torch.zeros(3, 8, 3),
            distogram_atom_idx=t,
            token_mask=t,
            atom_to_token=t,
            atom_mask=t,
            asym_id=t,
        )


def test_forward_matches_transcribed_upstream_confidence_head() -> None:
    cfg = tiny_fold_config(
        plddt_bins=10,
        pae_bins=8,
        pde_bins=8,
        confidence_dist_bins=5,
        confidence_single_residual=False,
    )
    torch.manual_seed(0)
    head = ConfidenceHead(cfg).eval()
    with torch.no_grad():
        head.plddt_weight.normal_()
        head.resolved_weight.normal_()
    chains = [ChainSpec("MKV", "A"), ChainSpec("GG", "B")]
    f, (s_inputs, z, relpos, coords), out = _run(head, cfg, chains, 2)
    ie = head.input_embedder
    with torch.no_grad():
        s = ie.single_inputs_norm(s_inputs)
        z_base = ie.pair_norm(z) + relpos
        z_base = z_base + ie.single_to_pair(s).unsqueeze(2)
        z_base = z_base + ie.single_to_pair_transpose(s).unsqueeze(1)
        prod = (
            ie.single_to_pair_prod_in1(s)[:, :, None, :]
            * ie.single_to_pair_prod_in2(s)[:, None, :, :]
        )
        z_base = z_base + ie.single_to_pair_prod_out(prod)
        pair = z_base.repeat_interleave(2, 0)
        rep_idx = f.distogram_atom_idx.repeat_interleave(2, 0)
        rep = torch.gather(coords, 1, rep_idx[..., None].expand(-1, -1, 3))
        d = torch.cdist(rep, rep, compute_mode="donot_use_mm_for_euclid_dist")
        bins = (d.unsqueeze(-1) > head.boundaries).sum(-1).long()
        pair = pair + head.dist_bin_pairwise_embed(bins)
        mask = f.token_mask.repeat_interleave(2, 0)
        pair_mask = mask[:, :, None].float() * mask[:, None, :].float()
        pair = pair + head.folding_trunk(pair, pair_mask).float()  # the upstream residual quirk
        scores = head.row_attention_pooling.attn_proj(pair).squeeze(-1) + torch.where(
            mask[:, None, :], 0.0, -1e9
        )
        single = head.row_attention_pooling.out_proj(
            torch.einsum("bnm,bnmd->bnd", scores.softmax(-1), pair)
        )
        pae_logits = head.pae_head(head.pae_layernorm(pair))
        a2t = f.atom_to_token.repeat_interleave(2, 0)
        s_atoms = gather_token_to_atom(single, a2t)
        slot = intra_token_index(a2t).clamp(max=22)
        plddt_logits = torch.einsum(
            "...c,...cb->...b", head.plddt_layernorm(s_atoms), head.plddt_weight[slot]
        )
    torch.testing.assert_close(out.pae_logits, pae_logits)
    torch.testing.assert_close(out.plddt_logits, plddt_logits)
    torch.testing.assert_close(out.plddt_per_atom, categorical_mean(plddt_logits, 0.0, 1.0))
    torch.testing.assert_close(out.pae, categorical_mean(pae_logits, 0.0, 32.0))
    assert out.plddt.shape == (2, 5) and out.resolved_logits.shape == (2, f.num_atoms, 2)
    assert out.pair_chains_iptm.shape == (2, 2, 2) and out.complex_plddt.shape == (2,)
    assert (out.plddt >= 0).all() and (out.plddt <= 1).all()


def test_categorical_mean_bin_centers() -> None:
    logits = torch.full((1, 4), -1e9)
    logits[0, 2] = 0.0
    torch.testing.assert_close(categorical_mean(logits, 0.0, 1.0), torch.tensor([0.625]))
    torch.testing.assert_close(categorical_mean(logits, 0.0, 32.0), torch.tensor([20.0]))


def test_tm_scores_match_transcription_and_single_chain_iptm_is_zero() -> None:
    g = torch.Generator().manual_seed(0)
    pae_logits = torch.randn(2, 6, 6, 8, generator=g)
    mask = torch.ones(2, 6, dtype=torch.bool)
    mask[1, 5] = False
    asym = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0]])
    ptm, iptm, chains = tm_scores(pae_logits, mask, asym, max_dist=32.0)
    # upstream (model.py:340-386), transcribed
    bw = 32.0 / 8
    centers = torch.arange(0.5 * bw, 32.0, bw)
    mask_f = mask.float()
    n_res = mask_f.sum(-1, keepdim=True)
    d0 = 1.24 * (n_res.clamp(min=19) - 15) ** (1 / 3) - 1.8
    tm_per_bin = 1 / (1 + (centers / d0) ** 2)
    tm_expected = (F.softmax(pae_logits, -1) * tm_per_bin[:, None, None, :]).sum(-1)
    pair = mask_f[..., None] * mask_f[:, None, :]
    ptm_ref = ((tm_expected * pair).sum(-1) / (pair.sum(-1) + 1e-6)).max(-1).values
    inter = (asym[..., None] != asym[:, None, :]).float() * pair
    iptm_ref = ((tm_expected * inter).sum(-1) / (inter.sum(-1) + 1e-6)).max(-1).values
    torch.testing.assert_close(ptm, ptm_ref)
    torch.testing.assert_close(iptm, iptm_ref)
    assert iptm[1] == 0.0  # Review Focus 3: single chain -> no inter-chain pairs -> 0, not NaN
    assert chains.shape == (2, 2, 2) and torch.isfinite(chains).all()
    assert chains[1, 1, 1] == 0.0 and chains[0, 0, 1] >= 0


def test_all_padding_row_is_finite() -> None:
    """Review Focus 2: a batch row with every token padded must not produce NaN anywhere."""
    cfg = _cfg()
    torch.manual_seed(0)
    head = ConfidenceHead(cfg).eval()
    f = featurize([ChainSpec("MK", "A")], pad_tokens_to=4)
    L, A = 4, f.num_atoms
    with torch.no_grad():
        out = head(
            s_inputs=torch.randn(2, L, cfg.single_inputs_width),
            z=torch.randn(2, L, L, 32),
            relpos=torch.zeros(2, L, L, 32),
            coords=torch.randn(2, A, 3),
            distogram_atom_idx=f.distogram_atom_idx.expand(2, L),
            token_mask=torch.stack([f.token_mask[0], torch.zeros(L, dtype=torch.bool)]),
            atom_to_token=f.atom_to_token.expand(2, A),
            atom_mask=torch.stack([f.atom_mask[0], torch.zeros(A, dtype=torch.bool)]),
            asym_id=f.asym_id.expand(2, L),
        )
    for name in (
        "plddt",
        "pae",
        "pde",
        "ptm",
        "iptm",
        "pair_chains_iptm",
        "complex_plddt",
        "complex_iplddt",
    ):
        assert torch.isfinite(getattr(out, name)).all(), name
    assert out.ptm[1] == 0.0 and out.complex_plddt[1] == 0.0
    assert out.complex_iplddt[1] == 0.0 and out.has_clash[1].item() is False


def test_symmetrized_distogram() -> None:
    torch.manual_seed(0)
    head = nn.Linear(32, 8)
    z = torch.randn(1, 5, 5, 32)
    out = symmetrized_distogram(head, z)
    torch.testing.assert_close(out, head(z + z.transpose(1, 2)))
    torch.testing.assert_close(out, out.transpose(1, 2))


def test_outputs_stay_fp32_under_outer_autocast() -> None:
    """Spec §5.4: logits and scores stay fp32 even when the caller runs under autocast."""
    cfg = _cfg()
    torch.manual_seed(0)
    head = ConfidenceHead(cfg).eval()
    with torch.no_grad():  # non-zero so a zero-init cannot hide a downcast
        head.plddt_weight.normal_()
        head.resolved_weight.normal_()
    chains = [ChainSpec("MKV", "A"), ChainSpec("GG", "B")]
    _, _, plain = _run(head, cfg, chains, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, _, autocast = _run(head, cfg, chains, 2)
    for field in fields(ConfidenceOutput):
        got, want = getattr(autocast, field.name), getattr(plain, field.name)
        if field.name == "has_clash":
            assert got.dtype == torch.bool, field.name
            assert torch.equal(got, want), field.name
        else:
            assert got.dtype == torch.float32, field.name
            torch.testing.assert_close(got, want, atol=1e-6, rtol=0), field.name


def test_samples_are_scored_independently_and_keep_row_order() -> None:
    """Rows are ``b · S + j``; each matches the head run on that example and sample alone."""
    cfg = _cfg()
    torch.manual_seed(0)
    head = ConfidenceHead(cfg).eval()
    with torch.no_grad():
        head.plddt_weight.normal_()
    f = featurize([ChainSpec("MKVL", "A"), ChainSpec("GG", "B")])
    g = torch.Generator().manual_seed(1)
    B, S, L, A = 2, 3, f.num_tokens, f.num_atoms
    batch = {
        k: torch.cat([getattr(f, k)] * B)
        for k in ("distogram_atom_idx", "token_mask", "atom_to_token", "atom_mask", "asym_id")
    }
    s_inputs = torch.randn(B, L, cfg.single_inputs_width, generator=g)
    pairs = [torch.randn(B, L, L, cfg.pair_width, generator=g) for _ in range(2)]
    coords = torch.randn(B * S, A, 3, generator=g) * 5
    with torch.no_grad():
        out = head(s_inputs=s_inputs, z=pairs[0], relpos=pairs[1], coords=coords, **batch)
        for b in range(B):
            for j in range(S):
                one = head(
                    s_inputs=s_inputs[b : b + 1],
                    z=pairs[0][b : b + 1],
                    relpos=pairs[1][b : b + 1],
                    coords=coords[b * S + j : b * S + j + 1],
                    **{k: v[b : b + 1] for k, v in batch.items()},
                )
                for field in fields(ConfidenceOutput):
                    torch.testing.assert_close(
                        getattr(out, field.name)[b * S + j], getattr(one, field.name)[0]
                    )


def test_input_embedder_row_chunks_match_the_whole_call_without_grad() -> None:
    torch.manual_seed(0)
    whole = ConfidenceHead(tiny_fold_config(inference_chunk_size=None)).input_embedder
    chunked = ConfidenceHead(tiny_fold_config(inference_chunk_size=3)).input_embedder
    chunked.load_state_dict(whole.state_dict())
    cfg = tiny_fold_config()
    s = torch.randn(2, 7, cfg.single_inputs_width)
    z, relpos = (torch.randn(2, 7, 7, cfg.pair_width) for _ in range(2))
    with torch.no_grad():
        torch.testing.assert_close(chunked(s, z, relpos), whole(s, z, relpos))


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("grad", [False, True])
def test_confidence_pair_stack_runs_bf16_on_cuda_for_training_and_inference(grad: bool) -> None:
    cfg = _cfg()
    head = ConfidenceHead(cfg).cuda().train(grad)
    seen: list[torch.dtype] = []
    head.folding_trunk.register_forward_pre_hook(lambda _m, args: seen.append(args[0].dtype))
    f = featurize([ChainSpec("MKVL", "A")])
    L, A = f.num_tokens, f.num_atoms
    with torch.set_grad_enabled(grad):
        out = head(
            s_inputs=torch.randn(1, L, cfg.single_inputs_width, device="cuda"),
            z=torch.randn(1, L, L, cfg.pair_width, device="cuda"),
            relpos=torch.randn(1, L, L, cfg.pair_width, device="cuda"),
            coords=torch.randn(2, A, 3, device="cuda") * 5,
            **{
                k: getattr(f, k).cuda()
                for k in (
                    "distogram_atom_idx",
                    "token_mask",
                    "atom_to_token",
                    "atom_mask",
                    "asym_id",
                )
            },
        )
    assert seen == [torch.bfloat16, torch.bfloat16]
    assert out.pae_logits.dtype == torch.float32 and out.plddt_logits.dtype == torch.float32
    if grad:
        out.plddt_logits.sum().backward()
        assert head.folding_trunk.layers[0].tri_mul_out.proj_in_signal.weight.grad is not None


def test_contracted_plddt_and_resolved_readouts_match_gather_backward() -> None:
    cfg = _cfg()
    torch.manual_seed(0)
    head = ConfidenceHead(cfg).train()
    with torch.no_grad():
        head.plddt_weight.normal_()
        head.resolved_weight.normal_()
    f = featurize([ChainSpec("MKV", "A"), ChainSpec("GG", "B")], pad_tokens_to=8)
    L, A = f.num_tokens, f.num_atoms
    single = torch.randn(2, L, cfg.inputs_token_width, requires_grad=True)
    atom_to_token = f.atom_to_token.expand(2, A)

    # Reference: gather single to atoms and index weight[slot].
    s_ref = single.detach().clone().requires_grad_(True)
    ln_p_ref = nn.LayerNorm(cfg.inputs_token_width, eps=cfg.layer_norm_eps)
    ln_p_ref.load_state_dict(head.plddt_layernorm.state_dict())
    w_p_ref = head.plddt_weight.detach().clone().requires_grad_(True)
    ln_r_ref = nn.LayerNorm(cfg.inputs_token_width, eps=cfg.layer_norm_eps)
    ln_r_ref.load_state_dict(head.resolved_layernorm.state_dict())
    w_r_ref = head.resolved_weight.detach().clone().requires_grad_(True)
    s_atoms = gather_token_to_atom(s_ref, atom_to_token)
    slot = intra_token_index(atom_to_token).clamp(max=w_p_ref.shape[0] - 1)
    p_ref = torch.einsum("...c,...cb->...b", ln_p_ref(s_atoms), w_p_ref[slot])
    r_ref = torch.einsum("...c,...cb->...b", ln_r_ref(s_atoms), w_r_ref[slot])

    p_got, r_got = head._atom_readouts(single, atom_to_token)
    torch.testing.assert_close(p_got, p_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(r_got, r_ref, rtol=1e-5, atol=1e-5)

    (p_ref.square().sum() + r_ref.square().sum()).backward()
    (p_got.square().sum() + r_got.square().sum()).backward()
    assert single.grad is not None and s_ref.grad is not None
    torch.testing.assert_close(single.grad, s_ref.grad, rtol=1e-4, atol=1e-4)
    assert head.plddt_weight.grad is not None and w_p_ref.grad is not None
    torch.testing.assert_close(head.plddt_weight.grad, w_p_ref.grad, rtol=1e-4, atol=1e-4)
    assert head.resolved_weight.grad is not None and w_r_ref.grad is not None
    torch.testing.assert_close(head.resolved_weight.grad, w_r_ref.grad, rtol=1e-4, atol=1e-4)
    assert head.plddt_layernorm.weight.grad is not None and ln_p_ref.weight.grad is not None
    torch.testing.assert_close(
        head.plddt_layernorm.weight.grad, ln_p_ref.weight.grad, rtol=1e-4, atol=1e-4
    )
    assert head.resolved_layernorm.weight.grad is not None and ln_r_ref.weight.grad is not None
    torch.testing.assert_close(
        head.resolved_layernorm.weight.grad, ln_r_ref.weight.grad, rtol=1e-4, atol=1e-4
    )


def test_return_pair_logits_false_matches_scores_and_releases_sole_owner_z(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc
    import weakref

    cfg = _cfg()
    torch.manual_seed(0)
    whole = ConfidenceHead(
        tiny_fold_config(
            plddt_bins=10, pae_bins=8, pde_bins=8, confidence_dist_bins=5, inference_chunk_size=None
        )
    ).eval()
    chunked = ConfidenceHead(
        tiny_fold_config(
            plddt_bins=10, pae_bins=8, pde_bins=8, confidence_dist_bins=5, inference_chunk_size=3
        )
    ).eval()
    chunked.load_state_dict(whole.state_dict())
    with torch.no_grad():
        whole.plddt_weight.normal_()
        whole.resolved_weight.normal_()
        chunked.load_state_dict(whole.state_dict())

    chains = [ChainSpec("MKV", "A"), ChainSpec("GG", "B")]
    f = featurize(chains, pad_tokens_to=8)
    g = torch.Generator().manual_seed(0)
    L, A = f.num_tokens, f.num_atoms
    s_inputs = torch.randn(1, L, cfg.single_inputs_width, generator=g)
    z_orig = torch.randn(1, L, L, cfg.pair_width, generator=g)
    relpos = torch.randn(1, L, L, cfg.pair_width, generator=g)
    coords = torch.randn(2, A, 3, generator=g) * 5

    with torch.no_grad():
        full_out = whole(
            s_inputs=s_inputs,
            z=z_orig,
            relpos=relpos,
            coords=coords,
            distogram_atom_idx=f.distogram_atom_idx,
            token_mask=f.token_mask,
            atom_to_token=f.atom_to_token,
            atom_mask=f.atom_mask,
            asym_id=f.asym_id,
        )

    z_box = [z_orig.clone()]
    z_ref = weakref.ref(z_box[0])
    z_alive_in_score: list[bool] = []
    real_score = chunked._score

    def wrapped_score(*args: object, **kwargs: object) -> ConfidenceOutput:
        gc.collect()
        z_alive_in_score.append(z_ref() is not None)
        return real_score(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(chunked, "_score", wrapped_score)
    with torch.no_grad():
        slim_out = chunked(
            s_inputs=s_inputs,
            z=z_box,
            relpos=relpos,
            coords=coords,
            distogram_atom_idx=f.distogram_atom_idx,
            token_mask=f.token_mask,
            atom_to_token=f.atom_to_token,
            atom_mask=f.atom_mask,
            asym_id=f.asym_id,
            return_pair_logits=False,
        )

    assert z_box == []
    assert z_alive_in_score == [False, False]
    assert slim_out.pae_logits is None and slim_out.pde_logits is None
    for name in (
        "plddt_logits",
        "plddt_per_atom",
        "plddt",
        "pae",
        "pde",
        "resolved_logits",
        "ptm",
        "iptm",
        "pair_chains_iptm",
        "complex_plddt",
        "complex_iplddt",
        "has_clash",
    ):
        torch.testing.assert_close(
            getattr(slim_out, name), getattr(full_out, name), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("grad", [False, True])
def test_confidence_single_residual_true_is_default_and_drops_double_add(grad: bool) -> None:
    cfg = _cfg()
    assert cfg.confidence_single_residual is True
    torch.manual_seed(0)
    head = ConfidenceHead(cfg).train(grad)
    with torch.no_grad():
        head.plddt_weight.normal_()
        head.resolved_weight.normal_()
    f = featurize([ChainSpec("MKV", "A"), ChainSpec("GG", "B")])
    g = torch.Generator().manual_seed(0)
    L, A = f.num_tokens, f.num_atoms
    s_inputs = torch.randn(1, L, cfg.single_inputs_width, generator=g)
    z = torch.randn(1, L, L, cfg.pair_width, generator=g)
    relpos = torch.randn(1, L, L, cfg.pair_width, generator=g)
    coords = torch.randn(1, A, 3, generator=g) * 5
    with torch.set_grad_enabled(grad):
        out = head(
            s_inputs=s_inputs,
            z=z,
            relpos=relpos,
            coords=coords,
            distogram_atom_idx=f.distogram_atom_idx,
            token_mask=f.token_mask,
            atom_to_token=f.atom_to_token,
            atom_mask=f.atom_mask,
            asym_id=f.asym_id,
        )
        base = head.input_embedder(s_inputs, z, relpos)
        rep = torch.gather(coords, 1, f.distogram_atom_idx[..., None].expand(-1, -1, 3))
        d = torch.cdist(rep, rep, compute_mode="donot_use_mm_for_euclid_dist")
        bins = (d.unsqueeze(-1) > head.boundaries).sum(-1).long()
        pair = base + head.dist_bin_pairwise_embed(bins)
        pair_mask = f.token_mask[:, :, None].float() * f.token_mask[:, None, :].float()
        scored = head.folding_trunk(pair, pair_mask).float()  # single residual only
        expected_pae = head.pae_head(head.pae_layernorm(scored))
    torch.testing.assert_close(out.pae_logits, expected_pae)


@pytest.mark.parametrize("grad", [False, True])
def test_confidence_pairformer_independent_of_trunk_block_type(grad: bool) -> None:
    from oplm.fold.trunk import PairformerBlock, PairOnlyBlock
    from oplm.model.norm import OplmRMSNorm

    cfg = tiny_fold_config(
        trunk_block_type="pair_only",
        confidence_block_type="pairformer",
        confidence_single_residual=True,
        single_width=48,
        single_heads=4,
        tri_attn_heads=2,
        tri_attn_head_dim=16,
        plddt_bins=10,
        pae_bins=8,
        pde_bins=8,
        confidence_dist_bins=5,
        norm_type="rmsnorm",
    )
    torch.manual_seed(0)
    head = ConfidenceHead(cfg).train(grad)
    assert isinstance(head.folding_trunk.layers[0], PairformerBlock)
    assert head.row_attention_pooling is None
    assert head.s_init_proj is not None
    assert head.s_init_proj.weight.shape == (48, cfg.single_inputs_width)
    assert head.plddt_weight.shape == (24, 48, 10)
    assert head.resolved_weight.shape == (24, 48, 2)
    assert isinstance(head.plddt_layernorm, OplmRMSNorm)
    assert isinstance(head.pae_layernorm, OplmRMSNorm)
    assert isinstance(head.pde_layernorm, OplmRMSNorm)
    assert isinstance(head.resolved_layernorm, OplmRMSNorm)
    assert isinstance(head.input_embedder.single_inputs_norm, OplmRMSNorm)
    assert isinstance(head.input_embedder.pair_norm, OplmRMSNorm)
    assert getattr(head.pae_head, "_is_output_head", False) is True
    assert getattr(head.pde_head, "_is_output_head", False) is True

    with torch.no_grad():
        head.plddt_weight.normal_()
        head.resolved_weight.normal_()
    f = featurize([ChainSpec("MKV", "A"), ChainSpec("GG", "B")])
    L, A = f.num_tokens, f.num_atoms
    s_inputs = torch.randn(1, L, cfg.single_inputs_width, requires_grad=grad)
    z = torch.randn(1, L, L, cfg.pair_width)
    relpos = torch.randn(1, L, L, cfg.pair_width)
    coords = torch.randn(1, A, 3) * 5
    with torch.set_grad_enabled(grad):
        out = head(
            s_inputs=s_inputs,
            z=z,
            relpos=relpos,
            coords=coords,
            distogram_atom_idx=f.distogram_atom_idx,
            token_mask=f.token_mask,
            atom_to_token=f.atom_to_token,
            atom_mask=f.atom_mask,
            asym_id=f.asym_id,
        )
    assert out.plddt_logits.shape == (1, A, 10)
    assert out.pae_logits is not None and out.pae_logits.shape == (1, L, L, 8)
    assert torch.isfinite(out.plddt_per_atom).all() and torch.isfinite(out.pae).all()
    if grad:
        (out.plddt_logits.sum() + out.pae_logits.sum()).backward()
        assert head.s_init_proj.weight.grad is not None
        assert head.folding_trunk.layers[0].single_attn.q_proj.weight.grad is not None

    # Reverse independence: pairformer trunk with pair_only confidence head.
    rev_cfg = tiny_fold_config(
        trunk_block_type="pairformer",
        confidence_block_type="pair_only",
        single_width=48,
        single_heads=4,
    )
    rev_head = ConfidenceHead(rev_cfg)
    assert isinstance(rev_head.folding_trunk.layers[0], PairOnlyBlock)
    assert rev_head.row_attention_pooling is not None and rev_head.s_init_proj is None


def test_confidence_supports_24_atoms_per_token_slot_23() -> None:
    cfg = _cfg()
    torch.manual_seed(0)
    head = ConfidenceHead(cfg).eval()
    pattern = torch.linspace(-1.0, 1.0, cfg.inputs_token_width)
    with torch.no_grad():
        head.plddt_weight.zero_()
        head.plddt_weight[23, :, 7] = pattern  # slot 23 distinct from slot 22
        head.plddt_layernorm.weight.fill_(1.0)
    single = pattern[None, None, :].clone()
    a2t = torch.zeros(1, 24, dtype=torch.long)
    plddt_logits, _ = head._atom_readouts(single, a2t)
    assert plddt_logits[0, 23, 7] > 0
    assert plddt_logits[0, 22, 7] == 0


def test_confidence_head_populates_has_clash_and_complex_iplddt() -> None:
    cfg = _cfg()
    torch.manual_seed(0)
    head = ConfidenceHead(cfg).eval()
    f = featurize([ChainSpec("MKV", "A"), ChainSpec("GG", "B")])
    L, A = f.num_tokens, f.num_atoms
    coords = torch.zeros(1, A, 3)
    coords[0, :24] = torch.tensor([0.0, 0.0, 0.0])
    coords[0, 24:] = torch.tensor([0.5, 0.0, 0.0])
    with torch.no_grad():
        out = head(
            s_inputs=torch.randn(1, L, cfg.single_inputs_width),
            z=torch.randn(1, L, L, cfg.pair_width),
            relpos=torch.zeros(1, L, L, cfg.pair_width),
            coords=coords,
            distogram_atom_idx=f.distogram_atom_idx,
            token_mask=f.token_mask,
            atom_to_token=f.atom_to_token,
            atom_mask=f.atom_mask,
            asym_id=f.asym_id,
            ref_element=f.ref_element,
        )
    assert out.has_clash.dtype == torch.bool and out.has_clash.tolist() == [True]
    assert out.complex_iplddt.shape == (1,) and torch.isfinite(out.complex_iplddt).all()

    # Bonding the clashing atoms removes the clash flag.
    bond_a = torch.zeros(1, 24 * 8, dtype=torch.long)
    bond_b = torch.zeros(1, 24 * 8, dtype=torch.long)
    k = 0
    for i in range(24):
        for j in range(24, 32):
            bond_a[0, k], bond_b[0, k] = i, j
            k += 1
    with torch.no_grad():
        out_bonded = head(
            s_inputs=torch.randn(1, L, cfg.single_inputs_width),
            z=torch.randn(1, L, L, cfg.pair_width),
            relpos=torch.zeros(1, L, L, cfg.pair_width),
            coords=coords,
            distogram_atom_idx=f.distogram_atom_idx,
            token_mask=f.token_mask,
            atom_to_token=f.atom_to_token,
            atom_mask=f.atom_mask,
            asym_id=f.asym_id,
            ref_element=f.ref_element,
            atom_bonds_src=bond_a,
            atom_bonds_dst=bond_b,
            atom_bonds_mask=torch.ones(1, k, dtype=torch.bool),
        )
    assert out_bonded.has_clash.tolist() == [False]
