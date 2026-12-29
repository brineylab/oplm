"""Tests for GeometricMoE, modality group mappings, checkpoint replay guard, and bias updates."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from oplm.config import TrainConfig
from oplm.fold.data.vocab import MolType
from oplm.fold.moe import (
    NUM_1D_MODALITY_GROUPS,
    NUM_2D_MODALITY_GROUPS,
    GeometricMoE,
    _pack_routed_tokens,
    is_moe_recomputing,
    modality_1d_groups,
    modality_2d_groups,
    moe_checkpoint_context,
    sync_and_update_biases,
)
from oplm.model.configuration_oplm import OplmConfig
from oplm.training.optim import partition_optimizer_params


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"width": 0}, "width"),
        ({"width": True}, "width"),
        ({"ffn_hidden": 0}, "ffn_hidden"),
        ({"num_shared": -1}, "num_shared"),
        ({"num_routed": 0}, "num_routed"),
        ({"top_k": 0}, "top_k"),
        ({"num_routed": 4, "top_k": 5}, "top_k"),
        ({"expert_hidden": 0}, "expert_hidden"),
        ({"num_groups": 0}, "num_groups"),
        ({"diversity_floor": 0.0}, "diversity_floor"),
        ({"diversity_floor": float("nan")}, "diversity_floor"),
        ({"bias_lr_global": -1e-3}, "bias_lr_global"),
        ({"bias_lr_global": float("inf")}, "bias_lr_global"),
        ({"bias_lr_group": -1e-4}, "bias_lr_group"),
        ({"bias_leak": 0.0}, "bias_leak"),
        ({"bias_leak": 1.01}, "bias_leak"),
        ({"bias_clip": 0.0}, "bias_clip"),
        ({"bias_clip": float("nan")}, "bias_clip"),
    ],
)
def test_constructor_validation(kwargs: dict[str, object], match: str) -> None:
    params: dict[str, object] = {"width": 16, "ffn_hidden": 32}
    params.update(kwargs)
    with pytest.raises(ValueError, match=match):
        GeometricMoE(**params)  # ty: ignore[invalid-argument-type]


def test_default_expert_hidden_matches_active_flops() -> None:
    moe = GeometricMoE(width=16, ffn_hidden=48, num_shared=1, num_routed=8, top_k=2)
    assert moe.expert_hidden == 16
    small = GeometricMoE(width=8, ffn_hidden=2, num_shared=2, num_routed=4, top_k=2)
    assert small.expert_hidden == 1
    expected_pair = {64: 88, 128: 168, 256: 344, 512: 680}
    for width, expected in expected_pair.items():
        pair_moe = GeometricMoE(width, 4 * width)
        assert pair_moe.expert_hidden % 8 == 0
        assert pair_moe.expert_hidden == expected
    assert GeometricMoE(384, 1536).expert_hidden == 512
    assert GeometricMoE(768, 1536).expert_hidden == 512


def test_modality_1d_and_2d_groups_bijection_symmetry_and_row_slice() -> None:
    assert NUM_1D_MODALITY_GROUPS == 4
    assert NUM_2D_MODALITY_GROUPS == 14

    raw = torch.tensor([[-2, MolType.PROTEIN, MolType.DNA, MolType.RNA, MolType.LIGAND, 99]])
    g1 = modality_1d_groups(raw)
    assert g1.dtype == torch.long
    assert g1.tolist() == [[0, 0, 1, 2, 3, 3]]

    # 8 chains: two of each modality so every intra- and inter-chain pair appears.
    mol_type = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
    asym_id = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]])
    g2 = modality_2d_groups(mol_type, asym_id)
    assert g2.shape == (1, 8, 8)
    assert g2.dtype == torch.long
    assert torch.equal(g2, g2.transpose(1, 2))
    assert set(g2.unique().tolist()) == set(range(14))

    # Verify intra-chain indices 0..3 when tokens share asym_id.
    intra_mol = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3]])
    intra_asym = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3]])
    g2_intra = modality_2d_groups(intra_mol, intra_asym)
    for m in range(4):
        assert int(g2_intra[0, 2 * m, 2 * m + 1]) == m

    # Verify exact bijection of all 10 unordered inter-chain modality pairs to 4..13.
    expected = {
        (0, 0): 4,
        (0, 1): 5,
        (0, 2): 6,
        (0, 3): 7,
        (1, 1): 8,
        (1, 2): 9,
        (1, 3): 10,
        (2, 2): 11,
        (2, 3): 12,
        (3, 3): 13,
    }
    for (m_i, m_j), exp_id in expected.items():
        j = m_j + 4 if m_i == m_j else m_j
        assert int(g2[0, m_i, j]) == exp_id
        assert int(g2[0, j, m_i]) == exp_id

    # Verify block-local row_slice matches slicing the full matrix.
    sl = slice(2, 6)
    g2_slice = modality_2d_groups(mol_type, asym_id, row_slice=sl)
    assert g2_slice.shape == (1, 4, 8)
    assert torch.equal(g2_slice, g2[:, sl, :])


def test_pack_routed_tokens_and_grouped_mm_parity() -> None:
    torch.manual_seed(0)
    moe = GeometricMoE(
        width=16, ffn_hidden=32, num_shared=1, num_routed=4, top_k=2, expert_hidden=8
    )
    x_flat = torch.randn(5, 16, dtype=torch.bfloat16)
    # Intentionally omit expert 1 to verify empty-group handling in both paths.
    top_idx = torch.tensor([[0, 2], [2, 3], [0, 3], [2, 2], [3, 0]], dtype=torch.long)
    x_sorted, perm, slot_perm, offs = _pack_routed_tokens(x_flat, top_idx, num_routed=4)

    assert offs.dtype == torch.int32
    assert offs.tolist() == [3, 3, 7, 10]
    assert x_sorted.shape == (10, 16)
    assert torch.equal(x_sorted, x_flat.index_select(0, perm))
    assert top_idx.reshape(-1).index_select(0, slot_perm).tolist() == [
        0,
        0,
        0,
        2,
        2,
        2,
        2,
        3,
        3,
        3,
    ]

    moe_g = copy.deepcopy(moe).to(torch.bfloat16)
    moe_e = copy.deepcopy(moe).to(torch.bfloat16)
    x_g = x_flat.clone().requires_grad_(True)
    x_e = x_flat.clone().requires_grad_(True)
    xs_g, _, _, offs_g = _pack_routed_tokens(x_g, top_idx, num_routed=4)
    xs_e, _, _, offs_e = _pack_routed_tokens(x_e, top_idx, num_routed=4)

    out_g = moe_g._dispatch_routed_grouped_mm(xs_g, offs_g)
    out_e = moe_e._dispatch_routed_eager(xs_e, offs_e, x_e[:0])
    torch.testing.assert_close(out_g, out_e, rtol=1e-2, atol=2e-2)

    grad_out = torch.randn_like(out_g)
    (out_g * grad_out).sum().backward()
    (out_e * grad_out).sum().backward()
    torch.testing.assert_close(x_g.grad, x_e.grad, rtol=2e-2, atol=2e-2)
    for e_idx in range(moe.num_routed):
        eg = moe_g.experts[e_idx]
        ee = moe_e.experts[e_idx]
        assert eg.gate_up_proj.weight.grad is not None
        assert eg.down_proj.weight.grad is not None
        assert ee.gate_up_proj.weight.grad is not None
        assert ee.down_proj.weight.grad is not None
        torch.testing.assert_close(
            eg.gate_up_proj.weight.grad, ee.gate_up_proj.weight.grad, rtol=2e-2, atol=2e-2
        )
        torch.testing.assert_close(
            eg.down_proj.weight.grad, ee.down_proj.weight.grad, rtol=2e-2, atol=2e-2
        )


def test_forward_backward_3d_4d_parity_and_unused_expert_grads() -> None:
    torch.manual_seed(1)
    moe = GeometricMoE(width=12, ffn_hidden=24, num_shared=1, num_routed=4, top_k=2)

    # 3D parity check against explicit naive loop.
    x3 = torch.randn(2, 5, 12, requires_grad=True)
    g3 = torch.randint(0, 4, (2, 5))
    y3 = moe(x3, group_ids=g3)
    assert y3.shape == x3.shape and y3.dtype == x3.dtype

    with torch.no_grad():
        xf = x3.detach().reshape(-1, 12)
        gf = g3.reshape(-1)
        aff = torch.sigmoid(moe.router(xf.float()))
        scores = aff + moe.bias_global.unsqueeze(0) + moe.bias_group[gf]
        top_idx = torch.topk(scores, k=2, dim=-1).indices
        a_sel = aff.gather(1, top_idx)
        w = a_sel / (a_sel.sum(dim=-1, keepdim=True) + 1e-9)
        ref = moe.shared_experts[0](xf)
        for t in range(xf.shape[0]):
            for k in range(2):
                ref[t] = ref[t] + w[t, k] * moe.experts[int(top_idx[t, k])](xf[t : t + 1]).squeeze(
                    0
                )
        torch.testing.assert_close(y3, ref.reshape(x3.shape), rtol=1e-5, atol=1e-5)

    y3.sum().backward()
    assert x3.grad is not None and torch.isfinite(x3.grad).all()
    assert moe.router.weight.grad is not None and torch.isfinite(moe.router.weight.grad).all()

    # 4D input with forced unused experts (experts 2 and 3 get 0 tokens): DDP-safe grads.
    moe.zero_grad()
    with torch.no_grad():
        moe.bias_global.copy_(torch.tensor([10.0, 10.0, -10.0, -10.0]))
        moe._pending_counts_global.zero_()
        moe._pending_counts_group.zero_()
    x4 = torch.randn(2, 3, 4, 12, requires_grad=True)
    g4 = torch.zeros((2, 3, 4), dtype=torch.long)
    y4 = moe(x4, group_ids=g4)
    assert y4.shape == x4.shape
    assert moe._pending_counts_global.tolist() == [24.0, 24.0, 0.0, 0.0]
    y4.sum().backward()
    assert x4.grad is not None and torch.isfinite(x4.grad).all()
    for p_name, p in moe.named_parameters():
        assert p.grad is not None, f"unused parameter {p_name} had None grad"
        assert torch.isfinite(p.grad).all(), f"parameter {p_name} had non-finite grad"


def test_forward_no_shared_and_empty_tokens() -> None:
    moe = GeometricMoE(width=8, ffn_hidden=16, num_shared=0, num_routed=2, top_k=1)
    x = torch.randn(2, 3, 8, requires_grad=True)
    y = moe(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    moe.zero_grad()
    moe._pending_counts_global.zero_()
    x_empty = torch.randn(0, 3, 8, requires_grad=True)
    y_empty = moe(x_empty)
    assert y_empty.shape == x_empty.shape
    assert moe._pending_counts_global.sum().item() == 0.0
    y_empty.sum().backward()
    assert x_empty.grad is not None


def test_pure_bfloat16_keeps_fp32_biases_and_runs_forward_backward() -> None:
    torch.manual_seed(4)
    moe = GeometricMoE(
        width=16,
        ffn_hidden=32,
        num_routed=4,
        top_k=2,
        num_groups=2,
        diversity_floor=3.0,
        bias_lr_global=1e-3,
        bias_lr_group=1e-4,
        bias_leak=1.0,
    ).to(torch.bfloat16)
    assert moe.bias_global.dtype == torch.float32
    assert moe.bias_group.dtype == torch.float32
    assert moe._pending_counts_global.dtype == torch.float32
    assert moe._pending_counts_group.dtype == torch.float32

    x_bf16 = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    y_bf16 = moe(x_bf16, group_ids=torch.zeros((2, 5), dtype=torch.long))
    assert y_bf16.dtype == torch.bfloat16 and torch.isfinite(y_bf16).all()
    y_bf16.sum().backward()
    assert x_bf16.grad is not None and torch.isfinite(x_bf16.grad).all()
    for p_name, p in moe.named_parameters():
        assert p.grad is not None, f"{p_name} had None grad"
        assert torch.isfinite(p.grad).all(), f"{p_name} had non-finite grad"

    moe.zero_grad()
    x_empty = torch.randn(2, 0, 16, dtype=torch.bfloat16, requires_grad=True)
    y_empty = moe(x_empty)
    assert y_empty.shape == x_empty.shape and y_empty.dtype == torch.bfloat16
    y_empty.sum().backward()
    assert x_empty.grad is not None and torch.isfinite(x_empty.grad).all()
    for p_name, p in moe.named_parameters():
        assert p.grad is not None, f"{p_name} had None grad on empty input"
        assert torch.isfinite(p.grad).all(), f"{p_name} had non-finite grad on empty input"

    with torch.no_grad():
        moe.bias_group[0].fill_(0.02)
        moe._pending_counts_group.copy_(torch.tensor([[10.0, 0.0, 0.0, 0.0], [5.0, 5.0, 5.0, 5.0]]))
        moe._pending_counts_global.copy_(moe._pending_counts_group.sum(dim=0))
    metrics = sync_and_update_biases(moe, stepped=True)
    assert moe.bias_global.dtype == torch.float32
    assert moe.bias_group.dtype == torch.float32
    assert float(moe.bias_global[0]) == pytest.approx(-1e-3, abs=1e-7)
    assert torch.allclose(moe.bias_global[1:], torch.full((3,), 1e-3), atol=1e-7)
    assert float(moe.bias_group[0, 0]) == pytest.approx(0.02 - 1e-4, abs=1e-7)
    assert torch.allclose(moe.bias_group[0, 1:], torch.full((3,), 0.02 + 1e-4), atol=1e-7)
    assert metrics["moe_max_bias_abs"] == pytest.approx(0.02 + 1e-4, abs=1e-7)


def test_checkpoint_replay_guard_prevents_double_counting() -> None:
    torch.manual_seed(2)
    assert not is_moe_recomputing()
    moe_plain = GeometricMoE(width=16, ffn_hidden=32, num_shared=1, num_routed=4, top_k=2)
    moe_ckpt = copy.deepcopy(moe_plain)

    x_plain = torch.randn(2, 6, 16, requires_grad=True)
    x_ckpt = x_plain.detach().clone().requires_grad_(True)
    group_ids = torch.tensor([[0, 0, 1, 1, 2, 2], [3, 3, 0, 1, 2, 3]])
    valid_mask = torch.tensor([[True, True, True, False, True, False], [True] * 6])

    y_plain = moe_plain(x_plain, group_ids=group_ids, valid_mask=valid_mask)
    y_plain.sum().backward()

    def _run_ckpt(inp: torch.Tensor) -> torch.Tensor:
        return moe_ckpt(inp, group_ids=group_ids, valid_mask=valid_mask)

    y_ckpt = checkpoint(
        _run_ckpt,
        x_ckpt,
        use_reentrant=False,
        context_fn=moe_checkpoint_context,
    )
    assert isinstance(y_ckpt, torch.Tensor)
    y_ckpt.sum().backward()
    assert not is_moe_recomputing()

    torch.testing.assert_close(y_ckpt, y_plain)
    torch.testing.assert_close(x_ckpt.grad, x_plain.grad)
    assert torch.equal(moe_ckpt._pending_counts_global, moe_plain._pending_counts_global)
    assert torch.equal(moe_ckpt._pending_counts_group, moe_plain._pending_counts_group)
    expected_total = float(valid_mask.sum().item() * moe_plain.top_k)
    assert float(moe_ckpt._pending_counts_global.sum().item()) == expected_total
    assert float(moe_ckpt._pending_counts_group.sum().item()) == expected_total

    # Eval and no_grad do not accumulate stats.
    moe_eval = copy.deepcopy(moe_plain)
    moe_eval.eval()
    moe_eval._pending_counts_global.zero_()
    moe_eval._pending_counts_group.zero_()
    _ = moe_eval(x_plain.detach(), group_ids=group_ids, valid_mask=valid_mask)
    assert float(moe_eval._pending_counts_global.sum().item()) == 0.0
    assert float(moe_eval._pending_counts_group.sum().item()) == 0.0

    moe_eval.train()
    with torch.no_grad():
        _ = moe_eval(x_plain.detach(), group_ids=group_ids, valid_mask=valid_mask)
    assert float(moe_eval._pending_counts_global.sum().item()) == 0.0


def test_sync_and_update_biases_skewed_balanced_and_skipped() -> None:
    empty_metrics = sync_and_update_biases(nn.Linear(4, 4))
    assert empty_metrics == {}

    moe = GeometricMoE(
        width=8,
        ffn_hidden=16,
        num_routed=4,
        top_k=1,
        num_groups=2,
        diversity_floor=3.0,
        bias_lr_global=0.02,
        bias_lr_group=0.01,
        bias_leak=0.9,
        bias_clip=0.025,
    )
    with torch.no_grad():
        # Group 0 is collapsed onto expert 0 (D_0 = 1.0 < 3.0).
        # Group 1 is balanced across all 4 experts (D_1 = 4.0 >= 3.0).
        moe.bias_group[1].copy_(torch.tensor([0.02, -0.02, 0.01, -0.01]))
        prev_g1 = moe.bias_group[1].clone()
        moe._pending_counts_group.copy_(torch.tensor([[10.0, 0.0, 0.0, 0.0], [5.0, 5.0, 5.0, 5.0]]))
        moe._pending_counts_global.copy_(moe._pending_counts_group.sum(dim=0))

    metrics = sync_and_update_biases(moe, stepped=True)
    assert float(moe._pending_counts_global.sum().item()) == 0.0
    assert float(moe._pending_counts_group.sum().item()) == 0.0
    assert metrics["moe_min_eff_experts"] == pytest.approx(1.0, abs=1e-4)
    assert metrics["moe_mean_eff_experts"] == pytest.approx(2.5, abs=1e-4)
    assert metrics["moe_max_bias_abs"] <= 0.025 + 1e-7

    # Skewed group 0 lowers expert 0 and raises experts 1..3.
    assert float(moe.bias_group[0, 0]) == pytest.approx(-0.01)
    assert torch.allclose(moe.bias_group[0, 1:], torch.full((3,), 0.01))
    # Global bias lowered expert 0, raised experts 1..3, and clamped to bias_clip.
    assert float(moe.bias_global[0]) == pytest.approx(-0.02)
    assert torch.allclose(moe.bias_global[1:], torch.full((3,), 0.02))
    # Balanced group 1 only applied leak without pushing biases further.
    torch.testing.assert_close(moe.bias_group[1], prev_g1 * 0.9)

    # Skipped step zeroes pending counts without mutating biases.
    snap_global = moe.bias_global.clone()
    snap_group = moe.bias_group.clone()
    with torch.no_grad():
        moe._pending_counts_global.fill_(9.0)
        moe._pending_counts_group.fill_(3.0)
    assert sync_and_update_biases(moe, stepped=False) == {}
    assert float(moe._pending_counts_global.sum().item()) == 0.0
    assert float(moe._pending_counts_group.sum().item()) == 0.0
    assert torch.equal(moe.bias_global, snap_global)
    assert torch.equal(moe.bias_group, snap_group)


def test_router_output_head_and_muon_partition() -> None:
    class _Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = OplmConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2)
            self.moe = GeometricMoE(width=16, ffn_hidden=32, num_shared=1, num_routed=4, top_k=2)

    wrapper = _Wrapper()
    assert getattr(wrapper.moe.router, "_is_output_head", False) is True
    assert wrapper.moe._ema_average_buffers == frozenset({"bias_global", "bias_group"})

    groups = partition_optimizer_params(wrapper, TrainConfig(optimizer="muon"))
    muon_ids = {id(p) for g in groups.muon_groups for p in g.params}
    adamw_ids = {id(p) for g in groups.adamw_groups for p in g.params}

    assert id(wrapper.moe.router.weight) in adamw_ids
    assert id(wrapper.moe.router.weight) not in muon_ids
    for expert in (*wrapper.moe.shared_experts, *wrapper.moe.experts):
        assert id(expert.gate_up_proj.weight) in muon_ids
        assert id(expert.down_proj.weight) in muon_ids


def _moe_fold_overrides(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "use_lm": True,
        "lm_hidden_size": 32,
        "lm_num_hidden_states": 3,
        "trunk_block_type": "pairformer",
        "pair_ffn_type": "moe",
        "single_ffn_type": "moe",
        "diffusion_ffn_type": "moe",
        "interaction_constraints_enabled": True,
        "coda_blocks": 1,
        "confidence_enabled": True,
        "moe_num_shared": 1,
        "moe_num_routed": 4,
        "moe_top_k": 2,
        "moe_diversity_floor": 4.0,
        "moe_bias_lr_global": 0.02,
        "moe_bias_lr_group": 0.01,
    }
    base.update(overrides)
    return base


def _moe_modules(module: nn.Module) -> list[tuple[str, GeometricMoE]]:
    return [(name, m) for name, m in module.named_modules() if isinstance(m, GeometricMoE)]


def test_fold_moe_scope_and_muon_partition() -> None:
    from oplm.fold.modeling_fold import OplmForFolding
    from tests.fold.helpers import tiny_fold_config

    torch.manual_seed(0)
    model = OplmForFolding(tiny_fold_config(**_moe_fold_overrides()))

    # MoE lives in folding_trunk (pair + single) and structure_head.token_transformer only.
    assert isinstance(model.folding_trunk.layers[0].pair_transition.mlp, GeometricMoE)
    assert model.folding_trunk.layers[0].pair_transition.mlp.num_groups == 14
    assert isinstance(model.folding_trunk.layers[0].single_transition.mlp, GeometricMoE)
    assert model.folding_trunk.layers[0].single_transition.mlp.num_groups == 4
    assert isinstance(model.structure_head.token_transformer.layers[0].mlp, GeometricMoE)
    assert model.structure_head.token_transformer.layers[0].mlp.num_groups == 4

    # All other stacks stay strictly dense (zero GeometricMoE instances).
    assert model.lm_encoder is not None
    assert model.confidence_head is not None
    for label, sub in (
        ("lm_encoder", model.lm_encoder),
        ("parcae.output_stack", model.parcae.output_stack),
        ("structure_head.conditioning", model.structure_head.conditioning),
        ("structure_head.atom_encoder", model.structure_head.atom_encoder),
        ("structure_head.atom_decoder", model.structure_head.atom_decoder),
        ("confidence_head", model.confidence_head),
    ):
        assert _moe_modules(sub) == [], f"unexpected GeometricMoE in {label}"

    # Buffers stay zero after HF post_init().
    for name, moe in _moe_modules(model):
        assert torch.equal(moe.bias_global, torch.zeros_like(moe.bias_global)), name
        assert torch.equal(moe.bias_group, torch.zeros_like(moe.bias_group)), name

    # Muon places every expert/shared_expert 2D linear weight in Muon and every router in AdamW.
    groups = partition_optimizer_params(model, TrainConfig(optimizer="muon"))
    muon_ids = {id(p) for g in groups.muon_groups for p in g.params}
    adamw_ids = {id(p) for g in groups.adamw_groups for p in g.params}
    for name, moe in _moe_modules(model):
        assert id(moe.router.weight) in adamw_ids, f"{name}.router.weight not in AdamW"
        assert id(moe.router.weight) not in muon_ids, f"{name}.router.weight leaked into Muon"
        for expert in (*moe.shared_experts, *moe.experts):
            assert id(expert.gate_up_proj.weight) in muon_ids, name
            assert id(expert.down_proj.weight) in muon_ids, name


def test_fold_moe_checkpointing_matches_uncheckpointed_counts(
    parsed,
) -> None:
    import numpy as np

    from oplm.fold.data.collate import collate_examples
    from oplm.fold.data.featurize import featurize_complex
    from oplm.fold.modeling_fold import OplmForFolding, TrainSettings
    from tests.fold.helpers import tiny_fold_config, tiny_lm

    torch.manual_seed(7)
    cfg = tiny_fold_config(
        **_moe_fold_overrides(
            pair_dropout=0.0,
            trunk_dropout=0.0,
            lm_input_mask_fraction=0.0,
            recurrence_grad_loops=2,
            confidence_enabled=False,
        )
    )
    plain = OplmForFolding(cfg).train()
    plain.attach_lm(tiny_lm())
    ckpt_model = copy.deepcopy(plain).train()
    ckpt_model.gradient_checkpointing_enable()

    ex = featurize_complex(parsed("1crn").select_tokens(np.arange(6)))
    batch = collate_examples([ex], crop_size=8, pad_tokens_to_multiple=1)

    settings_plain = TrainSettings(diffusion_samples=2, diffusion_microbatch=2)
    settings_ckpt = TrainSettings(diffusion_samples=2, diffusion_microbatch=1)

    torch.manual_seed(123)
    out_plain = plain(batch.features, targets=batch.targets, train=settings_plain, num_loops=2)
    out_plain.loss.backward()

    torch.manual_seed(123)
    out_ckpt = ckpt_model(batch.features, targets=batch.targets, train=settings_ckpt, num_loops=2)
    out_ckpt.loss.backward()

    torch.testing.assert_close(out_ckpt.loss, out_plain.loss, rtol=1e-5, atol=1e-5)
    plain_moes = dict(_moe_modules(plain))
    ckpt_moes = dict(_moe_modules(ckpt_model))
    assert set(plain_moes) == set(ckpt_moes)
    assert len(plain_moes) == 3
    for name in plain_moes:
        assert float(plain_moes[name]._pending_counts_global.sum().item()) > 0.0
        assert torch.equal(
            ckpt_moes[name]._pending_counts_global,
            plain_moes[name]._pending_counts_global,
        ), name
        assert torch.equal(
            ckpt_moes[name]._pending_counts_group,
            plain_moes[name]._pending_counts_group,
        ), name


def test_fold_moe_trainer_updates_ema_biases_and_resumes(
    tmp_path, fixture_dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    from safetensors.torch import load_file

    from oplm.training.trainer import Trainer
    from tests.fold.helpers import TINY_FOLD_MODEL, tiny_fold_run_cfg, tiny_lm
    from tests.training.conftest import configure_accelerator_device

    configure_accelerator_device("cpu", monkeypatch)
    lm_dir = tmp_path / "lm"
    tiny_lm().save_pretrained(lm_dir)

    def make_cfg(out_dir, *, max_steps: int, resume_from: str | None = None):
        cfg = tiny_fold_run_cfg(
            out_dir,
            fixture_dataset,
            lm_dir,
            max_steps=max_steps,
            batch_size=1,
            save_every=2,
            ema_decay=0.5,
            resume_from=resume_from,
            seed=3,
        )
        cfg.train.optimizer = "muon"
        assert cfg.fold is not None
        cfg.fold.diffusion_samples = 2
        cfg.fold.diffusion_microbatch = 1
        cfg.fold.confidence_rollout_steps = 1
        cfg.fold.model = {
            **TINY_FOLD_MODEL,
            **_moe_fold_overrides(
                pair_ffn_type="moe",
                single_ffn_type="moe",
                diffusion_ffn_type="moe",
                moe_diversity_floor=4.0,
            ),
        }
        return cfg

    trainer = Trainer(make_cfg(tmp_path / "run", max_steps=2))
    seen_post_keys: set[str] = set()
    orig_log_step = trainer._log_step

    def _capture_log_step(loss: float) -> None:
        seen_post_keys.update(trainer._window_metric_sums)
        orig_log_step(loss)

    monkeypatch.setattr(trainer, "_log_step", _capture_log_step)
    trainer.train()
    seen_post_keys.update(trainer._window_metric_sums)
    assert {"moe_max_bias_abs", "moe_min_eff_experts", "moe_mean_eff_experts"} <= seen_post_keys

    ckpt = tmp_path / "run" / "checkpoint-2"
    live_sd = load_file(str(ckpt / "hf" / "model.safetensors"))
    ema_sd = load_file(str(ckpt / "hf_ema" / "model.safetensors"))
    bias_keys = sorted(k for k in live_sd if k.endswith(("bias_global", "bias_group")))
    assert bias_keys
    assert any(k.startswith("folding_trunk.") for k in bias_keys)
    assert any(k.startswith("structure_head.token_transformer.") for k in bias_keys)
    for key in bias_keys:
        assert live_sd[key].abs().max().item() > 0.0, f"{key} did not update"
        assert not torch.equal(live_sd[key], ema_sd[key]), (
            f"{key} EMA buffer was overwritten with live buffer"
        )

    resumed = Trainer(make_cfg(tmp_path / "run", max_steps=3, resume_from=str(ckpt)))
    assert resumed.global_step == 2 and int(resumed._ema.n_averaged) == 2
    resumed.train()
    assert resumed.global_step == 3 and int(resumed._ema.n_averaged) == 3


def test_moe_checkpoint_helper_compiles_without_double_counting() -> None:
    from oplm.fold.moe import moe_checkpoint

    torch.manual_seed(0)
    moe = GeometricMoE(width=16, ffn_hidden=32, num_shared=1, num_routed=4, top_k=2, num_groups=4)

    class _CkptWrapper(nn.Module):
        def __init__(self, inner: GeometricMoE) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return moe_checkpoint(
                lambda t: self.inner(t, valid_mask=mask),
                x,
                has_moe=True,
            )

    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[:, 4:] = False  # 2 * 4 = 8 valid tokens -> 16 counts per forward

    # Eager check (detects recompute without installing TorchDispatchMode)
    x = torch.randn(2, 5, 16, requires_grad=True)
    _CkptWrapper(moe)(x, mask).sum().backward()
    assert int(moe._pending_counts_global.sum().item()) == 2 * 4 * 2
    sync_and_update_biases(moe, stepped=False)

    # Compiled checks (aot_eager and inductor; both stay 1x even if inner code graph-breaks)
    for backend in ("aot_eager", "inductor"):
        compiled = torch.compile(_CkptWrapper(moe), backend=backend)
        x2 = torch.randn(2, 5, 16, requires_grad=True)
        compiled(x2, mask).sum().backward()
        assert int(moe._pending_counts_global.sum().item()) == 2 * 4 * 2
        sync_and_update_biases(moe, stepped=False)
