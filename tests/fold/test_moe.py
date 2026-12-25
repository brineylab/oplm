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
