"""Pair-update blocks, the pair stack and the recurrence against transcribed upstream math."""

from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional as F

from oplm.fold.configuration_fold import FoldConfig
from oplm.fold.trunk import (
    ContractiveRecurrence,
    GatedMLP,
    NoRecurrence,
    PairformerBlock,
    PairOnlyBlock,
    PairStack,
    PairUpdateBlock,
    Recurrence,
    ResidualRecurrence,
    Transition,
    make_pair_block,
    make_recurrence,
    pair_stack_kwargs,
)

from .helpers import tiny_fold_config

_W = 32  # pair width (multiple of 32 for the trimul contract)


def _pair(b: int = 1, n: int = 6, w: int = _W, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, n, n, w, generator=g)


def test_gated_mlp_matches_upstream_swiglu_order() -> None:
    torch.manual_seed(0)
    mlp = GatedMLP(_W, 4 * _W)
    x = torch.randn(2, 5, _W)
    x1, x2 = mlp.gate_up_proj(x).chunk(
        2, dim=-1
    )  # upstream SwiGLUMLP: silu(FIRST half) * SECOND half
    torch.testing.assert_close(mlp(x), mlp.down_proj(F.silu(x1) * x2))
    assert mlp.gate_up_proj.bias is None and mlp.down_proj.bias is None


def test_transition_returns_delta_with_checkpoint_names() -> None:
    t = Transition(_W, 4)
    assert set(t.state_dict()) == {
        "norm.weight",
        "norm.bias",
        "mlp.gate_up_proj.weight",
        "mlp.down_proj.weight",
    }
    assert t.mlp.gate_up_proj.weight.shape == (8 * _W, _W)
    x = torch.randn(1, 3, 3, _W)
    torch.testing.assert_close(t(x), t.mlp(t.norm(x)))


def test_pair_update_block_is_the_upstream_residual_composition() -> None:
    torch.manual_seed(0)
    block = PairUpdateBlock(
        _W, expansion=4, dropout=0.25, eps=1e-5, chunk_size=64, trimul_backend="reference"
    )
    block.eval()  # dropout is a no-op in eval (and at p=0 in train)
    z = _pair()
    mask = torch.ones(1, 6, 6)
    mask[0, 4:, :] = mask[0, :, 4:] = 0.0
    expected = z + block.tri_mul_out(z, mask)
    expected = expected + block.tri_mul_in(expected, mask)
    expected = expected + block.pair_transition(expected)
    torch.testing.assert_close(block(z, mask), expected)
    names = set(block.state_dict())
    assert (
        "tri_mul_out.proj_in_signal.weight" in names
        and "tri_mul_out.proj_in_gate.weight" in names
        and "pair_transition.mlp.down_proj.weight" in names
    )
    assert not any("dropout" in n for n in names)


def test_row_shared_dropout_shares_the_mask_along_rows_and_rescales() -> None:
    torch.manual_seed(0)
    block = PairUpdateBlock(_W, dropout=0.5).train()
    delta = torch.ones(2, 7, 5, _W)
    out = block.dropout(delta)
    assert set(out.unique().tolist()) <= {0.0, 2.0}
    assert torch.equal(out[:, :1].expand_as(out), out)  # identical across the row axis


def test_pair_stack_checkpointing_matches_plain_gradients() -> None:
    torch.manual_seed(0)
    stack = PairStack(2, _W, trimul_backend="reference").train()
    z = _pair().requires_grad_(True)
    out = stack(z)
    (g_plain,) = torch.autograd.grad(out.square().sum(), z)
    stack.gradient_checkpointing = True
    (g_ckpt,) = torch.autograd.grad(stack(z).square().sum(), z)
    torch.testing.assert_close(g_ckpt, g_plain)
    assert [n for n, _ in stack.named_children()] == ["layers"] and len(stack.layers) == 2


def test_recurrence_dynamics_and_initial_values_match_upstream() -> None:
    rec = Recurrence(_W, coda_blocks=1, trimul_backend="reference")
    a, b = rec.dynamics()
    delta = F.softplus(rec.log_delta)
    torch.testing.assert_close(a, torch.exp(-delta * torch.exp(rec.log_state_decay)))
    torch.testing.assert_close(b, delta[:, None] * rec.input_matrix_continuous)
    # init: delta0 = 0.5 ln 5 -> a = sqrt(1/5); B = delta0 * I; out_proj = I
    torch.testing.assert_close(a, torch.full((_W,), math.sqrt(0.2)))
    torch.testing.assert_close(b, 0.5 * math.log(5.0) * torch.eye(_W))
    torch.testing.assert_close(rec.out_proj.weight, torch.eye(_W))
    assert set(rec.state_dict()) >= {
        "input_norm.weight",
        "log_delta",
        "log_state_decay",
        "input_matrix_continuous",
        "out_proj.weight",
        "output_stack.layers.0.tri_mul_out.norm_start.weight",
    }


def test_recurrence_init_state_is_truncated_normal_in_fp32_then_cast() -> None:
    rec = Recurrence(256, coda_blocks=1, trimul_backend="reference")
    like = torch.zeros(1, 40, 40, 256, dtype=torch.bfloat16)
    z0 = rec.init_state(like, generator=torch.Generator().manual_seed(0))
    std = math.sqrt(2.0 / (5.0 * 256))
    assert z0.dtype == torch.bfloat16 and z0.shape == like.shape
    assert (
        abs(z0.float().std().item() - std) < 0.1 * std and z0.float().abs().max() <= 3 * std + 1e-3
    )
    again = rec.init_state(like, generator=torch.Generator().manual_seed(0))
    assert torch.equal(z0, again)


def test_recurrence_run_matches_a_transcribed_loop() -> None:
    torch.manual_seed(0)
    rec = Recurrence(_W, coda_blocks=1, trimul_backend="reference").eval()
    trunk = PairStack(1, _W, trimul_backend="reference").eval()
    z_init, lm = _pair(seed=1), _pair(seed=2)
    mask = torch.ones(1, 6, 6)
    z0 = rec.init_state(z_init, generator=torch.Generator().manual_seed(3))

    with torch.no_grad():
        z, s_out = rec.run(trunk, lambda _t: z_init + lm, z0=z0, pair_mask=mask, num_loops=3)
        a, b_mat = rec.dynamics()
        a = a.view(1, 1, 1, -1)
        ref = z0
        for _ in range(3):
            injected = rec.input_norm(z_init + lm)
            ref = a * ref + F.linear(injected, b_mat)
            ref = trunk(ref, mask)
    assert s_out is None
    torch.testing.assert_close(z, ref)


def test_recurrence_grad_loops_truncate_backpropagation() -> None:
    torch.manual_seed(0)
    rec = Recurrence(_W, coda_blocks=1, trimul_backend="reference").train()
    trunk = PairStack(1, _W, trimul_backend="reference").train()
    z_init = _pair(seed=1).requires_grad_(True)
    z0 = rec.init_state(z_init.detach()).requires_grad_(True)
    z, s_out = rec.run(trunk, lambda _t: z_init, z0=z0, pair_mask=None, num_loops=3, grad_loops=1)
    assert s_out is None
    z.sum().backward()
    assert z0.grad is None  # the first two loops ran under no_grad
    assert z_init.grad is not None and rec.log_delta.grad is not None


def test_recurrence_rejects_negative_grad_loops() -> None:
    rec = Recurrence(_W, coda_blocks=1, trimul_backend="reference")
    z0 = _pair(seed=1)
    with pytest.raises(ValueError, match="grad_loops"):
        rec.run(
            PairStack(1, _W, trimul_backend="reference"),
            lambda _t: z0,
            z0=z0,
            pair_mask=None,
            num_loops=2,
            grad_loops=-1,
        )


def test_pair_stack_kwargs_come_from_config() -> None:
    cfg = FoldConfig(
        trunk_dropout=0.1,
        trimul_backend="reference",
        trimul_chunk_size=None,
        trimul_hidden_width=128,
        pair_ffn_type="geglu",
        norm_type="rmsnorm",
        dropout_mode="line",
    )
    kw = pair_stack_kwargs(cfg)
    assert kw == {
        "hidden_width": 128,
        "expansion": 4,
        "ffn_type": "geglu",
        "norm_type": "rmsnorm",
        "dropout": 0.1,
        "dropout_mode": "line",
        "eps": 1e-5,
        "chunk_size": None,
        "trimul_backend": "reference",
        "row_chunk_size": 128,
    }
    stack = PairStack(cfg.trunk_blocks, cfg.pair_width, **kw)
    assert len(stack.layers) == 24
    assert stack.layers[0].pair_transition.mlp.gate_up_proj.weight.shape == (2048, 256)
    assert stack.layers[0].tri_mul_out.proj_in_signal.weight.shape == (256, 256)


@pytest.mark.parametrize("bad", [{"expansion": 0}, {"dropout": 1.0}])
def test_block_rejects_bad_arguments(bad: dict) -> None:
    with pytest.raises(ValueError):
        PairUpdateBlock(_W, **bad)


@pytest.mark.parametrize("rows", [1, 4, 5, 64])  # 4 does not divide 7; 64 exceeds the rows
def test_transition_row_chunking_matches_the_whole_tensor_without_grad(rows: int) -> None:
    torch.manual_seed(0)
    whole = Transition(_W, 4)
    chunked = Transition(_W, 4, row_chunk_size=rows)
    chunked.load_state_dict(whole.state_dict())
    z = _pair(n=7)
    with torch.no_grad():
        torch.testing.assert_close(chunked(z), whole(z))


def test_transition_row_chunking_is_inference_only() -> None:
    """Under autograd chunking would only add a concat: the whole tensor runs, gradients flow."""
    torch.manual_seed(0)
    whole = Transition(_W, 4)
    chunked = Transition(_W, 4, row_chunk_size=2)
    chunked.load_state_dict(whole.state_dict())
    z = _pair(n=7).requires_grad_(True)
    out = chunked(z)
    assert out.grad_fn is not None and "Cat" not in type(out.grad_fn).__name__
    torch.testing.assert_close(out, whole(z))


def test_pair_update_block_row_chunking_matches_without_grad() -> None:
    torch.manual_seed(0)
    whole = PairUpdateBlock(_W, chunk_size=None, trimul_backend="reference")
    chunked = PairUpdateBlock(_W, chunk_size=None, trimul_backend="reference", row_chunk_size=3)
    chunked.load_state_dict(whole.state_dict())
    z, mask = _pair(n=7), torch.ones(1, 7, 7)
    with torch.no_grad():
        torch.testing.assert_close(chunked(z, mask), whole(z, mask))


def test_recurrence_nested_checkpointing_matches_plain_with_dropout_and_non_grad_z0() -> None:
    torch.manual_seed(0)
    rec = Recurrence(_W, coda_blocks=1, dropout=0.25, trimul_backend="reference").train()
    trunk = PairStack(2, _W, dropout=0.25, trimul_backend="reference").train()
    z_init = _pair(seed=1)
    z0 = rec.init_state(z_init, generator=torch.Generator().manual_seed(2))
    assert not z0.requires_grad
    mask = torch.ones(1, 6, 6)

    def run(ckpt: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
        rec.zero_grad(set_to_none=True)
        trunk.zero_grad(set_to_none=True)
        rec.gradient_checkpointing = ckpt
        trunk.gradient_checkpointing = ckpt
        torch.manual_seed(11)
        out, _ = rec.run(
            trunk,
            lambda _t: F.dropout(z_init, p=0.25, training=True),
            z0=z0,
            pair_mask=mask,
            num_loops=3,
            grad_loops=2,
        )
        out.square().sum().backward()
        grads = [p.grad.clone() for m in (rec, trunk) for p in m.parameters() if p.grad is not None]
        return out.detach(), grads

    out_plain, grads_plain = run(False)
    out_ckpt, grads_ckpt = run(True)
    assert len(grads_ckpt) == len(grads_plain) and len(grads_ckpt) > 0
    torch.testing.assert_close(out_ckpt, out_plain, rtol=1e-5, atol=1e-5)
    for g_c, g_p in zip(grads_ckpt, grads_plain, strict=True):
        torch.testing.assert_close(g_c, g_p, rtol=1e-5, atol=1e-5)


def test_aliases_preserve_backward_compatibility() -> None:
    assert PairUpdateBlock is PairOnlyBlock
    assert Recurrence is ContractiveRecurrence


@pytest.mark.parametrize("recurrence_type", ["contractive", "residual", "none"])
@pytest.mark.parametrize("trunk_block_type", ["pair_only", "pairformer"])
def test_trunk_and_recurrence_combinations_forward_backward(
    recurrence_type: str, trunk_block_type: str
) -> None:
    cfg = tiny_fold_config(
        trunk_block_type=trunk_block_type,
        recurrence_type=recurrence_type,
        single_width=32,
        single_heads=4,
        tri_attn_heads=2,
        tri_attn_head_dim=8,
    )
    stack = PairStack(cfg.trunk_blocks, cfg)
    rec = make_recurrence(cfg)
    z_in = torch.randn(1, 6, 6, cfg.pair_width, requires_grad=True)
    s_in = (
        torch.randn(1, 6, cfg.single_width, requires_grad=True)
        if trunk_block_type == "pairformer"
        else None
    )
    mask = torch.ones(1, 6, 6)
    tok_mask = torch.ones(1, 6, dtype=torch.bool)
    z_out, s_out = rec.run(
        stack,
        lambda _t: z_in,
        s_init=s_in,
        pair_mask=mask,
        token_mask=tok_mask,
        num_loops=3,
        grad_loops=1,
    )
    z_out = rec.readout(z_out, mask)
    loss = z_out.sum() + (s_out.sum() if s_out is not None else 0.0)
    loss.backward()
    assert z_in.grad is not None and torch.isfinite(z_in.grad).all()
    if s_in is not None:
        assert s_out is not None and s_in.grad is not None and torch.isfinite(s_in.grad).all()
    else:
        assert s_out is None
    if isinstance(rec.output_stack, PairStack):
        assert not rec.output_stack.is_pairformer


@pytest.mark.parametrize("ffn_type", ["swiglu", "geglu", "relu2"])
@pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm"])
def test_pair_only_block_supports_asymmetric_hidden_ffn_and_norm(
    ffn_type: str, norm_type: str
) -> None:
    block = PairOnlyBlock(
        _W,
        hidden_width=16,
        expansion=2,
        ffn_type=ffn_type,
        norm_type=norm_type,
        dropout_mode="none",
        trimul_backend="reference",
    )
    assert block.tri_mul_out.hidden_width == 16
    assert block.tri_mul_out.proj_in_signal.weight.shape == (32, _W)
    z = _pair().requires_grad_(True)
    out = block(z, torch.ones(1, 6, 6))
    out.sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_line_dropout_drops_rows_on_trimul_and_start_and_cols_on_end() -> None:
    """Spec §5.4: line dropout uses axis='row' on TriMul/TriAttn-start, 'col' on TriAttn-end."""
    torch.manual_seed(0)

    class _Ones(torch.nn.Module):
        def forward(self, z: torch.Tensor, _mask: torch.Tensor | None = None) -> torch.Tensor:
            return torch.ones_like(z)

    class _Zero(torch.nn.Module):
        def forward(self, z: torch.Tensor, _mask: torch.Tensor | None = None) -> torch.Tensor:
            return torch.zeros_like(z)

    def _check_axis(block: torch.nn.Module, active: str, expected: str) -> None:
        names = ("tri_mul_out", "tri_mul_in")
        if isinstance(block, PairformerBlock):
            names = (*names, "tri_attn_start", "tri_attn_end")
        for name in names:
            setattr(block, name, _Ones() if name == active else _Zero())
        z = torch.zeros(2, 5, 5, _W)
        if isinstance(block, PairformerBlock):
            out, _ = block(z, torch.zeros(2, 5, 24))
        else:
            out = block(z)
        ref = out[:, :, :1] if expected == "row" else out[:, :1, :]
        assert torch.equal(ref.expand_as(out), out)
        assert not torch.equal(out, torch.full_like(out, out[0, 0, 0, 0].item()))

    pair_only = PairOnlyBlock(
        _W, dropout=0.5, dropout_mode="line", trimul_backend="reference"
    ).train()
    pair_only.pair_transition = _Zero()
    assert pair_only.dropout.axis == "row"
    for name in ("tri_mul_out", "tri_mul_in"):
        _check_axis(pair_only, name, "row")

    pf = PairformerBlock(
        _W,
        single_width=24,
        single_heads=4,
        tri_attn_heads=2,
        tri_attn_head_dim=8,
        dropout=0.5,
        dropout_mode="line",
        attention_backend="dense",
        trimul_backend="reference",
    ).train()
    pf.pair_transition = _Zero()
    assert pf.dropout_row.axis == "row"
    assert pf.dropout_col.axis == "col"
    for name, axis in (
        ("tri_mul_out", "row"),
        ("tri_mul_in", "row"),
        ("tri_attn_start", "row"),
        ("tri_attn_end", "col"),
    ):
        _check_axis(pf, name, axis)


def test_pairformer_block_tags_and_masked_forward_backward() -> None:
    torch.manual_seed(0)
    block = PairformerBlock(
        _W,
        single_width=24,
        single_heads=4,
        tri_mul_hidden_width=16,
        tri_attn_heads=2,
        tri_attn_head_dim=8,
        pair_ffn_type="relu2",
        single_ffn_type="geglu",
        norm_type="rmsnorm",
        dropout=0.5,
        dropout_mode="line",
        attention_backend="dense",
        trimul_backend="reference",
    ).eval()
    assert block.single_attn.heads == 4
    assert getattr(block.single_attn.gate_proj, "_is_sigmoid_gate", False) is True
    z = _pair(b=2, n=5).requires_grad_(True)
    s = torch.randn(2, 5, 24, requires_grad=True)
    pair_mask = torch.ones(2, 5, 5)
    pair_mask[1] = 0.0  # fully masked batch row must stay finite
    tok_mask = torch.ones(2, 5, dtype=torch.bool)
    tok_mask[1] = False
    z_out, s_out = block(z, s, pair_mask, tok_mask)
    assert z_out.shape == z.shape and s_out.shape == s.shape
    (z_out.sum() + s_out.sum()).backward()
    assert torch.isfinite(z.grad).all() and torch.isfinite(s.grad).all()


def test_pair_stack_from_config_pairformer_checkpointing_and_force_pair_only() -> None:
    torch.manual_seed(0)
    cfg = tiny_fold_config(
        trunk_block_type="pairformer",
        single_width=32,
        single_heads=4,
        tri_attn_heads=2,
        tri_attn_head_dim=8,
        trunk_blocks=2,
    )
    stack = PairStack.from_config(cfg.trunk_blocks, cfg).train()
    assert stack.is_pairformer and isinstance(stack.layers[0], PairformerBlock)
    z = _pair().requires_grad_(True)
    s = torch.randn(1, 6, 32, requires_grad=True)
    mask = torch.ones(1, 6, 6)
    tok_mask = torch.ones(1, 6, dtype=torch.bool)
    with pytest.raises(ValueError, match="single tensor"):
        stack(z, mask)
    z_p, s_p = stack(z, mask, s=s, token_mask=tok_mask)
    gz_plain, gs_plain = torch.autograd.grad(z_p.square().sum() + s_p.square().sum(), (z, s))
    stack.gradient_checkpointing = True
    z_c, s_c = stack(z, mask, s=s, token_mask=tok_mask)
    gz_ckpt, gs_ckpt = torch.autograd.grad(z_c.square().sum() + s_c.square().sum(), (z, s))
    torch.testing.assert_close(gz_ckpt, gz_plain)
    torch.testing.assert_close(gs_ckpt, gs_plain)

    pair_only = PairStack.from_config(1, cfg, force_pair_only=True)
    assert not pair_only.is_pairformer and isinstance(pair_only.layers[0], PairOnlyBlock)
    assert isinstance(pair_only(z.detach(), mask), torch.Tensor)
    assert isinstance(make_pair_block(cfg), PairformerBlock)
    assert isinstance(make_pair_block(cfg, force_pair_only=True), PairOnlyBlock)


@pytest.mark.parametrize("recurrence_type", ["contractive", "residual"])
def test_pairformer_recycle_params_always_in_autograd_on_single_loop(recurrence_type: str) -> None:
    """Even at num_loops=1, recycle norm/proj must enter autograd (no unused DDP params)."""
    torch.manual_seed(0)
    cfg = tiny_fold_config(
        trunk_block_type="pairformer",
        recurrence_type=recurrence_type,
        single_width=32,
        single_heads=4,
        tri_attn_heads=2,
        tri_attn_head_dim=8,
    )
    stack = PairStack(cfg.trunk_blocks, cfg).train()
    rec = make_recurrence(cfg).train()
    assert rec.s_recycle_proj is not None and rec.s_recycle_norm is not None
    assert getattr(rec.s_recycle_proj, "_init_zero", False) is True
    assert torch.count_nonzero(rec.s_recycle_proj.weight) == 0
    if isinstance(rec, ResidualRecurrence):
        assert getattr(rec.z_recycle_proj, "_init_zero", False) is True
        assert torch.count_nonzero(rec.z_recycle_proj.weight) == 0

    z_in = _pair().requires_grad_(True)
    s_in = torch.randn(1, 6, 32, requires_grad=True)
    z_out, s_out = rec.run(
        stack,
        lambda _t: z_in,
        s_init=s_in,
        pair_mask=torch.ones(1, 6, 6),
        token_mask=torch.ones(1, 6, dtype=torch.bool),
        num_loops=1,
        grad_loops=1,
    )
    assert s_out is not None
    (z_out.sum() + s_out.sum()).backward()
    assert rec.s_recycle_proj.weight.grad is not None
    assert rec.s_recycle_norm.weight.grad is not None
    if isinstance(rec, ResidualRecurrence):
        assert rec.z_recycle_proj.weight.grad is not None
        assert rec.z_recycle_norm.weight.grad is not None


@pytest.mark.parametrize("recurrence_type", ["contractive", "residual", "none"])
def test_recurrence_does_not_double_call_inject_when_z0_is_none(recurrence_type: str) -> None:
    cfg = tiny_fold_config(recurrence_type=recurrence_type)
    stack = PairStack(cfg.trunk_blocks, cfg).train()
    rec = make_recurrence(cfg).train()
    calls: list[int] = []
    z_in = _pair().requires_grad_(True)

    def inject(t: int) -> torch.Tensor:
        calls.append(t)
        return z_in

    rec.gradient_checkpointing = True
    z_out, s_out = rec.run(stack, inject, num_loops=2, grad_loops=2)
    assert s_out is None
    if recurrence_type == "none":
        assert calls == [0]
    else:
        # loop 0 is cached for shape init without invoking inject(0) twice in forward
        assert calls.count(0) == 1 and calls.count(1) >= 1
    z_read = rec.readout(z_out, torch.ones(1, 6, 6))
    z_read.sum().backward()
    assert z_in.grad is not None and torch.isfinite(z_in.grad).all()


def test_residual_and_none_recurrence_coda_zero_use_identity_readout() -> None:
    z = _pair()
    mask = torch.ones(1, 6, 6)
    for rec in (
        ResidualRecurrence(_W, coda_blocks=0, trimul_backend="reference"),
        NoRecurrence(_W, coda_blocks=0, trimul_backend="reference"),
    ):
        assert isinstance(rec.output_stack, torch.nn.Identity)
        assert rec.readout(z, mask) is z


def test_residual_recurrence_grad_loops_truncate_and_nested_ckpt_matches() -> None:
    torch.manual_seed(0)
    cfg = tiny_fold_config(
        trunk_block_type="pairformer",
        recurrence_type="residual",
        single_width=32,
        single_heads=4,
        tri_attn_heads=2,
        tri_attn_head_dim=8,
        trunk_dropout=0.25,
    )
    rec = make_recurrence(cfg).train()
    trunk = PairStack(2, cfg).train()
    z_in = _pair(seed=1)
    s_in = torch.randn(1, 6, 32)
    z0 = rec.init_state(z_in)
    assert torch.count_nonzero(z0) == 0
    z0_req = z0.clone().requires_grad_(True)
    mask = torch.ones(1, 6, 6)
    tok_mask = torch.ones(1, 6, dtype=torch.bool)
    z_t, s_t = rec.run(
        trunk,
        lambda _t: z_in,
        z0=z0_req,
        s_init=s_in,
        pair_mask=mask,
        token_mask=tok_mask,
        num_loops=3,
        grad_loops=1,
    )
    assert s_t is not None
    (z_t.sum() + s_t.sum()).backward()
    assert z0_req.grad is None

    def run(ckpt: bool) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        rec.zero_grad(set_to_none=True)
        trunk.zero_grad(set_to_none=True)
        rec.gradient_checkpointing = ckpt
        trunk.gradient_checkpointing = ckpt
        torch.manual_seed(17)
        zo, so = rec.run(
            trunk,
            lambda _t: F.dropout(z_in, p=0.25, training=True),
            s_init=s_in,
            pair_mask=mask,
            token_mask=tok_mask,
            num_loops=3,
            grad_loops=2,
        )
        assert so is not None
        (zo.square().sum() + so.square().sum()).backward()
        grads = [p.grad.clone() for m in (rec, trunk) for p in m.parameters() if p.grad is not None]
        return zo.detach(), so.detach(), grads

    zp, sp, gp = run(False)
    zc, sc, gc = run(True)
    torch.testing.assert_close(zc, zp, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sc, sp, rtol=1e-5, atol=1e-5)
    assert len(gc) == len(gp) and len(gc) > 0
    for g_c, g_p in zip(gc, gp, strict=True):
        torch.testing.assert_close(g_c, g_p, rtol=1e-5, atol=1e-5)


def test_no_recurrence_runs_single_pass_with_outer_grad() -> None:
    rec = NoRecurrence(_W, coda_blocks=0, trimul_backend="reference")
    stack = PairStack(1, _W, trimul_backend="reference")
    z_in = _pair().requires_grad_(True)
    calls = 0

    def inject(_t: int) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return z_in

    z0 = rec.init_state(z_in.detach())
    assert torch.count_nonzero(z0) == 0
    z_out, s_out = rec.run(stack, inject, num_loops=5, grad_loops=1)
    assert calls == 1 and s_out is None
    z_out.sum().backward()
    assert z_in.grad is not None


def test_make_recurrence_rejects_unknown_type() -> None:
    cfg = tiny_fold_config()
    cfg.recurrence_type = "bogus"
    with pytest.raises(ValueError, match="recurrence_type"):
        make_recurrence(cfg)


def test_model_init_weights_respects_zero_init_recycle_proj() -> None:
    from oplm.fold.modeling_fold import OplmForFolding

    cfg = tiny_fold_config(
        trunk_block_type="pairformer",
        recurrence_type="residual",
        single_width=32,
        single_heads=4,
        tri_attn_heads=2,
        tri_attn_head_dim=8,
    )
    model = OplmForFolding(tiny_fold_config())
    rec = make_recurrence(cfg)
    assert isinstance(rec, ResidualRecurrence)
    assert rec.s_recycle_proj is not None
    torch.nn.init.ones_(rec.z_recycle_proj.weight)
    torch.nn.init.ones_(rec.s_recycle_proj.weight)
    model._init_weights(rec)
    assert torch.count_nonzero(rec.z_recycle_proj.weight) == 0
    assert torch.count_nonzero(rec.s_recycle_proj.weight) == 0


def test_pairstack_pairformer_precomputes_flex_block_mask_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from oplm.fold import attention as attention_mod
    from oplm.fold import trunk as trunk_mod

    torch.manual_seed(0)
    cfg_flex = tiny_fold_config(
        trunk_block_type="pairformer",
        single_width=32,
        single_heads=4,
        tri_attn_heads=2,
        tri_attn_head_dim=8,
        attention_backend="flex",
    )
    cfg_dense = tiny_fold_config(
        trunk_block_type="pairformer",
        single_width=32,
        single_heads=4,
        tri_attn_heads=2,
        tri_attn_head_dim=8,
        attention_backend="dense",
    )
    stack_flex = PairStack.from_config(3, cfg_flex).eval()
    stack_dense = PairStack.from_config(3, cfg_dense).eval()
    stack_dense.load_state_dict(stack_flex.state_dict())

    trunk_calls = 0
    attn_calls = 0
    orig_mask = attention_mod.pair_bias_block_mask

    def spy_trunk(*args: object, **kwargs: object) -> object:
        nonlocal trunk_calls
        trunk_calls += 1
        return orig_mask(*args, **kwargs)  # type: ignore[arg-type]

    def spy_attn(*args: object, **kwargs: object) -> object:
        nonlocal attn_calls
        attn_calls += 1
        return orig_mask(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(trunk_mod, "pair_bias_block_mask", spy_trunk)
    monkeypatch.setattr(attention_mod, "pair_bias_block_mask", spy_attn)

    b, n = 2, 16
    z = torch.randn(b, n, n, cfg_flex.pair_width)
    s = torch.randn(b, n, cfg_flex.single_width)
    token_mask = torch.ones(b, n, dtype=torch.bool)
    token_mask[0, 12:] = False
    pair_mask = token_mask[:, :, None].float() * token_mask[:, None, :].float()

    with torch.no_grad():
        z_flex, s_flex = stack_flex(z, pair_mask, s=s, token_mask=token_mask)
        z_dense, s_dense = stack_dense(z, pair_mask, s=s, token_mask=token_mask)

    assert trunk_calls == 1
    assert attn_calls == 0
    torch.testing.assert_close(z_flex, z_dense, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s_flex, s_dense, rtol=1e-4, atol=1e-4)
