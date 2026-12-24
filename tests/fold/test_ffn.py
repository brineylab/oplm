"""Modular fold norm, FFN, Transition, and pair dropout factories (src/oplm/fold/ffn.py)."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from oplm.fold.ffn import (
    GatedMLP,
    LineDropout,
    RowSharedDropout,
    SquaredReLUMLP,
    Transition,
    make_fold_ffn,
    make_fold_norm,
    make_pair_dropout,
    map_rows,
)
from oplm.model.norm import OplmLayerNorm, OplmRMSNorm


def test_make_fold_norm_variants_and_validation() -> None:
    ln = make_fold_norm(16, norm_type="layernorm", eps=1e-4)
    assert isinstance(ln, OplmLayerNorm)
    assert ln.bias is not None and ln.eps == 1e-4
    x = torch.randn(2, 4, 16)
    torch.testing.assert_close(ln(x), F.layer_norm(x, (16,), ln.weight, ln.bias, 1e-4))

    ln_nobias = make_fold_norm(16, norm_type="layernorm", bias=False)
    assert isinstance(ln_nobias, OplmLayerNorm) and ln_nobias.bias is None

    rms = make_fold_norm(16, norm_type="rmsnorm", eps=1e-5)
    assert isinstance(rms, OplmRMSNorm)
    torch.testing.assert_close(rms(x), F.rms_norm(x, (16,), rms.weight, 1e-5))

    with pytest.raises(ValueError, match="norm_type"):
        make_fold_norm(16, norm_type="groupnorm")


def test_make_fold_ffn_variants_and_validation() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16)

    swiglu = make_fold_ffn(16, 32, ffn_type="swiglu")
    assert isinstance(swiglu, GatedMLP)
    a, b = swiglu.gate_up_proj(x).chunk(2, dim=-1)
    torch.testing.assert_close(swiglu(x), swiglu.down_proj(F.silu(a) * b))

    geglu = make_fold_ffn(16, 32, ffn_type="geglu")
    assert isinstance(geglu, GatedMLP)
    a, b = geglu.gate_up_proj(x).chunk(2, dim=-1)
    torch.testing.assert_close(geglu(x), geglu.down_proj(F.gelu(a) * b))

    relu2 = make_fold_ffn(16, 32, ffn_type="relu2")
    assert isinstance(relu2, SquaredReLUMLP)
    torch.testing.assert_close(relu2(x), relu2.down_proj(F.relu(relu2.up_proj(x)).square()))
    assert relu2.up_proj.bias is None and relu2.down_proj.bias is None

    with pytest.raises(ValueError, match="ffn_type"):
        make_fold_ffn(16, 32, ffn_type="tanh")


@pytest.mark.parametrize("ffn_type", ["swiglu", "geglu", "relu2"])
@pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm"])
def test_transition_variants_and_row_chunking(ffn_type: str, norm_type: str) -> None:
    torch.manual_seed(0)
    t = Transition(16, expansion=3, ffn_type=ffn_type, norm_type=norm_type, row_chunk_size=None)
    x = torch.randn(1, 7, 7, 16)
    with torch.no_grad():
        full = t(x)
        t.row_chunk_size = 3
        chunked = t(x)
    torch.testing.assert_close(chunked, full)
    assert full.shape == x.shape


def test_map_rows_chunks_only_without_grad() -> None:
    seen: list[slice] = []

    def fn(sl: slice) -> torch.Tensor:
        seen.append(sl)
        return torch.arange(5)[sl].view(1, -1, 1).float()

    with torch.no_grad():
        out = map_rows(fn, 5, 2)
    assert seen == [slice(0, 2), slice(2, 4), slice(4, 6)]
    assert out.shape == (1, 5, 1)

    seen.clear()
    with torch.enable_grad():
        out_grad = map_rows(fn, 5, 2)
    assert seen == [slice(None)]
    assert out_grad.shape == (1, 5, 1)


def test_line_dropout_and_make_pair_dropout() -> None:
    torch.manual_seed(0)
    delta = torch.ones(2, 6, 5, 8)

    row_shared = make_pair_dropout(0.5, "row_shared")
    assert isinstance(row_shared, RowSharedDropout)
    out_rs = row_shared.train()(delta)
    assert set(out_rs.unique().tolist()) <= {0.0, 2.0}
    assert torch.equal(out_rs[:, :1].expand_as(out_rs), out_rs)

    row_line = make_pair_dropout(0.5, "line", axis="row")
    assert isinstance(row_line, LineDropout)
    out_r = row_line.train()(delta)
    assert set(out_r.unique().tolist()) <= {0.0, 2.0}
    assert torch.equal(out_r[:, :, :1, :].expand_as(out_r), out_r)
    assert not torch.equal(out_r[:, :1, :, :].expand_as(out_r), out_r)

    col_line = make_pair_dropout(0.5, "line", axis="col")
    assert isinstance(col_line, LineDropout)
    out_c = col_line.train()(delta)
    assert set(out_c.unique().tolist()) <= {0.0, 2.0}
    assert torch.equal(out_c[:, :1, :, :].expand_as(out_c), out_c)
    assert not torch.equal(out_c[:, :, :1, :].expand_as(out_c), out_c)

    assert torch.equal(row_line.eval()(delta), delta)
    assert torch.equal(LineDropout(0.0, axis="row").train()(delta), delta)

    none_drop = make_pair_dropout(0.5, "none")
    assert isinstance(none_drop, nn.Identity)
    assert torch.equal(none_drop(delta), delta)

    with pytest.raises(ValueError, match="axis"):
        LineDropout(0.1, axis="diag")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dropout"):
        LineDropout(1.0, axis="row")
    with pytest.raises(ValueError, match="mode"):
        make_pair_dropout(0.1, "spatial")
    with pytest.raises(ValueError, match="dropout"):
        make_pair_dropout(-0.1, "none")
