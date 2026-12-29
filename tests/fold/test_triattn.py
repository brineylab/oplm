"""Triangle attention: AF2 Alg. 13/14 parity, masking, chunking, norms, and cuEq dispatch."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

import oplm.fold.triattn as triattn_mod
from oplm.fold.triattn import (
    TriangleAttention,
    cueq_triattn_available,
    resolve_triattn_path,
)


def _alg13_starting(
    z: torch.Tensor, mask: torch.Tensor | None, m: TriangleAttention
) -> torch.Tensor:
    """AlphaFold2 Alg. 13 (TriangleAttentionStartingNode), transcribed directly."""
    b, n, _n2, _c = z.shape
    h, d = m.heads, m.head_dim
    zn = m.norm(z)
    q = m.q_proj(zn).view(b, n, n, h, d)
    k = m.k_proj(zn).view(b, n, n, h, d)
    v = m.v_proj(zn).view(b, n, n, h, d)
    bias = m.bias_proj(zn)  # (b, j, k, h)
    gate = torch.sigmoid(m.gate_proj(zn)).view(b, n, n, h, d)
    logits = torch.einsum("bijhd,bikhd->bijkh", q, k) * (d**-0.5) + bias[:, None, :, :, :]
    if mask is not None:
        key_mask = mask.bool()[:, :, None, :, None]  # (b, i, 1, k, 1)
        any_valid = key_mask.any(dim=3, keepdim=True)
        logits = logits.masked_fill(~key_mask, float("-inf"))
        logits = torch.where(any_valid, logits, torch.zeros_like(logits))
        probs = F.softmax(logits.float(), dim=3) * any_valid.float()
    else:
        probs = F.softmax(logits.float(), dim=3)
    out = torch.einsum("bijkh,bikhd->bijhd", probs.to(v.dtype), v) * gate
    return m.out_proj(out.reshape(b, n, n, h * d))


def _alg14_ending(z: torch.Tensor, mask: torch.Tensor | None, m: TriangleAttention) -> torch.Tensor:
    """AlphaFold2 Alg. 14 (TriangleAttentionEndingNode), transcribed directly (no transpose)."""
    b, n, _n2, _c = z.shape
    h, d = m.heads, m.head_dim
    zn = m.norm(z)
    q = m.q_proj(zn).view(b, n, n, h, d)
    k = m.k_proj(zn).view(b, n, n, h, d)
    v = m.v_proj(zn).view(b, n, n, h, d)
    bias = m.bias_proj(zn)  # (b, k, i, h)
    gate = torch.sigmoid(m.gate_proj(zn)).view(b, n, n, h, d)
    # a_{ijk} = softmax_k(q_{ij} . k_{kj} / sqrt(d) + b_{ki})
    logits = (
        torch.einsum("bijhd,bkjhd->bijkh", q, k) * (d**-0.5)
        + bias.permute(0, 2, 1, 3)[:, :, None, :, :]
    )
    if mask is not None:
        key_mask = mask.bool().transpose(1, 2)[:, None, :, :, None]  # (b, 1, j, k, 1)
        any_valid = key_mask.any(dim=3, keepdim=True)
        logits = logits.masked_fill(~key_mask, float("-inf"))
        logits = torch.where(any_valid, logits, torch.zeros_like(logits))
        probs = F.softmax(logits.float(), dim=3) * any_valid.float()
    else:
        probs = F.softmax(logits.float(), dim=3)
    out = torch.einsum("bijkh,bkjhd->bijhd", probs.to(v.dtype), v) * gate
    return m.out_proj(out.reshape(b, n, n, h * d))


@pytest.mark.parametrize("orientation", ["starting", "ending"])
def test_matches_af2_algorithm_transcription(orientation: str) -> None:
    torch.manual_seed(0)
    z = torch.randn(2, 7, 7, 32)
    mask = (torch.rand(2, 7, 7) > 0.3).float()
    m = TriangleAttention(32, head_dim=8, num_heads=3, orientation=orientation, backend="reference")
    ref_fn = _alg13_starting if orientation == "starting" else _alg14_ending
    torch.testing.assert_close(m(z, mask), ref_fn(z, mask, m), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(m(z), ref_fn(z, None, m), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("orientation", ["starting", "ending"])
def test_triattn_chunked_inference_matches_unchunked_and_masks_padded(orientation: str) -> None:
    torch.manual_seed(0)
    z = torch.randn(1, 10, 10, 32)
    mask = torch.ones(1, 10, 10)
    mask[:, 7:, :] = 0.0
    mask[:, :, 7:] = 0.0
    m = TriangleAttention(32, head_dim=8, num_heads=2, orientation=orientation, backend="reference")
    with torch.no_grad():
        full = m(z, mask)
        m.row_chunk_size = 3
        chunked = m(z, mask)
    torch.testing.assert_close(chunked, full, atol=1e-5, rtol=1e-5)
    if orientation == "starting":
        assert torch.equal(full[:, 7:, :, :], torch.zeros_like(full[:, 7:, :, :]))
    else:
        assert torch.equal(full[:, :, 7:, :], torch.zeros_like(full[:, :, 7:, :]))
    assert torch.isfinite(full).all()

    z_pert = z.clone()
    z_pert[:, 7:, :, :] = 100.0
    z_pert[:, :, 7:, :] = -100.0
    with torch.no_grad():
        pert = m(z_pert, mask)
    torch.testing.assert_close(pert[:, :7, :7, :], full[:, :7, :7, :], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("orientation", ["starting", "ending"])
def test_all_padded_row_backward_is_finite_and_grads_flow(orientation: str) -> None:
    torch.manual_seed(0)
    z = torch.randn(2, 6, 6, 32, requires_grad=True)
    mask = torch.ones(2, 6, 6)
    mask[0, 3:, :] = 0.0
    mask[0, :, 3:] = 0.0
    mask[1] = 0.0  # completely padded complex
    m = TriangleAttention(32, head_dim=8, num_heads=2, orientation=orientation, backend="reference")
    out = m(z, mask)
    assert torch.isfinite(out).all()
    assert torch.equal(out[1], torch.zeros_like(out[1]))
    out.square().sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_metadata_tags_and_rmsnorm_and_validation() -> None:
    m = TriangleAttention(
        32,
        head_dim=8,
        num_heads=4,
        orientation="starting",
        norm_type="rmsnorm",
        backend="reference",
    )
    assert m.heads == 4
    assert m.head_dim == 8
    assert getattr(m.gate_proj, "_is_sigmoid_gate", False) is True
    assert not hasattr(m.norm, "bias") or m.norm.bias is None
    z = torch.randn(1, 5, 5, 32)
    assert m(z).shape == z.shape

    with pytest.raises(ValueError, match="orientation"):
        TriangleAttention(32, head_dim=8, num_heads=2, orientation="middle")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="backend"):
        TriangleAttention(32, head_dim=8, num_heads=2, orientation="starting", backend="triton")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="square"):
        m(torch.randn(1, 4, 5, 32))
    with pytest.raises(ValueError, match="mask must have shape"):
        m(z, torch.ones(1, 5, 5, 1))
    with pytest.raises(ValueError, match="mask must have shape"):
        m(z, torch.ones(1, 4, 5))


def test_resolve_triattn_path_and_mocked_cueq_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    z = torch.randn(1, 4, 4, 32)
    assert isinstance(cueq_triattn_available(), bool)
    for backend in ("auto", "reference"):
        assert resolve_triattn_path(z, backend=backend, head_dim=32) == "reference"

    captured: dict[str, object] = {}

    def fake_cueq(q, k, v, bias, mask=None, scale=None):
        captured["shapes"] = (
            tuple(q.shape),
            tuple(k.shape),
            tuple(v.shape),
            tuple(bias.shape),
            None if mask is None else tuple(mask.shape),
            None if mask is None else mask.dtype,
            scale,
        )
        return torch.zeros_like(q)

    monkeypatch.setattr(triattn_mod, "_cueq_triattn", fake_cueq)
    monkeypatch.setattr(triattn_mod, "resolve_triattn_path", lambda *a, **kw: "cueq")

    m = TriangleAttention(32, head_dim=8, num_heads=2, orientation="ending", backend="auto")
    mask = torch.ones(1, 6, 6)
    mask[:, :, 4:] = 0.0
    out = m(torch.randn(1, 6, 6, 32), mask)
    assert out.shape == (1, 6, 6, 32)
    assert captured["shapes"] == (
        (1, 6, 2, 6, 8),
        (1, 6, 2, 6, 8),
        (1, 6, 2, 6, 8),
        (1, 1, 2, 6, 6),
        (1, 6, 1, 1, 6),
        torch.bool,
        8**-0.5,
    )


def test_build_triattn_kv_lengths_and_cueq_kv_lengths_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from oplm.fold.triattn import build_triattn_kv_lengths

    token_mask = torch.tensor(
        [[True, True, True, False, False], [True, False, False, False, False]]
    )
    kv_len = build_triattn_kv_lengths(token_mask)
    assert kv_len.shape == (2, 5, 1, 1, 1)
    assert kv_len.dtype == torch.int32
    assert kv_len[:, :, 0, 0, 0].tolist() == [[3, 3, 3, 0, 0], [1, 0, 0, 0, 0]]

    captured: dict[str, object] = {}

    def fake_cueq(q, k, v, bias, mask=None, scale=None, *, kv_lengths=None):
        captured["mask"] = mask
        captured["kv_lengths"] = kv_lengths
        captured["bias_dtype"] = bias.dtype
        return torch.ones_like(q)

    monkeypatch.setattr(triattn_mod, "_cueq_triattn", fake_cueq)
    monkeypatch.setattr(triattn_mod, "_cueq_supports_kv_lengths", True)
    monkeypatch.setattr(triattn_mod, "resolve_triattn_path", lambda *a, **kw: "cueq")

    m = TriangleAttention(32, head_dim=8, num_heads=2, orientation="starting", backend="auto")
    z = torch.randn(2, 5, 5, 32)
    out = m(z, kv_lengths=kv_len)
    assert out.shape == (2, 5, 5, 32)
    assert captured["mask"] is None
    assert isinstance(captured["kv_lengths"], torch.Tensor)
    assert torch.equal(captured["kv_lengths"], kv_len)
    # Padded rows (kv_lengths == 0) are explicitly zeroed
    assert torch.equal(out[0, 3:], torch.zeros_like(out[0, 3:]))
    assert torch.equal(out[1, 1:], torch.zeros_like(out[1, 1:]))

    with pytest.raises(ValueError, match="kv_lengths"):
        m(z, kv_lengths=torch.ones(2, 4, 1, 1, 1, dtype=torch.int32))
