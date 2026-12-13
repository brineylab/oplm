"""Sequence packing: a packed row must give each sequence exactly what its own padded row gives."""

from __future__ import annotations

import pytest
import torch
import torch.nn.attention.flex_attention as flex_mod

import oplm.model.transformer as transformer_mod
from oplm import OplmConfig, OplmForMaskedLM
from oplm.model.masking import segment_attention_mask

LENGTHS = (5, 7, 3)


def test_segment_mask_is_block_diagonal_with_no_empty_rows() -> None:
    mask = segment_attention_mask(torch.tensor([[1, 1, 1, 2, 2, 3, 0, 0]]))[0, 0]
    assert mask.shape == (8, 8) and bool(mask.any(-1).all())
    assert mask[3].tolist() == [False, False, False, True, True, False, False, False]
    assert mask[7].tolist() == [False] * 6 + [True, True]


def _model(
    checkpointing: str | None, packed_attention: str = "sdpa", num_loops: int = 1
) -> OplmForMaskedLM:
    torch.manual_seed(0)
    cfg = OplmConfig(
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        num_hidden_layers=3,
        max_position_embeddings=64,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        rope_dim=4,  # partial RoPE: half of each 8-channel head rotates
        nope_dim=4,
        value_residual="learnable",
        canon_enabled=True,
        canon_positions=["A", "B", "C", "D"],
        canon_kernel_sizes=[3, 4, 7],  # odd and even kernels, one wider than a sequence
        packed_attention=packed_attention,
        num_loops=num_loops,
    )
    model = OplmForMaskedLM(cfg)
    if checkpointing is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"mode": checkpointing})
    return model.train()


def _batches() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """The same three labeled sequences, one per padded row and packed into one row."""
    gen = torch.Generator().manual_seed(1)
    seqs = [torch.randint(5, 25, (n,), generator=gen) for n in LENGTHS]
    labels = [
        torch.where(torch.rand(n, generator=gen) < 0.5, s, -100)
        for s, n in zip(seqs, LENGTHS, strict=True)
    ]
    width = max(LENGTHS) + 1
    padded = {
        "input_ids": torch.ones(len(seqs), width, dtype=torch.long),
        "attention_mask": torch.zeros(len(seqs), width, dtype=torch.long),
        "labels": torch.full((len(seqs), width), -100),
    }
    for row, (s, lab) in enumerate(zip(seqs, labels, strict=True)):
        padded["input_ids"][row, : len(s)] = s
        padded["attention_mask"][row, : len(s)] = 1
        padded["labels"][row, : len(s)] = lab
    total = sum(LENGTHS)
    pad = 2
    packed = {
        "input_ids": torch.cat([*seqs, torch.ones(pad, dtype=torch.long)])[None],
        "attention_mask": torch.cat([torch.ones(total), torch.zeros(pad)]).long()[None],
        "labels": torch.cat([*labels, torch.full((pad,), -100)])[None],
        "segment_ids": torch.cat(
            [torch.full((n,), i + 1) for i, n in enumerate(LENGTHS)]
            + [torch.zeros(pad, dtype=torch.long)]
        )[None],
    }
    return padded, packed


def _unpack(packed_logits: torch.Tensor) -> list[torch.Tensor]:
    starts = [sum(LENGTHS[:i]) for i in range(len(LENGTHS))]
    return [packed_logits[0, s : s + n] for s, n in zip(starts, LENGTHS, strict=True)]


@pytest.mark.parametrize("output_attentions", [False, True], ids=["sdpa", "manual"])
def test_packed_logits_match_padded_rows(output_attentions: bool) -> None:
    model = _model(None)
    padded, packed = _batches()
    ref = model(**padded, output_attentions=output_attentions)
    out = model(**packed, output_attentions=output_attentions)
    for row, got in enumerate(_unpack(out.logits)):
        torch.testing.assert_close(got, ref.logits[row, : LENGTHS[row]], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out.loss, ref.loss, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("checkpointing", [None, "full", "selective"])
def test_packed_gradients_match_padded_rows(checkpointing: str | None) -> None:
    padded, packed = _batches()
    grads = []
    for batch in (padded, packed):
        model = _model(checkpointing)
        model(**batch).loss.backward()
        grads.append({n: p.grad for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for name, ref in grads[0].items():
        torch.testing.assert_close(grads[1][name], ref, rtol=1e-4, atol=1e-6, msg=name)


def test_without_segment_ids_a_single_sequence_row_is_unchanged() -> None:
    """One sequence per row, packed or not, is today's computation: same ids, same output."""
    model = _model(None).eval()
    padded, _ = _batches()
    seg = padded["attention_mask"].clone()  # one segment per row, pads 0
    with torch.no_grad():
        ref = model(**padded).logits
        got = model(**padded, segment_ids=seg).logits
    mask = padded["attention_mask"].bool()
    torch.testing.assert_close(got[mask], ref[mask], rtol=1e-5, atol=1e-6)


def _spy_flex_kernel(monkeypatch: pytest.MonkeyPatch) -> list[tuple[torch.dtype, ...]]:
    """Record the q/k/v dtypes of every real FlexAttention kernel call (one per block).

    Parity alone cannot tell flex from a silent SDPA fallback: both compute the same thing.
    """
    calls: list[tuple[torch.dtype, ...]] = []
    real = flex_mod.flex_attention

    def spy(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        calls.append((q.dtype, k.dtype, v.dtype))
        return real(q, k, v, *args, **kwargs)

    monkeypatch.setattr(flex_mod, "flex_attention", spy)
    return calls


@pytest.mark.parametrize("checkpointing", [None, "full", "selective"])
def test_flex_packed_logits_match_sdpa(
    checkpointing: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same weights, same packed batch: flex and the dense-mask SDPA path agree (forward only:
    FlexAttention has no CPU backward). Train mode so checkpointing wraps each block. The spy
    proves the flex kernel really ran (once per block) through each checkpointing wrapper."""
    calls = _spy_flex_kernel(monkeypatch)
    _, packed = _batches()
    with torch.no_grad():
        ref = _model(checkpointing, "sdpa")(**packed).logits
        assert calls == []
        flex_model = _model(checkpointing, "flex")
        got = flex_model(**packed).logits
    assert len(calls) == flex_model.config.num_hidden_layers
    mask = packed["attention_mask"].bool()
    torch.testing.assert_close(got[mask], ref[mask], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("checkpointing", [None, "full", "selective"])
def test_flex_packed_gradients_match_sdpa(
    checkpointing: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same weights, same packed batch: every parameter gradient through flex matches the
    dense-mask SDPA path, through each checkpointing wrapper (so a dropped block mask or a
    broken recompute in backward shows up here)."""
    # FlexAttention has no CPU backward: the public wrapper refuses it via this private torch
    # function, though the reference (math) backward runs once it is a no-op. Skip, rather than
    # silently pass, if a torch upgrade removes it.
    if not hasattr(flex_mod, "_validate_device"):
        pytest.skip("torch.nn.attention.flex_attention._validate_device is gone")
    monkeypatch.setattr(flex_mod, "_validate_device", lambda *args, **kwargs: None)
    calls = _spy_flex_kernel(monkeypatch)
    _, packed = _batches()
    grads = []
    for backend in ("sdpa", "flex"):
        model = _model(checkpointing, backend)
        model(**packed).loss.backward()
        grads.append({n: p.grad for n, p in model.named_parameters() if p.grad is not None})
    # One call per block in the forward, and again per block when backward recomputes it.
    assert len(calls) == model.config.num_hidden_layers * (1 if checkpointing is None else 2)
    assert grads[0].keys() == grads[1].keys()
    for name, ref in grads[0].items():
        torch.testing.assert_close(grads[1][name], ref, rtol=1e-4, atol=1e-6, msg=name)


def test_flex_packed_logits_match_padded_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _spy_flex_kernel(monkeypatch)
    padded, packed = _batches()
    model = _model(None, "flex").eval()
    with torch.no_grad():
        ref = model(**padded).logits
        assert calls == []  # no segment_ids: the padded batch never takes the flex path
        out = model(**packed).logits
    assert len(calls) == model.config.num_hidden_layers
    for row, got in enumerate(_unpack(out)):
        torch.testing.assert_close(got, ref[row, : LENGTHS[row]], rtol=1e-4, atol=1e-5)


def _count_block_masks(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls = [0]
    real = transformer_mod.segment_block_mask

    def counting(segment_ids: torch.Tensor):  # noqa: ANN202 — returns BlockMask
        calls[0] += 1
        return real(segment_ids)

    monkeypatch.setattr(transformer_mod, "segment_block_mask", counting)
    return calls


def test_flex_block_mask_is_built_once_per_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _count_block_masks(monkeypatch)
    _, packed = _batches()
    with torch.no_grad():
        _model(None, "flex").eval()(**packed)  # 3 layers
    assert calls[0] == 1


def test_flex_switched_on_a_live_looped_model_builds_one_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kernel is read from the live config per forward (https://github.com/brineylab/oplm/blob/7db9c1bf0155fc9b4c05c8b358b3cf4cd6648f2c/docs/perf/packing_check.py
    flips it on a compiled model): one block mask per forward, one flex call per executed
    layer, which with looping is more than the number of physical blocks."""
    masks = _count_block_masks(monkeypatch)
    flex_calls = _spy_flex_kernel(monkeypatch)
    _, packed = _batches()
    model = _model(None, "sdpa", num_loops=2).eval()
    with torch.no_grad():
        model(**packed)
        assert masks[0] == 0 and flex_calls == []
        model.config.packed_attention = "flex"
        model(**packed)
    depth = len(model.oplm.backbone.layer_execution_order)
    assert depth == 2 * model.config.num_hidden_layers
    assert masks[0] == 1
    assert len(flex_calls) == depth


def test_flex_config_without_segment_ids_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _count_block_masks(monkeypatch)
    flex_calls = _spy_flex_kernel(monkeypatch)
    padded, _ = _batches()
    with torch.no_grad():
        ref = _model(None, "sdpa").eval()(**padded).logits
        got = _model(None, "flex").eval()(**padded).logits
    assert calls[0] == 0
    assert flex_calls == []
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_flex_config_keeps_manual_path_for_attention_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _count_block_masks(monkeypatch)
    flex_calls = _spy_flex_kernel(monkeypatch)
    _, packed = _batches()
    with torch.no_grad():
        out = _model(None, "flex").eval()(**packed, output_attentions=True)
    assert calls[0] == 0
    assert flex_calls == []
    assert out.attentions is not None and all(a is not None for a in out.attentions)


def test_flex_matches_sdpa_under_bf16_autocast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Channel QK-norm returns fp32 q/k under autocast while v is bf16; flex must cast like SDPA."""
    calls = _spy_flex_kernel(monkeypatch)
    _, packed = _batches()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        ref = _model(None, "sdpa").eval()(**packed).logits
        assert calls == []
        flex_model = _model(None, "flex").eval()
        got = flex_model(**packed).logits
    # The kernel ran once per block and saw q, k and v all cast to bf16.
    assert calls == [(torch.bfloat16,) * 3] * flex_model.config.num_hidden_layers
    mask = packed["attention_mask"].bool()
    assert torch.isfinite(got[mask]).all()
    torch.testing.assert_close(got[mask], ref[mask], rtol=5e-2, atol=5e-2)


def test_segment_cu_seqlens_covers_all_rows_and_segments() -> None:
    """segment_cu_seqlens yields contiguous 1D int32 offsets covering every row and pad run."""
    from oplm.model.masking import segment_cu_seqlens

    seg = torch.tensor(
        [
            [1, 1, 2, 2, 0, 0],  # 2 + 2 + 2
            [1, 1, 1, 0, 0, 0],  # 3 + 3
            [0, 0, 0, 0, 0, 0],  # 6 (all pad)
            [1, 1, 1, 1, 1, 1],  # 6 (full single seq, no pad)
        ]
    )
    cu = segment_cu_seqlens(seg)
    assert cu.dtype == torch.int32
    assert cu.tolist() == [0, 2, 4, 6, 9, 12, 18, 24]

    # Single-column edge case
    assert segment_cu_seqlens(torch.tensor([[1], [0]])).tolist() == [0, 1, 2]


@pytest.mark.parametrize("checkpointing", [None, "full", "selective"])
@pytest.mark.parametrize("precomputed", [False, True])
def test_varlen_packed_logits_and_gradients_match_sdpa(
    checkpointing: str | None,
    precomputed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """packed_attention='varlen' matches dense-mask SDPA for forward logits and all gradients."""
    from oplm.model.attention import OplmAttention
    from oplm.model.masking import segment_cu_seqlens

    _, packed = _batches()
    cu = segment_cu_seqlens(packed["segment_ids"])

    cu_build_calls = 0
    real_cu_fn = transformer_mod.segment_cu_seqlens

    def _spy_cu(seg: torch.Tensor) -> torch.Tensor:
        nonlocal cu_build_calls
        cu_build_calls += 1
        return real_cu_fn(seg)

    monkeypatch.setattr(transformer_mod, "segment_cu_seqlens", _spy_cu)

    varlen_calls = 0
    real_varlen = OplmAttention._varlen_attention

    def _spy_varlen(self, *args, **kwargs):
        nonlocal varlen_calls
        varlen_calls += 1
        return real_varlen(self, *args, **kwargs)

    monkeypatch.setattr(OplmAttention, "_varlen_attention", _spy_varlen)

    sdpa_model = _model(checkpointing, "sdpa")
    ref_out = sdpa_model(**packed)
    ref_out.loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in sdpa_model.named_parameters() if p.grad is not None}

    varlen_model = _model(checkpointing, "varlen")
    call_kwargs = dict(packed)
    if precomputed:
        call_kwargs["cu_seqlens"] = cu
    got_out = varlen_model(**call_kwargs)
    got_out.loss.backward()
    got_grads = {
        n: p.grad.clone() for n, p in varlen_model.named_parameters() if p.grad is not None
    }

    assert cu_build_calls == (0 if precomputed else 1)
    assert varlen_calls >= varlen_model.config.num_hidden_layers
    mask = packed["attention_mask"].bool()
    torch.testing.assert_close(got_out.logits[mask], ref_out.logits[mask], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(got_out.loss, ref_out.loss, rtol=1e-5, atol=1e-6)
    assert got_grads.keys() == ref_grads.keys()
    for name, ref in ref_grads.items():
        torch.testing.assert_close(got_grads[name], ref, rtol=1e-4, atol=1e-6, msg=name)


def test_varlen_config_keeps_manual_path_for_attention_weights() -> None:
    _, packed = _batches()
    with torch.no_grad():
        out = _model(None, "varlen").eval()(**packed, output_attentions=True)
    assert out.attentions is not None and all(a is not None for a in out.attentions)


def test_flash_attn_has_split_window_reads_custom_op_schema() -> None:
    """FA 2.7+ wraps _flash_attn_varlen_forward as a CustomOpDef with (*args, **kwargs)."""
    from types import SimpleNamespace

    from oplm.model.attention import _flash_attn_has_split_window

    def _custom_op_like(*args, **kwargs):
        raise NotImplementedError

    _custom_op_like._opoverload = SimpleNamespace(
        _schema=SimpleNamespace(
            arguments=[SimpleNamespace(name="q"), SimpleNamespace(name="window_size_left")]
        )
    )
    assert _flash_attn_has_split_window(_custom_op_like) is True

    def _legacy_py(q, k, v, window_size=(-1, -1)):
        raise NotImplementedError

    assert _flash_attn_has_split_window(_legacy_py) is False


def test_varlen_falls_back_to_sdpa_on_pre_ampere_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pre-Ampere GPUs (e.g. V100 SM70) must fall back to SDPA instead of invoking FA2 varlen."""
    import oplm.model.attention as attn_mod
    from oplm.model.attention import OplmAttention
    from oplm.model.masking import segment_cu_seqlens

    attn = OplmAttention(
        OplmConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_hidden_layers=1,
            max_position_embeddings=64,
            packed_attention="varlen",
        )
    ).eval()

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    monkeypatch.setattr(attn_mod, "_HAS_FLASH_ATTN_VARLEN", True)
    fa2_calls = 0

    def _fake_fa2(q_flat, k_flat, v_flat, cu, max_sl, scale):
        nonlocal fa2_calls
        fa2_calls += 1
        return torch.zeros_like(q_flat), torch.zeros(q_flat.shape[1], q_flat.shape[0])

    monkeypatch.setattr(torch.ops.oplm, "fa2_varlen_fwd", _fake_fa2)

    q = torch.randn(1, 6, 4, 8, dtype=torch.float16).as_subclass(_FakeCudaTensor)
    k = torch.randn(1, 6, 4, 8, dtype=torch.float16)
    v = torch.randn(1, 6, 4, 8, dtype=torch.float16)
    seg = torch.tensor([[1, 1, 1, 2, 2, 0]])
    mask = (seg > 0).long()
    cu = segment_cu_seqlens(seg)

    sdpa_calls = 0
    real_sdpa = attn._sdpa_attention

    def _spy_sdpa(*args, **kwargs):
        nonlocal sdpa_calls
        sdpa_calls += 1
        return real_sdpa(*args, **kwargs)

    monkeypatch.setattr(attn, "_sdpa_attention", _spy_sdpa)

    # SM70 (V100): must skip FA2 varlen and fall back to SDPA.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (7, 0))
    out_v100 = attn._varlen_attention(q, k, v, cu, 6, mask, seg)
    assert out_v100.shape == (1, 6, 4, 8)
    assert fa2_calls == 0
    assert sdpa_calls == 1

    # SM80 (A100+): takes the FA2 varlen fast path.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 0))
    out_a100 = attn._varlen_attention(q, k, v, cu, 6, mask, seg)
    assert out_a100.shape == (1, 6, 4, 8)
    assert fa2_calls == 1
    assert sdpa_calls == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for varlen FlashAttention")
@pytest.mark.parametrize("compile_model", [False, True])
def test_varlen_cuda_matches_sdpa(compile_model: bool) -> None:
    """On CUDA, packed_attention='varlen' matches SDPA forward+backward under bf16 autocast."""
    from torch import _dynamo

    from oplm.model.masking import segment_cu_seqlens

    device = torch.device("cuda")
    _, packed_cpu = _batches()
    packed = {k: v.to(device) for k, v in packed_cpu.items()}
    cu = segment_cu_seqlens(packed["segment_ids"])

    sdpa_model = _model(None, "sdpa").to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref_out = sdpa_model(**packed)
    ref_out.loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in sdpa_model.named_parameters() if p.grad is not None}

    varlen_model = _model(None, "varlen").to(device)
    run_model = varlen_model
    if compile_model:
        _dynamo.reset()
        _dynamo.maybe_mark_dynamic(cu, 0)
        run_model = torch.compile(varlen_model, dynamic=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        got_out = run_model(**packed, cu_seqlens=cu)
    got_out.loss.backward()
    got_grads = {
        n: p.grad.clone() for n, p in varlen_model.named_parameters() if p.grad is not None
    }

    mask = packed["attention_mask"].bool()
    torch.testing.assert_close(got_out.logits[mask], ref_out.logits[mask], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(got_out.loss, ref_out.loss, rtol=2e-2, atol=2e-2)
    for name, ref in ref_grads.items():
        torch.testing.assert_close(got_grads[name], ref, rtol=5e-2, atol=5e-2, msg=name)
