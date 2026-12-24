"""The training branch of OplmForFolding.forward: losses, gradients, microbatching, masking."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import pytest
import torch

from oplm.fold.data.collate import collate_examples
from oplm.fold.data.featurize import featurize_complex
from oplm.fold.losses import LossWeights
from oplm.fold.modeling_fold import (
    FoldOutput,
    FoldTrainOutput,
    OplmForFolding,
    TrainSettings,
    draw_num_loops,
)
from tests.fold.helpers import tiny_fold_config, tiny_lm

if TYPE_CHECKING:
    from collections.abc import Callable

    from oplm.fold.data.collate import FoldBatch
    from oplm.fold.data.complex import MolecularComplex

_TINY: dict[str, Any] = dict(
    plddt_bins=10,
    pae_bins=8,
    pde_bins=8,
    confidence_dist_bins=5,
    distogram_bins=8,
    inference_num_steps=2,
    inference_num_loops=2,
    lm_hidden_size=32,
    lm_num_hidden_states=3,
)
_SETTINGS = TrainSettings(diffusion_samples=3, diffusion_microbatch=2, confidence_rollout_steps=2)


@pytest.fixture(scope="module")
def batch(parsed: Callable[[str], MolecularComplex]) -> FoldBatch:
    return collate_examples(
        [featurize_complex(parsed("1crn")), featurize_complex(parsed("1ejg"))], crop_size=64
    )


def _model(**over: Any) -> OplmForFolding:
    torch.manual_seed(0)
    model = OplmForFolding(tiny_fold_config(**{**_TINY, **over}))
    model.attach_lm(tiny_lm())
    return model.train()


def test_training_forward_returns_loss_metrics_and_counts(batch: FoldBatch) -> None:
    model = _model()
    out = model(batch.features, targets=batch.targets, train=_SETTINGS)
    assert isinstance(out, FoldTrainOutput)
    assert out.loss.ndim == 0 and torch.isfinite(out.loss) and out.loss.requires_grad
    assert out.tokens == int(batch.features.token_mask.sum()) and out.chains == 2
    assert set(out.metrics) == {
        "diffusion_mse",
        "smooth_lddt",
        "distogram",
        "confidence",
        "plddt",
        "pde",
        "pae",
        "resolved",
        "loops",
        "sigma_mean",
    }
    assert 1 <= out.metrics["loops"] <= 6 and all(v == v for v in out.metrics.values())


def test_gradients_reach_every_head_parameter_and_none_of_the_lm(batch: FoldBatch) -> None:
    model = _model()
    out = model(batch.features, targets=batch.targets, train=_SETTINGS)
    out.loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, missing
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.lm is not None and all(p.grad is None for p in model.lm.parameters())
    nonzero = {n for n, p in model.named_parameters() if p.grad.abs().sum() > 0}
    prefixes = (
        "language_model.",
        "folding_trunk.",
        "distogram_head.",
        "structure_head.",
        "confidence_head.pae_head",
    )
    for prefix in prefixes:
        assert any(n.startswith(prefix) for n in nonzero), prefix


def test_microbatch_does_not_change_the_loss(batch: FoldBatch) -> None:
    """Review Focus 4: chunks of 3, 3, 2 give the same loss as one chunk of 8."""
    model = _model()
    whole = TrainSettings(
        diffusion_samples=8, diffusion_microbatch=None, confidence_rollout_steps=2
    )
    chunked = TrainSettings(diffusion_samples=8, diffusion_microbatch=3, confidence_rollout_steps=2)
    torch.manual_seed(7)
    a = model(batch.features, targets=batch.targets, train=whole, num_loops=1)
    torch.manual_seed(7)
    b = model(batch.features, targets=batch.targets, train=chunked, num_loops=1)
    torch.testing.assert_close(a.loss, b.loss, atol=1e-5, rtol=1e-5)
    a.loss.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    b.loss.backward()
    for g, p in zip(grads, model.parameters(), strict=True):
        torch.testing.assert_close(g, p.grad, atol=1e-5, rtol=1e-4)


def test_weights_scale_their_terms(batch: FoldBatch) -> None:
    model = _model()
    torch.manual_seed(1)
    base = model(batch.features, targets=batch.targets, train=_SETTINGS, num_loops=1)
    torch.manual_seed(1)
    only_disto = model(
        batch.features,
        targets=batch.targets,
        train=TrainSettings(
            3, 2, 2, LossWeights(diffusion_mse=0, smooth_lddt=0, distogram=1.0, confidence=0)
        ),
        num_loops=1,
    )
    torch.testing.assert_close(
        only_disto.loss, torch.tensor(base.metrics["distogram"]), atol=1e-5, rtol=1e-5
    )


def test_training_forward_with_no_resolved_atoms_is_finite(batch: FoldBatch) -> None:
    """Review Focus 1."""
    model = _model()
    targets = batch.targets
    targets = dataclasses.replace(targets, resolved=torch.zeros_like(targets.resolved))
    out = model(batch.features, targets=targets, train=_SETTINGS)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_eval_forward_ignores_train_settings(batch: FoldBatch) -> None:
    """Review Focus 5: no targets -> the inference path, whatever ``train`` says."""
    model = _model().eval()
    with torch.no_grad():
        out = model(batch.features, train=_SETTINGS, generator=torch.Generator().manual_seed(0))
        again = model(batch.features, generator=torch.Generator().manual_seed(0))
    assert isinstance(out, FoldOutput)
    torch.testing.assert_close(out.coords, again.coords)


def test_num_loops_is_poisson_clamped() -> None:
    torch.manual_seed(0)
    draws = [draw_num_loops(3.0, 1, 6) for _ in range(500)]
    assert min(draws) >= 1 and max(draws) <= 6 and 2.0 < sum(draws) / len(draws) < 4.0
    assert draw_num_loops(0.0, 1, 6) == 1


def test_train_mode_draws_loops_and_eval_uses_the_config(batch: FoldBatch) -> None:
    model = _model(recurrence_min_loops=2, recurrence_max_loops=2)
    out = model(batch.features, targets=batch.targets, train=_SETTINGS)
    assert out.metrics["loops"] == 2.0
    model.eval()
    calls: list[int] = []
    model.folding_trunk.register_forward_hook(lambda *_: calls.append(1))
    with torch.no_grad():
        model(batch.features)
    assert len(calls) == model.config.inference_num_loops


def test_distogram_logits_and_loss_stay_fp32_under_an_outer_bf16_autocast(
    batch: FoldBatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """accelerate wraps ``forward`` in an autocast; the logits and losses must still be fp32."""
    import oplm.fold.modeling_fold as modeling

    seen: list[torch.dtype] = []
    real = modeling.distogram_loss

    def recording(logits: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        seen.append(logits.dtype)
        return real(logits, *args, **kwargs)

    monkeypatch.setattr(modeling, "distogram_loss", recording)
    model = _model()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(batch.features, targets=batch.targets, train=_SETTINGS, num_loops=1)
    assert seen == [torch.float32]
    assert out.loss.dtype == torch.float32 and torch.isfinite(out.loss)


def test_confidence_loss_trains_only_the_confidence_head(batch: FoldBatch) -> None:
    model = _model()
    only_confidence = TrainSettings(
        3,
        2,
        2,
        LossWeights(diffusion_mse=0, smooth_lddt=0, distogram=0, confidence=1.0),
    )
    out = model(batch.features, targets=batch.targets, train=only_confidence, num_loops=1)
    out.loss.backward()
    for name, p in model.named_parameters():
        if not name.startswith("confidence_head."):
            assert p.grad is None or not p.grad.abs().any(), name
    assert any(
        p.grad is not None and p.grad.abs().any()
        for n, p in model.named_parameters()
        if n.startswith("confidence_head.")
    )


def test_train_mode_masks_every_inner_lm_position_and_eval_does_not(
    batch: FoldBatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model()
    # The config validator caps the fraction below 1; ``rand < 1.0`` is always true.
    model.config.lm_input_mask_fraction = 1.0
    assert model.lm is not None
    seen: list[torch.Tensor] = []
    real_forward = model.lm.forward

    def recording(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["input_ids"].clone())
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(model.lm, "forward", recording)
    model(batch.features, targets=batch.targets, train=_SETTINGS, num_loops=1)
    ids = batch.features.lm_input_ids
    lengths = batch.features.lm_attention_mask.sum(dim=1).tolist()
    expected = ids.clone()
    for row, n in enumerate(lengths):
        expected[row, 1 : int(n) - 1] = model.config.lm_mask_token_id  # BOS, EOS, padding stay
    assert len(seen) == 1 and not torch.equal(ids, expected)
    assert torch.equal(seen[0], expected)

    model.eval()
    with torch.no_grad():
        model(batch.features, generator=torch.Generator().manual_seed(0))
    assert torch.equal(seen[1], ids)


def test_gradient_checkpointing_matches_plain_loss_and_gradients(batch: FoldBatch) -> None:
    model = _model(recurrence_grad_loops=2, pair_dropout=0.25, trunk_dropout=0.1)
    # Non-zero weights on zero-init confidence readouts so gradients flow everywhere.
    with torch.no_grad():
        model.confidence_head.plddt_weight.normal_(0.0, 0.05)
        model.confidence_head.resolved_weight.normal_(0.0, 0.05)

    def run(ckpt: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model.zero_grad(set_to_none=True)
        if ckpt:
            model.gradient_checkpointing_enable()
        else:
            model.gradient_checkpointing_disable()
        torch.manual_seed(13)
        out = model(
            batch.features,
            targets=batch.targets,
            train=_SETTINGS,
            num_loops=3,
            generator=torch.Generator().manual_seed(19),
        )
        out.loss.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        return out.loss.detach(), grads

    loss_plain, grads_plain = run(False)
    loss_ckpt, grads_ckpt = run(True)
    torch.testing.assert_close(loss_ckpt, loss_plain, rtol=1e-5, atol=1e-5)
    assert set(grads_ckpt) == set(grads_plain)
    for name in grads_plain:
        torch.testing.assert_close(grads_ckpt[name], grads_plain[name], rtol=1e-4, atol=1e-4)


def test_stage1_zero_confidence_weight_skips_rollout(
    batch: FoldBatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model()

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("confidence rollout should be skipped when loss_confidence == 0")

    monkeypatch.setattr(model.structure_head, "sample", _boom)
    out = model(
        batch.features,
        targets=batch.targets,
        train=TrainSettings(diffusion_samples=2, weights=LossWeights(confidence=0.0)),
    )
    assert torch.isfinite(out.loss) and out.metrics["confidence"] == 0.0


def test_confidence_disabled_skips_rollout_and_freeze_trunk_guards(
    batch: FoldBatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model(confidence_enabled=False)
    assert model.confidence_head is None

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("confidence rollout should be skipped when confidence_enabled=False")

    monkeypatch.setattr(model.structure_head, "sample", _boom)
    out = model(batch.features, targets=batch.targets, train=TrainSettings(diffusion_samples=2))
    assert torch.isfinite(out.loss) and out.metrics["confidence"] == 0.0
    out.loss.backward()

    with pytest.raises(ValueError, match="freeze_trunk"):
        model(
            batch.features,
            targets=batch.targets,
            train=TrainSettings(diffusion_samples=2, freeze_trunk=True),
        )


def test_edr_noise_sorting_uses_single_pass_for_low_sigma_microbatches(
    batch: FoldBatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model(
        edr_enabled=True,
        edr_sigma_threshold=16.0,
        edr_eval_passes=3,
        train_noise_log_mean=0.0,
        train_noise_log_std=2.0,
    )
    orig_denoise = model.structure_head.denoise
    orig_randn = torch.randn
    seen: list[tuple[torch.Tensor, int | None]] = []

    def fixed_randn(*size: Any, **kwargs: Any) -> torch.Tensor:
        if len(size) == 1 and size[0] == 8:
            # Interleaved low (<0) and high (>0) draws per example before EDR sorting.
            return torch.tensor(
                [-1.0, 1.0, -0.5, 0.8, 1.2, -1.5, 0.9, -0.2],
                device=kwargs.get("device"),
                dtype=kwargs.get("dtype"),
            )
        return orig_randn(*size, **kwargs)

    def spy_denoise(
        x_noisy: torch.Tensor, t_hat: torch.Tensor, inp: Any, *, edr_passes: int | None = None
    ) -> torch.Tensor:
        seen.append((t_hat.detach().clone(), edr_passes))
        return orig_denoise(x_noisy, t_hat, inp, edr_passes=edr_passes)

    monkeypatch.setattr(torch, "randn", fixed_randn)
    monkeypatch.setattr(model.structure_head, "denoise", spy_denoise)
    torch.manual_seed(42)
    out = model(
        batch.features,
        targets=batch.targets,
        train=TrainSettings(
            diffusion_samples=4,
            diffusion_microbatch=2,
            weights=LossWeights(confidence=0.0),
        ),
        num_loops=1,
    )
    assert torch.isfinite(out.loss)
    assert len(seen) == 2
    B = batch.features.token_mask.shape[0]
    chunk0 = seen[0][0].view(B, 2)
    chunk1 = seen[1][0].view(B, 2)
    for b in range(B):
        assert chunk0[b, 0] <= chunk0[b, 1] <= chunk1[b, 0] <= chunk1[b, 1]
    for t_chunk, passes in seen:
        expected = 1 if bool((t_chunk < 16.0).all()) else 3
        assert passes == expected
    assert {passes for _, passes in seen} == {1, 3}


def test_confidence_rollout_uses_eval_edr_passes_not_training_draw(
    batch: FoldBatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model(
        edr_enabled=True,
        edr_sigma_threshold=16.0,
        edr_eval_passes=2,
        train_noise_log_mean=2.0,
        train_noise_log_std=0.01,
    )
    orig_sample = model.structure_head.sample
    orig_denoise = model.structure_head.denoise
    sample_edr_args: list[int | None] = []
    denoise_edr_args: list[tuple[bool, int | None]] = []

    def spy_sample(*args: Any, **kwargs: Any) -> torch.Tensor:
        sample_edr_args.append(kwargs.get("edr_passes"))
        return orig_sample(*args, **kwargs)

    def spy_denoise(
        x_noisy: torch.Tensor, t_hat: torch.Tensor, inp: Any, *, edr_passes: int | None = None
    ) -> torch.Tensor:
        denoise_edr_args.append((torch.is_grad_enabled(), edr_passes))
        return orig_denoise(x_noisy, t_hat, inp, edr_passes=edr_passes)

    monkeypatch.setattr(model.structure_head, "sample", spy_sample)
    monkeypatch.setattr(model.structure_head, "denoise", spy_denoise)
    out = model(
        batch.features,
        targets=batch.targets,
        train=TrainSettings(diffusion_samples=2, confidence_rollout_steps=2),
        edr_passes=5,
        num_loops=1,
    )
    assert torch.isfinite(out.loss)
    assert sample_edr_args == [None]
    grad_passes = [p for grad_on, p in denoise_edr_args if grad_on]
    rollout_passes = [p for grad_on, p in denoise_edr_args if not grad_on]
    assert grad_passes == [5]
    assert rollout_passes and all(p is None for p in rollout_passes)


def test_no_lm_forward_train_and_eval(parsed: Callable[[str], MolecularComplex]) -> None:
    cfg = tiny_fold_config(
        **_TINY,
        use_lm=False,
        trunk_block_type="pairformer",
        edr_enabled=True,
        edr_sigma_threshold=16.0,
        edr_eval_passes=2,
    )
    model = OplmForFolding(cfg)
    assert model.language_model is None and model.lm_encoder is None
    assert model.s_init_proj is not None
    ex = featurize_complex(parsed("1crn"))
    model.train()
    train_out = model(
        ex.features,
        targets=ex.targets,
        train=TrainSettings(diffusion_samples=2, confidence_rollout_steps=2),
    )
    assert torch.isfinite(train_out.loss)
    train_out.loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, missing
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())

    model.eval()
    eval_out = model(ex.features, num_samples=1, num_steps=2, num_loops=1)
    assert torch.isfinite(eval_out.coords).all()


def test_no_lm_pairformer_decoupled_atom_width_residual_recurrence(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    cfg = tiny_fold_config(
        **_TINY,
        use_lm=False,
        trunk_block_type="pairformer",
        recurrence_type="residual",
        input_atom_width=32,
        input_atom_heads=2,
        diffusion_atom_width=64,
        diffusion_atom_heads=2,
    )
    model = OplmForFolding(cfg)
    ex = featurize_complex(parsed("1crn"))
    out = model(
        ex.features,
        targets=ex.targets,
        train=TrainSettings(diffusion_samples=2, weights=LossWeights(confidence=0.0)),
    )
    assert torch.isfinite(out.loss)
    out.loss.backward()
    model.eval()
    with torch.no_grad():
        eval_out = model(ex.features, num_samples=1, num_steps=2, num_loops=1)
    assert torch.isfinite(eval_out.coords).all()
