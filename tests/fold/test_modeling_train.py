"""The training branch of OplmForFolding.forward: losses, gradients, microbatching, masking."""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch

from oplm.fold.data.collate import collate_examples
from oplm.fold.data.complex import ChainInfo, MolecularComplex
from oplm.fold.data.featurize import featurize_complex
from oplm.fold.data.vocab import RNA_RES_TYPES, UNK_RES_TYPE, MolType, encode_atom_name
from oplm.fold.diffusion import random_rotations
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
        "bond",
        "clash",
        "interaction_site",
        "interaction_contact",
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


def _append_all_atom_chains(
    prot: MolecularComplex,
    *,
    entry_id: str,
    include_homomer: bool,
    include_glycan: bool,
    n_rna: int = 2,
    prot_shift: tuple[float, float, float] = (14.0, -3.0, 2.0),
) -> MolecularComplex:
    """Extend a real protein complex with optional homomer copy, RNA, ligand, glycan, and ion."""
    p_tok = prot.num_tokens
    p_atom = prot.num_atoms
    next_uid = int(prot.atom_ref_space_uid.max()) + 1 if p_atom > 0 else 0
    next_ent = int(prot.token_entity_id.max()) + 1 if p_tok > 0 else 0

    tok_res_type = list(prot.token_res_type.tolist())
    tok_mol_type = list(prot.token_mol_type.tolist())
    tok_asym_id = list(prot.token_asym_id.tolist())
    tok_entity_id = list(prot.token_entity_id.tolist())
    tok_sym_id = list(prot.token_sym_id.tolist())
    tok_residue_idx = list(prot.token_residue_index.tolist())
    tok_center = list(prot.token_center_atom.tolist())
    tok_rep = list(prot.token_rep_atom.tolist())
    tok_start = list(prot.token_atom_start.tolist())
    tok_count = list(prot.token_atom_count.tolist())
    tok_frame = prot.token_frame_atoms.tolist()
    tok_frame_valid = list(prot.token_frame_valid.tolist())
    tok_lm_pos = list(prot.token_lm_pos.tolist())
    chains = list(prot.chains)

    atom_coords = prot.atom_coords.tolist()
    atom_resolved = list(prot.atom_resolved.tolist())
    atom_plddt = list(prot.atom_plddt.tolist())
    atom_element = list(prot.atom_element.tolist())
    atom_charge = list(prot.atom_charge.tolist())
    atom_names = prot.atom_name_chars.tolist()
    atom_ref_pos = prot.atom_ref_pos.tolist()
    atom_uid = list(prot.atom_ref_space_uid.tolist())

    tb_src: list[int] = list(prot.token_bonds_src.tolist())
    tb_dst: list[int] = list(prot.token_bonds_dst.tolist())
    ab_src: list[int] = list(prot.atom_bonds_src.tolist())
    ab_dst: list[int] = list(prot.atom_bonds_dst.tolist())

    if include_homomer:
        shift = np.asarray(prot_shift, dtype=np.float32)
        c_idx = len(chains)
        chains.append(ChainInfo("B", int(MolType.PROTEIN), prot.chains[0].protein_sequence))
        for i in range(p_tok):
            s = int(prot.token_atom_start[i])
            cnt = int(prot.token_atom_count[i])
            base_atom = len(atom_coords)
            tok_res_type.append(int(prot.token_res_type[i]))
            tok_mol_type.append(int(prot.token_mol_type[i]))
            tok_asym_id.append(c_idx)
            tok_entity_id.append(int(prot.token_entity_id[i]))
            tok_sym_id.append(1)
            tok_residue_idx.append(int(prot.token_residue_index[i]))
            tok_center.append(base_atom + int(prot.token_center_atom[i]) - s)
            tok_rep.append(base_atom + int(prot.token_rep_atom[i]) - s)
            tok_start.append(base_atom)
            tok_count.append(cnt)
            f_row = prot.token_frame_atoms[i]
            tok_frame.append([base_atom + int(f_row[k]) - s for k in range(3)])
            tok_frame_valid.append(bool(prot.token_frame_valid[i]))
            tok_lm_pos.append(int(prot.token_lm_pos[i]))
            for j in range(cnt):
                a_src = s + j
                atom_coords.append((prot.atom_coords[a_src] + shift).tolist())
                atom_resolved.append(bool(prot.atom_resolved[a_src]))
                atom_plddt.append(float(prot.atom_plddt[a_src]))
                atom_element.append(int(prot.atom_element[a_src]))
                atom_charge.append(int(prot.atom_charge[a_src]))
                atom_names.append(prot.atom_name_chars[a_src].tolist())
                atom_ref_pos.append(prot.atom_ref_pos[a_src].tolist())
                atom_uid.append(next_uid)
            next_uid += 1

    # RNA chain (23 heavy atoms per nucleotide exercises full nucleotide budget).
    rna_asym = len(chains)
    rna_ent = next_ent
    next_ent += 1
    chains.append(ChainInfo("R", int(MolType.RNA), ""))
    rna_codes = (RNA_RES_TYPES["A"], RNA_RES_TYPES["G"], RNA_RES_TYPES["C"])
    for r_idx in range(n_rna):
        base_atom = len(atom_coords)
        base_xyz = np.array([float(r_idx) * 4.5, 5.0, 1.0], dtype=np.float32)
        offsets = np.array(
            [[(j % 5) * 1.2, ((j // 5) % 5) * 1.2, (j // 25) * 1.2] for j in range(23)],
            dtype=np.float32,
        )
        # Ensure first 3 atoms are non-collinear for PAE frames.
        offsets[1] = np.array([1.4, 0.0, 0.0], dtype=np.float32)
        offsets[2] = np.array([0.0, 1.5, 0.0], dtype=np.float32)
        centered = offsets - offsets.mean(axis=0, keepdims=True)
        tok_res_type.append(rna_codes[r_idx % len(rna_codes)])
        tok_mol_type.append(int(MolType.RNA))
        tok_asym_id.append(rna_asym)
        tok_entity_id.append(rna_ent)
        tok_sym_id.append(0)
        tok_residue_idx.append(r_idx)
        tok_center.append(base_atom)
        tok_rep.append(base_atom + 1)
        tok_start.append(base_atom)
        tok_count.append(23)
        tok_frame.append([base_atom, base_atom + 1, base_atom + 2])
        tok_frame_valid.append(True)
        tok_lm_pos.append(-1)
        for j in range(23):
            atom_coords.append((base_xyz + offsets[j]).tolist())
            atom_resolved.append(True)
            atom_plddt.append(1.0)
            atom_element.append(7 if j % 4 == 0 else (8 if j % 4 == 1 else 6))
            atom_charge.append(0)
            atom_names.append(list(encode_atom_name(f"N{j:02d}" if j % 2 == 0 else f"C{j:02d}")))
            atom_ref_pos.append(centered[j].tolist())
            atom_uid.append(next_uid)
        next_uid += 1

    # Covalently bonded 4-atom symmetric ligand (entity_id=lig_ent, shared ref_space_uid).
    lig_asym = len(chains)
    lig_ent = next_ent
    next_ent += 1
    chains.append(ChainInfo("L", int(MolType.LIGAND), ""))
    lig_uid = next_uid
    next_uid += 1
    lig_tok_start = len(tok_res_type)
    lig_atom_start = len(atom_coords)
    lig_xyz = np.array(
        [
            [2.0, 2.0, 0.0],
            [2.0, 4.4, 0.0],
            [3.4, 2.0, 0.5],
            [3.4, 4.4, 0.5],
        ],
        dtype=np.float32,
    )
    lig_ref = lig_xyz - lig_xyz.mean(axis=0, keepdims=True)
    for j, (name, elem) in enumerate((("C1", 6), ("C2", 6), ("O1", 8), ("O2", 8))):
        atom_idx = len(atom_coords)
        tok_res_type.append(UNK_RES_TYPE)
        tok_mol_type.append(int(MolType.LIGAND))
        tok_asym_id.append(lig_asym)
        tok_entity_id.append(lig_ent)
        tok_sym_id.append(0)
        tok_residue_idx.append(0)
        tok_center.append(atom_idx)
        tok_rep.append(atom_idx)
        tok_start.append(atom_idx)
        tok_count.append(1)
        tok_frame.append([lig_atom_start, lig_atom_start + 1, lig_atom_start + 2])
        tok_frame_valid.append(True)
        tok_lm_pos.append(-1)
        atom_coords.append(lig_xyz[j].tolist())
        atom_resolved.append(True)
        atom_plddt.append(1.0)
        atom_element.append(elem)
        atom_charge.append(0)
        atom_names.append(list(encode_atom_name(name)))
        atom_ref_pos.append(lig_ref[j].tolist())
        atom_uid.append(lig_uid)
    # Internal ligand bonds + covalent linkage to protein token 0's CA atom.
    for u, v in ((0, 1), (0, 2), (1, 3)):
        tb_src.append(lig_tok_start + u)
        tb_dst.append(lig_tok_start + v)
        ab_src.append(lig_atom_start + u)
        ab_dst.append(lig_atom_start + v)
    tb_src.append(0)
    tb_dst.append(lig_tok_start)
    ab_src.append(int(prot.token_center_atom[0]))
    ab_dst.append(lig_atom_start)

    # CSR automorphism: identity and (0<->1, 2<->3) swap on the 4 ligand atoms.
    a0, a1, a2, a3 = (lig_atom_start + k for k in range(4))
    sym_groups = np.asarray([a0, a1, a2, a3, a1, a0, a3, a2], dtype=np.int32)
    sym_offsets = np.asarray([0, 4, 2], dtype=np.int32)

    if include_glycan:
        gly_asym = len(chains)
        gly_ent = next_ent
        next_ent += 1
        chains.append(ChainInfo("G", int(MolType.LIGAND), ""))
        gly_uid = next_uid
        next_uid += 1
        gly_tok_start = len(tok_res_type)
        gly_atom_start = len(atom_coords)
        gly_xyz = np.array([[5.0, 2.0, 3.0], [6.4, 2.0, 3.2]], dtype=np.float32)
        gly_ref = gly_xyz - gly_xyz.mean(axis=0, keepdims=True)
        for j, (name, elem) in enumerate((("C1", 6), ("O1", 8))):
            atom_idx = len(atom_coords)
            tok_res_type.append(UNK_RES_TYPE)
            tok_mol_type.append(int(MolType.LIGAND))
            tok_asym_id.append(gly_asym)
            tok_entity_id.append(gly_ent)
            tok_sym_id.append(0)
            tok_residue_idx.append(0)
            tok_center.append(atom_idx)
            tok_rep.append(atom_idx)
            tok_start.append(atom_idx)
            tok_count.append(1)
            tok_frame.append([atom_idx, atom_idx, atom_idx])
            tok_frame_valid.append(False)
            tok_lm_pos.append(-1)
            atom_coords.append(gly_xyz[j].tolist())
            atom_resolved.append(True)
            atom_plddt.append(1.0)
            atom_element.append(elem)
            atom_charge.append(0)
            atom_names.append(list(encode_atom_name(name)))
            atom_ref_pos.append(gly_ref[j].tolist())
            atom_uid.append(gly_uid)
        tb_src.extend([gly_tok_start, 1 if p_tok > 1 else 0])
        tb_dst.extend([gly_tok_start + 1, gly_tok_start])
        ab_src.extend([gly_atom_start, int(prot.token_center_atom[1 if p_tok > 1 else 0])])
        ab_dst.extend([gly_atom_start + 1, gly_atom_start])

    # Single-atom Zn2+ ion (frame_valid=False).
    ion_asym = len(chains)
    ion_ent = next_ent
    chains.append(ChainInfo("Z", int(MolType.LIGAND), ""))
    ion_atom = len(atom_coords)
    tok_res_type.append(UNK_RES_TYPE)
    tok_mol_type.append(int(MolType.LIGAND))
    tok_asym_id.append(ion_asym)
    tok_entity_id.append(ion_ent)
    tok_sym_id.append(0)
    tok_residue_idx.append(0)
    tok_center.append(ion_atom)
    tok_rep.append(ion_atom)
    tok_start.append(ion_atom)
    tok_count.append(1)
    tok_frame.append([ion_atom, ion_atom, ion_atom])
    tok_frame_valid.append(False)
    tok_lm_pos.append(-1)
    atom_coords.append([1.0, 3.0, 2.0])
    atom_resolved.append(True)
    atom_plddt.append(1.0)
    atom_element.append(30)
    atom_charge.append(2)
    atom_names.append(list(encode_atom_name("ZN")))
    atom_ref_pos.append([0.0, 0.0, 0.0])
    atom_uid.append(next_uid)

    return MolecularComplex(
        id=entry_id,
        is_distillation=False,
        token_res_type=np.asarray(tok_res_type, dtype=np.int8),
        token_mol_type=np.asarray(tok_mol_type, dtype=np.int8),
        token_asym_id=np.asarray(tok_asym_id, dtype=np.int32),
        token_entity_id=np.asarray(tok_entity_id, dtype=np.int32),
        token_sym_id=np.asarray(tok_sym_id, dtype=np.int32),
        token_residue_index=np.asarray(tok_residue_idx, dtype=np.int32),
        token_center_atom=np.asarray(tok_center, dtype=np.int32),
        token_rep_atom=np.asarray(tok_rep, dtype=np.int32),
        token_atom_start=np.asarray(tok_start, dtype=np.int32),
        token_atom_count=np.asarray(tok_count, dtype=np.int32),
        token_frame_atoms=np.asarray(tok_frame, dtype=np.int32),
        token_frame_valid=np.asarray(tok_frame_valid, dtype=np.bool_),
        token_lm_pos=np.asarray(tok_lm_pos, dtype=np.int32),
        atom_coords=np.asarray(atom_coords, dtype=np.float32),
        atom_resolved=np.asarray(atom_resolved, dtype=np.bool_),
        atom_plddt=np.asarray(atom_plddt, dtype=np.float32),
        atom_element=np.asarray(atom_element, dtype=np.uint8),
        atom_charge=np.asarray(atom_charge, dtype=np.int8),
        atom_name_chars=np.asarray(atom_names, dtype=np.uint8),
        atom_ref_pos=np.asarray(atom_ref_pos, dtype=np.float32),
        atom_ref_space_uid=np.asarray(atom_uid, dtype=np.int32),
        token_bonds_src=np.asarray(tb_src, dtype=np.int32),
        token_bonds_dst=np.asarray(tb_dst, dtype=np.int32),
        atom_bonds_src=np.asarray(ab_src, dtype=np.int32),
        atom_bonds_dst=np.asarray(ab_dst, dtype=np.int32),
        chains=chains,
        sym_atom_groups=sym_groups,
        sym_group_offsets=sym_offsets,
    )


def test_train_branch_all_atom_multimer_with_bonds_ion_and_symmetry(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    """Real 1crn (with C2 side chains) + RNA + bonded symmetric ligand + Zn ion + homomer copy."""
    crn = parsed("1crn")
    cplx = _append_all_atom_chains(
        crn, entry_id="crn_all_atom", include_homomer=True, include_glycan=False, n_rna=2
    )
    ex_all = featurize_complex(cplx, full_complex=cplx)
    ex_crn = featurize_complex(crn)
    # Mixed batch (homomer+sym_groups alongside monomer+None) with S=2 exercises row matching.
    mixed = collate_examples([ex_all, ex_crn], crop_size=128)
    model = _model(edr_enabled=True, edr_sigma_threshold=16.0, edr_eval_passes=2)
    settings = TrainSettings(
        diffusion_samples=2,
        diffusion_microbatch=1,
        confidence_rollout_steps=2,
        weights=LossWeights(bond=1.0, interface_mse=0.5, confidence=1e-4),
    )
    out = model(mixed.features, targets=mixed.targets, train=settings, num_loops=1)
    assert torch.isfinite(out.loss)
    assert "bond" in out.metrics
    assert math.isfinite(out.metrics["bond"]) and out.metrics["bond"] >= 0.0
    out.loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, missing
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_train_branch_asymmetric_homomer_crop_and_ligand_symmetry_invariance(
    parsed: Callable[[str], MolecularComplex], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review Focus #1 & #5: asymmetric 4hhb copy swap, ligand CSR swap, and E_atom == 0."""
    import oplm.fold.modeling_fold as modeling

    hhb = parsed("4hhb")
    tok_a = hhb.chain_tokens(0)
    tok_c = hhb.chain_tokens(2)
    resolved = hhb.atom_resolved.copy()
    plddt = np.full(hhb.atom_resolved.shape, 0.9, dtype=np.float32)
    for res_off in (8, 9, 10):
        t_idx = int(tok_c[res_off])
        s, cnt = int(hhb.token_atom_start[t_idx]), int(hhb.token_atom_count[t_idx])
        resolved[s : s + cnt] = False
    for t_idx in tok_a:
        s, cnt = int(hhb.token_atom_start[int(t_idx)]), int(hhb.token_atom_count[int(t_idx)])
        plddt[s : s + cnt] = 0.95
    for t_idx in tok_c:
        s, cnt = int(hhb.token_atom_start[int(t_idx)]), int(hhb.token_atom_count[int(t_idx)])
        plddt[s : s + cnt] = 0.42
    hhb_mod = dataclasses.replace(hhb, atom_resolved=resolved, atom_plddt=plddt)
    crop = hhb_mod.select_tokens(np.concatenate([tok_a[:12], tok_c[6:22]]))
    ex_hhb = featurize_complex(crop, full_complex=hhb_mod)
    ref = ex_hhb.targets.homomer_refs[0]
    assert ref is not None and len(ref.chains) == 2
    c_a, c_c = ref.chains

    gen = torch.Generator().manual_seed(17)
    rot = random_rotations(1, device=torch.device("cpu"), dtype=torch.float32, generator=gen)[0]
    shift = torch.tensor([6.0, -4.0, 2.5])
    pred_orig = ex_hhb.targets.coords @ rot.T + shift
    pred_swap = ex_hhb.targets.coords.clone()
    pred_swap[0, c_a.crop_atom_indices] = c_a.copy_coords[1] @ rot.T + shift
    pred_swap[0, c_c.crop_atom_indices] = c_c.copy_coords[0] @ rot.T + shift
    # Verify swap actually changes geometry (not degenerate).
    assert not torch.allclose(pred_orig, pred_swap)

    model = _model(pair_dropout=0.0, lm_input_mask_fraction=0.0)
    settings = TrainSettings(
        diffusion_samples=2,
        diffusion_microbatch=None,
        confidence_rollout_steps=1,
        weights=LossWeights(bond=1.0, interface_mse=0.5, confidence=1e-4),
    )

    seen_res: list[torch.Tensor] = []
    real_resolved_loss = modeling.resolved_loss

    def spy_resolved(logits: torch.Tensor, res_t: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
        seen_res.append(res_t.detach().clone())
        return real_resolved_loss(logits, res_t, am)

    monkeypatch.setattr(modeling, "resolved_loss", spy_resolved)

    def run_with_preds(p_den: torch.Tensor, p_roll: torch.Tensor) -> FoldTrainOutput:
        monkeypatch.setattr(model.structure_head, "denoise", lambda *_a, **_kw: p_den.clone())
        monkeypatch.setattr(model.structure_head, "sample", lambda *_a, **_kw: p_roll.clone())
        torch.manual_seed(99)
        return model(
            ex_hhb.features,
            targets=ex_hhb.targets,
            train=settings,
            num_loops=1,
            generator=torch.Generator().manual_seed(99),
        )

    # Fix confidence logits to zero-error / top bins so confidence loss invariance tests target
    # alignment directly (confidence_head inputs depend on rollout coordinates, so its random
    # logits differ slightly when asymmetric crop slots swap).
    orig_conf_fwd = model.confidence_head.forward

    def fixed_conf_fwd(*args: Any, **kwargs: Any) -> Any:
        c_out = orig_conf_fwd(*args, **kwargs)
        plddt_l = torch.zeros_like(c_out.plddt_logits)
        plddt_l[..., -1] = 50.0
        pde_l = torch.zeros_like(c_out.pde_logits)
        pde_l[..., 0] = 50.0
        pae_l = torch.zeros_like(c_out.pae_logits)
        pae_l[..., 0] = 50.0
        return dataclasses.replace(c_out, plddt_logits=plddt_l, pde_logits=pde_l, pae_logits=pae_l)

    monkeypatch.setattr(model.confidence_head, "forward", fixed_conf_fwd)

    out_orig = run_with_preds(pred_orig.repeat(2, 1, 1), pred_orig)
    out_swap = run_with_preds(pred_swap.repeat(2, 1, 1), pred_swap)
    assert out_orig.metrics["diffusion_mse"] < 1e-5
    assert out_swap.metrics["diffusion_mse"] < 1e-5
    for key in ("diffusion_mse", "smooth_lddt", "bond", "plddt", "pde", "pae"):
        assert out_swap.metrics[key] == pytest.approx(out_orig.metrics[key], abs=1e-4), key
    assert out_swap.metrics["plddt"] < 1e-4
    assert out_swap.metrics["pde"] < 1e-4
    assert out_swap.metrics["pae"] < 1e-4
    # Differing resolved masks between physical copies A and C must follow the winning assignment.
    assert len(seen_res) == 2
    assert bool(seen_res[0][0, c_a.crop_atom_indices].all())
    assert not bool(seen_res[1][0, c_a.crop_atom_indices].all())
    assert torch.equal(
        seen_res[1][0, c_a.crop_atom_indices],
        c_a.copy_resolved[1] & ex_hhb.features.atom_mask[0, c_a.crop_atom_indices],
    )
    assert torch.equal(
        seen_res[1][0, c_c.crop_atom_indices],
        c_c.copy_resolved[0] & ex_hhb.features.atom_mask[0, c_c.crop_atom_indices],
    )

    # Ligand CSR automorphism invariance through _train_branch (S=2 exercises sym_groups expand).
    prot_small = parsed("1crn").select_tokens(np.arange(6))
    cplx_lig = _append_all_atom_chains(
        prot_small, entry_id="lig_sym", include_homomer=False, include_glycan=False, n_rna=1
    )
    ex_lig = featurize_complex(cplx_lig, full_complex=cplx_lig)
    assert ex_lig.targets.sym_groups[0] is not None
    sg_vals = ex_lig.targets.sym_groups[0][0].long()
    a0, a1, a2, a3 = (int(x) for x in sg_vals[:4].tolist())
    lig_orig = ex_lig.targets.coords @ rot.T + shift
    lig_perm = ex_lig.targets.coords.clone()
    lig_perm[0, [a0, a1, a2, a3]] = lig_perm[0, [a1, a0, a3, a2]]
    lig_perm = lig_perm @ rot.T + shift

    def run_lig(p_den: torch.Tensor, p_roll: torch.Tensor) -> FoldTrainOutput:
        monkeypatch.setattr(model.structure_head, "denoise", lambda *_a, **_kw: p_den.clone())
        monkeypatch.setattr(model.structure_head, "sample", lambda *_a, **_kw: p_roll.clone())
        torch.manual_seed(99)
        return model(
            ex_lig.features,
            targets=ex_lig.targets,
            train=settings,
            num_loops=1,
            generator=torch.Generator().manual_seed(99),
        )

    out_lig_orig = run_lig(lig_orig.repeat(2, 1, 1), lig_orig)
    out_lig_perm = run_lig(lig_perm.repeat(2, 1, 1), lig_perm)
    assert out_lig_orig.metrics["diffusion_mse"] < 1e-5
    assert out_lig_perm.metrics["diffusion_mse"] < 1e-5
    for key in ("diffusion_mse", "smooth_lddt", "bond", "plddt", "pde", "pae"):
        assert out_lig_perm.metrics[key] == pytest.approx(out_lig_orig.metrics[key], abs=1e-4), key
    assert out_lig_perm.metrics["plddt"] < 1e-4
    assert out_lig_perm.metrics["pde"] < 1e-4
    assert out_lig_perm.metrics["pae"] < 1e-4

    # E_atom == 0 with loss_bond=1.0 returns finite loss, bond metric 0.0, and finite grads.
    monkeypatch.undo()
    crn_ex = featurize_complex(parsed("1crn"))
    assert crn_ex.targets.atom_bonds_mask.shape[1] == 0
    model.zero_grad(set_to_none=True)
    out_zero_bonds = model(
        crn_ex.features,
        targets=crn_ex.targets,
        train=TrainSettings(
            diffusion_samples=2,
            confidence_rollout_steps=1,
            weights=LossWeights(bond=1.0, interface_mse=0.5, confidence=1e-4),
        ),
        num_loops=1,
    )
    assert torch.isfinite(out_zero_bonds.loss) and out_zero_bonds.metrics["bond"] == 0.0
    out_zero_bonds.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def _make_two_chain_complex(
    prot: MolecularComplex,
    *,
    entry_id: str,
    shift: tuple[float, float, float],
    unresolved_b_slice: slice | None = None,
    is_distillation: bool = False,
    plddt_a: float | None = None,
    plddt_b: float | None = None,
) -> MolecularComplex:
    """Duplicate a real protein fragment into two distinct protein chains A and B."""
    L = prot.num_tokens
    A = prot.num_atoms
    max_uid = int(prot.atom_ref_space_uid.max()) if A > 0 else 0
    res_b = prot.atom_resolved.copy()
    if unresolved_b_slice is not None:
        res_b[unresolved_b_slice] = False
    atom_plddt_a = (
        prot.atom_plddt
        if plddt_a is None
        else np.full(prot.atom_plddt.shape, plddt_a, dtype=np.float32)
    )
    atom_plddt_b = (
        prot.atom_plddt
        if plddt_b is None
        else np.full(prot.atom_plddt.shape, plddt_b, dtype=np.float32)
    )
    offset = np.asarray(shift, dtype=np.float32)
    seq = prot.chains[0].protein_sequence
    empty_i32 = np.zeros(0, dtype=np.int32)
    return MolecularComplex(
        id=entry_id,
        is_distillation=is_distillation,
        token_res_type=np.concatenate([prot.token_res_type, prot.token_res_type]),
        token_mol_type=np.concatenate([prot.token_mol_type, prot.token_mol_type]),
        token_asym_id=np.concatenate([np.zeros(L, dtype=np.int32), np.ones(L, dtype=np.int32)]),
        token_entity_id=np.concatenate([np.zeros(L, dtype=np.int32), np.ones(L, dtype=np.int32)]),
        token_sym_id=np.zeros(2 * L, dtype=np.int32),
        token_residue_index=np.concatenate([prot.token_residue_index, prot.token_residue_index]),
        token_center_atom=np.concatenate([prot.token_center_atom, prot.token_center_atom + A]),
        token_rep_atom=np.concatenate([prot.token_rep_atom, prot.token_rep_atom + A]),
        token_atom_start=np.concatenate([prot.token_atom_start, prot.token_atom_start + A]),
        token_atom_count=np.concatenate([prot.token_atom_count, prot.token_atom_count]),
        token_frame_atoms=np.concatenate(
            [prot.token_frame_atoms, prot.token_frame_atoms + A], axis=0
        ),
        token_frame_valid=np.concatenate([prot.token_frame_valid, prot.token_frame_valid]),
        token_lm_pos=np.concatenate([prot.token_lm_pos, prot.token_lm_pos]),
        atom_coords=np.concatenate([prot.atom_coords, prot.atom_coords + offset], axis=0),
        atom_resolved=np.concatenate([prot.atom_resolved, res_b]),
        atom_plddt=np.concatenate([atom_plddt_a, atom_plddt_b]),
        atom_element=np.concatenate([prot.atom_element, prot.atom_element]),
        atom_charge=np.concatenate([prot.atom_charge, prot.atom_charge]),
        atom_name_chars=np.concatenate([prot.atom_name_chars, prot.atom_name_chars], axis=0),
        atom_ref_pos=np.concatenate([prot.atom_ref_pos, prot.atom_ref_pos], axis=0),
        atom_ref_space_uid=np.concatenate(
            [prot.atom_ref_space_uid, prot.atom_ref_space_uid + max_uid + 1]
        ),
        token_bonds_src=empty_i32,
        token_bonds_dst=empty_i32,
        atom_bonds_src=empty_i32,
        atom_bonds_dst=empty_i32,
        chains=[
            ChainInfo("A", int(MolType.PROTEIN), seq),
            ChainInfo("B", int(MolType.PROTEIN), seq),
        ],
    )


def test_train_settings_clash_defaults_positional_and_validation() -> None:
    """TrainSettings appends clash knobs without breaking positional calls and validates them."""
    pos = TrainSettings(3, 2, 2, LossWeights(clash=1.0))
    assert pos.clash_sigma_threshold == 1.5
    assert pos.clash_overlap_tolerance == 1.2

    for bad in (True, False, float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
        with pytest.raises(ValueError, match="clash_sigma_threshold"):
            TrainSettings(clash_sigma_threshold=bad)  # type: ignore[arg-type]

    for bad in (True, False, float("nan"), float("inf"), float("-inf"), -0.1):
        with pytest.raises(ValueError, match="clash_overlap_tolerance"):
            TrainSettings(clash_overlap_tolerance=bad)  # type: ignore[arg-type]


def test_clash_loss_low_sigma_gating_coord_mask_and_weight_scaling(
    parsed: Callable[[str], MolecularComplex], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Low-sigma gating, coord_mask filtering (unresolved + distillation pLDDT), weight scaling."""
    import oplm.fold.modeling_fold as modeling

    prot4 = parsed("1crn").select_tokens(np.arange(4))
    overlap_cplx = _make_two_chain_complex(
        prot4, entry_id="clash_overlap", shift=(0.1, 0.0, 0.0), unresolved_b_slice=slice(0, 2)
    )
    ex_overlap = featurize_complex(overlap_cplx)
    unres_heavy = (
        ~ex_overlap.targets.resolved
        & ex_overlap.features.atom_mask
        & (ex_overlap.features.ref_element > 1)
    )
    assert bool(unres_heavy.any())

    # sigma = 16 * exp(-4) ~= 0.293 A (deterministic because log_std=0.0).
    model = _model(
        train_noise_log_mean=-4.0,
        train_noise_log_std=0.0,
        pair_dropout=0.0,
        lm_input_mask_fraction=0.0,
    )
    clash_weight = 2.5
    only_clash_weights = LossWeights(
        diffusion_mse=0.0,
        smooth_lddt=0.0,
        distogram=0.0,
        confidence=0.0,
        clash=clash_weight,
    )
    clash_settings = TrainSettings(
        diffusion_samples=2,
        diffusion_microbatch=2,
        confidence_rollout_steps=1,
        weights=only_clash_weights,
        clash_sigma_threshold=1.5,
        clash_overlap_tolerance=1.2,
    )

    # Resolved overlapping chains incur positive clash, exact weight scaling, and finite grads.
    torch.manual_seed(0)
    out = model(
        ex_overlap.features,
        targets=ex_overlap.targets,
        train=clash_settings,
        num_loops=1,
    )
    assert out.metrics["clash"] > 0.0
    torch.testing.assert_close(
        out.loss,
        torch.tensor(clash_weight * out.metrics["clash"], dtype=out.loss.dtype),
        atol=1e-5,
        rtol=1e-5,
    )
    out.loss.backward()
    struct_grads = [
        p.grad
        for n, p in model.named_parameters()
        if n.startswith("structure_head.") and p.grad is not None
    ]
    assert struct_grads and any(g.abs().sum() > 0 for g in struct_grads)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # Tighter clash_overlap_tolerance (0.0 vs 1.2) produces a strictly larger clash penalty on the
    # same seeded draw, confirming overlap_tolerance flows from TrainSettings into clash_loss.
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    out_tight = model(
        ex_overlap.features,
        targets=ex_overlap.targets,
        train=dataclasses.replace(clash_settings, clash_overlap_tolerance=0.0),
        num_loops=1,
    )
    assert out_tight.metrics["clash"] > out.metrics["clash"]

    # Unresolved Chain B shifted 50 Å away: mask_unresolved_coords teleports its atoms to Chain A's
    # centroid, so coord_mask must exclude them to avoid synthetic centroid clashes.
    prot2 = parsed("1crn").select_tokens(np.arange(2))
    unres_cplx = _make_two_chain_complex(
        prot2,
        entry_id="clash_unresolved_chain_b",
        shift=(50.0, 0.0, 0.0),
        unresolved_b_slice=slice(None),
    )
    ex_unres = featurize_complex(unres_cplx)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    out_unres = model(
        ex_unres.features,
        targets=ex_unres.targets,
        train=clash_settings,
        num_loops=1,
    )
    assert out_unres.metrics["clash"] == 0.0
    assert out_unres.loss.item() == 0.0
    out_unres.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # Distillation complex: low-pLDDT Chain B (< min_distillation_plddt) is also collapsed onto the
    # centroid by mask_unresolved_coords and must yield clash == 0.0, whereas raising Chain B pLDDT
    # >= min_distillation_plddt on the same overlapping chains yields clash > 0.0.
    distill_low = featurize_complex(
        _make_two_chain_complex(
            prot2,
            entry_id="clash_distill_low_plddt",
            shift=(0.1, 0.0, 0.0),
            is_distillation=True,
            plddt_a=0.95,
            plddt_b=0.30,
        )
    )
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    out_distill_low = model(
        distill_low.features,
        targets=distill_low.targets,
        train=clash_settings,
        num_loops=1,
    )
    assert out_distill_low.metrics["clash"] == 0.0
    assert out_distill_low.loss.item() == 0.0
    out_distill_low.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    distill_high = featurize_complex(
        _make_two_chain_complex(
            prot2,
            entry_id="clash_distill_high_plddt",
            shift=(0.1, 0.0, 0.0),
            is_distillation=True,
            plddt_a=0.95,
            plddt_b=0.95,
        )
    )
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    out_distill_high = model(
        distill_high.features,
        targets=distill_high.targets,
        train=clash_settings,
        num_loops=1,
    )
    assert out_distill_high.metrics["clash"] > 0.0
    torch.testing.assert_close(
        out_distill_high.loss,
        torch.tensor(
            clash_weight * out_distill_high.metrics["clash"], dtype=out_distill_high.loss.dtype
        ),
        atol=1e-5,
        rtol=1e-5,
    )
    out_distill_high.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # Threshold below sigma (0.293 > 0.1) gates clash to exact 0.0 while keeping backward() intact.
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    out_gated = model(
        ex_overlap.features,
        targets=ex_overlap.targets,
        train=dataclasses.replace(clash_settings, clash_sigma_threshold=0.1),
        num_loops=1,
    )
    assert out_gated.metrics["clash"] == 0.0
    assert out_gated.loss.item() == 0.0
    out_gated.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # Both weights.clash == 0.0 and freeze_trunk=True skip clash_loss entirely and report 0.0.
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("clash_loss must be skipped when clash weight is 0 or trunk is frozen")

    monkeypatch.setattr(modeling, "clash_loss", _boom)

    out_zero_w = model(
        ex_overlap.features,
        targets=ex_overlap.targets,
        train=TrainSettings(
            diffusion_samples=2,
            diffusion_microbatch=2,
            confidence_rollout_steps=1,
            weights=LossWeights(confidence=0.0, clash=0.0),
        ),
        num_loops=1,
    )
    assert out_zero_w.metrics["clash"] == 0.0

    out_freeze = model(
        ex_overlap.features,
        targets=ex_overlap.targets,
        train=TrainSettings(
            diffusion_samples=2,
            diffusion_microbatch=2,
            confidence_rollout_steps=1,
            weights=LossWeights(confidence=1.0, clash=clash_weight),
            freeze_trunk=True,
        ),
        num_loops=1,
    )
    assert out_freeze.metrics["clash"] == 0.0


def test_clash_loss_with_edr_and_microbatch_checkpointing(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    """w.clash > 0 works under EDR sigma sorting and diffusion_microbatch < diffusion_samples."""
    prot4 = parsed("1crn").select_tokens(np.arange(4))
    ex_overlap = featurize_complex(
        _make_two_chain_complex(prot4, entry_id="clash_edr_overlap", shift=(0.1, 0.0, 0.0))
    )
    ex_mono = featurize_complex(prot4)
    mixed = collate_examples([ex_overlap, ex_mono], crop_size=32)

    model = _model(
        edr_enabled=True,
        edr_sigma_threshold=1.5,
        edr_eval_passes=2,
        train_noise_log_mean=-2.5,
        train_noise_log_std=1.5,
    )
    settings = TrainSettings(
        diffusion_samples=4,
        diffusion_microbatch=2,
        confidence_rollout_steps=1,
        weights=LossWeights(clash=1.0, confidence=1e-4),
        clash_sigma_threshold=1.5,
        clash_overlap_tolerance=1.2,
    )
    torch.manual_seed(0)
    out = model(mixed.features, targets=mixed.targets, train=settings, num_loops=1)
    assert torch.isfinite(out.loss)
    assert math.isfinite(out.metrics["clash"]) and out.metrics["clash"] >= 0.0
    out.loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, missing
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
