"""OplmForFolding: checkpoint names, custom inits, frozen-LM ownership, forward, save/load."""

from __future__ import annotations

import copy
import dataclasses
import re
from typing import TYPE_CHECKING, Any

import pytest
import torch
from transformers import AutoConfig, AutoModel

from oplm.fold import ChainSpec, FoldConfig, OplmForFolding, featurize
from oplm.fold.lm_shim import lm_state_count
from oplm.training.ema import build_ema
from tests.fold.helpers import tiny_fold_config, tiny_lm

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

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


def _tiny_cfg(**over: Any) -> FoldConfig:
    return tiny_fold_config(**{**_TINY, **over})


def test_default_model_architecture_shapes_and_prefix() -> None:
    with torch.device("meta"):
        model = OplmForFolding(FoldConfig())
    keys = list(model.state_dict())
    # transformers 4.x matches the prefix without a dot; a hit there silently skips loading
    assert not any(k.startswith(OplmForFolding.base_model_prefix) for k in keys)
    assert "input_embedder.token_bonds.weight" not in keys
    counts: dict[str, int] = {}
    for k in keys:
        m = re.match(r"(.*?)\.layers\.(\d+)\.", k)
        if m:
            counts[m.group(1)] = max(counts.get(m.group(1), 0), int(m.group(2)) + 1)
    assert counts == {
        "confidence_head.folding_trunk": 4,
        "folding_trunk": 24,
        "input_embedder.atom_encoder": 3,
        "lm_encoder": 4,
        "parcae.output_stack": 2,
        "structure_head.atom_decoder": 3,
        "structure_head.atom_encoder": 3,
        "structure_head.token_transformer": 12,
    }
    sd = model.state_dict()
    assert sd["distogram_head.weight"].shape == (64, 256)
    assert sd["input_embedder.pair_init_1.weight"].shape == (256, 417)
    assert sd["structure_head.coords_linear.weight"].shape == (128, 3)
    assert sd["structure_head.conditioning.pair_transition_0.mlp.gate_up_proj.weight"].shape == (
        1024,
        256,
    )
    assert sd["structure_head.token_transformer.layers.0.mlp.gate_up_proj.weight"].shape == (
        3072,
        768,
    )
    assert sd["confidence_head.plddt_weight"].shape == (24, 384, 50)
    assert sd["language_model.layer_weights"].shape == (25,)


def _assert_custom_inits(model: OplmForFolding) -> None:
    sd = model.state_dict()
    for i in range(model.config.diffusion_blocks):
        for g in ("attn_gate", "mlp_gate"):
            assert sd[f"structure_head.token_transformer.layers.{i}.{g}.weight"].abs().sum() == 0
            assert (sd[f"structure_head.token_transformer.layers.{i}.{g}.bias"] == -2.0).all()
    assert sd["structure_head.single_to_token.weight"].abs().sum() == 0
    assert sd["input_embedder.atom_encoder.layers.0.adaln_linear.weight"].abs().sum() == 0
    torch.testing.assert_close(sd["parcae.out_proj.weight"], torch.eye(model.config.pair_width))
    torch.testing.assert_close(
        sd["parcae.input_matrix_continuous"], torch.eye(model.config.pair_width)
    )
    assert sd["confidence_head.plddt_weight"].abs().sum() == 0
    assert sd["language_model.layer_weights"].abs().sum() == 0
    assert sd["input_embedder.pair_init_1.weight"].abs().sum() > 0  # generic init still runs


def test_custom_inits_survive_post_init_and_reload(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = OplmForFolding(_tiny_cfg())
    _assert_custom_inits(model)
    model.save_pretrained(tmp_path)
    reloaded = OplmForFolding.from_pretrained(tmp_path)
    _assert_custom_inits(reloaded)
    for k, v in model.state_dict().items():
        assert torch.equal(v, reloaded.state_dict()[k]), k


def test_frozen_lm_is_shared_under_deepcopy_and_stays_eval(tmp_path: Path) -> None:
    """Review Focus 5 and spec §6.6."""
    model = OplmForFolding(_tiny_cfg())
    lm = tiny_lm()
    model.attach_lm(lm, name_or_path="tiny-lm", revision="r1")
    assert model.lm is lm
    assert model.config.lm_name_or_path == "tiny-lm" and model.config.lm_revision == "r1"
    assert all(not p.requires_grad for p in lm.parameters())
    assert not any(n.startswith("_lm") or "backbone" in n for n, _ in model.named_parameters())
    assert not any("backbone" in k for k in model.state_dict())
    clone = copy.deepcopy(model)
    assert clone.lm is lm and clone.parcae is not model.parcae
    ema = build_ema(model, 0.99)
    assert ema.module.lm is lm
    model.train()
    assert model.training and not model.lm.training
    model.save_pretrained(tmp_path)
    from safetensors import safe_open

    with safe_open(str(tmp_path / "model.safetensors"), "pt") as f:
        assert not any("backbone" in k for k in f.keys())  # noqa: SIM118  # safe_open is not a dict


def test_attach_lm_validates_the_shape_contract() -> None:
    model = OplmForFolding(_tiny_cfg(lm_hidden_size=16))
    with pytest.raises(ValueError, match="lm_hidden_size"):
        model.attach_lm(tiny_lm())
    model = OplmForFolding(_tiny_cfg(lm_num_hidden_states=4))
    with pytest.raises(ValueError, match="lm_num_hidden_states"):
        model.attach_lm(tiny_lm())


def _features():
    return featurize([ChainSpec("MKV", "A"), ChainSpec("GG", "B", copies=2)])


def test_forward_end_to_end_is_deterministic_under_a_generator() -> None:
    torch.manual_seed(0)
    model = OplmForFolding(_tiny_cfg()).eval()
    model.attach_lm(tiny_lm())
    f = _features()
    with torch.no_grad():
        out = model(f, num_samples=2, generator=torch.Generator().manual_seed(3))
        again = model(f, num_samples=2, generator=torch.Generator().manual_seed(3))
    L, A = f.num_tokens, f.num_atoms
    assert out.coords.shape == (2, A, 3) and out.distogram_logits.shape == (1, L, L, 8)
    assert out.pair.shape == (1, L, L, 32)
    assert out.s_inputs.shape == (1, L, model.config.single_inputs_width)
    assert out.confidence.ptm.shape == (2,) and out.confidence.pair_chains_iptm.shape == (2, 3, 3)
    assert torch.isfinite(out.coords).all() and torch.isfinite(out.confidence.pae).all()
    torch.testing.assert_close(out.coords, again.coords)
    torch.testing.assert_close(out.distogram_logits, again.distogram_logits)


def test_inference_chunk_size_matches_unchunked() -> None:
    torch.manual_seed(0)
    whole = OplmForFolding(_tiny_cfg(inference_chunk_size=None)).eval()
    chunked = OplmForFolding(_tiny_cfg(inference_chunk_size=3)).eval()
    chunked.load_state_dict(whole.state_dict())
    f = _features()
    hs = torch.randn(1, f.num_tokens, 3, 32)
    with torch.no_grad():
        a = whole(f, lm_hidden_states=hs, generator=torch.Generator().manual_seed(5))
        b = chunked(f, lm_hidden_states=hs, generator=torch.Generator().manual_seed(5))
    torch.testing.assert_close(b.pair, a.pair, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b.coords, a.coords, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(b.confidence.plddt, a.confidence.plddt, atol=1e-5, rtol=1e-5)


def test_inference_encodes_the_lm_pair_once_with_the_same_result() -> None:
    """No dropout and no grad: the loop-invariant injection runs the LM encoder once."""
    torch.manual_seed(0)
    model = OplmForFolding(_tiny_cfg()).eval()
    f = _features()
    hs = torch.randn(1, f.num_tokens, 3, 32)
    calls: list[int] = []
    model.lm_encoder.register_forward_hook(lambda *_: calls.append(1))

    def run() -> Any:
        return model(
            f, lm_hidden_states=hs, num_loops=3, generator=torch.Generator().manual_seed(0)
        )

    with torch.no_grad():
        once = run()
    assert len(calls) == 1
    with torch.enable_grad():  # the per-loop path
        per_loop = run()
    assert len(calls) == 1 + 3
    torch.testing.assert_close(once.pair, per_loop.pair.detach())
    torch.testing.assert_close(once.coords, per_loop.coords.detach())


def test_inference_allocates_z0_after_lm_encoder_and_releases_z_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    model = OplmForFolding(_tiny_cfg()).eval()
    f = _features()
    hs = torch.randn(1, f.num_tokens, 3, 32)
    order: list[str] = []
    captured_emb: list[Any] = []
    orig_embed = model.input_embedder.forward

    def rec_embed(*args: Any, **kwargs: Any) -> Any:
        emb = orig_embed(*args, **kwargs)
        captured_emb.append(emb)
        return emb

    orig_init_state = model.parcae.init_state

    def rec_init_state(*args: Any, **kwargs: Any) -> Any:
        order.append("init_state")
        return orig_init_state(*args, **kwargs)

    model.lm_encoder.register_forward_hook(lambda *_: order.append("lm_encoder"))
    monkeypatch.setattr(model.input_embedder, "forward", rec_embed)
    monkeypatch.setattr(model.parcae, "init_state", rec_init_state)

    with torch.no_grad():
        model(f, lm_hidden_states=hs, num_loops=2, generator=torch.Generator().manual_seed(0))

    assert order == ["lm_encoder", "init_state"]
    assert captured_emb and captured_emb[0].z_init is None


def test_forward_accepts_precomputed_lm_states_and_z0() -> None:
    torch.manual_seed(0)
    model = OplmForFolding(_tiny_cfg()).eval()
    f = _features()
    hs = torch.randn(1, f.num_tokens, 3, 32)
    z0 = torch.zeros(1, f.num_tokens, f.num_tokens, 32)
    with torch.no_grad():
        out = model(
            f, lm_hidden_states=hs, z0=z0, num_loops=1, generator=torch.Generator().manual_seed(0)
        )
    assert out.coords.shape == (1, f.num_atoms, 3)
    with pytest.raises(RuntimeError, match="language model"):
        model(f)


def test_save_load_round_trip_and_auto_classes(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = OplmForFolding(_tiny_cfg()).eval()
    model.save_pretrained(tmp_path)
    assert (tmp_path / "config.json").read_text().find('"model_type": "oplm_fold"') >= 0
    cfg = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(cfg, FoldConfig) and cfg.pair_width == 32
    auto = AutoModel.from_pretrained(tmp_path)
    assert type(auto) is OplmForFolding
    reloaded, info = OplmForFolding.from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert reloaded.lm is None
    with_lm = OplmForFolding.from_pretrained(tmp_path, lm=tiny_lm())
    assert with_lm.lm is not None


def test_from_pretrained_resolves_the_lm_from_config(tmp_path: Path) -> None:
    lm = tiny_lm()
    lm.save_pretrained(tmp_path / "lm")
    model = OplmForFolding(_tiny_cfg(lm_name_or_path=str(tmp_path / "lm")))
    model.save_pretrained(tmp_path / "fold")
    reloaded = OplmForFolding.from_pretrained(tmp_path / "fold")
    assert reloaded.lm is not None and lm_state_count(reloaded.lm) == 3
    override = OplmForFolding.from_pretrained(
        tmp_path / "fold", lm_name_or_path=str(tmp_path / "lm")
    )
    assert override.lm is not None
    bad = OplmForFolding(_tiny_cfg(lm_name_or_path=str(tmp_path / "lm"), lm_hidden_size=16))
    bad.save_pretrained(tmp_path / "bad")
    with pytest.raises(ValueError, match="lm_hidden_size"):
        OplmForFolding.from_pretrained(tmp_path / "bad")


def test_gradient_checkpointing_reaches_every_pair_stack() -> None:
    model = OplmForFolding(_tiny_cfg())
    checkpointed = [
        model.folding_trunk,
        model.lm_encoder,
        model.parcae,
        model.parcae.output_stack,
        model.language_model,
        model.input_embedder,
        model.input_embedder.atom_encoder,
        model.structure_head.conditioning,
        model.structure_head.atom_encoder,
        model.structure_head.token_transformer,
        model.structure_head.atom_decoder,
        model.confidence_head.input_embedder,
        model.confidence_head.folding_trunk,
    ]
    model.gradient_checkpointing_enable()
    for mod in checkpointed:
        assert getattr(mod, "gradient_checkpointing", False), type(mod).__name__
    model.gradient_checkpointing_disable()
    for mod in checkpointed:
        assert not getattr(mod, "gradient_checkpointing", True), type(mod).__name__


def test_from_pretrained_resolves_an_esmc_identifier_through_the_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import oplm.fold.esmc as esmc

    class _Fake(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("C", (), {"hidden_size": 32, "num_hidden_layers": 2})()
            self.embed = torch.nn.Embedding(64, 32)

        def forward(
            self, input_ids, attention_mask=None, output_hidden_states=True, return_dict=True
        ):
            x = self.embed(input_ids)
            return type("O", (), {"hidden_states": torch.stack([x, x, x])})()

    monkeypatch.setattr(
        esmc,
        "load_esmc",
        lambda name, **kw: esmc.FrozenEsmC(_Fake(), name=name, revision=kw.get("revision")),
    )
    model = OplmForFolding(_tiny_cfg(lm_name_or_path="esmc:esmc_fake", lm_revision="v1"))
    model.save_pretrained(tmp_path / "fold")
    reloaded = OplmForFolding.from_pretrained(tmp_path / "fold")
    assert (
        reloaded.lm is not None and reloaded.lm.name == "esmc_fake" and reloaded.lm.revision == "v1"
    )


def test_attach_lm_guards_oplm_max_position_embeddings() -> None:
    lm = tiny_lm(max_position_embeddings=64)
    too_long = OplmForFolding(_tiny_cfg(lm_max_chain_length=64))  # 64 + 2 = 66 > 64
    with pytest.raises(ValueError, match="max_position_embeddings"):
        too_long.attach_lm(lm)
    exact = OplmForFolding(_tiny_cfg(lm_max_chain_length=62))  # 62 + 2 = 64 <= 64
    exact.attach_lm(lm)
    assert exact.lm is lm


def test_train_branch_is_invariant_to_crystallographic_offset_with_unresolved_atoms() -> None:
    from oplm.fold.data.featurize import FoldTargets
    from oplm.fold.modeling_fold import TrainSettings

    torch.manual_seed(0)
    model = OplmForFolding(_tiny_cfg(pair_dropout=0.0, lm_input_mask_fraction=0.0)).train()
    # Non-zero weights so zero-init adaLN / output gates do not hide the unresolved-atom leak.
    with torch.no_grad():
        for p in model.structure_head.parameters():
            if p.dim() > 1:
                p.normal_(0.0, 0.05)
    f = _features()
    hs = torch.randn(1, f.num_tokens, 3, 32)
    resolved = f.atom_mask.clone()
    resolved[0, 10:15] = False  # real atoms with missing coordinates at (0, 0, 0)
    coords = torch.randn(1, f.num_atoms, 3)
    coords[~resolved] = 0.0
    shifted = coords.clone()
    shifted[resolved] += torch.tensor([150.0, -250.0, 350.0])

    # Backbone frames from first 3 atoms of each token.
    starts = torch.tensor(
        [[int((f.atom_to_token[0] == i).nonzero()[0].item()) for i in range(f.num_tokens)]],
        dtype=torch.long,
    )
    frames = torch.stack([starts, starts + 1, starts + 2], dim=-1)
    settings = TrainSettings(diffusion_samples=2, confidence_rollout_steps=2)

    def run(c: torch.Tensor) -> float:
        targets = FoldTargets(
            coords=c,
            resolved=resolved,
            plddt=resolved.float(),
            frame_atom_idx=frames,
            frame_valid=f.token_mask.clone(),
            atom_bonds_src=torch.zeros(1, 0, dtype=torch.long),
            atom_bonds_dst=torch.zeros(1, 0, dtype=torch.long),
            atom_bonds_mask=torch.zeros(1, 0, dtype=torch.bool),
            is_distillation=torch.zeros(1, dtype=torch.bool),
        )
        torch.manual_seed(42)
        with torch.no_grad():
            out = model(
                f,
                targets=targets,
                train=settings,
                lm_hidden_states=hs,
                num_loops=1,
                generator=torch.Generator().manual_seed(42),
            )
        return float(out.loss)

    torch.testing.assert_close(
        torch.tensor(run(shifted)), torch.tensor(run(coords)), atol=1e-4, rtol=1e-4
    )


def test_distillation_coord_mask_and_resolved_loss_supervision(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    from oplm.config import FoldRunConfig
    from oplm.fold.data.collate import collate_examples
    from oplm.fold.data.featurize import featurize_complex
    from oplm.fold.modeling_fold import TrainSettings

    assert FoldRunConfig().min_distillation_plddt == 0.7
    for bad in (True, float("nan"), -0.1, 1.1):
        with pytest.raises(ValueError, match="min_distillation_plddt"):
            FoldRunConfig(min_distillation_plddt=bad)  # type: ignore[arg-type]

    ex = featurize_complex(parsed("1crn"))
    batch = collate_examples([ex, ex], crop_size=64)
    f, t = batch.features, batch.targets

    torch.manual_seed(0)
    model = OplmForFolding(_tiny_cfg(pair_dropout=0.0, lm_input_mask_fraction=0.0)).train()
    hs = torch.randn(2, f.num_tokens, 3, 32)
    settings = TrainSettings(
        diffusion_samples=2, confidence_rollout_steps=2, min_distillation_plddt=0.7
    )

    def forward_with(coords: torch.Tensor, plddt: torch.Tensor, is_distill: torch.Tensor) -> Any:
        targets = dataclasses.replace(t, coords=coords, plddt=plddt, is_distillation=is_distill)
        torch.manual_seed(17)
        return model(
            f,
            targets=targets,
            train=settings,
            lm_hidden_states=hs,
            num_loops=1,
            generator=torch.Generator().manual_seed(17),
        )

    # 1. Low-pLDDT distillation atoms are excluded from all geometry/distance losses.
    plddt = torch.full_like(t.plddt, 0.9)
    low = torch.zeros_like(t.resolved)
    low[0, 10:40] = True
    low[1, 50:80] = True
    plddt[low] = 0.3
    perturbed = t.coords.clone()
    perturbed[low] += 50.0
    is_both_distill = torch.tensor([True, True])
    with torch.no_grad():
        base_out = forward_with(t.coords, plddt, is_both_distill)
        pert_out = forward_with(perturbed, plddt, is_both_distill)
    for key in ("distogram", "diffusion_mse", "smooth_lddt", "plddt", "pde", "pae"):
        assert base_out.metrics[key] == pytest.approx(pert_out.metrics[key], abs=1e-5), key

    # 2. All-distillation batch: resolved metric is 0.0, loss finite, zero grad on resolved_weight.
    model.zero_grad(set_to_none=True)
    all_distill_out = forward_with(t.coords, plddt, is_both_distill)
    assert all_distill_out.metrics["resolved"] == 0.0
    assert torch.isfinite(all_distill_out.loss)
    all_distill_out.loss.backward()
    grad = model.confidence_head.resolved_weight.grad
    assert grad is None or torch.equal(grad, torch.zeros_like(grad))

    # 3. Mixed batch (sample 0 experimental, sample 1 distillation): resolved_loss is NOT diluted.
    with torch.no_grad():
        mixed_out = forward_with(t.coords, plddt, torch.tensor([False, True]))
        both_exp_out = forward_with(t.coords, plddt, torch.tensor([False, False]))
    # Both rows share identical coordinates/resolved masks; single-experimental resolved matches
    # both-experimental resolved rather than being halved by the distillation row.
    assert mixed_out.metrics["resolved"] > 0.0
    assert mixed_out.metrics["resolved"] == pytest.approx(
        both_exp_out.metrics["resolved"], rel=1e-4, abs=1e-4
    )


def test_forward_return_pair_logits_false_drops_pair_outputs_and_matches_scores() -> None:
    torch.manual_seed(0)
    model = OplmForFolding(_tiny_cfg()).eval()
    model.attach_lm(tiny_lm())
    f = _features()
    with torch.no_grad():
        full = model(f, num_samples=2, generator=torch.Generator().manual_seed(3))
        slim = model(
            f,
            num_samples=2,
            generator=torch.Generator().manual_seed(3),
            return_pair_logits=False,
        )
    assert full.distogram_logits is not None and full.pair is not None
    assert full.confidence.pae_logits is not None and full.confidence.pde_logits is not None
    assert slim.distogram_logits is None and slim.pair is None
    assert slim.confidence.pae_logits is None and slim.confidence.pde_logits is None
    torch.testing.assert_close(slim.coords, full.coords)
    torch.testing.assert_close(slim.confidence.plddt, full.confidence.plddt)
    torch.testing.assert_close(slim.confidence.pae, full.confidence.pae)
    torch.testing.assert_close(slim.confidence.ptm, full.confidence.ptm)
    torch.testing.assert_close(slim.confidence.iptm, full.confidence.iptm)


def test_distogram_head_tagged_and_no_lm_omits_lm_modules() -> None:
    model = OplmForFolding(_tiny_cfg(use_lm=False))
    assert model.language_model is None and model.lm_encoder is None
    assert getattr(model.distogram_head, "_is_output_head", False) is True
    with pytest.raises(ValueError, match="use_lm"):
        model.attach_lm(tiny_lm())


def test_confidence_disabled_returns_none_confidence() -> None:
    torch.manual_seed(0)
    model = OplmForFolding(_tiny_cfg(confidence_enabled=False, use_lm=False)).eval()
    assert model.confidence_head is None
    with pytest.raises(ValueError, match="confidence"):
        model.set_freeze_trunk(True)
    f = _features()
    with torch.no_grad():
        out = model(f, num_samples=2, generator=torch.Generator().manual_seed(3))
    assert out.confidence is None
    assert out.coords.shape == (2, f.num_atoms, 3) and torch.isfinite(out.coords).all()


def test_from_pretrained_device_and_auto_lm_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import oplm.fold.esmc as esmc
    from oplm.fold.cli import _load_folder

    lm = tiny_lm()
    lm.save_pretrained(tmp_path / "lm")
    model = OplmForFolding(_tiny_cfg(lm_name_or_path=str(tmp_path / "lm")))
    model.save_pretrained(tmp_path / "fold")

    # device and device_map are mutually exclusive.
    with pytest.raises(ValueError, match="device_map"):
        OplmForFolding.from_pretrained(tmp_path / "fold", device="cpu", device_map="cpu")

    # Auto-resolved LM follows .to() / _apply() on the head and restores target dtype on CPU.
    auto_model = OplmForFolding.from_pretrained(tmp_path / "fold", device="cpu")
    assert auto_model.lm is not None and auto_model._lm_auto_managed is True
    auto_model.lm.to(torch.bfloat16)
    assert next(auto_model.lm.parameters()).dtype == torch.bfloat16
    auto_model.to("cpu")
    assert next(auto_model.lm.parameters()).dtype == torch.float32
    assert next(auto_model.parameters()).dtype == torch.float32

    # Deepcopy / EMA clones share _lm without taking auto-management ownership.
    clone = copy.deepcopy(auto_model)
    assert clone.lm is auto_model.lm and clone._lm_auto_managed is False
    auto_model.lm.to(torch.bfloat16)
    clone.to("cpu")
    assert next(auto_model.lm.parameters()).dtype == torch.bfloat16

    # Explicitly attached LM keeps caller's device and dtype across head .to() moves.
    manual_lm = tiny_lm().to(torch.bfloat16)
    manual_model = OplmForFolding.from_pretrained(tmp_path / "fold", lm=manual_lm)
    assert manual_model._lm_auto_managed is False
    manual_model.to("cpu")
    assert next(manual_model.lm.parameters()).dtype == torch.bfloat16

    # esmc:* loads directly on target device/dtype when device is passed (including via CLI),
    # and reloads across device-type transitions during _sync_auto_lm.
    class _FakeEsmc(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("C", (), {"hidden_size": 32, "num_hidden_layers": 2})()
            self.embed = torch.nn.Embedding(64, 32)

        def forward(
            self, input_ids, attention_mask=None, output_hidden_states=True, return_dict=True
        ):
            x = self.embed(input_ids)
            return type("O", (), {"hidden_states": torch.stack([x, x, x])})()

    load_calls: list[tuple[str, Any, Any, Any]] = []

    def fake_load_esmc(name: str, **kw: Any) -> esmc.FrozenEsmC:
        load_calls.append((name, kw.get("revision"), kw.get("device"), kw.get("dtype")))
        return esmc.FrozenEsmC(_FakeEsmc(), name=name, revision=kw.get("revision"))

    monkeypatch.setattr(esmc, "load_esmc", fake_load_esmc)
    esmc_head = OplmForFolding(_tiny_cfg(lm_name_or_path="esmc:esmc_fake", lm_revision="r2"))
    esmc_head.save_pretrained(tmp_path / "esmc_fold")

    # Simulate target CUDA device on CPU-only hosts to verify CLI passes device before LM load.
    orig_to = OplmForFolding.to
    fake_device_box: list[torch.device | None] = [None]

    def fake_to(self: OplmForFolding, *args: Any, **kwargs: Any) -> OplmForFolding:
        dev = args[0] if args else kwargs.get("device")
        if dev is not None and torch.device(dev).type == "cuda":
            fake_device_box[0] = torch.device(dev)
            return self
        return orig_to(self, *args, **kwargs)

    orig_device_prop = OplmForFolding.device

    @property
    def fake_device(self: OplmForFolding) -> torch.device:
        return fake_device_box[0] if fake_device_box[0] is not None else orig_device_prop.fget(self)

    monkeypatch.setattr(OplmForFolding, "to", fake_to)
    monkeypatch.setattr(OplmForFolding, "device", fake_device)
    folder, dev = _load_folder(tmp_path / "esmc_fold", lm=None, device="cuda:0")
    assert dev == torch.device("cuda:0") and folder.lm is not None
    assert load_calls == [("esmc_fake", "r2", torch.device("cuda:0"), torch.bfloat16)]

    # Verify _sync_auto_lm reloads esmc:* when transitioning across device types.
    monkeypatch.setattr(OplmForFolding, "to", orig_to)
    monkeypatch.setattr(OplmForFolding, "device", orig_device_prop)
    fake_device_box[0] = None
    load_calls.clear()
    cpu_esmc = OplmForFolding.from_pretrained(tmp_path / "esmc_fold", device="cpu")
    assert load_calls == [("esmc_fake", "r2", torch.device("cpu"), None)]
    reloaded_targets: list[tuple[torch.device, torch.dtype]] = []

    def spy_load_frozen_lm(
        source: str | Path,
        *,
        revision: str | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> torch.nn.Module:
        assert source == "esmc:esmc_fake" and revision == "r2"
        assert device is not None and dtype is not None
        reloaded_targets.append((torch.device(device), dtype))
        mod = esmc.FrozenEsmC(_FakeEsmc(), name="esmc_fake", revision=revision)
        # Keep dummy parameters on CPU when host has no CUDA device.
        monkeypatch.setattr(mod, "to", lambda *a, **kw: mod)
        return mod

    import oplm.fold.modeling_fold as mf

    monkeypatch.setattr(mf, "load_frozen_lm", spy_load_frozen_lm)
    cpu_esmc._sync_auto_lm(torch.device("cuda", 0))
    assert reloaded_targets == [(torch.device("cuda", 0), torch.bfloat16)]

    if torch.cuda.is_available():
        cuda_model = OplmForFolding.from_pretrained(tmp_path / "fold").to("cuda")
        assert cuda_model.lm is not None
        p_cuda = next(cuda_model.lm.parameters())
        assert p_cuda.device.type == "cuda" and p_cuda.dtype == torch.bfloat16
        cuda_model.cpu()
        p_cpu = next(cuda_model.lm.parameters())
        assert p_cpu.device.type == "cpu" and p_cpu.dtype == torch.float32
