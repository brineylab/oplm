"""Tests for optimizer parameter partitioning (Phase 3 head-exclusion fix).

The MLM head is ``OplmForMaskedLM.lm_head`` (an ``OplmMLMHead``). Muon must never
claim its 2-D weights (``lm_head.dense.weight`` and, when untied,
``lm_head.decoder.weight``) — those belong on AdamW-with-decay. Norms, biases, and
any ``embed``-named weight go to AdamW-no-decay.
"""

from __future__ import annotations

import math

import pytest
import torch

from oplm.config import TrainConfig
from oplm.model import OplmConfig as OplmModelConfig
from oplm.model import OplmForMaskedLM
from oplm.training.optim import (
    OptimizerParamGroups,
    get_schedule_fn,
    partition_optimizer_params,
)


def _model() -> OplmForMaskedLM:
    """Build a tiny untied ``OplmForMaskedLM`` (default ``tie_word_embeddings=False``)."""
    return OplmForMaskedLM(
        OplmModelConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_hidden_layers=2,
            max_position_embeddings=64,
        )
    )


def _mup_model() -> OplmForMaskedLM:
    """A μP-enabled model at width 256 over base width 64 (m = 4, m_ffn = 3)."""
    return OplmForMaskedLM(
        OplmModelConfig(
            hidden_size=256,
            num_attention_heads=4,
            num_hidden_layers=2,
            max_position_embeddings=64,
            mup_enable=True,
            mup_base_width=64,
        )
    )


def _names_of(params: list[torch.nn.Parameter], id_to_name: dict[int, str]) -> set[str]:
    """Map a parameter list back to its parameter names via ``id()`` lookup."""
    return {id_to_name[id(p)] for p in params}


def _muon_params(groups: OptimizerParamGroups) -> list[torch.nn.Parameter]:
    return [param for group in groups.muon_groups for param in group.params]


def test_muon_excludes_lm_head_weights() -> None:
    """Under Muon, no ``lm_head.*`` weight leaks into Muon; both 2-D head weights go to AdamW."""
    model = _model()
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    groups = partition_optimizer_params(model, TrainConfig(optimizer="muon"))

    muon_names = _names_of(_muon_params(groups), id_to_name)
    assert not any(name.startswith("lm_head.") for name in muon_names)

    decay_names = _names_of(groups.adamw_decay_params, id_to_name)
    assert "lm_head.dense.weight" in decay_names
    assert "lm_head.decoder.weight" in decay_names  # present because the model is untied

    # Muon still claims the backbone's 2-D hidden weights (otherwise the run errors).
    assert muon_names, "Muon received no eligible parameters"


def test_no_decay_holds_norms_biases_and_embeddings() -> None:
    """1-D params (norms/biases) and any ``embed``-named weight land on AdamW-no-decay."""
    model = _model()
    groups = partition_optimizer_params(model, TrainConfig(optimizer="muon"))

    no_decay_ids = {id(p) for p in groups.adamw_no_decay_params}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or "embed" in name:
            assert id(param) in no_decay_ids, f"{name} should be AdamW-no-decay"


def test_partition_covers_every_trainable_param_once() -> None:
    """The three groups tile the trainable parameter set exactly (no gaps, no dupes)."""
    model = _model()
    groups = partition_optimizer_params(model, TrainConfig(optimizer="muon"))

    grouped = [
        *_muon_params(groups),
        *groups.adamw_decay_params,
        *groups.adamw_no_decay_params,
    ]
    grouped_ids = [id(p) for p in grouped]
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}

    assert len(grouped_ids) == len(set(grouped_ids))  # no parameter counted twice
    assert set(grouped_ids) == trainable_ids  # full coverage


def test_adamw_leaves_muon_group_empty() -> None:
    """With the default AdamW optimizer, nothing is routed to Muon."""
    model = _model()
    groups = partition_optimizer_params(model, TrainConfig(optimizer="adamw"))
    assert _muon_params(groups) == []


def test_mup_partition_tags_scaled_adamw_groups() -> None:
    """Under μP, AdamW groups carry per-matrix LR multipliers (the new μP groups).

    Complements ``test_mup.py`` (which asserts the built optimizers' LRs) by
    checking the partition-level contract: ``lm_head.dense`` lands in a ``1/m``
    group, the untied readout in a ``×1`` group, and the backbone hidden weights
    stay on Muon (never in an AdamW μP group).
    """
    model = _mup_model()
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    groups = partition_optimizer_params(model, TrainConfig(optimizer="muon"))
    m = model.config.mup_width_mult()

    def lr_mult_of(name: str) -> float:
        return next(
            g.lr_mult
            for g in groups.adamw_groups
            if any(id_to_name[id(p)] == name for p in g.params)
        )

    assert lr_mult_of("lm_head.dense.weight") == pytest.approx(1.0 / m)
    assert lr_mult_of("lm_head.decoder.weight") == 1.0  # μP readout: width-independent

    muon_names = _names_of(_muon_params(groups), id_to_name)
    assert "oplm.backbone.layers.0.attention.q_proj.weight" in muon_names
    assert not any(name.startswith("lm_head.") for name in muon_names)


def test_mup_off_partition_lr_mults_all_one() -> None:
    """With μP off, every AdamW group keeps ``lr_mult == 1.0`` (no behavior change)."""
    model = _model()  # μP disabled by default
    for optimizer in ("adamw", "muon"):
        groups = partition_optimizer_params(model, TrainConfig(optimizer=optimizer))
        assert all(g.lr_mult == 1.0 for g in groups.adamw_groups)
        assert len(groups.adamw_groups) <= 2  # only the usual decay / no-decay split


def test_zero_depth_exponent_keeps_one_muon_lr_group() -> None:
    model = _model()
    groups = partition_optimizer_params(
        model,
        TrainConfig(
            optimizer="muon",
            mup_depth_lr_exponent=0.0,
            mup_depth_reference_layers=24,
        ),
    )
    assert len(groups.muon_groups) == 1
    assert groups.muon_groups[0].lr_mult == 1.0


def test_residual_gates_land_in_no_decay_group() -> None:
    """1-D residual-gate params route to AdamW-no-decay under both adamw and muon.

    Under Muon the no-decay group is consumed by the auxiliary AdamW optimizer, so
    this also confirms the gates never leak into Muon (which claims only 2-D weights).
    """
    model = OplmForMaskedLM(
        OplmModelConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_hidden_layers=2,
            max_position_embeddings=64,
            residual_gate="channel",
        )
    )
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    gate_names = {n for n in id_to_name.values() if n.endswith(("attn_gate", "ffn_gate"))}
    assert len(gate_names) == 4, "expected attn_gate + ffn_gate per layer (2 layers)"

    for optimizer in ("adamw", "muon"):
        groups = partition_optimizer_params(model, TrainConfig(optimizer=optimizer))
        no_decay = _names_of(groups.adamw_no_decay_params, id_to_name)
        muon = _names_of(_muon_params(groups), id_to_name)
        assert gate_names <= no_decay, f"gates missing from no-decay under {optimizer}"
        assert not (gate_names & muon), f"gates leaked into Muon under {optimizer}"


def test_adamw_lr_mult_scales_only_the_adamw_groups() -> None:
    """``adamw_lr_mult`` rescales every AdamW group's LR; Muon groups are untouched."""
    from oplm.training.optim import build_optimizers

    model = _model()
    base = TrainConfig(optimizer="muon", muon_adjust_lr_fn="original", lr=1e-2)
    scaled = TrainConfig(optimizer="muon", muon_adjust_lr_fn="original", lr=1e-2, adamw_lr_mult=0.1)
    muon_base, adamw_base = build_optimizers(model, base)
    muon_scaled, adamw_scaled = build_optimizers(model, scaled)

    assert [g["lr"] for g in muon_scaled.param_groups] == [g["lr"] for g in muon_base.param_groups]
    for g_scaled, g_base in zip(adamw_scaled.param_groups, adamw_base.param_groups, strict=True):
        assert g_scaled["lr"] == pytest.approx(0.1 * g_base["lr"])
        assert g_scaled["weight_decay"] == g_base["weight_decay"]


def _decay_model() -> OplmForMaskedLM:
    """LayerNorm (gains + biases), channel gates at a non-1 init, value residual, L2 QK scales."""
    return OplmForMaskedLM(
        OplmModelConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_hidden_layers=2,
            max_position_embeddings=64,
            norm_type="layernorm",
            residual_gate="channel",
            residual_gate_init=0.5,
            value_residual="learnable",
            qk_norm_mode="l2",
        )
    )


def _decay_of(groups: OptimizerParamGroups, id_to_name: dict[int, str]) -> dict[str, tuple]:
    return {
        id_to_name[id(p)]: (g.weight_decay, g.decay_target)
        for g in groups.adamw_groups
        for p in g.params
    }


def test_decay_knobs_off_keep_the_default_groups() -> None:
    """Both knobs at 0 (the default): embeddings, norms, biases and gates stay undecayed."""
    model = _decay_model()
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    groups = partition_optimizer_params(model, TrainConfig(optimizer="muon"))
    assert all(g.decay_target == 0.0 for g in groups.adamw_groups)
    assert sorted(g.weight_decay for g in groups.adamw_groups) == [0.0, 0.01]  # the usual two
    decay = _decay_of(groups, id_to_name)
    assert all(
        decay[n] == (0.0, 0.0) for n in decay if "embed" in n or n.endswith(("bias", "gate"))
    )


def test_decay_knobs_route_each_param_to_its_target() -> None:
    model = _decay_model()
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    cfg = TrainConfig(optimizer="muon", embedding_weight_decay=0.02, weight_decay_to_init=0.05)
    decay = _decay_of(partition_optimizer_params(model, cfg), id_to_name)
    assert decay["oplm.backbone.embed_tokens.embed_tokens.weight"] == (0.02, 0.0)
    for name, wd_target in decay.items():
        if name.endswith("norm.weight"):
            assert wd_target == (0.05, 1.0), name
        elif name.endswith(("attn_gate", "ffn_gate")):
            assert wd_target == (0.05, 0.5), name  # model.residual_gate_init
        elif name.endswith(".bias"):
            assert wd_target == (0.05, 0.0), name
        elif name.endswith(("value_residual_lambda", "qk_l2_scale")):
            assert wd_target == (0.0, 0.0), name  # never decayed
    assert decay["lm_head.dense.weight"] == (0.01, 0.0)  # weight_decay, unchanged


def test_decay_pulls_each_param_toward_its_target() -> None:
    """With zero gradients Adam's update is 0, so one step is exactly the decay."""
    from oplm.training.optim import build_optimizers

    model = _decay_model()
    cfg = TrainConfig(
        optimizer="muon",
        muon_adjust_lr_fn="original",
        lr=0.1,
        embedding_weight_decay=0.5,
        weight_decay_to_init=0.5,
    )
    _, adamw = build_optimizers(model, cfg)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for p in params.values():
            p.fill_(3.0)
            p.grad = torch.zeros_like(p)
    adamw.step()
    shrink = 1 - 0.1 * 0.5
    expected = {
        "oplm.backbone.embed_tokens.embed_tokens.weight": 3.0 * shrink,
        "oplm.backbone.layers.0.attn_norm.weight": 1.0 + 2.0 * shrink,
        "oplm.backbone.layers.0.attn_norm.bias": 3.0 * shrink,
        "oplm.backbone.layers.0.attn_gate": 0.5 + 2.5 * shrink,
        "oplm.backbone.layers.1.attention.value_residual_lambda": 3.0,
    }
    for name, value in expected.items():
        torch.testing.assert_close(params[name], torch.full_like(params[name], value), msg=name)


def test_optimizer_state_from_before_decay_targets_loads() -> None:
    """Checkpoints saved before ``decay_target`` existed have no such key in their groups."""
    from oplm.training.optim import build_optimizers

    model = _decay_model()
    cfg = TrainConfig(optimizer="muon", muon_adjust_lr_fn="original")
    _, adamw = build_optimizers(model, cfg)
    state = adamw.state_dict()
    for group in state["param_groups"]:
        del group["decay_target"]
    _, fresh = build_optimizers(model, cfg)
    fresh.load_state_dict(state)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    fresh.step()


@pytest.mark.parametrize("name", ["embedding_weight_decay", "weight_decay_to_init"])
def test_decay_knobs_reject_negative_values(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        TrainConfig(**{name: -0.1})


def test_group_structure_depends_on_which_knobs_are_on_not_their_values() -> None:
    """Equal decay values must not merge groups: a branch that changes one value would then
    change the group structure and no longer load the checkpoint's optimizer state."""
    model = _decay_model()
    shapes = []
    for value in (0.01, 0.03):  # 0.01 equals weight_decay
        cfg = TrainConfig(
            optimizer="muon", embedding_weight_decay=value, weight_decay_to_init=value
        )
        groups = partition_optimizer_params(model, cfg).adamw_groups
        shapes.append([(len(g.params), g.decay_target) for g in groups])
    assert shapes[0] == shapes[1]


@pytest.mark.parametrize(
    ("scheduler", "quarter"),
    [
        ("wsd_linear", 0.75),
        ("wsd_cosine", 0.5 * (1 + math.cos(math.pi / 4))),
        ("wsd_sqrt", 0.5),
    ],
)
def test_wsd_decay_shapes(scheduler: str, quarter: float) -> None:
    """Each WSD shape: plateau at 1, its own value a quarter into the decay, floor at the end."""
    r = 0.1
    fn = get_schedule_fn(scheduler, warmup_steps=0, total_steps=500, min_ratio=r, stable_steps=100)
    assert fn(0) == fn(99) == 1.0
    assert fn(200) == pytest.approx(r + (1 - r) * quarter)  # decay_steps=400, 100/400 = 0.25
    assert fn(500) == pytest.approx(r)
    assert fn(520) == pytest.approx(r)  # past the end: held at the floor
    decay = [fn(s) for s in range(100, 521)]
    assert all(a >= b for a, b in zip(decay, decay[1:], strict=False))


def _muon_toy(seed: int = 0) -> tuple[list[torch.nn.Parameter], list[dict]]:
    """Square, wide and tall matrices (repeated shapes) over two LR groups."""
    gen = torch.Generator().manual_seed(seed)
    shapes = [(8, 8), (8, 24), (24, 8), (8, 8), (8, 24), (24, 8), (8, 8), (8, 8)]
    params = [torch.nn.Parameter(torch.randn(s, generator=gen)) for s in shapes]
    groups = [{"params": params[:5], "lr": 0.02}, {"params": params[5:], "lr": 0.01}]
    return params, groups


def _set_muon_toy_grads(params: list[torch.nn.Parameter], gen: torch.Generator) -> None:
    """Random grads; params[0] gets an all-zero grad and params[-1] none at all."""
    for p in params[:-1]:
        p.grad = torch.randn(p.shape, generator=gen)
    params[0].grad.zero_()


@pytest.mark.parametrize("nesterov", [True, False])
def test_muon_matches_torch_muon(nesterov: bool) -> None:
    """The batched step is stock Muon within bf16 rounding, on every shape and group."""
    from oplm.training.optim import Muon

    kwargs = {"weight_decay": 0.01, "nesterov": nesterov, "adjust_lr_fn": "original"}
    ours_params, ours_groups = _muon_toy()
    ref_params, ref_groups = _muon_toy()
    ours, ref = Muon(ours_groups, **kwargs), torch.optim.Muon(ref_groups, **kwargs)
    untouched = ours_params[-1].detach().clone()

    for step in range(4):
        _set_muon_toy_grads(ours_params, torch.Generator().manual_seed(100 + step))
        _set_muon_toy_grads(ref_params, torch.Generator().manual_seed(100 + step))
        ours.step()
        ref.step()
        for a, b in zip(ours_params, ref_params, strict=True):
            assert torch.isfinite(a).all()
            # bf16 Newton-Schulz: batched and per-matrix kernels round differently.
            torch.testing.assert_close(a, b, rtol=0, atol=2e-2 * 0.02)
    assert torch.equal(ours_params[-1], untouched)
    assert all(not ours.state[p] for p in ours_params[-1:])


def test_muon_state_dict_interchangeable_with_torch_muon() -> None:
    """Checkpoints written by either Muon load into the other and continue the same."""
    from oplm.training.optim import Muon

    def run(first: type, second: type) -> list[torch.Tensor]:
        params, groups = _muon_toy()
        opt = first(groups, weight_decay=0.01)
        _set_muon_toy_grads(params, torch.Generator().manual_seed(1))
        opt.step()
        resumed = second(groups, weight_decay=0.01)
        resumed.load_state_dict(opt.state_dict())
        _set_muon_toy_grads(params, torch.Generator().manual_seed(2))
        resumed.step()
        return [p.detach().clone() for p in params]

    for a, b in zip(run(torch.optim.Muon, Muon), run(Muon, torch.optim.Muon), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=2e-2 * 0.02)


def test_hsdp_keeps_torch_muon() -> None:
    """The distributed Muon needs replicated params, so HSDP stays on stock Muon."""
    from oplm.training.optim import Muon, build_optimizers

    ddp = build_optimizers(_model(), TrainConfig(optimizer="muon"))[0]
    hsdp = build_optimizers(_model(), TrainConfig(optimizer="muon", parallelism="hsdp"))[0]
    assert type(ddp) is Muon
    assert type(hsdp) is torch.optim.Muon


@pytest.mark.parametrize("optimizer", ["muon", "adamw"])
def test_step2_loop_param_groups_and_no_decay_invariants(optimizer: str) -> None:
    """Step 2 loop params route to the exact intended optimizer, decay, and target groups."""
    model = OplmForMaskedLM(
        OplmModelConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_hidden_layers=4,
            max_position_embeddings=64,
            norm_type="layernorm",
            norm_strategy="sandwich",
            value_residual="learnable",
            num_loops=3,
            loop_strategy="stack",
            loop_start=1,
            loop_end=3,
            loop_input_injection="decayed",
            loop_gate="channel",
            loop_gate_init=0.0,
            loop_untie_norms=True,
            loop_step_conditioning="sinusoidal",
        )
    )
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    cfg = TrainConfig(optimizer=optimizer, weight_decay=0.01, weight_decay_to_init=0.1)
    groups = partition_optimizer_params(model, cfg)
    muon_names = _names_of(_muon_params(groups), id_to_name)
    decay = _decay_of(groups, id_to_name)

    untied_norm_weights = {
        n
        for n in id_to_name.values()
        if any(
            m in n
            for m in (
                ".loop_attn_norms.",
                ".loop_ffn_norms.",
                ".loop_attn_post_norms.",
                ".loop_ffn_post_norms.",
            )
        )
        and n.endswith(".weight")
    }
    assert untied_norm_weights
    for name in untied_norm_weights:
        assert decay[name] == (0.1, 1.0), name
        assert name not in muon_names

    untied_norm_biases = {n.removesuffix(".weight") + ".bias" for n in untied_norm_weights}
    for name in untied_norm_biases:
        assert decay[name] == (0.1, 0.0), name

    no_decay_expected = {
        "oplm.backbone.loop_injector.log_delta",
        "oplm.backbone.loop_injector.log_state_decay",
        "oplm.backbone.loop_injector.input_matrix_continuous",
        "oplm.backbone.loop_gate_module.gates.0",
        "oplm.backbone.loop_gate_module.gates.1",
        "oplm.backbone.layers.1.attention.loop_value_residual_lambdas.0",
        "oplm.backbone.layers.1.attention.loop_value_residual_lambdas.1",
        "oplm.backbone.layers.2.attention.loop_value_residual_lambdas.0",
        "oplm.backbone.layers.2.attention.loop_value_residual_lambdas.1",
    }
    for name in no_decay_expected:
        assert decay[name] == (0.0, 0.0), name
        assert name not in muon_names

    for name in (
        "oplm.backbone.loop_step_cond.fc1.weight",
        "oplm.backbone.loop_step_cond.fc2.weight",
    ):
        if optimizer == "muon":
            assert name in muon_names
        else:
            assert decay[name] == (0.01, 0.0)

    # Check concat_proj and orthogonal injection parameter placement too.
    concat_model = OplmForMaskedLM(
        OplmModelConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_hidden_layers=4,
            max_position_embeddings=64,
            num_loops=3,
            loop_strategy="stack",
            loop_start=1,
            loop_end=3,
            loop_input_injection="concat_proj",
        )
    )
    c_map = {id(p): n for n, p in concat_model.named_parameters()}
    c_groups = partition_optimizer_params(concat_model, cfg)
    c_muon = _names_of(_muon_params(c_groups), c_map)
    c_decay = _decay_of(c_groups, c_map)
    if optimizer == "muon":
        assert "oplm.backbone.loop_injector.proj.weight" in c_muon
    else:
        assert c_decay["oplm.backbone.loop_injector.proj.weight"] == (0.01, 0.0)
    assert c_decay["oplm.backbone.loop_injector.z_norm.weight"] == (0.1, 1.0)
    assert c_decay["oplm.backbone.loop_injector.e_norm.weight"] == (0.1, 1.0)

    orth_model = OplmForMaskedLM(
        OplmModelConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_hidden_layers=4,
            max_position_embeddings=64,
            num_loops=3,
            loop_strategy="stack",
            loop_start=1,
            loop_end=3,
            loop_input_injection="orthogonal",
        )
    )
    o_map = {id(p): n for n, p in orth_model.named_parameters()}
    o_groups = partition_optimizer_params(orth_model, cfg)
    assert _decay_of(o_groups, o_map)["oplm.backbone.loop_injector.inject_scale"] == (0.0, 0.0)


def test_muon_step0_and_step1_with_zero_init_loop_gate_and_step_cond() -> None:
    """Zero-init cycle gate + zero-init step conditioner train cleanly under Muon without NaNs."""
    from oplm.training.optim import build_optimizers

    torch.manual_seed(0)
    model = OplmForMaskedLM(
        OplmModelConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_hidden_layers=4,
            max_position_embeddings=64,
            num_loops=3,
            loop_strategy="stack",
            loop_start=1,
            loop_end=3,
            loop_gate="channel",
            loop_gate_init=0.0,
            loop_step_conditioning="sinusoidal",
        )
    )
    cfg = TrainConfig(
        optimizer="muon",
        muon_adjust_lr_fn="original",
        lr=1e-2,
        weight_decay=0.01,
        weight_decay_to_init=0.1,
    )
    optimizers = build_optimizers(model, cfg)
    input_ids = torch.tensor([[0, 5, 6, 7, 8, 2], [0, 9, 10, 11, 12, 2]])
    labels = input_ids.clone()
    attention_mask = torch.ones_like(input_ids)

    backbone = model.oplm.backbone
    gate0 = backbone.loop_gate_module.gates[0]
    fc1_w = backbone.loop_step_cond.fc1.weight
    fc2_w = backbone.loop_step_cond.fc2.weight

    # Step 0: gate0 == 0 blocks grad to step_cond; gate0 itself moves away from 0.
    for opt in optimizers:
        opt.zero_grad()
    loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
    loss.backward()
    assert fc1_w.grad is not None and torch.equal(fc1_w.grad, torch.zeros_like(fc1_w.grad))
    assert fc2_w.grad is not None and torch.equal(fc2_w.grad, torch.zeros_like(fc2_w.grad))
    for opt in optimizers:
        opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert gate0.abs().max().item() > 0.0

    # Step 1: gate0 != 0 unlocks grad to fc2 (fc2.weight moves away from 0).
    for opt in optimizers:
        opt.zero_grad()
    loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
    loss.backward()
    assert fc2_w.grad is not None and fc2_w.grad.abs().max().item() > 0.0
    for opt in optimizers:
        opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert fc2_w.abs().max().item() > 0.0

    # Step 2: fc2.weight != 0 unlocks grad to fc1 (fc1.weight updates from nonzero grad).
    fc1_before = fc1_w.detach().clone()
    for opt in optimizers:
        opt.zero_grad()
    loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
    loss.backward()
    assert fc1_w.grad is not None and fc1_w.grad.abs().max().item() > 0.0
    for opt in optimizers:
        opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    # Differs from pure weight-decay shrinkage.
    assert not torch.allclose(fc1_w, fc1_before * (1.0 - cfg.lr * cfg.weight_decay))


def test_fold_model_optimizer_partition_uses_module_types_and_init_targets() -> None:
    """Fold models classify norms, embeddings, -2 biases, and identity matrices by module/tag."""
    from oplm.fold.modeling_fold import OplmForFolding
    from oplm.training.optim import build_optimizers
    from tests.fold.helpers import tiny_fold_config

    model = OplmForFolding(tiny_fold_config())
    id_to_name = {id(p): n for n, p in model.named_parameters()}

    plain_cfg = TrainConfig(optimizer="adamw", lr=1e-3, weight_decay=0.01)
    plain_decay = _decay_of(partition_optimizer_params(model, plain_cfg), id_to_name)
    # 2D nn.Linear weights inside input_embedder.* get standard weight_decay, not embedding decay.
    embedder_linears = [
        n
        for n, p in model.named_parameters()
        if "input_embedder." in n and p.ndim >= 2 and n.endswith(".weight")
    ]
    assert embedder_linears
    for name in embedder_linears:
        assert plain_decay[name] == (0.01, 0.0), name
    assert plain_decay["confidence_head.dist_bin_pairwise_embed.weight"] == (0.0, 0.0)
    assert plain_decay["parcae.input_matrix_continuous"] == (0.0, 0.0)
    assert plain_decay["parcae.out_proj.weight"] == (0.0, 0.0)

    # Explicit weight_decay_to_init / embedding_weight_decay still pull each param to its true init.
    explicit_cfg = TrainConfig(
        optimizer="adamw",
        lr=0.1,
        weight_decay=0.01,
        embedding_weight_decay=0.02,
        weight_decay_to_init=0.05,
    )
    decay = _decay_of(partition_optimizer_params(model, explicit_cfg), id_to_name)
    assert decay["confidence_head.dist_bin_pairwise_embed.weight"] == (0.02, 0.0)
    for name in embedder_linears:
        assert decay[name] == (0.01, 0.0), name
    assert decay["folding_trunk.layers.0.tri_mul_out.norm_start.weight"] == (0.05, 1.0)
    assert decay["folding_trunk.layers.0.tri_mul_in.norm_mix.weight"] == (0.05, 1.0)
    assert decay["structure_head.token_transformer.layers.0.attn_gate.bias"] == (0.05, -2.0)
    assert decay["structure_head.token_transformer.layers.0.mlp_gate.bias"] == (0.05, -2.0)
    assert decay["parcae.input_matrix_continuous"] == (0.0, 0.0)
    assert decay["parcae.out_proj.weight"] == (0.0, 0.0)
    assert decay["parcae.log_delta"] == (0.0, 0.0)

    (adamw,) = build_optimizers(model, explicit_cfg)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for p in params.values():
            p.fill_(1.0)
            p.grad = torch.zeros_like(p)
    adamw.step()
    shrink = 1.0 - 0.1 * 0.05
    torch.testing.assert_close(
        params["structure_head.token_transformer.layers.0.attn_gate.bias"],
        torch.full_like(
            params["structure_head.token_transformer.layers.0.attn_gate.bias"],
            -2.0 + 3.0 * shrink,
        ),
    )
    torch.testing.assert_close(
        params["parcae.out_proj.weight"],
        torch.ones_like(params["parcae.out_proj.weight"]),
    )
    torch.testing.assert_close(
        params["parcae.input_matrix_continuous"],
        torch.ones_like(params["parcae.input_matrix_continuous"]),
    )


def test_muon_uses_overlapping_async_all_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    """Distributed Muon overlaps NS(k) with comm(k-1) while keeping <=1 comm buffer in flight."""
    import torch.distributed as dist

    from oplm.training import optim as optim_mod
    from oplm.training.optim import Muon

    events: list[str] = []
    real_ns = optim_mod._newton_schulz

    class _FakeWork:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        def wait(self) -> None:
            events.append(f"wait:{self._idx}")

    def _tracked_ns(*args: object, **kwargs: object) -> torch.Tensor:
        idx = sum(1 for e in events if e.startswith("ns:"))
        events.append(f"ns:{idx}")
        return real_ns(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    def _fake_all_gather(
        output_tensor: torch.Tensor, input_tensor: torch.Tensor, *, async_op: bool = False
    ) -> _FakeWork:
        assert async_op is True
        idx = sum(1 for e in events if e.startswith("launch:"))
        events.append(f"launch:{idx}")
        # Simulate rank 0 + rank 1 slots (world=2): copy local into slot 0, zero into slot 1.
        chunks = output_tensor.chunk(2, dim=0)
        chunks[0].copy_(input_tensor)
        chunks[1].zero_()
        return _FakeWork(idx)

    def _forbid_all_reduce(*args: object, **kwargs: object) -> None:
        raise AssertionError("Muon should use async all_gather when world * per_rank <= 2 * N")

    monkeypatch.setattr(optim_mod, "_newton_schulz", _tracked_ns)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "all_reduce", _forbid_all_reduce)
    if hasattr(dist, "all_gather_single"):
        monkeypatch.setattr(dist, "all_gather_single", _fake_all_gather)
    monkeypatch.setattr(dist, "all_gather_into_tensor", _fake_all_gather)

    params = [
        torch.nn.Parameter(torch.randn(8, 8)),
        torch.nn.Parameter(torch.randn(8, 8)),
        torch.nn.Parameter(torch.randn(8, 16)),
    ]
    for p in params:
        p.grad = torch.randn_like(p)
    opt = Muon(params, lr=0.02, weight_decay=0.01)
    opt.step()

    # Shape 1's NS overlaps shape 0's async all_gather, and shape 0's buffer is drained
    # before shape 1 allocates and launches its collective.
    assert events == ["ns:0", "launch:0", "ns:1", "wait:0", "launch:1", "wait:1"]


def test_muon_balanced_ownership_avoids_mod8_resonance(monkeypatch: pytest.MonkeyPatch) -> None:
    """8-weight-per-layer OPLM blocks balance evenly across 8 ranks instead of piling onto 1."""
    import torch.distributed as dist

    from oplm.training.optim import Muon

    gather_shapes: list[tuple[int, ...]] = []

    class _FakeWork:
        def wait(self) -> None:
            pass

    def _fake_all_gather(
        output_tensor: torch.Tensor, input_tensor: torch.Tensor, *, async_op: bool = False
    ) -> _FakeWork:
        assert async_op is True
        gather_shapes.append(tuple(output_tensor.shape))
        output_tensor.zero_()
        return _FakeWork()

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    if hasattr(dist, "all_gather_single"):
        monkeypatch.setattr(dist, "all_gather_single", _fake_all_gather)
    monkeypatch.setattr(dist, "all_gather_into_tensor", _fake_all_gather)

    # 8 layers × (5 attn (8,8) + 2 ffn up/gate (16,8) + 1 ffn down (8,16)) = 64 params.
    # Old i % 8 ownership pinned all 8 down_proj onto rank 7 (alloc 8*8=64 instead of 8*1=8).
    params: list[torch.nn.Parameter] = []
    for _ in range(8):
        for shape in [(8, 8)] * 5 + [(16, 8)] * 2 + [(8, 16)]:
            p = torch.nn.Parameter(torch.randn(shape))
            p.grad = torch.randn(shape)
            params.append(p)

    Muon(params, lr=0.02, weight_decay=0.01).step()
    assert gather_shapes == [(40, 8, 8), (16, 16, 8), (8, 8, 16)]


def test_muon_hybrid_all_gather_and_all_reduce_matches_single_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Large worlds switch sparse shapes to async all_reduce and stay bit-equal to 1-rank Muon."""
    import torch.distributed as dist

    from oplm.training.optim import Muon

    world = 8
    # Group 0 (per-head): 6 × (8, 8) -> world*1=8 <= 2*6=12 (all_gather)
    # Group 1: 5 × (8, 8) -> world*1=8 <= 2*5=10 (all_gather)
    #          3 × (16, 8) -> world*1=8 > 2*3=6 (all_reduce, exact 3-matrix buffer!)
    #          1 × (8, 16) -> world*1=8 > 2*1=2 (all_reduce, exact 1-matrix buffer!)
    gen = torch.Generator().manual_seed(17)
    base_g0 = [torch.randn((8, 8), generator=gen) for _ in range(6)]
    base_g1 = (
        [torch.randn((8, 8), generator=gen) for _ in range(5)]
        + [torch.randn((16, 8), generator=gen) for _ in range(3)]
        + [torch.randn((8, 16), generator=gen)]
    )
    grads_g0 = [[torch.randn((8, 8), generator=gen) for _ in range(6)] for _ in range(2)]
    grads_g1 = [[torch.randn(t.shape, generator=gen) for t in base_g1] for _ in range(2)]

    # Single-process reference
    ref_g0 = [torch.nn.Parameter(t.clone()) for t in base_g0]
    ref_g1 = [torch.nn.Parameter(t.clone()) for t in base_g1]
    ref_opt = Muon(
        [{"params": ref_g0, "num_heads": 2}, {"params": ref_g1}],
        lr=0.02,
        weight_decay=0.01,
    )
    for step_idx in range(2):
        for p, g in zip(ref_g0, grads_g0[step_idx], strict=True):
            p.grad = g.clone()
        for p, g in zip(ref_g1, grads_g1[step_idx], strict=True):
            p.grad = g.clone()
        ref_opt.step()

    # Simulated 8-rank world: run all ranks lockstep per step via two-pass collective replay.
    rank_g0 = [[torch.nn.Parameter(t.clone()) for t in base_g0] for _ in range(world)]
    rank_g1 = [[torch.nn.Parameter(t.clone()) for t in base_g1] for _ in range(world)]
    rank_opts = [
        Muon(
            [{"params": rank_g0[r], "num_heads": 2}, {"params": rank_g1[r]}],
            lr=0.02,
            weight_decay=0.01,
        )
        for r in range(world)
    ]

    recorded_ops: list[tuple[str, tuple[int, ...]]] = []

    class _NoOpWork:
        def wait(self) -> None:
            pass

    def _run_distributed_step(step_idx: int) -> None:
        ag_inputs: dict[int, list[torch.Tensor]] = {}
        ar_inputs: dict[int, list[torch.Tensor]] = {}
        saved_states = [
            (
                [p.detach().clone() for p in rank_g0[r]],
                [p.detach().clone() for p in rank_g1[r]],
                {
                    k: {sk: sv.clone() for sk, sv in v.items()}
                    for k, v in rank_opts[r].state.items()
                },
            )
            for r in range(world)
        ]

        # Pass 1: capture every rank's outgoing collective payload for this step.
        for r in range(world):
            call_idx = 0

            def _capture_ag(
                out: torch.Tensor,
                inp: torch.Tensor,
                *,
                async_op: bool = False,
                _r: int = r,
            ) -> _NoOpWork:
                nonlocal call_idx
                assert async_op is True
                ag_inputs.setdefault(call_idx, [torch.empty(0)] * world)[_r] = inp.clone()
                if step_idx == 0 and _r == 0:
                    recorded_ops.append(("all_gather", tuple(out.shape)))
                call_idx += 1
                out.zero_()
                return _NoOpWork()

            def _capture_ar(
                tensor: torch.Tensor,
                op: object = dist.ReduceOp.SUM,
                *,
                async_op: bool = False,
                _r: int = r,
            ) -> _NoOpWork:
                nonlocal call_idx
                assert async_op is True
                assert op == dist.ReduceOp.SUM
                ar_inputs.setdefault(call_idx, [torch.empty(0)] * world)[_r] = tensor.clone()
                if step_idx == 0 and _r == 0:
                    recorded_ops.append(("all_reduce", tuple(tensor.shape)))
                call_idx += 1
                return _NoOpWork()

            monkeypatch.setattr(dist, "is_available", lambda: True)
            monkeypatch.setattr(dist, "is_initialized", lambda: True)
            monkeypatch.setattr(dist, "get_world_size", lambda: world)
            monkeypatch.setattr(dist, "get_rank", lambda _r=r: _r)
            monkeypatch.setattr(dist, "all_reduce", _capture_ar)
            if hasattr(dist, "all_gather_single"):
                monkeypatch.setattr(dist, "all_gather_single", _capture_ag)
            monkeypatch.setattr(dist, "all_gather_into_tensor", _capture_ag)

            for p, g in zip(rank_g0[r], grads_g0[step_idx], strict=True):
                p.grad = g.clone()
            for p, g in zip(rank_g1[r], grads_g1[step_idx], strict=True):
                p.grad = g.clone()
            rank_opts[r].step()

        # Pass 2: restore pre-step state and replay exact gathered/reduced outputs.
        for r in range(world):
            s_g0, s_g1, s_state = saved_states[r]
            for p, t in zip(rank_g0[r], s_g0, strict=True):
                p.data.copy_(t)
            for p, t in zip(rank_g1[r], s_g1, strict=True):
                p.data.copy_(t)
            rank_opts[r].state.clear()
            for k, v in s_state.items():
                rank_opts[r].state[k] = v

            call_idx = 0

            def _replay_ag(
                out: torch.Tensor,
                inp: torch.Tensor,
                *,
                async_op: bool = False,
            ) -> _NoOpWork:
                nonlocal call_idx
                out.copy_(torch.cat(ag_inputs[call_idx], dim=0))
                call_idx += 1
                return _NoOpWork()

            def _replay_ar(
                tensor: torch.Tensor,
                op: object = dist.ReduceOp.SUM,
                *,
                async_op: bool = False,
            ) -> _NoOpWork:
                nonlocal call_idx
                tensor.copy_(torch.stack(ar_inputs[call_idx], dim=0).sum(dim=0))
                call_idx += 1
                return _NoOpWork()

            monkeypatch.setattr(dist, "get_rank", lambda _r=r: _r)
            monkeypatch.setattr(dist, "all_reduce", _replay_ar)
            if hasattr(dist, "all_gather_single"):
                monkeypatch.setattr(dist, "all_gather_single", _replay_ag)
            monkeypatch.setattr(dist, "all_gather_into_tensor", _replay_ag)

            for p, g in zip(rank_g0[r], grads_g0[step_idx], strict=True):
                p.grad = g.clone()
            for p, g in zip(rank_g1[r], grads_g1[step_idx], strict=True):
                p.grad = g.clone()
            rank_opts[r].step()

    for step_idx in range(2):
        _run_distributed_step(step_idx)

    assert recorded_ops == [
        ("all_gather", (8, 8, 8)),
        ("all_gather", (8, 8, 8)),
        ("all_reduce", (3, 16, 8)),
        ("all_reduce", (1, 8, 16)),
    ]
    for r in range(world):
        for got, exp in zip(rank_g0[r] + rank_g1[r], ref_g0 + ref_g1, strict=True):
            assert torch.equal(got, exp)


def test_adamw_fused_enabled_only_when_all_params_on_cuda() -> None:
    """``_should_use_fused_adamw`` returns False on CPU and True only for CUDA fp params."""
    from oplm.training.optim import _should_use_fused_adamw, build_optimizers

    model = _model()
    groups = partition_optimizer_params(model, TrainConfig(optimizer="adamw"))
    assert _should_use_fused_adamw(groups.adamw_groups) is False

    (opt,) = build_optimizers(model, TrainConfig(optimizer="adamw"))
    assert opt.defaults["fused"] is False

    if torch.cuda.is_available():
        cuda_model = _model().cuda()
        cuda_groups = partition_optimizer_params(cuda_model, TrainConfig(optimizer="adamw"))
        assert _should_use_fused_adamw(cuda_groups.adamw_groups) is True
        (cuda_opt,) = build_optimizers(cuda_model, TrainConfig(optimizer="adamw"))
        assert cuda_opt.defaults["fused"] is True


def test_fold_headwise_muon_partition_and_step() -> None:
    """Fold head-wise Muon splits Q/K by module heads and keeps gates/AdaLN/heads on AdamW."""
    import sys
    from pathlib import Path

    from oplm.fold.modeling_fold import OplmForFolding
    from oplm.training import optim as optim_mod
    from oplm.training.optim import Muon, build_optimizers
    from tests.fold.helpers import tiny_fold_config

    assert not any(
        line.strip().startswith(("import oplm.fold", "from oplm.fold"))
        for line in Path(optim_mod.__file__).read_text(encoding="utf-8").splitlines()
    )
    assert "oplm.fold" not in optim_mod.__dict__ and optim_mod.__name__ in sys.modules

    cfg_m = tiny_fold_config(
        trunk_block_type="pairformer",
        edr_enabled=True,
        lm_mix_type="input_gated",
        diffusion_atom_width=64,
        diffusion_atom_heads=4,
        input_atom_width=32,
        input_atom_heads=2,
        tri_attn_heads=4,
        single_width=64,
        single_heads=8,
    )
    model = OplmForFolding(cfg_m)
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    tcfg = TrainConfig(
        optimizer="muon",
        muon_per_head=True,
        muon_adjust_lr_fn="match_rms_adamw",
        lr=1e-3,
        weight_decay=1e-8,
    )
    groups = partition_optimizer_params(model, tcfg)
    muon_names = {id_to_name[id(p)]: g.num_heads for g in groups.muon_groups for p in g.params}
    adam_names = {id_to_name[id(p)] for g in groups.adamw_groups for p in g.params}

    # Per-head Q/K use enclosing module's head count; V stays whole (num_heads=1) on fold.
    assert muon_names["structure_head.token_transformer.layers.0.self_attn.q_proj.weight"] == 4
    assert muon_names["structure_head.token_transformer.layers.0.self_attn.k_proj.weight"] == 4
    assert muon_names["structure_head.token_transformer.layers.0.self_attn.v_proj.weight"] == 1
    assert muon_names["input_embedder.atom_encoder.layers.0.self_attn.q_proj.weight"] == 2
    assert muon_names["structure_head.atom_encoder.layers.0.self_attn.q_proj.weight"] == 4
    assert muon_names["structure_head.atom_decoder.layers.0.self_attn.q_proj.weight"] == 4
    assert muon_names["folding_trunk.layers.0.tri_attn_start.q_proj.weight"] == 4
    assert muon_names["folding_trunk.layers.0.single_attn.q_proj.weight"] == 8
    assert muon_names["folding_trunk.layers.0.tri_mul_out.proj_in_signal.weight"] == 1
    assert muon_names["folding_trunk.layers.0.tri_mul_out.proj_emit.weight"] == 1

    # Sigmoid gates, AdaLN, recurrence identity, LM layer_gate router, and output heads stay AdamW.
    for name in (
        "folding_trunk.layers.0.tri_mul_out.proj_in_gate.weight",
        "folding_trunk.layers.0.tri_mul_out.proj_gate.weight",
        "folding_trunk.layers.0.tri_attn_start.gate_proj.weight",
        "folding_trunk.layers.0.single_attn.gate_proj.weight",
        "structure_head.token_transformer.layers.0.input_layernorm.gate_proj.weight",
        "structure_head.token_transformer.layers.0.input_layernorm.shift_proj.weight",
        "structure_head.token_transformer.layers.0.self_attn.gate_proj.weight",
        "structure_head.token_transformer.layers.0.attn_gate.weight",
        "structure_head.token_transformer.layers.0.mlp_gate.weight",
        "input_embedder.atom_encoder.layers.0.adaln_linear.weight",
        "input_embedder.atom_encoder.layers.0.self_attn.gate_proj.weight",
        "parcae.input_matrix_continuous",
        "parcae.out_proj.weight",
        "distogram_head.weight",
        "structure_head.atom_decoder.output_linear.weight",
        "confidence_head.pae_head.weight",
        "confidence_head.pde_head.weight",
        "confidence_head.plddt_weight",
        "confidence_head.resolved_weight",
        "language_model.layer_gate.weight",
    ):
        assert name in adam_names and name not in muon_names, name

    # Verify a real Muon + auxiliary AdamW step runs cleanly with finite updates.
    muon_opt, adamw_opt = build_optimizers(model, tcfg)
    assert type(muon_opt) is Muon
    gen = torch.Generator().manual_seed(42)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.01
    muon_opt.step()
    adamw_opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_fold_headwise_muon_validates_head_divisibility() -> None:
    """Fold per-head Muon raises ValueError if enclosing .heads does not divide Q rows."""
    from types import SimpleNamespace

    class _BadAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.heads = 3
            self.q_proj = torch.nn.Linear(8, 8, bias=False)

    class _FakeFold(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(mup_enable=False)
            self.attn = _BadAttn()

    with pytest.raises(ValueError, match="heads=3"):
        partition_optimizer_params(_FakeFold(), TrainConfig(optimizer="muon", muon_per_head=True))


def test_fold_moe_muon_partition_routes_experts_to_muon_and_routers_to_adamw() -> None:
    """Fold MoE expert weights land on Muon while routers stay on AdamW with full coverage."""
    from oplm.fold.modeling_fold import OplmForFolding
    from oplm.fold.moe import GeometricMoE
    from tests.fold.helpers import tiny_fold_config

    model = OplmForFolding(
        tiny_fold_config(
            trunk_block_type="pairformer",
            pair_ffn_type="moe",
            single_ffn_type="moe",
            diffusion_ffn_type="moe",
            moe_num_shared=1,
            moe_num_routed=4,
            moe_top_k=2,
        )
    )
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    groups = partition_optimizer_params(model, TrainConfig(optimizer="muon"))
    muon_ids = {id(p) for p in _muon_params(groups)}
    adamw_ids = {id(p) for g in groups.adamw_groups for p in g.params}
    all_grouped = [
        *_muon_params(groups),
        *groups.adamw_decay_params,
        *groups.adamw_no_decay_params,
    ]
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert len(all_grouped) == len(set(id(p) for p in all_grouped))
    assert {id(p) for p in all_grouped} == trainable_ids

    moes = [(n, m) for n, m in model.named_modules() if isinstance(m, GeometricMoE)]
    assert len(moes) == 3
    for name, moe in moes:
        assert id(moe.router.weight) in adamw_ids, name
        assert id(moe.router.weight) not in muon_ids, name
        for expert in (*moe.shared_experts, *moe.experts):
            for proj in (expert.gate_up_proj.weight, expert.down_proj.weight):
                assert id(proj) in muon_ids, f"{id_to_name[id(proj)]} missing from Muon"
