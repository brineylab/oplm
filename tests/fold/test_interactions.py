"""Trunk SITE/CONTACT interaction constraints, sampling, embedding, losses, and stage-2 load."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch

from oplm.config import FoldRunConfig
from oplm.fold.atoms import InputsEmbedder
from oplm.fold.configuration_fold import FoldConfig
from oplm.fold.data.collate import collate_examples
from oplm.fold.data.featurize import FoldExample, FoldFeatures, FoldTargets
from oplm.fold.data.vocab import MolType
from oplm.fold.interactions import (
    InteractionConstraintEmbedder,
    InteractionConstraints,
    empty_interaction_constraints,
    interaction_constraint_rows,
    interaction_contact_loss,
    interaction_site_loss,
    sample_interaction_constraints,
)
from oplm.fold.losses import LossWeights
from oplm.fold.modeling_fold import OplmForFolding, TrainSettings
from oplm.fold.training import build_fold_config, load_initial_head
from tests.fold.helpers import TINY_FOLD_MODEL, tiny_fold_config, tiny_lm

if TYPE_CHECKING:
    from pathlib import Path


def _synthetic_complex_features(
    *,
    asym_id: list[int],
    residue_index: list[int],
    mol_type: list[int],
    atom_to_token: list[int],
    atom_coords: list[list[float]],
    ref_element: list[int] | None = None,
    resolved: list[bool] | None = None,
    token_mask: list[bool] | None = None,
    atom_mask: list[bool] | None = None,
) -> tuple[FoldFeatures, FoldTargets]:
    L = len(asym_id)
    A = len(atom_to_token)
    elems = [6] * A if ref_element is None else ref_element
    res = [True] * A if resolved is None else resolved
    t_mask = [True] * L if token_mask is None else token_mask
    a_mask = [True] * A if atom_mask is None else atom_mask
    tok_first = [atom_to_token.index(t) for t in range(L)]
    entity_map: dict[int, int] = {}
    entity_id = [entity_map.setdefault(a, len(entity_map)) for a in asym_id]
    f = FoldFeatures(
        token_index=torch.arange(L, dtype=torch.long).unsqueeze(0),
        residue_index=torch.tensor([residue_index], dtype=torch.long),
        asym_id=torch.tensor([asym_id], dtype=torch.long),
        entity_id=torch.tensor([entity_id], dtype=torch.long),
        sym_id=torch.zeros((1, L), dtype=torch.long),
        res_type=torch.zeros((1, L), dtype=torch.long),
        mol_type=torch.tensor([mol_type], dtype=torch.long),
        token_mask=torch.tensor([t_mask], dtype=torch.bool),
        center_atom_idx=torch.tensor([tok_first], dtype=torch.long),
        distogram_atom_idx=torch.tensor([tok_first], dtype=torch.long),
        ref_pos=torch.zeros((1, A, 3), dtype=torch.float32),
        ref_element=torch.tensor([elems], dtype=torch.long),
        ref_charge=torch.zeros((1, A), dtype=torch.float32),
        ref_atom_name_chars=torch.zeros((1, A, 4), dtype=torch.long),
        ref_space_uid=torch.tensor([atom_to_token], dtype=torch.long),
        atom_mask=torch.tensor([a_mask], dtype=torch.bool),
        atom_to_token=torch.tensor([atom_to_token], dtype=torch.long),
        lm_input_ids=torch.zeros((0, 0), dtype=torch.long),
        lm_attention_mask=torch.zeros((0, 0), dtype=torch.long),
        lm_rows=torch.zeros((1, L), dtype=torch.long),
        lm_positions=torch.zeros((1, L), dtype=torch.long),
        token_bonds_src=torch.zeros((1, 0), dtype=torch.long),
        token_bonds_dst=torch.zeros((1, 0), dtype=torch.long),
        token_bonds_mask=torch.zeros((1, 0), dtype=torch.bool),
        chain_ids=[f"C{i}" for i in range(len(set(asym_id)))],
    )
    t = FoldTargets(
        coords=torch.tensor([atom_coords], dtype=torch.float32),
        resolved=torch.tensor([res], dtype=torch.bool),
        plddt=torch.ones((1, A), dtype=torch.float32),
        frame_atom_idx=torch.tensor([[[i, i, i] for i in tok_first]], dtype=torch.long),
        frame_valid=torch.zeros((1, L), dtype=torch.bool),
        atom_bonds_src=torch.zeros((1, 0), dtype=torch.long),
        atom_bonds_dst=torch.zeros((1, 0), dtype=torch.long),
        atom_bonds_mask=torch.zeros((1, 0), dtype=torch.bool),
        is_distillation=torch.zeros((1,), dtype=torch.bool),
    )
    return f, t


def test_interaction_constraint_rows_chunk_parity_and_duplicate_clamping() -> None:
    # B=2, L=8 with right-padded tokens on example 0 (indices 6, 7 have asym_id=0).
    asym_id = torch.tensor(
        [
            [0, 0, 1, 1, 2, 2, 0, 0],
            [0, 1, 1, 2, 2, 2, 2, 0],
        ],
        dtype=torch.long,
    )
    token_mask = torch.tensor(
        [
            [True, True, True, True, True, True, False, False],
            [True, True, True, True, True, True, True, False],
        ],
        dtype=torch.bool,
    )
    # Include duplicate SITE and duplicate/reversed CONTACT entries plus an inactive masked entry.
    constraints = InteractionConstraints(
        site_src_tokens=torch.tensor([[0, 0, 4], [1, 3, 0]], dtype=torch.long),
        site_partner_asym=torch.tensor([[1, 1, 0], [2, 0, 2]], dtype=torch.long),
        site_mask=torch.tensor([[True, True, True], [True, False, True]], dtype=torch.bool),
        site_group_id=torch.tensor([[0, 0, 1], [0, 1, 2]], dtype=torch.long),
        contact_tok_a=torch.tensor([[1, 3, 5], [0, 4, 2]], dtype=torch.long),
        contact_tok_b=torch.tensor([[3, 1, 0], [4, 0, 5]], dtype=torch.long),
        contact_mask=torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool),
    )

    full = interaction_constraint_rows(constraints, asym_id, 8, slice(None), token_mask=token_mask)
    assert full.shape == (2, 8, 8, 3)
    assert full.dtype == torch.float32
    assert set(full.unique().tolist()) <= {0.0, 1.0}

    # Chunked slices must match full tensor bitwise.
    chunks = [
        interaction_constraint_rows(
            constraints, asym_id, 8, slice(start, min(start + 3, 8)), token_mask=token_mask
        )
        for start in range(0, 8, 3)
    ]
    torch.testing.assert_close(torch.cat(chunks, dim=1), full, atol=0.0, rtol=0.0)

    # Example 0, site (0 -> partner asym 1: tokens 2, 3), forward ch0 & transpose ch1.
    assert full[0, 0, 2, 0] == 1.0 and full[0, 0, 3, 0] == 1.0
    assert full[0, 0, 0, 0] == 0.0 and full[0, 0, 4, 0] == 0.0
    assert full[0, 2, 0, 1] == 1.0 and full[0, 3, 0, 1] == 1.0
    # Example 0, site (4 -> partner asym 0: real tokens 0, 1; padded 6, 7 stay 0!).
    assert full[0, 4, 0, 0] == 1.0 and full[0, 4, 1, 0] == 1.0
    assert full[0, 4, 6, 0] == 0.0 and full[0, 4, 7, 0] == 0.0
    assert full[0, 6, 4, 1] == 0.0 and full[0, 7, 4, 1] == 0.0
    # Example 0, contact (1, 3) symmetric and clamped to 1.0 despite duplicate reversed entry.
    assert full[0, 1, 3, 2] == 1.0 and full[0, 3, 1, 2] == 1.0
    assert full[0, 5, 0, 2] == 0.0  # masked out
    # Example 1, masked-out site (3 -> asym 0) must stay 0.
    assert full[1, 3, 0, 0] == 0.0 and full[1, 0, 3, 1] == 0.0

    # None constraints returns all zeros.
    zeros = interaction_constraint_rows(None, asym_id, 8, slice(1, 5), token_mask=token_mask)
    assert zeros.shape == (2, 4, 8, 3) and torch.equal(zeros, torch.zeros_like(zeros))


def test_zero_init_embedder_matches_disabled_bitwise() -> None:
    f, _ = _synthetic_complex_features(
        asym_id=[0, 0, 1, 1],
        residue_index=[0, 1, 0, 1],
        mol_type=[int(MolType.PROTEIN)] * 4,
        atom_to_token=[0, 1, 2, 3],
        atom_coords=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
    )
    constraints = InteractionConstraints(
        site_src_tokens=torch.tensor([[0]], dtype=torch.long),
        site_partner_asym=torch.tensor([[1]], dtype=torch.long),
        site_mask=torch.tensor([[True]], dtype=torch.bool),
        site_group_id=torch.tensor([[0]], dtype=torch.long),
        contact_tok_a=torch.tensor([[1]], dtype=torch.long),
        contact_tok_b=torch.tensor([[2]], dtype=torch.long),
        contact_mask=torch.tensor([[True]], dtype=torch.bool),
    )
    f_con = replace(f, interactions=constraints)

    torch.manual_seed(42)
    emb_off = InputsEmbedder(tiny_fold_config(interaction_constraints_enabled=False)).eval()
    torch.manual_seed(42)
    emb_on = InputsEmbedder(tiny_fold_config(interaction_constraints_enabled=True)).eval()
    assert emb_off.interaction_embedder is None
    assert isinstance(emb_on.interaction_embedder, InteractionConstraintEmbedder)
    assert torch.equal(
        emb_on.interaction_embedder.site_proj.weight,
        torch.zeros_like(emb_on.interaction_embedder.site_proj.weight),
    )
    assert torch.equal(
        emb_on.interaction_embedder.contact_proj.weight,
        torch.zeros_like(emb_on.interaction_embedder.contact_proj.weight),
    )
    assert getattr(emb_on.interaction_embedder.site_proj, "_init_zero", False) is True
    assert getattr(emb_on.interaction_embedder.contact_proj, "_init_zero", False) is True

    # Copy shared parameters explicitly (extra module consumes no RNG at zeros, still be exact).
    emb_on.load_state_dict(emb_off.state_dict(), strict=False)
    with torch.no_grad():
        out_off = emb_off(f)
        out_on = emb_on(f_con)
    assert out_off.z_init is not None and out_on.z_init is not None
    assert torch.equal(out_off.s_inputs, out_on.s_inputs)
    assert torch.equal(out_off.z_init, out_on.z_init)


def test_sample_interaction_constraints_all_modes_grouping_and_monomer() -> None:
    # Chain 0 (protein): res 0 (token 0, far at x=-20), res 1 (modified residue with 2 atom tokens:
    # token 1 at x=10 (far!), token 2 at x=1.0 (contacts chain 1!)).
    # Chain 1 (protein): res 0 (token 3 at x=4.5, d=3.5 from tok 2).
    # Chain 2 (ligand): 2 heavy-atom tokens: token 4 at x=5.0, y=3.0 (d=3.04 from tok 3),
    # token 5 at x=5.0, y=20.0 (far). Plus an H atom on token 0 near chain 1 (must be ignored).
    f, t = _synthetic_complex_features(
        asym_id=[0, 0, 0, 1, 2, 2],
        residue_index=[0, 1, 1, 0, 0, 0],
        mol_type=[
            int(MolType.PROTEIN),
            int(MolType.PROTEIN),
            int(MolType.PROTEIN),
            int(MolType.PROTEIN),
            int(MolType.LIGAND),
            int(MolType.LIGAND),
        ],
        atom_to_token=[0, 0, 1, 2, 3, 4, 5],
        atom_coords=[
            [-20.0, 0.0, 0.0],  # tok 0 heavy (far)
            [4.0, 0.0, 0.0],  # tok 0 H atom (close to chain 1, must be ignored!)
            [10.0, 0.0, 0.0],  # tok 1 (modified res 1, far atom)
            [1.0, 0.0, 0.0],  # tok 2 (modified res 1, contacting atom -> d=3.5 to tok 3)
            [4.5, 0.0, 0.0],  # tok 3 (chain 1)
            [5.0, 3.0, 0.0],  # tok 4 (ligand contacting atom -> d=sqrt(0.25+9)=3.04 to tok 3)
            [5.0, 20.0, 0.0],  # tok 5 (ligand far atom)
        ],
        ref_element=[6, 1, 6, 8, 6, 6, 8],
    )
    resolved = t.resolved & f.atom_mask

    # Mode "none" -> empty (B, 0).
    c_none = sample_interaction_constraints(
        t.coords,
        resolved,
        f.asym_id,
        f.residue_index,
        f.mol_type,
        f.atom_to_token,
        f.token_mask,
        ref_element=f.ref_element,
        none_prob=1.0,
        single_site_prob=0.0,
        random_site_prob=0.0,
        contact_prob=0.0,
    )
    assert c_none.site_src_tokens.shape == (1, 0)
    assert c_none.contact_tok_a.shape == (1, 0)

    # Mode "random_site": verify modified residue 1 groups tokens {1, 2} under one group_id,
    # ligand emits only contacting heavy atom token 4 (never far token 5), token 0 never appears
    # (its only close atom is hydrogen), and every obligation truly has GT heavy-atom d <= 4.5 Å.
    c_rand = sample_interaction_constraints(
        t.coords,
        resolved,
        f.asym_id,
        f.residue_index,
        f.mol_type,
        f.atom_to_token,
        f.token_mask,
        ref_element=f.ref_element,
        none_prob=0.0,
        single_site_prob=0.0,
        random_site_prob=1.0,
        contact_prob=0.0,
        generator=torch.Generator().manual_seed(0),
    )
    assert c_rand.site_mask.any()
    assert c_rand.contact_tok_a.shape == (1, 0)
    site_loss = interaction_site_loss(
        t.coords,
        resolved,
        f.atom_to_token,
        f.asym_id,
        c_rand,
        ref_element=f.ref_element,
    )
    assert float(site_loss[0]) == 0.0
    emitted_tokens = set(c_rand.site_src_tokens[0, c_rand.site_mask[0]].tolist())
    assert 0 not in emitted_tokens and 5 not in emitted_tokens
    # Check grouping across many seeds so we definitely observe modified residue 1 selected.
    saw_mod_res_group = False
    for seed in range(20):
        cs = sample_interaction_constraints(
            t.coords,
            resolved,
            f.asym_id,
            f.residue_index,
            f.mol_type,
            f.atom_to_token,
            f.token_mask,
            ref_element=f.ref_element,
            none_prob=0.0,
            single_site_prob=0.0,
            random_site_prob=1.0,
            contact_prob=0.0,
            generator=torch.Generator().manual_seed(seed),
        )
        by_group: dict[int, set[int]] = {}
        for k in range(cs.site_mask.shape[1]):
            if cs.site_mask[0, k]:
                g = int(cs.site_group_id[0, k])
                by_group.setdefault(g, set()).add(int(cs.site_src_tokens[0, k]))
        if {1, 2} in by_group.values():
            saw_mod_res_group = True
    assert saw_mod_res_group

    # Mode "single_site": all obligations share one (src_asym, partner_asym) chain pair.
    c_single = sample_interaction_constraints(
        t.coords,
        resolved,
        f.asym_id,
        f.residue_index,
        f.mol_type,
        f.atom_to_token,
        f.token_mask,
        ref_element=f.ref_element,
        none_prob=0.0,
        single_site_prob=1.0,
        random_site_prob=0.0,
        contact_prob=0.0,
        generator=torch.Generator().manual_seed(1),
    )
    assert c_single.site_mask.any()
    pairs = {
        (int(f.asym_id[0, c_single.site_src_tokens[0, k]]), int(c_single.site_partner_asym[0, k]))
        for k in range(c_single.site_mask.shape[1])
        if c_single.site_mask[0, k]
    }
    assert len(pairs) == 1
    assert (
        float(
            interaction_site_loss(
                t.coords,
                resolved,
                f.atom_to_token,
                f.asym_id,
                c_single,
                ref_element=f.ref_element,
            )[0]
        )
        == 0.0
    )

    # Mode "contact": only true heavy-atom inter-chain pairs {(2, 3), (3, 4)}.
    c_contact = sample_interaction_constraints(
        t.coords,
        resolved,
        f.asym_id,
        f.residue_index,
        f.mol_type,
        f.atom_to_token,
        f.token_mask,
        ref_element=f.ref_element,
        none_prob=0.0,
        single_site_prob=0.0,
        random_site_prob=0.0,
        contact_prob=1.0,
        generator=torch.Generator().manual_seed(2),
    )
    assert c_contact.contact_mask.any()
    assert c_contact.site_src_tokens.shape == (1, 0)
    sampled_pairs = {
        (
            min(int(c_contact.contact_tok_a[0, k]), int(c_contact.contact_tok_b[0, k])),
            max(int(c_contact.contact_tok_a[0, k]), int(c_contact.contact_tok_b[0, k])),
        )
        for k in range(c_contact.contact_mask.shape[1])
        if c_contact.contact_mask[0, k]
    }
    assert sampled_pairs <= {(2, 3), (3, 4)}
    assert (
        float(
            interaction_contact_loss(
                t.coords, resolved, f.atom_to_token, c_contact, ref_element=f.ref_element
            )[0]
        )
        == 0.0
    )

    # Monomer yields empty constraints even when single_site_prob=1.0.
    fm, tm = _synthetic_complex_features(
        asym_id=[0, 0, 0],
        residue_index=[0, 1, 2],
        mol_type=[int(MolType.PROTEIN)] * 3,
        atom_to_token=[0, 1, 2],
        atom_coords=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
    )
    cm = sample_interaction_constraints(
        tm.coords,
        tm.resolved & fm.atom_mask,
        fm.asym_id,
        fm.residue_index,
        fm.mol_type,
        fm.atom_to_token,
        fm.token_mask,
        none_prob=0.0,
        single_site_prob=1.0,
        random_site_prob=0.0,
        contact_prob=0.0,
    )
    assert cm.site_src_tokens.shape == (1, 0) and cm.contact_tok_a.shape == (1, 0)


def test_interaction_losses_exact_values_group_min_and_broadcast() -> None:
    # 3 tokens: tokens 0 & 1 are chain 0 (one multi-token obligation group 0),
    # token 2 is chain 1.
    atom_to_token = torch.tensor([[0, 1, 2]], dtype=torch.long)
    asym_id = torch.tensor([[0, 0, 1]], dtype=torch.long)
    atom_mask = torch.tensor([[True, True, True]], dtype=torch.bool)
    constraints = InteractionConstraints(
        site_src_tokens=torch.tensor([[0, 1]], dtype=torch.long),
        site_partner_asym=torch.tensor([[1, 1]], dtype=torch.long),
        site_mask=torch.tensor([[True, True]], dtype=torch.bool),
        site_group_id=torch.tensor([[0, 0]], dtype=torch.long),
        contact_tok_a=torch.tensor([[0]], dtype=torch.long),
        contact_tok_b=torch.tensor([[2]], dtype=torch.long),
        contact_mask=torch.tensor([[True]], dtype=torch.bool),
    )
    # Sample 0: tok 0 at 0, tok 1 at 20, tok 2 at 9 -> site min=9.0 -> 1.0; contact=9.0 -> 4.5
    # Sample 1: tok 0 at 20, tok 1 at 5.5, tok 2 at 9 -> site min=3.5 -> 0.0; contact=11.0 -> 6.5
    pred = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [9.0, 0.0, 0.0]],
            [[20.0, 0.0, 0.0], [5.5, 0.0, 0.0], [9.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    # Broadcast B=1 constraints/masks to N=B*S=2.
    site = interaction_site_loss(pred, atom_mask, atom_to_token, asym_id, constraints, cutoff=4.5)
    contact = interaction_contact_loss(pred, atom_mask, atom_to_token, constraints, cutoff=4.5)
    torch.testing.assert_close(site, torch.tensor([1.0, 0.0]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(contact, torch.tensor([4.5, 6.5]), atol=1e-5, rtol=1e-5)
    (site.sum() + contact.sum()).backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()

    # Empty constraints keep grad connected via zero-hook.
    pred2 = pred.detach().clone().requires_grad_(True)
    empty = empty_interaction_constraints(1)
    s0 = interaction_site_loss(pred2, atom_mask, atom_to_token, asym_id, empty)
    c0 = interaction_contact_loss(pred2, atom_mask, atom_to_token, empty)
    assert torch.equal(s0, torch.zeros(2)) and torch.equal(c0, torch.zeros(2))
    (s0.sum() + c0.sum()).backward()
    assert pred2.grad is not None and torch.isfinite(pred2.grad).all()


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_none_mode_forward_backward_gives_finite_grads_on_interaction_weights(
    grad_ckpt: bool,
) -> None:
    """Review Focus #4: DDP find_unused_parameters=False safe on mode='none' batches."""
    f, t = _synthetic_complex_features(
        asym_id=[0, 0, 1, 1],
        residue_index=[0, 1, 0, 1],
        mol_type=[int(MolType.PROTEIN)] * 4,
        atom_to_token=[0, 1, 2, 3],
        atom_coords=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.5, 0.0, 0.0], [6.0, 0.0, 0.0]],
    )
    torch.manual_seed(0)
    cfg = tiny_fold_config(
        use_lm=False,
        confidence_enabled=False,
        interaction_constraints_enabled=True,
    )
    model = OplmForFolding(cfg).train()
    if grad_ckpt:
        model.gradient_checkpointing_enable()
    settings = TrainSettings(
        diffusion_samples=2,
        confidence_rollout_steps=1,
        weights=LossWeights(interaction_site=1.0, interaction_contact=1.0, confidence=0.0),
        interaction_none_prob=1.0,
        interaction_single_site_prob=0.0,
        interaction_random_site_prob=0.0,
        interaction_contact_prob=0.0,
    )
    out = model(f, targets=t, train=settings, num_loops=1)
    assert out.metrics["interaction_site"] == 0.0
    assert out.metrics["interaction_contact"] == 0.0
    out.loss.backward()

    site_w = model.input_embedder.interaction_embedder.site_proj.weight
    contact_w = model.input_embedder.interaction_embedder.contact_proj.weight
    assert site_w.grad is not None and torch.isfinite(site_w.grad).all()
    assert contact_w.grad is not None and torch.isfinite(contact_w.grad).all()
    assert torch.equal(site_w.grad, torch.zeros_like(site_w.grad))
    assert torch.equal(contact_w.grad, torch.zeros_like(contact_w.grad))


def test_load_initial_head_additive_interactions(tmp_path: Path) -> None:
    base_cfg = build_fold_config(
        FoldRunConfig(model={**TINY_FOLD_MODEL, "interaction_constraints_enabled": False}),
        lm=tiny_lm(),
    )
    enabled_cfg = build_fold_config(
        FoldRunConfig(model={**TINY_FOLD_MODEL, "interaction_constraints_enabled": True}),
        lm=tiny_lm(),
    )
    src = OplmForFolding(base_cfg)
    src_dir = tmp_path / "base"
    src.save_pretrained(src_dir)

    loaded = load_initial_head(src_dir, enabled_cfg)
    assert loaded.config.interaction_constraints_enabled is True
    assert loaded.input_embedder.interaction_embedder is not None
    assert torch.equal(
        loaded.input_embedder.interaction_embedder.site_proj.weight,
        torch.zeros_like(loaded.input_embedder.interaction_embedder.site_proj.weight),
    )
    assert torch.equal(
        loaded.input_embedder.interaction_embedder.contact_proj.weight,
        torch.zeros_like(loaded.input_embedder.interaction_embedder.contact_proj.weight),
    )
    for k, v in src.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), k

    en_dir = tmp_path / "enabled"
    loaded.save_pretrained(en_dir)
    with pytest.raises(ValueError, match="interaction_constraints_enabled"):
        load_initial_head(en_dir, base_cfg)


def test_collate_examples_mixed_constrained_and_unconstrained() -> None:
    f1, t1 = _synthetic_complex_features(
        asym_id=[0, 1],
        residue_index=[0, 0],
        mol_type=[int(MolType.PROTEIN), int(MolType.LIGAND)],
        atom_to_token=[0, 1],
        atom_coords=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
    )
    f2, t2 = _synthetic_complex_features(
        asym_id=[0, 1],
        residue_index=[0, 0],
        mol_type=[int(MolType.PROTEIN), int(MolType.LIGAND)],
        atom_to_token=[0, 1],
        atom_coords=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
    )
    c1 = InteractionConstraints(
        site_src_tokens=torch.tensor([[0, 1]], dtype=torch.long),
        site_partner_asym=torch.tensor([[1, 0]], dtype=torch.long),
        site_mask=torch.tensor([[True, True]], dtype=torch.bool),
        site_group_id=torch.tensor([[0, 1]], dtype=torch.long),
        contact_tok_a=torch.tensor([[0]], dtype=torch.long),
        contact_tok_b=torch.tensor([[1]], dtype=torch.long),
        contact_mask=torch.tensor([[True]], dtype=torch.bool),
    )
    f1 = replace(f1, interactions=c1)
    ex1 = FoldExample(id="ex1", features=f1, targets=t1)
    ex2 = FoldExample(id="ex2", features=f2, targets=t2)

    batch = collate_examples([ex1, ex2], crop_size=4, atom_bucket_multiple=32)
    ic = batch.features.interactions
    assert ic is not None
    assert ic.site_src_tokens.shape == (2, 2)
    assert ic.site_mask[0].tolist() == [True, True]
    assert ic.site_mask[1].tolist() == [False, False]
    assert ic.contact_tok_a.shape == (2, 1)
    assert ic.contact_mask[0].tolist() == [True]
    assert ic.contact_mask[1].tolist() == [False]

    # All unconstrained -> interactions stays None.
    batch_none = collate_examples([ex2, ex2], crop_size=4, atom_bucket_multiple=32)
    assert batch_none.features.interactions is None
    assert FoldConfig().interaction_constraints_enabled is False


def test_distillation_plddt_mask_eval_skip_and_unpermuted_loss_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import oplm.fold.modeling_fold as mf

    f, t = _synthetic_complex_features(
        asym_id=[0, 0, 1, 1],
        residue_index=[0, 1, 0, 1],
        mol_type=[int(MolType.PROTEIN)] * 4,
        atom_to_token=[0, 1, 2, 3],
        atom_coords=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.5, 0.0, 0.0], [6.0, 0.0, 0.0]],
    )
    t_dist = replace(
        t,
        is_distillation=torch.tensor([True], dtype=torch.bool),
        plddt=torch.tensor([[0.9, 0.5, 0.9, 0.5]], dtype=torch.float32),
    )
    expected_mask = torch.tensor([[True, False, True, False]], dtype=torch.bool)

    seen_sample_masks: list[torch.Tensor] = []
    orig_sample = mf.sample_interaction_constraints

    def spy_sample(coords, resolved, *args, **kwargs):
        seen_sample_masks.append(resolved.clone())
        return orig_sample(coords, resolved, *args, **kwargs)

    seen_site_masks: list[torch.Tensor] = []
    seen_contact_masks: list[torch.Tensor] = []
    orig_site = mf.interaction_site_loss
    orig_contact = mf.interaction_contact_loss

    def spy_site(pred, atom_mask, *args, **kwargs):
        seen_site_masks.append(atom_mask.clone())
        return orig_site(pred, atom_mask, *args, **kwargs)

    def spy_contact(pred, atom_mask, *args, **kwargs):
        seen_contact_masks.append(atom_mask.clone())
        return orig_contact(pred, atom_mask, *args, **kwargs)

    # Simulate homomer permutation returning a different resolved mask than coord_mask.
    fake_perm_res = torch.tensor([[False, True, False, True], [False, True, False, True]])
    align_calls = 0

    def spy_align(pred, coords, resolved, plddt, homomer_refs, **kwargs):
        nonlocal align_calls
        align_calls += 1
        n = pred.shape[0]
        return coords.repeat_interleave(n, 0), fake_perm_res.clone(), plddt.repeat_interleave(n, 0)

    class _FakeHomomerRef:
        def to(self, *_args: object, **_kwargs: object) -> _FakeHomomerRef:
            return self

    monkeypatch.setattr(mf, "sample_interaction_constraints", spy_sample)
    monkeypatch.setattr(mf, "interaction_site_loss", spy_site)
    monkeypatch.setattr(mf, "interaction_contact_loss", spy_contact)
    monkeypatch.setattr(mf, "align_chain_permutations", spy_align)

    cfg = tiny_fold_config(
        use_lm=False,
        confidence_enabled=False,
        interaction_constraints_enabled=True,
    )
    model = OplmForFolding(cfg).train()
    settings = TrainSettings(
        diffusion_samples=2,
        confidence_rollout_steps=1,
        min_distillation_plddt=0.7,
        weights=LossWeights(interaction_site=1.0, interaction_contact=1.0, confidence=0.0),
        interaction_none_prob=0.0,
        interaction_single_site_prob=1.0,
        interaction_random_site_prob=0.0,
        interaction_contact_prob=0.0,
    )
    # Use a sentinel non-None homomer_ref so _train_branch takes the has_homomers=True path.
    t_hom = replace(t_dist, homomer_refs=[_FakeHomomerRef()])  # type: ignore[list-item]
    model(f, targets=t_hom, train=settings, num_loops=1)

    assert align_calls == 1
    assert len(seen_sample_masks) == 1
    assert torch.equal(seen_sample_masks[0], expected_mask)
    assert len(seen_site_masks) == 1 and torch.equal(seen_site_masks[0], expected_mask)
    assert len(seen_contact_masks) == 1 and torch.equal(seen_contact_masks[0], expected_mask)

    # Eval mode with targets skips auto-sampling when f.interactions is None.
    seen_sample_masks.clear()
    model.eval()
    with torch.no_grad():
        model(f, targets=t_dist, train=settings, num_loops=1)
    assert seen_sample_masks == []
