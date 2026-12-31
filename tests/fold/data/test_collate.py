"""Batching FoldExamples under the §4.7 atom budget."""

from __future__ import annotations

import dataclasses
import warnings
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from torch.utils.data import DataLoader, IterableDataset

from oplm.fold.data.collate import FoldBatch, atom_budget, collate_examples, collate_rows
from oplm.fold.data.complex import ChainInfo, MolecularComplex
from oplm.fold.data.featurize import featurize_complex
from oplm.fold.data.vocab import RNA_RES_TYPES, UNK_RES_TYPE, MolType
from oplm.fold.interactions import InteractionConstraints
from oplm.fold.permutation import HomomerChainRef, HomomerReference
from oplm.model.tokenization_oplm import VOCAB

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


class _SingleFoldBatchDataset(IterableDataset[FoldBatch]):
    """Yields one pre-built FoldBatch from inside a DataLoader worker subprocess."""

    def __init__(self, batch: FoldBatch) -> None:
        self._batch = batch

    def __iter__(self) -> Iterator[FoldBatch]:
        yield self._batch


def test_atom_budget_rounds_up_to_the_block_multiple() -> None:
    assert atom_budget(384, 24, 32) == 9216
    assert (
        atom_budget(10, 3, 32) == 32
        and atom_budget(16, 2, 32) == 32
        and atom_budget(17, 2, 32) == 64
    )


def test_collate_coarse_atom_bucketing_and_token_pad_multiple(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    ex = featurize_complex(parsed("1crn"))  # 46 tokens, 327 atoms
    batch = collate_examples(
        [ex],
        crop_size=64,
        atoms_per_token_budget=24,
        atom_bucket_multiple=512,
        pad_tokens_to_multiple=128,
    )
    assert batch.features.num_tokens == 128  # padded up from 64 to multiple of 128
    assert batch.features.num_atoms == 512  # coarse bucket, not 24*128=3072
    fixed = collate_examples(
        [ex],
        crop_size=64,
        atoms_per_token_budget=24,
        atom_bucket_multiple=None,
        pad_tokens_to_multiple=1,
    )
    assert fixed.features.num_tokens == 64
    assert fixed.features.num_atoms == 1536  # 24 * 64


def test_collate_pads_tokens_atoms_and_lm_rows(parsed: Callable[[str], MolecularComplex]) -> None:
    a = featurize_complex(parsed("1crn"))  # 46 tokens, one chain (row length 48)
    b = featurize_complex(parsed("1l2y"))  # 20 tokens, one chain (row length 22)
    batch = collate_examples([a, b], crop_size=64)
    assert isinstance(batch, FoldBatch) and batch.ids == ["1crn_A", "1l2y_A"]
    f, t = batch.features, batch.targets
    assert f.num_tokens == 64 and f.num_atoms == 512  # 327 atoms rounded up to bucket 512
    assert f.token_mask.sum(1).tolist() == [46, 20] and f.atom_mask.sum(1).tolist() == [
        int(a.features.atom_mask.sum()),
        int(b.features.atom_mask.sum()),
    ]
    assert f.ref_pos.shape == (2, 512, 3)
    assert f.ref_atom_name_chars.shape == (2, 512, 4)
    assert f.mol_type.shape == (2, 64)
    assert f.lm_input_ids.shape == (2, 48) and f.lm_attention_mask.shape == (2, 48)
    assert (
        f.lm_input_ids[1, 22:].eq(VOCAB["<pad>"]).all() and f.lm_attention_mask[1, 22:].eq(0).all()
    )
    assert torch.equal(f.lm_input_ids[0], a.features.lm_input_ids[0])
    assert f.lm_rows[1, :20].eq(1).all() and f.lm_rows[1, 20:].eq(0).all()  # offset into the stack
    assert f.lm_rows[0].eq(0).all()
    assert f.chain_ids == ["A", "A"] and f.num_chains == 2
    assert (
        torch.equal(f.res_type[0, :46], a.features.res_type[0]) and f.res_type[0, 46:].eq(0).all()
    )
    assert t.coords.shape == (2, 512, 3) and t.resolved.shape == (2, 512)
    assert t.plddt.shape == (2, 512) and t.is_distillation.shape == (2,)
    assert t.is_distillation.dtype == torch.bool and not t.is_distillation.any()
    assert t.frame_atom_idx.shape == (2, 64, 3) and not t.frame_atom_idx[1, 20:].any()
    assert t.frame_valid.shape == (2, 64)
    assert t.frame_valid[1, :20].all() and not t.frame_valid[1, 20:].any()
    assert torch.equal(t.coords[1, : b.features.num_atoms], b.targets.coords[0])


def test_collate_of_one_matches_padding_the_example(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    ex = featurize_complex(parsed("1l2y"))
    batch = collate_examples([ex], crop_size=32, atom_bucket_multiple=None)
    padded = featurize_complex(parsed("1l2y"), pad_tokens_to=32)
    assert torch.equal(batch.features.residue_index, padded.features.residue_index)
    assert torch.equal(batch.features.ref_pos[:, : ex.features.num_atoms], ex.features.ref_pos)
    assert batch.features.num_atoms == atom_budget(32, 24, 32)


def test_collate_pads_bonds_and_zero_protein_examples(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    rna = MolecularComplex(
        id="rna",
        is_distillation=False,
        token_res_type=torch.tensor([RNA_RES_TYPES["A"], UNK_RES_TYPE]).numpy().astype("int8"),
        token_mol_type=torch.tensor([MolType.RNA, MolType.LIGAND]).numpy().astype("int8"),
        token_asym_id=torch.tensor([0, 1]).numpy().astype("int32"),
        token_entity_id=torch.tensor([0, 1]).numpy().astype("int32"),
        token_sym_id=torch.tensor([0, 0]).numpy().astype("int32"),
        token_residue_index=torch.tensor([0, 0]).numpy().astype("int32"),
        token_center_atom=torch.tensor([0, 1]).numpy().astype("int32"),
        token_rep_atom=torch.tensor([0, 1]).numpy().astype("int32"),
        token_atom_start=torch.tensor([0, 1]).numpy().astype("int32"),
        token_atom_count=torch.tensor([1, 1]).numpy().astype("int32"),
        token_frame_atoms=torch.zeros((2, 3), dtype=torch.int32).numpy(),
        token_frame_valid=torch.tensor([False, False]).numpy(),
        token_lm_pos=torch.tensor([-1, -1]).numpy().astype("int32"),
        atom_coords=torch.zeros((2, 3), dtype=torch.float32).numpy(),
        atom_resolved=torch.tensor([True, True]).numpy(),
        atom_plddt=torch.tensor([1.0, 1.0]).numpy().astype("float32"),
        atom_element=torch.tensor([6, 8]).numpy().astype("uint8"),
        atom_charge=torch.zeros(2, dtype=torch.int8).numpy(),
        atom_name_chars=torch.zeros((2, 4), dtype=torch.uint8).numpy(),
        atom_ref_pos=torch.zeros((2, 3), dtype=torch.float32).numpy(),
        atom_ref_space_uid=torch.tensor([0, 1]).numpy().astype("int32"),
        token_bonds_src=torch.tensor([0]).numpy().astype("int32"),
        token_bonds_dst=torch.tensor([1]).numpy().astype("int32"),
        atom_bonds_src=torch.tensor([0]).numpy().astype("int32"),
        atom_bonds_dst=torch.tensor([1]).numpy().astype("int32"),
        chains=[ChainInfo("A", int(MolType.RNA), ""), ChainInfo("B", int(MolType.LIGAND), "")],
    )
    ex_rna = featurize_complex(rna)
    ex_prot = featurize_complex(parsed("1l2y"))
    # All zero-protein batch keeps lm_input_ids at (0, 0).
    only_rna = collate_examples([ex_rna, ex_rna], crop_size=16)
    assert only_rna.features.lm_input_ids.shape == (0, 0)
    assert only_rna.features.token_bonds_mask.tolist() == [[True], [True]]

    # Mixed batch pads bond tensors and keeps zero-protein lm_rows at 0.
    mixed = collate_examples([ex_prot, ex_rna], crop_size=32)
    assert mixed.features.lm_input_ids.shape == (1, 22)
    assert mixed.features.lm_rows[0, :20].eq(0).all()
    assert mixed.features.lm_rows[1].eq(0).all()
    assert mixed.features.lm_positions[1].eq(0).all()
    assert mixed.features.token_bonds_src.tolist() == [[0], [0]]
    assert mixed.features.token_bonds_dst.tolist() == [[0], [1]]
    assert mixed.features.token_bonds_mask.tolist() == [[False], [True]]
    assert mixed.targets.atom_bonds_src.tolist() == [[0], [0]]
    assert mixed.targets.atom_bonds_dst.tolist() == [[0], [1]]
    assert mixed.targets.atom_bonds_mask.tolist() == [[False], [True]]


def test_multi_chain_example_rows_offset_by_chain_count(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    two = featurize_complex(parsed("1jb6"))  # chains A and B, 66 tokens
    one = featurize_complex(parsed("1l2y"))
    batch = collate_examples([two, one], crop_size=128)
    assert batch.features.lm_input_ids.shape[0] == 3
    assert batch.features.lm_rows[0, 33] == 1 and batch.features.lm_rows[1, :20].eq(2).all()


def test_over_budget_and_over_crop_examples_are_rejected(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    ex = featurize_complex(parsed("1crn"))
    with pytest.raises(ValueError, match="atom budget"):
        collate_examples([ex], crop_size=64, atoms_per_token_budget=1)
    with pytest.raises(ValueError, match="crop_size"):
        collate_examples([ex], crop_size=32)
    with pytest.raises(ValueError, match="atoms_per_token_budget"):
        collate_examples([ex], crop_size=64, atoms_per_token_budget=0)
    with pytest.raises(ValueError, match="atoms_per_token_budget"):
        collate_examples([ex], crop_size=64, atoms_per_token_budget=-2)

    wide_tok = featurize_complex(parsed("1l2y"), pad_tokens_to=80)
    with pytest.raises(ValueError, match="cannot pad dim 1"):
        collate_examples([wide_tok], crop_size=64)

    wide_atom = featurize_complex(parsed("1l2y"), atom_pad_multiple=1024)
    with pytest.raises(ValueError, match="cannot pad dim 1"):
        collate_examples([wide_atom], crop_size=32, atoms_per_token_budget=24)


def test_collate_zero_atoms_and_bucket_exceeding_budget(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    empty_complex = parsed("1l2y").select_tokens(torch.tensor([], dtype=torch.int64).numpy())
    ex_empty = featurize_complex(empty_complex)
    assert int(ex_empty.features.atom_mask.sum()) == 0
    batch_empty = collate_examples(
        [ex_empty],
        crop_size=16,
        atoms_per_token_budget=24,
        atom_pad_multiple=32,
        atom_bucket_multiple=512,
    )
    assert batch_empty.features.num_atoms == 384  # capped at budget 16*24=384 rounded to 32 -> 384
    assert batch_empty.features.atom_mask.sum() == 0

    ex_small = featurize_complex(parsed("1l2y"))
    # budget = 32 * 8 = 256 < atom_bucket_multiple=512, real atoms (154) <= 256.
    capped = collate_examples(
        [ex_small],
        crop_size=32,
        atoms_per_token_budget=8,
        atom_pad_multiple=32,
        atom_bucket_multiple=512,
    )
    assert capped.features.num_atoms == 256


def test_collate_rows_unwraps_dataset_rows(parsed: Callable[[str], MolecularComplex]) -> None:
    ex = featurize_complex(parsed("1l2y"))
    batch = collate_rows([{"id": ex.id, "example": ex}], crop_size=32)
    assert batch.ids == ["1l2y_A"] and batch.features.num_tokens == 32


def test_fold_batch_to_and_pin_memory(parsed: Callable[[str], MolecularComplex]) -> None:
    ex = featurize_complex(parsed("1crn"))
    batch = collate_examples([ex, ex], crop_size=64)
    moved = batch.to("cpu")
    assert moved is not batch and moved.ids == batch.ids
    assert moved.features.chain_ids == batch.features.chain_ids
    torch.testing.assert_close(moved.features.ref_pos, batch.features.ref_pos)
    torch.testing.assert_close(moved.targets.coords, batch.targets.coords)
    if torch.cuda.is_available():
        pinned = batch.pin_memory()
        assert pinned.features.ref_pos.is_pinned() and pinned.targets.coords.is_pinned()


def test_collate_preserves_sym_groups_homomer_refs_and_center_atom_idx(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    import dataclasses

    import numpy as np

    from oplm.fold.data.featurize import FoldExample, FoldTargets

    hhb = parsed("4hhb")
    tok_a = hhb.chain_tokens(0)[:4]
    tok_c = hhb.chain_tokens(2)[:4]
    cropped = dataclasses.replace(
        hhb.select_tokens(np.concatenate([tok_a, tok_c])),
        sym_atom_groups=np.asarray([0, 1, 1, 0], dtype=np.int32),
        sym_group_offsets=np.asarray([0, 2, 2], dtype=np.int32),
    )
    ex_sym = featurize_complex(cropped, full_complex=hhb)
    ex_plain = featurize_complex(parsed("1l2y"))
    # Simulate a legacy/direct FoldTargets constructor omitting sym_groups/homomer_refs.
    legacy_targets = FoldTargets(
        coords=ex_plain.targets.coords,
        resolved=ex_plain.targets.resolved,
        plddt=ex_plain.targets.plddt,
        frame_atom_idx=ex_plain.targets.frame_atom_idx,
        frame_valid=ex_plain.targets.frame_valid,
        atom_bonds_src=ex_plain.targets.atom_bonds_src,
        atom_bonds_dst=ex_plain.targets.atom_bonds_dst,
        atom_bonds_mask=ex_plain.targets.atom_bonds_mask,
        is_distillation=ex_plain.targets.is_distillation,
    )
    ex_legacy = FoldExample(id=ex_plain.id, features=ex_plain.features, targets=legacy_targets)

    batch = collate_examples([ex_sym, ex_legacy], crop_size=32)
    assert batch.features.center_atom_idx.shape == (2, 32)
    assert batch.features.center_atom_idx[0, 8:].eq(0).all()
    assert batch.features.center_atom_idx[1, 20:].eq(0).all()
    assert batch.targets.sym_groups[0] is not None and batch.targets.sym_groups[1] is None
    assert batch.targets.homomer_refs[0] is not None and batch.targets.homomer_refs[1] is None
    assert len(batch.targets.sym_groups) == 2 and len(batch.targets.homomer_refs) == 2

    moved = batch.to("cpu")
    assert moved.targets.sym_groups[0] is not None and moved.targets.sym_groups[1] is None
    assert moved.targets.homomer_refs[0] is not None and moved.targets.homomer_refs[1] is None
    if torch.cuda.is_available():
        pinned = batch.pin_memory()
        sym0 = pinned.targets.sym_groups[0]
        ref0 = pinned.targets.homomer_refs[0]
        assert sym0 is not None and sym0[0].is_pinned() and sym0[1].is_pinned()
        assert ref0 is not None and ref0.chains[0].copy_coords.is_pinned()


def test_collate_rejects_mismatched_sym_groups_or_homomer_refs_length(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    import dataclasses

    from oplm.fold.data.featurize import FoldExample

    ex = featurize_complex(parsed("1l2y"))
    bad_sym = FoldExample(
        id=ex.id,
        features=ex.features,
        targets=dataclasses.replace(ex.targets, sym_groups=[None, None]),
    )
    with pytest.raises(ValueError, match="sym_groups"):
        collate_examples([bad_sym], crop_size=32)

    bad_ref = FoldExample(
        id=ex.id,
        features=ex.features,
        targets=dataclasses.replace(ex.targets, homomer_refs=[None, None]),
    )
    with pytest.raises(ValueError, match="homomer_refs"):
        collate_examples([bad_ref], crop_size=32)


def test_fold_batch_forking_pickler_uses_zero_fds_and_round_trips(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    import numpy as np

    from oplm.fold.data.featurize import FoldExample

    # Example 0: protein with non-empty InteractionConstraints, sym_groups, and 64 HomomerChainRefs.
    ex_prot = featurize_complex(parsed("1l2y"))
    ic = InteractionConstraints(
        site_src_tokens=torch.tensor([[0, 2]], dtype=torch.long),
        site_partner_asym=torch.tensor([[1, 1]], dtype=torch.long),
        site_mask=torch.tensor([[True, False]], dtype=torch.bool),
        site_group_id=torch.tensor([[0, 0]], dtype=torch.long),
        contact_tok_a=torch.tensor([[1]], dtype=torch.long),
        contact_tok_b=torch.tensor([[3]], dtype=torch.long),
        contact_mask=torch.tensor([[True]], dtype=torch.bool),
    )
    many_chains = [
        HomomerChainRef(
            entity_id=0,
            orig_copy=i % 4,
            num_copies=4,
            crop_atom_indices=torch.arange(6, dtype=torch.long),
            copy_coords=torch.randn((4, 6, 3), dtype=torch.float32),
            copy_resolved=torch.ones((4, 6), dtype=torch.bool),
            copy_plddt=torch.full((4, 6), 0.9, dtype=torch.float32),
        )
        for i in range(64)
    ]
    ex0 = FoldExample(
        id=ex_prot.id,
        features=dataclasses.replace(ex_prot.features, interactions=ic),
        targets=dataclasses.replace(
            ex_prot.targets,
            sym_groups=[(torch.tensor([0, 1, 1, 0]), torch.tensor([0, 2, 2]))],
            homomer_refs=[HomomerReference(chains=many_chains)],
        ),
    )

    # Example 1: non-protein RNA complex with empty (0, 0) lm_input_ids.
    rna = MolecularComplex(
        id="rna_only",
        is_distillation=False,
        token_res_type=np.asarray([RNA_RES_TYPES["A"]], dtype=np.int8),
        token_mol_type=np.asarray([int(MolType.RNA)], dtype=np.int8),
        token_asym_id=np.asarray([0], dtype=np.int32),
        token_entity_id=np.asarray([0], dtype=np.int32),
        token_sym_id=np.asarray([0], dtype=np.int32),
        token_residue_index=np.asarray([0], dtype=np.int32),
        token_center_atom=np.asarray([0], dtype=np.int32),
        token_rep_atom=np.asarray([0], dtype=np.int32),
        token_atom_start=np.asarray([0], dtype=np.int32),
        token_atom_count=np.asarray([1], dtype=np.int32),
        token_frame_atoms=np.zeros((1, 3), dtype=np.int32),
        token_frame_valid=np.zeros(1, dtype=np.bool_),
        token_lm_pos=np.asarray([-1], dtype=np.int32),
        atom_coords=np.zeros((1, 3), dtype=np.float32),
        atom_resolved=np.ones(1, dtype=np.bool_),
        atom_plddt=np.ones(1, dtype=np.float32),
        atom_element=np.asarray([6], dtype=np.uint8),
        atom_charge=np.zeros(1, dtype=np.int8),
        atom_name_chars=np.asarray([[35, 17, 7, 0]], dtype=np.uint8),
        atom_ref_pos=np.zeros((1, 3), dtype=np.float32),
        atom_ref_space_uid=np.zeros(1, dtype=np.int32),
        token_bonds_src=np.zeros(0, dtype=np.int32),
        token_bonds_dst=np.zeros(0, dtype=np.int32),
        atom_bonds_src=np.zeros(0, dtype=np.int32),
        atom_bonds_dst=np.zeros(0, dtype=np.int32),
        chains=[ChainInfo("R", int(MolType.RNA), "")],
    )
    ex1 = featurize_complex(rna)
    assert ex1.features.lm_input_ids.shape == (0, 0)

    batch = collate_examples([ex0, ex1], crop_size=32)

    fd_dir = Path("/proc/self/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Keep 8 serialized payloads alive simultaneously (mimicking full prefetch queues).
        payloads = [ForkingPickler.dumps(batch) for _ in range(8)]
        if fds_before is not None:
            fds_during = len(list(fd_dir.iterdir()))
            assert fds_during == fds_before
        restored: FoldBatch = ForkingPickler.loads(payloads[0])
    assert not caught, [str(w.message) for w in caught]

    def _assert_equal_batch(got: FoldBatch, want: FoldBatch) -> None:
        assert got.ids == want.ids
        assert got.features.chain_ids == want.features.chain_ids
        for f in dataclasses.fields(want.features):
            gv = getattr(got.features, f.name)
            wv = getattr(want.features, f.name)
            if isinstance(wv, torch.Tensor):
                assert isinstance(gv, torch.Tensor)
                assert gv.dtype == wv.dtype and gv.shape == wv.shape
                assert torch.equal(gv, wv)
        assert got.features.interactions is not None and want.features.interactions is not None
        for f in dataclasses.fields(want.features.interactions):
            gv = getattr(got.features.interactions, f.name)
            wv = getattr(want.features.interactions, f.name)
            assert isinstance(gv, torch.Tensor) and gv.dtype == wv.dtype and torch.equal(gv, wv)
        for f in dataclasses.fields(want.targets):
            gv = getattr(got.targets, f.name)
            wv = getattr(want.targets, f.name)
            if isinstance(wv, torch.Tensor):
                assert isinstance(gv, torch.Tensor)
                assert gv.dtype == wv.dtype and gv.shape == wv.shape
                assert torch.equal(gv, wv)
        sym0 = got.targets.sym_groups[0]
        wsym0 = want.targets.sym_groups[0]
        assert sym0 is not None and wsym0 is not None and got.targets.sym_groups[1] is None
        assert torch.equal(sym0[0], wsym0[0]) and torch.equal(sym0[1], wsym0[1])
        ref0 = got.targets.homomer_refs[0]
        wref0 = want.targets.homomer_refs[0]
        assert ref0 is not None and wref0 is not None and got.targets.homomer_refs[1] is None
        assert len(ref0.chains) == 64
        for gch, wch in zip(ref0.chains, wref0.chains, strict=True):
            assert (gch.entity_id, gch.orig_copy, gch.num_copies) == (
                wch.entity_id,
                wch.orig_copy,
                wch.num_copies,
            )
            assert torch.equal(gch.crop_atom_indices, wch.crop_atom_indices)
            assert torch.equal(gch.copy_coords, wch.copy_coords)
            assert torch.equal(gch.copy_resolved, wch.copy_resolved)
            assert torch.equal(gch.copy_plddt, wch.copy_plddt)

    _assert_equal_batch(restored, batch)

    # Also verify an empty-(0,0) RNA-only FoldBatch round-trips cleanly through a DataLoader worker.
    rna_batch = collate_examples([ex1], crop_size=16)
    rna_restored: FoldBatch = ForkingPickler.loads(ForkingPickler.dumps(rna_batch))
    assert rna_restored.features.lm_input_ids.shape == (0, 0)

    loader = DataLoader(_SingleFoldBatchDataset(batch), batch_size=None, num_workers=1)
    worker_batches = list(loader)
    assert len(worker_batches) == 1
    _assert_equal_batch(worker_batches[0], batch)
