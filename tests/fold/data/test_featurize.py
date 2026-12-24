"""Sequences -> FoldFeatures: ids, atoms, padding, LM rows, the X quirk (spec §4.2, §4.5, §4.7)."""

from __future__ import annotations

import dataclasses
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from oplm.fold.data.ccd import LM_UNKNOWN_ID, UNK_RES_TYPE, ReferenceConformers
from oplm.fold.data.complex import ChainInfo, MolecularComplex, table_row_to_complex
from oplm.fold.data.crop import crop_chain
from oplm.fold.data.featurize import (
    ChainSpec,
    FoldExample,
    FoldTargets,
    featurize,
    featurize_complex,
)
from oplm.fold.data.vocab import RNA_RES_TYPES, MolType
from oplm.model.tokenization_oplm import VOCAB
from tests.fold.data.conftest import STRUCTURES_PARQUET

if TYPE_CHECKING:
    from collections.abc import Callable

CRAMBIN = "TTCCPSIVARSNFNVCRLPGTPEAICATYTGCIIIPGATCPGDYAN"


def test_monomer_features() -> None:
    f = featurize([ChainSpec("MKV", "A")])
    assert f.num_tokens == 3 and f.num_chains == 1
    assert f.res_type.tolist() == [[14, 13, 21]]  # MET, LYS, VAL
    assert f.token_index.tolist() == [[0, 1, 2]] and f.residue_index.tolist() == [[0, 1, 2]]
    assert f.asym_id.tolist() == [[0, 0, 0]]
    assert f.token_mask.all()
    assert f.num_atoms == 32  # 8 + 9 + 7 = 24 real atoms padded to a multiple of 32
    assert f.atom_mask[0].sum() == 24 and not f.atom_mask[0, 24:].any()
    assert f.atom_to_token[0, :24].tolist() == [0] * 8 + [1] * 9 + [2] * 7
    assert f.atom_to_token[0, 24:].eq(0).all()
    assert f.ref_space_uid[0, :24].tolist() == f.atom_to_token[0, :24].tolist()
    assert f.distogram_atom_idx.tolist() == [[4, 8 + 4, 17 + 4]]  # CB of each residue
    assert f.ref_element[0, :8].tolist() == [7, 6, 6, 8, 6, 6, 16, 6]  # MET: N CA C O CB CG SD CE
    assert f.ref_charge[0, 8 + 8] == 1  # LYS NZ
    assert f.ref_atom_name_chars[0, 1].tolist() == [35, 33, 0, 0]  # "CA"
    assert torch.equal(f.ref_pos[0, 24:], torch.zeros(8, 3))
    assert f.lm_input_ids.tolist() == [[0, VOCAB["M"], VOCAB["K"], VOCAB["V"], 2]]
    assert f.lm_attention_mask.all()
    assert f.lm_rows.tolist() == [[0, 0, 0]] and f.lm_positions.tolist() == [[1, 2, 3]]
    assert f.mol_type.tolist() == [[int(MolType.PROTEIN)] * 3]
    assert f.token_bonds_src.shape == (1, 0)
    assert f.token_bonds_dst.shape == (1, 0)
    assert f.token_bonds_mask.shape == (1, 0) and f.token_bonds_mask.dtype == torch.bool


def test_inference_featurize_uses_centered_conformers() -> None:
    f = featurize([ChainSpec("ACDEFGHIKLMNPQRSTVWYX", "A")])
    for tok in range(f.num_tokens):
        atoms = f.ref_pos[0, f.atom_mask[0] & (f.atom_to_token[0] == tok)]
        torch.testing.assert_close(atoms.mean(dim=0), torch.zeros(3), atol=1e-6, rtol=0)


def test_heterodimer_and_homodimer_numbering() -> None:
    f = featurize([ChainSpec("AG", "A"), ChainSpec("GG", "B", copies=2)])
    assert f.num_chains == 3 and f.num_tokens == 6
    assert f.asym_id.tolist() == [[0, 0, 1, 1, 2, 2]]
    assert f.entity_id.tolist() == [[0, 0, 1, 1, 1, 1]]
    assert f.sym_id.tolist() == [[0, 0, 0, 0, 1, 1]]
    assert f.residue_index.tolist() == [[0, 1, 0, 1, 0, 1]]
    assert f.chain_ids == ["A", "B", "B_2"]
    assert f.lm_input_ids.shape == (3, 4)  # three rows, [BOS a g EOS]
    assert f.lm_rows.tolist() == [[0, 0, 1, 1, 2, 2]] and f.lm_positions.tolist() == [
        [1, 2, 1, 2, 1, 2]
    ]


def test_lm_rows_pad_to_the_longest_chain() -> None:
    f = featurize([ChainSpec("MKVLA", "A"), ChainSpec("GG", "B")])
    assert f.lm_input_ids.shape == (2, 7)
    assert f.lm_input_ids[1].tolist() == [0, VOCAB["G"], VOCAB["G"], 2, 1, 1, 1]
    assert f.lm_attention_mask[1].tolist() == [1, 1, 1, 1, 0, 0, 0]


def test_unknown_residue_tokenization() -> None:
    f = featurize([ChainSpec("AXG", "A")])
    assert f.res_type[0, 1] == UNK_RES_TYPE and f.lm_input_ids[0, 2] == LM_UNKNOWN_ID
    assert f.atom_to_token[0].tolist()[:13] == [0] * 5 + [1] * 4 + [2] * 4
    assert f.distogram_atom_idx[0, 1] == 5 + 1  # UNK has no CB -> CA


def test_lowercase_and_unlisted_letters_are_unknown() -> None:
    f = featurize([ChainSpec("aBZ", "A")])
    assert (f.res_type == UNK_RES_TYPE).all()


def test_token_padding_and_atom_budget() -> None:
    f = featurize([ChainSpec("MKV", "A")], pad_tokens_to=8)
    assert f.num_tokens == 8 and f.token_mask[0].tolist() == [True] * 3 + [False] * 5
    assert f.res_type[0, 3:].eq(0).all() and f.asym_id[0, 3:].eq(0).all()
    assert f.lm_rows[0, 3:].eq(0).all()
    with pytest.raises(ValueError, match="pad_tokens_to"):
        featurize([ChainSpec("MKV", "A")], pad_tokens_to=2)
    with pytest.raises(ValueError, match="atom_pad_multiple"):
        featurize([ChainSpec("MKV", "A")], atom_pad_multiple=0)
    with pytest.raises(ValueError, match="atom_pad_multiple"):
        featurize([ChainSpec("MKV", "A")], atom_pad_multiple=-8)


def test_featurize_complex_rejects_nonpositive_atom_pad_multiple(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    c = parsed("1l2y")
    with pytest.raises(ValueError, match="atom_pad_multiple"):
        featurize_complex(c, atom_pad_multiple=0)
    with pytest.raises(ValueError, match="atom_pad_multiple"):
        featurize_complex(c, atom_pad_multiple=-4)


def test_to_device_and_custom_conformers() -> None:
    f = featurize([ChainSpec("G", "A")], conformers=ReferenceConformers.load()).to("cpu")
    assert f.ref_pos.device.type == "cpu" and f.num_atoms == 32


@pytest.mark.parametrize(
    "chains",
    [
        [ChainSpec("MKV", "B"), ChainSpec("GG", "B")],
        [ChainSpec("GG", "A", copies=2), ChainSpec("MKV", "A_2")],  # copy suffix collides
    ],
)
def test_duplicate_chain_ids_raise(chains: list[ChainSpec]) -> None:
    with pytest.raises(ValueError, match="duplicate chain id"):
        featurize(chains)


def test_full_complex_features_match_sequence_featurize(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    example = featurize_complex(parsed("1crn"))
    assert isinstance(example, FoldExample) and example.id == "1crn_A"
    expected = featurize([ChainSpec(CRAMBIN, "A")])
    for f in dataclasses.fields(expected):
        a, b = getattr(example.features, f.name), getattr(expected, f.name)
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b), f.name
        else:
            assert a == b, f.name


def test_targets_line_up_with_the_atom_axis(parsed: Callable[[str], MolecularComplex]) -> None:
    c = parsed("2ds7")
    ex = featurize_complex(c)
    t = ex.targets
    n, A = c.num_atoms, ex.features.num_atoms
    assert isinstance(t, FoldTargets)
    assert t.coords.shape == (1, A, 3) and t.resolved.shape == (1, A) and t.plddt.shape == (1, A)
    assert t.is_distillation.shape == (1,) and not bool(t.is_distillation.item())
    assert torch.equal(t.coords[0, :n], torch.from_numpy(c.atom_coords))
    assert torch.equal(t.resolved[0, :n], torch.from_numpy(c.atom_resolved))
    assert torch.equal(t.plddt[0, :n], torch.from_numpy(c.atom_plddt))
    assert not t.coords[0, n:].any() and not t.resolved[0, n:].any() and not t.plddt[0, n:].any()
    assert t.frame_atom_idx.shape == (1, c.num_tokens, 3)
    starts = torch.from_numpy(c.token_atom_start).long()
    assert torch.equal(t.frame_atom_idx[0], torch.stack([starts, starts + 1, starts + 2], dim=1))
    assert not t.resolved[0, t.frame_atom_idx[0, 0]].any()  # unmodeled residue: no frame
    assert t.resolved[0, t.frame_atom_idx[0, 20]].all()
    assert t.frame_valid.shape == (1, c.num_tokens) and t.frame_valid.all()
    assert t.atom_bonds_src.shape == (1, 0)
    assert t.atom_bonds_dst.shape == (1, 0)
    assert t.atom_bonds_mask.shape == (1, 0) and t.atom_bonds_mask.dtype == torch.bool
    moved = t.to("cpu")
    assert moved.coords.device.type == "cpu"


def test_conformer_rotations_are_per_token_rigid_and_seeded(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    c = parsed("1crn")
    raw = featurize_complex(c).features.ref_pos[0]
    g = torch.Generator().manual_seed(7)
    rot = featurize_complex(c, generator=g).features.ref_pos[0]
    assert not torch.allclose(raw, rot)
    for token in (0, 1, 19):
        start, count = int(c.token_atom_start[token]), int(c.token_atom_count[token])
        a, b = raw[start : start + count], rot[start : start + count]
        assert torch.allclose(torch.cdist(a, a), torch.cdist(b, b), atol=1e-4)  # rigid
        assert torch.allclose(b.mean(0), torch.zeros(3), atol=1e-4)  # centered
    start = int(c.token_atom_start[0])  # THR: atoms N, CA, C, O, CB, ...

    def vol(x: torch.Tensor) -> torch.Tensor:  # signed volume of the N-CA-C-CB frame
        n, ca, cb = x[start], x[start + 1], x[start + 4]
        return torch.det(torch.stack([n - ca, x[start + 2] - ca, cb - ca]))

    assert torch.sign(vol(raw)) == torch.sign(vol(rot)) and vol(rot).abs() > 1e-3  # no reflection
    thr1, thr2 = rot[:7], rot[7:14]  # two THR tokens get different rotations
    assert not torch.allclose(thr1, thr2, atol=1e-3)
    again = featurize_complex(c, generator=torch.Generator().manual_seed(7)).features.ref_pos[0]
    assert torch.equal(rot, again)
    assert torch.equal(featurize_complex(c).features.ref_pos[0], raw)  # no generator: raw


def test_cropped_chain_keeps_the_full_lm_row(parsed: Callable[[str], MolecularComplex]) -> None:
    c = parsed("2ds7")
    sub = crop_chain(c, 0, 16, contiguous_prob=1.0, generator=torch.Generator().manual_seed(0))
    ex = featurize_complex(sub)
    f = ex.features
    assert f.num_tokens == 16 and f.num_chains == 1 and f.chain_ids == ["A"]
    assert f.lm_input_ids.shape == (1, 53)  # BOS + 51 residues + EOS
    assert f.lm_input_ids[0, 1 + 42] == VOCAB["M"]  # MSE position reads as M
    assert torch.equal(f.lm_positions, f.residue_index + 1)
    assert f.asym_id.eq(0).all() and f.lm_rows.eq(0).all()
    assert ex.id == "2ds7_A"


def test_padding_and_multi_chain_ids(parsed: Callable[[str], MolecularComplex]) -> None:
    ex = featurize_complex(parsed("1jb6"), pad_tokens_to=128)
    assert ex.features.num_tokens == 128 and ex.features.token_mask[0].sum() == 66
    assert ex.features.lm_input_ids.shape == (2, 35) and ex.features.lm_rows[0, 33] == 1
    assert ex.targets.frame_atom_idx.shape == (1, 128, 3)
    assert not ex.targets.frame_atom_idx[0, 66:].any()
    assert ex.targets.frame_valid[0, :66].all() and not ex.targets.frame_valid[0, 66:].any()
    assert ex.id == "1jb6_A_B"


def _rna_ligand_complex() -> MolecularComplex:
    """One RNA token (3 atoms, frame valid) + two ligand tokens sharing ref_space_uid=10."""
    return MolecularComplex(
        id="rnalig",
        is_distillation=False,
        token_res_type=np.asarray([RNA_RES_TYPES["A"], UNK_RES_TYPE, UNK_RES_TYPE], dtype=np.int8),
        token_mol_type=np.asarray([MolType.RNA, MolType.LIGAND, MolType.LIGAND], dtype=np.int8),
        token_asym_id=np.asarray([0, 1, 1], dtype=np.int32),
        token_entity_id=np.asarray([0, 1, 1], dtype=np.int32),
        token_sym_id=np.asarray([0, 0, 0], dtype=np.int32),
        token_residue_index=np.asarray([0, 0, 0], dtype=np.int32),
        token_center_atom=np.asarray([0, 3, 4], dtype=np.int32),
        token_rep_atom=np.asarray([1, 3, 4], dtype=np.int32),
        token_atom_start=np.asarray([0, 3, 4], dtype=np.int32),
        token_atom_count=np.asarray([3, 1, 1], dtype=np.int32),
        token_frame_atoms=np.asarray([[0, 1, 2], [0, 0, 0], [0, 0, 0]], dtype=np.int32),
        token_frame_valid=np.asarray([True, False, False], dtype=np.bool_),
        token_lm_pos=np.asarray([-1, -1, -1], dtype=np.int32),
        atom_coords=np.arange(15, dtype=np.float32).reshape(5, 3),
        atom_resolved=np.ones(5, dtype=np.bool_),
        atom_plddt=np.ones(5, dtype=np.float32),
        atom_element=np.asarray([6, 7, 8, 6, 8], dtype=np.uint8),
        atom_charge=np.zeros(5, dtype=np.int8),
        atom_name_chars=np.zeros((5, 4), dtype=np.uint8),
        atom_ref_pos=np.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]],
            dtype=np.float32,
        ),
        atom_ref_space_uid=np.asarray([5, 5, 5, 10, 10], dtype=np.int32),
        token_bonds_src=np.asarray([1], dtype=np.int32),
        token_bonds_dst=np.asarray([2], dtype=np.int32),
        atom_bonds_src=np.asarray([3], dtype=np.int32),
        atom_bonds_dst=np.asarray([4], dtype=np.int32),
        chains=[
            ChainInfo("A", int(MolType.RNA), ""),
            ChainInfo("B", int(MolType.LIGAND), ""),
        ],
    )


def test_zero_protein_chains_bonds_and_uid_rigid_rotation() -> None:
    c = _rna_ligand_complex()
    raw = featurize_complex(c)
    f, t = raw.features, raw.targets
    assert f.lm_input_ids.shape == (0, 0)
    assert f.lm_attention_mask.shape == (0, 0)
    assert f.lm_rows.eq(0).all() and f.lm_positions.eq(0).all()
    assert f.mol_type.tolist() == [[int(MolType.RNA), int(MolType.LIGAND), int(MolType.LIGAND)]]
    assert f.token_bonds_src.tolist() == [[1]]
    assert f.token_bonds_dst.tolist() == [[2]]
    assert f.token_bonds_mask.tolist() == [[True]]
    assert t.frame_valid.tolist() == [[True, False, False]]
    assert t.atom_bonds_src.tolist() == [[3]]
    assert t.atom_bonds_dst.tolist() == [[4]]
    assert t.atom_bonds_mask.tolist() == [[True]]

    rot = featurize_complex(c, generator=torch.Generator().manual_seed(11)).features.ref_pos[0]
    assert not torch.allclose(rot[:5], f.ref_pos[0, :5])
    # Both ligand tokens share ref_space_uid=10, so their pairwise distance is preserved.
    raw_dist = torch.linalg.norm(f.ref_pos[0, 3] - f.ref_pos[0, 4])
    rot_dist = torch.linalg.norm(rot[3] - rot[4])
    torch.testing.assert_close(rot_dist, raw_dist, atol=1e-5, rtol=0)
    # RNA atoms (uid=5) rotate rigidly together too.
    torch.testing.assert_close(
        torch.cdist(rot[:3], rot[:3]),
        torch.cdist(f.ref_pos[0, :3], f.ref_pos[0, :3]),
        atol=1e-5,
        rtol=0,
    )


def test_long_protein_chain_windows_lm_row_and_remaps_positions(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    hhb = parsed("4hhb")  # chain A has 141 residues
    full_seq = hhb.chains[0].protein_sequence
    sub = hhb.select_tokens(hhb.chain_tokens(0)[60:76])  # residues 60..75
    ex = featurize_complex(sub, max_chain_length=32)
    f = ex.features
    assert f.lm_input_ids.shape == (1, 34)  # BOS + 32 + EOS
    # Window is centered on [60, 75] -> start = (60 + 75 + 1 - 32) // 2 = 52
    expected_window = full_seq[52:84]
    expected_ids = [VOCAB["<cls>"], *(VOCAB[ch] for ch in expected_window), VOCAB["<eos>"]]
    assert f.lm_input_ids[0].tolist() == expected_ids
    for i, res_idx in enumerate(range(60, 76)):
        pos = int(f.lm_positions[0, i])
        assert 1 <= pos <= 32
        assert int(f.lm_input_ids[0, pos]) == VOCAB[full_seq[res_idx]]


def test_long_protein_chain_window_clamps_to_edges(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    hhb = parsed("4hhb")
    full_seq = hhb.chains[0].protein_sequence
    n_term = hhb.select_tokens(hhb.chain_tokens(0)[:10])
    f_n = featurize_complex(n_term, max_chain_length=32).features
    assert f_n.lm_input_ids[0, 1:33].tolist() == [VOCAB[ch] for ch in full_seq[:32]]
    assert f_n.lm_positions[0].tolist() == list(range(1, 11))

    c_term = hhb.select_tokens(hhb.chain_tokens(0)[-10:])
    f_c = featurize_complex(c_term, max_chain_length=32).features
    assert f_c.lm_input_ids[0, 1:33].tolist() == [VOCAB[ch] for ch in full_seq[-32:]]
    assert f_c.lm_positions[0].tolist() == list(range(23, 33))


def test_table_row_to_complex_featurize_emits_no_nonwritable_warning() -> None:
    rg = pq.ParquetFile(STRUCTURES_PARQUET).read_row_group(0)
    c = table_row_to_complex(rg, 0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ex = featurize_complex(c, generator=torch.Generator().manual_seed(0))
    assert ex.features.num_tokens == c.num_tokens
    bad = [w for w in caught if "not writable" in str(w.message)]
    assert not bad, [str(w.message) for w in bad]


def test_long_protein_chain_span_exceeding_window_masks_out_of_window_tokens(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    hhb = parsed("4hhb")
    toks = hhb.chain_tokens(0)
    sub = hhb.select_tokens(np.concatenate([toks[:2], toks[-2:]]))  # span 141 > 32
    f = featurize_complex(sub, max_chain_length=32).features
    assert f.lm_input_ids.shape == (1, 34)
    # Center of [0, 140] is 70, so window [54, 86) misses both ends -> safe 0 positions.
    assert f.lm_positions.eq(0).all()
    assert f.lm_rows.eq(0).all()


def test_mixed_ligand_and_protein_chain_lm_rows() -> None:
    c = MolecularComplex(
        id="mix",
        is_distillation=False,
        token_res_type=np.asarray([UNK_RES_TYPE, 2, 2], dtype=np.int8),
        token_mol_type=np.asarray(
            [MolType.LIGAND, MolType.PROTEIN, MolType.PROTEIN], dtype=np.int8
        ),
        token_asym_id=np.asarray([0, 1, 1], dtype=np.int32),
        token_entity_id=np.asarray([0, 1, 1], dtype=np.int32),
        token_sym_id=np.asarray([0, 0, 0], dtype=np.int32),
        token_residue_index=np.asarray([0, 0, 1], dtype=np.int32),
        token_center_atom=np.asarray([0, 1, 2], dtype=np.int32),
        token_rep_atom=np.asarray([0, 1, 2], dtype=np.int32),
        token_atom_start=np.asarray([0, 1, 2], dtype=np.int32),
        token_atom_count=np.asarray([1, 1, 1], dtype=np.int32),
        token_frame_atoms=np.zeros((3, 3), dtype=np.int32),
        token_frame_valid=np.asarray([False, False, False], dtype=np.bool_),
        token_lm_pos=np.asarray([-1, 1, 2], dtype=np.int32),
        atom_coords=np.zeros((3, 3), dtype=np.float32),
        atom_resolved=np.ones(3, dtype=np.bool_),
        atom_plddt=np.ones(3, dtype=np.float32),
        atom_element=np.asarray([6, 6, 6], dtype=np.uint8),
        atom_charge=np.zeros(3, dtype=np.int8),
        atom_name_chars=np.zeros((3, 4), dtype=np.uint8),
        atom_ref_pos=np.zeros((3, 3), dtype=np.float32),
        atom_ref_space_uid=np.asarray([0, 1, 2], dtype=np.int32),
        token_bonds_src=np.zeros(0, dtype=np.int32),
        token_bonds_dst=np.zeros(0, dtype=np.int32),
        atom_bonds_src=np.zeros(0, dtype=np.int32),
        atom_bonds_dst=np.zeros(0, dtype=np.int32),
        chains=[
            ChainInfo("L", int(MolType.LIGAND), ""),
            ChainInfo("A", int(MolType.PROTEIN), "AA"),
        ],
    )
    f = featurize_complex(c).features
    assert f.lm_input_ids.shape == (1, 4)
    assert f.lm_rows.tolist() == [[0, 0, 0]]
    assert f.lm_positions.tolist() == [[0, 1, 2]]
    assert f.mol_type.tolist() == [
        [int(MolType.LIGAND), int(MolType.PROTEIN), int(MolType.PROTEIN)]
    ]


def test_center_atom_idx_and_sym_groups_populated(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    ex = featurize_complex(parsed("1crn"))
    assert ex.features.center_atom_idx.shape == (1, 46)
    assert ex.features.center_atom_idx[0, 0].item() == 1  # THR CA
    assert ex.targets.homomer_refs == [None]
    assert ex.targets.sym_groups == [None]

    c = _rna_ligand_complex()
    ex_lig = featurize_complex(c)
    assert ex_lig.features.center_atom_idx.tolist() == [[0, 3, 4]]

    c_sym = dataclasses.replace(
        c,
        sym_atom_groups=np.asarray([3, 4, 4, 3], dtype=np.int32),
        sym_group_offsets=np.asarray([0, 2, 2], dtype=np.int32),
    )
    ex_sym = featurize_complex(c_sym)
    assert len(ex_sym.targets.sym_groups) == 1 and ex_sym.targets.sym_groups[0] is not None
    sym_atoms, sym_offsets = ex_sym.targets.sym_groups[0]
    assert sym_atoms.dtype == torch.int32 and sym_atoms.tolist() == [3, 4, 4, 3]
    assert sym_offsets.dtype == torch.int32 and sym_offsets.tolist() == [0, 2, 2]


def test_build_homomer_reference_maps_asymmetric_crops_across_uncropped_copies(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    from oplm.fold.data.collate import collate_examples

    hhb = parsed("4hhb")
    tok_a = hhb.chain_tokens(0)[:10]  # residues 0..9 of copy 0
    tok_c = hhb.chain_tokens(2)[5:18]  # residues 5..17 of copy 1 (asymmetric)
    cropped = hhb.select_tokens(np.concatenate([tok_a, tok_c]))
    ex = featurize_complex(cropped, full_complex=hhb)
    ref = ex.targets.homomer_refs[0]
    assert ref is not None and len(ref.chains) == 2
    c0, c1 = ref.chains
    assert (c0.entity_id, c0.num_copies, c0.orig_copy) == (0, 2, 0)
    assert (c1.entity_id, c1.num_copies, c1.orig_copy) == (0, 2, 1)
    torch.testing.assert_close(c0.copy_coords[0], ex.targets.coords[0, c0.crop_atom_indices])
    torch.testing.assert_close(c1.copy_coords[1], ex.targets.coords[0, c1.crop_atom_indices])
    assert not torch.allclose(c0.copy_coords[0], c0.copy_coords[1])
    assert c0.copy_coords.dtype == torch.float32
    assert c0.copy_resolved.dtype == torch.bool
    assert c0.copy_plddt.dtype == torch.float32
    assert c0.crop_atom_indices.dtype == torch.long

    batch = collate_examples([ex, featurize_complex(parsed("1crn"))], crop_size=64)
    assert batch.targets.homomer_refs[0] is not None and batch.targets.homomer_refs[1] is None
    assert batch.features.center_atom_idx.shape == (2, 64)
    assert batch.features.center_atom_idx[0, 23:].eq(0).all()
    moved = batch.to("cpu")
    assert moved.targets.homomer_refs[0] is not None


def test_build_homomer_reference_returns_none_when_no_repeated_crop_chains(
    parsed: Callable[[str], MolecularComplex],
) -> None:
    from oplm.fold.permutation import build_homomer_reference

    crn = parsed("1crn")
    assert build_homomer_reference(crn, crn) is None

    # Crop only an entity with a single copy in full_complex -> None.
    hhb = parsed("4hhb")
    ent0 = np.flatnonzero(hhb.token_entity_id == 0)
    ent1 = np.flatnonzero(hhb.token_entity_id == 1)
    single_copy = hhb.select_tokens(np.concatenate([ent0[:5], hhb.chain_tokens(1)[:5]]))
    # Construct full_complex where entity 1 has only 1 chain and entity 0 has 2 chains.
    hhb_mixed = hhb.select_tokens(np.concatenate([ent0, hhb.chain_tokens(1)]))
    assert ent1.size > 0
    only_unique_ent = hhb_mixed.select_tokens(hhb_mixed.chain_tokens(1)[:5])
    assert build_homomer_reference(only_unique_ent, hhb_mixed) is None
    assert featurize_complex(single_copy, full_complex=single_copy).targets.homomer_refs == [None]


def test_build_homomer_reference_multitoken_ligand_and_missing_atoms() -> None:
    from oplm.fold.data.vocab import encode_atom_name
    from oplm.fold.permutation import build_homomer_reference

    # Two copies of a 2-token ligand sharing residue_index=0 with zeroed atom names.
    # Copy 0 has 2 tokens (atoms 0, 1); copy 1 has 2 tokens (atoms 2, 3) with distinct coords.
    lig2 = MolecularComplex(
        id="lig2",
        is_distillation=False,
        token_res_type=np.asarray([UNK_RES_TYPE] * 4, dtype=np.int8),
        token_mol_type=np.asarray([MolType.LIGAND] * 4, dtype=np.int8),
        token_asym_id=np.asarray([0, 0, 1, 1], dtype=np.int32),
        token_entity_id=np.asarray([0, 0, 0, 0], dtype=np.int32),
        token_sym_id=np.asarray([0, 0, 1, 1], dtype=np.int32),
        token_residue_index=np.asarray([0, 0, 0, 0], dtype=np.int32),
        token_center_atom=np.asarray([0, 1, 2, 3], dtype=np.int32),
        token_rep_atom=np.asarray([0, 1, 2, 3], dtype=np.int32),
        token_atom_start=np.asarray([0, 1, 2, 3], dtype=np.int32),
        token_atom_count=np.asarray([1, 1, 1, 1], dtype=np.int32),
        token_frame_atoms=np.zeros((4, 3), dtype=np.int32),
        token_frame_valid=np.zeros(4, dtype=np.bool_),
        token_lm_pos=np.full(4, -1, dtype=np.int32),
        atom_coords=np.asarray(
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
        atom_resolved=np.ones(4, dtype=np.bool_),
        atom_plddt=np.asarray([0.9, 0.8, 0.7, 0.6], dtype=np.float32),
        atom_element=np.asarray([6, 8, 6, 8], dtype=np.uint8),
        atom_charge=np.zeros(4, dtype=np.int8),
        atom_name_chars=np.zeros((4, 4), dtype=np.uint8),
        atom_ref_pos=np.zeros((4, 3), dtype=np.float32),
        atom_ref_space_uid=np.asarray([0, 0, 1, 1], dtype=np.int32),
        token_bonds_src=np.zeros(0, dtype=np.int32),
        token_bonds_dst=np.zeros(0, dtype=np.int32),
        atom_bonds_src=np.zeros(0, dtype=np.int32),
        atom_bonds_dst=np.zeros(0, dtype=np.int32),
        chains=[
            ChainInfo("L1", int(MolType.LIGAND), ""),
            ChainInfo("L2", int(MolType.LIGAND), ""),
        ],
    )
    ref = build_homomer_reference(lig2, lig2)
    assert ref is not None and len(ref.chains) == 2
    torch.testing.assert_close(
        ref.chains[0].copy_coords[0],
        torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
    )
    torch.testing.assert_close(
        ref.chains[0].copy_coords[1],
        torch.tensor([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
    )
    torch.testing.assert_close(ref.chains[0].copy_plddt[1], torch.tensor([0.7, 0.6]))

    # Non-zero distinct names match even when copy 1 omits an atom and reorders the rest.
    named = MolecularComplex(
        id="named",
        is_distillation=False,
        token_res_type=np.asarray([2, 2], dtype=np.int8),
        token_mol_type=np.asarray([MolType.PROTEIN, MolType.PROTEIN], dtype=np.int8),
        token_asym_id=np.asarray([0, 1], dtype=np.int32),
        token_entity_id=np.asarray([0, 0], dtype=np.int32),
        token_sym_id=np.asarray([0, 1], dtype=np.int32),
        token_residue_index=np.asarray([0, 0], dtype=np.int32),
        token_center_atom=np.asarray([1, 3], dtype=np.int32),
        token_rep_atom=np.asarray([1, 3], dtype=np.int32),
        token_atom_start=np.asarray([0, 3], dtype=np.int32),
        token_atom_count=np.asarray([3, 2], dtype=np.int32),
        token_frame_atoms=np.zeros((2, 3), dtype=np.int32),
        token_frame_valid=np.zeros(2, dtype=np.bool_),
        token_lm_pos=np.asarray([1, 1], dtype=np.int32),
        atom_coords=np.asarray(
            [
                [1.0, 0.0, 0.0],  # copy 0: N
                [2.0, 0.0, 0.0],  # copy 0: CA
                [3.0, 0.0, 0.0],  # copy 0: C
                [30.0, 0.0, 0.0],  # copy 1: C (reordered, missing N)
                [20.0, 0.0, 0.0],  # copy 1: CA
            ],
            dtype=np.float32,
        ),
        atom_resolved=np.ones(5, dtype=np.bool_),
        atom_plddt=np.asarray([0.9, 0.8, 0.7, 0.5, 0.4], dtype=np.float32),
        atom_element=np.asarray([7, 6, 6, 6, 6], dtype=np.uint8),
        atom_charge=np.zeros(5, dtype=np.int8),
        atom_name_chars=np.asarray(
            [
                encode_atom_name("N"),
                encode_atom_name("CA"),
                encode_atom_name("C"),
                encode_atom_name("C"),
                encode_atom_name("CA"),
            ],
            dtype=np.uint8,
        ),
        atom_ref_pos=np.zeros((5, 3), dtype=np.float32),
        atom_ref_space_uid=np.asarray([0, 0, 0, 1, 1], dtype=np.int32),
        token_bonds_src=np.zeros(0, dtype=np.int32),
        token_bonds_dst=np.zeros(0, dtype=np.int32),
        atom_bonds_src=np.zeros(0, dtype=np.int32),
        atom_bonds_dst=np.zeros(0, dtype=np.int32),
        chains=[
            ChainInfo("A", int(MolType.PROTEIN), "A"),
            ChainInfo("B", int(MolType.PROTEIN), "A"),
        ],
    )
    ref_named = build_homomer_reference(named, named)
    assert ref_named is not None
    c0 = ref_named.chains[0]
    assert c0.copy_resolved[1].tolist() == [False, True, True]
    torch.testing.assert_close(
        c0.copy_coords[1],
        torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]]),
    )
    torch.testing.assert_close(c0.copy_plddt[1], torch.tensor([0.0, 0.4, 0.5]))

    # Missing whole residue in copy 1 stays unresolved/zeroed.
    cropped_copy0 = named.select_tokens(np.asarray([0], dtype=np.int64))
    ref_partial = build_homomer_reference(cropped_copy0, named)
    assert ref_partial is not None and len(ref_partial.chains) == 1
    assert ref_partial.chains[0].orig_copy == 0
    assert ref_partial.chains[0].num_copies == 2
    assert ref_partial.chains[0].copy_resolved[1].tolist() == [False, True, True]

    # Partial slice of an unnamed multi-token residue must raise ValueError instead of aliasing.
    partial_unnamed = lig2.select_tokens(np.asarray([1], dtype=np.int64))
    with pytest.raises(ValueError, match="partially sliced residue 0"):
        build_homomer_reference(partial_unnamed, lig2)

    # Partial slice of a named multi-token modified residue matches by atom name across copies.
    named_multi = MolecularComplex(
        id="named_multi",
        is_distillation=False,
        token_res_type=np.asarray([UNK_RES_TYPE] * 6, dtype=np.int8),
        token_mol_type=np.asarray([MolType.PROTEIN] * 6, dtype=np.int8),
        token_asym_id=np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int32),
        token_entity_id=np.asarray([0] * 6, dtype=np.int32),
        token_sym_id=np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int32),
        token_residue_index=np.asarray([0] * 6, dtype=np.int32),
        token_center_atom=np.arange(6, dtype=np.int32),
        token_rep_atom=np.arange(6, dtype=np.int32),
        token_atom_start=np.arange(6, dtype=np.int32),
        token_atom_count=np.ones(6, dtype=np.int32),
        token_frame_atoms=np.zeros((6, 3), dtype=np.int32),
        token_frame_valid=np.zeros(6, dtype=np.bool_),
        token_lm_pos=np.ones(6, dtype=np.int32),
        atom_coords=np.asarray(
            [
                [1.0, 0.0, 0.0],  # copy 0: N
                [2.0, 0.0, 0.0],  # copy 0: CA
                [3.0, 0.0, 0.0],  # copy 0: C
                [30.0, 0.0, 0.0],  # copy 1: C
                [20.0, 0.0, 0.0],  # copy 1: CA
                [10.0, 0.0, 0.0],  # copy 1: N
            ],
            dtype=np.float32,
        ),
        atom_resolved=np.ones(6, dtype=np.bool_),
        atom_plddt=np.asarray([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], dtype=np.float32),
        atom_element=np.asarray([7, 6, 6, 6, 6, 7], dtype=np.uint8),
        atom_charge=np.zeros(6, dtype=np.int8),
        atom_name_chars=np.asarray(
            [
                encode_atom_name("N"),
                encode_atom_name("CA"),
                encode_atom_name("C"),
                encode_atom_name("C"),
                encode_atom_name("CA"),
                encode_atom_name("N"),
            ],
            dtype=np.uint8,
        ),
        atom_ref_pos=np.zeros((6, 3), dtype=np.float32),
        atom_ref_space_uid=np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int32),
        token_bonds_src=np.zeros(0, dtype=np.int32),
        token_bonds_dst=np.zeros(0, dtype=np.int32),
        atom_bonds_src=np.zeros(0, dtype=np.int32),
        atom_bonds_dst=np.zeros(0, dtype=np.int32),
        chains=[
            ChainInfo("A", int(MolType.PROTEIN), "X"),
            ChainInfo("B", int(MolType.PROTEIN), "X"),
        ],
    )
    partial_named = named_multi.select_tokens(np.asarray([1], dtype=np.int64))
    ref_pn = build_homomer_reference(partial_named, named_multi)
    assert ref_pn is not None and len(ref_pn.chains) == 1
    assert ref_pn.chains[0].copy_resolved.tolist() == [[True], [True]]
    torch.testing.assert_close(
        ref_pn.chains[0].copy_coords,
        torch.tensor([[[2.0, 0.0, 0.0]], [[20.0, 0.0, 0.0]]]),
    )

    # Cross-mode guard: copy 1 lacks valid names while copy 0 is named -> leave copy 1 unresolved.
    cross_mode = dataclasses.replace(
        named,
        atom_name_chars=np.asarray(
            [
                encode_atom_name("N"),
                encode_atom_name("CA"),
                encode_atom_name("C"),
                (0, 0, 0, 0),
                (0, 0, 0, 0),
            ],
            dtype=np.uint8,
        ),
    )
    crop_named_only = cross_mode.select_tokens(np.asarray([0], dtype=np.int64))
    ref_cm = build_homomer_reference(crop_named_only, cross_mode)
    assert ref_cm is not None
    assert ref_cm.chains[0].copy_resolved[0].tolist() == [True, True, True]
    assert ref_cm.chains[0].copy_resolved[1].tolist() == [False, False, False]
    assert torch.equal(ref_cm.chains[0].copy_coords[1], torch.zeros(3, 3))
    assert torch.equal(ref_cm.chains[0].copy_plddt[1], torch.zeros(3))
