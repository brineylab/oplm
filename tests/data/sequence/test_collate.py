"""Tests for the pad/tokenize primitive and the MLM collator (Phase 4).

Covers the batch contract, fixed-``k`` Gumbel-top-k selection, the BERT 80/10/10
replacement split, RoBERTa-dynamic vs. evaluation-deterministic behavior, and the
optional per-residue weighted-masking path (docs/data.md, Masking).

Sequences are real human proteins (standard amino acids only) so masked-position
ids always fall inside the canonical AA block; weighted-masking tests construct
synthetic per-residue weight vectors, which are a derived feature column rather
than biological data.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

import oplm.data.sequence.collate as collate_mod
from oplm.data.sequence.collate import (
    MLMCollator,
    RowFiller,
    first_fit,
    token_length,
    tokenize_and_pad,
)
from oplm.data.tokenizer import (
    canonical_amino_acid_ids,
    get_tokenizer,
    mask_token_id,
    non_maskable_ids,
)

# Real protein sequences (standard AAs only) of varied length.
_SEQUENCES = [
    "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP",  # p53 fragment, 60
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",  # ubiquitin, 76
    "GIVEQCCTSICSLYQLENYCN",  # insulin A chain, 21
    "FVNQHLCGSHLVEALYLVCGERGFFYTPKT",  # insulin B chain, 30
]
_MASK_PROB = 0.15
_MAX_LENGTH = 128


def _batch(sequences: list[str]) -> list[dict[str, object]]:
    """Wrap raw sequences as dataset-style row dicts."""
    return [{"sequence_id": str(i), "sequence": s} for i, s in enumerate(sequences)]


def _expected_k(n_eligible: int, mask_prob: float = _MASK_PROB) -> int:
    """``k = round(mask_prob * n_eligible)`` — the per-row masked count."""
    return int(round(mask_prob * n_eligible))


@pytest.fixture(scope="module")
def tokenizer():  # noqa: ANN201 - pytest fixture
    """The canonical tokenizer (shared, read-only)."""
    return get_tokenizer()


# --------------------------------------------------------------------------- #
# tokenize_and_pad primitive
# --------------------------------------------------------------------------- #


def test_primitive_keys_shapes_dtypes(tokenizer) -> None:
    """The primitive returns exactly input_ids/attention_mask as (B,T) long."""
    out = tokenize_and_pad(_batch(_SEQUENCES), tokenizer, _MAX_LENGTH)
    assert set(out) == {"input_ids", "attention_mask"}
    b, t = out["input_ids"].shape
    assert b == len(_SEQUENCES)
    assert out["attention_mask"].shape == (b, t)
    assert out["input_ids"].dtype == torch.long
    assert out["attention_mask"].dtype == torch.long


def test_primitive_accepts_raw_strings(tokenizer) -> None:
    """A ``list[str]`` is accepted equivalently to row dicts."""
    from_dicts = tokenize_and_pad(_batch(_SEQUENCES), tokenizer, _MAX_LENGTH)
    from_strs = tokenize_and_pad(_SEQUENCES, tokenizer, _MAX_LENGTH)
    assert torch.equal(from_dicts["input_ids"], from_strs["input_ids"])


def test_primitive_truncates_to_max_length(tokenizer) -> None:
    """Sequences longer than ``max_length - 2`` are clipped before tokenizing."""
    long_seq = "A" * 500
    out = tokenize_and_pad([long_seq], tokenizer, max_length=64)
    assert out["input_ids"].shape[1] == 64  # <cls> + 62 residues + <eos>


def test_primitive_padding_matches_attention_mask(tokenizer) -> None:
    """Padding positions (id == pad) are exactly the zero attention-mask cells."""
    out = tokenize_and_pad(_batch(_SEQUENCES), tokenizer, _MAX_LENGTH)
    pad_id = tokenizer.pad_token_id
    is_pad = out["input_ids"] == pad_id
    assert torch.equal(is_pad, out["attention_mask"] == 0)


def test_primitive_optional_weights(tokenizer) -> None:
    """Supplying ``weights`` adds an aligned ``masking_weights`` (B,T) float tensor."""
    seqs = ["MEEP", "AC"]
    weights = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0]]
    out = tokenize_and_pad(seqs, tokenizer, _MAX_LENGTH, weights=weights)
    assert "masking_weights" in out
    mw = out["masking_weights"]
    assert mw.dtype == torch.float32
    assert mw.shape == out["input_ids"].shape
    # cls/eos/pad → 0.0; residues carry their weights.
    assert mw[0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 0.0]
    assert mw[1].tolist() == [0.0, 5.0, 6.0, 0.0, 0.0, 0.0]


# --------------------------------------------------------------------------- #
# Batch contract
# --------------------------------------------------------------------------- #


def test_batch_contract(tokenizer) -> None:
    """MLM batch has exactly the three documented keys, shapes, and dtypes."""
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, mask_prob=_MASK_PROB)
    out = collator(_batch(_SEQUENCES))
    assert set(out) == {"input_ids", "attention_mask", "labels"}
    b, t = out["input_ids"].shape
    assert b == len(_SEQUENCES)
    assert t <= _MAX_LENGTH
    for key in ("input_ids", "attention_mask", "labels"):
        assert out[key].shape == (b, t)
        assert out[key].dtype == torch.long
    # attention_mask still reflects padding.
    assert torch.equal(out["attention_mask"] == 0, out["input_ids"] == tokenizer.pad_token_id)


def test_no_masking_weights_key_emitted(tokenizer) -> None:
    """Even under weighted masking, masking_weights is consumed, not emitted."""
    weights = [[1.0] * len(s) for s in _SEQUENCES]
    batch = [
        {**row, "masking_weights": w} for row, w in zip(_batch(_SEQUENCES), weights, strict=True)
    ]
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, weighted_masking=True)
    out = collator(batch)
    assert "masking_weights" not in out


def test_keep_sequence_ids_off_by_default(tokenizer) -> None:
    """Without keep_sequence_ids, the batch dict has no sequence_ids key."""
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH)
    out = collator(_batch(_SEQUENCES))
    assert "sequence_ids" not in out


def test_keep_sequence_ids_surfaces_ids_in_row_order(tokenizer) -> None:
    """keep_sequence_ids=True adds a plain list of each row's sequence_id, in order."""
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, keep_sequence_ids=True)
    batch = _batch(_SEQUENCES)
    out = collator(batch)
    assert out["sequence_ids"] == [row["sequence_id"] for row in batch]
    assert isinstance(out["sequence_ids"], list)


def test_keep_sequence_ids_raises_on_raw_string_batch(tokenizer) -> None:
    """A raw-str batch item carries no id, so keep_sequence_ids=True raises."""
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, keep_sequence_ids=True)
    with pytest.raises(KeyError):
        collator(_SEQUENCES)


# --------------------------------------------------------------------------- #
# Fixed-k selection
# --------------------------------------------------------------------------- #


def test_fixed_k_per_row(tokenizer) -> None:
    """Exactly ``k = round(mask_prob * n_eligible)`` positions are masked per row."""
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, mask_prob=_MASK_PROB)
    out = collator(_batch(_SEQUENCES))
    # Eligibility is a property of the *pre-mask* ids; recomputing it from the
    # masked output would miscount (replaced <mask> tokens read as non-eligible).
    clean = tokenize_and_pad(_batch(_SEQUENCES), tokenizer, _MAX_LENGTH)
    nm = torch.tensor(sorted(non_maskable_ids(tokenizer)))
    for row in range(out["input_ids"].shape[0]):
        eligible = (clean["attention_mask"][row] == 1) & ~torch.isin(clean["input_ids"][row], nm)
        # labels mark masked positions; original ids recovered from labels.
        masked = out["labels"][row] != -100
        assert int(masked.sum()) == _expected_k(int(eligible.sum()))


def test_specials_and_pad_never_masked(tokenizer) -> None:
    """No special or padding position is ever selected as a target."""
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, mask_prob=0.5)
    nm = torch.tensor(sorted(non_maskable_ids(tokenizer)))
    for _ in range(20):
        out = collator(_batch(_SEQUENCES))
        masked = out["labels"] != -100
        # A masked label position must be a real, non-special original token.
        assert not torch.isin(out["labels"][masked], nm).any()
        assert (out["attention_mask"][masked] == 1).all()


def test_labels_minus_100_off_masked(tokenizer) -> None:
    """``labels`` is the original id at masked positions and -100 everywhere else."""
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, mask_prob=_MASK_PROB)
    # Reconstruct the pre-mask ids from a deterministic, unmasked tokenization.
    clean = tokenize_and_pad(_batch(_SEQUENCES), tokenizer, _MAX_LENGTH)["input_ids"]
    out = collator(_batch(_SEQUENCES))
    masked = out["labels"] != -100
    assert torch.equal(out["labels"][masked], clean[masked])
    assert (out["labels"][~masked] == -100).all()


# --------------------------------------------------------------------------- #
# 80/10/10 replacement split
# --------------------------------------------------------------------------- #


def test_replacement_split_proportions(tokenizer) -> None:
    """Over many batches, masked tokens split ~80/10/10 (mask/random/keep)."""
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, mask_prob=0.5, deterministic=False)
    mask_id = mask_token_id(tokenizer)
    n_mask = n_random = n_keep = 0
    clean = tokenize_and_pad(_batch(_SEQUENCES), tokenizer, _MAX_LENGTH)["input_ids"]
    for _ in range(200):
        out = collator(_batch(_SEQUENCES))
        masked = out["labels"] != -100
        ids = out["input_ids"][masked]
        original = clean[masked]
        n_mask += int((ids == mask_id).sum())
        kept = ids == original
        n_keep += int(kept.sum())
        n_random += int(((ids != mask_id) & ~kept).sum())
    total = n_mask + n_random + n_keep
    # Generous tolerances: random draws occasionally reproduce the original id,
    # inflating "keep" by ~1/20 of the random bucket.
    assert abs(n_mask / total - 0.8) < 0.03
    assert abs(n_random / total - 0.1) < 0.03
    assert abs(n_keep / total - 0.1) < 0.03


def test_random_replacements_are_canonical(tokenizer) -> None:
    """Every non-mask, non-kept masked token is a canonical amino-acid id."""
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, mask_prob=0.5)
    mask_id = mask_token_id(tokenizer)
    canonical = set(canonical_amino_acid_ids(tokenizer).tolist())
    for _ in range(50):
        out = collator(_batch(_SEQUENCES))
        masked = out["labels"] != -100
        ids = out["input_ids"][masked]
        # Drop <mask> tokens; the rest (random or kept) must be canonical AAs,
        # since the source sequences are standard AAs.
        non_mask = ids[ids != mask_id]
        assert set(non_mask.tolist()) <= canonical


# --------------------------------------------------------------------------- #
# Dynamic (RoBERTa) vs. deterministic (eval)
# --------------------------------------------------------------------------- #


def test_dynamic_masks_vary(tokenizer) -> None:
    """With ``deterministic=False`` the same sequence is masked differently."""
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, mask_prob=_MASK_PROB)
    seq_batch = _batch([_SEQUENCES[1]])  # one long sequence
    seen = set()
    for _ in range(10):
        out = collator(seq_batch)
        seen.add(tuple((out["labels"][0] != -100).nonzero().flatten().tolist()))
    assert len(seen) > 1  # masks are not frozen across calls


def _row_masks(out: dict, n: int) -> list[tuple[list[int], list[int]]]:
    """Each row's (input_ids, labels) over its real tokens, padding stripped."""
    lengths = out["attention_mask"].sum(1).tolist()
    return [
        (out["input_ids"][i, : lengths[i]].tolist(), out["labels"][i, : lengths[i]].tolist())
        for i in range(n)
    ]


def test_deterministic_mask_depends_only_on_the_sequence(tokenizer) -> None:
    """A row's eval mask is the same whatever batch it lands in (#122).

    Eval rows are striped over GPUs and DataLoader workers, so the batch a sequence
    lands in, its position there and the batch's padded width all change with the
    GPU count. None of them may change the mask.
    """
    kwargs = dict(max_length=_MAX_LENGTH, deterministic=True, seed=7)
    whole = MLMCollator(tokenizer, **kwargs)(_batch(_SEQUENCES))
    expected = _row_masks(whole, len(_SEQUENCES))

    split = MLMCollator(tokenizer, **kwargs)  # one collator, several calls (a worker)
    singles = [_row_masks(split(_batch([seq])), 1)[0] for seq in _SEQUENCES]
    assert singles == expected

    reversed_out = MLMCollator(tokenizer, **kwargs, pad_to_multiple_of=8)(
        _batch(_SEQUENCES[::-1])
    )
    assert _row_masks(reversed_out, len(_SEQUENCES))[::-1] == expected


def test_deterministic_mask_changes_with_seed(tokenizer) -> None:
    """The seed still picks the masks: two seeds mask the same batch differently."""
    a = MLMCollator(tokenizer, max_length=_MAX_LENGTH, deterministic=True, seed=7)
    b = MLMCollator(tokenizer, max_length=_MAX_LENGTH, deterministic=True, seed=8)
    assert not torch.equal(a(_batch(_SEQUENCES))["labels"], b(_batch(_SEQUENCES))["labels"])


def test_deterministic_leaves_global_rng_untouched(tokenizer) -> None:
    """Deterministic masking does not disturb the global torch RNG."""
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, deterministic=True, seed=0)
    before = torch.random.get_rng_state()
    collator(_batch(_SEQUENCES))
    assert torch.equal(before, torch.random.get_rng_state())


# --------------------------------------------------------------------------- #
# Weighted masking
# --------------------------------------------------------------------------- #


def _weighted_batch(seq: str, weights: list[float]) -> list[dict[str, object]]:
    """A one-row batch carrying an explicit ``masking_weights`` vector."""
    return [{"sequence_id": "w", "sequence": seq, "masking_weights": weights}]


def test_weighted_keeps_fixed_count(tokenizer) -> None:
    """Weighted selection still masks exactly ``k`` positions."""
    seq = _SEQUENCES[0]
    weights = [1.0 + (i % 5) for i in range(len(seq))]
    collator = MLMCollator(
        tokenizer, max_length=_MAX_LENGTH, mask_prob=_MASK_PROB, weighted_masking=True
    )
    out = collator(_weighted_batch(seq, weights))
    assert int((out["labels"][0] != -100).sum()) == _expected_k(len(seq))


def test_weighted_inclusion_proportional_to_weight(tokenizer) -> None:
    """For ``k=1``, P(position selected) ∝ weight (exact Gumbel-max categorical)."""
    seq = "ACDEFGHIKL"  # 10 residues -> k = round(0.1 * 10) = 1
    weights = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0]
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, mask_prob=0.1, weighted_masking=True)
    counts = torch.zeros(len(seq))
    trials = 6000
    for _ in range(trials):
        out = collator(_weighted_batch(seq, weights))
        idx = (out["labels"][0] != -100).nonzero().flatten()
        assert idx.numel() == 1  # k = 1
        counts[int(idx) - 1] += 1  # token pos -> residue index
    freq = counts / trials
    expected = torch.tensor(weights) / sum(weights)
    # Monotone in weight and proportional (within sampling noise).
    assert torch.all(freq[2:] >= freq[:1])  # higher-weight residues masked more often
    assert torch.allclose(freq, expected, atol=0.02)


def test_weighted_scale_invariance(tokenizer) -> None:
    """Scaling all weights by a constant does not change the selection."""
    seq = _SEQUENCES[2]
    weights = [1.0 + (i % 4) for i in range(len(seq))]
    base = MLMCollator(
        tokenizer, max_length=_MAX_LENGTH, weighted_masking=True, deterministic=True, seed=3
    )
    scaled = MLMCollator(
        tokenizer, max_length=_MAX_LENGTH, weighted_masking=True, deterministic=True, seed=3
    )
    out_base = base(_weighted_batch(seq, weights))
    out_scaled = scaled(_weighted_batch(seq, [w * 17.0 for w in weights]))
    masked_base = out_base["labels"][0] != -100
    masked_scaled = out_scaled["labels"][0] != -100
    assert torch.equal(masked_base, masked_scaled)


def test_weighted_zero_weight_never_masked(tokenizer) -> None:
    """Zero-weight residues are never selected."""
    seq = _SEQUENCES[3]
    weights = [0.0] * len(seq)
    for i in (2, 7, 11):
        weights[i] = 1.0
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, mask_prob=0.5, weighted_masking=True)
    allowed = {i + 1 for i in (2, 7, 11)}  # residue index -> token position
    masked_positions: set[int] = set()
    for _ in range(50):
        out = collator(_weighted_batch(seq, weights))
        masked_positions.update((out["labels"][0] != -100).nonzero().flatten().tolist())
    assert masked_positions <= allowed


def test_weighted_positive_fewer_than_k_masks_all_positive(tokenizer) -> None:
    """When positive-weight positions < k, all of them (and only them) are masked."""
    seq = _SEQUENCES[0]  # len 60 -> k = round(0.5 * 60) = 30
    weights = [0.0] * len(seq)
    positive = {3, 10, 25, 40}  # only 4 positive positions, far below k
    for i in positive:
        weights[i] = 1.0
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, mask_prob=0.5, weighted_masking=True)
    out = collator(_weighted_batch(seq, weights))
    masked = set((out["labels"][0] != -100).nonzero().flatten().tolist())
    assert masked == {i + 1 for i in positive}


def test_weighted_masking_false_ignores_column(tokenizer) -> None:
    """With ``weighted_masking=False`` a present weight column is ignored."""
    seq = _SEQUENCES[2]
    weights = [0.0] * len(seq)
    weights[0] = 1.0  # would pin masking to one position if honored
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, mask_prob=0.5, weighted_masking=False)
    masked_positions: set[int] = set()
    for _ in range(30):
        out = collator(_weighted_batch(seq, weights))
        masked_positions.update((out["labels"][0] != -100).nonzero().flatten().tolist())
    # Uniform masking reaches many positions, not just the single positive weight.
    assert len(masked_positions) > 1


def test_weighted_absent_column_warns_once_and_uniform(
    tokenizer, caplog: pytest.LogCaptureFixture
) -> None:
    """Weighted masking with no weight column warns once and falls back to uniform."""
    collator = MLMCollator(
        tokenizer, max_length=_MAX_LENGTH, mask_prob=_MASK_PROB, weighted_masking=True
    )
    # Rows carry no masking_weights at all (column entirely absent).
    batch = _batch(_SEQUENCES)
    with caplog.at_level("WARNING"):
        out_first = collator(batch)
        collator(batch)
    warnings = [r for r in caplog.records if "masking_weights" in r.getMessage()]
    assert len(warnings) == 1  # warned once, not per batch
    # Still produces a valid fixed-k masked batch (uniform fallback). Eligibility
    # is read from the clean (pre-mask) tokenization to avoid miscounting <mask>.
    clean = tokenize_and_pad(batch, tokenizer, _MAX_LENGTH)
    nm = torch.tensor(sorted(non_maskable_ids(tokenizer)))
    eligible = (clean["attention_mask"][0] == 1) & ~torch.isin(clean["input_ids"][0], nm)
    masked = out_first["labels"][0] != -100
    assert int(masked.sum()) == _expected_k(int(eligible.sum()))


def test_weighted_length_mismatch_raises(tokenizer) -> None:
    """A weight vector whose length disagrees with the sequence is an error."""
    seq = _SEQUENCES[2]
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, weighted_masking=True)
    with pytest.raises(ValueError, match="disagrees with"):
        collator(_weighted_batch(seq, [1.0, 2.0]))  # too short


# --------------------------------------------------------------------------- #
# Construction validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("mask_token_prob", "random_token_prob"),
    [(1.2, 0.0), (0.0, -0.1), (0.7, 0.5)],
)
def test_invalid_probabilities_raise(tokenizer, mask_token_prob, random_token_prob) -> None:
    """Out-of-range or summing-over-one probabilities are rejected at construction."""
    with pytest.raises(ValueError):
        MLMCollator(
            tokenizer,
            mask_token_prob=mask_token_prob,
            random_token_prob=random_token_prob,
        )


# --------------------------------------------------------------------------- #
# pad_to_multiple_of
# --------------------------------------------------------------------------- #


def test_primitive_pad_to_multiple_of(tokenizer) -> None:
    """With pad_to_multiple_of=16, T is divisible by 16 and >= longest unpadded member."""
    multiple = 16
    out_unpadded = tokenize_and_pad(_batch(_SEQUENCES), tokenizer, _MAX_LENGTH)
    longest_unpadded = int(out_unpadded["input_ids"].shape[1])

    out = tokenize_and_pad(_batch(_SEQUENCES), tokenizer, _MAX_LENGTH, pad_to_multiple_of=multiple)
    t = out["input_ids"].shape[1]
    assert t % multiple == 0, f"T={t} is not divisible by {multiple}"
    assert t >= longest_unpadded, f"T={t} is shorter than unpadded longest {longest_unpadded}"


def test_primitive_pad_to_multiple_all_keys_share_t(tokenizer) -> None:
    """input_ids, attention_mask, and masking_weights all share the same T."""
    multiple = 16
    seqs = ["MEEP", "AC"]
    weights = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0]]
    out = tokenize_and_pad(seqs, tokenizer, _MAX_LENGTH, pad_to_multiple_of=multiple, weights=weights)
    t = out["input_ids"].shape[1]
    assert t % multiple == 0
    assert out["attention_mask"].shape[1] == t
    assert out["masking_weights"].shape[1] == t


def test_primitive_pad_to_multiple_none_reproduces_batch_max(tokenizer) -> None:
    """pad_to_multiple_of=None is byte-identical to today's batch-max behavior."""
    out_none = tokenize_and_pad(_batch(_SEQUENCES), tokenizer, _MAX_LENGTH, pad_to_multiple_of=None)
    out_default = tokenize_and_pad(_batch(_SEQUENCES), tokenizer, _MAX_LENGTH)
    assert torch.equal(out_none["input_ids"], out_default["input_ids"])
    assert torch.equal(out_none["attention_mask"], out_default["attention_mask"])


@pytest.mark.parametrize("pad_to_multiple_of", [None, 8, 16])
def test_tokenize_and_pad_ascii_lut_matches_hf_tokenizer_and_bypasses_hf_call(
    tokenizer, pad_to_multiple_of: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plain ASCII sequences use the vectorized LUT fast path and stay bit-identical to HF."""
    seqs = [
        "ACDEFGHIKLMNPQRSTVWY",
        "XBUZO.-|",
        "acdefJ* 123",
        "",
        "".join(chr(c) for c in range(32, 127) if chr(c) != "<"),
    ]
    ref = tokenizer(seqs, padding=True, pad_to_multiple_of=pad_to_multiple_of, return_tensors="pt")

    hf_calls = 0
    real_call = type(tokenizer).__call__

    def _spy_call(self, *args, **kwargs):
        nonlocal hf_calls
        hf_calls += 1
        return real_call(self, *args, **kwargs)

    monkeypatch.setattr(type(tokenizer), "__call__", _spy_call)

    got = tokenize_and_pad(seqs, tokenizer, max_length=256, pad_to_multiple_of=pad_to_multiple_of)
    assert hf_calls == 0
    assert torch.equal(got["input_ids"], ref["input_ids"])
    assert torch.equal(got["attention_mask"], ref["attention_mask"])

    # Special token syntax ('<') and non-ASCII fall back cleanly to the HF tokenizer.
    for fallback_seq in ("A<mask>C", "AαC"):
        prev = hf_calls
        fb = tokenize_and_pad(
            [fallback_seq], tokenizer, max_length=64, pad_to_multiple_of=pad_to_multiple_of
        )
        assert hf_calls == prev + 1
        ref_fb = real_call(
            tokenizer,
            [fallback_seq],
            padding=True,
            pad_to_multiple_of=pad_to_multiple_of,
            return_tensors="pt",
        )
        assert torch.equal(fb["input_ids"], ref_fb["input_ids"])
        assert torch.equal(fb["attention_mask"], ref_fb["attention_mask"])


def test_collator_pad_to_multiple_of_shapes(tokenizer) -> None:
    """MLMCollator with pad_to_multiple_of=16: all output tensors share T divisible by 16."""
    multiple = 16
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, pad_to_multiple_of=multiple)
    out = collator(_batch(_SEQUENCES))
    t = out["input_ids"].shape[1]
    assert t % multiple == 0
    for key in ("input_ids", "attention_mask", "labels"):
        assert out[key].shape[1] == t, f"key={key} has shape {out[key].shape}, expected T={t}"


def test_collator_pad_to_multiple_of_with_weighted_masking(tokenizer) -> None:
    """With weighted masking + pad_to_multiple_of=16, masking_weights is consumed (not emitted);
    output tensors still share T divisible by 16."""
    multiple = 16
    weights = [[1.0] * len(s) for s in _SEQUENCES]
    batch = [
        {**row, "masking_weights": w} for row, w in zip(_batch(_SEQUENCES), weights, strict=True)
    ]
    collator = MLMCollator(
        tokenizer, max_length=_MAX_LENGTH, pad_to_multiple_of=multiple, weighted_masking=True
    )
    out = collator(batch)
    t = out["input_ids"].shape[1]
    assert t % multiple == 0
    assert "masking_weights" not in out
    for key in ("input_ids", "attention_mask", "labels"):
        assert out[key].shape[1] == t
    # Confirm masking actually fired on the weighted+pad path (not silently skipped).
    assert (out["labels"] != -100).any(), "Weighted+pad path must produce at least one masked position"


def test_collator_pad_masking_correctness(tokenizer) -> None:
    """Padded columns stay at ignore_index=-100 (labels) and real tokens have non-(-100) labels
    only at masked positions; the eligible-position contract holds on the non-pad region."""
    multiple = 16
    collator = MLMCollator(tokenizer, max_length=_MAX_LENGTH, pad_to_multiple_of=multiple)
    out = collator(_batch(_SEQUENCES))
    # Padded positions (attention_mask==0) must have labels==-100 (loss-neutral).
    pad_positions = out["attention_mask"] == 0
    assert (out["labels"][pad_positions] == -100).all(), "Padded positions must have ignore_index labels"
    # Every labeled (non-ignore_index) position must be a real, maskable token.
    # Concretely: labels != -100 implies attention_mask == 1 (real token, not pad)
    # AND the original token id (stored in labels by the collator) is not in the
    # non-maskable set (eligible for masking).
    # This catches masking leaking onto pad columns or special tokens.
    # Note: out["input_ids"] has been modified in-place (BERT 80/10/10 replacement),
    # so labels holds the original ids at masked positions — that's what we check.
    labeled = out["labels"] != -100
    non_maskable = collator._non_maskable
    original_ids_at_labeled = out["labels"][labeled]  # original token ids (not -100, not replaced)
    assert labeled.any(), "At least one position must be masked"
    assert (out["attention_mask"][labeled] == 1).all(), (
        "Labeled positions must be real tokens (attention_mask==1), not pad"
    )
    assert not torch.isin(original_ids_at_labeled, non_maskable).any(), (
        "Labeled positions must not be special/non-maskable tokens (eligible-position contract)"
    )


def test_collator_pad_to_multiple_none_matches_default(tokenizer) -> None:
    """MLMCollator(pad_to_multiple_of=None) is byte-identical to no argument."""
    collator_none = MLMCollator(
        tokenizer, max_length=_MAX_LENGTH, deterministic=True, seed=42, pad_to_multiple_of=None
    )
    collator_default = MLMCollator(
        tokenizer, max_length=_MAX_LENGTH, deterministic=True, seed=42
    )
    out_none = collator_none(_batch(_SEQUENCES))
    out_default = collator_default(_batch(_SEQUENCES))
    for key in ("input_ids", "attention_mask", "labels"):
        assert torch.equal(out_none[key], out_default[key]), f"key={key} differs"


@pytest.mark.parametrize("pad_to_multiple_of", [None, 8])
def test_packing_moves_each_masked_sequence_intact_into_fewer_rows(
    tokenizer, pad_to_multiple_of: int | None
) -> None:
    """A packed batch holds exactly the unpacked batch's masked sequences, back to back."""
    max_length = 64
    sequences = [s[: max_length - 2] for s in _SEQUENCES] * 3
    kwargs = dict(
        max_length=max_length, deterministic=True, seed=7, pad_to_multiple_of=pad_to_multiple_of
    )
    ref = MLMCollator(tokenizer, **kwargs)(_batch(sequences))
    out = MLMCollator(tokenizer, pack_sequences=True, **kwargs)(_batch(sequences))

    assert out["num_sequences"] == len(sequences)
    assert out["input_ids"].shape[0] < len(sequences)
    assert out["input_ids"].shape[1] <= max_length
    if pad_to_multiple_of:
        assert out["input_ids"].shape[1] % pad_to_multiple_of == 0
    assert torch.equal(out["attention_mask"].bool(), out["segment_ids"] > 0)

    def pieces(batch: dict, rows_are_segments: bool) -> list[tuple]:
        found = []
        for r in range(batch["input_ids"].shape[0]):
            seg = batch["segment_ids"][r] if rows_are_segments else batch["attention_mask"][r]
            for s in seg.unique().tolist():
                if s == 0:
                    continue
                cols = seg == s
                assert cols.nonzero().flatten().diff().eq(1).all()  # contiguous
                ids, labels = batch["input_ids"][r, cols], batch["labels"][r, cols]
                found.append((ids.tolist(), labels.tolist()))
        return sorted(found)

    assert pieces(out, True) == pieces(ref, False)
    pad = out["attention_mask"] == 0
    assert (out["labels"][pad] == -100).all()
    assert (out["input_ids"][pad] == tokenizer.pad_token_id).all()


def test_token_length_counts_specials_and_truncates() -> None:
    assert token_length("ACDE", 16) == 6
    assert token_length("A" * 14, 16) == 16
    assert token_length("A" * 40, 16) == 16


def test_first_fit_places_in_order_into_the_first_row_with_room() -> None:
    assert first_fit([12, 12, 4, 3], rows=2, width=16) == [0, 1, 0, 1]
    assert first_fit([16, 16], rows=2, width=16) == [0, 1]
    assert first_fit([12, 12, 7], rows=2, width=16) is None


def test_row_filler_refuses_without_placing() -> None:
    filler = RowFiller(1, 10)
    assert filler.place(6) and not filler.place(5) and filler.place(4)
    assert filler.placement == [0, 0]


def _seqs() -> list[dict[str, str]]:
    lengths = (10, 3, 12, 5, 1)
    return [
        {"sequence_id": f"s{i}", "sequence": "ACDEFGHIKLMNPQ"[:n]} for i, n in enumerate(lengths)
    ]


def test_fixed_shape_pack_is_exactly_rows_by_width(tokenizer) -> None:
    collator = MLMCollator(tokenizer, max_length=16, pack_sequences=True, pack_rows=4)
    out = collator(_seqs())
    assert out["input_ids"].shape == out["segment_ids"].shape == (4, 16)
    assert out["num_sequences"] == 5
    lengths = [token_length(s["sequence"], 16) for s in _seqs()]  # 12, 5, 14, 7, 3
    placement = first_fit(lengths, 4, 16)
    assert placement == [0, 1, 2, 1, 0]
    for row in range(4):
        expected = sum(n for n, r in zip(lengths, placement, strict=True) if r == row)
        assert int(out["attention_mask"][row].sum()) == expected


def test_fixed_shape_pack_keeps_the_unpacked_masks(tokenizer) -> None:
    kwargs = dict(max_length=16, deterministic=True, seed=3)
    plain = MLMCollator(tokenizer, **kwargs)(_seqs())
    packed = MLMCollator(tokenizer, pack_sequences=True, pack_rows=4, **kwargs)(_seqs())
    lengths = plain["attention_mask"].sum(1).tolist()
    placement = first_fit(lengths, 4, 16)
    offsets = [0] * 4
    for i, (n, row) in enumerate(zip(lengths, placement, strict=True)):
        start = offsets[row]
        for key in ("input_ids", "labels"):
            assert packed[key][row, start : start + n].tolist() == plain[key][i, :n].tolist()
        offsets[row] += n


def test_fixed_shape_pack_raises_when_sequences_do_not_fit(tokenizer) -> None:
    collator = MLMCollator(tokenizer, max_length=16, pack_sequences=True, pack_rows=1)
    with pytest.raises(ValueError, match="do not fit"):
        collator(_seqs())


def test_pack_rows_requires_pack_sequences(tokenizer) -> None:
    with pytest.raises(ValueError, match="pack_rows requires pack_sequences"):
        MLMCollator(tokenizer, max_length=16, pack_rows=2)


def test_fixed_shape_pack_checks_token_lengths(
    tokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(collate_mod, "token_length", lambda seq, width: 1)
    collator = MLMCollator(tokenizer, max_length=16, pack_sequences=True, pack_rows=4)
    with pytest.raises(ValueError, match="token_length"):
        collator(_seqs())


@pytest.mark.parametrize("pack_rows", [None, 4])
def test_packed_collator_emits_cu_seqlens_matching_segment_ids(
    tokenizer, pack_rows: int | None
) -> None:
    """Packed collator precomputes int32 cu_seqlens on CPU matching segment_cu_seqlens."""
    from oplm.model.masking import segment_cu_seqlens

    collator = MLMCollator(tokenizer, max_length=16, pack_sequences=True, pack_rows=pack_rows)
    out = collator(_seqs())
    assert "cu_seqlens" in out
    expected = segment_cu_seqlens(out["segment_ids"])
    assert out["cu_seqlens"].dtype == torch.int32
    assert torch.equal(out["cu_seqlens"], expected)


# --------------------------------------------------------------------------- #
# Teacher-logit collation and packing
# --------------------------------------------------------------------------- #


def _encode_logits(arr: np.ndarray) -> bytes:
    return np.asarray(arr, dtype="<f2").tobytes()


def test_teacher_logits_disabled_omits_keys(tokenizer) -> None:
    seq = "ACDEFGHIKLMNPQRSTVWY"
    arr = np.zeros((len(seq), 20), dtype="<f2")
    collator = MLMCollator(tokenizer, max_length=64, mask_prob=0.5, deterministic=True, seed=0)
    out = collator([{"sequence_id": "0", "sequence": seq, "teacher_logits": _encode_logits(arr)}])
    assert "teacher_logits" not in out
    assert "teacher_mask" not in out


def test_teacher_logits_preserves_exact_masks_and_alignment(tokenizer) -> None:
    seqs = ["ACDEFGHIKLMNPQRSTVWY", "MKTAYIAKQRQISFVKSHFSRQ"]
    arrays = [np.arange(len(s) * 20, dtype="<f2").reshape(len(s), 20) / 100.0 for s in seqs]
    plain_batch = _batch(seqs)
    distill_batch = [
        {"sequence_id": "0", "sequence": seqs[0], "teacher_logits": _encode_logits(arrays[0])},
        {"sequence_id": "1", "sequence": seqs[1], "teacher_logits": None},
    ]
    c_plain = MLMCollator(tokenizer, max_length=64, mask_prob=0.5, deterministic=True, seed=7)
    c_dist = MLMCollator(
        tokenizer,
        max_length=64,
        mask_prob=0.5,
        deterministic=True,
        seed=7,
        load_teacher_logits=True,
    )
    out_plain = c_plain(plain_batch)
    out_dist = c_dist(distill_batch)
    assert torch.equal(out_plain["input_ids"], out_dist["input_ids"])
    assert torch.equal(out_plain["labels"], out_dist["labels"])
    assert out_dist["teacher_logits"].dtype == torch.float16
    assert out_dist["teacher_logits"].shape == (*out_dist["labels"].shape, 20)
    assert out_dist["teacher_mask"].dtype == torch.bool
    # Row 0: only <mask>-replaced labeled positions have teacher_mask=True -> arrays[0][pos - 1]
    expected_mask0 = (out_dist["labels"][0] != -100) & (
        out_dist["input_ids"][0] == tokenizer.mask_token_id
    )
    assert torch.equal(out_dist["teacher_mask"][0], expected_mask0)
    assert expected_mask0.any()
    for pos in expected_mask0.nonzero(as_tuple=False).squeeze(-1).tolist():
        expected = torch.tensor(arrays[0][pos - 1], dtype=torch.float16)
        assert torch.equal(out_dist["teacher_logits"][0, pos], expected)
    # Row 1: teacher_logits=None -> all False
    assert not out_dist["teacher_mask"][1].any()


def test_teacher_logits_excludes_kept_and_random_positions(tokenizer) -> None:
    seq = "ACDEFGHIKLMNPQRSTVWY" * 5  # 100 residues so 80/10/10 hits all three buckets
    arr = np.ones((len(seq), 20), dtype="<f2")
    collator = MLMCollator(
        tokenizer,
        max_length=128,
        mask_prob=0.5,
        mask_token_prob=0.6,
        random_token_prob=0.2,
        deterministic=True,
        seed=11,
        load_teacher_logits=True,
    )
    out = collator([{"sequence_id": "0", "sequence": seq, "teacher_logits": _encode_logits(arr)}])
    labeled = out["labels"][0] != -100
    is_mask = labeled & (out["input_ids"][0] == tokenizer.mask_token_id)
    is_kept = labeled & (out["input_ids"][0] == out["labels"][0])
    is_rand = labeled & ~is_mask & ~is_kept
    assert is_mask.any() and is_kept.any() and is_rand.any()
    assert torch.equal(out["teacher_mask"][0], is_mask)
    assert not out["teacher_mask"][0][is_kept].any()
    assert not out["teacher_mask"][0][is_rand].any()


def test_teacher_logits_truncation_nan_noncanonical_and_memoryview(tokenizer) -> None:
    # Raw length 20 truncated to max_length-2 = 10; position 2 is X (noncanonical);
    # position 4 has NaN in channel 0 (K=2 uncomputed fold); position 6 has +inf.
    seq = "ACXEFGHIKLMNPQRSTVWY"
    arr = np.ones((len(seq), 20), dtype="<f2")
    arr[4, 0] = np.nan
    arr[6, 19] = np.inf
    raw = memoryview(arr.tobytes())
    collator = MLMCollator(
        tokenizer,
        max_length=12,
        mask_prob=1.0,
        mask_token_prob=1.0,
        random_token_prob=0.0,
        deterministic=True,
        seed=0,
        load_teacher_logits=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = collator([{"sequence_id": "0", "sequence": seq, "teacher_logits": raw}])
    non_writable = [w for w in caught if "not writable" in str(w.message)]
    assert not non_writable
    # Clipped residues occupy token indices 1..10 (raw indices 0..9):
    # raw idx 2 ('X' -> token pos 3), idx 4 (NaN -> pos 5), idx 6 (inf -> pos 7) must be False.
    assert not out["teacher_mask"][0, 3]
    assert not out["teacher_mask"][0, 5]
    assert not out["teacher_mask"][0, 7]
    assert out["teacher_mask"][0].sum().item() == 7
    assert torch.isfinite(out["teacher_logits"][out["teacher_mask"]]).all()


def test_teacher_logits_byte_length_mismatch_raises(tokenizer) -> None:
    collator = MLMCollator(tokenizer, max_length=32, mask_prob=0.5, load_teacher_logits=True)
    with pytest.raises(ValueError, match="teacher_logits"):
        collator([{"sequence_id": "0", "sequence": "ACDE", "teacher_logits": b"\x00" * 40}])


@pytest.mark.parametrize("pack_rows", [1, None])
def test_teacher_logits_packing_matches_unpacked(tokenizer, pack_rows: int | None) -> None:
    seqs = ["ACDEFGHIKL", "MNPQRSTVWY"]
    arrays = [
        np.arange(200, dtype="<f2").reshape(10, 20) / 10.0,
        np.ones((10, 20), dtype="<f2") * 3.0,
    ]
    items = [
        {"sequence_id": "0", "sequence": seqs[0], "teacher_logits": _encode_logits(arrays[0])},
        {"sequence_id": "1", "sequence": seqs[1], "teacher_logits": _encode_logits(arrays[1])},
    ]
    unpacked = MLMCollator(
        tokenizer,
        max_length=32,
        mask_prob=0.5,
        deterministic=True,
        seed=3,
        load_teacher_logits=True,
    )(items)
    packed = MLMCollator(
        tokenizer,
        max_length=32,
        mask_prob=0.5,
        deterministic=True,
        seed=3,
        pack_sequences=True,
        pack_rows=pack_rows,
        pad_to_multiple_of=8 if pack_rows is None else None,
        load_teacher_logits=True,
    )(items)
    expected_width = 32 if pack_rows == 1 else 24
    assert packed["teacher_logits"].shape == (1, expected_width, 20)
    assert packed["teacher_mask"].shape == (1, expected_width)
    # Segment 1 occupies [0:12], segment 2 occupies [12:24]
    assert torch.equal(packed["teacher_logits"][0, :12], unpacked["teacher_logits"][0, :12])
    assert torch.equal(packed["teacher_mask"][0, :12], unpacked["teacher_mask"][0, :12])
    assert torch.equal(packed["teacher_logits"][0, 12:24], unpacked["teacher_logits"][1, :12])
    assert torch.equal(packed["teacher_mask"][0, 12:24], unpacked["teacher_mask"][1, :12])
    pad = packed["attention_mask"] == 0
    assert not packed["teacher_mask"][pad].any()


def test_encode_decode_teacher_contacts_roundtrip() -> None:
    from oplm.data.sequence.collate import (
        CONTACT_FORMAT_VERSION,
        decode_teacher_contacts,
        encode_teacher_contacts,
    )

    rng = np.random.default_rng(7)
    mat = rng.uniform(0.0, 1.0, size=(20, 20)).astype(np.float32)
    mat = 0.5 * (mat + mat.T)
    raw = encode_teacher_contacts(mat, min_sep=6)
    assert len(raw) == 4 + (14 * 15) // 2
    assert raw[0] == CONTACT_FORMAT_VERSION
    assert raw[1] == 6
    assert int.from_bytes(raw[2:4], "little") == 20

    decoded = decode_teacher_contacts(raw, raw_len=20, res_len=20, contact_min_sep=6)
    assert decoded is not None
    contact_len, vals = decoded
    assert contact_len == 20
    ii, jj = np.triu_indices(20, k=6)
    expected = np.rint(mat[ii, jj] * 255.0).astype(np.uint8)
    np.testing.assert_array_equal(vals, expected)


def test_decode_teacher_contacts_truncated_cropped_larger_sep_and_errors() -> None:
    from oplm.data.sequence.collate import decode_teacher_contacts, encode_teacher_contacts

    rng = np.random.default_rng(11)
    mat = rng.uniform(0.0, 1.0, size=(30, 30)).astype(np.float32)
    mat = 0.5 * (mat + mat.T)
    raw = encode_teacher_contacts(mat, min_sep=6)

    # Truncated sequence (res_len=18 < stored_len=30)
    res = decode_teacher_contacts(raw, raw_len=30, res_len=18, contact_min_sep=6)
    assert res is not None
    c_len, vals = res
    assert c_len == 18
    ii, jj = np.triu_indices(18, k=6)
    np.testing.assert_array_equal(vals, np.rint(mat[ii, jj] * 255.0).astype(np.uint8))

    # Larger runtime min_sep=12 > stored_min_sep=6
    res2 = decode_teacher_contacts(raw, raw_len=30, res_len=30, contact_min_sep=12)
    assert res2 is not None
    c_len2, vals2 = res2
    assert c_len2 == 30
    ii2, jj2 = np.triu_indices(30, k=12)
    np.testing.assert_array_equal(vals2, np.rint(mat[ii2, jj2] * 255.0).astype(np.uint8))

    # Both truncated + larger min_sep
    res3 = decode_teacher_contacts(memoryview(raw), raw_len=30, res_len=20, contact_min_sep=10)
    assert res3 is not None
    c_len3, vals3 = res3
    assert c_len3 == 20
    ii3, jj3 = np.triu_indices(20, k=10)
    np.testing.assert_array_equal(vals3, np.rint(mat[ii3, jj3] * 255.0).astype(np.uint8))

    # Prefix-cropped stored_len=20 < raw_len=30
    cropped = encode_teacher_contacts(mat[:20, :20], min_sep=6)
    res_crop = decode_teacher_contacts(cropped, raw_len=30, res_len=30, contact_min_sep=6)
    assert res_crop is not None
    assert res_crop[0] == 20
    ii4, jj4 = np.triu_indices(20, k=6)
    np.testing.assert_array_equal(res_crop[1], np.rint(mat[ii4, jj4] * 255.0).astype(np.uint8))

    # Too short to have any pairs -> None
    assert decode_teacher_contacts(raw, raw_len=30, res_len=6, contact_min_sep=6) is None

    # Invalid payloads raise ValueError
    with pytest.raises(ValueError, match="header"):
        decode_teacher_contacts(b"\x01\x06", raw_len=30, res_len=30, contact_min_sep=6)
    with pytest.raises(ValueError, match="version"):
        decode_teacher_contacts(b"\x02" + raw[1:], raw_len=30, res_len=30, contact_min_sep=6)
    with pytest.raises(ValueError, match="min_sep"):
        decode_teacher_contacts(raw, raw_len=30, res_len=30, contact_min_sep=4)
    with pytest.raises(ValueError, match="stored_len"):
        decode_teacher_contacts(raw, raw_len=25, res_len=25, contact_min_sep=6)
    with pytest.raises(ValueError, match="byte length"):
        decode_teacher_contacts(raw[:-1], raw_len=30, res_len=30, contact_min_sep=6)


@pytest.mark.parametrize("pack_sequences", [False, True])
def test_mlm_collator_contacts_unpacked_and_packed(tokenizer, pack_sequences: bool) -> None:
    from oplm.data.sequence.collate import encode_teacher_contacts

    rng = np.random.default_rng(19)
    seqs = [
        "ACDEFGHIKLMNPQRSTVWY",  # L=20 (has contacts)
        "MNPQRSTVWYAC",  # L=12 (no contacts)
        "ACDEFGHIKLMNPQ",  # L=14 (has contacts, shorter -> should sort before L=20)
        "ACDEF",  # L=5 (too short for min_sep=6 -> skipped)
    ]
    mats = {
        0: 0.5 * (a := rng.uniform(0, 1, (20, 20)).astype(np.float32)) + 0.5 * a.T,
        2: 0.5 * (b := rng.uniform(0, 1, (14, 14)).astype(np.float32)) + 0.5 * b.T,
        3: np.zeros((5, 5), dtype=np.float32),
    }
    items = [
        {
            "sequence_id": "0",
            "sequence": seqs[0],
            "teacher_contacts": encode_teacher_contacts(mats[0]),
        },
        {"sequence_id": "1", "sequence": seqs[1], "teacher_contacts": None},
        {
            "sequence_id": "2",
            "sequence": seqs[2],
            "teacher_contacts": encode_teacher_contacts(mats[2]),
        },
        {
            "sequence_id": "3",
            "sequence": seqs[3],
            "teacher_contacts": encode_teacher_contacts(mats[3]),
        },
    ]
    collator = MLMCollator(
        tokenizer,
        max_length=64,
        mask_prob=0.15,
        deterministic=True,
        seed=5,
        pack_sequences=pack_sequences,
        pack_rows=2 if pack_sequences else None,
        load_teacher_contacts=True,
        contact_min_sep=6,
    )
    out = collator(items)
    meta = out["teacher_contact_meta"]
    values = out["teacher_contact_values"]
    assert isinstance(meta, list)
    assert isinstance(values, torch.Tensor) and values.dtype == torch.uint8
    assert len(meta) == 2
    # Sorted ascending by contact_len: L=14 first, then L=20
    assert [m[3] for m in meta] == [14, 20]
    cls_id = tokenizer.cls_token_id
    eos_id = tokenizer.eos_token_id
    for (row_idx, start_pos, seg_res_len, contact_len, offset), src_mat in zip(
        meta, [mats[2], mats[0]], strict=True
    ):
        assert seg_res_len == contact_len
        assert out["input_ids"][row_idx, start_pos].item() == cls_id
        assert out["input_ids"][row_idx, start_pos + seg_res_len + 1].item() == eos_id
        ii, jj = np.triu_indices(contact_len, k=6)
        n_pairs = len(ii)
        expected = np.rint(src_mat[ii, jj] * 255.0).astype(np.uint8)
        np.testing.assert_array_equal(values[offset : offset + n_pairs].numpy(), expected)

    # All-None batch emits empty meta and (0,) uint8 tensor
    empty_out = collator(
        [{"sequence_id": "x", "sequence": "ACDEFGHIKLMNPQ", "teacher_contacts": None}]
    )
    assert empty_out["teacher_contact_meta"] == []
    assert empty_out["teacher_contact_values"].shape == (0,)
    assert empty_out["teacher_contact_values"].dtype == torch.uint8

    # Header with stored_min_sep == 0 must be rejected loudly
    import struct

    from oplm.data.sequence.collate import decode_teacher_contacts

    bad_sep0 = struct.pack("<BBH", 1, 0, 4) + bytes(10)
    with pytest.raises(ValueError, match="min_sep"):
        decode_teacher_contacts(bad_sep0, raw_len=4, res_len=4, contact_min_sep=6)


@pytest.mark.parametrize("pack_sequences", [False, True])
def test_mlm_collator_contact_max_residues_subsampling_and_parity(
    tokenizer, pack_sequences: bool
) -> None:
    from oplm.data.sequence.collate import encode_teacher_contacts

    rng = np.random.default_rng(23)
    seqs = [
        "ACDEFGHIKLMNPQ",  # L=14 (< M=16, un-subsampled)
        "ACDEFGHIKLMNPQRS",  # L=16 (== M=16, boundary un-subsampled)
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",  # L=40 (> M=16, subsampled)
    ]
    mats = []
    for s in seqs:
        a = rng.uniform(0.0, 1.0, (len(s), len(s))).astype(np.float32)
        mats.append(0.5 * (a + a.T))
    items = [
        {
            "sequence_id": str(i),
            "sequence": s,
            "teacher_contacts": encode_teacher_contacts(m, min_sep=6),
        }
        for i, (s, m) in enumerate(zip(seqs, mats, strict=True))
    ]

    # Exact bit-for-bit no-op parity for L <= M when contact_max_residues=16 vs None
    short_items = items[:2]
    col_full = MLMCollator(
        tokenizer,
        max_length=128,
        mask_prob=0.15,
        deterministic=True,
        seed=7,
        pack_sequences=pack_sequences,
        pack_rows=2 if pack_sequences else None,
        load_teacher_contacts=True,
        contact_min_sep=6,
        contact_max_residues=None,
    )
    col_sub = MLMCollator(
        tokenizer,
        max_length=128,
        mask_prob=0.15,
        deterministic=True,
        seed=7,
        pack_sequences=pack_sequences,
        pack_rows=2 if pack_sequences else None,
        load_teacher_contacts=True,
        contact_min_sep=6,
        contact_max_residues=16,
    )
    out_full_short = col_full(short_items)
    out_sub_short = col_sub(short_items)
    assert out_sub_short["teacher_contact_meta"] == out_full_short["teacher_contact_meta"]
    assert all(len(m) == 5 for m in out_sub_short["teacher_contact_meta"])
    torch.testing.assert_close(
        out_sub_short["teacher_contact_values"], out_full_short["teacher_contact_values"]
    )

    # Full batch with L=14 (5-tuple), L=16 (5-tuple), and L=40 (6-tuple subsampled to M=16)
    out = col_sub(items)
    meta = out["teacher_contact_meta"]
    vals = out["teacher_contact_values"]
    assert len(meta) == 3
    five_tuples = [m for m in meta if len(m) == 5]
    six_tuples = [m for m in meta if len(m) == 6]
    assert len(five_tuples) == 2
    assert len(six_tuples) == 1
    assert sorted(m[3] for m in five_tuples) == [14, 16]

    row_idx, start_pos, seg_res_len, c_len, offset, orig_idx = six_tuples[0]
    assert seg_res_len == 40
    assert c_len == 16
    assert isinstance(orig_idx, np.ndarray)
    assert orig_idx.dtype == np.int32
    assert orig_idx.shape == (16,)
    assert np.all(orig_idx[:-1] < orig_idx[1:])
    assert int(orig_idx[0]) >= 0 and int(orig_idx[-1]) < 40
    assert out["input_ids"][row_idx, start_pos].item() == tokenizer.cls_token_id
    assert out["input_ids"][row_idx, start_pos + seg_res_len + 1].item() == tokenizer.eos_token_id

    n_stored = 16 * 15 // 2
    seg_vals = vals[offset : offset + n_stored].numpy()
    aa, bb = np.triu_indices(16, k=1)
    orig_sep = orig_idx[bb] - orig_idx[aa]
    # Exercise both close original pairs (< 6) and short subsampled-index pairs with orig_sep >= 6
    assert np.any(orig_sep < 6)
    assert np.any((bb - aa < 6) & (orig_sep >= 6))
    for k_idx, (a, b) in enumerate(zip(aa, bb, strict=True)):
        oi, oj = int(orig_idx[a]), int(orig_idx[b])
        if oj - oi >= 6:
            expected = int(np.rint(mats[2][oi, oj] * 255.0))
            assert int(seg_vals[k_idx]) == expected
        else:
            assert int(seg_vals[k_idx]) == 0

    # Deterministic mode matches across repeated calls and reversed batch order
    out_repeat = col_sub(items)
    out_rev = col_sub(list(reversed(items)))
    orig_repeat = next(m[5] for m in out_repeat["teacher_contact_meta"] if len(m) == 6)
    orig_rev = next(m[5] for m in out_rev["teacher_contact_meta"] if len(m) == 6)
    np.testing.assert_array_equal(orig_repeat, orig_idx)
    np.testing.assert_array_equal(orig_rev, orig_idx)

    # Dynamic mode (deterministic=False) draws fresh subsets across calls
    col_dyn = MLMCollator(
        tokenizer,
        max_length=128,
        mask_prob=0.15,
        deterministic=False,
        pack_sequences=pack_sequences,
        load_teacher_contacts=True,
        contact_min_sep=6,
        contact_max_residues=16,
    )
    draws = {
        tuple(
            next(m[5] for m in col_dyn([items[2]])["teacher_contact_meta"] if len(m) == 6).tolist()
        )
        for _ in range(8)
    }
    assert len(draws) >= 2

    # Validation errors on MLMCollator
    with pytest.raises(ValueError, match="contact_max_residues"):
        MLMCollator(tokenizer, contact_min_sep=6, contact_max_residues=6)
    with pytest.raises(ValueError, match="contact_max_residues"):
        MLMCollator(tokenizer, contact_min_sep=6, contact_max_residues=True)


@pytest.mark.parametrize("pack_sequences", [False, True])
def test_mlm_collator_contact_max_residues_prefix_cropped_shards(
    tokenizer, pack_sequences: bool
) -> None:
    """Prefix-cropped shards (stored_len < seg_res_len) respect stored_len vs M boundaries."""
    from oplm.data.sequence.collate import encode_teacher_contacts

    rng = np.random.default_rng(29)
    # Item 0: stored_len=14 <= M=16 < seg_res_len=30 -> stays un-subsampled 5-tuple
    seq_unsub = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"  # L=30
    mat_unsub = rng.uniform(0.0, 1.0, (14, 14)).astype(np.float32)
    mat_unsub = 0.5 * (mat_unsub + mat_unsub.T)
    # Item 1: M=16 < stored_len=24 < seg_res_len=36 -> subsampled 6-tuple within [0, 24)
    seq_sub = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS"  # L=36
    mat_sub = rng.uniform(0.0, 1.0, (24, 24)).astype(np.float32)
    mat_sub = 0.5 * (mat_sub + mat_sub.T)

    items = [
        {
            "sequence_id": "crop_unsub",
            "sequence": seq_unsub,
            "teacher_contacts": encode_teacher_contacts(mat_unsub, min_sep=6),
        },
        {
            "sequence_id": "crop_sub",
            "sequence": seq_sub,
            "teacher_contacts": encode_teacher_contacts(mat_sub, min_sep=6),
        },
    ]
    col_full = MLMCollator(
        tokenizer,
        max_length=128,
        mask_prob=0.15,
        deterministic=True,
        seed=11,
        pack_sequences=pack_sequences,
        pack_rows=2 if pack_sequences else None,
        load_teacher_contacts=True,
        contact_min_sep=6,
        contact_max_residues=None,
    )
    col_sub = MLMCollator(
        tokenizer,
        max_length=128,
        mask_prob=0.15,
        deterministic=True,
        seed=11,
        pack_sequences=pack_sequences,
        pack_rows=2 if pack_sequences else None,
        load_teacher_contacts=True,
        contact_min_sep=6,
        contact_max_residues=16,
    )

    # stored_len=14 <= M=16 < seg_res_len=30: exact bit-for-bit parity with None
    out_full_0 = col_full([items[0]])
    out_sub_0 = col_sub([items[0]])
    assert out_sub_0["teacher_contact_meta"] == out_full_0["teacher_contact_meta"]
    assert len(out_sub_0["teacher_contact_meta"][0]) == 5
    assert out_sub_0["teacher_contact_meta"][0][2] == 30
    assert out_sub_0["teacher_contact_meta"][0][3] == 14
    torch.testing.assert_close(
        out_sub_0["teacher_contact_values"], out_full_0["teacher_contact_values"]
    )

    # Combined batch: item 0 stays 5-tuple (seg=30, c=14), item 1 becomes 6-tuple (seg=36, c=16)
    out = col_sub(items)
    meta = out["teacher_contact_meta"]
    vals = out["teacher_contact_values"]
    assert len(meta) == 2
    assert len(meta[0]) == 5 and meta[0][2] == 30 and meta[0][3] == 14
    assert len(meta[1]) == 6
    row_idx, start_pos, seg_res_len, c_len, offset, orig_idx = meta[1]
    assert seg_res_len == 36
    assert c_len == 16
    assert orig_idx.dtype == np.int32 and orig_idx.shape == (16,)
    assert np.all(orig_idx[:-1] < orig_idx[1:])
    assert int(orig_idx[0]) >= 0 and int(orig_idx[-1]) < 24
    assert out["input_ids"][row_idx, start_pos].item() == tokenizer.cls_token_id
    assert out["input_ids"][row_idx, start_pos + seg_res_len + 1].item() == tokenizer.eos_token_id

    seg_vals = vals[offset : offset + 16 * 15 // 2].numpy()
    aa, bb = np.triu_indices(16, k=1)
    for k_idx, (a, b) in enumerate(zip(aa, bb, strict=True)):
        oi, oj = int(orig_idx[a]), int(orig_idx[b])
        if oj - oi >= 6:
            assert int(seg_vals[k_idx]) == int(np.rint(mat_sub[oi, oj] * 255.0))
        else:
            assert int(seg_vals[k_idx]) == 0
