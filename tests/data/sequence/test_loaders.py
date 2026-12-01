"""Tests for the sequence dataloader builders (Phase 5).

Covers the shared batch contract (docs/data.md, Collation), the train/eval policy split (training
reshuffles across epochs and draws fresh masks; sequence eval is byte-identical
across passes and keeps natural order), multi-dataset interleaving, and the
``num_workers == 0`` → ``prefetch_factor is None`` DataLoader rule.

Tests run single-process with ``num_workers=0`` so iteration is deterministic and
free of multiprocessing flakiness; the underlying striping is exercised in
``test_dataset.py``. Sequences are the real human proteins from the shared
``sequence_shards`` fixtures (conftest).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from oplm.config import DataConfig, DistillConfig, OplmConfig, TrainConfig
from oplm.data.sequence.dataset import InterleavedDataset, ShardedProteinDataset
from oplm.data.sequence.loaders import build_sequence_eval_dataloader, build_train_dataloader
from oplm.data.tokenizer import get_tokenizer, pad_token_id
from oplm.model import OplmConfig as OplmModelConfig

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from torch import Tensor
    from torch.utils.data import DataLoader

_IGNORE_INDEX = -100
_MAX_SEQ_LEN = 64
_BATCH_SIZE = 4


def _make_config(
    train: object,
    *,
    num_workers: int = 0,
    weighted_masking: bool = False,
    seed: int = 123,
) -> OplmConfig:
    """Build a tiny config wired to a fixture dataset for the loader tests."""
    return OplmConfig(
        model=OplmModelConfig(max_position_embeddings=_MAX_SEQ_LEN),
        train=TrainConfig(batch_size=_BATCH_SIZE, seed=seed),
        data=DataConfig(
            train=train,
            num_workers=num_workers,
            pin_memory=False,
            weighted_masking=weighted_masking,
            mask_prob=0.15,
        ),
    )


def _batches(loader: DataLoader[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
    """Materialize every batch from one pass over ``loader``."""
    return list(loader)


def _originals_in_order(batches: list[dict[str, Tensor]]) -> list[tuple[int, ...]]:
    """Reconstruct each row's original (pre-masking) token ids, in dataloader order.

    Masking hides the input, but ``labels`` hold the original id at every masked
    position and ``-100`` elsewhere, so ``where(labels != -100, labels, input_ids)``
    recovers the pre-masking ids regardless of the 80/10/10 replacement. Padding is
    trimmed via the attention mask, leaving the full ``<cls> … <eos>`` token run.
    This lets row order be compared without being perturbed by dynamic masking.
    """
    originals: list[tuple[int, ...]] = []
    for batch in batches:
        ids = batch["input_ids"]
        labels = batch["labels"]
        attention = batch["attention_mask"]
        recovered = torch.where(labels != _IGNORE_INDEX, labels, ids)  # (B, T)
        for row in range(ids.shape[0]):
            keep = attention[row] == 1
            originals.append(tuple(recovered[row][keep].tolist()))
    return originals


# --------------------------------------------------------------------------- #
# Batch contract
# --------------------------------------------------------------------------- #


def test_train_batch_contract(sequence_shards: Path) -> None:
    """Train batches expose exactly the contract keys/shapes/dtypes; T ≤ max_seq_len."""
    cfg = _make_config(str(sequence_shards))
    cfg.data.drop_last = False  # every row exactly once; drop_last trims the tail
    loader = build_train_dataloader(cfg)
    pad_id = pad_token_id()

    batches = _batches(loader)
    assert batches  # the fixture has rows
    seen_rows = 0
    for batch in batches:
        assert set(batch) == {"input_ids", "attention_mask", "labels"}
        ids = batch["input_ids"]
        attention = batch["attention_mask"]
        labels = batch["labels"]
        b, t = ids.shape
        assert t <= _MAX_SEQ_LEN
        assert attention.shape == (b, t)
        assert labels.shape == (b, t)
        for tensor in (ids, attention, labels):
            assert tensor.dtype == torch.long
        # Padding cells are exactly the zero-attention cells.
        assert torch.equal(ids == pad_id, attention == 0)
        # Masked positions (labels != -100) only ever land on real (non-pad) tokens.
        masked = labels != _IGNORE_INDEX
        assert torch.all(attention[masked] == 1)
        seen_rows += b

    # Every fixture row is served exactly once over the epoch.
    assert seen_rows == len(ShardedProteinDataset(sequence_shards))


# --------------------------------------------------------------------------- #
# Eval policy: deterministic, natural order
# --------------------------------------------------------------------------- #


def test_eval_is_deterministic_across_passes(sequence_shards: Path) -> None:
    """Two passes over the eval loader yield byte-identical batches."""
    cfg = _make_config(str(sequence_shards))
    loader = build_sequence_eval_dataloader(str(sequence_shards), cfg)

    first = _batches(loader)
    second = _batches(loader)
    assert len(first) == len(second)
    for a, b in zip(first, second, strict=True):
        assert set(a) == set(b)
        for key in a:
            assert torch.equal(a[key], b[key]), f"eval batch differs on {key!r}"


def test_eval_preserves_natural_order(sequence_shards: Path) -> None:
    """Eval disables shuffling: rows arrive in shard-then-row (natural) order."""
    cfg = _make_config(str(sequence_shards))
    loader = build_sequence_eval_dataloader(str(sequence_shards), cfg)
    tokenizer = get_tokenizer()

    natural = ShardedProteinDataset(sequence_shards, shuffle_shards=False, shuffle_rows=False)
    max_residues = _MAX_SEQ_LEN - 2  # collator truncates to leave room for <cls>/<eos>
    expected = [
        tuple(tokenizer(str(row["sequence"])[:max_residues])["input_ids"]) for row in natural
    ]

    assert _originals_in_order(_batches(loader)) == expected


# --------------------------------------------------------------------------- #
# Train policy: reshuffles across epochs
# --------------------------------------------------------------------------- #


def test_train_differs_across_epochs(sequence_shards: Path) -> None:
    """Row order changes between epochs while the underlying data is unchanged."""
    cfg = _make_config(str(sequence_shards))
    cfg.data.drop_last = False  # every row exactly once; drop_last trims the tail
    loader = build_train_dataloader(cfg)
    dataset = loader.dataset

    dataset.set_epoch(0)  # type: ignore[attr-defined]  # IterableDataset carries set_epoch
    epoch0 = _originals_in_order(_batches(loader))
    dataset.set_epoch(1)  # type: ignore[attr-defined]  # IterableDataset carries set_epoch
    epoch1 = _originals_in_order(_batches(loader))

    assert sorted(epoch0) == sorted(epoch1)  # same rows
    assert epoch0 != epoch1  # reshuffled order


# --------------------------------------------------------------------------- #
# Dataset assembly: single vs. interleaved
# --------------------------------------------------------------------------- #


def test_single_dataset_is_not_interleaved(sequence_shards: Path) -> None:
    """A single training entry is used directly (no InterleavedDataset wrapper)."""
    cfg = _make_config(str(sequence_shards))
    loader = build_train_dataloader(cfg)
    assert isinstance(loader.dataset, ShardedProteinDataset)


def test_multi_dataset_wraps_interleaved(
    tmp_path: Path,
    make_sequence_shards: Callable[..., Path],
    real_records: list[tuple[str, str]],
) -> None:
    """More than one training entry wraps the sources in an InterleavedDataset."""
    dir0 = (tmp_path / "ds0").resolve()
    dir1 = (tmp_path / "ds1").resolve()
    dir0.mkdir()
    dir1.mkdir()
    make_sequence_shards(dir0, real_records[:8], n_shards=2, id_prefix="ds0_")
    make_sequence_shards(dir1, real_records[8:16], n_shards=2, id_prefix="ds1_")

    cfg = _make_config(
        {
            "ds0": {"path": str(dir0), "fraction": 0.5},
            "ds1": {"path": str(dir1), "fraction": 0.5},
        }
    )
    loader = build_train_dataloader(cfg)
    assert isinstance(loader.dataset, InterleavedDataset)

    # The interleaved loader still produces the batch contract (docs/data.md, Collation).
    batch = next(iter(loader))
    assert set(batch) == {"input_ids", "attention_mask", "labels"}


def test_empty_train_raises() -> None:
    """An empty ``data.train`` spec is a configuration error, not a silent no-op."""
    cfg = _make_config(None)
    with pytest.raises(ValueError, match="no datasets"):
        build_train_dataloader(cfg)


# --------------------------------------------------------------------------- #
# DataLoader worker settings
# --------------------------------------------------------------------------- #


def test_prefetch_factor_none_without_workers(sequence_shards: Path) -> None:
    """``num_workers == 0`` forces ``prefetch_factor`` to ``None`` (PyTorch rule)."""
    cfg = _make_config(str(sequence_shards), num_workers=0)
    loader = build_train_dataloader(cfg)
    assert loader.num_workers == 0
    assert loader.prefetch_factor is None


def test_prefetch_factor_set_with_workers(sequence_shards: Path) -> None:
    """With workers, the configured ``prefetch_factor`` is passed through."""
    cfg = _make_config(str(sequence_shards), num_workers=2)
    loader = build_train_dataloader(cfg)
    assert loader.num_workers == 2
    assert loader.prefetch_factor == cfg.data.prefetch_factor


# --------------------------------------------------------------------------- #
# Distillation teacher_logits wiring (train vs. eval)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("token_mode", [False, True])
def test_teacher_logits_train_loader_enabled_and_eval_loader_omits(
    tmp_path: Path, token_mode: bool
) -> None:
    seqs = [
        "ACDEFGHIKLMNPQRSTVWY",
        "MKTAYIAKQRQISFVKSHFSRQ",
        "GIVEQCCTSICSLYQLENYCN",
        "FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL",
        "MNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
    ]
    payloads = [np.full((len(s), 20), 0.5, dtype="<f2").tobytes() for s in seqs]
    neff_sqrt_l = [5.0, 5.0, 5.0, 5.0, 1.0, 1.0]
    shard = tmp_path / "distill.parquet"
    pq.write_table(
        pa.table(
            {
                "sequence_id": [f"s{i}" for i in range(len(seqs))],
                "sequence": seqs,
                "teacher_logits": pa.array(payloads, type=pa.binary()),
                "teacher_neff": pa.array([40.0, 40.0, 40.0, 40.0, 5.0, 5.0], type=pa.float32()),
                "teacher_neff_sqrt_l": pa.array(neff_sqrt_l, type=pa.float32()),
            }
        ),
        shard,
    )
    cfg = _make_config(str(shard))
    cfg.data.drop_last = False
    cfg.data.mask_prob = 0.5
    cfg.distill = DistillConfig(min_neff_sqrt_l=2.0)
    if token_mode:
        cfg.data.pack_sequences = True
        cfg.train.tokens_per_step = 128
        cfg.train.batch_tokens = 128  # 2 rows x 64 tokens

    train_batches = _batches(build_train_dataloader(cfg))
    assert train_batches
    total_masked = 0
    total_distilled = 0
    for batch in train_batches:
        assert "teacher_logits" in batch
        assert "teacher_mask" in batch
        assert batch["teacher_logits"].dtype == torch.float16
        assert batch["teacher_logits"].shape == (*batch["labels"].shape, 20)
        assert batch["teacher_mask"].dtype == torch.bool
        assert batch["teacher_mask"].shape == batch["labels"].shape
        total_masked += int((batch["labels"] != _IGNORE_INDEX).sum().item())
        total_distilled += int(batch["teacher_mask"].sum().item())
    assert 0 < total_distilled < total_masked

    eval_batches = _batches(build_sequence_eval_dataloader(str(shard), cfg))
    assert eval_batches
    for batch in eval_batches:
        assert "teacher_logits" not in batch
        assert "teacher_mask" not in batch


def test_build_train_dataloader_pure_2d_without_teacher_logits(tmp_path: Path) -> None:
    from oplm.data.sequence.collate import encode_teacher_contacts

    seqs = [
        "ACDEFGHIKLMNPQRSTVWY",
        "MKTAYIAKQRQISFVKSHFSRQ",
        "GIVEQCCTSICSLYQLENYCN",
        "FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
    ]
    contacts = [
        encode_teacher_contacts(np.full((len(s), len(s)), 0.25, dtype=np.float32), min_sep=6)
        for s in seqs
    ]
    shard = tmp_path / "contacts_only.parquet"
    pq.write_table(
        pa.table(
            {
                "sequence_id": [f"s{i}" for i in range(len(seqs))],
                "sequence": seqs,
                "teacher_contacts": pa.array(contacts, type=pa.large_binary()),
                "teacher_neff_sqrt_l": pa.array([5.0, 5.0, 5.0, 1.0], type=pa.float32()),
            }
        ),
        shard,
    )
    cfg = _make_config(str(shard))
    cfg.data.drop_last = False
    cfg.data.pack_sequences = True
    cfg.train.tokens_per_step = 128
    cfg.train.batch_tokens = 128
    cfg.distill = DistillConfig(alpha=0.0, contact_weight=1.0, min_neff_sqrt_l=2.0)

    train_batches = _batches(build_train_dataloader(cfg))
    assert train_batches
    total_contact_segs = 0
    for batch in train_batches:
        assert "teacher_logits" not in batch
        assert "teacher_contact_meta" in batch
        assert "teacher_contact_values" in batch
        total_contact_segs += len(batch["teacher_contact_meta"])
    assert total_contact_segs == 3  # 1 row gated out by min_neff_sqrt_l=2.0


@pytest.mark.parametrize("num_workers", [0, 1])
def test_build_train_dataloader_wires_contact_max_residues(
    tmp_path: Path, num_workers: int
) -> None:
    from oplm.data.sequence.collate import encode_teacher_contacts

    seqs = [
        "ACDEFGHIKLMNPQ",  # L=14 <= 16 (5-tuple)
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL",  # L=30 > 16 (6-tuple subsampled to 16)
    ]
    contacts = [
        encode_teacher_contacts(np.full((len(s), len(s)), 0.5, dtype=np.float32), min_sep=6)
        for s in seqs
    ]
    shard = tmp_path / f"contacts_sub_w{num_workers}.parquet"
    pq.write_table(
        pa.table(
            {
                "sequence_id": ["short", "long"],
                "sequence": seqs,
                "teacher_contacts": pa.array(contacts, type=pa.large_binary()),
            }
        ),
        shard,
    )
    cfg = _make_config(str(shard))
    cfg.data.drop_last = False
    cfg.data.pack_sequences = True
    cfg.data.num_workers = num_workers
    cfg.train.tokens_per_step = 128
    cfg.train.batch_tokens = 128
    cfg.distill = DistillConfig(
        alpha=0.0, contact_weight=1.0, contact_min_sep=6, contact_max_residues=16
    )

    batches = _batches(build_train_dataloader(cfg))
    all_meta = [m for b in batches for m in b["teacher_contact_meta"]]
    assert len(all_meta) == 2
    five = [m for m in all_meta if len(m) == 5]
    six = [m for m in all_meta if len(m) == 6]
    assert len(five) == 1 and isinstance(five[0], tuple) and five[0][3] == 14
    assert len(six) == 1 and isinstance(six[0], tuple) and six[0][2] == 30 and six[0][3] == 16
    assert isinstance(six[0][5], np.ndarray) and six[0][5].shape == (16,)


# --------------------------------------------------------------------------- #
# OPA schema wiring (train subcluster_rep + eval ignoring extra columns)
# --------------------------------------------------------------------------- #


def test_opa_eval_ignores_extra_columns_and_train_wires_subcluster_rep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import oplm.data.sequence.dataset as dataset_mod

    eval_path = tmp_path / "eval.parquet"
    rep50_seqs = ["ACDEFGHIKL", "MNPQRSTVWY", "GHIKLMNPQR", "STVWYACDEF"]
    rep90_seqs = [
        ["AAAAACCCCC", "DDDDDEEEEE"],
        ["FFFFFGGGGG"],
        ["HHHHHIIIII", "KKKKKLLLLL"],
        ["MMMMMNNNNN"],
    ]
    schema = pa.schema(
        [
            ("sequence_id", pa.string()),
            ("sequence", pa.string()),
            ("subcluster_rep_ids", pa.list_(pa.string())),
            ("subcluster_rep_sequences", pa.list_(pa.string())),
            ("member_ids", pa.list_(pa.string())),
            ("member_sequences", pa.list_(pa.string())),
            ("subcluster_offsets", pa.list_(pa.int32())),
            ("n_members", pa.int64()),
            ("n_subclusters", pa.int64()),
            ("c30_id", pa.string()),
        ]
    )
    table = pa.table(
        {
            "sequence_id": [f"c50_{i}" for i in range(4)],
            "sequence": rep50_seqs,
            "subcluster_rep_ids": [
                [f"c90_{i}_{k}" for k in range(len(s))] for i, s in enumerate(rep90_seqs)
            ],
            "subcluster_rep_sequences": rep90_seqs,
            "member_ids": [[f"m_{i}_{k}" for k in range(len(s))] for i, s in enumerate(rep90_seqs)],
            "member_sequences": rep90_seqs,
            "subcluster_offsets": [list(range(len(s) + 1)) for s in rep90_seqs],
            "n_members": [len(s) for s in rep90_seqs],
            "n_subclusters": [len(s) for s in rep90_seqs],
            "c30_id": ["c30_a", "c30_a", "c30_b", "c30_b"],
        },
        schema=schema,
    )
    pq.write_table(table, eval_path)

    read_cols: list[list[str] | None] = []
    real_read_table = pq.read_table

    def spy_read_table(
        source: object, *args: object, columns: list[str] | None = None, **kwargs: object
    ) -> pa.Table:
        read_cols.append(list(columns) if columns is not None else None)
        return real_read_table(source, *args, columns=columns, **kwargs)

    monkeypatch.setattr(dataset_mod.pq, "read_table", spy_read_table)

    # Eval reads only sequence_id + sequence (ignoring c30_id and OPA list columns)
    cfg = _make_config({"opa": {"path": str(eval_path), "sample_members": "subcluster_rep"}})
    cfg.data.drop_last = False
    eval_loader = build_sequence_eval_dataloader(str(eval_path), cfg)
    tokenizer = get_tokenizer()
    expected_eval = [tuple(tokenizer(s)["input_ids"]) for s in rep50_seqs]
    assert _originals_in_order(_batches(eval_loader)) == expected_eval
    assert read_cols == [["sequence_id", "sequence"]]

    # Train wires sample_members="subcluster_rep" and reads only subcluster_rep_*
    read_cols.clear()
    train_loader = build_train_dataloader(cfg)
    train_originals = _originals_in_order(_batches(train_loader))
    allowed_rep90 = {tuple(tokenizer(s)["input_ids"]) for seqs in rep90_seqs for s in seqs}
    assert len(train_originals) == 4
    assert all(toks in allowed_rep90 for toks in train_originals)
    assert read_cols == [["subcluster_rep_ids", "subcluster_rep_sequences"]]
