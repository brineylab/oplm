"""Packed Layer 2 pair dataset, collator, and dataloader builder for OPLM.evo."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info

from oplm.data.config import parse_train_configs
from oplm.data.sequence.collate import (
    _OPLM_ASCII_LUT,
    _OPLM_CLS_ID,
    _OPLM_EOS_ID,
    _OPLM_PAD_ID,
    _OPLM_UNK_ID,
    _OPLM_VOCAB_SIZE,
    RowFiller,
    first_fit,
)
from oplm.data.sequence.dataset import (
    POSITION_KEY,
    InterleavedDataset,
    ShardedProteinDataset,
    _joint_stripe,
)
from oplm.data.sequence.loaders import _build_dataloader, _identity_collate
from oplm.data.tokenizer import get_tokenizer, pad_token_id
from oplm.evo.bridge import BridgeSample, sample_evo_bridge
from oplm.model.tokenization_oplm import OplmTokenizerFast as _OplmTokenizerFast

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

    from torch.utils.data import DataLoader

    from oplm.config import OplmConfig
    from oplm.data.sequence.dataset import Reshard
    from oplm.model import OplmTokenizerFast

__all__ = [
    "EvoCollator",
    "EvoPairDataset",
    "EvoTokenBatcher",
    "build_evo_dataloader",
    "collate_evo_batch",
]

_REQUIRED_PAIR_COLUMNS = ("seq_a", "seq_b", "cigar", "distance_t")
_OPTIONAL_PAIR_COLUMNS = ("pair_id", "source", "family_id", "c30_cluster_id", "db_source")


class EvoPairDataset(ShardedProteinDataset):
    """Iterable dataset over Project 1 Layer 2 ``PAIR_SCHEMA`` Parquet shards.

    Subclasses :class:`~oplm.data.sequence.dataset.ShardedProteinDataset` so rank/worker
    striping, per-epoch shuffling, :class:`InterleavedDataset` mixing, ``drop_remainder``,
    and Trainer resume cursors are inherited directly, and additionally provides
    ``state_dict`` / ``load_state_dict`` for deterministic mid-epoch resume.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        shuffle_shards: bool = True,
        shuffle_rows: bool = True,
        seed: int = 0,
        drop_remainder: bool = False,
    ) -> None:
        super().__init__(
            path,
            shuffle_shards=shuffle_shards,
            shuffle_rows=shuffle_rows,
            seed=seed,
            drop_remainder=drop_remainder,
        )
        self._shard_optional_columns: list[list[str]] = []
        for shard in self._shards:
            schema_names = set(pq.ParquetFile(shard).schema_arrow.names)
            missing = [col for col in _REQUIRED_PAIR_COLUMNS if col not in schema_names]
            if missing:
                raise ValueError(
                    f"EvoPairDataset shard {shard} is missing required columns {missing}"
                )
            self._shard_optional_columns.append(
                [col for col in _OPTIONAL_PAIR_COLUMNS if col in schema_names]
            )
        self._rows_yielded = 0
        self._resume_offset: int | None = None

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used to seed deterministic shard/row shuffling."""
        if epoch != self._epoch:
            self._resume_offset = None
            self._rows_yielded = 0
        super().set_epoch(epoch)

    def clear_resume_skip(self) -> None:
        """Disarm every resume skip; the next iteration starts at row 0."""
        self._resume_offset = None
        super().clear_resume_skip()

    def _resolved_skip(self) -> int:
        if self._resume_rows is not None or self._resume_batches_in_epoch is not None:
            return super()._resolved_skip()
        if self._resume_offset is not None:
            return min(self._resume_offset, max(self.stream_length(), 0))
        return 0

    def state_dict(self) -> dict[str, Any]:
        """Return deterministic stream state for checkpointing/resuming."""
        return {
            "epoch": self._epoch,
            "seed": self._seed,
            "rows_yielded": self._rows_yielded,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore deterministic stream position from :meth:`state_dict`."""
        self._epoch = int(state["epoch"])
        rows_yielded = int(state.get("rows_yielded", 0))
        self._rows_yielded = rows_yielded
        self._resume_offset = rows_yielded

    def __iter__(self) -> Iterator[dict[str, object]]:
        skip = self._resolved_skip()
        self._rows_yielded = skip
        for row in self._iter_stream(skip):
            self._rows_yielded += 1
            yield row

    def _read_unit(
        self, unit_idx: int, local_indices: list[int], epoch_seed: int
    ) -> Iterator[dict[str, object]]:
        """Read ``local_indices`` from one row group with column pruning."""
        _ = epoch_seed
        shard_idx, rg_idx, rg_row_offset, _ = self._units[unit_idx]
        optional = self._shard_optional_columns[shard_idx]
        columns = [*_REQUIRED_PAIR_COLUMNS, *optional]
        table = pq.ParquetFile(self._shards[shard_idx]).read_row_group(rg_idx, columns=columns)

        seq_a_col = table.column("seq_a")
        seq_b_col = table.column("seq_b")
        cigar_col = table.column("cigar")
        dist_col = table.column("distance_t")
        opt_cols = {name: table.column(name) for name in optional}
        shard_stem = self._shards[shard_idx].stem

        for local_idx in local_indices:
            seq_a = seq_a_col[local_idx].as_py()
            seq_b = seq_b_col[local_idx].as_py()
            cigar = cigar_col[local_idx].as_py()
            distance_t = dist_col[local_idx].as_py()
            if seq_a is None or seq_b is None or cigar is None or distance_t is None:
                raise ValueError(
                    f"{self._shards[shard_idx]} row {rg_row_offset + local_idx}: "
                    "null value in required pair column"
                )
            row: dict[str, object] = {
                "seq_a": str(seq_a),
                "seq_b": str(seq_b),
                "cigar": str(cigar),
                "distance_t": float(distance_t),
            }
            for name, col in opt_cols.items():
                row[name] = col[local_idx].as_py()
            if "pair_id" not in row:
                row["pair_id"] = f"{shard_stem}:{rg_row_offset + local_idx}"
            yield row


def _can_use_fast_ascii(tokenizer: OplmTokenizerFast, seqs: Sequence[str]) -> bool:
    if (
        type(tokenizer) is not _OplmTokenizerFast
        or len(tokenizer) != _OPLM_VOCAB_SIZE
        or tokenizer.cls_token_id != _OPLM_CLS_ID
        or tokenizer.pad_token_id != _OPLM_PAD_ID
        or tokenizer.eos_token_id != _OPLM_EOS_ID
        or tokenizer.unk_token_id != _OPLM_UNK_ID
    ):
        return False
    return all(seq.isascii() and "<" not in seq for seq in seqs)


def _encode_segments(
    samples: Sequence[BridgeSample], tokenizer: OplmTokenizerFast
) -> list[np.ndarray]:
    """Encode each ``sample.seq_u`` into ``[<bos>, *residues, <eos>]`` token-ID arrays."""
    seqs = [s.seq_u for s in samples]
    if _can_use_fast_ascii(tokenizer, seqs):
        encoded: list[np.ndarray] = []
        for seq in seqs:
            n = len(seq)
            arr = np.empty(n + 2, dtype=np.int64)
            arr[0] = _OPLM_CLS_ID
            if n > 0:
                arr[1 : n + 1] = _OPLM_ASCII_LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
            arr[n + 1] = _OPLM_EOS_ID
            encoded.append(arr)
        return encoded

    cls_id = int(tokenizer.cls_token_id) if tokenizer.cls_token_id is not None else _OPLM_CLS_ID
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else _OPLM_EOS_ID
    batch_enc = tokenizer(seqs, add_special_tokens=False)
    encoded = []
    for ids in batch_enc["input_ids"]:
        encoded.append(np.asarray([cls_id, *ids, eos_id], dtype=np.int64))
    return encoded


def collate_evo_batch(
    samples: Sequence[BridgeSample],
    tokenizer: OplmTokenizerFast,
    *,
    max_len: int = 2048,
    pack: bool = True,
    pack_rows: int | None = None,
    pad_to_multiple_of: int | None = None,
) -> dict[str, Any]:
    """Collate and optionally pack :class:`BridgeSample` instances into an Evo training batch."""
    if not samples:
        raise ValueError("collate_evo_batch requires at least one BridgeSample.")
    if pack_rows is not None and (not pack or pack_rows < 1):
        raise ValueError(f"pack_rows requires pack=True and pack_rows >= 1, got {pack_rows}.")

    n_seqs = len(samples)
    lengths = [len(s.seq_u) + 2 for s in samples]
    for idx, (sample, seg_len) in enumerate(zip(samples, lengths, strict=True)):
        if seg_len > max_len:
            raise ValueError(f"Sample {idx} has tokenized length {seg_len} > max_len={max_len}.")
        if len(sample.locked_mask) != seg_len:
            raise ValueError(
                f"Sample {idx} locked_mask length {len(sample.locked_mask)} != {seg_len}."
            )
        if len(sample.slot_locked) != seg_len - 1:
            raise ValueError(
                f"Sample {idx} slot_locked length {len(sample.slot_locked)} != {seg_len - 1}."
            )

    rows: list[list[int]]
    if not pack:
        rows = [[i] for i in range(n_seqs)]
        width = max(lengths)
        if pad_to_multiple_of is not None and pad_to_multiple_of > 0:
            width = -(-width // pad_to_multiple_of) * pad_to_multiple_of
        if width > max_len:
            raise ValueError(f"Padded width {width} exceeds max_len={max_len}.")
    elif pack_rows is not None:
        placement = first_fit(lengths, pack_rows, max_len)
        if placement is None:
            raise ValueError(
                f"{n_seqs} sequences ({sum(lengths)} tokens) do not fit "
                f"{pack_rows} rows of {max_len}"
            )
        rows = [[i for i, r in enumerate(placement) if r == row] for row in range(pack_rows)]
        width = max_len
    else:
        rows = []
        free: list[int] = []
        for i in sorted(range(n_seqs), key=lengths.__getitem__, reverse=True):
            fit = next((r for r, room in enumerate(free) if lengths[i] <= room), None)
            if fit is None:
                rows.append([i])
                free.append(max_len - lengths[i])
            else:
                rows[fit].append(i)
                free[fit] -= lengths[i]
        width = max_len - min(free)
        if pad_to_multiple_of is not None and pad_to_multiple_of > 0:
            width = -(-width // pad_to_multiple_of) * pad_to_multiple_of
        if width > max_len:
            raise ValueError(f"Padded width {width} exceeds max_len={max_len}.")

    n_rows = len(rows)
    pad_id = pad_token_id(tokenizer)
    encoded_seqs = _encode_segments(samples, tokenizer)

    input_ids_np = np.full((n_rows, width), pad_id, dtype=np.int64)
    attention_mask_np = np.zeros((n_rows, width), dtype=np.int64)
    segment_ids_np = np.zeros((n_rows, width), dtype=np.int64)
    res_mask_np = np.zeros((n_rows, width), dtype=np.bool_)
    slot_mask_np = np.zeros((n_rows, width), dtype=np.bool_)
    locked_mask_np = np.zeros((n_rows, width), dtype=np.int64)
    slot_locked_np = np.zeros((n_rows, width), dtype=np.int64)
    evo_time_np = np.zeros((n_rows, width), dtype=np.float32)
    sub_budget_np = np.zeros((n_rows, width), dtype=np.float32)
    has_sub_budget_np = np.zeros((n_rows, width), dtype=np.float32)
    indel_budget_np = np.zeros((n_rows, width), dtype=np.float32)
    has_indel_budget_np = np.zeros((n_rows, width), dtype=np.float32)
    seq_idx_np = np.full((n_rows, width), -1, dtype=np.int64)

    cu_seqlens_list = [0]
    total_offset = 0
    sub_indices: list[int] = []
    sub_targets: list[int] = []
    del_indices: list[int] = []
    ins_indices: list[int] = []
    ins_counts: list[int] = []
    ins_targets: list[int] = []

    for r, members in enumerate(rows):
        start = 0
        row_base = r * width
        for seg_num, s_idx in enumerate(members, start=1):
            sample = samples[s_idx]
            seg_len = lengths[s_idx]
            l_u = seg_len - 2
            end = start + seg_len

            toks = encoded_seqs[s_idx]
            if len(toks) != seg_len:
                raise ValueError(
                    f"Encoded length {len(toks)} disagrees with sequence length {seg_len}."
                )

            input_ids_np[r, start:end] = toks
            attention_mask_np[r, start:end] = 1
            segment_ids_np[r, start:end] = seg_num
            res_mask_np[r, start + 1 : end - 1] = True
            slot_mask_np[r, start : end - 1] = True
            locked_mask_np[r, start:end] = sample.locked_mask
            slot_locked_np[r, start : end - 1] = sample.slot_locked
            evo_time_np[r, start:end] = float(sample.t_rem)
            sub_budget_np[r, start:end] = float(sample.sub_budget)
            has_sub_budget_np[r, start:end] = 1.0 if sample.has_sub_budget else 0.0
            indel_budget_np[r, start:end] = float(sample.indel_budget)
            has_indel_budget_np[r, start:end] = 1.0 if sample.has_indel_budget else 0.0
            seq_idx_np[r, start:end] = s_idx

            seg_base = row_base + start
            for pos, aa_idx in sample.sub_edits:
                if not (1 <= pos <= l_u):
                    raise ValueError(f"sub_edits position {pos} out of bounds [1, {l_u}].")
                sub_indices.append(seg_base + pos)
                sub_targets.append(aa_idx)
            for pos in sample.del_indices:
                if not (1 <= pos <= l_u):
                    raise ValueError(f"del_indices position {pos} out of bounds [1, {l_u}].")
                del_indices.append(seg_base + pos)
            for slot, count, aa_idx in sample.ins_edits:
                if not (0 <= slot <= l_u):
                    raise ValueError(f"ins_edits slot {slot} out of bounds [0, {l_u}].")
                ins_indices.append(seg_base + slot)
                ins_counts.append(count)
                ins_targets.append(aa_idx)

            total_offset += seg_len
            cu_seqlens_list.append(total_offset)
            start = end
        if start < width:
            total_offset += width - start
            cu_seqlens_list.append(total_offset)

    return {
        "input_ids": torch.from_numpy(input_ids_np),
        "attention_mask": torch.from_numpy(attention_mask_np),
        "segment_ids": torch.from_numpy(segment_ids_np),
        "cu_seqlens": torch.tensor(cu_seqlens_list, dtype=torch.int32),
        "res_mask": torch.from_numpy(res_mask_np),
        "slot_mask": torch.from_numpy(slot_mask_np),
        "locked_mask": torch.from_numpy(locked_mask_np),
        "slot_locked": torch.from_numpy(slot_locked_np),
        "evo_time": torch.from_numpy(evo_time_np),
        "sub_budget": torch.from_numpy(sub_budget_np),
        "has_sub_budget": torch.from_numpy(has_sub_budget_np),
        "indel_budget": torch.from_numpy(indel_budget_np),
        "has_indel_budget": torch.from_numpy(has_indel_budget_np),
        "sub_indices": torch.tensor(sub_indices, dtype=torch.long),
        "sub_targets": torch.tensor(sub_targets, dtype=torch.long),
        "del_indices": torch.tensor(del_indices, dtype=torch.long),
        "ins_indices": torch.tensor(ins_indices, dtype=torch.long),
        "ins_counts": torch.tensor(ins_counts, dtype=torch.long),
        "ins_targets": torch.tensor(ins_targets, dtype=torch.long),
        "seq_idx": torch.from_numpy(seq_idx_np),
        "seq_t_rem": torch.tensor([s.t_rem for s in samples], dtype=torch.float32),
        "seq_distance_t": torch.tensor([s.distance_t for s in samples], dtype=torch.float32),
        "seq_lengths": torch.tensor([len(s.seq_u) for s in samples], dtype=torch.long),
        "valid_tokens": int(sum(lengths)),
        "num_sequences": n_seqs,
        "mode": "evo",
    }


def _bridge_kwargs_from_cfg(cfg: OplmConfig) -> dict[str, float]:
    """Read optional ``cfg.evo`` bridge settings with spec defaults (pre-Task-4 safe)."""
    evo_cfg = getattr(cfg, "evo", None)
    default_t_min = float(getattr(cfg.model, "evo_t_min", 0.005))
    return {
        "p_flip": float(getattr(evo_cfg, "p_flip", 0.5)),
        "p_drop_budget": float(getattr(evo_cfg, "p_drop_budget", 0.50)),
        "p_indel_only_budget": float(getattr(evo_cfg, "p_indel_only_budget", 0.15)),
        "p_sub_only_budget": float(getattr(evo_cfg, "p_sub_only_budget", 0.10)),
        "p_lock": float(getattr(evo_cfg, "p_lock", 0.50)),
        "t_min": float(getattr(evo_cfg, "t_min", default_t_min)),
        "eps_u": float(getattr(evo_cfg, "eps_u", 0.02)),
    }


class EvoCollator:
    """Worker-side sequence-mode collator: sample CIGAR bridges, then pack and pad."""

    def __init__(
        self,
        tokenizer: OplmTokenizerFast,
        *,
        max_len: int = 2048,
        pack: bool = True,
        pad_to_multiple_of: int | None = None,
        seed: int = 0,
        p_flip: float = 0.5,
        p_drop_budget: float = 0.50,
        p_indel_only_budget: float = 0.15,
        p_sub_only_budget: float = 0.10,
        p_lock: float = 0.50,
        t_min: float = 0.005,
        eps_u: float = 0.02,
    ) -> None:
        self._tokenizer = tokenizer
        self._max_len = max_len
        self._max_seq_len = max_len - 2
        self._pack = pack
        self._pad_to_multiple_of = pad_to_multiple_of
        self._seed = seed
        self._p_flip = p_flip
        self._p_drop_budget = p_drop_budget
        self._p_indel_only_budget = p_indel_only_budget
        self._p_sub_only_budget = p_sub_only_budget
        self._p_lock = p_lock
        self._t_min = t_min
        self._eps_u = eps_u
        self._rng: np.random.Generator | None = None
        self._rng_pid: int | None = None

    def _worker_rng(self) -> np.random.Generator:
        pid = os.getpid()
        if self._rng is None or self._rng_pid != pid:
            joint_index, _ = _joint_stripe()
            self._rng = np.random.default_rng(np.random.SeedSequence([self._seed, joint_index]))
            self._rng_pid = pid
        return self._rng

    def __call__(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        rng = self._worker_rng()
        samples = [
            sample_evo_bridge(
                str(row["seq_a"]),
                str(row["seq_b"]),
                str(row["cigar"]),
                float(row["distance_t"]),
                rng=rng,
                max_seq_len=self._max_seq_len,
                t_min=self._t_min,
                eps_u=self._eps_u,
                p_flip=self._p_flip,
                p_drop_budget=self._p_drop_budget,
                p_indel_only_budget=self._p_indel_only_budget,
                p_sub_only_budget=self._p_sub_only_budget,
                p_lock=self._p_lock,
            )
            for row in rows
        ]
        return collate_evo_batch(
            samples,
            self._tokenizer,
            max_len=self._max_len,
            pack=self._pack,
            pad_to_multiple_of=self._pad_to_multiple_of,
        )


class EvoTokenBatcher(IterableDataset[dict[str, Any]]):
    """Token-budget batcher yielding fixed ``(rows, width)`` packed Evo batches."""

    def __init__(
        self,
        dataset: IterableDataset[dict[str, object]],
        tokenizer: OplmTokenizerFast,
        *,
        rows: int,
        width: int,
        drop_last: bool = True,
        seed: int = 0,
        p_flip: float = 0.5,
        p_drop_budget: float = 0.50,
        p_indel_only_budget: float = 0.15,
        p_sub_only_budget: float = 0.10,
        p_lock: float = 0.50,
        t_min: float = 0.005,
        eps_u: float = 0.02,
    ) -> None:
        super().__init__()
        if rows < 1 or width < 3:
            raise ValueError(
                f"EvoTokenBatcher needs rows >= 1 and width >= 3, got {rows}, {width}."
            )
        self._dataset = dataset
        self._tokenizer = tokenizer
        self._rows = rows
        self._width = width
        self._max_seq_len = width - 2
        self._drop_last = drop_last
        self._seed = seed
        self._epoch = 0
        self._p_flip = p_flip
        self._p_drop_budget = p_drop_budget
        self._p_indel_only_budget = p_indel_only_budget
        self._p_sub_only_budget = p_sub_only_budget
        self._p_lock = p_lock
        self._t_min = t_min
        self._eps_u = eps_u
        self._resume_rows: list[int] | None = None

    @property
    def total_length(self) -> int:
        """Rows in one epoch of the wrapped stream."""
        return int(getattr(self._dataset, "total_length", 0))

    def set_epoch(self, epoch: int) -> None:
        """Forward the epoch to the wrapped dataset's shuffling."""
        self._epoch = epoch
        self._dataset.set_epoch(epoch)  # ty: ignore[unresolved-attribute]  # duck-typed dataset

    def set_resume_rows(self, rows_per_worker: Sequence[int]) -> None:
        """Arm a one-epoch per-worker row skip."""
        self._resume_rows = list(rows_per_worker)
        self._dataset.set_resume_rows(rows_per_worker)  # ty: ignore[unresolved-attribute]

    def set_resume_sources(self, sources: Sequence[Sequence[Sequence[int]] | None]) -> None:
        """Forward per-worker, per-source positions to the wrapped dataset if supported."""
        forward = getattr(self._dataset, "set_resume_sources", None)
        if callable(forward):
            forward(sources)

    def set_reshards(self, reshards: Sequence[Reshard]) -> None:
        """Forward reshard events to the wrapped dataset if supported."""
        forward = getattr(self._dataset, "set_reshards", None)
        if callable(forward):
            forward(reshards)

    def clear_resume_skip(self) -> None:
        """Disarm the resume skip here and in the wrapped dataset."""
        self._resume_rows = None
        self._dataset.clear_resume_skip()  # ty: ignore[unresolved-attribute]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        info = get_worker_info()
        worker_id = info.id if info is not None else 0
        joint_index, _ = _joint_stripe()
        emitted = self._resume_rows[worker_id] if self._resume_rows is not None else 0
        rng = np.random.default_rng(
            np.random.SeedSequence([self._seed, self._epoch, joint_index, emitted])
        )
        filler = RowFiller(self._rows, self._width)
        buffer: list[BridgeSample] = []
        tag = None

        for row in self._dataset:
            position = row.pop(POSITION_KEY, None)
            sample = sample_evo_bridge(
                str(row["seq_a"]),
                str(row["seq_b"]),
                str(row["cigar"]),
                float(row["distance_t"]),  # ty: ignore[invalid-argument-type]
                rng=rng,
                max_seq_len=self._max_seq_len,
                t_min=self._t_min,
                eps_u=self._eps_u,
                p_flip=self._p_flip,
                p_drop_budget=self._p_drop_budget,
                p_indel_only_budget=self._p_indel_only_budget,
                p_sub_only_budget=self._p_sub_only_budget,
                p_lock=self._p_lock,
            )
            length = len(sample.seq_u) + 2
            if not filler.place(length):
                emitted += len(buffer)
                yield self._batch(buffer, (worker_id, emitted, tag))
                filler = RowFiller(self._rows, self._width)
                buffer = []
                filler.place(length)
            buffer.append(sample)
            tag = position
        if buffer and not self._drop_last:
            emitted += len(buffer)
            yield self._batch(buffer, (worker_id, emitted, tag))

    def _batch(self, samples: Sequence[BridgeSample], position: tuple[Any, ...]) -> dict[str, Any]:
        out = collate_evo_batch(
            samples,
            self._tokenizer,
            max_len=self._width,
            pack=True,
            pack_rows=self._rows,
        )
        out["stream_position"] = position
        return out


def build_evo_dataloader(cfg: OplmConfig) -> DataLoader[dict[str, Any]]:
    """Build the Layer 2 evolutionary pair training dataloader from an :class:`OplmConfig`."""
    entries = parse_train_configs(cfg.data.train)
    if not entries:
        raise ValueError("cfg.data.train resolved to no datasets; nothing to train on")

    for entry in entries:
        if entry.sample_members:
            raise ValueError(
                f"data.train.{entry.name}.sample_members is not supported for Evo pair datasets."
            )

    sources = [
        EvoPairDataset(
            entry.path,
            shuffle_shards=cfg.data.shuffle_shards,
            shuffle_rows=cfg.data.shuffle_rows,
            seed=cfg.train.seed,
            drop_remainder=cfg.data.drop_last,
        )
        for entry in entries
    ]

    dataset: IterableDataset[dict[str, object]]
    if len(sources) > 1:
        dataset = InterleavedDataset(
            sources,
            [entry.fraction for entry in entries],
            seed=cfg.train.seed,
            reshuffle_on_refill=cfg.data.reshuffle_on_refill,
            drop_remainder=cfg.data.drop_last,
        )
    else:
        dataset = sources[0]

    width = int(cfg.model.max_position_embeddings)
    rows: int | None = None
    if cfg.train.batch_tokens is not None:
        if cfg.train.batch_tokens % width != 0:
            raise ValueError(
                f"train.batch_tokens ({cfg.train.batch_tokens}) must be a multiple of "
                f"model.max_position_embeddings ({width})"
            )
        rows = cfg.train.batch_tokens // width
    bridge_kwargs = _bridge_kwargs_from_cfg(cfg)
    tokenizer = get_tokenizer()

    if rows is not None:
        batcher = EvoTokenBatcher(
            dataset,
            tokenizer,
            rows=rows,
            width=width,
            drop_last=cfg.data.drop_last,
            seed=cfg.train.seed,
            **bridge_kwargs,
        )
        return cast(
            "DataLoader[dict[str, Any]]",
            _build_dataloader(batcher, _identity_collate, cfg, batch_size=None),
        )

    collator = EvoCollator(
        tokenizer,
        max_len=width,
        pack=cfg.data.pack_sequences,
        pad_to_multiple_of=cfg.data.pad_to_multiple_of,
        seed=cfg.train.seed,
        **bridge_kwargs,
    )
    return cast(
        "DataLoader[dict[str, Any]]",
        _build_dataloader(
            dataset,
            collator,
            cfg,
            batch_size=cfg.train.batch_size,
            drop_last=cfg.data.drop_last,
        ),
    )
