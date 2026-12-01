"""Iterable sequence datasets.

:class:`ShardedProteinDataset` streams rows from one or more parquet shards with
reproducible, rank/worker-aware shuffling and striping. :class:`InterleavedDataset`
samples across several sources according to fixed mixing fractions.

Both are :class:`~torch.utils.data.IterableDataset` subclasses: tokenization
happens later, in the collator (``data/sequence/collate.py``). Rows are yielded as
``{"sequence_id": str, "sequence": str}`` dicts, optionally carrying a
``"masking_weights"`` field (see :func:`ShardedProteinDataset.__init__`).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import distributed as dist
from torch.utils.data import IterableDataset, get_worker_info

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

logger = logging.getLogger(__name__)

# Parquet shard discovery accepts these suffixes (case-insensitive).
_PARQUET_SUFFIXES = frozenset({".parquet", ".parq", ".pq"})

# Optional per-residue masking-weight column (read only when requested).
_WEIGHTS_COLUMN = "masking_weights"

# Optional teacher-distillation columns (read only when requested).
TEACHER_LOGITS_COLUMN = "teacher_logits"
TEACHER_CONTACTS_COLUMN = "teacher_contacts"
TEACHER_NEFF_COLUMN = "teacher_neff"
TEACHER_NEFF_SQRT_L_COLUMN = "teacher_neff_sqrt_l"

# Optional per-cluster member columns (list[str], parallel), read only with ``sample_members``.
MEMBER_IDS_COLUMN = "member_ids"
MEMBER_SEQUENCES_COLUMN = "member_sequences"
# Optional per-subcluster representative columns (list[str], parallel), read only with
# ``sample_members="subcluster_rep"``.
SUBCLUSTER_REP_IDS_COLUMN = "subcluster_rep_ids"
SUBCLUSTER_REP_SEQUENCES_COLUMN = "subcluster_rep_sequences"
# CSR offsets (list[int], length K+1) grouping the member columns into K subclusters; read only
# with ``sample_members="subcluster"``.
SUBCLUSTER_OFFSETS_COLUMN = "subcluster_offsets"
SAMPLE_MEMBERS_MODES = (
    "uniform",
    "subcluster",
    "subcluster_rep",
)  # or a bool; True means "uniform"

# --------------------------------------------------------------------------- #
# Seed mixing (fixed constants — reproducibility contract, do not change)
# --------------------------------------------------------------------------- #

_PHI = 0x9E3779B97F4A7C15  # golden-ratio mix
_PRIME = 0x0100_0003
_MASK32 = 0xFFFF_FFFF
_MASK64 = 0xFFFF_FFFF_FFFF_FFFF
# Member-choice hash: splitmix64 finalizer constants (also part of the reproducibility contract).
_SM_MUL1 = 0xBF58476D1CE4E5B9
_SM_MUL2 = 0x94D049BB133111EB
# Extra value folded into the member hash for the within-subcluster draw.
_SUBCLUSTER_FOLD = 1


def train_data_fingerprint(raw_train: Any) -> str:
    """Hex sha256 identifying the training data by content, not location.

    Hashes each ``data.train`` entry's fraction and the raw parquet footer of each of its
    shards (row counts, row-group layout, statistics), in config order then shard order.
    The same shards at another path hash equal; a re-cut or reordered set does not.
    """
    from oplm.data.config import parse_train_configs

    h = hashlib.sha256()
    for entry in parse_train_configs(raw_train):
        h.update(repr(entry.fraction).encode())
        for shard in ShardedProteinDataset._discover_shards(Path(entry.path)):
            with shard.open("rb") as f:
                f.seek(-8, os.SEEK_END)
                n = int.from_bytes(f.read(4), "little")
                f.seek(-8 - n, os.SEEK_END)
                h.update(f.read(n))
    return h.hexdigest()


def _epoch_seed(base: int, epoch: int) -> int:
    """Mix the base seed with the epoch index into a 32-bit shuffle seed."""
    return ((_PHI ^ base) + epoch * _PRIME) & _MASK32


def _pass_seed(epoch_seed: int, pass_index: int) -> int:
    """Seed of a refilled source's ``pass_index``-th pass within one epoch (pass 0 is the epoch's).

    Mixed so that no (epoch, pass) seed coincides with another epoch's pass-0 seed.
    """
    if pass_index == 0:
        return epoch_seed
    return ((epoch_seed ^ (pass_index * 0x85EB_CA6B)) + pass_index * 0xC2B2_AE35) & _MASK32


def _unit_row_seed(epoch_seed: int, unit_idx: int) -> int:
    """Derive a per-unit row-shuffle seed so different units permute differently."""
    return (epoch_seed + 1009 + unit_idx) & _MASK32


def _read_row_group_table(path: Path, rg_idx: int, columns: list[str]) -> pa.Table:
    """Read one Parquet row group with column pruning and close the handle immediately."""
    return pq.ParquetFile(path).read_row_group(rg_idx, columns=columns)


def _member_index(epoch_seed: int, shard_idx: int, row_idx: int, n: int, *fold: int) -> int:
    """Uniform member of an ``n``-member cluster row, a pure hash of its stream coordinates.

    Folds ``epoch_seed``, ``shard_idx`` and ``row_idx`` through the splitmix64 finalizer, so the
    choice depends on neither rank, worker nor cursor: resume, reshard and any topology serve
    the same member, and every pass (epoch seed) redraws it. Extra ``fold`` values are folded in
    after ``row_idx`` for a further, distinct draw from the same coordinates.
    """
    z = epoch_seed & _MASK64
    for v in (shard_idx, row_idx, *fold):
        z = ((z ^ v) + _PHI) & _MASK64
        z = ((z ^ (z >> 30)) * _SM_MUL1) & _MASK64
        z = ((z ^ (z >> 27)) * _SM_MUL2) & _MASK64
        z ^= z >> 31
    return z % n


# --------------------------------------------------------------------------- #
# Distributed / worker context
# --------------------------------------------------------------------------- #


def _resolve_distributed_context() -> tuple[int, int, int, int]:
    """Resolve the joint ``(rank, world_size, worker_id, num_workers)`` context.

    Rank/world-size come from ``torch.distributed`` when a process group is
    initialized, else from the ``RANK`` / ``WORLD_SIZE`` environment variables,
    else ``(0, 1)``. Worker id/count come from
    :func:`torch.utils.data.get_worker_info`, else ``(0, 1)``.

    Returns:
        ``(rank, world_size, worker_id, num_workers)``.
    """
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))

    info = get_worker_info()
    if info is None:
        worker_id, num_workers = 0, 1
    else:
        worker_id, num_workers = info.id, info.num_workers

    return rank, world_size, worker_id, num_workers


def _joint_stripe() -> tuple[int, int]:
    """Return ``(joint_index, stride)`` for the current ``(rank, worker)``.

    ``joint_index = rank * num_workers + worker_id`` and
    ``stride = world_size * num_workers`` together partition a row stream into
    disjoint, gap-free subsets — one per ``(rank, worker)``.
    """
    rank, world_size, worker_id, num_workers = _resolve_distributed_context()
    joint_index = rank * num_workers + worker_id
    stride = world_size * num_workers
    return joint_index, stride


def _resolve_sample_skip(
    batches_in_epoch: int | None, per_rank_batch: int, num_workers: int, stream_length: int
) -> int:
    """Resolve an armed batch-count skip into this stream's sample-offset skip.

    Shared round-robin arithmetic behind both :meth:`ShardedProteinDataset._resolved_skip`
    and :class:`InterleavedDataset`'s ``__iter__``: each worker computes its own share of
    the globally-armed ``batches_in_epoch``, matching DataLoader's round-robin batch
    assignment across workers, then converts that batch count to a sample count and
    clamps it to ``stream_length``. It must not wrap: a stream that was fully consumed
    when the checkpoint was taken (a cursor exactly on the epoch boundary) resolves to
    a skip equal to ``stream_length``, i.e. an empty stream, so the Trainer's
    ``StopIteration`` path rolls to the next epoch just as the uninterrupted run did.
    Wrapping to 0 would replay the finished epoch, since the next epoch reshuffles.

    Args:
        batches_in_epoch: Globally-armed batch count already consumed this epoch, or
            ``None`` if unarmed.
        per_rank_batch: Samples per batch contributed by one (rank, worker) stream.
        num_workers: DataLoader ``num_workers`` the interrupted run used.
        stream_length: This stream's total sample count for the epoch.

    Returns:
        The resolved sample skip, in ``[0, stream_length]`` (``stream_length`` meaning
        the whole stream was already consumed); ``0`` when unarmed or when
        ``stream_length <= 0``.
    """
    if batches_in_epoch is None:
        return 0
    _, _, worker_id, _ = _resolve_distributed_context()
    batch_count = len(range(worker_id, batches_in_epoch, num_workers))
    skip = batch_count * per_rank_batch
    return min(skip, max(stream_length, 0))


def _resolve_rows_skip(rows_per_worker: Sequence[int], stream_length: int) -> int:
    """This worker's entry of an armed per-worker row-count skip, clamped to its stream.

    Token-mode resume (:meth:`ShardedProteinDataset.set_resume_rows`): the checkpoint records how
    many rows each worker had emitted, so no batch-count arithmetic is involved. Clamped, never
    wrapped, for the reason given in :func:`_resolve_sample_skip`.

    Raises:
        ValueError: ``rows_per_worker`` does not have one entry per DataLoader worker.
    """
    _, _, worker_id, num_workers = _resolve_distributed_context()
    if len(rows_per_worker) != num_workers:
        raise ValueError(
            f"resume rows have {len(rows_per_worker)} entries for {num_workers} DataLoader "
            "workers; the checkpoint's worker count must match data.num_workers"
        )
    return min(int(rows_per_worker[worker_id]), max(stream_length, 0))


@dataclass(frozen=True)
class DataCursor:
    """Position of the training stream, plus the layout it was recorded under.

    Captured at checkpoint time (one per run, not per rank — in sequence mode ranks step in
    lockstep so ``batches_in_epoch`` is the same value everywhere; token mode adds the
    per-rank ``rank_epochs`` and ``worker_rows`` tables) and replayed on resume via
    :meth:`ShardedProteinDataset.set_resume_skip` (sequence mode) or ``set_resume_rows``
    (token mode). A sequence-mode cursor can resume a token-mode run (its position maps onto
    per-worker rows); a token-mode cursor cannot resume a sequence-mode run. A sequence-mode
    cursor resumes only at its own layout (``world_size``, ``num_workers``,
    ``per_rank_batch``, ``seed``). A token-mode cursor needs only the same ``seed``: at another
    world size or worker count its position becomes a :class:`Reshard` event (``reshards``)
    and the live streams stripe the rows the old ones had not consumed.

    Attributes:
        epoch: Epoch index the cursor was captured in.
        batches_in_epoch: Count of batches consumed so far this epoch (per rank; identical
            across ranks in sequence mode, where training steps in lockstep; the rank-0
            count, informational only, in token mode).
        world_size: Number of ranks the interrupted run used.
        num_workers: DataLoader ``num_workers`` the interrupted run used.
        per_rank_batch: Samples per batch contributed by one (rank, worker) stream; 0 in
            token mode.
        seed: Base dataset seed the interrupted run used.
        rank_epochs: Token mode only: each rank's epoch at the save (ranks roll over on their
            own).
        worker_rows: Token mode only: a ranks x workers table of the rows each worker had
            emitted this epoch, the exact position whatever the batch size (draws, for a mix).
        worker_sources: Token mode only: a ranks x workers table of each worker's per-source
            ``[pass, offset]`` (a mix's position tag; ``None`` for a single source or a worker
            that had not produced a batch). ``None`` in cursors from before it existed.
        reshards: Token mode only: the :class:`Reshard` events (as dicts) that still apply to
            some rank's current or later epoch.
        data_fingerprint: Content hash of ``data.train``, or ``None``.
    """

    epoch: int
    batches_in_epoch: int
    world_size: int
    num_workers: int
    per_rank_batch: int
    seed: int
    rank_epochs: list[int] | None = None
    worker_rows: list[list[int]] | None = None
    worker_sources: list[list[list[list[int]] | None]] | None = None
    reshards: list[dict] = field(default_factory=list)
    data_fingerprint: str | None = None


@dataclass(frozen=True)
class Reshard:
    """A layout change: where every old ``(rank, worker)`` stream stood when it happened.

    Replayed as a layer (see :func:`_resolve_layers`), it removes what the old streams had
    consumed from the epoch's global order; the live stride then stripes what is left. Per-stream
    lists are in joint-index order (``rank * num_workers + worker``).

    Attributes:
        stride: The old stream count, ``world_size * num_workers``.
        epochs: Each old stream's epoch at the save.
        rows: Each old stream's rows emitted in that epoch.
        sources: Mix only: per old stream, per source ``[pass, offset]`` (``None`` for a stream
            that had not produced a batch).
    """

    stride: int
    epochs: list[int]
    rows: list[int]
    sources: list[list[list[int]] | None] | None = None


# One applicable reshard event: (stride, consumed rows per old stream), unclamped.
Layer = tuple[int, list[int]]

# "Consumed everything" sentinel; the layer math clamps it to each stream's length.
_FULL = 2**62


def _resolve_layers(
    reshards: Sequence[Reshard], epoch: int, *, source: int | None = None, pass_index: int = 0
) -> list[Layer]:
    """The layers that apply to ``epoch`` (or to one mix source's ``pass_index``-th pass of it).

    An event applies iff ``min(epochs) <= epoch <= max(epochs)``. An old stream already in a
    later epoch consumed all of ``epoch``; one still in an earlier epoch consumed none of it. For a
    stream in ``epoch``, the count is its ``rows`` (or, with ``source``, its ``[pass, offset]`` for
    that source: all of an earlier pass, ``offset`` of this one, none of a later one). Events that
    consumed nothing are dropped: an identity layer would trim the ``drop_remainder`` tail twice.

    Raises:
        ValueError: ``source`` is given but an applicable event has no per-source positions.
    """
    layers: list[Layer] = []
    for reshard in reshards:
        if not min(reshard.epochs) <= epoch <= max(reshard.epochs):
            continue
        if source is None:
            here = reshard.rows
        elif reshard.sources is None:
            raise ValueError("reshard event has no per-source positions for a mixed dataset")
        else:
            here = [
                _FULL if pass_ > pass_index else offset if pass_ == pass_index else 0
                for pass_, offset in (
                    positions[source] if positions is not None else (0, 0)
                    for positions in reshard.sources
                )
            ]
        consumed = [
            _FULL if stream_epoch > epoch else 0 if stream_epoch < epoch else count
            for stream_epoch, count in zip(reshard.epochs, here, strict=True)
        ]
        if any(consumed):
            layers.append((reshard.stride, consumed))
    return layers


def _stripe_lengths(size: int, stride: int, drop_remainder: bool) -> np.ndarray:
    """Length of each of the ``stride`` stripes of ``size`` items."""
    if drop_remainder:
        return np.full(stride, size // stride, dtype=np.int64)
    return (size - np.arange(stride) + stride - 1) // stride


def _layer_bounds(size: int, layer: Layer, drop_remainder: bool) -> tuple[np.ndarray, np.ndarray]:
    """``(lengths, consumed)`` of a layer's stripes over a level of ``size`` items, clamped."""
    stride, consumed = layer
    lengths = _stripe_lengths(size, stride, drop_remainder)
    return lengths, np.minimum(np.asarray(consumed, dtype=np.int64), lengths)


def _level_sizes(total: int, layers: Sequence[Layer], drop_remainder: bool) -> list[int]:
    """The size of each level, starting with ``total``: what each layer leaves of the last."""
    sizes = [total]
    for layer in layers:
        lengths, consumed = _layer_bounds(sizes[-1], layer, drop_remainder)
        sizes.append(int((lengths - consumed).sum()))
    return sizes


def _stream_interval(
    size: int, joint_index: int, stride: int, drop_remainder: bool
) -> tuple[int, int]:
    """Contiguous ``[start, end)`` slice of ``size`` items owned by ``joint_index``."""
    if size <= 0 or joint_index >= stride:
        return 0, 0
    lengths = _stripe_lengths(size, stride, drop_remainder)
    start = int(lengths[:joint_index].sum())
    return start, start + int(lengths[joint_index])


def _project_intervals_back(
    intervals: list[tuple[int, int]],
    size: int,
    layer: Layer,
    drop_remainder: bool,
) -> list[tuple[int, int]]:
    """Map sorted disjoint intervals in ``layer``'s output space back to its input space."""
    if not intervals or size <= 0:
        return []
    lengths, used = _layer_bounds(size, layer, drop_remainder)
    starts = np.cumsum(lengths, dtype=np.int64) - lengths
    keep_lens = lengths - used

    mapped: list[tuple[int, int]] = []
    iv_idx = 0
    n_iv = len(intervals)
    out_cursor = 0
    for r in range(len(lengths)):
        keep_len = int(keep_lens[r])
        if keep_len <= 0:
            continue
        out_lo = out_cursor
        out_hi = out_lo + keep_len
        out_cursor = out_hi
        delta = int(starts[r] + used[r]) - out_lo

        while iv_idx < n_iv and intervals[iv_idx][1] <= out_lo:
            iv_idx += 1
        while iv_idx < n_iv and intervals[iv_idx][0] < out_hi:
            a, b = intervals[iv_idx]
            lo = max(a, out_lo) + delta
            hi = min(b, out_hi) + delta
            if mapped and mapped[-1][1] == lo:
                mapped[-1] = (mapped[-1][0], hi)
            else:
                mapped.append((lo, hi))
            if b <= out_hi:
                iv_idx += 1
            else:
                break
        if iv_idx >= n_iv:
            break
    return mapped


class _ChunkedListColumn:
    """Zero-materialization random-access view over a PyArrow ``list``/``large_list`` column.

    Keeps row-group chunks separate (avoiding ``combine_chunks()`` copies and Arrow's 2 GiB
    32-bit ``StringArray`` chunk limit) and indexes each chunk's offset buffer directly so
    selecting one element never materializes the rest of the row's list into Python objects.
    """

    __slots__ = ("_ends", "_nulls", "_offsets", "_val_nulls", "_values")

    def __init__(self, col: pa.ChunkedArray, *, numeric_values: bool = False) -> None:
        ends: list[int] = []
        offsets: list[np.ndarray] = []
        values: list[Any] = []
        nulls: list[np.ndarray | None] = []
        val_nulls: list[np.ndarray | None] = []
        total = 0
        for chunk in col.chunks:
            n = len(chunk)
            if n == 0:
                continue
            if not isinstance(chunk, (pa.ListArray, pa.LargeListArray)):
                raise TypeError(
                    f"expected Arrow ListArray or LargeListArray, got {type(chunk).__name__}"
                )
            total += n
            ends.append(total)
            offsets.append(chunk.offsets.to_numpy(zero_copy_only=False))
            nulls.append(
                chunk.is_null().to_numpy(zero_copy_only=False) if chunk.null_count else None
            )
            vals = chunk.values
            if numeric_values:
                val_nulls.append(
                    vals.is_null().to_numpy(zero_copy_only=False) if vals.null_count else None
                )
                values.append(vals.to_numpy(zero_copy_only=False))
            else:
                val_nulls.append(None)
                values.append(vals)
        self._ends = ends
        self._offsets = offsets
        self._values = values
        self._nulls = nulls
        self._val_nulls = val_nulls

    def _locate(self, row_idx: int) -> tuple[int, int]:
        if len(self._ends) == 1:
            return 0, row_idx
        c = bisect_right(self._ends, row_idx)
        return c, row_idx - self._ends[c - 1] if c else row_idx

    def span(self, row_idx: int) -> tuple[Any, int, int] | None:
        """Return ``(values_array, lo, hi)`` for ``row_idx``, or ``None`` if the row is null."""
        c, local = self._locate(row_idx)
        null_mask = self._nulls[c]
        if null_mask is not None and null_mask[local]:
            return None
        offs = self._offsets[c]
        return self._values[c], int(offs[local]), int(offs[local + 1])

    def int_slice(self, row_idx: int) -> tuple[np.ndarray, bool] | None:
        """Return ``(values_slice, has_null_element)`` for ``row_idx``, or ``None`` if null."""
        c, local = self._locate(row_idx)
        null_mask = self._nulls[c]
        if null_mask is not None and null_mask[local]:
            return None
        offs = self._offsets[c]
        lo, hi = int(offs[local]), int(offs[local + 1])
        vn = self._val_nulls[c]
        has_null = bool(vn[lo:hi].any()) if vn is not None else False
        return self._values[c][lo:hi], has_null


class ShardedProteinDataset(IterableDataset[dict[str, object]]):
    """Iterable dataset over one or more parquet shards of protein sequences.

    Handles a single parquet file or a directory of shards, loading one shard at
    a time to bound memory. Shuffling is deterministic per ``(seed, epoch)`` and
    identical across runs and ranks; rank/worker striping is explicit (over the
    joint ``(rank, worker)`` index) so coverage does not depend on launcher
    behavior. See docs/data.md, Dataset formats.

    Each shard must contain columns ``sequence_id`` (str) and ``sequence`` (str,
    raw one-letter amino acids). An optional ``masking_weights`` column
    (``list[float]``, one weight per residue) is read only when
    ``load_masking_weights`` is set. With ``sample_members`` each shard instead needs the
    parallel list columns for the configured mode: ``member_ids`` / ``member_sequences``
    for ``True``/``"uniform"``, plus ``subcluster_offsets`` for ``"subcluster"``, or
    ``subcluster_rep_ids`` / ``subcluster_rep_sequences`` for ``"subcluster_rep"``.

    Args:
        path: A single ``.parquet``/``.parq``/``.pq`` file, or a directory of such
            shards.
        shuffle_shards: Shuffle shard *order* each epoch.
        shuffle_rows: Shuffle row order *within* each shard each epoch.
        seed: Base seed for deterministic shuffling.
        load_masking_weights: Read the optional ``masking_weights`` column and
            attach it to each row (``None`` for a row/shard without weights). When
            ``False``, the column is never read, even if present.
        drop_remainder: Give every ``(rank, worker)`` stream the same row count,
            ``total_rows // (world_size * num_workers)``, dropping the epoch's last
            few rows (fewer than one per stream) instead of handing some streams one
            extra row. Uneven streams make ranks finish an epoch at different steps.
        sample_members: ``True``/``"uniform"`` yields one uniformly chosen cluster member per
            served row (phase-2 training on cluster-per-row data) instead of the
            representative; ``"subcluster_rep"`` draws a uniform subcluster representative
            from ``subcluster_rep_ids`` / ``subcluster_rep_sequences``; ``"subcluster"`` picks
            a uniform subcluster, then a uniform member within it. The choice is a pure hash
            of ``(pass seed, shard, row)`` (:func:`_member_index`), so cursors are unaffected.
            Incompatible with ``load_masking_weights`` and with shards carrying
            ``teacher_logits`` or ``teacher_contacts``.
        load_teacher_logits: Read the optional ``teacher_logits`` binary column and attach
            it to each row (``bytes | None``; ``None`` for plain shards, null rows, or rows
            gated out by ``min_teacher_neff`` / ``min_teacher_neff_sqrt_l``). When ``False``,
            teacher columns are never read.
        min_teacher_neff: Optional minimum ``teacher_neff`` threshold for shards carrying
            ``teacher_logits``; rows with missing, non-finite, or smaller values yield
            ``teacher_logits=None``.
        min_teacher_neff_sqrt_l: Optional minimum ``teacher_neff_sqrt_l`` threshold for
            shards carrying ``teacher_logits``; rows with missing, non-finite, or smaller
            values yield ``teacher_logits=None``.

    Raises:
        FileNotFoundError: If ``path`` is neither a parquet file nor a directory
            containing parquet shards.
        ValueError: If ``sample_members`` is not a known mode, is set with
            ``load_masking_weights``, a shard lacks required columns, or a shard carries
            ``teacher_logits`` / ``teacher_contacts`` under ``sample_members`` or lacks gated
            Neff columns.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        shuffle_shards: bool = True,
        shuffle_rows: bool = True,
        seed: int = 0,
        load_masking_weights: bool = False,
        drop_remainder: bool = False,
        sample_members: bool | str = False,
        load_teacher_logits: bool = False,
        load_teacher_contacts: bool = False,
        min_teacher_neff: float | None = None,
        min_teacher_neff_sqrt_l: float | None = None,
    ) -> None:
        super().__init__()
        if not (isinstance(sample_members, bool) or sample_members in SAMPLE_MEMBERS_MODES):
            raise ValueError(
                f"sample_members must be a bool or one of {SAMPLE_MEMBERS_MODES}, "
                f"got {sample_members!r}"
            )
        if sample_members and load_masking_weights:
            raise ValueError("sample_members is incompatible with load_masking_weights")
        self._path = Path(path)
        self._shuffle_shards = shuffle_shards
        self._shuffle_rows = shuffle_rows
        self._seed = seed
        self._load_masking_weights = load_masking_weights
        self._drop_remainder = drop_remainder
        self._sample_members = bool(sample_members)
        self._sample_members_mode: str | None = (
            None
            if not sample_members
            else ("uniform" if sample_members is True else str(sample_members))
        )
        self._load_teacher_logits = load_teacher_logits
        self._load_teacher_contacts = load_teacher_contacts
        self._min_teacher_neff = min_teacher_neff
        self._min_teacher_neff_sqrt_l = min_teacher_neff_sqrt_l
        self._epoch = 0

        # Armed resume skip (Task 3.1): plain instance state, so it pickles into
        # DataLoader worker processes along with the dataset. `None` means
        # unarmed (`__iter__` behaves exactly as before). Set via
        # `set_resume_skip`, resolved per-worker at iteration time by
        # `_resolved_skip`.
        self._resume_batches_in_epoch: int | None = None
        self._resume_per_rank_batch = 0
        self._resume_num_workers = 1
        # Token-mode resume skip: rows already emitted, one entry per DataLoader worker.
        self._resume_rows: list[int] | None = None
        # Reshard events (layout changes) to replay; persist across epochs and resume skips.
        self._reshards: list[Reshard] = []

        shard_paths = self._discover_shards(self._path)

        self._shards: list[Path] = []
        self._rows_per_shard: list[int] = []
        # Non-empty Parquet row-group units: (shard_idx, rg_idx, rg_row_offset, rg_rows).
        self._units: list[tuple[int, int, int, int]] = []
        self._shard_has_weights: list[bool] = []
        self._shard_has_teacher_logits: list[bool] = []
        self._shard_has_teacher_contacts: list[bool] = []
        for shard_idx, shard in enumerate(shard_paths):
            pf = pq.ParquetFile(shard)
            schema_names = set(pf.schema_arrow.names)
            self._shards.append(shard)
            self._rows_per_shard.append(pf.metadata.num_rows)
            rg_offset = 0
            for rg_idx in range(pf.metadata.num_row_groups):
                rg_rows = pf.metadata.row_group(rg_idx).num_rows
                if rg_rows > 0:
                    self._units.append((shard_idx, rg_idx, rg_offset, rg_rows))
                rg_offset += rg_rows
            self._shard_has_weights.append(_WEIGHTS_COLUMN in schema_names)
            has_logits = TEACHER_LOGITS_COLUMN in schema_names
            has_contacts = TEACHER_CONTACTS_COLUMN in schema_names
            self._shard_has_teacher_logits.append(has_logits)
            self._shard_has_teacher_contacts.append(has_contacts)
            if sample_members:
                missing = set(self._member_columns()) - schema_names
                if missing:
                    raise ValueError(
                        f"sample_members={sample_members!r} needs columns "
                        f"{self._member_columns()}; {shard} lacks {sorted(missing)}"
                    )
            uses_logits = load_teacher_logits and has_logits
            uses_contacts = load_teacher_contacts and has_contacts
            if uses_logits or uses_contacts:
                if self._sample_members:
                    bad_col = TEACHER_LOGITS_COLUMN if uses_logits else TEACHER_CONTACTS_COLUMN
                    raise ValueError(
                        f"sample_members={sample_members!r} is incompatible with shards "
                        f"containing {bad_col!r} ({shard}): cluster members "
                        "do not align with representative teacher targets"
                    )
                if min_teacher_neff is not None and TEACHER_NEFF_COLUMN not in schema_names:
                    raise ValueError(
                        f"min_teacher_neff={min_teacher_neff} requires column "
                        f"{TEACHER_NEFF_COLUMN!r}, which is missing from {shard}"
                    )
                if (
                    min_teacher_neff_sqrt_l is not None
                    and TEACHER_NEFF_SQRT_L_COLUMN not in schema_names
                ):
                    raise ValueError(
                        f"min_teacher_neff_sqrt_l={min_teacher_neff_sqrt_l} requires column "
                        f"{TEACHER_NEFF_SQRT_L_COLUMN!r}, which is missing from {shard}"
                    )

        self._total_rows = sum(self._rows_per_shard)

    def _member_columns(self) -> list[str]:
        if self._sample_members_mode == "subcluster_rep":
            return [SUBCLUSTER_REP_IDS_COLUMN, SUBCLUSTER_REP_SEQUENCES_COLUMN]
        cols = [MEMBER_IDS_COLUMN, MEMBER_SEQUENCES_COLUMN]
        if self._sample_members_mode == "subcluster":
            cols.append(SUBCLUSTER_OFFSETS_COLUMN)
        return cols

    @staticmethod
    def _discover_shards(path: Path) -> list[Path]:
        """Resolve ``path`` to a sorted list of parquet shard files."""
        if path.is_dir():
            shards = sorted(p for p in path.iterdir() if p.suffix.lower() in _PARQUET_SUFFIXES)
            if not shards:
                raise FileNotFoundError(f"no parquet shards found in directory {path}")
            return shards
        if path.is_file() and path.suffix.lower() in _PARQUET_SUFFIXES:
            return [path]
        raise FileNotFoundError(f"expected a parquet file or directory of shards, got {path}")

    def __len__(self) -> int:
        """Return the total number of rows across all shards."""
        return self._total_rows

    @property
    def total_length(self) -> int:
        """Total number of rows across all shards (the full, un-striped count)."""
        return self._total_rows

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used to seed shuffling.

        The shuffle seed is a pure function of ``(seed, epoch)``, so the same
        epoch yields the same order across runs and ranks. The trainer calls this
        on each epoch boundary (docs/data.md, Dataset formats).

        Args:
            epoch: Epoch index (0-based).
        """
        self._epoch = epoch

    def set_reshards(self, reshards: Sequence[Reshard]) -> None:
        """Replay these reshard events in every later epoch they apply to.

        Persists across epochs and is not cleared by :meth:`clear_resume_skip`.
        """
        self._reshards = list(reshards)

    def _layers(self, layers: Sequence[Layer] | None) -> Sequence[Layer]:
        return _resolve_layers(self._reshards, self._epoch) if layers is None else layers

    def stream_length(self, layers: Sequence[Layer] | None = None) -> int:
        """Return the number of rows this (rank, worker) stream serves in one epoch (or pass).

        The live stride's share of the last level left by ``layers`` (``None``: this epoch's
        reshard events); with no layers, ``len(range(joint_index, total_rows, stride))``.
        Order-invariant, so independent of shuffling. Must be called in-context (inside a
        DataLoader worker, or single-process): it resolves the current ``(rank, worker)`` via
        :func:`_joint_stripe`.
        """
        joint_index, stride = _joint_stripe()
        size = _level_sizes(self._total_rows, self._layers(layers), self._drop_remainder)[-1]
        if self._drop_remainder:
            return size // stride
        return len(range(joint_index, size, stride))

    def set_resume_skip(self, batches_in_epoch: int, per_rank_batch: int, num_workers: int) -> None:
        """Arm a one-epoch skip so the next ``__iter__`` (in every worker) resumes mid-epoch.

        Stored as plain instance attributes, which pickle into DataLoader worker
        processes along with the dataset — that is how the skip reaches them. Each
        worker resolves its own share of ``batches_in_epoch`` at iteration time
        (see :meth:`_resolved_skip`), using its own ``worker_id``. The skip applies
        to the very next epoch iterated (usually the epoch it was captured in);
        call :meth:`clear_resume_skip` once it has been consumed so later epochs
        are unaffected.

        Args:
            batches_in_epoch: Count of batches this rank's DataLoader has already
                consumed this epoch (from the interrupted run's cursor).
            per_rank_batch: Samples per batch contributed by one (rank, worker)
                stream (the per-device batch size).
            num_workers: DataLoader ``num_workers`` the interrupted run used. Must
                match the resuming run's actual ``num_workers`` for the skip
                arithmetic to be correct; validated by the caller (Task 3.3's
                layout guard), not here.

        Note:
            With ``num_workers > 1``, a resumed ``DataLoader`` always restarts its
            worker round-robin at worker 0 (a fresh iterator/process has no memory
            of which worker was "next"). Each worker's own substream still resumes
            with no row lost or duplicated regardless of where the interruption
            landed, but the *global* interleaving order across workers only
            reproduces the uninterrupted run's batch order bit-for-bit when
            ``batches_in_epoch % num_workers == 0`` (the interruption landed on a
            full worker-cycle boundary). Off that boundary, data content is still
            exact; only which worker's batch appears at which global position can
            shift.
        """
        self._resume_batches_in_epoch = batches_in_epoch
        self._resume_per_rank_batch = per_rank_batch
        self._resume_num_workers = num_workers

    def set_resume_rows(self, rows_per_worker: Sequence[int]) -> None:
        """Arm a one-epoch skip of ``rows_per_worker[worker_id]`` rows in each worker's stream.

        The token-mode counterpart of :meth:`set_resume_skip`: batches hold a varying number of
        rows, so the cursor records rows per worker directly. Pickles into workers the same way;
        cleared by :meth:`clear_resume_skip`.
        """
        self._resume_rows = list(rows_per_worker)

    def clear_resume_skip(self) -> None:
        """Disarm both resume skips; the next ``__iter__`` starts each stream at row 0."""
        self._resume_batches_in_epoch = None
        self._resume_rows = None

    def _resolved_skip(self) -> int:
        """Resolve the armed batch-count (or per-worker row-count) skip into a sample-offset skip.

        Must be called in-context (inside a DataLoader worker, or single-process):
        delegates to :func:`_resolve_sample_skip`, which uses the current worker's
        own ``worker_id`` (via :func:`_resolve_distributed_context`) so each worker
        computes its own share of the globally-armed ``batches_in_epoch``, matching
        DataLoader's round-robin batch assignment across workers. Returns ``0`` when
        unarmed.
        """
        if self._resume_rows is not None:
            return _resolve_rows_skip(self._resume_rows, self.stream_length())
        return _resolve_sample_skip(
            self._resume_batches_in_epoch,
            self._resume_per_rank_batch,
            self._resume_num_workers,
            self.stream_length(),
        )

    def _unit_order(self, epoch_seed: int) -> list[int]:
        """Return row-group unit indices in this epoch's (optionally shuffled) order."""
        n = len(self._units)
        if not self._shuffle_shards:
            return list(range(n))
        generator = torch.Generator()
        generator.manual_seed(epoch_seed)
        return torch.randperm(n, generator=generator).tolist()

    def _unit_row_order(self, n_rows: int, epoch_seed: int, unit_idx: int) -> np.ndarray:
        """Return local row indices for one unit in this epoch's (optional) row order."""
        if not self._shuffle_rows:
            return np.arange(n_rows)
        generator = torch.Generator()
        generator.manual_seed(_unit_row_seed(epoch_seed, unit_idx))
        return torch.randperm(n_rows, generator=generator).numpy()

    def __iter__(self) -> Iterator[dict[str, object]]:
        # Straight to the stream, unlike a mixed source's per-pass arming: a skip equal to the
        # stream length (checkpoint taken on the epoch boundary) must stay an empty stream,
        # not wrap to the next pass.
        yield from self._iter_stream(self._resolved_skip())

    def _iter_pass(
        self, pass_index: int, skip: int = 0, layers: Sequence[Layer] | None = None
    ) -> Iterator[dict[str, object]]:
        """This stream's ``pass_index``-th pass of the epoch, in that pass's own order.

        A source sampled above its row share in an :class:`InterleavedDataset` runs
        out mid-epoch and is read again; each pass gets a fresh unit and row order
        (pass 0 is the epoch's ordinary order), so repeats do not replay one sequence.
        ``layers`` are the pass's reshard layers (``None``: this epoch's own events).
        """
        return self._iter_stream(skip, pass_index=pass_index, layers=layers)

    def _iter_stream(
        self, skip: int, *, pass_index: int = 0, layers: Sequence[Layer] | None = None
    ) -> Iterator[dict[str, object]]:
        """Yield this (rank, worker) stream, skipping its first ``skip`` selected rows.

        Units (Parquet row groups) form a contiguous global logical order. Each reshard layer
        removes the consumed prefix of every old worker's contiguous slice (and, with
        ``drop_remainder``, the trailing remainder), keeping survivors in order. At the live
        level this worker owns one contiguous slice ``[my_start + skip, my_end)``; projecting
        that slice backward through ``layers`` yields sorted disjoint level-0 intervals so
        unowned and skipped row groups are bypassed in O(1) with zero Parquet reads.
        """
        epoch_seed = _pass_seed(_epoch_seed(self._seed, self._epoch), pass_index)
        joint_index, stride = _joint_stripe()
        layers = self._layers(layers)
        sizes = _level_sizes(self._total_rows, layers, self._drop_remainder)
        my_start, my_end = _stream_interval(sizes[-1], joint_index, stride, self._drop_remainder)
        if my_start + skip >= my_end:
            return

        intervals: list[tuple[int, int]] = [(my_start + skip, my_end)]
        for size, layer in reversed(list(zip(sizes[:-1], layers, strict=True))):
            intervals = _project_intervals_back(intervals, size, layer, self._drop_remainder)
        if not intervals:
            return

        base = 0
        iv_ptr = 0
        n_iv = len(intervals)
        for unit_idx in self._unit_order(epoch_seed):
            if iv_ptr >= n_iv:
                return
            rg_rows = self._units[unit_idx][3]
            unit_end = base + rg_rows
            while iv_ptr < n_iv and intervals[iv_ptr][1] <= base:
                iv_ptr += 1
            if iv_ptr < n_iv and intervals[iv_ptr][0] < unit_end:
                order = self._unit_row_order(rg_rows, epoch_seed, unit_idx)
                slices: list[np.ndarray] = []
                while iv_ptr < n_iv and intervals[iv_ptr][0] < unit_end:
                    g_lo, g_hi = intervals[iv_ptr]
                    lo = max(g_lo, base) - base
                    hi = min(g_hi, unit_end) - base
                    slices.append(order[lo:hi])
                    if g_hi <= unit_end:
                        iv_ptr += 1
                    else:
                        break
                selected = slices[0] if len(slices) == 1 else np.concatenate(slices)
                yield from self._read_unit(unit_idx, selected.tolist(), epoch_seed)
            base = unit_end

    def _read_unit(
        self, unit_idx: int, local_indices: list[int], epoch_seed: int
    ) -> Iterator[dict[str, object]]:
        """Read ``local_indices`` from row-group unit ``unit_idx`` (subclass override hook)."""
        shard_idx, rg_idx, rg_row_offset, _ = self._units[unit_idx]
        yield from self._read_rows(shard_idx, rg_idx, rg_row_offset, local_indices, epoch_seed)

    def _read_rows(
        self,
        shard_idx: int,
        rg_idx: int,
        rg_row_offset: int,
        row_indices: list[int],
        epoch_seed: int,
    ) -> Iterator[dict[str, object]]:
        """Read ``row_indices`` (row-group-local) from one row group and yield row dicts.

        With ``sample_members`` each row is one hash-chosen member of its cluster instead.
        """
        if self._sample_members:
            yield from self._read_members(shard_idx, rg_idx, rg_row_offset, row_indices, epoch_seed)
            return
        has_weights = self._load_masking_weights and self._shard_has_weights[shard_idx]
        has_logits = self._load_teacher_logits and self._shard_has_teacher_logits[shard_idx]
        has_contacts = self._load_teacher_contacts and self._shard_has_teacher_contacts[shard_idx]
        has_any_teacher = has_logits or has_contacts
        min_neff = self._min_teacher_neff
        min_neff_sqrt_l = self._min_teacher_neff_sqrt_l
        read_neff = has_any_teacher and min_neff is not None
        read_neff_sqrt_l = has_any_teacher and min_neff_sqrt_l is not None

        columns = ["sequence_id", "sequence"]
        if has_weights:
            columns.append(_WEIGHTS_COLUMN)
        if has_logits:
            columns.append(TEACHER_LOGITS_COLUMN)
        if has_contacts:
            columns.append(TEACHER_CONTACTS_COLUMN)
        if read_neff:
            columns.append(TEACHER_NEFF_COLUMN)
        if read_neff_sqrt_l:
            columns.append(TEACHER_NEFF_SQRT_L_COLUMN)

        table = _read_row_group_table(self._shards[shard_idx], rg_idx, columns)
        seq_ids = table.column("sequence_id")
        sequences = table.column("sequence")
        weights = table.column(_WEIGHTS_COLUMN) if has_weights else None
        teacher_logits_col = table.column(TEACHER_LOGITS_COLUMN) if has_logits else None
        teacher_contacts_col = table.column(TEACHER_CONTACTS_COLUMN) if has_contacts else None
        neff_col = table.column(TEACHER_NEFF_COLUMN) if read_neff else None
        neff_sqrt_l_col = table.column(TEACHER_NEFF_SQRT_L_COLUMN) if read_neff_sqrt_l else None

        for local_idx in row_indices:
            row: dict[str, object] = {
                "sequence_id": seq_ids[local_idx].as_py(),
                "sequence": sequences[local_idx].as_py(),
            }
            if self._load_masking_weights:
                # Column-absent shards (and absent rows) surface None; the
                # collator falls back to uniform weights with a one-time warning.
                row["masking_weights"] = weights[local_idx].as_py() if weights is not None else None
            if self._load_teacher_logits or self._load_teacher_contacts:
                keep = has_any_teacher
                if keep and neff_col is not None and min_neff is not None:
                    neff = neff_col[local_idx].as_py()
                    if neff is None or not math.isfinite(neff) or neff < min_neff:
                        keep = False
                if keep and neff_sqrt_l_col is not None and min_neff_sqrt_l is not None:
                    neff_sqrt_l = neff_sqrt_l_col[local_idx].as_py()
                    if (
                        neff_sqrt_l is None
                        or not math.isfinite(neff_sqrt_l)
                        or neff_sqrt_l < min_neff_sqrt_l
                    ):
                        keep = False
                if self._load_teacher_logits:
                    row[TEACHER_LOGITS_COLUMN] = (
                        teacher_logits_col[local_idx].as_py()
                        if (keep and teacher_logits_col is not None)
                        else None
                    )
                if self._load_teacher_contacts:
                    row[TEACHER_CONTACTS_COLUMN] = (
                        teacher_contacts_col[local_idx].as_py()
                        if (keep and teacher_contacts_col is not None)
                        else None
                    )
            yield row

    def _read_members(
        self,
        shard_idx: int,
        rg_idx: int,
        rg_row_offset: int,
        row_indices: list[int],
        epoch_seed: int,
    ) -> Iterator[dict[str, object]]:
        """Yield one sampled sequence per cluster row, chosen by :func:`_member_index`.

        - ``"uniform"`` (or ``True``): draws ``j = h1 % M`` from ``member_*``.
        - ``"subcluster_rep"``: draws ``k = h1 % K`` from ``subcluster_rep_*``.
        - ``"subcluster"``: draws block ``k = h1 % K`` via ``subcluster_offsets``, then member
          ``offsets[k] + h2 % len(block)``, ``h2`` folding :data:`_SUBCLUSTER_FOLD` into the
          same coordinates.

        Uses :class:`_ChunkedListColumn` to read only the selected element per row without
        materializing the rest of each list into Python objects, and hashes shard-global
        ``rg_row_offset + local_idx`` so draws are invariant to row-group layout.
        """
        path = self._shards[shard_idx]
        cols = self._member_columns()
        id_col_name, seq_col_name = cols[0], cols[1]
        table = _read_row_group_table(path, rg_idx, cols)
        id_lists = _ChunkedListColumn(table.column(id_col_name))
        seq_lists = _ChunkedListColumn(table.column(seq_col_name))
        off_lists = (
            _ChunkedListColumn(table.column(SUBCLUSTER_OFFSETS_COLUMN), numeric_values=True)
            if self._sample_members_mode == "subcluster"
            else None
        )
        for local_idx in row_indices:
            shard_row_idx = rg_row_offset + local_idx
            id_span = id_lists.span(local_idx)
            seq_span = seq_lists.span(local_idx)
            id_len = 0 if id_span is None else id_span[2] - id_span[1]
            seq_len = 0 if seq_span is None else seq_span[2] - seq_span[1]
            if id_span is None or seq_span is None or id_len == 0 or id_len != seq_len:
                raise ValueError(
                    f"{path} row {shard_row_idx}: {id_col_name} ({id_len}) and "
                    f"{seq_col_name} ({seq_len}) must be non-empty and equal length"
                )
            if off_lists is None:
                j = _member_index(epoch_seed, shard_idx, shard_row_idx, id_len)
            else:
                sub_res = off_lists.int_slice(local_idx)
                if sub_res is None:
                    raise ValueError(
                        f"{path} row {shard_row_idx}: {SUBCLUSTER_OFFSETS_COLUMN} None must rise "
                        f"strictly from 0 to len({id_col_name}) = {id_len}"
                    )
                offs, has_null = sub_res
                n_offs = len(offs)
                # Strictly increasing from 0 to len(ids): K >= 1 non-empty blocks.
                # For K == 1 (n_offs == 2), 0 < id_len already holds since id_len >= 1.
                if (
                    has_null
                    or n_offs < 2
                    or int(offs[0]) != 0
                    or int(offs[-1]) != id_len
                    or (n_offs > 2 and not bool(np.all(offs[:-1] < offs[1:])))
                ):
                    raise ValueError(
                        f"{path} row {shard_row_idx}: {SUBCLUSTER_OFFSETS_COLUMN} "
                        f"{offs.tolist()} must rise strictly from 0 to "
                        f"len({id_col_name}) = {id_len}"
                    )
                k = _member_index(epoch_seed, shard_idx, shard_row_idx, n_offs - 1)
                lo, hi = int(offs[k]), int(offs[k + 1])
                j = lo + _member_index(
                    epoch_seed, shard_idx, shard_row_idx, hi - lo, _SUBCLUSTER_FOLD
                )
            id_vals, id_lo, _ = id_span
            seq_vals, seq_lo, _ = seq_span
            row: dict[str, object] = {
                "sequence_id": id_vals[id_lo + j].as_py(),
                "sequence": seq_vals[seq_lo + j].as_py(),
            }
            if self._load_teacher_logits:
                row[TEACHER_LOGITS_COLUMN] = None
            if self._load_teacher_contacts:
                row[TEACHER_CONTACTS_COLUMN] = None
            yield row


# Returned by `_next_or_refill` when a source yields nothing for this (rank,
# worker) even after re-iteration — distinct from any real row dict.
_EXHAUSTED = object()

# Row key of an `InterleavedDataset` row's stream position: `(draws_done, ((pass, offset), ...))`
# after the draw that served it, the offset counting this stream's rows of the source's current
# (layered) pass. The token batcher pops it into its batch's `stream_position`.
POSITION_KEY = "_stream_position"


class InterleavedDataset(IterableDataset[dict[str, object]]):
    """Interleave several iterable datasets by sampling fraction.

    Each step picks a source by its (normalized) fraction and pulls that source's
    next item; an exhausted source is re-initialized so sources of unequal size
    keep mixing at the requested ratio for the whole epoch. Sub-datasets perform
    their own ``(rank, worker)`` striping, so this class strides only the *number
    of steps* per worker. See docs/data.md, Dataset formats.

    Every row carries its stream position under :data:`POSITION_KEY`: ``(draws_done,
    ((pass, offset), ...))``, this stream's draws so far and, per source, its pass and the rows
    this stream has served of that pass. A checkpoint that stores it resumes exactly at any
    layout (:meth:`set_resume_sources`, :meth:`set_reshards`).

    Args:
        datasets: Source iterable datasets (typically :class:`ShardedProteinDataset`).
        fractions: Per-source sampling weights; normalized to sum to 1.0.
        num_samples: Nominal draws per (full) epoch; an epoch serves at most this many rows
            (a draw whose source is exhausted even after a refill serves nothing). Defaults to the
            sum of the sources' ``len()`` when available, else ``0``.
        seed: Base seed for deterministic source selection.
        reshuffle_on_refill: Read each refill of an exhausted source in a fresh order
            (sources that support it, e.g. :class:`ShardedProteinDataset`). Off, every
            pass within an epoch replays the epoch's order, so an oversampled source is
            seen as the same sequence of rows again and again.
        drop_remainder: Give every ``(rank, worker)`` stream the same number of draws,
            ``num_samples // (world_size * num_workers)``, so all ranks run the same
            number of batches per epoch.

    Raises:
        ValueError: If ``datasets`` is empty, ``datasets``/``fractions`` lengths
            differ, a fraction is negative, or the fractions do not sum to a
            positive value.
    """

    def __init__(
        self,
        datasets: Sequence[IterableDataset[dict[str, object]]],
        fractions: Sequence[float],
        *,
        num_samples: int | None = None,
        seed: int = 0,
        reshuffle_on_refill: bool = False,
        drop_remainder: bool = False,
    ) -> None:
        super().__init__()
        if not datasets:
            raise ValueError("InterleavedDataset requires at least one dataset")
        if len(datasets) != len(fractions):
            raise ValueError(
                f"datasets and fractions must have the same length: "
                f"{len(datasets)} != {len(fractions)}"
            )

        self._datasets = list(datasets)
        self._fractions = _normalize_fractions(fractions)
        self._seed = seed
        self._reshuffle_on_refill = reshuffle_on_refill
        self._drop_remainder = drop_remainder
        self._epoch = 0
        self._num_samples = self._default_num_samples() if num_samples is None else int(num_samples)

        # Armed resume skip (Task 3.2): mirrors ShardedProteinDataset's plain
        # instance-attribute state (Task 3.1), so it pickles into DataLoader worker
        # processes along with the dataset. `None` means unarmed. Resolved per-worker,
        # per-source at iteration time in `__iter__` — see `_arm_source_skip`.
        self._resume_batches_in_epoch: int | None = None
        self._resume_per_rank_batch = 0
        self._resume_num_workers = 1
        # Token-mode resume skip: rows already emitted, one entry per DataLoader worker.
        self._resume_rows: list[int] | None = None
        # Per worker, per source `[pass, offset]` (from POSITION_KEY); with it, `_resume_rows`
        # counts draws.
        self._resume_sources: list[Sequence[Sequence[int]] | None] | None = None
        # Reshard events (layout changes) to replay; persist across epochs and resume skips.
        self._reshards: list[Reshard] = []

    def _default_num_samples(self) -> int:
        """Sum of source lengths, or 0 if any source has no defined length."""
        total = 0
        for ds in self._datasets:
            try:
                total += len(ds)  # ty: ignore[invalid-argument-type]  # IterableDataset len is optional
            except TypeError:
                return 0
        return total

    def __len__(self) -> int:
        """Return the nominal number of samples in one mixed epoch."""
        return self._num_samples

    @property
    def total_length(self) -> int:
        """Nominal number of samples in one mixed epoch."""
        return self._num_samples

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch and propagate it to every sub-dataset.

        Args:
            epoch: Epoch index (0-based).
        """
        self._epoch = epoch
        for ds in self._datasets:
            set_epoch = getattr(ds, "set_epoch", None)
            if callable(set_epoch):
                set_epoch(epoch)

    def set_reshards(self, reshards: Sequence[Reshard]) -> None:
        """Replay these reshard events in every later epoch they apply to.

        Each event layers the epoch's draw budget (its ``rows`` are draws) and every source pass
        (its ``sources``). Persists across epochs and is not cleared by :meth:`clear_resume_skip`.
        """
        self._reshards = list(reshards)

    def set_resume_skip(self, batches_in_epoch: int, per_rank_batch: int, num_workers: int) -> None:
        """Arm a one-epoch skip so the next ``__iter__`` (in every worker) resumes mid-epoch.

        Same contract as :meth:`ShardedProteinDataset.set_resume_skip`: stored as plain
        instance attributes (pickled into DataLoader worker processes), resolved
        per-worker at iteration time. Here, the resolved skip additionally determines
        *which* of this worker's already-drawn source ``choices`` were already
        consumed, so each source can be armed with its own sample-count skip — see
        :meth:`_arm_source_skip`. Call :meth:`clear_resume_skip` once consumed so later
        epochs are unaffected.

        Data-exact resume (skipping exactly the already-consumed rows, no loss or
        duplication) holds only for sources that expose the internal sample-skip path
        — currently :class:`ShardedProteinDataset`. Any other ``IterableDataset``
        source instead restarts from position 0 on resume (a logged warning, not an
        error); see :meth:`_arm_source_skip`.

        Args:
            batches_in_epoch: Count of batches this rank's DataLoader has already
                consumed this epoch (from the interrupted run's cursor).
            per_rank_batch: Samples per batch contributed by one (rank, worker) stream.
            num_workers: DataLoader ``num_workers`` the interrupted run used.
        """
        self._resume_batches_in_epoch = batches_in_epoch
        self._resume_per_rank_batch = per_rank_batch
        self._resume_num_workers = num_workers

    def set_resume_rows(self, rows_per_worker: Sequence[int]) -> None:
        """Arm a one-epoch skip of ``rows_per_worker[worker_id]`` rows in each worker's stream.

        The token-mode counterpart of :meth:`set_resume_skip`. A worker's rows are draws from
        the mix. Without :meth:`set_resume_sources`, the count resolves through
        :meth:`_arm_source_skip` like the batch-count skip; with sources armed it is just the
        worker's draw count and bypasses that method. Cleared by :meth:`clear_resume_skip`.
        """
        self._resume_rows = list(rows_per_worker)

    def set_resume_sources(self, sources: Sequence[Sequence[Sequence[int]] | None]) -> None:
        """Arm each worker's per-source ``[pass, offset]`` (its last row's :data:`POSITION_KEY`).

        Armed together with :meth:`set_resume_rows`, whose counts then mean draws: each worker
        skips its draws and starts every source exactly where its tag says, so the resume is
        exact even inside a resharded epoch. A ``None`` entry is a worker that had drawn
        nothing. Cleared by :meth:`clear_resume_skip`.
        """
        self._resume_sources = list(sources)

    def clear_resume_skip(self) -> None:
        """Disarm every resume skip; the next ``__iter__`` starts each stream at step 0.

        Since per-source sample skips are computed fresh inside ``__iter__`` from the
        (now-unarmed) skip rather than stored on the sub-datasets, this also implicitly
        clears any per-source arming — there is nothing further to undo.
        """
        self._resume_batches_in_epoch = None
        self._resume_rows = None
        self._resume_sources = None

    def _arm_source_skip(
        self, source_idx: int, n_samples: int
    ) -> tuple[Iterator[dict[str, object]], int, int]:
        """Return ``(iterator, pass_index, offset)`` for source ``source_idx``, ``n_samples`` in.

        ``n_samples`` counts this worker's draws of the source before the interruption,
        across however many passes (refills) it had already made this epoch. With
        ``reshuffle_on_refill`` each pass has its own order, so the source resumes at pass
        ``n_samples // stream_length``, offset ``n_samples % stream_length``, and later
        refills continue from the following pass; without it every pass is the epoch's
        order and only the offset matters (the returned ``pass_index`` still counts passes,
        for the position tag). Applies to the first iterator only:
        :meth:`_next_or_refill` starts later passes unskipped. Sources without
        ``_iter_pass`` (anything but :class:`ShardedProteinDataset`) restart from position
        0 instead, logged via :data:`logger`, since data-exact resume is unavailable there.

        Args:
            source_idx: Index into ``self._datasets``.
            n_samples: Number of this source's samples already consumed this epoch.
        """
        source = self._datasets[source_idx]
        iter_pass = getattr(source, "_iter_pass", None)
        if callable(iter_pass):
            length = source.stream_length()  # ty: ignore[unresolved-attribute]  # duck-typed with _iter_pass
            pass_index, offset = divmod(n_samples, length) if length > 0 else (0, 0)
            order = pass_index if self._reshuffle_on_refill else 0
            return iter_pass(order, offset), pass_index, offset
        if n_samples > 0:
            logger.warning(
                "InterleavedDataset resume skip: source %d (%s) has no sample-skip "
                "support; data-exact resume is unavailable for it, restarting this "
                "source from position 0 instead of skipping %d already-consumed sample(s).",
                source_idx,
                type(source).__name__,
                n_samples,
            )
        return iter(source), 0, 0

    def _open(
        self, source_idx: int, pass_index: int, offset: int = 0
    ) -> Iterator[dict[str, object]]:
        """Source ``source_idx``'s ``pass_index``-th pass, ``offset`` rows in, with its layers.

        The pass is read in its own order when ``reshuffle_on_refill`` is set (else the epoch's)
        and with the reshard layers of that pass. Sources without ``_iter_pass`` (anything but
        :class:`ShardedProteinDataset`) just restart.
        """
        source = self._datasets[source_idx]
        iter_pass = getattr(source, "_iter_pass", None)
        if not callable(iter_pass):
            return iter(source)
        layers = _resolve_layers(
            self._reshards, self._epoch, source=source_idx, pass_index=pass_index
        )
        return iter_pass(pass_index if self._reshuffle_on_refill else 0, offset, layers)

    def _start_pass(self, source_idx: int) -> int:
        """The first pass of source ``source_idx`` the reshard layers left any rows of."""
        source = self._datasets[source_idx]
        last = 1 + max(
            (
                positions[source_idx][0]
                for reshard in self._reshards
                if min(reshard.epochs) <= self._epoch <= max(reshard.epochs)
                for positions in reshard.sources or ()
                if positions is not None
            ),
            default=-1,
        )
        for pass_index in range(last):
            layers = _resolve_layers(
                self._reshards, self._epoch, source=source_idx, pass_index=pass_index
            )
            total = source.total_length  # ty: ignore[unresolved-attribute]  # ShardedProteinDataset
            drop = source._drop_remainder  # ty: ignore[unresolved-attribute]
            if _level_sizes(total, layers, drop)[-1] > 0:
                return pass_index
        return last

    def __iter__(self) -> Iterator[dict[str, object]]:
        joint_index, stride = _joint_stripe()
        layers = _resolve_layers(self._reshards, self._epoch)
        # The draw budget: what the old streams' draws left of `num_samples`.
        budget = _level_sizes(self._num_samples, layers, self._drop_remainder)[-1]
        if budget <= 0 or joint_index >= budget:
            return

        # One generator per (epoch, rank, worker) so each worker draws an
        # independent source sequence while staying reproducible.
        generator = torch.Generator()
        generator.manual_seed((_epoch_seed(self._seed, self._epoch) + joint_index) & _MASK32)

        if self._drop_remainder:
            n_steps = budget // stride
        else:
            n_steps = len(range(joint_index, budget, stride))
        if n_steps <= 0:
            return
        weights = torch.tensor(self._fractions, dtype=torch.float64)
        choices = torch.multinomial(weights, n_steps, replacement=True, generator=generator)

        n_sources = len(self._datasets)
        if self._resume_sources is not None:
            # Exact per-source positions: skip the draws, start each source where its tag says.
            if self._resume_rows is None:
                raise ValueError("set_resume_sources needs set_resume_rows (the draw counts)")
            skip = _resolve_rows_skip(self._resume_rows, n_steps)
            _, _, worker_id, _ = _resolve_distributed_context()
            tag = self._resume_sources[worker_id]
            if tag is None:  # this worker had drawn nothing
                tag = [(self._start_pass(idx), 0) for idx in range(n_sources)]
            passes = [int(pass_index) for pass_index, _ in tag]
            offsets = [int(offset) for _, offset in tag]
            iters = [self._open(idx, passes[idx], offsets[idx]) for idx in range(n_sources)]
        else:
            if self._resume_rows is not None:
                skip = _resolve_rows_skip(self._resume_rows, n_steps)
            else:
                skip = _resolve_sample_skip(
                    self._resume_batches_in_epoch,
                    self._resume_per_rank_batch,
                    self._resume_num_workers,
                    n_steps,
                )
            armed_skip = self._resume_rows is not None or self._resume_batches_in_epoch is not None
            if layers and armed_skip:
                raise ValueError(
                    "resuming a resharded mix needs per-source positions (set_resume_sources); "
                    "draw counts alone cannot place each source inside a layered pass"
                )
            if skip:
                # Per-source draw counts among the choices already consumed before the
                # interruption; each count is a sample count for that source alone, so
                # `_arm_source_skip` reduces it modulo that source's own stream length.
                counts = torch.bincount(choices[:skip], minlength=n_sources)
                armed = [
                    self._arm_source_skip(idx, int(counts[idx].item())) for idx in range(n_sources)
                ]
                iters = [it for it, _, _ in armed]
                passes = [pass_index for _, pass_index, _ in armed]
                offsets = [offset for _, _, offset in armed]
            else:
                passes = [self._start_pass(idx) for idx in range(n_sources)]
                offsets = [0] * n_sources
                iters = [self._open(idx, passes[idx]) for idx in range(n_sources)]

        draws = skip
        for source_idx in choices[skip:].tolist():
            pass_before = passes[source_idx]
            item = self._next_or_refill(iters, passes, source_idx)
            draws += 1
            if passes[source_idx] != pass_before:
                offsets[source_idx] = 0  # refilled: the new pass's rows count from 0
            if item is _EXHAUSTED:
                continue  # source produced nothing for this (rank, worker)
            offsets[source_idx] += 1
            item[POSITION_KEY] = (draws, tuple(zip(passes, offsets, strict=True)))  # ty: ignore[invalid-assignment]  # a row dict
            yield item  # ty: ignore[invalid-yield]  # _EXHAUSTED sentinel filtered above

    def _next_or_refill(
        self, iters: list[Iterator[dict[str, object]]], passes: list[int], source_idx: int
    ) -> object:
        """Pull the next item from a source, starting its next pass once if exhausted.

        Returns :data:`_EXHAUSTED` if the source yields nothing even after a fresh
        pass (e.g. it serves no rows to this ``(rank, worker)``), avoiding a
        ``StopIteration`` escaping the generator (PEP 479).
        """
        try:
            return next(iters[source_idx])
        except StopIteration:
            passes[source_idx] += 1
            iters[source_idx] = self._open(source_idx, passes[source_idx])
            try:
                return next(iters[source_idx])
            except StopIteration:
                return _EXHAUSTED


def _normalize_fractions(fractions: Sequence[float]) -> list[float]:
    """Validate and normalize sampling fractions to sum to 1.0.

    Args:
        fractions: Per-source weights.

    Returns:
        Fractions scaled to sum to 1.0.

    Raises:
        ValueError: If any fraction is negative or the total is not positive.
    """
    values = [float(f) for f in fractions]
    if any(f < 0 for f in values):
        raise ValueError(f"fractions must be non-negative, got {values}")
    total = sum(values)
    if total <= 0:
        raise ValueError(f"fractions must sum to a positive value, got {total}")
    return [f / total for f in values]
