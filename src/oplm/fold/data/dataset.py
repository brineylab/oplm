"""``StructureDataset``: zero-scan streaming from ``STRUCTURE_SCHEMA`` v2 Parquet shards."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from oplm.data.sequence.dataset import ShardedProteinDataset
from oplm.fold.data.collate import atom_budget
from oplm.fold.data.complex import STRUCTURE_SCHEMA, table_row_to_complex
from oplm.fold.data.crop import crop_complex
from oplm.fold.data.featurize import featurize_complex

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

__all__ = ["StructureDataset"]

_MASK32 = 0xFFFF_FFFF
_SAMPLING_WEIGHT_COLUMN = "sampling_weight"


def _example_seed(epoch_seed: int, shard: int, row: int) -> int:
    """Seed for one example's crop and conformer rotations."""
    mixed = (epoch_seed * 0x9E37_79B1) ^ (shard * 0xC2B2_AE3D) ^ (row * 0x27D4_EB2F)
    return (mixed + 0x1656_67B1) & _MASK32


def _sampling_seed(epoch_seed: int, shard: int, row: int) -> int:
    """Seed for one slot's weighted row selection (distinct from :func:`_example_seed`)."""
    mixed = (epoch_seed * 0x85EB_CA6B) ^ (shard * 0x9E37_79B1) ^ (row * 0xC2B2_AE3D)
    return (mixed + 0x27D4_EB2F) & _MASK32


def _select_weighted_row(
    local_row: int,
    p_keep: np.ndarray,
    cdf: np.ndarray,
    epoch_seed: int,
    shard_idx: int,
    global_row: int,
) -> int:
    """Exact-marginal within-row-group replacement draw for slot ``local_row``."""
    rng = np.random.default_rng(_sampling_seed(epoch_seed, shard_idx, global_row))
    if rng.random() < float(p_keep[local_row]):
        return local_row
    idx = int(np.searchsorted(cdf, rng.random(), side="right"))
    return min(idx, len(cdf) - 1)


class StructureDataset(ShardedProteinDataset):
    """Streaming training examples from ``STRUCTURE_SCHEMA`` v2 Parquet shards.

    Subclasses :class:`ShardedProteinDataset` so rank/worker striping, per-epoch shuffling,
    :class:`InterleavedDataset` mixing, ``drop_remainder``, and the data-exact resume contract are
    inherited directly. ``__init__`` reads Parquet footers only (zero row-group reads), scaling
    to arbitrarily large shard collections.

    Reads only present :data:`STRUCTURE_SCHEMA` columns (plus ``sampling_weight`` when enabled
    and present), skipping extra offline provenance columns. When ``use_sampling_weights=True``
    and a shard carries ``sampling_weight``, each slot performs exact-marginal within-row-group
    replacement sampling (falling back to uniform when all sanitized weights sum to ``<= 0``);
    crop and rotation RNG stays keyed to the slot so duplicate draws are decorrelated.

    Rows are ``{"id": "<entry>_<chain ids>", "example": FoldExample}``; collate with
    :func:`oplm.fold.data.collate.collate_rows`.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        crop_size: int = 384,
        contiguous_prob: float = 0.2,
        spatial_prob: float = 0.4,
        interface_prob: float = 0.4,
        atoms_per_token_budget: int = 24,
        max_chain_length: int = 1024,
        seed: int = 0,
        shuffle_shards: bool = True,
        shuffle_rows: bool = True,
        drop_remainder: bool = False,
        atom_pad_multiple: int = 32,
        use_sampling_weights: bool = True,
    ) -> None:
        for name, value in (
            ("crop_size", crop_size),
            ("atoms_per_token_budget", atoms_per_token_budget),
            ("atom_pad_multiple", atom_pad_multiple),
            ("max_chain_length", max_chain_length),
        ):
            if isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be >= 1, got {value!r}")
        for name, value in (
            ("contiguous_prob", contiguous_prob),
            ("spatial_prob", spatial_prob),
            ("interface_prob", interface_prob),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}")
        if float(contiguous_prob) + float(spatial_prob) + float(interface_prob) <= 0.0:
            raise ValueError(
                "crop probabilities (contiguous_prob, spatial_prob, interface_prob) must sum to > 0"
            )
        if not isinstance(use_sampling_weights, bool):
            raise ValueError(f"use_sampling_weights must be a bool, got {use_sampling_weights!r}")
        super().__init__(
            path,
            shuffle_shards=shuffle_shards,
            shuffle_rows=shuffle_rows,
            seed=seed,
            drop_remainder=drop_remainder,
        )
        self._crop_size = crop_size
        self._contiguous_prob = contiguous_prob
        self._spatial_prob = spatial_prob
        self._interface_prob = interface_prob
        self._atoms_per_token_budget = atoms_per_token_budget
        self._max_chain_length = max_chain_length
        self._atom_pad_multiple = atom_pad_multiple
        self._use_sampling_weights = use_sampling_weights

        schema_col_order = tuple(STRUCTURE_SCHEMA.names)
        self._shard_columns: list[list[str]] = []
        self._shard_has_sampling_weights: list[bool] = []
        for shard in self._shards:
            names = set(pq.ParquetFile(shard).schema_arrow.names)
            has_w = use_sampling_weights and (_SAMPLING_WEIGHT_COLUMN in names)
            cols = [c for c in schema_col_order if c in names]
            if has_w:
                cols.append(_SAMPLING_WEIGHT_COLUMN)
            self._shard_columns.append(cols)
            self._shard_has_sampling_weights.append(has_w)

    def _read_unit(
        self, unit_idx: int, local_indices: list[int], epoch_seed: int
    ) -> Iterator[dict[str, object]]:
        """Read one Parquet row group once and yield cropped, featurized examples."""
        shard_idx, rg_idx, rg_offset, _ = self._units[unit_idx]
        rg_table = pq.ParquetFile(self._shards[shard_idx]).read_row_group(
            rg_idx, columns=self._shard_columns[shard_idx]
        )
        p_keep: np.ndarray | None = None
        cdf: np.ndarray | None = None
        if self._shard_has_sampling_weights[shard_idx]:
            raw_w = (
                rg_table.column(_SAMPLING_WEIGHT_COLUMN)
                .cast(pa.float64())
                .to_numpy(zero_copy_only=False)
            )
            w = np.nan_to_num(raw_w, nan=0.0, posinf=0.0, neginf=0.0)
            w = np.maximum(w, 0.0)
            total_w = float(w.sum())
            if total_w > 0.0:
                p_keep = w / float(w.max())
                cdf = np.cumsum(w) / total_w
                cdf[-1] = 1.0

        budget = atom_budget(self._crop_size, self._atoms_per_token_budget, self._atom_pad_multiple)
        for local_row in local_indices:
            global_row = rg_offset + local_row
            chosen_row = (
                local_row
                if p_keep is None or cdf is None
                else _select_weighted_row(local_row, p_keep, cdf, epoch_seed, shard_idx, global_row)
            )
            complex = table_row_to_complex(rg_table, chosen_row)
            generator = torch.Generator().manual_seed(
                _example_seed(epoch_seed, shard_idx, global_row)
            )
            cropped = crop_complex(
                complex,
                self._crop_size,
                atom_budget=budget,
                contiguous_prob=self._contiguous_prob,
                spatial_prob=self._spatial_prob,
                interface_prob=self._interface_prob,
                generator=generator,
            )
            example = featurize_complex(
                cropped,
                atom_pad_multiple=self._atom_pad_multiple,
                max_chain_length=self._max_chain_length,
                generator=generator,
                full_complex=complex,
            )
            yield {"id": example.id, "example": example}
