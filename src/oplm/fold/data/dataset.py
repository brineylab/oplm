"""``StructureDataset``: single-chain training examples from self-contained Parquet shards."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pyarrow.parquet as pq
import torch

from oplm.data.sequence.dataset import ShardedProteinDataset
from oplm.fold.data.ccd import PROTEIN_1TO3, ReferenceConformers
from oplm.fold.data.complex import row_to_complex
from oplm.fold.data.crop import crop_chain
from oplm.fold.data.featurize import featurize_complex

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

__all__ = ["StructureDataset"]

_MASK32 = 0xFFFF_FFFF


def _example_seed(seed: int, epoch: int, shard: int, row: int) -> int:
    """Seed for one example's chain choice, crop, and conformer rotations."""
    mixed = (
        (seed * 0x9E37_79B1) ^ (epoch * 0x85EB_CA77) ^ (shard * 0xC2B2_AE3D) ^ (row * 0x27D4_EB2F)
    )
    return (mixed + 0x1656_67B1) & _MASK32


def _eligible_chain_indices(
    sequences: list[str],
    atom_resolved: list[bool],
    *,
    atom_counts: dict[str, int],
    unk_atoms: int,
    max_chain_length: int,
    min_resolved_residues: int,
) -> list[int]:
    """Chain indices within ``max_chain_length`` and ``>= min_resolved_residues`` resolved."""
    resolved_arr = np.asarray(atom_resolved, dtype=np.bool_)
    chain_counts = [
        np.fromiter((atom_counts.get(ch, unk_atoms) for ch in seq), dtype=np.int64, count=len(seq))
        for seq in sequences
    ]
    total_atoms = sum(int(c.sum()) for c in chain_counts)
    if resolved_arr.ndim != 1 or resolved_arr.size != total_atoms:
        raise ValueError(f"atom_resolved has {resolved_arr.size} entries, expected {total_atoms}")
    eligible: list[int] = []
    offset = 0
    for idx, (seq, counts) in enumerate(zip(sequences, chain_counts, strict=True)):
        n_res = len(seq)
        n_atoms = int(counts.sum())
        if n_res > 0 and n_res <= max_chain_length:
            if min_resolved_residues <= 0:
                eligible.append(idx)
            else:
                starts = np.cumsum(counts) - counts
                res_flags = resolved_arr[offset : offset + n_atoms].astype(np.int8)
                n_resolved = int((np.add.reduceat(res_flags, starts) > 0).sum())
                if n_resolved >= min_resolved_residues:
                    eligible.append(idx)
        offset += n_atoms
    return eligible


class StructureDataset(ShardedProteinDataset):
    """Single-chain training examples from a self-contained Parquet file or shard directory.

    Subclasses :class:`ShardedProteinDataset` so rank/worker striping, per-epoch shuffling,
    :class:`InterleavedDataset` mixing, ``drop_remainder``, and the data-exact resume contract are
    inherited directly. At initialization, each Parquet row group is scanned for eligible chains
    using only the ``sequences`` and ``atom_resolved`` columns; native per-row-group units are
    preserved so :meth:`_read_unit` reads each row group sequentially once.

    Rows are ``{"id": "<entry>_<chain>", "example": FoldExample}``; collate with
    :func:`oplm.fold.data.collate.collate_rows`.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        crop_size: int = 384,
        contiguous_prob: float = 0.5,
        max_chain_length: int = 1024,
        min_resolved_residues: int = 4,
        seed: int = 0,
        shuffle_shards: bool = True,
        shuffle_rows: bool = True,
        drop_remainder: bool = False,
        conformers: ReferenceConformers | None = None,
        atom_pad_multiple: int = 32,
    ) -> None:
        super().__init__(
            path,
            shuffle_shards=shuffle_shards,
            shuffle_rows=shuffle_rows,
            seed=seed,
            drop_remainder=drop_remainder,
        )
        self._crop_size = crop_size
        self._contiguous_prob = contiguous_prob
        self._conformers = conformers
        self._atom_pad_multiple = atom_pad_multiple

        table = conformers or ReferenceConformers.load()
        atom_counts = {letter: table[code].num_atoms for letter, code in PROTEIN_1TO3.items()}
        unk_atoms = table["UNK"].num_atoms

        filtered_units: list[tuple[int, int, int, int]] = []
        unit_rows: list[list[int]] = []
        unit_chains: list[list[list[int]]] = []
        rows_per_shard = [0] * len(self._shards)
        for shard_idx, rg_idx, rg_offset, _ in self._units:
            meta = pq.ParquetFile(self._shards[shard_idx]).read_row_group(
                rg_idx, columns=["sequences", "atom_resolved"]
            )
            seqs_col = cast("list[list[str]]", meta["sequences"].to_pylist())
            res_col = cast("list[list[bool]]", meta["atom_resolved"].to_pylist())
            elig_rows: list[int] = []
            elig_chains: list[list[int]] = []
            for local_row, (seqs, res) in enumerate(zip(seqs_col, res_col, strict=True)):
                if seqs is None or res is None:
                    raise ValueError(
                        f"{self._shards[shard_idx].name} row {rg_offset + local_row}: "
                        "null sequences or atom_resolved"
                    )
                try:
                    chains = _eligible_chain_indices(
                        seqs,
                        res,
                        atom_counts=atom_counts,
                        unk_atoms=unk_atoms,
                        max_chain_length=max_chain_length,
                        min_resolved_residues=min_resolved_residues,
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"{self._shards[shard_idx].name} row {rg_offset + local_row}: {exc}"
                    ) from exc
                if chains:
                    elig_rows.append(local_row)
                    elig_chains.append(chains)
            if elig_rows:
                filtered_units.append((shard_idx, rg_idx, rg_offset, len(elig_rows)))
                unit_rows.append(elig_rows)
                unit_chains.append(elig_chains)
                rows_per_shard[shard_idx] += len(elig_rows)

        self._units = filtered_units
        self._unit_eligible_rows = unit_rows
        self._unit_eligible_chains = unit_chains
        self._rows_per_shard = rows_per_shard
        self._total_rows = sum(rows_per_shard)

    def _read_unit(
        self, unit_idx: int, local_indices: list[int], epoch_seed: int
    ) -> Iterator[dict[str, object]]:
        """Read one Parquet row group once and yield cropped, featurized examples."""
        shard_idx, rg_idx, rg_offset, _ = self._units[unit_idx]
        elig_rows = self._unit_eligible_rows[unit_idx]
        elig_chains = self._unit_eligible_chains[unit_idx]
        rg_table = pq.ParquetFile(self._shards[shard_idx]).read_row_group(rg_idx)
        table = self._conformers or ReferenceConformers.load()
        self._conformers = table
        for idx in local_indices:
            local_row = elig_rows[idx]
            row = rg_table.slice(local_row, 1).to_pylist()[0]
            complex = row_to_complex(row, conformers=table)
            generator = torch.Generator().manual_seed(
                _example_seed(self._seed, self._epoch, shard_idx, rg_offset + local_row)
            )
            chains = elig_chains[idx]
            chain = chains[int(torch.randint(0, len(chains), (1,), generator=generator))]
            cropped = crop_chain(
                complex,
                chain,
                self._crop_size,
                contiguous_prob=self._contiguous_prob,
                generator=generator,
            )
            example = featurize_complex(
                cropped,
                conformers=table,
                atom_pad_multiple=self._atom_pad_multiple,
                generator=generator,
            )
            yield {"id": example.id, "example": example}
