"""``StructureDataset``: training examples from ``STRUCTURE_SCHEMA`` shards or view manifests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from oplm.data.sequence.dataset import _SUBCLUSTER_FOLD, ShardedProteinDataset, _member_index
from oplm.fold.data.ccd import PROTEIN_1TO3, ReferenceConformers
from oplm.fold.data.complex import STRUCTURE_SCHEMA, row_to_complex
from oplm.fold.data.crop import crop_chain
from oplm.fold.data.featurize import featurize_complex
from oplm.fold.data.views import is_view_parquet, resolve_view_shards

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

__all__ = ["StructureDataset"]

_MASK32 = 0xFFFF_FFFF


@dataclass(frozen=True, slots=True)
class _ViewUnit:
    """Filtered per-row-group cluster index loaded from a ``structure_view_v1`` manifest."""

    local_rows: tuple[int, ...]
    elig_chains: tuple[tuple[int, ...], ...]
    cluster_offsets: tuple[int, ...]
    cluster_key_rows: tuple[int, ...]
    cluster_sub_offsets: tuple[int, ...] | None = None
    subcluster_offsets: tuple[int, ...] | None = None


def _example_seed(epoch_seed: int, shard: int, row: int) -> int:
    """Seed for one example's chain choice, crop, and conformer rotations."""
    mixed = (epoch_seed * 0x9E37_79B1) ^ (shard * 0xC2B2_AE3D) ^ (row * 0x27D4_EB2F)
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
        self._is_view = is_view_parquet(self._path)
        self._unit_eligible_rows: list[list[int]] = []
        self._unit_eligible_chains: list[list[list[int]]] = []
        self._view_units: list[_ViewUnit] = []

        if self._is_view:
            self._init_from_view(
                max_chain_length=max_chain_length,
                min_resolved_residues=min_resolved_residues,
            )
            return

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

    def _init_from_view(self, *, max_chain_length: int, min_resolved_residues: int) -> None:
        """Load active row-group cluster units from a ``structure_view_v1`` manifest."""
        self._shards = resolve_view_shards(self._path)
        view_tbl = pq.read_table(self._path)
        shard_idxs = cast("list[int]", view_tbl["shard_idx"].to_pylist())
        rg_idxs = cast("list[int]", view_tbl["rg_idx"].to_pylist())
        rg_offsets = cast("list[int]", view_tbl["rg_offset"].to_pylist())
        local_rows_col = cast("list[list[int]]", view_tbl["local_rows"].to_pylist())
        chain_lens_col = cast("list[list[list[int]]]", view_tbl["chain_lengths"].to_pylist())
        chain_res_col = cast("list[list[list[int]]]", view_tbl["chain_resolved"].to_pylist())
        clu_offs_col = cast("list[list[int]]", view_tbl["cluster_offsets"].to_pylist())
        clu_sub_col = cast("list[list[int] | None]", view_tbl["cluster_sub_offsets"].to_pylist())
        sub_offs_col = cast("list[list[int] | None]", view_tbl["subcluster_offsets"].to_pylist())

        filtered_units: list[tuple[int, int, int, int]] = []
        view_units: list[_ViewUnit] = []
        rows_per_shard = [0] * len(self._shards)

        for (
            shard_idx,
            rg_idx,
            rg_offset,
            lrows,
            clens,
            cres,
            clu_offs,
            clu_sub_offs,
            sub_offs,
        ) in zip(
            shard_idxs,
            rg_idxs,
            rg_offsets,
            local_rows_col,
            chain_lens_col,
            chain_res_col,
            clu_offs_col,
            clu_sub_col,
            sub_offs_col,
            strict=True,
        ):
            member_chains: list[tuple[int, ...]] = [
                tuple(
                    c_i
                    for c_i, (seq_len, n_res) in enumerate(zip(cl, cr, strict=True))
                    if 0 < seq_len <= max_chain_length
                    and (min_resolved_residues <= 0 or n_res >= min_resolved_residues)
                )
                for cl, cr in zip(clens, cres, strict=True)
            ]

            new_rows: list[int] = []
            new_chains: list[tuple[int, ...]] = []
            new_clu_offs = [0]
            new_key_rows: list[int] = []
            new_clu_sub_offs: list[int] | None = [0] if clu_sub_offs is not None else None
            new_sub_offs: list[int] | None = [0] if sub_offs is not None else None

            if clu_sub_offs is not None and sub_offs is not None:
                assert new_clu_sub_offs is not None and new_sub_offs is not None
                for c in range(len(clu_sub_offs) - 1):
                    s_lo, s_hi = clu_sub_offs[c], clu_sub_offs[c + 1]
                    kept_subs = 0
                    for s in range(s_lo, s_hi):
                        m_lo, m_hi = sub_offs[s], sub_offs[s + 1]
                        sub_start = len(new_rows)
                        for m in range(m_lo, m_hi):
                            if member_chains[m]:
                                new_rows.append(lrows[m])
                                new_chains.append(member_chains[m])
                        if len(new_rows) > sub_start:
                            new_sub_offs.append(len(new_rows))
                            kept_subs += 1
                    if kept_subs > 0:
                        new_clu_sub_offs.append(len(new_sub_offs) - 1)
                        new_clu_offs.append(len(new_rows))
                        new_key_rows.append(lrows[sub_offs[s_lo]])
            else:
                for c in range(len(clu_offs) - 1):
                    m_lo, m_hi = clu_offs[c], clu_offs[c + 1]
                    clu_start = len(new_rows)
                    for m in range(m_lo, m_hi):
                        if member_chains[m]:
                            new_rows.append(lrows[m])
                            new_chains.append(member_chains[m])
                    if len(new_rows) > clu_start:
                        new_clu_offs.append(len(new_rows))
                        new_key_rows.append(lrows[m_lo])

            n_clusters = len(new_clu_offs) - 1
            if n_clusters > 0:
                filtered_units.append((shard_idx, rg_idx, rg_offset, n_clusters))
                view_units.append(
                    _ViewUnit(
                        local_rows=tuple(new_rows),
                        elig_chains=tuple(new_chains),
                        cluster_offsets=tuple(new_clu_offs),
                        cluster_key_rows=tuple(new_key_rows),
                        cluster_sub_offsets=(
                            tuple(new_clu_sub_offs) if new_clu_sub_offs is not None else None
                        ),
                        subcluster_offsets=(
                            tuple(new_sub_offs) if new_sub_offs is not None else None
                        ),
                    )
                )
                rows_per_shard[shard_idx] += n_clusters

        self._units = filtered_units
        self._view_units = view_units
        self._rows_per_shard = rows_per_shard
        self._total_rows = sum(rows_per_shard)

    def _read_unit(
        self, unit_idx: int, local_indices: list[int], epoch_seed: int
    ) -> Iterator[dict[str, object]]:
        """Read one row group once (column-pruned) and yield cropped, featurized examples."""
        shard_idx, rg_idx, rg_offset, _ = self._units[unit_idx]
        chosen_local_rows: list[int] = []
        chosen_chains: list[tuple[int, ...] | list[int]] = []

        if self._is_view:
            vu = self._view_units[unit_idx]
            for c in local_indices:
                key_row = rg_offset + vu.cluster_key_rows[c]
                if vu.cluster_sub_offsets is not None and vu.subcluster_offsets is not None:
                    s_lo, s_hi = vu.cluster_sub_offsets[c], vu.cluster_sub_offsets[c + 1]
                    s_idx = s_lo + (
                        _member_index(epoch_seed, shard_idx, key_row, s_hi - s_lo)
                        if s_hi - s_lo > 1
                        else 0
                    )
                    m_lo, m_hi = vu.subcluster_offsets[s_idx], vu.subcluster_offsets[s_idx + 1]
                    m_idx = m_lo + (
                        _member_index(epoch_seed, shard_idx, key_row, m_hi - m_lo, _SUBCLUSTER_FOLD)
                        if m_hi - m_lo > 1
                        else 0
                    )
                else:
                    m_lo, m_hi = vu.cluster_offsets[c], vu.cluster_offsets[c + 1]
                    m_idx = m_lo + (
                        _member_index(epoch_seed, shard_idx, key_row, m_hi - m_lo)
                        if m_hi - m_lo > 1
                        else 0
                    )
                chosen_local_rows.append(vu.local_rows[m_idx])
                chosen_chains.append(vu.elig_chains[m_idx])
        else:
            elig_rows = self._unit_eligible_rows[unit_idx]
            elig_chains = self._unit_eligible_chains[unit_idx]
            for idx in local_indices:
                chosen_local_rows.append(elig_rows[idx])
                chosen_chains.append(elig_chains[idx])

        pf = pq.ParquetFile(self._shards[shard_idx])
        avail = set(pf.schema_arrow.names)
        cols = [name for name in STRUCTURE_SCHEMA.names if name in avail]
        rg_table = pf.read_row_group(rg_idx, columns=cols)
        selected_rows = rg_table.take(pa.array(chosen_local_rows, type=pa.int32())).to_pylist()
        table = self._conformers or ReferenceConformers.load()
        self._conformers = table
        for row, local_row, chains in zip(
            selected_rows, chosen_local_rows, chosen_chains, strict=True
        ):
            complex = row_to_complex(row, conformers=table)
            generator = torch.Generator().manual_seed(
                _example_seed(epoch_seed, shard_idx, rg_offset + local_row)
            )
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
