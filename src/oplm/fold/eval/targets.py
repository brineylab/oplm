"""Held-out targets for monomer evaluation streamed from ``STRUCTURE_SCHEMA`` v2 Parquet shards."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.parquet as pq

from oplm.data.sequence.dataset import ShardedProteinDataset
from oplm.fold.data.complex import table_row_to_complex
from oplm.fold.data.vocab import MolType

if TYPE_CHECKING:
    from oplm.fold.data.complex import MolecularComplex

__all__ = ["EvalTarget", "TargetCoverage", "load_targets"]


@dataclass(frozen=True)
class EvalTarget:
    """One full chain to fold and score: its sequence and reference atoms in ``fold()`` order."""

    target_set: str
    entry_id: str
    chain_id: str
    sequence: str  # one letter per residue, X for unknown
    coords: np.ndarray  # (A, 3) float32 Å; zeros where unresolved
    resolved: np.ndarray  # (A,) bool
    atom_names: list[str]
    residue_index: np.ndarray  # (A,) int64: residue of each atom, 0-based
    ca_index: np.ndarray  # (L,) int64: flat atom index of each residue's CA

    @property
    def key(self) -> str:
        """``<entry>_<chain>``, unique within a target set."""
        return f"{self.entry_id}_{self.chain_id}"


@dataclass
class TargetCoverage:
    """How many chains a target set held, which were skipped and why, and how many were scored."""

    target_set: str
    listed: int
    skipped: dict[str, str] = field(default_factory=dict)
    selected: int = 0


def load_targets(
    path: str | Path,
    *,
    target_set: str | None = None,
    max_length: int | None = None,
    limit: int | None = None,
) -> tuple[list[EvalTarget], TargetCoverage]:
    """Load monomer protein target chains from a Parquet file or shard directory.

    Streams each shard row group by row group via :func:`table_row_to_complex` rather than calling
    ``pq.read_table(shard).to_pylist()``.

    Args:
        path: A ``.parquet`` file or directory of ``*.parquet`` shards in ``STRUCTURE_SCHEMA`` v2.
        target_set: Label for the set (defaults to ``Path(path).stem``).
        max_length: Skip chains longer than this many residues (recorded in ``skipped``).
        limit: Keep only the first ``limit`` length-eligible chains in ``(entry, chain)`` order.

    Raises:
        FileNotFoundError: ``path`` does not exist or contains no Parquet shards.
        ValueError: ``max_length`` or ``limit`` is non-positive, or a chain's token count disagrees
            with its ``protein_sequence``.
    """
    if max_length is not None and max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    src = Path(path)
    shards = ShardedProteinDataset._discover_shards(src)
    name = src.stem if target_set is None else target_set

    candidates: list[tuple[MolecularComplex, int]] = []
    for shard in shards:
        pf = pq.ParquetFile(shard)
        for rg_idx in range(pf.num_row_groups):
            rg_table = pf.read_row_group(rg_idx)
            for row_idx in range(rg_table.num_rows):
                complex = table_row_to_complex(rg_table, row_idx)
                for chain_idx, ch in enumerate(complex.chains):
                    if ch.mol_type == MolType.PROTEIN and ch.protein_sequence:
                        candidates.append((complex, chain_idx))
    candidates.sort(key=lambda item: (item[0].id, item[0].chains[item[1]].chain_id))

    coverage = TargetCoverage(target_set=name, listed=len(candidates))
    eligible: list[tuple[MolecularComplex, int]] = []
    for complex, chain_idx in candidates:
        ch = complex.chains[chain_idx]
        if max_length is not None and len(ch.protein_sequence) > max_length:
            coverage.skipped[f"{complex.id}_{ch.chain_id}"] = (
                f"length {len(ch.protein_sequence)} > max_length {max_length}"
            )
        else:
            eligible.append((complex, chain_idx))
    if limit is not None:
        eligible = eligible[:limit]

    targets: list[EvalTarget] = []
    for complex, chain_idx in eligible:
        target = _chain_target(complex, chain_idx, name)
        if int(target.resolved[target.ca_index].sum()) < 3:
            coverage.skipped[target.key] = "fewer than 3 resolved CA atoms"
        else:
            targets.append(target)
    coverage.selected = len(targets)
    return targets, coverage


def _chain_target(c: MolecularComplex, chain: int, target_set: str) -> EvalTarget:
    sub = c.select_tokens(c.chain_tokens(chain))
    info = c.chains[chain]
    if len(sub.token_res_type) != len(info.protein_sequence):
        raise ValueError(
            f"{c.id}_{info.chain_id}: {len(sub.token_res_type)} tokens for a "
            f"{len(info.protein_sequence)}-residue sequence"
        )
    return EvalTarget(
        target_set=target_set,
        entry_id=c.id,
        chain_id=info.chain_id,
        sequence=info.protein_sequence,
        coords=np.array(sub.atom_coords, dtype=np.float32, copy=True),
        resolved=np.array(sub.atom_resolved, dtype=np.bool_, copy=True),
        atom_names=sub.atom_names(),
        residue_index=np.repeat(
            np.arange(sub.num_tokens, dtype=np.int64),
            sub.token_atom_count.astype(np.int64),
        ),
        ca_index=np.array(sub.token_center_atom, dtype=np.int64, copy=True),
    )
