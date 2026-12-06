"""Held-out targets for monomer evaluation loaded from self-contained Parquet shards."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from oplm.data.sequence.dataset import ShardedProteinDataset
from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.complex import MolecularComplex, row_to_complex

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
    conformers: ReferenceConformers | None = None,
) -> tuple[list[EvalTarget], TargetCoverage]:
    """Load all monomer target chains from a self-contained Parquet file or shard directory.

    Args:
        path: A ``.parquet`` file or directory of ``*.parquet`` shards in ``STRUCTURE_SCHEMA``.
        target_set: Label for the set (defaults to ``Path(path).stem``).
        max_length: Skip chains longer than this many residues (recorded in ``skipped``).
        limit: Keep only the first ``limit`` length-eligible chains in ``(entry, chain)`` order.
        conformers: Reference conformer table; the packaged one when ``None``.

    Raises:
        FileNotFoundError: ``path`` does not exist or contains no Parquet shards.
        ValueError: A row's atom arrays disagree with its chain sequences.
    """
    if max_length is not None and max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    src = Path(path)
    shards = ShardedProteinDataset._discover_shards(src)
    name = src.stem if target_set is None else target_set
    table = conformers or ReferenceConformers.load()

    candidates: list[tuple[MolecularComplex, int]] = []
    for shard in shards:
        for row in pq.read_table(shard).to_pylist():
            complex = row_to_complex(row, conformers=table)
            for chain_idx in range(len(complex.chains)):
                candidates.append((complex, chain_idx))
    candidates.sort(key=lambda item: (item[0].id, item[0].chains[item[1]].chain_id))

    coverage = TargetCoverage(target_set=name, listed=len(candidates))
    eligible: list[tuple[MolecularComplex, int]] = []
    for complex, chain_idx in candidates:
        ch = complex.chains[chain_idx]
        if max_length is not None and len(ch.sequence) > max_length:
            coverage.skipped[f"{complex.id}_{ch.chain_id}"] = (
                f"length {len(ch.sequence)} > max_length {max_length}"
            )
        else:
            eligible.append((complex, chain_idx))
    if limit is not None:
        eligible = eligible[:limit]

    targets: list[EvalTarget] = []
    for complex, chain_idx in eligible:
        target = _chain_target(complex, chain_idx, name, table)
        if int(target.resolved[target.ca_index].sum()) < 3:
            coverage.skipped[target.key] = "fewer than 3 resolved CA atoms"
        else:
            targets.append(target)
    coverage.selected = len(targets)
    return targets, coverage


def _chain_target(
    c: MolecularComplex, chain: int, target_set: str, conformers: ReferenceConformers
) -> EvalTarget:
    sub = c.select_tokens(c.chain_tokens(chain))
    info = c.chains[chain]
    if len(sub.token_res_type) != len(info.sequence):
        raise ValueError(
            f"{c.id}_{info.chain_id}: {len(sub.token_res_type)} tokens for a "
            f"{len(info.sequence)}-residue sequence"
        )
    return EvalTarget(
        target_set=target_set,
        entry_id=c.id,
        chain_id=info.chain_id,
        sequence=info.sequence,
        coords=sub.atom_coords.astype(np.float32),
        resolved=sub.atom_resolved.astype(bool),
        atom_names=sub.atom_names(conformers),
        residue_index=sub.atom_to_token.astype(np.int64),
        ca_index=sub.token_center_atom.astype(np.int64),
    )
