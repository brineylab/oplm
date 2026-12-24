"""Held-out targets for monomer evaluation streamed from ``STRUCTURE_SCHEMA`` v2 Parquet shards."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.parquet as pq

from oplm.data.sequence.dataset import ShardedProteinDataset
from oplm.fold.data.complex import _REQUIRED_ROW_KEYS, table_row_to_complex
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

    _metadata_columns = ["id", "chain_ids", "chain_mol_types", "protein_sequences"]
    # (entry_id, chain_id, seq_len, shard_idx, rg_idx, row_idx, chain_idx)
    candidates: list[tuple[str, str, int, int, int, int, int]] = []
    for shard_idx, shard in enumerate(shards):
        pf = pq.ParquetFile(shard)
        missing = [key for key in _REQUIRED_ROW_KEYS if key not in pf.schema_arrow.names]
        if missing:
            raise ValueError(f"missing required STRUCTURE_SCHEMA columns: {', '.join(missing)}")
        for rg_idx in range(pf.num_row_groups):
            rg_meta = pf.read_row_group(rg_idx, columns=_metadata_columns)
            ids = rg_meta.column("id").to_pylist()
            chain_ids_col = rg_meta.column("chain_ids").to_pylist()
            chain_mol_types_col = rg_meta.column("chain_mol_types").to_pylist()
            protein_seqs_col = rg_meta.column("protein_sequences").to_pylist()
            for row_idx in range(rg_meta.num_rows):
                raw_id = ids[row_idx]
                cids = chain_ids_col[row_idx]
                cmts = chain_mol_types_col[row_idx]
                seqs = protein_seqs_col[row_idx]
                if raw_id is None or cids is None or cmts is None or seqs is None:
                    raise ValueError(
                        f"null required metadata value in {shard} row group {rg_idx} row {row_idx}"
                    )
                entry_id = str(raw_id)
                for chain_idx, (cid, mt, seq) in enumerate(zip(cids, cmts, seqs, strict=True)):
                    if int(mt) == MolType.PROTEIN and seq:
                        candidates.append(
                            (entry_id, str(cid), len(seq), shard_idx, rg_idx, row_idx, chain_idx)
                        )
            del rg_meta
    candidates.sort(key=lambda item: (item[0], item[1]))

    coverage = TargetCoverage(target_set=name, listed=len(candidates))
    eligible: list[tuple[str, str, int, int, int, int, int]] = []
    for item in candidates:
        entry_id, chain_id, seq_len = item[0], item[1], item[2]
        if max_length is not None and seq_len > max_length:
            coverage.skipped[f"{entry_id}_{chain_id}"] = (
                f"length {seq_len} > max_length {max_length}"
            )
        else:
            eligible.append(item)
    if limit is not None:
        eligible = eligible[:limit]

    by_rg: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for out_idx, item in enumerate(eligible):
        by_rg.setdefault((item[3], item[4]), []).append((out_idx, item[5], item[6]))

    loaded: list[EvalTarget | None] = [None] * len(eligible)
    prev_shard: int | None = None
    pf_sel: pq.ParquetFile | None = None
    for shard_idx, rg_idx in sorted(by_rg):
        if shard_idx != prev_shard:
            pf_sel = pq.ParquetFile(shards[shard_idx])
            prev_shard = shard_idx
        assert pf_sel is not None
        rg_table = pf_sel.read_row_group(rg_idx)
        for out_idx, row_idx, chain_idx in by_rg[(shard_idx, rg_idx)]:
            complex = table_row_to_complex(rg_table, row_idx)
            loaded[out_idx] = _chain_target(complex, chain_idx, name)
        del rg_table

    targets: list[EvalTarget] = []
    for target in loaded:
        assert target is not None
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
