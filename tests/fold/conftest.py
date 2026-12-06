"""Real structure Parquet fixtures shared across the fold tests (tests/fixtures/fold/README.md)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow.parquet as pq
import pytest

from oplm.fold.data.ccd import ReferenceConformers
from oplm.fold.data.complex import row_to_complex
from tests.fold.data.conftest import STRUCTURES_PARQUET

if TYPE_CHECKING:
    from collections.abc import Callable

    from oplm.fold.data.complex import MolecularComplex


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    env = os.environ.get("OPLM_FOLD_FIXTURES")
    if not env:
        pytest.skip(
            "OPLM_FOLD_FIXTURES is unset: ESMFold2 golden fixtures unavailable (docs/FOLD.md §7)"
        )
    path = Path(env)
    if not (path / "manifest.json").exists():
        pytest.skip(f"no manifest.json under OPLM_FOLD_FIXTURES={path}")
    return path


@pytest.fixture(scope="session")
def conformers() -> ReferenceConformers:
    return ReferenceConformers.load()


@pytest.fixture(scope="session")
def parsed(conformers: ReferenceConformers) -> Callable[[str], MolecularComplex]:
    """``parsed("1crn")`` -> the real wwPDB fixture complex (cached per session)."""
    rows = {str(r["id"]): r for r in pq.read_table(STRUCTURES_PARQUET).to_pylist()}
    cache: dict[str, MolecularComplex] = {}

    def _parsed(entry_id: str) -> MolecularComplex:
        if entry_id not in cache:
            cache[entry_id] = row_to_complex(rows[entry_id], conformers=conformers)
        return cache[entry_id]

    return _parsed


@pytest.fixture(scope="session")
def fixture_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two self-contained Parquet shards holding the six real PDB fixture entries."""
    root = tmp_path_factory.mktemp("fold_shards")
    table = pq.read_table(STRUCTURES_PARQUET)
    pq.write_table(table.slice(0, 3), root / "shard-00000.parquet", row_group_size=2)
    pq.write_table(table.slice(3, 3), root / "shard-00001.parquet", row_group_size=2)
    return root


@pytest.fixture(scope="session")
def fixture_eval_cameo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Self-contained Parquet eval set holding 1crn (46 fully resolved residues)."""
    root = tmp_path_factory.mktemp("eval_cameo")
    table = pq.read_table(STRUCTURES_PARQUET)
    path = root / "cameo.parquet"
    pq.write_table(table.slice(0, 1), path)
    return path


@pytest.fixture(scope="session")
def fixture_eval_valid(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Self-contained Parquet eval set holding 2ds7 (51 residues, 40 CA resolved)."""
    root = tmp_path_factory.mktemp("eval_valid")
    table = pq.read_table(STRUCTURES_PARQUET)
    path = root / "valid.parquet"
    pq.write_table(table.slice(4, 1), path)
    return path
