"""End-to-end structural and loader verification for curated ``STRUCTURE_SCHEMA`` v2 datasets."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq

from oplm.data.build.manifest import MANIFEST_NAME, sha256_file
from oplm.fold.data.collate import collate_rows
from oplm.fold.data.complex import STRUCTURE_SCHEMA, table_row_to_complex
from oplm.fold.data.dataset import StructureDataset
from oplm.fold.eval.complex_eval import load_complex_targets
from oplm.fold.eval.targets import load_targets

if TYPE_CHECKING:
    from pathlib import Path

    import pyarrow as pa

_MAX_ROW_GROUP_SIZE = 512
_COMPLEX_COHORT_SUFFIXES: tuple[str, ...] = ("_prot_prot", "_ab_ag", "_na", "_prot_ligand")


def _validate_sym_groups(
    sym_atom_groups: np.ndarray | None,
    sym_group_offsets: np.ndarray | None,
    n_atoms: int,
    ctx: str,
) -> None:
    if sym_atom_groups is None and sym_group_offsets is None:
        return
    if sym_atom_groups is None or sym_group_offsets is None:
        raise ValueError(f"{ctx}: sym_atom_groups and sym_group_offsets must both be set or null")
    if sym_group_offsets.size % 3 != 0:
        raise ValueError(
            f"{ctx}: sym_group_offsets length {sym_group_offsets.size} is not divisible by 3"
        )
    prev_end = 0
    for g in range(0, int(sym_group_offsets.size), 3):
        start = int(sym_group_offsets[g])
        grp_n_atoms = int(sym_group_offsets[g + 1])
        grp_n_perms = int(sym_group_offsets[g + 2])
        if start < prev_end:
            raise ValueError(
                f"{ctx}: sym_group_offsets triplet {g} start {start} < previous end {prev_end}"
            )
        if grp_n_atoms <= 0 or grp_n_perms <= 0:
            raise ValueError(
                f"{ctx}: invalid sym_group_offsets triplet {g}: "
                f"(start={start}, n_atoms={grp_n_atoms}, n_perms={grp_n_perms})"
            )
        span_len = grp_n_atoms * grp_n_perms
        end = start + span_len
        if end > sym_atom_groups.size:
            raise ValueError(
                f"{ctx}: sym_group_offsets triplet {g} ends at {end}, "
                f"exceeding sym_atom_groups size {sym_atom_groups.size}"
            )
        span = sym_atom_groups[start:end]
        if span.size > 0 and (np.any(span < 0) or np.any(span >= n_atoms)):
            raise ValueError(f"{ctx}: sym_atom_groups indices out of bounds [0, {n_atoms})")
        prev_end = end


def _validate_row(table: pa.Table, row_idx: int, *, source: str, is_train: bool) -> None:
    cpx = table_row_to_complex(table, row_idx)
    ctx = f"{source} row {row_idx} ({cpx.id})"
    n_tok = cpx.num_tokens
    n_atoms = cpx.num_atoms
    n_chains = len(cpx.chains)

    for name, arr in (
        ("token_mol_type", cpx.token_mol_type),
        ("token_asym_id", cpx.token_asym_id),
        ("token_entity_id", cpx.token_entity_id),
        ("token_sym_id", cpx.token_sym_id),
        ("token_residue_index", cpx.token_residue_index),
        ("token_center_atom", cpx.token_center_atom),
        ("token_rep_atom", cpx.token_rep_atom),
        ("token_atom_start", cpx.token_atom_start),
        ("token_atom_count", cpx.token_atom_count),
        ("token_frame_valid", cpx.token_frame_valid),
        ("token_lm_pos", cpx.token_lm_pos),
    ):
        if arr.shape != (n_tok,):
            raise ValueError(f"{ctx}: {name} shape {arr.shape}, expected ({n_tok},)")
    if cpx.token_frame_atoms.shape != (n_tok, 3):
        raise ValueError(
            f"{ctx}: token_frame_atoms shape {cpx.token_frame_atoms.shape}, expected ({n_tok}, 3)"
        )

    for name, arr in (
        ("atom_resolved", cpx.atom_resolved),
        ("atom_plddt", cpx.atom_plddt),
        ("atom_element", cpx.atom_element),
        ("atom_charge", cpx.atom_charge),
        ("atom_ref_space_uid", cpx.atom_ref_space_uid),
    ):
        if arr.shape != (n_atoms,):
            raise ValueError(f"{ctx}: {name} shape {arr.shape}, expected ({n_atoms},)")
    if cpx.atom_coords.shape != (n_atoms, 3):
        raise ValueError(
            f"{ctx}: atom_coords shape {cpx.atom_coords.shape}, expected ({n_atoms}, 3)"
        )
    if cpx.atom_ref_pos.shape != (n_atoms, 3):
        raise ValueError(
            f"{ctx}: atom_ref_pos shape {cpx.atom_ref_pos.shape}, expected ({n_atoms}, 3)"
        )
    if cpx.atom_name_chars.shape != (n_atoms, 4):
        raise ValueError(
            f"{ctx}: atom_name_chars shape {cpx.atom_name_chars.shape}, expected ({n_atoms}, 4)"
        )

    if not np.isfinite(cpx.atom_coords).all():
        raise ValueError(f"{ctx}: atom_coords contains non-finite values")
    if not np.all(cpx.atom_coords[~cpx.atom_resolved] == 0.0):
        raise ValueError(f"{ctx}: unresolved atom_coords must be exactly 0.0")
    if not np.isfinite(cpx.atom_ref_pos).all():
        raise ValueError(f"{ctx}: atom_ref_pos contains non-finite values")
    if not np.isfinite(cpx.atom_plddt).all() or np.any(
        (cpx.atom_plddt < 0.0) | (cpx.atom_plddt > 1.0)
    ):
        raise ValueError(f"{ctx}: atom_plddt must be finite and in [0, 1]")

    if n_tok > 0:
        if n_chains == 0 or np.any(cpx.token_asym_id < 0) or np.any(cpx.token_asym_id >= n_chains):
            raise ValueError(f"{ctx}: token_asym_id out of bounds [0, {n_chains})")
        if np.any(cpx.token_atom_count < 0) or np.any(cpx.token_atom_start < 0):
            raise ValueError(f"{ctx}: negative token_atom_start or token_atom_count")
        if np.any(cpx.token_atom_start + cpx.token_atom_count > n_atoms):
            raise ValueError(f"{ctx}: token atom span exceeds num_atoms={n_atoms}")
        if n_atoms > 0:
            if np.any(cpx.token_center_atom < 0) or np.any(cpx.token_center_atom >= n_atoms):
                raise ValueError(f"{ctx}: token_center_atom out of bounds [0, {n_atoms})")
            if np.any(cpx.token_rep_atom < 0) or np.any(cpx.token_rep_atom >= n_atoms):
                raise ValueError(f"{ctx}: token_rep_atom out of bounds [0, {n_atoms})")
            valid_frames = cpx.token_frame_atoms[cpx.token_frame_valid]
            if valid_frames.size > 0 and (
                np.any(valid_frames < 0) or np.any(valid_frames >= n_atoms)
            ):
                raise ValueError(f"{ctx}: valid token_frame_atoms out of bounds [0, {n_atoms})")
        elif bool(cpx.token_frame_valid.any()):
            raise ValueError(f"{ctx}: valid frame present with zero atoms")

    if cpx.token_bonds_src.shape != cpx.token_bonds_dst.shape:
        raise ValueError(f"{ctx}: token_bonds_src/dst length mismatch")
    if cpx.token_bonds_src.size > 0 and (
        np.any(cpx.token_bonds_src < 0)
        or np.any(cpx.token_bonds_src >= n_tok)
        or np.any(cpx.token_bonds_dst < 0)
        or np.any(cpx.token_bonds_dst >= n_tok)
    ):
        raise ValueError(f"{ctx}: token bond index out of bounds [0, {n_tok})")

    if cpx.atom_bonds_src.shape != cpx.atom_bonds_dst.shape:
        raise ValueError(f"{ctx}: atom_bonds_src/dst length mismatch")
    if cpx.atom_bonds_src.size > 0 and (
        np.any(cpx.atom_bonds_src < 0)
        or np.any(cpx.atom_bonds_src >= n_atoms)
        or np.any(cpx.atom_bonds_dst < 0)
        or np.any(cpx.atom_bonds_dst >= n_atoms)
    ):
        raise ValueError(f"{ctx}: atom bond index out of bounds [0, {n_atoms})")

    _validate_sym_groups(cpx.sym_atom_groups, cpx.sym_group_offsets, n_atoms, ctx)

    if is_train:
        if "sampling_weight" not in table.schema.names:
            raise ValueError(f"{ctx}: missing required train column 'sampling_weight'")
        raw_w = table.column("sampling_weight")[row_idx].as_py()
        if raw_w is None:
            raise ValueError(f"{ctx}: null sampling_weight")
        w = float(raw_w)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"{ctx}: sampling_weight must be finite and > 0, got {raw_w!r}")


def _check_parquet_footer(shard: Path) -> pq.ParquetFile:
    pf = pq.ParquetFile(shard)
    missing = [name for name in STRUCTURE_SCHEMA.names if name not in pf.schema_arrow.names]
    if missing:
        raise ValueError(f"{shard}: missing required STRUCTURE_SCHEMA columns: {missing}")
    for rg_idx in range(pf.num_row_groups):
        n_rows = pf.metadata.row_group(rg_idx).num_rows
        if n_rows > _MAX_ROW_GROUP_SIZE:
            raise ValueError(
                f"{shard}: row group {rg_idx} has {n_rows} rows (> {_MAX_ROW_GROUP_SIZE})"
            )
    return pf


def _verify_manifest(out_dir: Path, data_shards: list[Path]) -> bool:
    manifest_path = out_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        return False
    rows = pq.read_table(manifest_path).to_pylist()
    listed_paths: set[str] = set()
    for row in rows:
        rel_path = str(row["path"])
        listed_paths.add(rel_path)
        fp = out_dir / rel_path
        if not fp.is_file():
            raise ValueError(f"manifest entry missing on disk: {rel_path}")
        actual_bytes = fp.stat().st_size
        if actual_bytes != int(row["bytes"]):
            raise ValueError(
                f"manifest byte size mismatch for {rel_path}: {actual_bytes} != {row['bytes']}"
            )
        actual_sha = sha256_file(fp)
        if actual_sha != str(row["sha256"]):
            raise ValueError(f"manifest sha256 mismatch for {rel_path}")
        if row["rows"] is not None:
            actual_rows = pq.ParquetFile(fp).metadata.num_rows
            if actual_rows != int(row["rows"]):
                raise ValueError(
                    f"manifest row count mismatch for {rel_path}: {actual_rows} != {row['rows']}"
                )
    for shard in data_shards:
        rel = shard.relative_to(out_dir).as_posix()
        if rel not in listed_paths:
            raise ValueError(f"data shard missing from {MANIFEST_NAME}: {rel}")
    return True


def verify_dataset_dir(
    out_dir: Path,
    *,
    max_train_rows_check: int = 128,
    crop_size: int = 64,
) -> dict[str, Any]:
    """Verify Parquet contracts, row invariants, live ``oplm`` loaders, and manifest hashes.

    Checks every shard under ``train/`` and ``eval/<cohort>/`` (skipping ``eval/eval_screen_db/``)
    for required ``STRUCTURE_SCHEMA`` columns and ``row_group.num_rows <= 512``, validates up to
    ``max_train_rows_check`` train rows and all eval rows, exercises ``StructureDataset`` +
    ``collate_rows`` on ``train/`` and ``load_targets`` / ``load_complex_targets`` on non-empty
    eval cohorts, and verifies ``manifest.parquet`` if present.
    """
    if max_train_rows_check < 0:
        raise ValueError(f"max_train_rows_check must be >= 0; got {max_train_rows_check}")
    if crop_size < 1:
        raise ValueError(f"crop_size must be >= 1; got {crop_size}")
    if not out_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {out_dir}")

    all_data_shards: list[Path] = []
    train_dir = out_dir / "train"
    train_shards = sorted(train_dir.glob("*.parquet")) if train_dir.is_dir() else []
    train_rows = 0
    checked_train = 0
    for shard in train_shards:
        all_data_shards.append(shard)
        pf = _check_parquet_footer(shard)
        train_rows += pf.metadata.num_rows
        if "sampling_weight" not in pf.schema_arrow.names:
            raise ValueError(f"{shard}: missing required train column 'sampling_weight'")
        if checked_train < max_train_rows_check:
            for rg_idx in range(pf.num_row_groups):
                if checked_train >= max_train_rows_check:
                    break
                rg_tbl = pf.read_row_group(rg_idx)
                limit = min(rg_tbl.num_rows, max_train_rows_check - checked_train)
                for row_idx in range(limit):
                    _validate_row(rg_tbl, row_idx, source=str(shard), is_train=True)
                    checked_train += 1

    eval_dir = out_dir / "eval"
    eval_cohort_dirs: list[Path] = []
    eval_summary: dict[str, dict[str, int]] = {}
    if eval_dir.is_dir():
        eval_cohort_dirs = sorted(
            p for p in eval_dir.iterdir() if p.is_dir() and p.name != "eval_screen_db"
        )
    for cohort_dir in eval_cohort_dirs:
        shards = sorted(cohort_dir.glob("*.parquet"))
        cohort_rows = 0
        for shard in shards:
            all_data_shards.append(shard)
            pf = _check_parquet_footer(shard)
            cohort_rows += pf.metadata.num_rows
            for rg_idx in range(pf.num_row_groups):
                rg_tbl = pf.read_row_group(rg_idx)
                for row_idx in range(rg_tbl.num_rows):
                    _validate_row(rg_tbl, row_idx, source=str(shard), is_train=False)
        if cohort_rows == 0:
            eval_summary[cohort_dir.name] = {"rows": 0, "listed": 0, "selected": 0}
            continue
        if cohort_dir.name.endswith("_monomer") or cohort_dir.name == "casp15_16":
            _, cov = load_targets(cohort_dir)
            eval_summary[cohort_dir.name] = {
                "rows": cohort_rows,
                "listed": cov.listed,
                "selected": cov.selected,
            }
        elif cohort_dir.name.endswith(_COMPLEX_COHORT_SUFFIXES):
            _, cov = load_complex_targets(cohort_dir)
            eval_summary[cohort_dir.name] = {
                "rows": cohort_rows,
                "listed": cov.listed,
                "selected": cov.selected,
            }
        else:
            eval_summary[cohort_dir.name] = {
                "rows": cohort_rows,
                "listed": cohort_rows,
                "selected": cohort_rows,
            }

    collated_bs = 0
    if train_shards and train_rows > 0:
        ds = StructureDataset(
            train_dir, crop_size=crop_size, shuffle_shards=False, shuffle_rows=False
        )
        sample_rows = [row for _, row in zip(range(min(4, train_rows)), ds, strict=False)]
        if not sample_rows:
            raise ValueError(f"{train_dir}: StructureDataset yielded 0 rows for {train_rows} rows")
        batch = collate_rows(sample_rows, crop_size=crop_size)
        collated_bs = int(batch.features.token_mask.shape[0])
        if collated_bs != len(sample_rows):
            raise ValueError(
                f"{train_dir}: collated batch size {collated_bs} != {len(sample_rows)}"
            )

    manifest_checked = _verify_manifest(out_dir, all_data_shards)

    return {
        "status": "ok",
        "train_rows": train_rows,
        "train_rows_checked": checked_train,
        "train_shards": len(train_shards),
        "train_collated_batch_size": collated_bs,
        "eval_cohorts": eval_summary,
        "manifest_checked": manifest_checked,
    }
