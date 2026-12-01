# Row-Group Streaming and Contiguous Worker Partitioning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate `O(world_size * num_workers)` Parquet shard-read amplification and ~10× RAM bloat in `ShardedProteinDataset` by reading individual Parquet row groups and partitioning each epoch's surviving logical stream into contiguous per-worker slices.

**Architecture:** `ShardedProteinDataset.__init__` discovers non-empty `(shard_idx, rg_idx, rg_row_offset, rg_rows)` units from Parquet footer metadata with zero extra I/O. `_iter_stream` computes each `(rank, worker)`'s contiguous slice of the final surviving stream, projects it backward through stacked `Reshard` layers as sorted disjoint level-0 intervals via linear two-pointer merging, skips unowned/consumed units in O(1), and reads only overlapping row groups through a stateless `_read_row_group_table` helper and `_read_unit` subclass hook. `StructureDataset` adapts cleanly via `_read_unit` + shard-granular eligible units; `DataCursor`, `Reshard`, `InterleavedDataset`, and `Trainer` schemas remain unchanged.

**Tech Stack:** Python 3.11+, NumPy, PyArrow (`pyarrow.parquet.ParquetFile.read_row_group`), PyTorch (`IterableDataset`), pytest, ruff, ty.

**Spec:** [`docs/superpowers/specs/2026-11-30-row-group-contiguous-striping-design.md`](../specs/2026-11-30-row-group-contiguous-striping-design.md)

## Global Constraints

- Clean cutover: contiguous partitioning + row-group streaming only (no legacy modulo compatibility path).
- Zero schema changes to `DataCursor`, `Reshard`, `InterleavedDataset`, `TokenBatcher`, `MLMCollator`, `Trainer`, or `OplmConfig`.
- Stateless row-group reads: `ParquetFile` handles must not remain open across `yield` boundaries.
- Preserve exact PR #158 OPA `sample_members` behavior across all four modes (`False`, `True`/`"uniform"`, `"subcluster_rep"`, `"subcluster"`), including `_ChunkedListColumn` zero-materialization indexing, strict Parquet column pruning, and shard-global `rg_row_offset + local_idx` in `_member_index` and validation errors.
- Preserve `shuffle_shards=False, shuffle_rows=False` natural shard-then-row order (`0 .. total_rows - 1`) and exact sequence-eval disjoint coverage.
- `from __future__ import annotations`, full type hints, line length 100, no `os.path`, clean `ruff check src/`, `ruff format --check`, `ty check src/`, `tests/test_docs.py`, and fast `pytest`.

## Review Focus

1. **Multiple surviving reshard intervals landing inside one row group** — reading that row group once and yielding both slices in exact order without duplicate reads or dropped rows (pinned in Task 1).
2. **`stride > num_row_groups` (including `stride > total_rows`) under both `drop_remainder=False` and `True`** — empty workers must perform zero Parquet reads and non-empty workers must partition exact rows without overlap (pinned in Task 1).
3. **Zero-row Parquet shard or empty row group mixed with non-empty shards** — init-time schema checks still run, empty units are omitted, and `_read_row_group_table` is never called for them (pinned in Task 1).
4. **Validation error inside a non-zero row group of `sample_members`** (bad `subcluster_offsets` or empty member list) — `ValueError` message must report the shard-global row index `rg_row_offset + local_idx`, not `local_idx` (pinned in Task 2).
5. **Column pruning across multi-RG reads for OPA modes and distillation** — every `_read_row_group_table` call receives the exact minimal pruned column list (pinned in Task 2).

---

### Task 1: Contiguous Interval Projection & Row-Group Streaming in `ShardedProteinDataset`

**Files:**
- Modify: `src/oplm/data/sequence/dataset.py`
- Modify: `tests/data/sequence/test_dataset.py`
- Modify: `tests/data/sequence/test_reshard.py`
- Modify: `tests/data/sequence/test_reshard_stress.py`
- Modify: `tests/data/test_resume_cursor.py`

**Interfaces:**
- Consumes: existing `_stripe_lengths`, `_layer_bounds`, `_level_sizes`, `_resolve_layers`, `_joint_stripe`, `_ChunkedListColumn`, `_member_index` in `src/oplm/data/sequence/dataset.py`.
- Produces:
  - `_read_row_group_table(path: Path, rg_idx: int, columns: list[str]) -> pa.Table`
  - `_stream_interval(size: int, joint_index: int, stride: int, drop_remainder: bool) -> tuple[int, int]`
  - `_project_intervals_back(intervals: list[tuple[int, int]], size: int, layer: Layer, drop_remainder: bool) -> list[tuple[int, int]]`
  - `ShardedProteinDataset._units: list[tuple[int, int, int, int]]` — `(shard_idx, rg_idx, rg_row_offset, rg_rows)`
  - `ShardedProteinDataset._unit_order(self, epoch_seed: int) -> list[int]`
  - `ShardedProteinDataset._unit_row_order(self, n_rows: int, epoch_seed: int, unit_idx: int) -> np.ndarray`
  - `ShardedProteinDataset._read_unit(self, unit_idx: int, local_indices: list[int], epoch_seed: int) -> Iterator[dict[str, object]]`
  - `ShardedProteinDataset._read_rows(self, shard_idx: int, rg_idx: int, rg_row_offset: int, row_indices: list[int], epoch_seed: int) -> Iterator[dict[str, object]]`
  - `ShardedProteinDataset._read_members(self, shard_idx: int, rg_idx: int, rg_row_offset: int, row_indices: list[int], epoch_seed: int) -> Iterator[dict[str, object]]`

- [ ] **Step 1: Write failing tests for row-group streaming, contiguous partitioning, and edge cases**

  1. In `tests/data/sequence/test_dataset.py`, add:
     - `test_row_group_contiguous_read_amplification(tmp_path, monkeypatch)`: write 4 shards × 40 rows with `row_group_size=10` (`16` RGs, `160` rows total). Iterate all `(rank, worker)` streams for `stride = 8` (`world_size=4, num_workers=2`) while spying on `dataset_mod._read_row_group_table`. Assert every row appears exactly once, `len(calls) <= 16 + 8 - 1`, and each worker reads `<= 3` RGs.
     - `test_stride_exceeds_row_groups_and_total_rows(tmp_path, monkeypatch)`: parametrize `drop_remainder in [False, True]` on 1 shard × 2 RGs (5 rows total) with `stride = 8`. Assert union == all 5 rows (`drop_remainder=False`) or 0 rows (`drop_remainder=True`), and workers with `stream_length() == 0` trigger 0 `_read_row_group_table` calls.
     - `test_empty_shard_and_empty_row_group_skipped(tmp_path, monkeypatch)`: write one empty 0-row shard + one shard containing an empty row group alongside non-empty row groups (via `pq.ParquetWriter` writing a 0-row batch between non-empty batches). Assert `len(ds)` equals non-empty rows, all non-empty rows are yielded once, and `_read_row_group_table` is never called on the empty shard or empty RG.
  2. In `tests/data/test_resume_cursor.py`, update `test_resumed_stream_is_baseline_suffix` and `test_skip_avoids_reading_fully_skipped_shards` to use `_unit_order` / `_units` and spy on `dataset_mod._read_row_group_table`, and add `test_mid_shard_skip_never_reads_skipped_row_groups(tmp_path, monkeypatch)` writing 1 shard of 30 rows with `row_group_size=10`, skipping `12` rows (`shuffle_shards=False`), and asserting `_read_row_group_table` is called only for `rg_idx in [1, 2]` (2 calls, never `rg_idx == 0`).
  3. In `tests/data/sequence/test_reshard.py`:
     - Update `_TODAYS_STREAMS` for `(3, 0)`, `(3, 2)`, `(4, 0)`, `(4, 3)` to contiguous slices of `_TODAYS_STREAMS[(1, 0)]` (using `_stripe_lengths(97, stride, False)` starts: `stride=3` lengths `[33, 32, 32]` -> `(3, 0)` is `[0:33]`, `(3, 2)` is `[65:97]`; `stride=4` lengths `[25, 24, 24, 24]` -> `(4, 0)` is `[0:25]`, `(4, 3)` is `[73:97]`).
     - Add `test_reshard_multiple_surviving_intervals_in_single_row_group(tmp_path, monkeypatch)`: write 1 single-RG shard of 20 rows, apply `Reshard(stride=4, epochs=[0]*4, rows=[2, 1, 3, 0])`, iterate live worker `(rank=0, world=2)` while counting `_read_row_group_table` calls. Assert `_read_row_group_table` is called **once**, exact remaining rows match full-epoch minus consumed, and order matches the level-0 surviving sequence.
  4. In `tests/data/sequence/test_reshard_stress.py`, update `mix_root` (or add a multi-RG fixture variant) so shards have multiple row groups (`row_group_size=7` on 37-row and 53-row sources) so all 40 seeded multi-phase stress tests exercise multi-RG contiguous reshards.

- [ ] **Step 2: Run the new/updated tests to verify they fail**

  Run: `PYTHONPATH=.worktrees/feat-row-group-contiguous-striping/src .venv/bin/python -m pytest -q .worktrees/feat-row-group-contiguous-striping/tests/data/sequence/test_dataset.py .worktrees/feat-row-group-contiguous-striping/tests/data/sequence/test_reshard.py .worktrees/feat-row-group-contiguous-striping/tests/data/test_resume_cursor.py`
  Expected: FAIL (`AttributeError: module has no attribute '_read_row_group_table'` / contiguous stream mismatch).

- [ ] **Step 3: Implement contiguous partitioning, backward interval projection, and row-group streaming in `src/oplm/data/sequence/dataset.py`**

  - Add `_unit_row_seed(epoch_seed: int, unit_idx: int) -> int` (`(epoch_seed + 1009 + unit_idx) & _MASK32`, replacing `_shard_row_seed`).
  - Add `_read_row_group_table(path: Path, rg_idx: int, columns: list[str]) -> pa.Table` returning `pq.ParquetFile(path).read_row_group(rg_idx, columns=columns)`.
  - Replace `_survivors_before` with:
    - `_stream_interval(size: int, joint_index: int, stride: int, drop_remainder: bool) -> tuple[int, int]` using `_stripe_lengths(size, stride, drop_remainder)` to compute `(start, start + length)` for `joint_index`.
    - `_project_intervals_back(intervals: list[tuple[int, int]], size: int, layer: Layer, drop_remainder: bool) -> list[tuple[int, int]]`: linear two-pointer merge mapping sorted disjoint output intervals back through each non-empty surviving slice `[starts[r] + used[r], starts[r] + lengths[r])` with adjacent-interval coalescing.
  - In `ShardedProteinDataset.__init__`, populate `self._units: list[tuple[int, int, int, int]]` from `pf.metadata.num_row_groups` / `pf.metadata.row_group(rg_idx).num_rows` (omitting `rg_rows == 0` while still advancing `rg_row_offset`).
  - Replace `_shard_order` / `_row_order` with `_unit_order(self, epoch_seed: int) -> list[int]` and `_unit_row_order(self, n_rows: int, epoch_seed: int, unit_idx: int) -> np.ndarray`.
  - Rewrite `_iter_stream` to:
    1. Compute `sizes = _level_sizes(self._total_rows, layers, self._drop_remainder)`, `my_start, my_end = _stream_interval(sizes[-1], joint_index, stride, self._drop_remainder)`.
    2. Apply `skip`: if `my_start + skip >= my_end`, return immediately.
    3. Project `[(my_start + skip, my_end)]` backward through `reversed(list(zip(sizes[:-1], layers, strict=True)))`.
    4. Walk `unit_idx` in `self._unit_order(epoch_seed)` with a monotonic interval pointer `iv_ptr`, skipping non-overlapping units in O(1), gathering all overlapping local slices for each touched unit from `_unit_row_order`, and yielding from `self._read_unit(unit_idx, selected.tolist(), epoch_seed)`.
  - Implement `_read_unit(self, unit_idx: int, local_indices: list[int], epoch_seed: int)` dispatching to `_read_rows(shard_idx, rg_idx, rg_row_offset, local_indices, epoch_seed)`.
  - Update `_read_rows` and `_read_members` to call `_read_row_group_table(path, rg_idx, columns)` and compute `shard_row_idx = rg_row_offset + local_idx` for `_member_index` and error messages in `_read_members`.

- [ ] **Step 4: Run sequence dataset, reshard, reshard-stress, and resume-cursor tests**

  Run: `PYTHONPATH=.worktrees/feat-row-group-contiguous-striping/src .venv/bin/python -m pytest -q .worktrees/feat-row-group-contiguous-striping/tests/data/sequence/test_dataset.py .worktrees/feat-row-group-contiguous-striping/tests/data/sequence/test_reshard.py .worktrees/feat-row-group-contiguous-striping/tests/data/sequence/test_reshard_stress.py .worktrees/feat-row-group-contiguous-striping/tests/data/test_resume_cursor.py`
  Expected: ALL PASS.

- [ ] **Step 5: Commit Task 1**

  ```bash
  git add src/oplm/data/sequence/dataset.py tests/data/sequence/test_dataset.py tests/data/sequence/test_reshard.py tests/data/sequence/test_reshard_stress.py tests/data/test_resume_cursor.py
  git commit -m "feat(data): row-group streaming and contiguous worker partitioning"
  ```

---

### Task 2: `StructureDataset` Compatibility Adapter & OPA Multi-RG Invariance Tests

**Files:**
- Modify: `src/oplm/fold/data/dataset.py:625-645`
- Modify: `tests/data/sequence/test_loaders.py:450-477`
- Modify: `tests/data/sequence/test_member_sampling.py:520-542` (plus new tests)
- Verify: `tests/fold/data/test_dataset.py`, `tests/fold/test_training.py`

**Interfaces:**
- Consumes: `ShardedProteinDataset._units` and `ShardedProteinDataset._read_unit` from Task 1.
- Produces: compatible `StructureDataset._units` and `StructureDataset._read_unit(self, unit_idx: int, local_indices: list[int], epoch_seed: int) -> Iterator[dict[str, object]]` (replacing `StructureDataset._read_rows`, which has no external callers, so `ty` needs zero override ignores).

- [ ] **Step 1: Update column-pruning spies and add failing OPA multi-RG invariance & fold tests**

  1. In `tests/data/sequence/test_loaders.py` (`test_opa_eval_and_subcluster_rep_loader_wiring`) and `tests/data/sequence/test_member_sampling.py` (`test_column_pruning_per_mode`), switch the spy from `dataset_mod.pq.read_table` to `dataset_mod._read_row_group_table` (recording `columns` on every row-group call and asserting every call equals `expected_cols`; also write multi-RG shards in `test_column_pruning_per_mode` with `row_group_size=4` on 10 rows -> 3 RGs -> `seen_columns == [expected_cols] * 3`).
  2. In `tests/data/sequence/test_member_sampling.py`, add:
     - `test_member_sampling_invariant_to_row_group_size(tmp_path)`: parametrize over all four `sample_members` modes (`False`, `"uniform"`, `"subcluster_rep"`, `"subcluster"`). Write the exact same 12-row OPA shard twice — once with `row_group_size=3` (4 RGs) and once with `row_group_size=100` (1 RG) — iterate both at `seed=11, epoch=2`, and assert the mapping `{rep_key: (sequence_id, sequence)}` is identical across both layouts.
     - `test_member_sampling_error_reports_shard_global_row_index(tmp_path)`: write a 2-RG shard (`row_group_size=3`, 6 rows) with a malformed `subcluster_offsets` on row `4` (local row `1` of RG `1`), iterate with `sample_members="subcluster"`, and assert `pytest.raises(ValueError, match="row 4")`.
  3. Run `tests/fold/data/test_dataset.py` to confirm `StructureDataset` currently fails before its adapter is added.

  Run: `PYTHONPATH=.worktrees/feat-row-group-contiguous-striping/src .venv/bin/python -m pytest -q .worktrees/feat-row-group-contiguous-striping/tests/fold/data/test_dataset.py .worktrees/feat-row-group-contiguous-striping/tests/data/sequence/test_member_sampling.py .worktrees/feat-row-group-contiguous-striping/tests/data/sequence/test_loaders.py`
  Expected: `test_dataset.py` (fold) FAILS due to `StructureDataset` unit/signature mismatch; `test_member_sampling.py` and `test_loaders.py` PASS once spies are updated.

- [ ] **Step 2: Implement `StructureDataset` adapter in `src/oplm/fold/data/dataset.py`**

  - In `StructureDataset.__init__` (right after `self._total_rows = sum(self._rows_per_shard)`):
    ```python
    self._units = [(s, 0, 0, n) for s, n in enumerate(self._rows_per_shard) if n > 0]
    ```
  - Replace `StructureDataset._read_rows` with `_read_unit(self, unit_idx: int, local_indices: list[int], epoch_seed: int) -> Iterator[dict[str, object]]`, unpacking `shard_idx = self._units[unit_idx][0]` and keeping the existing row-group-cached structure reader body intact (no `# ty: ignore` needed).

- [ ] **Step 3: Run fold + OPA + loader tests and `ty check src/`**

  Run: `PYTHONPATH=.worktrees/feat-row-group-contiguous-striping/src .venv/bin/python -m pytest -q .worktrees/feat-row-group-contiguous-striping/tests/fold/data/test_dataset.py .worktrees/feat-row-group-contiguous-striping/tests/fold/test_training.py .worktrees/feat-row-group-contiguous-striping/tests/data/sequence/test_member_sampling.py .worktrees/feat-row-group-contiguous-striping/tests/data/sequence/test_loaders.py`
  Run: `cd .worktrees/feat-row-group-contiguous-striping && env -u CONDA_PREFIX /home/bryanbriney/git/oplm/.venv/bin/ty check --python /home/bryanbriney/git/oplm/.venv/bin/python src/`
  Expected: ALL PASS, `ty check src/` clean with 0 diagnostics.

- [ ] **Step 4: Commit Task 2**

  ```bash
  git add src/oplm/fold/data/dataset.py tests/data/sequence/test_loaders.py tests/data/sequence/test_member_sampling.py
  git commit -m "fix(fold,data): adapt StructureDataset to row-group units and test OPA multi-RG invariance"
  ```

---

### Task 3: Documentation Update & Full Verification

**Files:**
- Modify: `docs/data.md:614-630`, `docs/data.md:796-805`
- Verify: `tests/test_docs.py`, full fast pytest suite, `ruff`, `ty`

**Interfaces:**
- Consumes: completed Task 1 and Task 2 behavior.
- Produces: updated home docs (`docs/data.md`) matching `main` today per `AGENTS.md`.

- [ ] **Step 1: Update `docs/data.md`**

  - Under *Dataset formats* (lines 614–629): replace `pq.read_table(columns=[...])` with row-group-granular `ParquetFile.read_row_group(rg_idx, columns=[...])`; document that `ShardedProteinDataset` discovers non-empty row groups from Parquet footers, shuffles row-group order and within-row-group row order per epoch, and partitions the logical stream into disjoint contiguous slices across `(world_rank, worker_id)` so each row group is read once (rather than once per worker).
  - Under *Why the data is shuffled* (lines 796–803): update the first paragraph to explain that workers now read distinct row groups concurrently (giving better cross-rank batch diversity on globally shuffled data, while sorted/clustered inputs still require global pre-shuffling so individual workers and consecutive steps aren't cluster-correlated).

- [ ] **Step 2: Run full quality gates**

  Run inside `.worktrees/feat-row-group-contiguous-striping`:
  - `/home/bryanbriney/git/oplm/.venv/bin/ruff check src/ tests/`
  - `/home/bryanbriney/git/oplm/.venv/bin/ruff format --check src/ tests/`
  - `env -u CONDA_PREFIX /home/bryanbriney/git/oplm/.venv/bin/ty check --python /home/bryanbriney/git/oplm/.venv/bin/python src/`
  - `TRITON_CACHE_DIR=/tmp/triton PYTHONPATH=/home/bryanbriney/git/oplm/.worktrees/feat-row-group-contiguous-striping/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest -m "not slow" -q`
  Expected: `ruff`, `ty`, `tests/test_docs.py`, and entire fast pytest suite pass with 0 failures.

- [ ] **Step 3: Commit docs + spec + plan**

  ```bash
  git add docs/data.md docs/superpowers/specs/2026-11-30-row-group-contiguous-striping-design.md docs/superpowers/plans/2026-11-30-row-group-contiguous-striping.md
  git commit -m "docs(data): document row-group streaming and contiguous worker partitioning"
  ```
