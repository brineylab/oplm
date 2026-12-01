# Row-Group Streaming and Contiguous Worker Partitioning (`ShardedProteinDataset`)

**Size:** Medium change (localized to `src/oplm/data/sequence/dataset.py`, a small compatibility adapter in `src/oplm/fold/data/dataset.py`, docs, and tests; clean cutover)
**Base:** `origin/main` @ `867473d` (includes PR #157 token-mode identity collation and PR #158 OPA hierarchical sampling + `_ChunkedListColumn`)

## Intent & Why

On the 170M UniRef70-10M 1D+2D annealing runs on Barcelona (32 B200 GPUs × 4 DataLoader workers = 128 worker processes), `/mnt/data/uniref70-10m-1d2d/train/` holds 100 globally-shuffled Parquet shards × 100,000 rows (`10` row groups × `10,000` rows each; `2.0–2.1 GiB` ZSTD-compressed per shard because of `teacher_logits` and `teacher_contacts` blobs).

Today, `ShardedProteinDataset` stripes rows modulo `stride = world_size * num_workers` (`k % stride == joint_index`) inside every shard and loads each touched shard with `pq.read_table(shard)`. Consequently, all **128 workers** walk the exact same shard order, keep only `100,000 / 128 = 781` rows per shard, yet each worker independently reads and ZSTD-decompresses the **entire 2.1 GiB shard (~6–8 GiB Arrow buffers)** every ~37 steps:

- **Read amplification:** `128×` (`269 GiB` compressed / `~1 TB` uncompressed across 4 nodes every 37 steps).
- **RAM bloat:** ~300 GiB/node (`34%` of a 1 TB B200 node) holding overlapping Arrow tables across 32 local workers.
- **Throughput collapse:** While workers remain in phase during the first ~25 shards, `contact_max_residues: 384` runs at **6.55M tok/s (`0.636 s/step`, only +11% over the 7.31M control)**; once worker boundaries drift out of phase (~step `1,000,980`), some rank is always stalled inside `pq.read_table(2.1 GiB)`, dragging all 32 GPUs into NCCL spin-wait (~280–300W) and cutting sustained throughput in half to **3.70M tok/s (`1.12 s/step`)** — masking `contact_max_residues` entirely and threatening `256–1024×` amplification at 64–256 GPUs.

Switching `ShardedProteinDataset` to **contiguous stream partitioning** paired with **row-group-granular reading (`ParquetFile.read_row_group`)** eliminates this amplification with zero on-disk data rebuild, zero new config fields, and full preservation of exact resume, multi-topology resharding, and all four OPA `sample_members` modes.

## Goals, Non-Goals, and Anti-Goals

- **Goals:**
  - Reduce disk I/O and ZSTD decompression amplification from `O(stride)` (`128×` at 32 GPUs, `1024×` at 256 GPUs) to `~1 + stride / num_row_groups` (`1.12×` at 32 GPUs on `uniref70-10m-1d2d`'s 1,000 row groups; `2.0×` at 256 GPUs).
  - Reduce per-worker peak Arrow memory by `~10×` (one row group instead of a full shard) for both `_read_rows` (plain + distillation) and `_read_members` (all four `sample_members` modes using `_ChunkedListColumn`).
  - Keep exact per-stream length balance (`N // stride` with `drop_remainder=True`, within ±1 with `drop_remainder=False`) for any `(world_size, num_workers)` and any shard/row-group count (including single-RG files and `stride > num_row_groups`).
  - Preserve every existing `ShardedProteinDataset` / `InterleavedDataset` invariant: deterministic `(seed, epoch, pass_index)` order, disjoint gap-free full coverage across `(rank, worker)`, zero reads on skipped/unowned row groups, exact same-layout resume, exact multi-topology stacked `Reshard` layers, strict Parquet column pruning, and exact shard-global row coordinates in `_member_index`.
- **Non-goals:**
  - Re-sharding existing datasets on disk or changing Parquet schemas / `train_data_fingerprint`.
  - Supporting mid-epoch resume of pre-cutover `modulo` `DataCursor` checkpoints (explicitly decided as a **clean cutover**; `branch_from` with a new `data.train` drops the cursor and running jobs pin their commit).
  - Changing `DataCursor`, `Reshard`, `InterleavedDataset`, `TokenBatcher`, `MLMCollator`, or `Trainer` schemas/APIs.
  - Adding user-facing `data.*` config flags for striping strategy.
- **Anti-goals:**
  - Holding open `ParquetFile` handles across `yield` boundaries (risks FD exhaustion when `InterleavedDataset` multiplexes many sources across 32+ workers/node).
  - Allocating `O(total_rows)` or `O(shard_rows)` index arrays for unowned or skipped row groups (must skip unowned/skipped row groups in O(1) integer arithmetic).
  - Breaking `_member_index(epoch_seed, shard_idx, shard_row_idx, ...)` invariance to row-group boundaries on OPA / UniRef70 shards.

## Constraints

- **Clean cutover:** Only contiguous partitioning + row-group streaming exists after this change (no dual modulo/contiguous engine).
- **Zero schema changes to `DataCursor` and `Reshard`:** `Reshard(stride, epochs, rows, sources)` keeps the exact same dataclass fields and serialization format.
- **PR #158 hierarchical sampling (`sample_members`):** Must support `False`, `True`/`"uniform"`, `"subcluster_rep"`, and `"subcluster"` with identical column pruning, `_ChunkedListColumn` zero-materialization indexing, init-time schema validation, error messages reporting shard-global row indices, and identical per-row member draws for any row-group layout.
- **Eval / `shuffle=False` compatibility:** When `shuffle_shards=False, shuffle_rows=False`, the global logical order must equal sequential shard-then-row order (`0 .. total_rows - 1`), and `build_sequence_eval_dataloader` must continue to partition eval rows disjointly and gap-free across ranks/workers.
- **Empty shards and empty row groups:** Zero-row shards and zero-row row groups must produce zero units and never be read, while still running init-time schema validation as today.

## Approaches

1. **Contiguous stream partitioning + row-group streaming *(picked)*:**
   - Treat each non-empty Parquet row group `(shard_idx, rg_idx, rg_row_offset, rg_rows)` as a streaming unit discovered from footer metadata at `__init__`.
   - Permute units (when `shuffle_shards=True`) and rows within each unit (when `shuffle_rows=True`) to define the 1D logical epoch stream.
   - Partition the surviving 1D logical stream into `stride` contiguous slices `[start_j, start_j + len_j)` and project each worker's target slice backward through stacked `Reshard` layers as sorted disjoint intervals.
   - Read only overlapping row groups via `ParquetFile(path).read_row_group(rg_idx, columns=columns)`.
   - *Trade-off:* Clean cutover alters exact per-worker row assignment vs pre-PR modulo runs (updates pinned stream fixtures in `test_reshard.py` and `docs/data.md`), while staying statistically equivalent (and more i.i.d. per global batch across ranks on globally shuffled data).
2. **Contiguous partitioning at shard granularity only (rejected):**
   - Keeps `pq.read_table(shard)` and whole-shard `_row_order`, changing only worker slicing to contiguous.
   - Drops 32-GPU amplification to `~2×` on 100 shards, but still holds `~8 GiB` Arrow tables per worker (`~256 GiB/node`) and degrades back to `~11×` amplification at 256 GPUs (`1,024` workers on 100 shards).
3. **Whole-row-group modulo striping (`rg_idx % stride == joint_index`, rejected):**
   - Imbalanced whenever `num_row_groups % stride != 0` (`drop_remainder=True` would discard `10.4%` of `uniref70-10m-1d2d` at `stride=128`), and yields 0 rows to some workers when `stride > num_row_groups` (e.g., 256 GPUs on 1,000 RGs, or small test shards).

## Design

### 1. Row-Group Unit Discovery (`ShardedProteinDataset.__init__`)

During existing shard discovery (which already calls `pq.ParquetFile(shard)` for schema and row-count inspection — zero extra disk reads), inspect `pf.metadata.num_row_groups`:

- Record a flat list of non-empty units:
  ```python
  # (shard_idx, rg_idx, rg_row_offset, rg_rows)
  self._units: list[tuple[int, int, int, int]]
  ```
  where `rg_row_offset` is the cumulative row index of the first row of `rg_idx` within `shard_idx` (`0` for `rg_idx == 0`, advancing by `pf.metadata.row_group(rg_idx).num_rows` even for empty row groups). Empty row groups (`rg_rows == 0`) are omitted from `self._units`.
- Keep `self._shards`, `self._rows_per_shard`, `self._total_rows` (`== sum(u[3] for u in self._units)`), and all per-shard capability flags (`_shard_has_weights`, `_shard_has_teacher_logits`, `_shard_has_teacher_contacts`) intact.

### 2. Logical Epoch Order (`_unit_order` & `_unit_row_order`)

- **Unit order:** `_unit_order(epoch_seed) -> list[int]` returns `list(range(len(self._units)))` when `shuffle_shards=False`, else `torch.randperm(len(self._units), generator=gen).tolist()` seeded with `epoch_seed`.
  - Single-RG shards (`len(self._units) == len(self._shards)`) match `_shard_order(epoch_seed)` identically.
  - Multi-RG shards mix row groups globally across all shards when `shuffle_shards=True`, spreading I/O across files/OSTs and increasing per-batch shard diversity.
  - `shuffle_shards=False` preserves natural `(shard_idx, rg_idx)` order.
- **Within-unit row order:** `_unit_row_order(n_rows, epoch_seed, unit_idx) -> np.ndarray` returns `np.arange(n_rows)` when `shuffle_rows=False`, else `torch.randperm(n_rows, generator=gen).numpy()` seeded with `(epoch_seed + 1009 + unit_idx) & _MASK32` (same formula as `_shard_row_seed`, keyed by stable `unit_idx`).

### 3. Contiguous Partitioning & Backward Interval Projection Through `Reshard` Layers

For any level of size `size` partitioned across `stride` streams with `drop_remainder`:

- Stream lengths are unchanged:
  - `_stripe_lengths(size, stride, drop_remainder)`: `size // stride` each when `drop_remainder=True`, else `(size - r + stride - 1) // stride`.
  - `_layer_bounds(size, layer, drop_remainder)` and `_level_sizes(total, layers, drop_remainder)` are **100% unchanged** (`InterleavedDataset` draw budgets and `stream_length()` need zero changes).
- Contiguous stream starts:
  - `starts[0] = 0`, `starts[r] = sum(lengths[:r])`; stream `r` owns half-open interval `[starts[r], starts[r] + lengths[r])`.
  - When `drop_remainder=True`, indices `>= stride * (size // stride)` are dropped (identical count to before).
- **Live target interval at the final level (`final_size = sizes[-1]`):**
  - Compute `my_start`, `my_len` for `joint_index` at `final_size` (`my_len == stream_length(layers)`).
  - Apply `skip`: if `skip >= my_len` or `my_len == 0`, return immediately with zero reads.
  - Otherwise start with `intervals = [(my_start + skip, my_start + my_len)]`.
- **Backward projection (`_project_intervals_back(intervals, size, layer, drop_remainder)`):**
  - Walk `(size_i, layer_i, bounds_i)` in reverse from the last layer down to level `0`.
  - At layer `i`: stream `r` kept `[keep_lo, keep_hi) = [starts[r] + used[r], starts[r] + lengths[r])` of length `keep_len = lengths[r] - used[r]`. Concatenated in `r = 0 .. layer_stride - 1` order, stream `r`'s surviving items occupy output interval `[out_lo, out_hi)` with constant shift `delta = keep_lo - out_lo`.
  - A linear two-pointer merge intersects sorted disjoint `intervals` with the non-empty `(out_lo, out_hi, delta)` spans, shifts each intersection `(max(a, out_lo) + delta, min(b, out_hi) + delta)`, and coalesces adjacent output intervals when `mapped_lo == prev_hi`.
  - Because `keep_lo[r] < keep_hi[r] <= starts[r + 1] <= keep_lo[r + 1]`, the result is guaranteed strictly sorted, disjoint, order-preserving, and in `[0, size_i)`.
  - Total time is `O(sum(|intervals_i| + layer_stride_i))` — microseconds even across 5 stacked reshards on 5.35B-row `deepclust70`, with zero `np.arange` allocations.
- **Unit traversal in `_iter_stream`:**
  - Maintain a cursor `iv_ptr` into the sorted level-0 `intervals = [(g_0, h_0), ...]`.
  - Walk `unit_idx` in `_unit_order(epoch_seed)` tracking `base` (`0 .. total_rows`), stopping immediately once `iv_ptr == len(intervals)`.
  - Advance `iv_ptr` past any interval ending `<= base`.
  - If `iv_ptr == len(intervals)` or `intervals[iv_ptr][0] >= base + rg_rows`, skip this unit in O(1) without allocating arrays or touching disk.
  - Otherwise collect all overlapping local slices `[max(g, base) - base : min(h, base + rg_rows) - base]` (typically just 1 slice; multiple only after a reshard splits a single unit), gather those positions from `_unit_row_order(rg_rows, epoch_seed, unit_idx)`, and read that row group **once**.

### 4. Row-Group Reading (`_read_unit`, `_read_row_group_table`, `_read_rows`, `_read_members`)

- Add a module-level helper:
  ```python
  def _read_row_group_table(path: Path, rg_idx: int, columns: list[str]) -> pa.Table:
      return pq.ParquetFile(path).read_row_group(rg_idx, columns=columns)
  ```
  Using a stateless helper ensures file handles close immediately after each row group is decoded into Arrow buffers (never held across `yield`s) and provides a single clean hook for tests to assert call counts and column pruning.
- **Subclass hook (`_read_unit`):** `_iter_stream` dispatches to `self._read_unit(unit_idx, selected.tolist(), epoch_seed)`. On `ShardedProteinDataset`, `_read_unit` unpacks `shard_idx, rg_idx, rg_row_offset, _ = self._units[unit_idx]` and calls `_read_rows(shard_idx, rg_idx, rg_row_offset, local_indices, epoch_seed)`.
- **`_read_rows(shard_idx, rg_idx, rg_row_offset, local_indices, epoch_seed)`:**
  - Dispatches to `_read_members(shard_idx, rg_idx, rg_row_offset, local_indices, epoch_seed)` when `self._sample_members` is set.
  - Otherwise builds the exact same pruned `columns` list (`sequence_id`, `sequence`, optional `masking_weights`, `teacher_logits`, `teacher_contacts`, `teacher_neff`, `teacher_neff_sqrt_l`), calls `_read_row_group_table(self._shards[shard_idx], rg_idx, columns)`, and indexes columns by `local_idx` in `local_indices`.
- **`_read_members(shard_idx, rg_idx, rg_row_offset, local_indices, epoch_seed)`:**
  - Builds the exact same pruned `self._member_columns()` list and calls `_read_row_group_table(path, rg_idx, cols)`.
  - Wraps columns with `_ChunkedListColumn` (PR #158) as today and indexes spans with `local_idx`.
  - Computes `shard_row_idx = rg_row_offset + local_idx` and passes `shard_row_idx` to `_member_index(epoch_seed, shard_idx, shard_row_idx, ...)` and validation error messages (`f"{path} row {shard_row_idx}: ..."`), preserving exact member-hash invariance across row-group layouts.

### 5. `StructureDataset` Compatibility Adapter (`src/oplm/fold/data/dataset.py`) *(builder-check call)*

`StructureDataset` is the sole subclass of `ShardedProteinDataset`. It filters entries via `index.parquet`, overwrites `self._rows_per_shard` and `self._total_rows` to eligible-row counts, and already reads small row groups (`row_group_size = 16`) via a one-group cache in `_read_rows`.

- **Call:** Keep `StructureDataset` shard-granular rather than refactoring fold preprocessing/streaming in this PR:
  - In `StructureDataset.__init__`, right after computing `self._rows_per_shard`, rebuild `self._units = [(s, 0, 0, n) for s, n in enumerate(self._rows_per_shard) if n > 0]` so `self._units` matches eligible counts and `sum(u[3] for u in self._units) == self._total_rows`.
  - Override `_read_unit(self, unit_idx: int, local_indices: list[int], epoch_seed: int)` to unpack `shard_idx = self._units[unit_idx][0]` and call `StructureDataset._read_rows(shard_idx, local_indices, epoch_seed)` unchanged.
- This preserves `StructureDataset`'s single-stream (`stride=1`) shuffle order, keeps `tests/fold/data/test_dataset.py` and `tests/fold/test_training.py` passing without touching `docs/FOLD.md`, and automatically gives fold training contiguous shard partitioning across ranks/workers.

### 6. Documentation & Tests Impact

- **`docs/data.md`:** Update *Dataset formats* (lines 614–629) and *Why the data is shuffled* (lines 796–803) to document row-group-granular reads (`read_row_group`), unit/within-unit shuffling, and contiguous per-worker partitioning (noting that ranks now read different row groups/shards concurrently, improving i.i.d. diversity on globally shuffled data while still requiring global pre-shuffling for sorted inputs).
- **Existing tests to update for the clean cutover:**
  - `tests/data/sequence/test_reshard.py`: update `_TODAYS_STREAMS` (which pinned modulo slices for `stride > 1`) to contiguous slices while keeping all exact-coverage, zero-overlap, stacked-reshard, and multi-source assertions intact.
  - `tests/data/test_resume_cursor.py`, `tests/data/sequence/test_loaders.py`, `tests/data/sequence/test_member_sampling.py`: update the `pq.read_table` spies to spy on `dataset_mod._read_row_group_table` (and update `_shard_order` reference in `test_resume_cursor.py` to `_unit_order`).
- **New tests to add:**
  - Multi-row-group read-amplification test: on a multi-shard, multi-row-group dataset (e.g., 4 shards × 4 RGs = 16 RGs) across `stride = 8` workers, verify every row is yielded once (disjoint, gap-free) AND total `_read_row_group_table` calls across all 8 workers is `<= num_rgs + stride - 1` (not `stride * num_shards`).
  - Mid-shard skip test: skipping past row group 0 of a multi-RG shard never reads row group 0.
  - Multi-RG `Reshard` + `test_reshard_stress.py` coverage: exercise stacked reshards and same-layout resumes on multi-row-group shards (both `drop_remainder=False` and `True`, including cases where multiple surviving intervals land inside a single row group and `stride > num_row_groups`).
  - Multi-RG OPA `sample_members` invariance test: verify all four modes (`False`, `"uniform"`, `"subcluster_rep"`, `"subcluster"`) yield the exact same per-row `(sequence_id, sequence)` map whether a shard is written with `row_group_size=3` or `row_group_size=100`, and verify error messages report shard-global row indices.
  - Empty shard / empty row-group handling test.

## Left to the Builder

- Exact helper names and docstrings for the interval-projection utilities and `_unit_row_seed` (keeping `_shard_order` / `_row_order` removed or cleanly replaced so dead code doesn't linger).
- Confirming `ruff check src/`, `ruff format --check`, `ty check src/`, `tests/test_docs.py`, and the full fast pytest suite pass cleanly.
- Optional post-merge Barcelona validation: relaunch or compare a short `contact_max_residues=384` run to confirm sustained `~6.5M tok/s` past step `1,001,000` with ~10× lower node RAM.
