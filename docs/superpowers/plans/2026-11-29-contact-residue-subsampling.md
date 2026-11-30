# 2D Contact Distillation: Random Residue Subsampling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add opt-in `distill.contact_max_residues` random residue subsampling to 2D contact distillation so chains with `contact_len > M` incur $O(M^2)$ pair work while preserving original-coordinate `contact_min_sep` and exact no-op parity when `null` or `L <= M`.

**Architecture:** Subsampling runs in `MLMCollator` (CPU DataLoader workers) by drawing `M` sorted unique residue indices without replacement, extracting the `k=1` upper triangle (`M*(M-1)//2` `uint8` values, zeroed where `orig_j - orig_i < contact_min_sep`), and attaching `orig_idx` as a 6th element on `ContactMeta` (leaving `L <= M` as exact 5-tuples). In `contact_distill.py`, `chunk_contact_segments` budgets `(M+2)^2` for subsampled entries, `_build_gather_plan` gathers `[<cls>, S, <eos>]` (`AttentionContactHead`) or `S` (`PairContactHead`) plus an `(C, L_max)` `orig_pos` tensor, and `_dense_chunk_bce` scores original-coordinate `min_sep` with per-segment `storage_k` in a single zero-sync compiled graph.

**Tech Stack:** Python 3.11+, PyTorch, NumPy, OmegaConf, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-29-contact-residue-subsampling-design.md`

## Global Constraints

- `DistillConfig.contact_max_residues: int | None = None`; when not `None`, must be an `int` (reject `bool`) strictly `> contact_min_sep`.
- Keep `decode_teacher_contacts(...)` public signature and `(contact_len, vals) | None` return contract unchanged.
- Un-subsampled segments (`contact_max_residues is None` or `contact_len <= M`) stay exact 5-tuples `(row_idx, start_pos, seg_res_len, contact_len, offset)` with zero behavioral change.
- Enforce `orig_pos[j] - orig_pos[i] >= contact_min_sep` in original residue coordinates (never subsampled index coordinates).
- Leave `_attn_layer_logits` and `_pair_mlp_chunk` unchanged; keep `_dense_chunk_bce` zero-sync with non-optional tensor inputs (single `torch.compile(..., dynamic=True)` graph).
- `ruff check src/`, `ruff format --check src/`, `ty check src/`, `tests/test_docs.py`, and `.venv/bin/python -m pytest -m "not slow" -q` must all pass.

## Review Focus

- **Prefix-cropped shard (`stored_len < seg_res_len`) with subsampling (`stored_len > M`) and without (`stored_len <= M < seg_res_len`):** `<eos>` must be gathered from `start_pos + seg_res_len + 1` (never `start_pos + M + 1` or `start_pos + stored_len + 1`), and `stored_len <= M < seg_res_len` must stay un-subsampled. Pinned in Task 2 (`test_subsampled_contact_loss_matches_naive_reference_and_isolates_grads`).
- **Mixed chunks combining un-subsampled (`L <= M`, `storage_k = contact_min_sep`) and subsampled (`L > M`, `storage_k = 1`) segments with non-contiguous offsets:** `_slice_chunk_values` must slice by `n_stored` (not `n_valid`), weight by `n_valid`, and index `chunk_vals` accurately per segment. Pinned in Task 2 (`test_subsampled_contact_loss_matches_naive_reference_and_isolates_grads`).
- **Original-coordinate `min_sep` at adjacent subsampled indices (`b - a < min_sep` with `orig_j - orig_i >= min_sep`) and close pairs (`orig_j - orig_i < min_sep`):** valid adjacent pairs must be scored with exact teacher probabilities, and close pairs must be masked out of BCE and `contact_pos_rate`. Pinned in Task 1 (`test_mlm_collator_contact_max_residues_subsampling_and_parity`) and Task 2 (`test_subsampled_contact_loss_matches_naive_reference_and_isolates_grads`).
- **Dynamic (`deterministic=False`) vs deterministic (`deterministic=True`) RNG:** training mode must draw fresh subsets across calls; deterministic mode must produce identical subsets independent of batch order or packing. Pinned in Task 1 (`test_mlm_collator_contact_max_residues_subsampling_and_parity`).
- **`Trainer._canon_self_check` row-trimming and `DeviceDataLoader` CPU retention with 6-tuple `ContactMeta`:** trimming rows `>= 4` must not index OOB or break non-contiguous offsets, and `orig_idx` must remain on CPU through `DeviceDataLoader`. Pinned in Task 2 (`test_distill_task_and_canon_self_check_with_contact_max_residues`).

---

## File Structure

- `src/oplm/config.py`: add `DistillConfig.contact_max_residues: int | None = None` and validation.
- `src/oplm/data/sequence/collate.py`: add `contact_max_residues` to `MLMCollator`, split v1 header parse from `decode_teacher_contacts`, subsample when `contact_len > M`, emit 6-tuple `ContactMeta` when subsampled, sort by `(eff_len, eff_tok_len)`.
- `src/oplm/data/sequence/loaders.py`: pass `contact_max_residues` from `cfg.distill` to `MLMCollator`.
- `src/oplm/training/contact_distill.py`: widen `ContactMeta`, update `chunk_contact_segments`, `_ChunkGatherPlan`, `_build_gather_plan`, `_slice_chunk_values`, `_dense_chunk_bce`, and `compute_contact_distill_loss`.
- `docs/config.md`, `docs/data.md`, `docs/training.md`: document `distill.contact_max_residues`, subsampled `ContactMeta` format, and $O(M^2)$ behavior.
- `tests/training/test_config.py`, `tests/data/sequence/test_collate.py`, `tests/data/sequence/test_loaders.py`, `tests/training/test_contact_distill.py`, `tests/training/test_task.py`: unit and integration tests.

---

### Task 1: Config surface, collate subsampling, loader wiring, and config/data docs

**Files:**
- Modify: `src/oplm/config.py:642-715`
- Modify: `src/oplm/data/sequence/collate.py:264-475, 690-786`
- Modify: `src/oplm/data/sequence/loaders.py:157-173`
- Modify: `docs/config.md:500-510`
- Modify: `docs/data.md:590-597`
- Test: `tests/training/test_config.py`, `tests/data/sequence/test_collate.py`, `tests/data/sequence/test_loaders.py`, `tests/test_docs.py`

**Interfaces:**
- Consumes: existing `DistillConfig`, `encode_teacher_contacts`, `decode_teacher_contacts`, `MLMCollator._row_generators`.
- Produces:
  - `DistillConfig.contact_max_residues: int | None = None` (validated: `None` or `int` (not `bool`) `> contact_min_sep`).
  - `MLMCollator(..., contact_max_residues: int | None = None)`.
  - Batch contract on `teacher_contact_meta`:
    - Un-subsampled (`contact_max_residues is None` or `contact_len <= contact_max_residues`): 5-tuple `(row_idx, start_pos, seg_res_len, contact_len, offset)`, `values` slice has `(contact_len - contact_min_sep) * (contact_len - contact_min_sep + 1) // 2` `uint8`s (`k = contact_min_sep`).
    - Subsampled (`contact_len > contact_max_residues`): 6-tuple `(row_idx, start_pos, seg_res_len, M, offset, orig_idx)` where `orig_idx` is a sorted 1D `np.ndarray` (`dtype=np.int32`, shape `(M,)`, strictly increasing in `[0, contact_len)`), and `values` slice has `M * (M - 1) // 2` `uint8`s (`k = 1` upper triangle, `0` where `orig_idx[b] - orig_idx[a] < contact_min_sep`).

- [ ] **Step 1: Write failing tests in `tests/training/test_config.py`, `tests/data/sequence/test_collate.py`, and `tests/data/sequence/test_loaders.py`**

In `tests/training/test_config.py`:
- Extend `test_distill_config_contact_defaults_and_roundtrip` to assert `cfg.contact_max_residues is None`, pass `"distill.contact_max_residues=384"` in `load_config([...])`, and assert `loaded.distill.contact_max_residues == 384` (plus YAML roundtrip).
- Add cases to `test_distill_config_contact_validation_errors`:
  ```python
  {"contact_max_residues": 0},
  {"contact_max_residues": -10},
  {"contact_max_residues": 6},  # == default contact_min_sep=6
  {"contact_max_residues": 10, "contact_min_sep": 10},
  {"contact_max_residues": True},
  {"contact_max_residues": 384.0},
  ```

In `tests/data/sequence/test_collate.py`:
- Add `test_mlm_collator_contact_max_residues_subsampling_and_parity(tokenizer, pack_sequences)` (`@pytest.mark.parametrize("pack_sequences", [False, True])`):
  - Uses 3 sequences: `L=14` (`<= M=16`, un-subsampled), `L=16` (`== M=16`, un-subsampled boundary), and `L=40` (`> M=16`, subsampled), with `contact_min_sep=6`.
  - Asserts exact bit-for-bit equality of `teacher_contact_meta` and `teacher_contact_values` between `contact_max_residues=None` and `contact_max_residues=16` on the `L=14` and `L=16` items (5-tuples).
  - For the `L=40` item with `contact_max_residues=16`: asserts 6-tuple `(row_idx, start_pos, 40, 16, offset, orig_idx)`, `orig_idx.dtype == np.int32`, `orig_idx.shape == (16,)`, strictly increasing in `[0, 40)`.
  - Verifies the `16 * 15 // 2 = 120` `uint8` slice against `mats[2]`: every `(a, b)` with `orig_idx[b] - orig_idx[a] >= 6` (explicitly checking that at least one pair has `b - a < 6` and `orig_idx[b] - orig_idx[a] >= 6`, and at least one pair has `orig_idx[b] - orig_idx[a] < 6`) matches `round(mat[orig_idx[a], orig_idx[b]] * 255)`, and every pair with `orig_idx[b] - orig_idx[a] < 6` is `0`.
  - Verifies `deterministic=True` yields identical `orig_idx` across repeated calls and reversed input order, and `deterministic=False` yields at least two distinct `orig_idx` draws across 8 calls on `L=40, M=16`.
  - Verifies `MLMCollator(..., contact_min_sep=6, contact_max_residues=6)` and `contact_max_residues=True` raise `ValueError`.

In `tests/data/sequence/test_loaders.py`:
- Add `test_build_train_dataloader_wires_contact_max_residues(tmp_path)`: builds a 2-sequence shard (`L=14` and `L=30`), sets `DistillConfig(alpha=0.0, contact_weight=1.0, contact_min_sep=6, contact_max_residues=16)`, iterates `build_train_dataloader(cfg)` and asserts the `L=14` entry is a 5-tuple (`c_len=14`) and the `L=30` entry is a 6-tuple (`seg_res_len=30`, `c_len=16`, `len(orig_idx)==16`).

- [ ] **Step 2: Run targeted tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/training/test_config.py tests/data/sequence/test_collate.py tests/data/sequence/test_loaders.py -k "contact_max_residues or contact_defaults or contact_validation" -v`
Expected: FAIL (`AttributeError` / `TypeError` for unknown `contact_max_residues`).

- [ ] **Step 3: Implement config, collate subsampling, loader wiring, and config/data docs**

- In `src/oplm/config.py`:
  - Add `contact_max_residues: int | None = None` to `DistillConfig` right after `contact_max_chunk_pairs`.
  - In `DistillConfig.__post_init__`, validate: if `self.contact_max_residues is not None`, raise `ValueError` when `isinstance(self.contact_max_residues, bool) or not isinstance(self.contact_max_residues, int) or self.contact_max_residues <= self.contact_min_sep`.
- In `src/oplm/data/sequence/collate.py`:
  - Add `contact_max_residues: int | None = None` keyword arg to `MLMCollator.__init__`, validated with the same rule (`None` or `int > contact_min_sep`, rejecting `bool`), stored as `self._contact_max_residues`.
  - Extract a private helper `_parse_teacher_contacts_header(raw, raw_len, res_len, contact_min_sep) -> tuple[int, int, int, np.ndarray] | None` returning `(stored_min_sep, stored_len, contact_len, body)` (or `None` when `contact_len <= contact_min_sep`), and keep `decode_teacher_contacts(...)` calling it with identical signature and return value.
  - Add `_decode_teacher_contacts_entry(raw, raw_len, res_len, contact_min_sep, *, max_residues: int | None = None, generator: torch.Generator | None = None) -> tuple[int, np.ndarray, np.ndarray | None] | None`:
    - When `max_residues is None` or `contact_len <= max_residues`: decode exactly like `decode_teacher_contacts` and return `(contact_len, vals, None)`.
    - When `contact_len > max_residues`: sample `orig_idx = torch.randperm(contact_len, generator=generator)[:max_residues].sort().values.numpy().astype(np.int32)`; compute `a, b = np.triu_indices(max_residues, k=1)`; compute `oi = orig_idx[a].astype(np.int64)`, `oj = orig_idx[b].astype(np.int64)`, `valid = (oj - oi) >= contact_min_sep`; allocate `vals = np.zeros(a.size, dtype=np.uint8)`; fill `vals[valid] = body[oi_v * span - (oi_v * (oi_v - 1)) // 2 + (oj_v - oi_v - stored_min_sep)]` where `span = stored_len - stored_min_sep`; return `(max_residues, vals, orig_idx)`.
  - Pass `contact_max_residues=self._contact_max_residues` and `generators=generators` into `_collect_teacher_contacts`, thread `orig_idx` through `row_contacts` and `_pack`, and update `_finalize_contact_batch` to sort by `(e[3], e[3] if e[5] is not None else e[2])` and emit 5-tuples when `orig_idx is None` and 6-tuples `(row_idx, start_pos, seg_res_len, contact_len, offset, orig_idx)` otherwise.
- In `src/oplm/data/sequence/loaders.py`:
  - Pass `contact_max_residues=distill.contact_max_residues if distill is not None else None` into `MLMCollator(...)` in `build_train_dataloader`.
- In `docs/config.md`: add a row for `distill.contact_max_residues` (`int | null`, default `null`) to the `distill.*` table.
- In `docs/data.md`: note under 2D collation that when `distill.contact_max_residues` is set and `contact_len > M`, `M` sorted residues are sampled without replacement, packing the `k=1` upper triangle (`0` where `orig_j - orig_i < contact_min_sep`) and appending `orig_indices` (`int32`) as a 6th tuple element on `teacher_contact_meta`.

- [ ] **Step 4: Run tests, docs guard, lint, and typecheck**

Run:
```bash
.venv/bin/python -m pytest tests/training/test_config.py tests/data/sequence/test_collate.py tests/data/sequence/test_loaders.py tests/test_docs.py -q
ruff check src/oplm/config.py src/oplm/data/sequence/collate.py src/oplm/data/sequence/loaders.py
ty check src/
```
Expected: all pass cleanly.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/config.py src/oplm/data/sequence/collate.py src/oplm/data/sequence/loaders.py docs/config.md docs/data.md tests/training/test_config.py tests/data/sequence/test_collate.py tests/data/sequence/test_loaders.py
git commit -m "feat(distill): add contact_max_residues config and collate residue subsampling"
```

---

### Task 2: Subsampled gather plan, chunking, original-coordinate dense BCE, integration & docs

**Files:**
- Modify: `src/oplm/training/contact_distill.py:37-173, 251-312, 491-615`
- Modify: `docs/training.md:1175-1192`
- Test: `tests/training/test_contact_distill.py`, `tests/training/test_task.py`, `tests/test_docs.py`

**Interfaces:**
- Consumes: Task 1's 5-tuple / 6-tuple `teacher_contact_meta` batch contract and `DistillConfig.contact_max_residues`.
- Produces:
  - `ContactMeta = tuple[int, int, int, int, int] | tuple[int, int, int, int, int, np.ndarray]`.
  - `_ChunkGatherPlan` with added `orig_pos: Tensor` `(C, L_max)` long.
  - `_dense_chunk_bce(pred_logits, chunk_vals, c_lens_t, orig_pos, storage_k, rel_offsets, inv_n_pairs, contact_min_sep, pos_weight) -> tuple[Tensor, Tensor]` (all tensor args non-optional).
  - Unchanged public signatures for `chunk_contact_segments`, `AttentionContactHead.forward_chunk`, `PairContactHead.forward_chunk`, and `compute_contact_distill_loss`.

- [ ] **Step 1: Write failing tests in `tests/training/test_contact_distill.py` and `tests/training/test_task.py`**

In `tests/training/test_contact_distill.py`:
- Add `test_chunk_contact_segments_uses_subsampled_length_for_budget()`:
  - Three segments: two subsampled (`seg_res_len=100, c_len=10, orig_idx=np.arange(0, 100, 10, dtype=np.int32)`) and one un-subsampled (`seg_res_len=100, c_len=100`).
  - With `max_chunk_pairs=400`: the two subsampled segments fit in one chunk (`2 * 12^2 = 288 <= 400`), while the un-subsampled segment (`102^2 = 10404`) splits into its own chunk (`len(chunks) == 2`, `len(chunks[0]) == 2`, `len(chunks[1]) == 1`).
- Add `test_subsampled_contact_loss_matches_naive_reference_and_isolates_grads()`:
  - Builds a mixed batch of 3 segments across 2 rows with `min_sep=6`, `pos_weight=2.5`, and inserted 5-byte gaps (non-contiguous offsets):
    1. Un-subsampled (`seg_res_len=12, c_len=12`, 5-tuple).
    2. Subsampled full chain (`seg_res_len=24, c_len=10`, 6-tuple with explicit `orig_idx = np.array([0, 1, 2, 8, 9, 15, 16, 20, 22, 23], dtype=np.int32)` — includes both `orig[b] - orig[a] < 6` and adjacent `b - a == 1` with `orig[b] - orig[a] == 6`).
    3. Subsampled **prefix-cropped** chain (`seg_res_len=28, orig_contact_len=22, c_len=10`, 6-tuple with `orig_idx = np.array([1, 3, 7, 10, 12, 14, 16, 18, 20, 21], dtype=np.int32)`, so `<eos>` is at `start_pos + 29`, NOT `start_pos + 11` or `start_pos + 23`).
  - Also injects non-zero sentinel bytes (`255`) at `orig_j - orig_i < 6` slots in `contact_values` to prove those positions are strictly masked out of BCE and `pos_rate`.
  - Runs `compute_contact_distill_loss` with forced multi-chunking (`max_chunk_pairs=300`) for BOTH `AttentionContactHead` and `PairContactHead` and asserts:
    - Exact forward loss & `pos_rate` match (`rel=1e-5, abs=1e-6`) against an explicit per-segment naive reference (which gathers `[<cls>, S, <eos>]` for attention / `S` for pair, computes softmax + masked APC / MLP, and scores ONLY `(a, b)` with `orig_idx[b] - orig_idx[a] >= min_sep`).
    - Exact backward gradient match (`atol=1e-5, rtol=1e-5`) on all head params and input tensors (`qk_states` / `hidden_states`).
    - Gradient isolation: on the prefix-cropped subsampled segment, non-sampled residue positions have **exact zero** gradient (`== 0.0`), while sampled residue positions (and `<cls>` at `start_pos` and `<eos>` at `start_pos + seg_res_len + 1` for `AttentionContactHead`) have non-zero gradients.
  - Also asserts a manual 6-tuple with 0 valid pairs (`orig_idx = np.array([2, 3, 4], dtype=np.int32)`, `contact_min_sep=6`) returns finite `0.0` loss and `0.0` `pos_rate`, and tests a custom `_ZeroHead` (fallback branch) with a 6-tuple segment.

In `tests/training/test_task.py`:
- Add `test_distill_task_and_canon_self_check_with_contact_max_residues(tmp_path, contact_head)` (`@pytest.mark.parametrize("contact_head", ["attention", "pair"])`):
  - Writes a 6-sequence shard (mix of `L=14` and `L=30` with `teacher_contacts`), configures `Trainer` with `batch_size=6`, `canon_enabled=True`, `DistillConfig(alpha=0.0, contact_weight=1.0, contact_head=contact_head, contact_layers=2, contact_min_sep=6, contact_max_residues=16)`.
  - Asserts `batch["teacher_contact_meta"]` contains both 5-tuples (`L=14`) and 6-tuples (`L=30, c_len=16`), that `orig_idx` stays a CPU `np.ndarray` after `DeviceDataLoader`, that `trainer._canon_self_check(batch)` succeeds when trimming rows `>= 4`, and that one `trainer.task.step(...)` + `backward()` produces finite `loss_contact` and finite non-zero gradients on the head.

- [ ] **Step 2: Run targeted tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/training/test_contact_distill.py tests/training/test_task.py -k "subsampled or contact_max_residues" -v`
Expected: FAIL (`ValueError: too many values to unpack` / mismatched chunking or index logic).

- [ ] **Step 3: Implement subsampled gather, chunking, and dense BCE in `src/oplm/training/contact_distill.py` and update `docs/training.md`**

- In `src/oplm/training/contact_distill.py`:
  - Widen `ContactMeta = tuple[int, int, int, int, int] | tuple[int, int, int, int, int, np.ndarray]` and add a tiny helper `_meta_indices(m: ContactMeta) -> np.ndarray | None` (`return m[5] if len(m) == 6 else None`).
  - Add helper `_build_orig_pos_tensor(chunk: Sequence[ContactMeta], l_max: int, device: torch.device) -> Tensor` building `(C, L_max)` `int64` with `np.arange(c_len)` for 5-tuples and `orig_idx` for 6-tuples (0 on pad).
  - Add `orig_pos: Tensor` to `_ChunkGatherPlan`.
  - Update `chunk_contact_segments`: `seg_tok = (item[3] if len(item) == 6 else item[2]) + 2`.
  - Update `_build_gather_plan`:
    - `tok_lens = [(m[3] if len(m) == 6 else m[2]) + 2 if include_special else m[3] for m in chunk]`.
    - For each segment: if `orig_idx is None`, keep existing `base_pos + np.arange(length)`; if `orig_idx is not None`, build `pos = np.empty(length, dtype=np.int64)` with `[start_pos, *(start_pos + 1 + orig_idx), start_pos + seg_res_len + 1]` when `include_special=True` and `start_pos + 1 + orig_idx` when `include_special=False`.
    - Populate `orig_pos = _build_orig_pos_tensor(chunk, l_max, device)` on `_ChunkGatherPlan`.
  - Update `_slice_chunk_values(chunk, contact_values, contact_min_sep) -> tuple[Tensor, list[int], list[int], list[int]]`:
    - For each `m`: if `orig_idx is None`, `n_stored = n_valid = (m[3] - contact_min_sep) * (m[3] - contact_min_sep + 1) // 2`, `k = contact_min_sep`; if `orig_idx is not None`, `n_stored = m[3] * (m[3] - 1) // 2`, `n_valid = int((m[3] - np.searchsorted(orig_idx, orig_idx + contact_min_sep, side="left")).sum())`, `k = 1`.
    - Check contiguity and slice `contact_values` using `n_stored`; return `(chunk_vals, rel_offsets, n_valid_list, storage_k_list)`.
  - Update `_dense_chunk_bce` to accept `orig_pos: Tensor` and `storage_k: Tensor` right after `c_lens_t`, computing `sep_mask = (orig_pos[:, None, :] - orig_pos[:, :, None]) >= contact_min_sep` and `span = (c_lens_t - storage_k)[:, None, None]`, `flat_idx = rel_offsets[:, None, None] + i * span - (i * (i - 1)) // 2 + (j - i - storage_k[:, None, None])`.
  - Update `compute_contact_distill_loss`:
    - Filter `valid_meta` using `(m[3] > contact_min_sep if len(m) == 5 else (len(m[5]) >= 2 and int(m[5][-1] - m[5][0]) >= contact_min_sep))`.
    - Pass `plan.orig_pos` (or `_build_orig_pos_tensor(chunk, int(pred_logits.shape[-1]), device)` in the fallback branch) and `storage_k_t = torch.tensor(storage_k_list, dtype=torch.long, device=device)` into `bce_fn(...)`.
- In `docs/training.md`: add one sentence in the 2D contact distillation paragraph describing `distill.contact_max_residues` capping long chains at $O(M^2)$ while preserving original-coordinate `distill.contact_min_sep`.

- [ ] **Step 4: Run full fast test suite, lint, format check, and typecheck**

Run:
```bash
.venv/bin/python -m pytest -m "not slow" -q
ruff check src/ tests/
ruff format --check src/ tests/
ty check src/
```
Expected: all pass cleanly with zero warnings/errors.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/training/contact_distill.py docs/training.md tests/training/test_contact_distill.py tests/training/test_task.py
git commit -m "feat(distill): support subsampled residues in contact heads and dense BCE"
```
