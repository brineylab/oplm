# 2D Contact Distillation: Random Residue Subsampling (`distill.contact_max_residues`)

**Issue:** [#155](https://github.com/brineylab/oplm/issues/155)
**Size:** Small change

## Intent & Why

On UniRef70-10M 1D+2D annealing runs (170M, 32 B200s, `grad_accum=2`), long chains (`mean=307`, `p95=741`, `max=1022`) and higher `distill_frac` (`0.126`) drive quadratic $O(L^2)$ pair work (`Q@K^T` + APC + BCE) and multi-rank `max_r sum(L_i^2)` straggler wait at `nccl:all_reduce` (`1.09s/step` vs `0.57s/step` control). Adding an opt-in `distill.contact_max_residues` cap (`M`, e.g. `384` or `512`) subsamples at most `M` residues without replacement on long chains—capping pair work at $O(M^2)$ and flattening rank-to-rank variance while still supervising long-range contacts across the full sequence span.

## Goals, Non-Goals, and Anti-Goals

- **Goals:**
  - Strict opt-in toggle: `distill.contact_max_residues: null` (default) uses the full contact set with zero behavioral change; when set to `M`, chains with `contact_len <= M` also remain completely un-subsampled.
  - Cap per-segment pair compute, chunk budget, and H2D target payload at $O(M^2)$ for chains with `contact_len > M` across both `AttentionContactHead` and `PairContactHead`.
  - Enforce `|orig_j - orig_i| >= contact_min_sep` in **original** residue coordinates (including adjacent subsampled indices `b - a < min_sep` whose original span is `>= min_sep`, and excluding pairs whose original span is `< min_sep`).
  - Draw a fresh random subset per batch in training (`deterministic=False`), and a deterministic per-row subset when `MLMCollator(..., deterministic=True)`.
- **Non-goals:**
  - Changing the on-disk `teacher_contacts` v1 binary Parquet format.
  - Changing evaluation (contact benchmarks always score full chains).
- **Anti-goals:**
  - Adding CUDA host-device syncs, per-segment Python loops, or `torch.compile` recompiles on mixed subsampled/un-subsampled chunks.
  - Producing NaN losses from 0-pair subsamples, or breaking 5-tuple `ContactMeta` callers / `Trainer._canon_self_check`.

## Constraints

- `DistillConfig.contact_max_residues: int | None = None`. When set, must be an `int` (not `bool`) strictly greater than `contact_min_sep` (pigeonhole guarantees `orig[-1] - orig[0] >= M - 1 >= contact_min_sep`, so every subsample has `>= 1` scorable pair).
- Keep `decode_teacher_contacts(...)` public signature and `(contact_len, vals) | None` return contract unchanged.
- Preserve exact no-op parity when `contact_max_residues is None` or `contact_len <= M`.
- Cluster validation on Barcelona (after implementation): target `< +20%` 2D step-time overhead vs control on UniRef70-10M without regressing `pdb40` / `pdb40_2048` P@L in a matched 25k 170M pilot.

## Approaches

1. **Collate-side subsampling + plain `(M+2) × (M+2)` `AttentionContactHead` *(picked)*:**
   - Sample `M` sorted indices without replacement in DataLoader CPU workers, gather `[<cls>, S, <eos>]` for both `Q` and `K` (`S` only for `PairContactHead`), and pack the `k=1` upper triangle (`M*(M-1)/2` bytes) for subsampled chains while keeping the zero-copy `k=contact_min_sep` path for `L <= M`.
   - Strictly $O(M^2)$, keeps `<cls>`/`<eos>` sinks, equalizes cost across all `L >= M` chains (eliminating stragglers), leaves `_attn_layer_logits` and `_pair_mlp_chunk` kernels untouched, and shrinks H2D contact payloads ~7× on `L=1022, M=384`.
   - Trade-off: softmax normalizes over `M` residues instead of `L`, shifting diffuse attention / sink share on `L > M` chains (to be checked empirically on `pdb40` / `pdb40_2048` in the 25k pilot).
2. **`(M+2) × (M+2)` with Horvitz-Thompson `M/L` scaling:** Same $O(M^2)$ speed and unbiased on diffuse heads, but under-scales sharp single-contact heads where the target key is conditioned on being in `S`.
3. **Subsampled `Q` (`M`) × full `K` (`seg_res_len + 2`):** Exact full-sequence attention submatrix (only APC subsampled), but $O(M \cdot L)$ instead of $O(M^2)$ and retains length-padding / rank straggler variance.

## Design

- **Config (`src/oplm/config.py`, `docs/config.md`):** Add `contact_max_residues: int | None = None` to `DistillConfig`, validated as `None` or `int > contact_min_sep` (rejecting `bool`).
- **Collation & Loader (`src/oplm/data/sequence/collate.py`, `src/oplm/data/sequence/loaders.py`, `docs/data.md`):**
  - Thread `contact_max_residues` from `build_train_dataloader` into `MLMCollator`.
  - Share v1 header validation between `decode_teacher_contacts` (unchanged public API) and an internal subsampling decode path used by `_collect_teacher_contacts`.
  - When `contact_len > contact_max_residues`, draw `M` sorted unique `int32` indices in `[0, contact_len)` (using the per-row generator when `deterministic=True`, global RNG when `False`), extract the `k=1` upper triangle (`M*(M-1)//2` `uint8` values, `0` where `orig_j - orig_i < contact_min_sep`, using `int64` offset arithmetic), and attach `orig_idx` as a 6th element on `ContactMeta`.
  - Un-subsampled segments (`contact_max_residues is None` or `contact_len <= M`) stay exact 5-tuples `(row_idx, start_pos, seg_res_len, contact_len, offset)`. `_finalize_contact_batch` sorts by `(eff_len, eff_tok_len)` ascending so subsampled chains group together. Keeping `orig_idx` on CPU `ContactMeta` keeps `DeviceDataLoader` non-blocking and `Trainer._canon_self_check` filtering intact without extra batch keys.
- **Contact Heads & Loss (`src/oplm/training/contact_distill.py`, `docs/training.md`):**
  - `ContactMeta = tuple[int, int, int, int, int] | tuple[int, int, int, int, int, np.ndarray]`.
  - `chunk_contact_segments`: budgets `(m[3] + 2)^2` for 6-tuple (subsampled) entries and `(m[2] + 2)^2` for 5-tuple entries.
  - `_build_gather_plan`: gathers `[start_pos, *(start_pos + 1 + orig_idx), start_pos + seg_res_len + 1]` for `AttentionContactHead` and `start_pos + 1 + orig_idx` for `PairContactHead`; populates `orig_pos: Tensor` `(C, L_max)` (`[0..c_len-1]` when un-subsampled, `orig_idx` when subsampled) on `_ChunkGatherPlan`.
  - `_slice_chunk_values`: uses `n_stored = c_len * (c_len - 1) // 2` and `storage_k = 1` for subsampled entries, computing exact `n_valid` in $O(M \log M)$ via `np.searchsorted(orig_idx, orig_idx + contact_min_sep, side="left")`.
  - `_dense_chunk_bce`: takes `orig_pos` `(C, L_max)` and `storage_k` `(C,)` (always tensors -> single `torch.compile(..., dynamic=True)` graph, zero recompiles), computing `sep_mask = (orig_pos[:, None, :] - orig_pos[:, :, None]) >= contact_min_sep` and generalized triangular offsets with per-segment `storage_k`.

## Left to the Builder

- Exact helper naming and unit test structure (covering config validation, collate parity & original-coordinate `min_sep`, chunk budgeting, forward/backward parity vs naive reference for both heads on mixed chunks, gradient isolation to sampled residues, and `Trainer._canon_self_check`).
- Keeping `ruff check/format`, `ty check src/`, `tests/test_docs.py`, and the fast pytest suite clean.
