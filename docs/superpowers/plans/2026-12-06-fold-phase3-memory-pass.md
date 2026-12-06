# `oplm.fold` Overhaul — Phase 3: Single-GPU Inference & Long-Crop Training Memory Pass Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce single-GPU inference peak memory from ~19–29 pair units to ~10 pair units regardless of `num_samples` (targeting ~5,600–6,000 tokens at width 256 on one B200) and unlock long-crop (`L = 1536–2048`) single-GPU training via sparse `smooth_lddt`, compacted `plddt_loss`, nested loop/module activation checkpointing, and protein-sized defaults.

**Architecture:** All optimizations preserve checkpoint tensor names and numerical equivalence (within bf16 autocast precision on CUDA and exact fp32 parity on CPU). Pre-trunk memory drops via per-layer LM gather, commuted `layer_weights` mix + row-chunked bf16 `LanguageModelShim`, on-demand row-sliced `relpos_fn` (eliminating held `emb.relpos`), and releasing `lm_z`/`z_init` before `z0`/`parcae.run` exit. Diffusion sampling precomputes 12-layer DiT `pair_biases` (`(12, B, H, L, L)`, bf16 on CUDA) once in `StructureHead.prepare`, freeing `z_cond` and broadcasting across samples inside `pair_biased_attention` without `repeat_interleave`. `ConfidenceHead` stores `base` in bf16 on CUDA during inference, contracts `plddt_weight`/`resolved_weight` at the token level, frees sole-owner caller `z` before `_score`, and drops pair logits when `return_pair_logits=False` (`fold()` and `inference_length_sweep.py`). Training adds tiled sparse `< 15 Å` `smooth_lddt`, compacted `plddt_loss`, non-reentrant activation checkpointing across outer recurrence iterations and embedder/diffusion/atom modules, and protein defaults (`atoms_per_token_budget = 14`, `diffusion_microbatch = 4`).

**Tech Stack:** Python 3.11+, PyTorch, FlexAttention, cuEquivariance, Transformers, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-12-05-fold-overhaul-design.md` (§4 Phase 3).

## Global Constraints

- Work in isolated git worktree `.worktrees/fold-phase3-memory-pass` on branch `feat/fold-phase3-memory-pass` forked from `main` (`bfee987`); never modify root repo branches or untracked files in `/home/bryanbriney/git/oplm`.
- Prefix every pytest invocation with `HOME=/tmp PYTHONPATH=$PWD/src` and run `ty` with `VIRTUAL_ENV=/home/bryanbriney/git/oplm/.venv` so imports resolve to the worktree's `src/`.
- Follow `AGENTS.md`: `from __future__ import annotations`, modern `X | Y` typing, `pathlib.Path` only, no logic in `__init__.py`, 100-char line length, `python -m pytest`, clean `ruff check`, `ruff format --check`, `ty check src/`, and `tests/test_docs.py`.
- Keep all checkpoint `state_dict` parameter names and shapes identical and all Boltz-2 / upstream parity tests green.

## Review Focus

- **CUDA bf16 autocast vs CPU fp32 precision:** On CUDA under autocast, `LanguageModelShim` and `InputsEmbedder` must emit `bfloat16` pair tensors (1 unit, not 2-unit fp32 `LayerNorm` promotions), and `ConfidenceInputEmbedder` + `DiffusionTransformer.project_pair_biases` must emit `bfloat16` on CUDA (when `not torch.is_grad_enabled()` for `ConfidenceInputEmbedder`, and always on CUDA for `pair_biases`), while keeping `float32` on CPU so CPU transcription/autocast tests stay exact (`1e-5`–`1e-6`).
- **Detached `relpos_fn` into `ConfidenceHead` during training:** Replacing eager `emb.relpos` `(B, L, L, P)` with lazy `emb.relpos_fn: Callable[[slice], Tensor]` must still detach `relpos` (`lambda sl: emb.relpos_fn(sl).detach()`) when calling `self.confidence_head(...)` in `_train_branch` so confidence losses never leak gradients into `input_embedder.rel_pos.embed.weight`.
- **Zero-neighbor / `< 2`-atom edge cases in sparse `smooth_lddt`:** When `< 2` atoms are masked-in, `smooth_lddt` must return `0.0`; when `>= 2` atoms are masked-in but zero pairs lie within `cutoff` (`15.0` Å), it must return `1.0` (matching the existing Boltz-2 contract), with finite zero gradients.
- **Nested non-reentrant checkpointing with dropout & non-grad `z0`:** Outer loop checkpointing in `Recurrence.run` (`use_reentrant=False`) wraps inner block-checkpointed `lm_encoder` and `folding_trunk` even when `z0.requires_grad` is `False` (first loop) and when `pair_dropout` / `trunk_dropout` > 0; forward outputs and parameter gradients must match uncheckpointed execution under the same seed.
- **`return_pair_logits=False` refcount release & sample-independent memory:** When `return_pair_logits=False` (`fold()` and `inference_length_sweep.py`), `OplmForFolding.forward` skips `distogram_logits`, transfers sole ownership of `z` into `ConfidenceHead.forward` (which `del z` immediately after `input_embedder`), and `ConfidenceHead._score` frees `pae_logits` before allocating `pde_logits` and returns `None` for both logit fields so peak memory does not grow with `num_samples`.

---

### Task 1: Row-Chunked bf16 `LanguageModelShim`, On-Demand `relpos_fn`, and Pre-Trunk Lifetime Tightening

**Files:**
- Modify: `src/oplm/fold/lm_shim.py`
- Modify: `src/oplm/fold/pair.py`
- Modify: `src/oplm/fold/atoms.py`
- Modify: `src/oplm/fold/diffusion.py`
- Modify: `src/oplm/fold/confidence.py`
- Modify: `src/oplm/fold/modeling_fold.py`
- Test: `tests/fold/test_lm_shim.py`, `tests/fold/test_pair.py`, `tests/fold/test_atoms.py`, `tests/fold/test_diffusion.py`, `tests/fold/test_modeling.py`

**Interfaces:**
- Produces in `oplm.fold.lm_shim`: per-layer gather in `frozen_lm_hidden_states`, commuted softmax mix in `LanguageModelShim.mix`, row-chunked `LanguageModelShim.forward` (`row_chunk_size = config.inference_chunk_size`, casting to autocast dtype on CUDA).
- Produces in `oplm.fold.pair`: `row_slice: slice = slice(None)` on `relpos_features` and `RelativePositionEncoding.forward`.
- Produces in `oplm.fold.atoms`: `InputsEmbedding(s_inputs, z_init: Tensor | None, relpos_fn: Callable[[slice], Tensor], atom_features, rope)` and row-chunked `z_init` in `InputsEmbedder.forward`.
- Produces in `oplm.fold.diffusion`, `oplm.fold.confidence`, `oplm.fold.modeling_fold`: `relpos: Tensor | Callable[[slice], Tensor]` acceptance, detached `relpos_fn` in `_train_branch`, and pre-trunk lifetime tightening (`del lm_z` before `z0`, `emb.z_init = None` after `parcae.run`).

- [ ] **Step 1: Write failing tests for row-chunked `LanguageModelShim`, row-sliced `RelativePositionEncoding`, `InputsEmbedding.relpos_fn`, and pre-trunk lifetime tightening**
- [ ] **Step 2: Run targeted tests and verify RED**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/test_lm_shim.py tests/fold/test_pair.py tests/fold/test_atoms.py tests/fold/test_diffusion.py tests/fold/test_modeling.py -q`
- [ ] **Step 3: Implement Task 1 changes across `lm_shim.py`, `pair.py`, `atoms.py`, `diffusion.py`, `confidence.py`, `modeling_fold.py`**
- [ ] **Step 4: Run targeted tests (plus `tests/fold/test_modeling_train.py`), `ruff`, `ty` and verify GREEN**
- [ ] **Step 5: Commit**
  Commit: `perf(fold): row-chunk LanguageModelShim and relpos on demand and tighten pre-trunk lifetimes`

---

### Task 2: Precomputed 12-Layer DiT `pair_biases` and Broadcast `pair_biased_attention`

**Files:**
- Modify: `src/oplm/fold/attention.py`
- Modify: `src/oplm/fold/diffusion.py`
- Test: `tests/fold/test_attention.py`, `tests/fold/test_diffusion.py`, `tests/fold/test_modeling_train.py`

**Interfaces:**
- Produces in `oplm.fold.attention`: `pair_biased_attention` accepting `bias` with leading dim `B_bias` dividing `B_q` without `repeat_interleave` copying (broadcast on dense, `b // samples` inside FlexAttention `score_mod`).
- Produces in `oplm.fold.diffusion`: `DiffusionBlock.project_pair_bias`, `DiffusionTransformer.project_pair_biases` (`(num_layers, B, H, L, L)`, bf16 on CUDA, fp32 on CPU, zero-copy row-chunked pre-allocation under `no_grad`), `DenoiserInputs.pair_biases` replacing `DenoiserInputs.z`, and shared `pair_biases` across diffusion microbatches and sampler steps.

- [ ] **Step 1: Write failing tests for broadcast `pair_biased_attention` and `DenoiserInputs.pair_biases`**
- [ ] **Step 2: Run targeted tests and verify RED**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/test_attention.py tests/fold/test_diffusion.py tests/fold/test_modeling_train.py -q`
- [ ] **Step 3: Implement broadcast `pair_biased_attention`, `project_pair_biases`, and `DenoiserInputs.pair_biases`**
- [ ] **Step 4: Run targeted tests, `ruff`, `ty` and verify GREEN**
- [ ] **Step 5: Commit**
  Commit: `perf(fold): precompute 12-layer DiT pair biases and broadcast in pair_biased_attention`

---

### Task 3: Sample-Independent `ConfidenceHead` (`return_pair_logits=False`) and Contracted `plddt`/`resolved` Readout

**Files:**
- Modify: `src/oplm/fold/confidence.py`
- Modify: `src/oplm/fold/modeling_fold.py`
- Modify: `src/oplm/fold/predict.py`
- Modify: `docs/fold/inference_length_sweep.py`
- Test: `tests/fold/test_confidence.py`, `tests/fold/test_predict.py`, `tests/fold/test_modeling.py`

**Interfaces:**
- Produces in `oplm.fold.confidence`: `ConfidenceOutput` (`pae_logits: Tensor | None`, `pde_logits: Tensor | None`), `ConfidenceHead.forward(..., *, return_pair_logits: bool = True)`, bf16 inference `base` and row-chunked `dist_bin_pairwise_embed` on CUDA, sole-owner `del z` after `input_embedder`, and token-level contracted `plddt_weight`/`resolved_weight` gather.
- Produces in `oplm.fold.modeling_fold` & `oplm.fold.predict`: `FoldOutput` (`distogram_logits: Tensor | None`, `pair: Tensor | None`), `OplmForFolding.forward(..., *, return_pair_logits: bool = True)`, `fold()` and `inference_length_sweep.py` passing `return_pair_logits=False`.

- [ ] **Step 1: Write failing tests for contracted `plddt`/`resolved` readout, `return_pair_logits=False`, and sole-owner `z` release**
- [ ] **Step 2: Run targeted tests and verify RED**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/test_confidence.py tests/fold/test_predict.py tests/fold/test_modeling.py -q`
- [ ] **Step 3: Implement Task 3 changes across `confidence.py`, `modeling_fold.py`, `predict.py`, `inference_length_sweep.py`**
- [ ] **Step 4: Run targeted tests, `ruff`, `ty` and verify GREEN**
- [ ] **Step 5: Commit**
  Commit: `perf(fold): make ConfidenceHead sample-independent and contract plddt/resolved readouts`

---

### Task 4: Sparse 15 Å `smooth_lddt`, Compacted `plddt_loss`, Nested Loop & Module Checkpointing, and Protein Budget Defaults

**Files:**
- Modify: `src/oplm/fold/losses.py`
- Modify: `src/oplm/fold/trunk.py`
- Modify: `src/oplm/fold/lm_shim.py`
- Modify: `src/oplm/fold/atoms.py`
- Modify: `src/oplm/fold/diffusion.py`
- Modify: `src/oplm/fold/confidence.py`
- Modify: `src/oplm/config.py`
- Modify: `src/oplm/fold/data/collate.py`
- Test: `tests/fold/test_losses.py`, `tests/fold/test_trunk.py`, `tests/fold/test_modeling.py`, `tests/fold/test_modeling_train.py`, `tests/fold/data/test_collate.py`, `tests/training/test_config.py`

**Interfaces:**
- Produces in `oplm.fold.losses`: tiled sparse `< 15 Å` `smooth_lddt` and real-atom-compacted `plddt_loss`.
- Produces in `oplm.fold.{trunk,lm_shim,atoms,diffusion,confidence}`: `gradient_checkpointing = False` toggled automatically by `OplmFoldPreTrainedModel.gradient_checkpointing_enable()`/`disable()`, including outer loop checkpointing in `Recurrence.run`.
- Produces in `oplm.config` & `oplm.fold.data.collate`: `FoldRunConfig.atoms_per_token_budget = 14`, `FoldRunConfig.diffusion_microbatch = 4`, and `collate_examples`/`collate_rows` default `atoms_per_token_budget = 14`.

- [ ] **Step 1: Write failing tests for sparse `smooth_lddt` edge cases/grads, compacted `plddt_loss`, full module + nested loop checkpointing parity, and protein budget defaults**
- [ ] **Step 2: Run targeted tests and verify RED**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/test_losses.py tests/fold/test_trunk.py tests/fold/test_modeling.py tests/fold/test_modeling_train.py tests/fold/data/test_collate.py tests/training/test_config.py -m "not slow" -q`
- [ ] **Step 3: Implement sparse `smooth_lddt`, compacted `plddt_loss`, module & nested loop checkpointing, and protein defaults**
- [ ] **Step 4: Run targeted tests, `ruff`, `ty` and verify GREEN**
- [ ] **Step 5: Commit**
  Commit: `perf(fold): add sparse smooth_lddt, nested loop/module checkpointing, and protein budget defaults`

---

### Task 5: Training Memory Sweep Harness, Documentation Updates, and Full Verification

**Files:**
- Create: `docs/fold/training_memory_sweep.py`
- Modify: `src/oplm/fold/eval/tasks.py`
- Modify: `docs/FOLD.md`
- Modify: `docs/config.md`
- Test: `tests/fold/test_cli.py`, `tests/test_docs.py`

**Interfaces:**
- Produces: `docs/fold/training_memory_sweep.py` single-GPU training peak memory sweep script and updated docs describing Phase 3 inference & training memory optimizations and defaults.

- [ ] **Step 1: Add smoke test for `docs/fold/training_memory_sweep.py` in `tests/fold/test_cli.py` and verify RED**
- [ ] **Step 2: Create `docs/fold/training_memory_sweep.py`, clean up stale comment in `src/oplm/fold/eval/tasks.py`, and update `docs/FOLD.md` & `docs/config.md`**
- [ ] **Step 3: Run all 4 verification gates (`tests/test_docs.py`, full `pytest -m "not slow" -q`, `ruff check` & `ruff format --check`, `ty check src/`)**
- [ ] **Step 4: Commit**
  Commit: `docs(fold): add training memory sweep script and document Phase 3 memory optimizations`
