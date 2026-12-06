# `oplm.fold` Overhaul — Phase 2: Training/DDP Bug Fixes & Pilot Readiness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix all six correctness, DDP, and optimizer bugs blocking pilot-scale folding runs and add the four pilot/staged-training capabilities (symmetric side-chain assignment, distillation pLDDT/resolved masking, cross-stage `init_from` overrides with `freeze_trunk`, and in-loop EMA evaluation).

**Architecture:** Fixes build cleanly on Phase 1's self-contained Parquet contract (`STRUCTURE_SCHEMA`) and unified `oplm train` entry point. Optimizer grouping becomes module-aware in `oplm.training.optim` (with `validate_fold_compat` and `load_config` decoupling fold AdamW runs from Muon defaults), `StructureDataset` hashes `epoch_seed` while `FoldTask` wires `drop_last`/`reshuffle_on_refill` and rank-synchronized step-indexed loop draws, `oplm.fold.losses` gains vectorized $C_2$ symmetric atom resolution shared by training and monomer eval, and `OplmForFolding` / `Trainer` gain distillation masking, `freeze_trunk`, stage-mutable `init_from`, and in-loop EMA evaluation.

**Tech Stack:** Python 3.11+, PyTorch, PyArrow/Parquet, NumPy, Transformers, Accelerate, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-12-05-fold-overhaul-design.md` (§3 Phase 2).

## Global Constraints

- Work in isolated git worktree `.worktrees/fold-phase2-pilot-readiness` on branch `feat/fold-phase2-pilot-readiness` forked from `main` (`4905235`); never modify untracked files in `/home/bryanbriney/git/oplm`.
- Prefix every pytest invocation with `HOME=/tmp PYTHONPATH=$PWD/src` and run `ty` with `VIRTUAL_ENV=/home/bryanbriney/git/oplm/.venv` so imports resolve to the worktree's `src/`.
- Follow `AGENTS.md`: `from __future__ import annotations`, modern `X | Y` typing, `pathlib.Path` only, no logic in `__init__.py`, 100-char line length, `python -m pytest`, clean `ruff check`, `ruff format --check`, `ty check src/`, and `tests/test_docs.py`.
- Keep all existing MLM, distillation, EMA, checkpoint, and Slurm tests green with zero behavior regressions on non-fold runs.

## Review Focus

- **Partially resolved symmetric side chains:** In `ASP`/`GLU`/`PHE`/`TYR`/`ARG`, if one atom of a symmetric pair is unresolved (sitting at `(0, 0, 0)`), swapping coordinates without permuting `resolved` pairs a resolved atom with `(0, 0, 0)`. `resolve_symmetric_atoms` must require *every* atom in a residue's symmetric swap pairs to be masked-in (`mask == True`) before permitting a swap (pinned in Task 4).
- **Mixed and all-distillation batches in `resolved_loss`:** Zeroing distillation examples and dividing by batch size `B` dilutes experimental `resolved_loss` gradients by `1 - distill_fraction`, while an all-distillation batch must return finite `0.0` with zero gradient into `resolved_weight`. Reduce per-example `resolved_loss` with `masked_mean(res, ~t.is_distillation, (0,))` (pinned in Task 4).
- **Checkpoint resume & accumulation continuity of rank-synced `draw_num_loops`:** With `gradient_accumulation_steps > 1`, resuming at `global_step` must restore `FoldTask._micro_step = global_step * gradient_accumulation_steps` via `sync_aux_schedule` so post-resume loop counts match an uninterrupted run without perturbing the rank-decorrelated noise RNG (pinned in Task 3).
- **Explicit `train.weight_decay_to_init` / `train.adamw_lr_mult` overrides on fold runs:** Decoupling `load_config` from `base.yaml`'s Muon defaults when `fold:` is set must still honor explicit YAML/CLI overrides while pulling `_init_bias = -2.0` gates toward `-2.0` (never `0.0`) and keeping identity-initialized `parcae` matrices undecayed (pinned in Task 2).
- **Submodule `.eval()` preservation under `freeze_trunk=True` and EMA evaluation:** `Trainer.train()` and `Evaluator.run_due()` call `model.train()`. `OplmForFolding.train()` must keep frozen non-`confidence_head` submodules in `.eval()` whenever `_freeze_trunk` is active (disabling `pair_dropout`, `trunk_dropout`, and LM input masking), and `Evaluator.run_due()` must restore `unwrapped.train(was_training)` so `ema.module` remains in `.eval()` (pinned in Task 5).

---

### Task 1: Reference Conformer Centering, `OplmModel` Context Guard, and Unresolved-Atom Origin Leak Fix

**Files:**
- Modify: `src/oplm/fold/data/ccd.py`
- Modify: `src/oplm/fold/data/featurize.py`
- Modify: `src/oplm/fold/diffusion.py`
- Modify: `src/oplm/fold/lm_shim.py`
- Modify: `src/oplm/fold/modeling_fold.py`
- Modify: `tests/fold/helpers.py`
- Test: `tests/fold/data/test_ccd.py`, `tests/fold/data/test_featurize.py`, `tests/fold/test_diffusion.py`, `tests/fold/test_lm_shim.py`, `tests/fold/test_modeling.py`

**Interfaces:**
- Produces in `oplm.fold.data.ccd`: centered `ResidueTemplate.positions` (`mean(dim=0) == 0`) from `ReferenceConformers.load()`.
- Produces in `oplm.fold.diffusion`: `mask_unresolved_coords(x_aug: Tensor, resolved: Tensor) -> Tensor` replacing unresolved positions with the sample's augmented resolved centroid (or `0` when no atom is resolved).
- Produces in `oplm.fold.modeling_fold` / `oplm.fold.lm_shim`: `ValueError` guard on `OplmModel` context length (`lm_max_chain_length + 2 <= lm.config.max_position_embeddings` in `attach_lm`, and `lm_input_ids.shape[1] <= lm.config.max_position_embeddings` in `frozen_lm_hidden_states`).

- [ ] **Step 1: Write failing tests for conformer centering, `OplmModel` context bounds, and unresolved-atom translation invariance**
  Add unit tests in `test_ccd.py`, `test_featurize.py`, `test_diffusion.py`, `test_lm_shim.py`, and `test_modeling.py`; update `tiny_lm` default `max_position_embeddings=256` and `tiny_fold_run_cfg` default `lm_max_chain_length=254` / `drop_last=False` in `tests/fold/helpers.py`.
- [ ] **Step 2: Run targeted tests and verify RED**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/data/test_ccd.py tests/fold/data/test_featurize.py tests/fold/test_diffusion.py tests/fold/test_lm_shim.py tests/fold/test_modeling.py -q`
- [ ] **Step 3: Implement conformer centering, `mask_unresolved_coords`, and `OplmModel` context guards**
  Center `positions` inside `ReferenceConformers.load()`, drop redundant centering in `featurize_complex`, add `mask_unresolved_coords` in `diffusion.py` and call it after `center_random_augmentation` in `OplmForFolding._train_branch`, and enforce `max_position_embeddings` in `attach_lm` and `frozen_lm_hidden_states`.
- [ ] **Step 4: Run targeted tests and verify GREEN**
- [ ] **Step 5: Commit**
  Commit: `fix(fold): center conformers on load, guard OplmModel context length, and eliminate unresolved-atom origin leak`

---

### Task 2: Fold-Safe Optimizer Partitioning and Config Validation

**Files:**
- Modify: `src/oplm/training/optim.py`
- Modify: `src/oplm/config.py`
- Modify: `src/oplm/training/trainer.py`
- Modify: `configs/fold/proof-w256.yaml`
- Test: `tests/training/test_optim.py`, `tests/fold/test_training.py`, `tests/fold/test_cli.py`

**Interfaces:**
- Produces in `oplm.training.optim`: module-aware `partition_optimizer_params(model, cfg)` using owning module types (`nn.Embedding`, `nn.LayerNorm`/`nn.RMSNorm`/`OplmLayerNorm`/`OplmRMSNorm`), `_init_bias`, and `_init_identity` / `input_matrix_continuous`.
- Produces in `oplm.config`: `validate_fold_compat(cfg: OplmConfig) -> None` (enforcing `optimizer == "adamw"` and `batch_tokens is None` on fold runs) and `load_config` decoupling of un-overridden `base.yaml` Muon defaults (`adamw_lr_mult=1.0`, `weight_decay_to_init=0.0`, `embedding_weight_decay=0.0`) when `cfg.fold is not None`.

- [ ] **Step 1: Write failing tests for fold parameter grouping, `_init_bias=-2.0` decay target, `validate_fold_compat`, and `load_config` decoupling**
  Add tests in `tests/training/test_optim.py`, `tests/fold/test_training.py`, and `tests/fold/test_cli.py` (including explicit `train.weight_decay_to_init` / `train.adamw_lr_mult` override checks).
- [ ] **Step 2: Run targeted tests and verify RED**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/training/test_optim.py tests/fold/test_training.py tests/fold/test_cli.py -m "not slow" -q`
- [ ] **Step 3: Implement module-aware partitioning, `validate_fold_compat`, `load_config` decoupling, and `proof-w256.yaml` explicit fields**
- [ ] **Step 4: Run targeted tests (plus `tests/training/test_config.py`) and verify GREEN**
- [ ] **Step 5: Commit**
  Commit: `fix(fold,optim): make optimizer parameter partitioning module-aware and decouple fold AdamW from Muon defaults`

---

### Task 3: Dataloader `drop_last` / `epoch_seed` Plumbing and Rank-Synchronized `draw_num_loops`

**Files:**
- Modify: `src/oplm/fold/data/dataset.py`
- Modify: `src/oplm/fold/modeling_fold.py`
- Modify: `src/oplm/fold/training.py`
- Test: `tests/fold/data/test_dataset.py`, `tests/fold/test_training.py`, `tests/fold/test_training_distributed.py`

**Interfaces:**
- Produces in `oplm.fold.data.dataset`: `_example_seed(epoch_seed: int, shard_idx: int, row: int) -> int` hashed from `epoch_seed` inside `_read_unit`.
- Produces in `oplm.fold.modeling_fold`: `draw_num_loops(mean: float, min_loops: int, max_loops: int, *, generator: torch.Generator | None = None) -> int`.
- Produces in `oplm.fold.training`: `FoldTask.sync_aux_schedule(global_step: int, *, fresh_start: bool = False) -> None` restoring `_micro_step = 0 if fresh_start else global_step * self._accum`, rank-identical loop draws in `FoldTask.step`, and `drop_remainder`/`reshuffle_on_refill`/`drop_last` wiring in `FoldTask.build_dataloader`.

- [ ] **Step 1: Write failing tests for refill `epoch_seed` diversity, `drop_last` wiring, rank-identical `loops` with decorrelated `sigma_mean`, and accumulation-aware resume continuity**
- [ ] **Step 2: Run targeted tests and verify RED**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/data/test_dataset.py tests/fold/test_training.py -m "not slow" -q`
- [ ] **Step 3: Implement `epoch_seed` hashing, `draw_num_loops(..., generator=...)`, `FoldTask` step-indexed loop sync, and `build_dataloader` flags; update `test_training_distributed.py`**
- [ ] **Step 4: Run targeted tests and verify GREEN**
- [ ] **Step 5: Commit**
  Commit: `fix(fold): wire dataloader drop_last/epoch_seed and synchronize loop draws across DDP ranks`

---

### Task 4: Symmetric Side-Chain Atom Assignment and Distillation `coord_mask` / `supervise_resolved`

**Files:**
- Modify: `src/oplm/fold/data/ccd.py`
- Modify: `src/oplm/config.py`
- Modify: `src/oplm/fold/losses.py`
- Modify: `src/oplm/fold/modeling_fold.py`
- Modify: `src/oplm/fold/training.py`
- Modify: `src/oplm/fold/eval/monomer.py`
- Test: `tests/fold/test_losses.py`, `tests/fold/test_modeling.py`, `tests/fold/eval/test_monomer.py`, `tests/fold/test_training.py`

**Interfaces:**
- Produces in `oplm.fold.data.ccd`: `SYMMETRIC_SWAP_PAIRS: dict[str, tuple[tuple[int, int], ...]]` for `ARG`, `ASP`, `GLU`, `PHE`, `TYR`.
- Produces in `oplm.fold.losses`: `resolve_symmetric_atoms(pred: Tensor, target: Tensor, mask: Tensor, res_type: Tensor, token_mask: Tensor, atom_to_token: Tensor, atom_mask: Tensor) -> Tensor` (vectorized, detached, requires all atoms in a residue's swap pairs to be masked-in).
- Produces in `oplm.config` & `oplm.fold.modeling_fold`: `FoldRunConfig.min_distillation_plddt: float = 0.7`, `TrainSettings.min_distillation_plddt: float = 0.7`, `coord_mask` gating all geometry/confidence-distance losses, and `masked_mean(res, ~t.is_distillation, (0,))` for `resolved_loss`.

- [ ] **Step 1: Write failing tests for $C_2$ symmetric flips (all 5 residues, rigid-transformed `pred`, partial unresolved pair non-swap, uncoupled `PHE` non-swap, eval all-atom `lddt`) and distillation `coord_mask` / mixed-batch & all-distillation `resolved_loss`**
- [ ] **Step 2: Run targeted tests and verify RED**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/test_losses.py tests/fold/test_modeling.py tests/fold/eval/test_monomer.py -q`
- [ ] **Step 3: Implement `SYMMETRIC_SWAP_PAIRS`, `resolve_symmetric_atoms`, `min_distillation_plddt`, `coord_mask` vs `supervise_resolved`, and eval all-atom symmetric `lddt`**
- [ ] **Step 4: Run targeted tests and verify GREEN**
- [ ] **Step 5: Commit**
  Commit: `feat(fold): add C2 symmetric side-chain assignment and distillation pLDDT/resolved masking`

---

### Task 5: Cross-Stage `init_from` Overrides, `freeze_trunk`, In-Loop EMA Eval, and Docs

**Files:**
- Modify: `src/oplm/config.py`
- Modify: `src/oplm/fold/modeling_fold.py`
- Modify: `src/oplm/fold/training.py`
- Modify: `src/oplm/training/ema.py`
- Modify: `src/oplm/eval/evaluator.py`
- Modify: `src/oplm/training/trainer.py`
- Modify: `docs/FOLD.md`, `docs/config.md`, `docs/training.md`, `docs/evaluation.md`
- Test: `tests/fold/test_training.py`, `tests/fold/eval/test_tasks.py`, `tests/test_docs.py`

**Interfaces:**
- Produces in `oplm.config` & `oplm.fold.modeling_fold`: `FoldRunConfig.freeze_trunk: bool = False` (requires `loss_confidence > 0`), `TrainSettings.freeze_trunk: bool = False`, `OplmForFolding.set_freeze_trunk(enabled: bool = True) -> None` (keeping frozen trunk submodules in `.eval()` across `model.train()` calls, running trunk under `torch.no_grad()`, and skipping the noisy diffusion denoiser loop).
- Produces in `oplm.fold.training`: `load_initial_head` permitting `_STAGE_MUTABLE_FIELDS` overrides across stages and applying them before constructing `OplmForFolding`.
- Produces in `oplm.training.trainer` / `oplm.eval.evaluator` / `oplm.training.ema`: in-loop EMA evaluation passing `sync_ema_buffers`-refreshed `self._ema.module` to `Evaluator.run_due` whenever `self._ema` has `n_averaged > 0`, while preserving `was_training` mode.

- [ ] **Step 1: Write failing tests for stage-mutable `init_from` overrides, `freeze_trunk` training (grads/weights/eval-mode/skipped denoiser), and in-loop EMA evaluation**
- [ ] **Step 2: Run targeted tests and verify RED**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/test_training.py tests/fold/eval/test_tasks.py -m "not slow" -q`
- [ ] **Step 3: Implement cross-stage `init_from`, `freeze_trunk`, in-loop EMA evaluation, and documentation updates (`docs/FOLD.md`, `docs/config.md`, `docs/training.md`, `docs/evaluation.md`)**
- [ ] **Step 4: Run full verification gates (`pytest -m "not slow" -q`, `tests/test_docs.py`, `ruff check`, `ruff format --check`, `ty check src/`) and verify GREEN**
- [ ] **Step 5: Commit**
  Commit: `feat(fold,train): add stage init_from overrides, freeze_trunk, in-loop EMA eval, and docs`
