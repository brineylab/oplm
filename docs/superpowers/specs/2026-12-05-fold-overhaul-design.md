# `oplm.fold` Overhaul — YAGNI Purge, Pilot Readiness, and Single-GPU Memory Design

**Date:** 2026-12-05
**Status:** Design agreed in discussion on 2026-12-05; broken into three sequential implementation plans.
**Scope:** Trim accumulated offline curation/parity scaffolding out of `src/oplm/fold/`, standardize structure datasets on self-contained Parquet shard directories, fix correctness/DDP/optimizer bugs blocking pilot-scale training runs, and optimize single-GPU inference and training memory to push sequence lengths as high as possible before requiring Fold-CP.

---

## 1. Overview & Goals

A systematic audit of `src/oplm/fold/` (9,144 lines across 36 files; 6,756 test lines across 35 files; 2.1 MB of milestone logs under `docs/fold/`) identified three distinct layers of work:

1. **Overbuilt offline builders and upstream weight-parity lock-in:** Roughly 5,500 lines of `src/oplm/fold/` consist of raw wwPDB mmCIF/CCD curation (`mmcif.py`, `ChemCompTable`, `oplm fold preprocess`), LM contact-eval dataset builders (`evalsets/`), one-off M0/M2 benchmark/measurement CLIs, and `biohub/ESMFold2-Fast` 6B weight-parity scaffolding (`fixtures.py`, `test_parity.py`, dead zero-padded channels, `token_bonds`). OPLM's folding machinery should only read pre-curated, processed structure datasets—never download, parse, or curate raw archives—and every OPLM fold head trains from scratch.
2. **Correctness, DDP, and pilot-readiness gaps:** Six concrete bugs affect training stability, DDP scaling, and train/inference parity (unresolved-atom crystallographic origin leak into the denoiser, MLM optimizer decay/LR rules corrupting fold weights, missing `drop_last`/`reshuffle_on_refill`/`epoch_seed` plumbing, ~38% DDP straggler waste from per-rank Poisson loop draws, uncentered inference conformers, and silent `OplmModel` RoPE overruns), alongside missing pilot capabilities (symmetric side-chain atom assignment, distillation confidence masking separated from `resolved_loss`, cross-stage `init_from` overrides + trunk freezing, and in-loop EMA evaluation).
3. **Single-GPU memory ceilings:** At width 256 on one B200 (183 GiB), inference currently peaks at 19–29 pair units (OOMing at 5120 tokens for $S=1$ and 4096 tokens for $S=5$), and training OOMs well below 2048-token crops due to dense `(B·S, A, A)` `smooth_lddt` distance matrices, uncheckpointed pair embedders and `DiffusionTransformer`/`AtomBlock` stacks, uncheckpointed outer recurrence loops, and a nucleotide-sized `atoms_per_token_budget: 24`.

To avoid refactoring dead code or mixing structural deletions with numerical and memory changes, the work executes in **three independently testable phases**:

| Phase | Focus | Target Outcome |
|---|---|---|
| **Phase 1** | YAGNI purge & self-contained Parquet contract | `src/oplm/fold/` ~9,144 → ~3,500 lines; unified `oplm train`; self-contained Parquet shards for train + eval |
| **Phase 2** | Training/DDP bug fixes & pilot readiness | All 6 bugs fixed; symmetric atoms, distillation masking, stage overrides/freeze, in-loop EMA eval |
| **Phase 3** | Single-GPU inference & long-crop training memory pass | Inference ~19–29 → ~10 pair units (~5.6k–6k tokens on one B200 for any `num_samples`); 1536–2048 training crops on 1 GPU |

---

## 2. Phase 1 — YAGNI Purge & Self-Contained Parquet Contract

Implemented by [`docs/superpowers/plans/2026-12-05-fold-phase1-yagni-parquet.md`](../plans/2026-12-05-fold-phase1-yagni-parquet.md).

### 2.1 Deletions & Retained Stand-Ins

- **Offline data & eval-set builders (delete):**
  - `src/oplm/fold/data/mmcif.py`, `tests/fold/data/test_mmcif.py`, `tests/fixtures/fold/mmcif/*.cif.gz`, `tests/fixtures/fold/ccd_subset.cif`.
  - `ChemComp`, `ChemCompTable`, and `_cif_value` in `src/oplm/fold/data/ccd.py` (runtime only uses the 21-residue `ReferenceConformers` table in `reference_conformers.json`).
  - `PreprocessConfig`, `preprocess`, `_ShardWriter`, `assign_splits`, checksums, and dataset-card builders in `src/oplm/fold/data/dataset.py` (~483 lines) + `oplm fold preprocess` in `src/oplm/fold/cli.py`.
  - Entire `src/oplm/fold/evalsets/` package (8 files, ~1,455 lines) + `tests/fold/evalsets/` (~1,105 lines) + `oplm fold eval-sets` and `oplm fold eval-coevolution` in `src/oplm/fold/cli.py`. Historical build provenance for `brineylab/oplm-structure-evals` is cited at pinned commits (`c0b5f08`, `843a08c6`) in `docs/data.md`.
- **Temporary frozen ESM-C adapter (keep for now, mark for removal):**
  - Retain `src/oplm/fold/esmc.py`, `tests/fold/test_esmc.py`, and the `oplm[esmc]` optional extra so small-scale smoke and pilot training runs can exercise the folding head before a final OPLM checkpoint is ready.
  - Annotate `src/oplm/fold/esmc.py` with `# shortcut: temporary frozen ESM-C adapter for pre-OPLM smoke/pilot runs; delete (with oplm[esmc]) once OPLM checkpoints take over.`
- **Upstream `biohub/ESMFold2-Fast` 6B parity lock-in & dead channels (delete):**
  - Delete `src/oplm/fold/fixtures.py`, `oplm fold make-fixtures`, `tests/fold/test_fixtures.py`, `tests/fold/test_parity.py`, `tests/fold/data/esmfold2_fast_config.json`, `tests/fold/data/esmfold2_fast_head_keys.txt`.
  - Delete `#esmc` special cases in `modeling_fold.py`, `return_intermediates` and `FoldOutput.intermediates` in `modeling_fold.py`, and `return_states` in `Recurrence.run` (`trunk.py`, which now returns `Tensor` directly).
  - Delete `token_bonds` everywhere (`FoldFeatures.token_bonds`, adjacent-`UNK` bond loop in `featurize.py`, `InputsEmbedder.token_bonds`, `InputsEmbedding.bonds`, `ConfidenceInputEmbedder` & `ConfidenceHead` `bonds` parameter, `pair.token_bond_features`) — immediately frees **1 full pair unit** of memory everywhere.
  - Delete duplicate `res_oh` and zero `deletion_mean` MSA slots in `InputsEmbedder.forward` (`atoms.py`): `s_inputs = torch.cat([a.float(), res_oh], dim=-1)`, shrinking `FoldConfig.single_inputs_width` to `inputs_token_width + num_res_types` (`384 + 33 = 417` at default widths).
  - Delete hardcoded zero `pred_r1` channels `3:6` in `StructureHead.coords_linear` (`diffusion.py`): `nn.Linear(3, config.atom_width, bias=False)` applied directly to `r_noisy`.
  - Lower `FoldConfig.max_atoms_per_token` default from `23` (nucleotide budget) to `14` (strict max heavy atoms across all 20 protein amino acids, `TRP = 14`).
- **Dead internal abstractions & duplicate entry points (delete):**
  - `src/oplm/fold/trimul.py` & `configuration_fold.py`: delete `_FusedForwardReferenceBackward`, `trimul_mixed`, and `"fused"` / `"fused_forward_reference_backward"` backends; keep `"auto"` (cuEquivariance `fused_trimul` on CUDA, reference on CPU) and `"reference"`.
  - `src/oplm/fold/pair.py` & `lm_shim.py`: delete `select_rows`, `select_cols`, and unused `rows`/`cols` parameters.
  - `src/oplm/fold/data/{ccd,complex,featurize,collate}.py`: delete unused `MOL_TYPE_*` constants and `mol_type` fields.
  - Unify fold training into `oplm train` / `python -m oplm.train`: add lazy `elif cfg.fold is not None:` dispatch to `FoldTask()` in `Trainer.__init__` (`src/oplm/training/trainer.py`), then delete `src/oplm/fold/train.py`, `oplm fold train`, and the `"oplm.fold.train"` branch in `src/oplm/slurm/cli.py`.
  - Delete `oplm fold bench-kernels`, `oplm fold measure`, and `PeakMemoryCallback` (`src/oplm/fold/training.py`). `oplm fold` retains only `predict`, `eval`, and `compare`.
- **Milestone logs & configs cleanup:**
  - Delete `docs/fold/{m1,m2,m2a,review-2026-11-17,b200-*.sbatch,bench-kernels*.json,*.xml,*.log,pip-freeze.txt,status.txt}` and `configs/fold/proof-w128.yaml`, citing historical M1/M2 evidence at pinned commit `70b0daf` per `AGENTS.md`.
  - Retain `docs/fold/inference_length_sweep.py`, `docs/fold/inference-length-sweep.sbatch`, and `docs/fold/inference-memory/` for Phase 3 benchmarking, and keep `configs/fold/proof-w256.yaml` updated for the new self-contained Parquet contract.

### 2.2 Self-Contained Parquet Dataset Contract

Every structure dataset—both `data.train` entries and held-out eval sets (`data.eval` `type: fold_monomer` and `oplm fold eval --data [name=]path`)—is a single `.parquet` file or a directory of `*.parquet` shards discovered via `ShardedProteinDataset._discover_shards`. No `index.parquet`, `manifest.json`, or `targets/*.json` sidecars exist. Because `data.train` points directly at the Parquet shard directory, `Trainer.__init__`'s `train_data_fingerprint(cfg.data.train)` automatically hashes the actual structure shards.

#### Canonical Arrow Schema (`STRUCTURE_SCHEMA` in `src/oplm/fold/data/complex.py`)

| Column | Arrow Type | Semantics |
|---|---|---|
| `id` | `pa.string()` | Entry identifier (e.g., PDB ID, AFDB/ESM accession) |
| `is_distillation` | `pa.bool_()` | Nullable (`False` when absent/null); `True` for predicted teacher structures |
| `chain_ids` | `pa.list_(pa.string())` | Chain identifier per polymer chain (e.g., `["A"]`, `["A", "B"]`) |
| `entity_ids` | `pa.list_(pa.int32())` | Nullable; entity index per chain (defaults to distinct-sequence assignment) |
| `sym_ids` | `pa.list_(pa.int32())` | Nullable; copy index within entity (defaults to `0..k-1` per entity) |
| `sequences` | `pa.list_(pa.string())` | Canonical 20 amino acid one-letter codes + `X` for unknown, one string per chain |
| `atom_coords` | `pa.list_(pa.float32())` | Flattened `(A * 3,)` heavy-atom coordinates in Å, concatenated across chains in `ReferenceConformers` template order; `0.0` where unresolved |
| `atom_resolved` | `pa.list_(pa.bool_())` | `(A,)` resolved mask aligned with `atom_coords` |
| `atom_plddt` | `pa.list_(pa.float32())` | Nullable `(A,)` per-atom teacher confidence in `[0, 1]`; when null/absent, defaults to `1.0` where `atom_resolved` and `0.0` where unresolved |

#### Derived Geometry & `FoldTargets`

- All token- and atom-index arrays (`token_res_type`, `token_asym_id`, `token_entity_id`, `token_sym_id`, `token_residue_index`, `token_atom_start`, `token_atom_count`, `token_center_atom`, `token_rep_atom`, `atom_to_token`) are derived deterministically on load from `sequences` + `ReferenceConformers`. `row_to_complex` validates that `len(atom_coords) == 3 * expected_atoms` and `len(atom_resolved) == expected_atoms` (and `atom_plddt` when non-null).
- `FoldTargets` holds `coords (B, A, 3)`, `resolved (B, A)`, `plddt (B, A)`, `frame_atom_idx (B, L, 3)`, and `is_distillation (B,)` bool.
- `StructureDataset(ShardedProteinDataset)` scans only `["sequences", "atom_resolved"]` per Parquet row group at `__init__` to determine eligible rows and eligible chains (`len(seq) <= max_chain_length` and `resolved_residues >= min_resolved_residues`), retaining `ShardedProteinDataset`'s native per-row-group `_units` (dropping empty row groups). `_read_unit` reads its single Parquet row group once sequentially with zero random-access read amplification.
- `load_targets(path, *, target_set=None, max_length=None, limit=None, conformers=None)` streams chains directly from self-contained Parquet shards, dropping `auth_chain_id` and `TargetCoverage.missing`. `FoldMonomerTask` reads `self.path` directly and labels metrics using `self.name` (no `target_set` config field).
- Real PDB test fixtures (`1crn`, `1ejg`, `1jb6`, `1l2y`, `2ds7`, `4hhb`) are migrated once into `tests/fixtures/fold/structures.parquet` under `STRUCTURE_SCHEMA` before `mmcif.py` is deleted, preserving real-structure test coverage.

---

## 3. Phase 2 — Training/DDP Bug Fixes & Pilot Readiness

Implemented by a dedicated Phase 2 plan after Phase 1 lands.

### 3.1 Six Concrete Bug Fixes

1. **Unresolved-atom crystallographic origin leak (`modeling_fold.py`, `diffusion.py`):**
   - *Bug:* Unresolved atoms sit at `(0, 0, 0)` with `atom_mask=True`. `center_random_augmentation` subtracts the resolved centroid $\mu_{\text{res}}$ from *all* atoms, sending unresolved atoms to $-R\mu_{\text{res}} + \text{shift} + \sigma\epsilon$ (often 50–300 Å away at small $\sigma$), where `AtomEncoder` attends to them.
   - *Fix:* After `center_random_augmentation`, replace coordinates of unresolved atoms (`~res_s`) in `x_aug` with the sample's augmented resolved centroid $\mu_{\text{aug}}$ (which is near `0` + random translation) before adding $\sigma\epsilon$, so unresolved atoms carry zero leak of the original crystallographic offset.
2. **Fold-safe optimizer parameter partitioning (`src/oplm/training/optim.py`, `src/oplm/config.py`):**
   - *Bug:* `src/oplm/configs/train/base.yaml` injects MLM Muon defaults (`adamw_lr_mult: 0.333`, `weight_decay_to_init: 0.1`, `embedding_weight_decay: 0.01`). In `partition_optimizer_params`: (a) `attn_gate.bias` and `mlp_gate.bias` (`_init_bias = -2.0`) match `.endswith(".bias")` and decay toward `0.0` at 10× strength (`wd=0.1`); (b) `parcae.input_matrix_continuous` and `parcae.out_proj.weight` (identity-initialized) decay toward `0.0`; (c) `"embed" in name` substring matching hits all 35 2D `nn.Linear` weights under `input_embedder.*` and `confidence_head.input_embedder.*`; (d) `*norm.weight` matches `pair_transition.norm.weight` while missing `tri_mul_{out,in}.norm_{start,mix}.weight`.
   - *Fix:* Add module-aware parameter classification in `partition_optimizer_params` (identifying `nn.Embedding`, `nn.LayerNorm`/`RMSNorm`, `_init_bias`, and identity-initialized `parcae.input_matrix_continuous` / `parcae.out_proj.weight` directly rather than by fragile name substrings), add `validate_fold_compat(cfg)` enforcing `optimizer == "adamw"` and decoupling fold AdamW runs from Muon's `adamw_lr_mult: 0.333` and `weight_decay_to_init: 0.1`, and update `configs/fold/proof-w256.yaml` accordingly.
3. **`FoldTask.build_dataloader` and `StructureDataset` seed/rollover fixes (`training.py`, `dataset.py`):**
   - *Bug:* `FoldTask.build_dataloader` omits `drop_remainder=cfg.data.drop_last` on `StructureDataset`, `reshuffle_on_refill=cfg.data.reshuffle_on_refill` on `InterleavedDataset`, and `drop_last=cfg.data.drop_last` on `DataLoader` (allowing partial tail batches that trigger per-rank `FlexAttention` static recompiles and can desynchronize `_batches_in_epoch` across DDP ranks at `_SaveDeferral.decide`). Additionally, `StructureDataset._read_unit` hashes `self._epoch` instead of `epoch_seed`, causing mixed-source refills to replay pass-0 chains, crops, and rotations identically.
   - *Fix:* Wire `drop_remainder`, `reshuffle_on_refill`, and `drop_last` through `FoldTask.build_dataloader`, and hash `epoch_seed` (not `self._epoch`) inside `_example_seed`.
4. **Rank-synchronized `draw_num_loops` (`modeling_fold.py`, `training.py`):**
   - *Bug:* Each DDP rank draws `loops ~ Clamp(Poisson(3), 1, 6)` independently. Across 32 ranks with `accum=1`, $\mathbb{E}[\max_{r=1..32} \text{loops}_r] = 5.94$ (94.1% of steps hit 6 loops) instead of `3.00`, causing ~38% DDP straggler waste.
   - *Fix:* Draw `loops` from a step-indexed generator seeded identically across ranks (e.g., `(cfg.train.seed, micro_step_counter)`), while keeping noise/augmentation/dropout RNGs rank-decorrelated.
5. **Consistent conformer centering (`src/oplm/fold/data/ccd.py`, `featurize.py`):**
   - *Bug:* `reference_conformers.json` centroids have norms 0.13–0.63 Å (`ALA` 0.63 Å, `UNK` 1.15 Å). Training (`featurize_complex` with `generator`) centered per token, while inference (`featurize`) used raw uncentered conformers.
   - *Fix:* Center each `ResidueTemplate.positions` (`pos - pos.mean(0)`) once inside `ReferenceConformers.load()` so train and inference inputs share identical centering.
6. **`OplmModel` `max_position_embeddings` guard (`modeling_fold.py`, `training.py`):**
   - *Bug:* `lm_max_chain_length=1024` produces `1026` tokens (`<cls>...<eos>`), silently extending `OplmModel`'s RoPE cache past its trained `max_position_embeddings` without error.
   - *Fix:* Validate `lm_max_chain_length + 2 <= lm.config.max_position_embeddings` in `attach_lm` / `FoldTask.build_model` whenever the frozen LM is an `OplmModel` (raising `ValueError` with an actionable message).

### 3.2 Pilot & Staged-Training Capabilities

1. **Symmetric side-chain atom assignment (`losses.py`, `eval/metrics.py`):**
   - Add deterministic $C_2$-symmetric atom-swap resolution for `ASP` (`OD1`/`OD2`), `GLU` (`OE1`/`OE2`), `PHE` (`CD1`/`CD2` + `CE1`/`CE2`), `TYR` (`CD1`/`CD2` + `CE1`/`CE2`), and `ARG` (`NH1`/`NH2`): pick the lower-error permutation per residue under rigid-aligned predicted/rollout coordinates before computing `diffusion_mse`, `smooth_lddt`, `plddt_loss`, and eval all-atom `lddt`.
2. **Distillation `coord_mask` vs `supervise_resolved` (`modeling_fold.py`, `losses.py`, `config.py`):**
   - Add `FoldRunConfig.min_distillation_plddt: float = 0.7`.
   - Define `coord_mask = resolved & (~t.is_distillation[:, None] | (t.plddt >= min_distillation_plddt))` for distogram, diffusion MSE, smooth lDDT, pLDDT, PDE, and PAE losses.
   - Gate `resolved_loss` per example by `supervise_resolved = ~t.is_distillation` so teacher predictions (where every atom is present) do not corrupt experimental missing-density calibration.
3. **Cross-stage `train.init_from` overrides & trunk freezing (`training.py`, `config.py`):**
   - Split `FoldConfig` fields in `load_initial_head` into tensor-shape architectural fields (must match) vs training/sampling hyperparameters (`pair_dropout`, `trunk_dropout`, `lm_input_mask_fraction`, `recurrence_*`, `inference_*`, `train_noise_*`, `trimul_*`, `attention_backend`) that may change across stages without raising.
   - Add `FoldRunConfig.freeze_trunk: bool = False` for Stage 4 confidence fine-tuning: freezes all parameters outside `confidence_head`, runs the trunk/diffusion rollout under `torch.no_grad()`, and skips diffusion/distogram gradient computation.
4. **In-loop EMA evaluation (`src/oplm/training/trainer.py`):**
   - When `self._ema is not None`, pass `self._ema.module` (in eval mode) to `self.evaluator.evaluate(...)` (with a clear config/metric convention) so in-training `fold_monomer` TM-score and lDDT track the actual exported `hf_ema/` checkpoint quality.

---

## 4. Phase 3 — Single-GPU Inference & Long-Crop Training Memory Pass

Implemented by a dedicated Phase 3 plan after Phase 2 lands, benchmarked on B200 via `docs/fold/inference_length_sweep.py` and a training memory harness.

### 4.1 Inference Memory (~19–29 → ~10 Pair Units)

At pair width $P = 256$, one bf16 pair unit is $2 P L^2$ bytes (8.0 GiB at $L=4096$, 12.5 GiB at $L=5120$, 18.0 GiB at $L=6144$). Dropping `token_bonds` in Phase 1 already removes 1 held unit. Phase 3 removes the remaining pre-trunk, diffusion, and confidence spikes so a single 183 GiB B200 can fold **~5,600–6,000 tokens at width 256 regardless of `num_samples`**:

1. **Row-chunked bf16 `LanguageModelShim` & lifetime tightening (`lm_shim.py`, `modeling_fold.py`):**
   - Wrap `SingleToPair + pair_output_norm` in `map_rows(..., inference_chunk_size)` casting each chunk to bf16 on CUDA (CUDA autocast runs `nn.LayerNorm` in fp32, currently returning a 2-unit fp32 `lm_z` and causing the 19-unit pre-trunk OOM at $L=5120$).
   - Allocate `z0` *after* `lm_encoder` finishes and `del lm_z` immediately; inside `frozen_lm_hidden_states`, gather `[lm_rows, lm_positions]` per layer before `torch.stack` so full padded chain states across all layers are never simultaneously resident.
2. **On-demand row-chunked `relpos` & early `z_init` release (`atoms.py`, `diffusion.py`, `confidence.py`, `modeling_fold.py`):**
   - Compute `relpos` row-chunked inside `InputsEmbedder`, `DiffusionConditioning.pair`, and `ConfidenceInputEmbedder` instead of storing a full `(B, L, L, P)` `emb.relpos` tensor across the entire forward pass (saves 3 held units + 4 transient units).
   - Release `emb.z_init` as soon as `parcae.run` finishes (and reuse/add in-place into `inject` when gradients are off).
3. **Precomputed 12-layer bf16 DiT pair biases (`diffusion.py`, `attention.py`):**
   - In `StructureHead.prepare`, project `z_cond` into the 12-layer DiT pair biases `(12, B, 16, L, L)` in bf16 (192 channels vs 256 = 25% narrower, and 62% smaller than fp32 `inp.z`), freeing `z_cond` before `sample()`.
   - Index `bias[b // S, h, qi, ki]` inside FlexAttention's `score_mod` instead of `bias.repeat_interleave(S, 0)`, eliminating the $S$-scaling pair copy and 12 per-step `LayerNorm + Linear` pair projections.
4. **Sample-independent `ConfidenceHead` memory (`confidence.py`, `predict.py`):**
   - Free caller `z` once `base` is assembled; store `base` in bf16 (1 unit instead of 2); row-chunk `dist_bin_pairwise_embed`.
   - Add `return_pair_logits: bool = True` (`False` inside `fold()`), discarding `(B, L, L, 64)` fp32 `pae_logits` and `pde_logits` after computing `pae`, `pde`, `ptm`, `iptm`, and `pair_chains_iptm` per sample so peak GPU memory is independent of `num_samples`.
5. **Contracted `plddt_weight` / `resolved_weight` gather (`confidence.py`):**
   - Replace `self.plddt_weight[slot]` (which materializes `(B, A, 384, 50)` = 15.1 GiB + backward copies at $B=4, L=2048$) with `torch.einsum("bac,kcb->bakb", h, weight)` followed by `.gather(2, slot)` (only `(B, A, 14, 50)`).

### 4.2 Long-Crop Training Memory (Reaching $L = 1536\text{–}2048$ on One GPU)

1. **Sparse 15 Å neighbor list in `smooth_lddt` & real-atom compaction in `plddt_loss` (`losses.py`):**
   - Precompute the sparse reference neighbor index `(batch_idx, i_idx, j_idx)` within 15 Å once per base example under `torch.no_grad()`, replacing dense `(B·S, A, A)` pairwise distance tensors (~74+ GiB → ~2 GiB at $L=2048, S=8$).
   - Compact `plddt_loss` onto real atoms before building the atom-to-CA distance matrix.
2. **Activation checkpointing on pair embedders (`lm_shim.py`, `atoms.py`, `diffusion.py`, `confidence.py`):**
   - Checkpoint (`use_reentrant=False`) `DiffusionConditioning.pair` (~56 GiB saved at $L=2048$), `LanguageModelShim` (~14 GiB saved; commute `layer_weights` softmax mix before the bias-free `pair_proj`), `InputsEmbedder` pair initialization, and `ConfidenceInputEmbedder`.
3. **Nested loop-level checkpointing in `Recurrence.run` (`trunk.py`):**
   - Wrap each gradient-carrying recurrence iteration in an outer `checkpoint(..., use_reentrant=False)` around the block-checkpointed trunk, halving retained trunk boundary tensors across `recurrence_grad_loops=2` from 56 to 28 (>60 GiB saved at $L=2048$).
4. **Block-level checkpointing in diffusion/atom stacks & protein-sized defaults (`diffusion.py`, `atoms.py`, `modeling_fold.py`, `config.py`):**
   - Propagate `gradient_checkpointing` from `OplmFoldPreTrainedModel` to `DiffusionTransformer`, `AtomEncoder`, and `AtomDecoder`.
   - Reuse precomputed, checkpointed 12-layer DiT pair biases across diffusion microbatches instead of recomputing them per microbatch.
   - Default `FoldRunConfig.diffusion_microbatch = 4` (instead of `None`) and `FoldRunConfig.atoms_per_token_budget = 14` (42% reduction in all atom-axis tensors and attention compute vs the nucleotide budget of `24`).
