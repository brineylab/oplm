# Structure Prediction Head (`oplm.fold`)

Architecture contract for the folding head, in the role [`architecture.md`](architecture.md)
plays for the language model. The design records live in
[`docs/superpowers/specs/2026-10-07-structure-prediction-head-design.md`](superpowers/specs/2026-10-07-structure-prediction-head-design.md)
and [`docs/superpowers/specs/2026-12-05-fold-overhaul-design.md`](superpowers/specs/2026-12-05-fold-overhaul-design.md);
this document describes `main` today.

## Package layout

```
src/oplm/fold/
├── configuration_fold.py   # FoldConfig (model widths, blocks, inference/chunking knobs)
├── modeling_fold.py        # OplmFoldPreTrainedModel, OplmForFolding, frozen-LM ownership
├── lm_shim.py              # per-layer LN + proj, softmax layer mix, LM -> pair
├── esmc.py                 # temporary frozen ESM-C stand-in (FrozenEsmC, load_esmc; extra oplm[esmc])
├── pair.py                 # block-local pair features (relative positions, outer product/diff)
├── trimul.py               # staged triangle multiplication + cuEquivariance dispatch
├── trunk.py                # pair update block, pair stack, contractive recurrence, map_rows
├── atoms.py                # atom encoder/decoder, 3D RoPE, inputs embedder
├── attention.py            # pair-biased / sliding-window attention: FlexAttention + dense oracle
├── diffusion.py            # DiT, EDM schedule, Karras sampler
├── confidence.py           # confidence + distogram heads, pTM/ipTM
├── losses.py               # diffusion MSE, smooth lDDT, distogram and confidence losses (fp32)
├── training.py             # FoldTask, build_fold_config, require_fold
├── predict.py              # fold(), mmCIF writer, expandable-segments helper
├── cli.py                  # oplm fold predict | eval | compare
├── data/
│   ├── ccd.py              # standard residue vocabulary + packaged CCD reference conformers
│   ├── complex.py          # STRUCTURE_SCHEMA (9-col Parquet), ChainInfo, MolecularComplex
│   ├── crop.py             # contiguous / spatial single-chain crops
│   ├── featurize.py        # ChainSpec or MolecularComplex -> FoldFeatures (+ FoldTargets)
│   ├── collate.py          # FoldBatch under the atom budget
│   └── dataset.py          # StructureDataset (ShardedProteinDataset subclass on Parquet shards)
└── eval/
    ├── metrics.py          # TM-score and lDDT with explicit correspondence and masking
    ├── targets.py          # held-out target loader directly from STRUCTURE_SCHEMA Parquet shards
    ├── monomer.py          # fold and score one chain; score tables, summaries, comparison
    └── tasks.py            # fold_monomer eval task (in-training scoring; EMA when enabled)
tests/fold/                 # mirrors src/oplm/fold/; tests/fixtures/fold/structures.parquet
tests/fold/oracles/         # frozen Boltz-2 loss functions the losses are checked against
```

Dependency direction: `oplm.fold` imports core packages; core imports `oplm.fold` only at two lazy
boundaries: CLI registration in `src/oplm/cli.py` and `FoldTask` auto-selection in
`src/oplm/training/trainer.py` when `cfg.fold` is set. Ported modules name their Biohub source in
their module docstring; [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) carries the Apache 2.0
text.

## Triangle multiplication

Parameters match ESMFold2's `TriangleMultiplicativeBlock`: `norm_start`, `norm_mix` (LayerNorm,
eps `1e-5`), `proj_bundle` (`D -> 4D`, rows `[0:2D]` signal / `[2D:4D]` gate logits), `proj_emit`,
`proj_gate` (no biases). The staged reference forward has three stages:

1. `trimul_pre` (pointwise): fp32-internal LayerNorm, signal and gate projections, sigmoid gate,
   pair mask → `left`, `right`, `zn`.
2. `trimul_contract` (the only cross-row/column op): outgoing
   `out[i,j] = Σ_k left[i,k]·right[j,k]`, incoming `out[i,j] = Σ_k left[k,i]·right[k,j]`, fp32
   accumulation, chunked over output rows (`chunk_size`, default 64). Chunking bounds forward /
   no-grad memory only; under autograd the reference saves both fp32 operands. The pair block must
   be square (`I == J`).
3. `trimul_post` (pointwise): fp32-internal LayerNorm, `proj_emit`, output gate.

Stages 1 and 3 are block-local by construction (tested on random sub-blocks), preserving the
discipline required for future Fold-CP sharding.

Dispatch (`resolve_trimul_path`) is explicit, per call, from device/dtype/width/backend:

| Path | When | Backward |
| --- | --- | --- |
| `reference` | CPU, no cuEquivariance, width not a multiple of 32, or `backend="reference"` | autograd through the staged reference |
| `fused_autograd` | CUDA + cuEquivariance with `backend="auto"` | cuEquivariance library backward |

`TriangleMultiplication.backend` accepts `"auto"` (default) or `"reference"`. On one B200 with
cuEquivariance 0.12.0+ and bf16 (pinned benchmark report at
[`bench-kernels-b200.json`](https://github.com/brineylab/oplm/blob/70b0daf/docs/fold/bench-kernels-b200.json)),
`fused_autograd` ran 25× faster than the eager reference at 2048 tokens / width 256 (75.7 ms vs
1961.1 ms fwd+bwd) at 55% of its peak allocated memory (24.1 GiB vs 44.2 GiB), with lower numerical
error against the fp32 reference than the bf16 reference (`1.10e-2` vs `1.73e-2` max abs error at
384 tokens).

## Attention primitives

- `pair_biased_attention(q, k, v, bias, key_mask)`: logits `q·k/√d + bias[b // S,h,i,j]`, keys
  masked by `key_mask`; accepts a base-batch `bias` whose batch size divides `q`'s (`B_bias | B`)
  and broadcasts across diffusion samples without copying; a batch row with no valid key returns
  zeros.
- `sliding_window_attention(q, k, v, valid, half_window)`: window measured in rank among *valid*
  atoms (`rank = cumsum(valid) - 1`), self always visible, invalid outputs zeroed — matching
  ESMFold2's reference-space semantics.

`backend="auto"` selects compiled FlexAttention with block masks on CUDA and the dense oracle on
CPU (FlexAttention has no CPU backward). Q/K/V dtypes are never changed by these functions.

**Compilation and shapes.** `_compiled_flex` uses `torch.compile(..., dynamic=False)`, so every
new `(B, N, dtype)` compiles once (~1 s on a B200). A dynamic-shape graph runs 2–4× slower forward
and 2.5–5× slower forward+backward on token and atom shapes from 384 to 32768. Past dynamo's
recompile limit (`ensure_flex_recompile_limit`: 64), FlexAttention would silently run eagerly and
materialize the full score matrix, so `_flex` raises on limit hit, resets dynamo, and recompiles
afresh (#107). Tokens pad to multiples of 128 on CUDA and callers pass precomputed `BlockMask`s.

## Model and prediction

`FoldConfig` (`configuration_fold.py`) holds the head widths, block counts, diffusion/sampler
schedule, `max_atoms_per_token = 14` (protein heavy atoms), `single_inputs_width = 417`
(`inputs_token_width + num_res_types`, single-channel token features without duplicate slots or
bond features), and `inference_chunk_size` (default `128`). `OplmForFolding` (`modeling_fold.py`,
`base_model_prefix = "oplm_fold"`) owns the folding trunk (`parcae`), LM shim (`language_model`),
inputs embedder (`input_embedder`), diffusion structure head (`structure_head`), distogram head,
and confidence head (`confidence_head`).

- **Frozen LM ownership.** The frozen language model lives outside the module parameter tree via
  `attach_lm` / `lm_name_or_path` so it never appears in trainable parameters, optimizer state, or
  EMA copies (`__deepcopy__` shares the frozen LM reference). `from_pretrained` and
  `oplm fold predict` cast the loaded LM to bf16 on CUDA; an explicitly attached LM keeps the
  caller's dtype.
- **Temporary ESM-C stand-in (`esmc.py`).** `fold.lm: esmc:esmc_600m` (via optional extra
  `oplm[esmc]`, Python ≥ 3.12) wraps `biohub/ESMC-*` as `FrozenEsmC` so pilot training runs can
  exercise the fold head before a production OPLM checkpoint is ready. Once an OPLM base checkpoint
  replaces ESM-C, `esmc.py` and the `esmc` extra can be removed.
- **Prediction & mmCIF output.** `featurize()` builds `FoldFeatures` from `ChainSpec` sequences
  (one LM row per chain with BOS/EOS; atoms padded to 32; tokens padded to 128 on CUDA).
  `fold()` runs eval-mode inference with deterministic `torch.Generator` seeding and
  `return_pair_logits=False` (skipping `distogram_logits`, dropping final `pair` after the
  confidence input embedder, and releasing `pae_logits`/`pde_logits` as soon as `pae`, `pde`,
  `ptm`, `iptm`, and `pair_chains_iptm` are computed), ranks samples by ipTM (complex) or pTM
  (monomer), and returns a `FoldResult`; `write_mmcif()` writes gemmi mmCIF. Coordinates, the
  sampler, and confidence math disable outer autocast locally (fp32), while the trunk and
  confidence pair stack run under bf16 autocast on CUDA.
- **Historical parity evidence.** The initial inference port was verified against upstream
  `biohub/ESMFold2-Fast` across 5 protein/complex fixtures; those archived logs live at pinned
  commit [`70b0daf`](https://github.com/brineylab/oplm/blob/70b0daf/docs/fold/m1/parity-rerun.log).

```bash
oplm fold predict A:MVLSPADKTNVKAAWGKVGA --model <checkpoint-dir> --out pred.cif
```

## Training data

`oplm.fold.data` consumes **self-contained Parquet shard directories** (matching the rest of
OPLM's data layer) rather than parsing raw mmCIF archives or maintaining sidecar index files.
Dataset curation, homology clustering, filtering, and split assignment happen upstream outside
`oplm`; each training or evaluation split is simply a directory of Parquet shards (or a single
`.parquet` file) conforming to `STRUCTURE_SCHEMA`.

### `STRUCTURE_SCHEMA` (`oplm.fold.data.complex`)

One row per protein entry (single-chain or multi-chain complex), with contiguous per-token atoms
in the packaged CCD template order (`oplm.fold.data.ccd`):

| Column | Arrow type | Contents |
| --- | --- | --- |
| `id` | `string` | Entry identifier (e.g. PDB ID or distillation structure ID) |
| `is_distillation` | `bool` | `True` for predicted/distillation structures (AFDB/ESMFold), `False` for experimental structures |
| `chain_ids` | `list<string>` | Label chain IDs, length `C` |
| `entity_ids` | `list<int32>` | Entity index per chain, length `C` |
| `sym_ids` | `list<int32>` | Symmetry copy index within entity, length `C` |
| `sequences` | `list<string>` | Full 1-letter residue sequence per chain (`X` for non-standard/unknown), length `C` |
| `atom_coords` | `list<float32>` | Flat `3 * N_atoms` XYZ coordinates in Å, matching `sequences` expanded via `ccd.py` |
| `atom_resolved` | `list<bool>` | Per-atom resolved mask, length `N_atoms` |
| `atom_plddt` | `list<float32>` | Nullable per-atom pLDDT in `[0, 1]` (`None`/absent defaults to `1.0` where `atom_resolved` and `0.0` otherwise), length `N_atoms` |

`MolecularComplex` holds the flat atom arrays (`atom_coords`, `atom_resolved`, `atom_plddt`,
`atom_to_token`), token arrays (`token_res_type`, `token_asym_id`, `token_entity_id`,
`token_sym_id`, `token_residue_index`, `token_atom_start`, `token_atom_count`,
`token_center_atom`, `token_rep_atom`), `chains: list[ChainInfo]`, and `is_distillation: bool`. Helpers
`from_chains_and_atoms`, `complex_to_row`, `rows_to_table`, and `row_to_complex` construct and
round-trip Parquet rows; `atom_names()` reconstructs canonical template atom names on demand from
`token_res_type` and `ccd.py`.

### Runtime (`StructureDataset`, cropping, featurization, collation)

`StructureDataset(path, crop_size=384, contiguous_prob=0.5, max_chain_length=1024, ...)`
subclasses `ShardedProteinDataset`: rank/worker striping, per-epoch shuffling, `InterleavedDataset`
source mixing, and the data-exact resume contract (`set_resume_skip`, `_iter_pass`) are inherited.
At initialization it scans only the lightweight `["sequences", "atom_resolved"]` columns to count
eligible rows per Parquet row group (no separate `index.parquet` required).

At iteration time, a generator seeded from `(seed, epoch, shard, row)` picks one eligible chain
uniformly (length ≤ `max_chain_length` and ≥ `min_resolved_residues`, default `4`, residues with
at least one resolved atom), crops it with `crop_chain`
(contiguous window with probability `contiguous_prob`, otherwise spatial crop around a resolved
center with unresolved tokens filling last), and calls `featurize_complex` with the full chain as
the LM row (`lm_positions = residue_index + 1`) and fresh per-token random rotations of the
centered reference conformers.

Rows yield `{"id": "<entry>_<chain>", "example": FoldExample(features, targets)}`.
`collate_rows(rows, crop_size=...)` pads tokens to `crop_size` and atoms to
`atoms_per_token_budget × crop_size` (default `14` for protein heavy atoms, rounded up to 32),
stacks LM rows with offset `lm_rows`, and rejects over-budget examples rather than truncating.
`FoldTargets` carries `coords`, `resolved`, `plddt`, 1D `is_distillation` `(B,)`, and
`frame_atom_idx` (N/CA/C indices for frame-based losses).

## Losses and training

**One training step** runs inside `OplmForFolding.forward(features, targets=...)` so DDP
synchronizes through a single forward pass. In train mode, inner residue tokens on the LM rows are
masked with probability `0.1` (mask id `32`; never BOS, EOS, or padding), `FoldTask` draws a
rank-identical clamped Poisson loop count (mean 3, clamped to 1–6; eval uses `inference_num_loops`)
from a step-indexed CPU generator (restored on resume via `sync_aux_schedule`), the trunk runs with
gradient through the last 2 loops and per-loop LM-pair dropout, and the distogram logits come from
the symmetrized final pair. Next, `diffusion_samples` copies of the reference are centered,
randomly rotated and translated (replacing unresolved/masked-out atoms with the sample's augmented
centroid so no crystallographic origin leaks into the denoiser), noised at
`σ = 16 · exp(N(−1.2, 1.5))`, and denoised in microbatches of `diffusion_microbatch` samples
(default `4`; each chunk checkpointed when `diffusion_microbatch < diffusion_samples`, sharing the
precomputed 12-layer DiT `pair_biases` across microbatches). A no-grad
`confidence_rollout_steps`-step sampler rollout feeds the confidence head on detached trunk
outputs. Planar $C_2$ side-chain atom ambiguities (`ARG`, `ASP`, `GLU`, `PHE`, `TYR`) are resolved
on the detached target before diffusion MSE, smooth lDDT, and pLDDT supervision. For distillation
examples (`is_distillation=True`), coordinate and distance losses mask out atoms below
`fold.min_distillation_plddt` (`0.7`), while `resolved` supervision is averaged only over
experimental examples (`~is_distillation`). Setting `fold.freeze_trunk=true` freezes every
non-confidence submodule in `.eval()` mode, runs the trunk under `torch.no_grad()`, skips the noisy
diffusion training loop, and optimizes only `confidence_head`. `FoldTrainOutput` returns the
weighted loss, detached per-term metrics, valid token count, and example count.

**Losses** (`losses.py`; all fp32 with outer autocast disabled, one value per sample, finite on
empty masks):

| Term | Definition | Default weight |
| --- | --- | --- |
| Diffusion MSE | Reference aligned onto detached prediction, `Σ w ‖Δ‖² / (3 Σ w)` over resolved atoms × EDM weight `(σ² + σ_d²) / (σ σ_d)²` (`σ_d = 16`) | `fold.loss_diffusion_mse` (`4.0`) |
| Smooth lDDT | Pairs < 15 Å in reference (discovered in `no_grad` row tiles into a sparse 1-D neighbor list), both atoms resolved, `i ≠ j`; `1 − mean ¼ Σ_t sigmoid(t − \|Δd\|)` for `t ∈ {0.5, 1, 2, 4}` Å | `fold.loss_smooth_lddt` (`1.0`) |
| Distogram | Representative-atom (CB, CA for glycine) distances in 64 bins over 2–22 Å (`distogram_{min,max}_dist`), masked mean cross-entropy | `fold.loss_distogram` (`0.03`) |
| Confidence | Compacted pLDDT (50 bins, token-contracted readout) + PDE (64 bins, 0–32 Å) + resolved (class 0 = resolved) + `fold.loss_pae` × PAE (token CA in N–CA–C frame, 64 bins, 0–32 Å) | `fold.loss_confidence` (`1e-4`) |

Loss parity, rigid-transform recovery, mask, and degeneracy tests run against frozen Boltz-2
(`boltz==2.2.1`) oracles under [`tests/fold/oracles/`](../tests/fold/oracles/README.md).

**Unified training & EMA.** A fold run is a standard `OplmConfig` YAML with a `fold:` block
([`config.md`, *Fold fields (`fold.*`)*](config.md#fold-fields-fold)); every `data.train` entry is
a `STRUCTURE_SCHEMA` Parquet shard directory. `Trainer(cfg)` automatically selects `FoldTask`
whenever `cfg.fold` is set, so fold training uses the same CLI, module entrypoint, and Slurm
launcher as MLM training:

```bash
oplm train --config configs/fold/proof-w256.yaml
accelerate launch -m oplm.train --config configs/fold/proof-w256.yaml
oplm slurm generate --config configs/fold/proof-w256.yaml --name fold-proof-w256 --out jobs/fold
```

`FoldTask.build_model` constructs `FoldConfig` from `fold.model` (`build_fold_config`), attaches
the frozen LM on the process device (bf16 on CUDA; guarding `lm_max_chain_length + 2 <=
max_position_embeddings` for `OplmModel`), enables non-reentrant activation checkpointing across
every pair stack, outer recurrence iteration (`Recurrence.run`), pair embedders
(`LanguageModelShim`, `InputsEmbedder`, `DiffusionConditioning`, `ConfidenceInputEmbedder`), and
diffusion/atom stacks (`DiffusionTransformer`, `AtomEncoder`, `AtomDecoder`), and loads a matching
`hf/` or `hf_ema/` head when `train.init_from` is set (permitting
cross-stage overrides of dropout, chunk size, recurrence loop bounds, noise schedule, and sampling
hyperparameters while still rejecting architecture shape mismatches). `load_config` automatically
decouples un-overridden `configs/train/base.yaml` Muon defaults to plain AdamW (`optimizer: adamw`,
`adamw_lr_mult: 1.0`, `weight_decay_to_init: 0.0`, `embedding_weight_decay: 0.0`), and
`validate_fold_compat` rejects Muon or token-mode (`train.batch_tokens`) on fold runs.
`train.ema_decay` maintains an EMA of trainable head weights saved as `ema.pt`, exported as
`hf_ema/` without duplicating the frozen LM (`training.md`, *Fault tolerance*), and evaluated
in-loop once `n_averaged > 0` (`evaluation.md`, *Scheduling during training*). `flops_per_token`
is `None` because fold compute varies with crop, loop count, and sample count.

**Pair-width choice.** The milestone-2 pipeline proof compared pair widths 128 and 256 at matched
steps and compute on CAMEO and CASP14 (pinned evidence at
[`docs/fold/m2/README.md`](https://github.com/brineylab/oplm/blob/70b0daf/docs/fold/m2/README.md)):
at step 20,000, width 256 beat width 128 by `+0.016` pooled TM-score (`95% CI [0.013, 0.020]`),
selecting **width 256** (`configs/fold/proof-w256.yaml`).

## Held-out monomer evaluation

**Metrics** (`oplm.fold.eval.metrics`). Predicted and reference atoms correspond by index because
both come from the same entity sequence and packaged conformer templates; unresolved reference
atoms are never scored.

- **TM-score**: resolved CA atoms normalized by resolved CA count, `d0 = 1.24·(L−15)^⅓ − 1.8`
  (`0.5` for `L ≤ 21`), fragment-seeded iterative superposition matching TM-align to machine
  precision on identity alignments.
- **lDDT**: global lDDT over reference pairs < 15 Å at thresholds `0.5 / 1 / 2 / 4` Å (excluding
  intra-residue pairs for all-atom lDDT, after resolving planar $C_2$ symmetric side-chain swaps
  for `ARG`, `ASP`, `GLU`, `PHE`, and `TYR`).
- **pLDDT / pTM**: mean residue pLDDT (`0–1`) and best-sample pTM.

**Targets** (`oplm.fold.eval.targets`). `load_targets(path, *, target_set=None, max_length=None,
limit=None)` streams monomer chains directly from a `STRUCTURE_SCHEMA` Parquet file or shard
directory. Chains longer than `max_length` (model `lm_max_chain_length`, default `1024`) or with
fewer than 3 resolved CA atoms are skipped and reported in `TargetCoverage`.

**In-training evaluation.** Add a `data.eval` entry with `type: fold_monomer` pointing `path` at a
`STRUCTURE_SCHEMA` Parquet shard directory (see `configs/fold/proof-w256.yaml`). It shards targets
across ranks, gathers metrics, and logs `eval/<name>/{tm_score, lddt_ca, lddt, plddt, ptm,
targets, failed}`. Options: `max_targets`, `max_length`, `num_loops`, `num_steps`, `num_samples`
(`1`), and `seed` (`0`).

**Offline evaluation and comparison.** Pass one or more repeatable `--data [name=]path` Parquet
shard directories:

```bash
oplm fold eval --model <run>/checkpoint-50000 --weights ema \
    --data cameo=/path/to/cameo --data casp14=/path/to/casp14 --out <dir>
oplm fold compare <run-a-eval-dir> <run-b-eval-dir>
```

`oplm fold eval` writes `targets.csv` (per-target status, error, wall time, and metrics) and
`summary.json` (coverage, failures, aggregates, sampling settings, versions). `oplm fold compare`
reports paired `B − A` differences over shared scored targets with a bootstrap 95% CI.

## Inference memory and maximum length

**Recipe.** [`docs/fold/inference_length_sweep.py`](fold/inference_length_sweep.py) measures peak
allocated GPU memory per prediction phase against token length, for pair widths 128 and 256 and
1 and 5 diffusion samples. It doubles up to 8192 tokens until a configuration runs out of memory.
The head is randomly initialized and the frozen-LM states are random (memory does not depend on
the weights; the LM is excluded); otherwise the run is `oplm.fold.predict.fold`'s path. Loops and
steps are cut to 2, which the script checks leaves the peak unchanged.

**Commands.**

```bash
# on the cluster login node, with the commit pushed:
OPLM_REF=<commit> sbatch docs/fold/inference-length-sweep.sbatch
```

Results land in `/mnt/home/briney/fold-lensweep/<jobid>/` (`sweep.json`, `versions.txt`).

**What to check.** Report peaks in *pair units*, one bf16 pair tensor (`L² × pair_width × 2`
bytes, `L` padded to 128), recorded per case as `pair_unit_gib`. From 1536 tokens up the peak is a
constant number of units, so the maximum length on a device of `M` GiB is about
`sqrt(M · 2³⁰ / (units · pair_width · 2))`. Compare phases by `start_gib` (pair state held when the
phase begins) and `peak_gib` (its transient high-water mark).

**Current** (measured at `65bbf5a`, flyloft job `d2d16f24` on `coreweave-barcelona`; one NVIDIA B200
with 178.4 GiB, PyTorch 2.11.0+cu130, cuEquivariance 0.14.0, `expandable_segments:True`;
[`fold/inference-memory/65bbf5a.json`](fold/inference-memory/65bbf5a.json)):

| Width | Samples | Largest that ran | First OOM | OOM phase | Peak (units) |
| --- | --- | --- | --- | --- | --- |
| 256 | 1 | 5632 (167.8 GiB) | 6144 | `lm_encoder` / `parcae.run` | 11 |
| 256 | 5 | 5632 (167.8 GiB) | 6144 | `lm_encoder` / `parcae.run` | 11 |

At width 256, 5632 tokens (`pair_unit_gib = 15.125 GiB`), peak allocated memory is identical for 1
and 5 samples (`167.84 GiB`, reserved `169.27 GiB`, `< 0.9%` fragmentation overhead): `parcae.run`
enters with 2 held units (`inj_pair` and `z0`) and peaks at 11 units (9 units transient for fused
trimul + residual), `parcae.readout` and `confidence_head.forward` each enter with 1 held unit and
peak at 10 units (`152.7–152.8 GiB`), and `structure_head.prepare` / `sample` peak at 3.8 / 1.8
units (`58.8` / `28.3 GiB`). Compared to the pre-Phase-3 reference at `788fece`
([`fold/inference-memory/788fece.json`](fold/inference-memory/788fece.json): width 256 capped at
4096 tokens / 19 units for `S=1` and 3072 tokens / 23 units for `S=5`), peak memory at 4096 tokens
drops from 149 GiB to 89.2 GiB (`S=1`) and maximum 5-sample complex length increases from 3072 to
5632 tokens (+83%).

**Single-GPU checkpointed training** (same B200 job `d2d16f24`, width 256, `batch_size=1`,
`diffusion_samples=8`, `diffusion_microbatch=4`, `loops=3`, `grad_loops=2`,
`atoms_per_token_budget=14`, full forward + backward + AdamW step;
[`fold/inference-memory/65bbf5a-training.json`](fold/inference-memory/65bbf5a-training.json)):

| Crop | Peak allocated (GiB) | Peak reserved (GiB) | Step time (s) |
| --- | --- | --- | --- |
| 384 | 8.1 | 9.0 | 1.24 |
| 768 | 24.1 | 26.5 | 4.36 |
| 1024 | 40.7 | 43.7 | 7.83 |
| 1280 | 62.0 | 67.0 | 12.19 |
| 1536 | 88.0 | 93.9 | 17.59 |
| 1792 | 118.8 | 128.9 | 24.17 |
| 2048 | 154.3 | 164.8 | 30.84 |

These numbers reflect the Phase 3 single-GPU inference and long-crop training memory pass:
per-layer LM gather + commuted `layer_weights` mix + row-chunked bf16 `LanguageModelShim`,
on-demand row-sliced `relpos_fn` (no held `emb.relpos`), early `lm_z`/`z_init`/`z` release,
precomputed 12-layer bf16 DiT `pair_biases` broadcast inside `pair_biased_attention`, bf16
`ConfidenceHead` base with row-chunked distance/readout projections, token-level contracted
`plddt_weight`/`resolved_weight` readouts, `return_pair_logits=False` in `fold()` and
`inference_length_sweep.py`, plus tiled sparse `< 15 Å` `smooth_lddt`, compacted `plddt_loss`,
nested loop + module activation checkpointing, and protein defaults (`atoms_per_token_budget = 14`,
`diffusion_microbatch = 4`).

**How to change it.** Everything here changes how prediction runs, not its results:
`tests/fold/test_modeling.py::test_inference_chunk_size_matches_unchunked` checks chunked
inference (`inference_chunk_size=3`) directly against unchunked inference (`None`). The knobs:

- `inference_chunk_size` (`FoldConfig`, default 128 rows): per-position pair work (`LanguageModelShim`,
  `InputsEmbedder`, pair transitions, diffusion pair conditioning and `pair_biases` projection,
  confidence input embedder, distance-bin addition, row pooling, and PAE/PDE readouts) runs this
  many rows at a time when gradients are off (`oplm.fold.trunk.map_rows`). `None` runs whole
  tensors.
- `return_pair_logits` (`OplmForFolding.forward` / `ConfidenceHead.forward`, default `True`, set
  to `False` by `fold()` and `inference_length_sweep.py`): omits `distogram_logits`, final `pair`,
  `pae_logits`, and `pde_logits` after computing scalar/2D summary metrics so confidence memory
  stays independent of `num_samples`.
- `oplm fold predict` / `eval` default `PYTORCH_CUDA_ALLOC_CONF` to `expandable_segments:True`
  unless it is set (`oplm.fold.predict.prefer_expandable_segments`).
- [`docs/fold/training_memory_sweep.py`](fold/training_memory_sweep.py) sweeps single-GPU
  checkpointed training peak memory (forward + backward + AdamW step) across crop lengths
  (`384`–`2048`).

Open work is on the board: the fused trimul's transient (#101) and multi-GPU inference, Fold-CP
(#105). Rerun the sweep after each change and replace the table above.

**Why and what was ruled out.** The baseline (job 35762, `28c97ac`;
[`fold/inference-memory/28c97ac-baseline.json`](fold/inference-memory/28c97ac-baseline.json))
peaked at 35 units with one sample and 131 with five; the largest inputs were 4096 / 2048 tokens
(width 128 / 256, one sample) and 2048 / 1536 with five. The held pair state was never the
problem; transients were:

- The SwiGLU pair transition (18 of a pair block's 19 units: fp32 LayerNorm output 4, `gate_up`
  9, `silu·mul` 8) in every pair stack. Row chunking leaves the fused trimul's 6.
- The confidence head scored all samples at once (+24 units per sample); it now scores one at a
  time from a shared coordinate-independent embedding.
- The confidence pair stack ran on an fp32 pair, so the fused trimul ran in fp32 at twice the
  memory. It now gets bf16, as the main trunk does. Scored on identical inputs (five ESMFold2
  fixture cases, released weights, five samples), pLDDT moves by at most 0.0006, PAE by
  0.004–0.009 Å on average (0.09 Å at most) and pTM by at most 0.0004, with no consistent sign:
  under 1/30 of an output bin (0.02 pLDDT, 0.5 Å PAE).
- The atom sliding-window `BlockMask` came from `create_block_mask`, which evaluates the mask on
  a dense `N × N` grid (14 GiB per sample at 43k atoms); it is now built from per-block key bands.
- Smaller held tensors: the LM pair (encoded once per prediction now), the fp32 normalized
  injection, `z0` and the fp32 diffusion conditioning pair, all dropped after their stage.
- Fragmentation: reserved memory ran 15–25 % above allocated without expandable segments.

Not done: a staged, row-chunked trimul (would remove most of its 6 units but give up the fused
kernel's speed, #101) and multi-GPU Fold-CP (#105).
