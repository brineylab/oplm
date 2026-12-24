# `oplm.fold` v1 Milestone 1 — All-Atom Schema & Modular Experiment Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `oplm.fold`'s protein-only data schema, startup shard-scan junk, and ESMFold2-parity lock-in with the single pre-tokenized all-atom `STRUCTURE_SCHEMA` v2, a zero-scan streaming loader, and a modular, YAML-configurable folding architecture supporting asymmetric TriMul, Pairformer/Triangle Attention, Early Diffusion Recycling, head-wise Muon, Stage-1 confidence skip, optional no-LM baselines, and additive `init_from`.

**Architecture:** Refactor `src/oplm/fold/` in place (Approach A) following `src/oplm/model/`'s flat `PretrainedConfig` + factory pattern while preserving all Phase 3 single-GPU memory optimizations (`map_rows`, on-demand `relpos`, precomputed DiT `pair_biases`, contracted confidence readouts, nested loop+block checkpointing, sparse-tiled `smooth_lddt`). Milestones 2 (multi-chain/interface cropping, full-complex homomer chain-permutation alignment, all-atom losses) and 3 (all-atom inference, `fold_complex`, `SITE`/`CONTACT`, `F.grouped_mm` Geometric MoE) build directly on M1's schema and factories in separate subsequent plans.

**Tech Stack:** Python 3.11+, PyTorch 2.10–2.11 (`FlexAttention`, `torch.optim.Muon`), `transformers` 4.45–5.3, PyArrow, NumPy, OmegaConf, `cuequivariance-torch>=0.12.0` (CUDA optional), `pytest`, `ruff`, `ty==0.0.40`.

**Spec:** `docs/superpowers/specs/2026-12-23-fold-v1-all-atom-modular-design.md`

## Global Constraints

- Python `>=3.11`, `from __future__ import annotations` in every file, modern typing (`X | Y`), Google-style docstrings on public APIs, line length 100, `pathlib.Path` (never `os.path`), no logic in `__init__.py`.
- Toolchain pins: `torch>=2.10.0,<2.12`, `transformers>=4.45,<5.4`, `cuequivariance-torch>=0.12.0`.
- Training stays 100% free of `rdkit` and raw CCD parsing; zero AGPL code or dependencies (clean-room MIT/Apache-2.0 only).
- Run tests via `.venv/bin/python -m pytest` (not bare `pytest`); `ruff check src/`, `ruff format --check src/`, `ty check src/`, `tests/test_docs.py`, and existing MLM tests must all pass cleanly.
- Preserve Phase 3 single-GPU B200 memory discipline: block-local pair features, row-chunked inference via `map_rows`, zero held pair units for `token_bonds`, `StructureHead` + losses under `fp32_autocast_off`.
- Never stage unrelated untracked root scripts; commit only task-scoped files.

## Review Focus

1. **DDP deadlock / unused-parameter error under EDR when all draws on one rank fall below `edr_sigma_threshold`:** With `diffusion_samples=8`, ~15% of steps have every draw `< 16 Å`; `StructureHead.denoise` must still pass `initial + edr_proj(edr_norm(previous))` (with `previous = zeros`) on the final gradient pass so `edr_proj` and `edr_norm` always enter autograd on every rank without changing low-$\sigma$ numerics (`edr_norm` is bias-free, so `edr_norm(0) == 0`). Pinned in Task 7 (`test_edr_low_sigma_still_connects_params_and_matches_single_pass`).
2. **MLM μP default leakage into fold runs when `train.optimizer=muon`:** `src/oplm/configs/train/base.yaml` sets `lr=0.0063`, `adam_eps=1e-15`, `muon_adjust_lr_fn=original`, `adamw_lr_mult=0.333`, `weight_decay_to_init=0.1`, `embedding_weight_decay=0.01`, `mup_depth_lr_exponent=0.5`. Auto-layered `src/oplm/configs/fold/base.yaml` must reset all of these for fold runs (including `train.optimizer=muon`) without overriding explicit user flags. Pinned in Task 3 (`test_fold_base_yaml_clears_mup_defaults_and_allows_muon`).
3. **Zero-protein complexes (e.g., RNA–ligand) and `fold.lm: null` runs:** Passing a complex with zero protein chains (`lm_input_ids.shape[0] == 0`) or running with `use_lm=False` (`fold.lm: null`) must never index empty LM tensors or raise "no language model attached"; non-protein tokens must strictly receive zero LM features. Pinned in Task 6 (`test_lm_shim_handles_zero_protein_chains_and_masks_non_protein`) and Task 7 (`test_no_lm_forward_train_and_eval`).
4. **Coarse atom bucketing and non-128 `crop_size` edge cases:** `crop_size=64` or `200`, batches with fewer real atoms than `atom_bucket_multiple`, and `atom_bucket_multiple=None` must pad tokens/atoms to valid multiples without truncating real atoms or failing config validation. Pinned in Task 2 (`test_collate_coarse_atom_bucketing_and_token_pad_multiple`) and Task 3 (`test_fold_run_config_allows_non_128_crop_size`).
5. **Additive `load_initial_head` rejecting real architecture mismatches while forgiving newly enabled Stage-2 features:** Enabling `edr_enabled=True` or `confidence_enabled=True` from a Stage-1 checkpoint must succeed with only those prefixes missing, whereas changing `trimul_hidden_width`, `trunk_block_type`, or dropping an arbitrary core key must still raise `ValueError`. Pinned in Task 8 (`test_load_initial_head_additive_stage2_and_strict_mismatch`).

---

## File Map (Milestone 1)

**Create:**
- `src/oplm/fold/data/vocab.py` — 33-class AF3/Boltz token vocab, `MolType`, `encode_atom_name`, `SYMMETRIC_SWAP_PAIRS`
- `src/oplm/fold/ffn.py` — `make_fold_norm`, `make_fold_ffn` (`swiglu`/`geglu`/`relu2`), `Transition`, `RowSharedDropout`, `LineDropout`, `make_pair_dropout`
- `src/oplm/fold/triattn.py` — `TriangleAttention` (starting/ending node; cuEq + dense fallback, row-chunked inference)
- `src/oplm/configs/fold/__init__.py` & `src/oplm/configs/fold/base.yaml` — packaged fold defaults layer

**Modify:**
- `src/oplm/fold/data/ccd.py` — slim to `ResidueTemplate` / `ReferenceConformers`, re-exporting vocab symbols from `vocab.py`
- `src/oplm/fold/data/complex.py` — 32-column `STRUCTURE_SCHEMA` v2, all-atom `MolecularComplex`, Arrow-sliced `row_to_complex` / `complex_to_row` / `rows_to_table`, bond/symmetry-preserving `select_tokens`
- `src/oplm/fold/data/dataset.py` — delete startup column scan; footer-only `StructureDataset.__init__`; Arrow-sliced `_read_unit`
- `src/oplm/fold/data/featurize.py` — vectorized `featurize_complex` from pre-tokenized `MolecularComplex`; add `mol_type`, sparse `token_bonds_*`, `atom_bonds_*`, `frame_valid`
- `src/oplm/fold/data/collate.py` — coarse atom bucketing, CUDA token pad multiple, sparse bond & `mol_type` collation
- `src/oplm/fold/eval/{targets,monomer}.py` — read `STRUCTURE_SCHEMA` v2 without eager full-set Python dicts or atom-name string re-validation
- `src/oplm/fold/configuration_fold.py` — flat modular `FoldConfig` with all M1 knobs and decoupled widths/heads
- `src/oplm/config.py` — auto-layer `src/oplm/configs/fold/base.yaml`, lift Muon and `crop_size % 128` bans, allow `fold.lm: None`, validate `fold.model` keys against `FoldConfig`
- `src/oplm/fold/trimul.py` — decoupled `trimul_hidden_width`, split `proj_in_signal` / `proj_in_gate`, asymmetric cuEq dispatch
- `src/oplm/fold/trunk.py` — `PairOnlyBlock`, `PairformerBlock`, `make_pair_block`, `PairStack`, `ContractiveRecurrence`, `ResidualRecurrence`, `NoRecurrence`, `make_recurrence`
- `src/oplm/fold/lm_shim.py` — `lm_mix_type` (`static_softmax`/`input_gated`/`last_layer`), zero-protein short-circuit, `mol_type == PROTEIN` masking
- `src/oplm/fold/atoms.py` — decoupled input/diffusion atom widths & heads, `atom_attn_dtype`, `atom_ffn_hidden_size`, row-chunked sparse `token_bonds`
- `src/oplm/fold/diffusion.py` — EDR (`edr_norm`, zero-init `edr_proj`), `s_trunk` conditioning, decoupled diffusion RoPE, `make_fold_ffn`
- `src/oplm/fold/confidence.py` — `confidence_single_residual`, `confidence_block_type`, `max_atoms_per_token=24`
- `src/oplm/fold/modeling_fold.py` — `use_lm=False`, Pairformer `(z, s)` trunk flow, EDR sample sorting, Stage-1 confidence rollout skip
- `src/oplm/training/optim.py` — fold-aware head-wise Muon + AdamW partitioning (`parent.heads`, AdaLN/sigmoid gates/heads on AdamW)
- `src/oplm/fold/training.py` — `fold.lm: None`, rank-synced EDR draws, additive `load_initial_head`
- `tests/fixtures/fold/structures.parquet`, `tests/fold/conftest.py`, `tests/fold/helpers.py`, `configs/fold/proof-w256.yaml`, `docs/FOLD.md`, `docs/config.md`

---

### Task 1: All-Atom Vocabulary (`vocab.py`), `STRUCTURE_SCHEMA` v2 (`complex.py`) & Fixture Migration

**Files:**
- Create: `src/oplm/fold/data/vocab.py`
- Modify: `src/oplm/fold/data/ccd.py`
- Modify: `src/oplm/fold/data/complex.py`
- Modify: `tests/fixtures/fold/structures.parquet`
- Modify: `tests/fold/data/test_complex.py`, `tests/fold/data/test_ccd.py`, `tests/fold/conftest.py`

**Interfaces:**
- Produces (`src/oplm/fold/data/vocab.py`):
  - `MolType(IntEnum)`: `PROTEIN = 0`, `DNA = 1`, `RNA = 2`, `LIGAND = 3`
  - `NUM_RES_TYPES = 33`, `UNK_RES_TYPE = 22`, `UNK_RNA_RES_TYPE = 27`, `UNK_DNA_RES_TYPE = 32`
  - `PROTEIN_RES_TYPES: dict[str, int]` (`2..21`, `UNK=22`), `RNA_RES_TYPES: dict[str, int]` (`A=23, G=24, C=25, U=26, UNK_RNA=27`), `DNA_RES_TYPES: dict[str, int]` (`DA=28, DG=29, DC=30, DT=31, UNK_DNA=32`), `PROTEIN_1TO3`, `PROTEIN_3TO1`, `RES_TYPE_TO_CODE`, `SYMMETRIC_SWAP_PAIRS`, `encode_atom_name(name: str) -> tuple[int, int, int, int]`
- Produces (`src/oplm/fold/data/complex.py`):
  - `STRUCTURE_SCHEMA: pa.Schema` (all 32 columns in Spec §5.2)
  - `ChainInfo(chain_id: str, mol_type: int, protein_sequence: str)`
  - `MolecularComplex` holding flat pre-tokenized NumPy arrays (`token_res_type`, `token_mol_type`, `token_asym_id`, `token_entity_id`, `token_sym_id`, `token_residue_index`, `token_center_atom`, `token_rep_atom`, `token_atom_start`, `token_atom_count`, `token_frame_atoms (L, 3)`, `token_frame_valid (L,)`, `token_lm_pos (L,)`, `atom_coords (A, 3)`, `atom_resolved (A,)`, `atom_plddt (A,)`, `atom_element (A,)`, `atom_charge (A,)`, `atom_name_chars (A, 4)`, `atom_ref_pos (A, 3)`, `atom_ref_space_uid (A,)`, `token_bonds_src/dst`, `atom_bonds_src/dst`, optional `sym_atom_groups`/`sym_group_offsets`, `chains: list[ChainInfo]`)
  - `complex_to_row(c: MolecularComplex) -> dict[str, object]`
  - `rows_to_table(rows: Sequence[Mapping[str, object]]) -> pa.Table`
  - `row_to_complex(row: Mapping[str, Any]) -> MolecularComplex` (zero sequence-to-atom derivation)
  - `table_row_to_complex(table: pa.Table, index: int) -> MolecularComplex` (direct Arrow slice → NumPy arrays without full `to_pylist()`)
  - `protein_complex_from_sequences(...) -> MolecularComplex` (small helper strictly for tests / migrating legacy fixtures)

- [ ] **Step 1: Write failing tests for `vocab.py` and `STRUCTURE_SCHEMA` v2 round-trip (protein + RNA + ligand + covalent bonds + modified residue)**

```python
# tests/fold/data/test_complex.py
def test_structure_schema_v2_round_trips_all_atom_complex_with_bonds_and_select_tokens():
    # Build a MolecularComplex with 1 protein chain (2 std residues + 1 atom-tokenized SEP sharing
    # ref_space_uid, token_mol_type=MolType.PROTEIN, token_lm_pos=3), 1 RNA token (MolType.RNA,
    # token_lm_pos=-1), and 1 2-atom ligand (MolType.LIGAND, token_lm_pos=-1, 1 internal token_bond,
    # 1 covalent polymer-ligand token_bond + atom_bond).
    table = rows_to_table([complex_to_row(c)])
    assert table.schema.equals(STRUCTURE_SCHEMA)
    rebuilt = table_row_to_complex(table, 0)
    assert np.array_equal(rebuilt.token_mol_type, c.token_mol_type)
    assert np.array_equal(rebuilt.token_lm_pos, c.token_lm_pos)
    assert np.array_equal(rebuilt.atom_ref_space_uid, c.atom_ref_space_uid)
    assert np.array_equal(rebuilt.token_bonds_src, c.token_bonds_src)
    assert np.array_equal(rebuilt.atom_bonds_dst, c.atom_bonds_dst)
    # select_tokens keeps only bonds whose both endpoints survive and remaps indices densely
    sub = rebuilt.select_tokens(np.array([0, 3, 4]))
    assert sub.token_bonds_src.tolist() == [1] and sub.token_bonds_dst.tolist() == [2]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/fold/data/test_complex.py -q`
Expected: FAIL (`ImportError` for `MolType` / `table_row_to_complex` or schema mismatch).

- [ ] **Step 3: Create `src/oplm/fold/data/vocab.py` and update `src/oplm/fold/data/ccd.py`**

Move 33-class vocabulary constants, `encode_atom_name`, and `SYMMETRIC_SWAP_PAIRS` into `vocab.py`, adding `MolType`, `RNA_RES_TYPES`, `DNA_RES_TYPES`, `UNK_RNA_RES_TYPE`, `UNK_DNA_RES_TYPE`. Re-export existing protein vocab symbols from `ccd.py` so callers don't break.

- [ ] **Step 4: Rewrite `src/oplm/fold/data/complex.py` to `STRUCTURE_SCHEMA` v2 and migrate `tests/fixtures/fold/structures.parquet`**

Implement all 32 Arrow columns of `STRUCTURE_SCHEMA` (Spec §5.2), `MolecularComplex` (with `select_tokens` remapping `token_frame_atoms`, `token_bonds_*`, `atom_bonds_*`, and compacting optional `sym_atom_groups`/`sym_group_offsets`), `complex_to_row`, `rows_to_table`, `row_to_complex`, and `table_row_to_complex`. Migrate the 6 real PDB entries in `tests/fixtures/fold/structures.parquet` in place from the legacy 9-column format to `STRUCTURE_SCHEMA` v2 (using `ReferenceConformers.load()` once in a one-off migration command), and update `tests/fold/conftest.py` and `tests/fold/data/test_complex.py`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/fold/data/test_ccd.py tests/fold/data/test_complex.py -q`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/oplm/fold/data/vocab.py src/oplm/fold/data/ccd.py src/oplm/fold/data/complex.py tests/fixtures/fold/structures.parquet tests/fold/conftest.py tests/fold/data/test_ccd.py tests/fold/data/test_complex.py
git commit -m "feat(fold): adopt pre-tokenized all-atom STRUCTURE_SCHEMA v2"
```

---

### Task 2: Zero-Scan `StructureDataset`, Vectorized `featurize_complex`, Coarse Atom Bucketing & Streaming Eval Targets

**Files:**
- Modify: `src/oplm/fold/data/dataset.py`
- Modify: `src/oplm/fold/data/featurize.py`
- Modify: `src/oplm/fold/data/collate.py`
- Modify: `src/oplm/fold/data/crop.py` (adapt to new `ChainInfo.protein_sequence` / `MolecularComplex`)
- Modify: `src/oplm/fold/eval/targets.py`, `src/oplm/fold/eval/monomer.py`
- Modify: `tests/fold/data/test_dataset.py`, `tests/fold/data/test_featurize.py`, `tests/fold/data/test_collate.py`, `tests/fold/eval/test_targets.py`, `tests/fold/eval/test_monomer.py`

**Interfaces:**
- Consumes (Task 1): `STRUCTURE_SCHEMA`, `MolecularComplex`, `table_row_to_complex`, `MolType`
- Produces:
  - `StructureDataset(path, *, crop_size=384, contiguous_prob=0.5, max_chain_length=1024, seed=0, shuffle_shards=True, shuffle_rows=True, drop_remainder=False, atom_pad_multiple=32)` — `__init__` reads Parquet footers only (zero `read_row_group` calls in `__init__`).
  - `FoldFeatures` gains: `mol_type: Tensor (B, L) long`, `token_bonds_src: Tensor (B, E_tok) long`, `token_bonds_dst: Tensor (B, E_tok) long`, `token_bonds_mask: Tensor (B, E_tok) bool`.
  - `FoldTargets` gains: `frame_valid: Tensor (B, L) bool`, `atom_bonds_src: Tensor (B, E_atom) long`, `atom_bonds_dst: Tensor (B, E_atom) long`, `atom_bonds_mask: Tensor (B, E_atom) bool`.
  - `featurize_complex(complex: MolecularComplex, *, pad_tokens_to: int | None = None, atom_pad_multiple: int = 32, max_chain_length: int | None = None, generator: torch.Generator | None = None) -> FoldExample` — slices pre-tokenized arrays directly (no Python atom-by-atom loop, no `encode_atom_name`, no `ReferenceConformers`); handles `protein_sequences` with zero protein chains (`lm_input_ids` shape `(0, 0)`) and slices a centered `max_chain_length` window when a protein chain exceeds `max_chain_length`.
  - `collate_examples(examples, *, crop_size: int, atoms_per_token_budget: int = 24, atom_pad_multiple: int = 32, atom_bucket_multiple: int | None = 512, pad_tokens_to_multiple: int = 1) -> FoldBatch` — pads tokens to `ceil(crop_size / pad_tokens_to_multiple) * pad_tokens_to_multiple`, pads atoms to coarse bucket `min(ceil(max_atoms / atom_bucket_multiple) * atom_bucket_multiple, budget)` rounded to `atom_pad_multiple` (or fixed `budget` when `atom_bucket_multiple is None`).

- [ ] **Step 1: Write failing tests for footer-only `StructureDataset.__init__`, vectorized `featurize_complex`, and coarse atom bucketing**

```python
# tests/fold/data/test_dataset.py
def test_structure_dataset_init_reads_footers_only(fixture_dataset, monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("StructureDataset.__init__ must not read row groups")
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", _boom)
    ds = StructureDataset(fixture_dataset, crop_size=128)
    assert len(ds) == 6

# tests/fold/data/test_collate.py
def test_collate_coarse_atom_bucketing_and_token_pad_multiple(parsed):
    ex = featurize_complex(parsed("1crn"))  # 46 tokens, 327 atoms
    batch = collate_examples(
        [ex], crop_size=64, atoms_per_token_budget=24, atom_bucket_multiple=512, pad_tokens_to_multiple=128
    )
    assert batch.features.num_tokens == 128  # padded up from 64 to multiple of 128
    assert batch.features.num_atoms == 512   # coarse bucket, not 24*128=3072
    fixed = collate_examples(
        [ex], crop_size=64, atoms_per_token_budget=24, atom_bucket_multiple=None, pad_tokens_to_multiple=1
    )
    assert fixed.features.num_tokens == 64
    assert fixed.features.num_atoms == 1536  # 24 * 64
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/fold/data/test_dataset.py tests/fold/data/test_collate.py tests/fold/data/test_featurize.py -q`
Expected: FAIL (`StructureDataset.__init__` triggers `_boom`; `atom_bucket_multiple` / `mol_type` unexpected).

- [ ] **Step 3: Rewrite `dataset.py`, `featurize.py`, `collate.py`, `crop.py`, and update `eval/{targets,monomer}.py`**

- In `dataset.py`: delete `_eligible_chain_indices` and the `__init__` row-group scan loop completely; inherit `self._units` directly from `ShardedProteinDataset.__init__`. In `_read_unit`, load each row with `table_row_to_complex(rg_table, local_row)`, pick a chain (M2 upgrades this to full multi-chain `crop_complex`), crop, and call `featurize_complex(..., max_chain_length=self._max_chain_length)`.
- In `featurize.py`: build `FoldFeatures` and `FoldTargets` directly from `MolecularComplex`'s flat NumPy arrays (`torch.from_numpy`), rotating `atom_ref_pos` per unique `atom_ref_space_uid` when `generator` is given; only build LM rows for chains with non-empty `protein_sequence`, slicing a centered window of length `max_chain_length` if longer and remapping `token_lm_pos` (`-1` stays `0` with `mol_type != PROTEIN`). Keep protein `featurize(chains)` populating `mol_type = PROTEIN` and empty bond tensors.
- In `collate.py`: implement coarse atom bucketing (`atom_bucket_multiple`), `pad_tokens_to_multiple`, and sparse bond tensor padding (`token_bonds_{src,dst,mask}`, `atom_bonds_{src,dst,mask}`), plus `mol_type` and `frame_valid`.
- In `eval/targets.py` and `eval/monomer.py`: read Parquet shards row-group by row-group via `table_row_to_complex` without converting entire shards via `to_pylist()`, and drop the string `atom_names` equality check in `score_result` (assert `pred_t.shape == target.coords.shape` instead). Also remove any stale empty `src/oplm/fold/evalsets/` or `tests/fold/evalsets/` `__pycache__` directories.

- [ ] **Step 4: Run data & eval tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/fold/data/ tests/fold/eval/ -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/data/ src/oplm/fold/eval/ tests/fold/data/ tests/fold/eval/
git commit -m "refactor(fold): remove startup shard scan and add vectorized v2 loader with atom bucketing"
```

---

### Task 3: Modular `FoldConfig`, Packaged `src/oplm/configs/fold/base.yaml` & Lifting Config Restrictions

**Files:**
- Create: `src/oplm/configs/fold/__init__.py`
- Create: `src/oplm/configs/fold/base.yaml`
- Modify: `src/oplm/fold/configuration_fold.py`
- Modify: `src/oplm/config.py`
- Modify: `tests/fold/test_configuration.py`, `tests/training/test_config.py`, `tests/fold/helpers.py`

**Interfaces:**
- Produces (`src/oplm/fold/configuration_fold.py`):
  - `FoldConfig` adds typed fields (preserving existing defaults where sensible, lifting ESMFold2 couplings):
    - Trunk & pair: `trimul_hidden_width: int | None = None` (property `resolved_trimul_hidden_width`), `trunk_block_type: str = "pair_only"` (`"pair_only" | "pairformer"`), `single_width: int = 384`, `single_heads: int = 16`, `tri_attn_heads: int = 4`, `tri_attn_head_dim: int = 32`, `norm_type: str = "layernorm"` (`"layernorm" | "rmsnorm"`), `dropout_mode: str = "row_shared"` (`"row_shared" | "line" | "none"`), `pair_ffn_type: str = "swiglu"`, `single_ffn_type: str = "swiglu"`, `diffusion_ffn_type: str = "swiglu"` (`"swiglu" | "geglu" | "relu2"` in M1; `"moe"` added in M3).
    - Recurrence: `recurrence_type: str = "contractive"` (`"contractive" | "residual" | "none"`), `recurrence_distribution: str = "poisson"` (`"poisson" | "uniform"`).
    - LM & atoms: `use_lm: bool = True`, `lm_mix_type: str = "static_softmax"` (`"static_softmax" | "input_gated" | "last_layer"`), `inputs_token_width: int | None = None` (property `resolved_inputs_token_width`, defaulting to `token_width // 2`), `input_atom_width: int | None = None` (property `resolved_input_atom_width`, defaulting to `atom_width`), `input_atom_heads: int | None = None` (property `resolved_input_atom_heads`, defaulting to `atom_encoder_heads`), `diffusion_atom_width: int | None = None` (property `resolved_diffusion_atom_width`, defaulting to `atom_width`), `diffusion_atom_heads: int = 4` (no longer forced equal to `atom_encoder_heads`), `atom_ffn_hidden_size: int | None = None`, `atom_attn_dtype: str = "bf16"` (`"bf16" | "fp32"`), `max_atoms_per_token: int = 24`.
    - EDR: `edr_enabled: bool = False`, `edr_sigma_threshold: float = 16.0`, `edr_train_max_passes: int = 10`, `edr_eval_passes: int = 2`.
    - Confidence: `confidence_enabled: bool = True`, `confidence_block_type: str = "pair_only"` (`"pair_only" | "pairformer"`), `confidence_single_residual: bool = True`.
- Produces (`src/oplm/config.py`):
  - `FoldRunConfig`: `lm: str | None = "esmc:esmc_600m"`, `crop_size >= 1` (no `% 128` ban), `atoms_per_token_budget: int = 24`, `atom_bucket_multiple: int | None = 512`, `pad_tokens_to_multiple: int | None = None` (`None` = 128 on CUDA, 1 on CPU).
  - `load_config`: auto-merges `src/oplm/configs/fold/base.yaml` between `train/base.yaml` and user overrides whenever any override defines a non-null `fold:` block; deletes the silent AdamW override loop; validates `fold.model` keys against `FoldConfig.__init__`.
  - `validate_fold_compat`: allows `optimizer in ("adamw", "muon")`; still rejects `batch_tokens is not None`.

- [ ] **Step 1: Write failing config tests for fold base YAML layering, Muon allowance, non-128 `crop_size`, `fold.lm: null`, and decoupled `FoldConfig` widths**

```python
# tests/training/test_config.py
def test_fold_base_yaml_clears_mup_defaults_and_allows_muon():
    cfg = load_config(["fold.crop_size=200", "train.optimizer=muon", "fold.lm=null"])
    assert cfg.fold is not None
    assert cfg.fold.lm is None
    assert cfg.fold.crop_size == 200
    assert cfg.train.optimizer == "muon"
    assert cfg.train.adamw_lr_mult == 1.0
    assert cfg.train.weight_decay_to_init == 0.0
    assert cfg.train.embedding_weight_decay == 0.0
    assert cfg.train.muon_adjust_lr_fn == "match_rms_adamw"
    assert cfg.train.adam_eps == 1e-8
    assert cfg.train.mup_depth_lr_exponent == 0.0
    # Unknown fold.model key rejected early in load_config
    with pytest.raises(ValueError, match="unknown FoldConfig"):
        load_config(["fold.model.not_a_real_field=1"])

# tests/fold/test_configuration.py
def test_fold_config_decouples_atom_widths_heads_and_trimul_hidden():
    cfg = FoldConfig(
        pair_width=512,
        trimul_hidden_width=128,
        input_atom_width=128,
        input_atom_heads=4,
        diffusion_atom_width=512,
        diffusion_atom_heads=8,
        inputs_token_width=256,
        trunk_block_type="pairformer",
        recurrence_type="residual",
        edr_enabled=True,
    )
    assert cfg.resolved_trimul_hidden_width == 128
    assert cfg.resolved_diffusion_atom_width == 512
    assert cfg.max_atoms_per_token == 24
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/training/test_config.py -k fold tests/fold/test_configuration.py -q`
Expected: FAIL (`crop_size` ban, `optimizer='adamw'` ban, unknown `FoldConfig` kwargs).

- [ ] **Step 3: Create `src/oplm/configs/fold/base.yaml` and update `src/oplm/fold/configuration_fold.py` & `src/oplm/config.py`**

- `src/oplm/configs/fold/base.yaml` sets `train:` fold defaults (`optimizer: adamw`, `lr: 1.0e-3`, `adam_eps: 1.0e-8`, `adam_beta2: 0.95`, `adamw_lr_mult: 1.0`, `weight_decay_to_init: 0.0`, `embedding_weight_decay: 0.0`, `muon_adjust_lr_fn: match_rms_adamw`, `mup_depth_lr_exponent: 0.0`, `warmup_steps: 1000`, `ema_decay: 0.999`).
- In `load_config`: check whether any override sets a non-null `fold` section; if so, merge `_load_packaged_yaml("oplm.configs.fold", "base.yaml")` onto `base` *before* applying user overrides (so user overrides always win). Validate `cfg.fold.model` keys via `FoldConfig.__init__` signature check.
- Update `FoldRunConfig` and `FoldConfig` with all new fields and lifted restrictions; update `tests/training/test_config.py` assertions that tested the old `crop_size % 128` ban or `atoms_per_token_budget == 14`.

- [ ] **Step 4: Run config tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/training/test_config.py tests/fold/test_configuration.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/configs/fold/ src/oplm/config.py src/oplm/fold/configuration_fold.py tests/training/test_config.py tests/fold/test_configuration.py tests/fold/helpers.py
git commit -m "feat(fold): add modular FoldConfig, fold/base.yaml layering, and lift legacy restrictions"
```

---

### Task 4: Modular `ffn.py`, Asymmetric `TriangleMultiplication` & `TriangleAttention`

**Files:**
- Create: `src/oplm/fold/ffn.py`
- Create: `src/oplm/fold/triattn.py`
- Modify: `src/oplm/fold/trimul.py`
- Modify: `tests/fold/test_trimul.py`
- Create: `tests/fold/test_ffn.py`, `tests/fold/test_triattn.py`

**Interfaces:**
- Consumes (Task 3): `FoldConfig` (`norm_type`, `pair_ffn_type`, `dropout_mode`, `pair_width`, `resolved_trimul_hidden_width`, `tri_attn_heads`, `tri_attn_head_dim`)
- Produces:
  - `src/oplm/fold/ffn.py`:
    - `make_fold_norm(width: int, *, norm_type: str = "layernorm", eps: float = 1e-5, bias: bool = True) -> nn.Module` (fp32 internals via `OplmLayerNorm`/`OplmRMSNorm` or fp32 wrapper)
    - `make_fold_ffn(width: int, hidden: int, *, ffn_type: str = "swiglu") -> nn.Module` (`swiglu` / `geglu` / `relu2`)
    - `Transition(width, expansion=4, *, ffn_type="swiglu", norm_type="layernorm", eps=1e-5, row_chunk_size=None)` (uses `map_rows`)
    - `RowSharedDropout(p)`, `LineDropout(p, axis: Literal["row", "col"])`, `make_pair_dropout(p: float, mode: str, axis: Literal["row", "col"] = "row") -> nn.Module`
  - `src/oplm/fold/trimul.py`:
    - `TriangleMultiplication(width: int, direction: Direction, *, hidden_width: int | None = None, eps=1e-5, chunk_size=64, backend="auto")` with separate `proj_in_signal (width -> 2*hidden_width)` and `proj_in_gate (width -> 2*hidden_width)` (tagged `_is_sigmoid_gate = True` on `proj_in_gate` and `proj_gate` for Task 8 Muon partitioning!), `norm_mix (hidden_width)`, `proj_emit (hidden_width -> width)`. Dispatches to `cuequivariance_torch.triangle_multiplicative_update` whenever `width % 32 == 0 and hidden_width % 32 == 0` on CUDA.
  - `src/oplm/fold/triattn.py`:
    - `TriangleAttention(pair_width: int, head_dim: int, num_heads: int, *, orientation: Literal["starting", "ending"], norm_type="layernorm", eps=1e-5, backend="auto", row_chunk_size=None)`: dispatches to `cuequivariance_torch.triangle_attention` on CUDA when `auto` and available, else exact dense/SDPA reference (with `map_rows` row chunking under `no_grad` for starting-node and transposed chunking for ending-node).

- [ ] **Step 1: Write failing tests for `ffn.py`, asymmetric `TriangleMultiplication`, and `TriangleAttention`**

```python
# tests/fold/test_trimul.py
@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
def test_asymmetric_trimul_reference_shapes_and_grads(direction):
    z = torch.randn(1, 8, 8, 64, requires_grad=True)
    m = TriangleMultiplication(64, direction, hidden_width=32, backend="reference")
    assert m.proj_in_signal.weight.shape == (64, 64)
    assert m.proj_in_gate.weight.shape == (64, 64)
    assert getattr(m.proj_in_gate, "_is_sigmoid_gate", False)
    assert getattr(m.proj_gate, "_is_sigmoid_gate", False)
    out = m(z)
    assert out.shape == z.shape
    out.sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()

# tests/fold/test_triattn.py
@pytest.mark.parametrize("orientation", ["starting", "ending"])
def test_triattn_chunked_inference_matches_unchunked_and_masks_padded(orientation):
    z = torch.randn(1, 10, 10, 32)
    mask = torch.ones(1, 10, 10)
    mask[:, 7:, :] = 0.0
    mask[:, :, 7:] = 0.0
    m = TriangleAttention(32, head_dim=8, num_heads=2, orientation=orientation, backend="reference")
    with torch.no_grad():
        full = m(z, mask)
        m.row_chunk_size = 3
        chunked = m(z, mask)
    torch.testing.assert_close(chunked, full, atol=1e-5, rtol=1e-5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/fold/test_ffn.py tests/fold/test_trimul.py tests/fold/test_triattn.py -q`
Expected: FAIL (`ModuleNotFoundError` / unexpected `hidden_width`).

- [ ] **Step 3: Implement `ffn.py`, update `trimul.py`, and implement `triattn.py`**

- `ffn.py`: implement `make_fold_norm`, `make_fold_ffn`, `Transition`, `RowSharedDropout`, `LineDropout`, `make_pair_dropout`; move `GatedMLP`/`Transition`/`RowSharedDropout` cleanly and re-export from `trunk.py` for backward import cleanliness.
- `trimul.py`: replace `proj_bundle` with `proj_in_signal` and `proj_in_gate`, add `hidden_width`, tag `proj_in_gate` and `proj_gate` with `_is_sigmoid_gate = True`, and update `resolve_trimul_path` to check both `width % 32 == 0` and `hidden_width % 32 == 0`.
- `triattn.py`: implement `TriangleAttention` (pre-norm → `q/k/v` + pair `bias_proj` + sigmoid `gate_proj` tagged `_is_sigmoid_gate = True`, storing `self.heads = num_heads` for Task 8 per-head Muon); use `cuequivariance_torch.triangle_attention` when CUDA + `auto` + available, else dense reference.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/fold/test_ffn.py tests/fold/test_trimul.py tests/fold/test_triattn.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/ffn.py src/oplm/fold/trimul.py src/oplm/fold/triattn.py tests/fold/test_ffn.py tests/fold/test_trimul.py tests/fold/test_triattn.py
git commit -m "feat(fold): add modular ffn factory, asymmetric TriMul, and TriangleAttention"
```

---

### Task 5: Modular Trunk (`PairOnlyBlock` / `PairformerBlock`) & Recurrence (`Contractive` / `Residual` / `None`)

**Files:**
- Modify: `src/oplm/fold/trunk.py`
- Modify: `tests/fold/test_trunk.py`

**Interfaces:**
- Consumes (Task 4): `TriangleMultiplication`, `TriangleAttention`, `Transition`, `make_fold_norm`, `make_pair_dropout`, `pair_biased_attention`
- Produces (`src/oplm/fold/trunk.py`):
  - `PairOnlyBlock` (replaces/extends `PairUpdateBlock` with `hidden_width`, `ffn_type`, `norm_type`, `dropout_mode`)
  - `PairformerBlock(pair_width, single_width, *, single_heads, tri_mul_hidden_width, tri_attn_heads, tri_attn_head_dim, expansion, pair_ffn_type, single_ffn_type, norm_type, dropout, dropout_mode, attention_backend, trimul_backend, chunk_size, row_chunk_size)` — returns `(z, s)`
  - `make_pair_block(config: FoldConfig, *, force_pair_only: bool = False) -> nn.Module`
  - `PairStack(num_blocks, config, *, force_pair_only: bool = False)` — supports both `z -> z` (pair-only) and `(z, s) -> (z, s)` (pairformer) with block-level activation checkpointing
  - `ContractiveRecurrence` (existing `Recurrence`, plus optional zero-init `s_recycle_norm` / `s_recycle_proj` when `single_width is not None` per Spec §5.4 Axis 2 design call), `ResidualRecurrence` (zero-init `z_recycle_proj(LN(z_prev))` and optional `s_recycle_proj(LN(s_prev))`), `NoRecurrence`, and `make_recurrence(config: FoldConfig) -> nn.Module`.

- [ ] **Step 1: Write failing tests for `PairformerBlock`, `ResidualRecurrence`, `NoRecurrence`, and hybrid `Pairformer` + `ContractiveRecurrence`**

```python
# tests/fold/test_trunk.py
@pytest.mark.parametrize("recurrence_type", ["contractive", "residual", "none"])
@pytest.mark.parametrize("trunk_block_type", ["pair_only", "pairformer"])
def test_trunk_and_recurrence_combinations_forward_backward(recurrence_type, trunk_block_type):
    cfg = tiny_fold_config(
        trunk_block_type=trunk_block_type,
        recurrence_type=recurrence_type,
        single_width=32,
        single_heads=4,
        tri_attn_heads=2,
        tri_attn_head_dim=8,
    )
    stack = PairStack(cfg.trunk_blocks, cfg)
    rec = make_recurrence(cfg)
    z_in = torch.randn(1, 6, 6, cfg.pair_width, requires_grad=True)
    s_in = torch.randn(1, 6, cfg.single_width, requires_grad=True) if trunk_block_type == "pairformer" else None
    mask = torch.ones(1, 6, 6)
    tok_mask = torch.ones(1, 6, dtype=torch.bool)
    z_out, s_out = rec.run(
        stack, lambda _t: z_in, s_init=s_in, pair_mask=mask, token_mask=tok_mask, num_loops=3, grad_loops=1
    )
    z_out = rec.readout(z_out, mask)
    loss = z_out.sum() + (s_out.sum() if s_out is not None else 0.0)
    loss.backward()
    assert z_in.grad is not None and torch.isfinite(z_in.grad).all()
    if s_in is not None:
        assert s_out is not None and s_in.grad is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/fold/test_trunk.py -q`
Expected: FAIL (`PairformerBlock` / `make_recurrence` not defined).

- [ ] **Step 3: Implement `PairformerBlock`, `make_pair_block`, `ResidualRecurrence`, `NoRecurrence`, and `make_recurrence` in `src/oplm/fold/trunk.py`**

Unify `Recurrence.run` return signature to `tuple[Tensor, Tensor | None]` (`(z, s)` where `s` is `None` in `pair_only` mode); keep `Recurrence = ContractiveRecurrence` and `PairUpdateBlock = PairOnlyBlock` aliases so existing imports remain clean. Under `ContractiveRecurrence` + `pairformer`, `z` runs `parcae` dynamics while `s` runs zero-init residual recycling (`s_init + s_recycle_proj(s_recycle_norm(s_prev))`). Tag `s_recycle_proj` and `z_recycle_proj` with `_init_zero = True`. Keep `output_stack` (`coda_blocks`) `force_pair_only=True`.

- [ ] **Step 4: Run trunk tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/fold/test_trunk.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/trunk.py tests/fold/test_trunk.py
git commit -m "feat(fold): add PairformerBlock and contractive/residual/none recurrence factories"
```

---

### Task 6: All-Atom LM Shim, Decoupled `atoms.py` (with Sparse Row-Chunked `token_bonds`), and Updated `confidence.py`

**Files:**
- Modify: `src/oplm/fold/lm_shim.py`
- Modify: `src/oplm/fold/pair.py`
- Modify: `src/oplm/fold/atoms.py`
- Modify: `src/oplm/fold/confidence.py`
- Modify: `tests/fold/test_lm_shim.py`, `tests/fold/test_pair.py`, `tests/fold/test_atoms.py`, `tests/fold/test_confidence.py`

**Interfaces:**
- Consumes (Tasks 2–5): `FoldConfig`, `MolType`, `FoldFeatures` (`mol_type`, `token_bonds_*`), `make_fold_norm`, `make_fold_ffn`, `PairStack`
- Produces:
  - `LanguageModelShim`: supports `lm_mix_type` (`"static_softmax" | "input_gated" | "last_layer"`); `frozen_lm_hidden_states` short-circuits when `features.lm_input_ids.shape[0] == 0` and multiplies output by `(features.mol_type == MolType.PROTEIN) & features.token_mask`.
  - `pair.token_bond_rows(src, dst, bond_mask, n_tokens, row_slice) -> Tensor (B, I, L, 1)` (block-local, zero held `(B, L, L)` tensor).
  - `InputsEmbedder`: adds `token_bonds_proj = nn.Linear(1, config.pair_width, bias=False)` applied inside `map_rows` via `token_bond_rows`; uses `input_atom_width`/`input_atom_heads` and `inputs_token_width`.
  - `AtomAttention`: respects `atom_attn_dtype` (`"bf16" | "fp32"`), tags `gate_proj._is_sigmoid_gate = True`; `AtomBlock` uses `make_fold_ffn` + `atom_ffn_hidden_size`.
  - `ConfidenceHead`: respects `confidence_single_residual` (default `True`), `confidence_block_type` (`"pair_only" | "pairformer"`), and `max_atoms_per_token=24`.

- [ ] **Step 1: Write failing tests for LM shim modes / zero-protein masking, row-chunked `token_bonds` parity, decoupled atom widths, and `ConfidenceHead` single-residual / Pairformer**

```python
# tests/fold/test_lm_shim.py
@pytest.mark.parametrize("mix_type", ["static_softmax", "input_gated", "last_layer"])
def test_lm_shim_handles_zero_protein_chains_and_masks_non_protein(mix_type):
    lm = tiny_lm()
    cfg = tiny_fold_config(lm_hidden_size=32, lm_num_hidden_states=3, lm_mix_type=mix_type)
    shim = LanguageModelShim(cfg)
    # Mixed protein + RNA + ligand batch -> non-protein tokens strictly zero
    # Zero-protein batch (lm_input_ids shape (0, 0)) -> returns zeros without calling LM
    ...

# tests/fold/test_pair.py
def test_token_bond_rows_block_local_matches_full():
    src = torch.tensor([[0, 2, 0]])
    dst = torch.tensor([[1, 4, 0]])
    mask = torch.tensor([[True, True, False]])
    full = token_bond_rows(src, dst, mask, n_tokens=6, row_slice=slice(None))
    sl = token_bond_rows(src, dst, mask, n_tokens=6, row_slice=slice(1, 4))
    torch.testing.assert_close(sl, full[:, 1:4])
    assert full[0, 1, 0, 0] == 1.0 and full[0, 4, 2, 0] == 1.0  # symmetrized
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/fold/test_lm_shim.py tests/fold/test_pair.py tests/fold/test_atoms.py tests/fold/test_confidence.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement updates in `lm_shim.py`, `pair.py`, `atoms.py`, and `confidence.py`**

- In `lm_shim.py`: add `lm_mix_type` (`input_gated` projects `normed[:, :, -1, :]` → `K` layer logits → softmax per token; `last_layer` uses `normed[:, :, -1, :]`), zero-protein short-circuit, and `mol_type == MolType.PROTEIN` masking.
- In `pair.py`: implement block-local `token_bond_rows` (symmetrizes `(src, dst)` and `(dst, src)` for edges touching `row_slice`).
- In `atoms.py`: parameterize `AtomEncoder`/`AtomDecoder`/`AtomBlock` by explicit `atom_width`, `heads`, `atom_attn_dtype`, `ffn_hidden`; inject `token_bonds_proj(token_bond_rows(...))` inside `InputsEmbedder`'s `map_rows` `z_init` builder; tag `AtomAttention.gate_proj._is_sigmoid_gate = True`.
- In `confidence.py`: support `confidence_single_residual` (`scored = delta` when `True`, `pair + delta` when `False`) and `confidence_block_type="pairformer"` (initializes `s_conf` from `s_inputs`, runs `PairStack(..., force_pair_only=False)`, reads `plddt_weight`/`resolved_weight` from `s_conf` directly).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/fold/test_lm_shim.py tests/fold/test_pair.py tests/fold/test_atoms.py tests/fold/test_confidence.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/lm_shim.py src/oplm/fold/pair.py src/oplm/fold/atoms.py src/oplm/fold/confidence.py tests/fold/test_lm_shim.py tests/fold/test_pair.py tests/fold/test_atoms.py tests/fold/test_confidence.py
git commit -m "feat(fold): add all-atom LM masking, row-chunked token_bonds, decoupled atoms, and modular confidence"
```

---

### Task 7: Early Diffusion Recycling (EDR), Pairformer Conditioning & Full `OplmForFolding` Wiring

**Files:**
- Modify: `src/oplm/fold/diffusion.py`
- Modify: `src/oplm/fold/modeling_fold.py`
- Modify: `tests/fold/test_diffusion.py`, `tests/fold/test_modeling.py`, `tests/fold/test_modeling_train.py`

**Interfaces:**
- Consumes (Tasks 3–6): `FoldConfig`, `PairStack`, `make_recurrence`, `LanguageModelShim`, `InputsEmbedder`, `ConfidenceHead`, `make_fold_ffn`
- Produces:
  - `StructureHead`:
    - Decoupled `diffusion_atom_width` / `diffusion_atom_heads` (builds own diffusion 3D RoPE when head dim differs from `InputsEmbedder`).
    - Accepts optional `s_trunk: Tensor | None = None` in `prepare()` (when `trunk_block_type == "pairformer"`, `DiffusionConditioning.single` concatenates `[s_trunk, s_inputs]`).
    - Optional EDR (`edr_norm` bias-free LN + zero-init `edr_proj`): `denoise(x_noisy, t_hat, inp, *, edr_passes: int | None = None)` runs passes `1..D-1` under `torch.no_grad()` masking `previous` to zero where `t_hat < edr_sigma_threshold`, then unconditionally evaluates `initial + edr_proj(edr_norm(previous))` on the final gradient pass (DDP-safe & exact step-0 equivalence!).
    - Tags `PairBiasAttention.gate_proj`, `DiffusionBlock.attn_gate`, `DiffusionBlock.mlp_gate` with `_is_sigmoid_gate = True` for Task 8 Muon partitioning.
  - `OplmForFolding`:
    - When `config.use_lm` is `False`, omits `self.language_model` and `self.lm_encoder` (`None`) and skips LM calls cleanly.
    - Accepts `edr_passes: int | None = None` in `forward()`; in `_train_branch`, sorts each example's $S$ noise draws into `[sigma < edr_sigma_threshold, sigma >= edr_sigma_threshold]` before microbatching so pure low-noise microbatches run 1 pass while high-noise microbatches run `edr_passes`.
    - Skips the 20-step no-grad confidence rollout and `ConfidenceHead` completely in `_train_branch` whenever `not cfg.confidence_enabled` or `s.weights.confidence == 0.0` (logging `confidence=0.0`).

- [ ] **Step 1: Write failing tests for EDR (including all-low-$\sigma$ DDP safety), Stage-1 confidence rollout skip, `use_lm=False`, and Pairformer end-to-end**

```python
# tests/fold/test_diffusion.py
def test_edr_low_sigma_still_connects_params_and_matches_single_pass():
    cfg = tiny_fold_config(edr_enabled=True, edr_sigma_threshold=16.0, edr_eval_passes=3)
    head = StructureHead(cfg)
    # 1) At init (edr_proj == 0), edr_passes=3 matches edr_passes=1 bitwise on sigma=32.0
    # 2) After perturbing edr_proj != 0, sigma=2.0 (< 16) still equals single pass AND
    #    loss.backward() produces non-None zero gradients on edr_proj.weight (no DDP unused param)
    ...

# tests/fold/test_modeling_train.py
def test_stage1_zero_confidence_weight_skips_rollout(monkeypatch, parsed):
    model = OplmForFolding(tiny_fold_config(lm_hidden_size=32, lm_num_hidden_states=3))
    model.attach_lm(tiny_lm())
    def _boom(*args, **kwargs):
        raise AssertionError("confidence rollout should be skipped when loss_confidence == 0")
    monkeypatch.setattr(model.structure_head, "sample", _boom)
    ex = featurize_complex(parsed("1crn"))
    out = model(ex.features, targets=ex.targets, train=TrainSettings(
        diffusion_samples=2, weights=LossWeights(confidence=0.0)
    ))
    assert torch.isfinite(out.loss) and out.metrics["confidence"] == 0.0

def test_no_lm_forward_train_and_eval(parsed):
    cfg = tiny_fold_config(use_lm=False, trunk_block_type="pairformer", edr_enabled=True)
    model = OplmForFolding(cfg)
    assert model.language_model is None and model.lm_encoder is None
    ex = featurize_complex(parsed("1crn"))
    train_out = model(ex.features, targets=ex.targets, train=TrainSettings(diffusion_samples=2))
    train_out.loss.backward()
    model.eval()
    eval_out = model(ex.features, num_samples=1, num_steps=2, num_loops=1)
    assert torch.isfinite(eval_out.coords).all()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/fold/test_diffusion.py tests/fold/test_modeling.py tests/fold/test_modeling_train.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement EDR + Pairformer conditioning in `diffusion.py` and full modular wiring in `modeling_fold.py`**

- In `diffusion.py`: wire decoupled diffusion atom encoder/decoder (`resolved_diffusion_atom_width`, `diffusion_atom_heads`, independent 3D RoPE when head dim differs), `s_trunk` conditioning, `make_fold_ffn`, `_is_sigmoid_gate = True` tags on `PairBiasAttention.gate_proj`, `DiffusionBlock.{attn_gate,mlp_gate}`, `_is_output_head = True` on `AtomDecoder.output_linear`, and EDR in `StructureHead.denoise` / `StructureHead.sample`.
- In `modeling_fold.py`: tag `distogram_head._is_output_head = True` (and `pae_head`/`pde_head` in `confidence.py`), wire `use_lm=False`, `Pairformer` `(z, s)` trunk flow (passing `s_trunk` to `structure_head.prepare` and `confidence_head`), EDR noise sorting before diffusion microbatching (computing per-microbatch `chunk_passes = 1 if (sigma_chunk < thresh).all() else edr_passes`), and Stage-1 confidence skip (`run_conf = cfg.confidence_enabled and w.confidence > 0.0`; guard `freeze_trunk` requiring `run_conf`). Update `src/oplm/fold/cli.py` and `src/oplm/fold/predict.py` so `use_lm=False` checkpoints load and predict without requiring `--lm`.

- [ ] **Step 4: Run model & diffusion tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/fold/test_diffusion.py tests/fold/test_modeling.py tests/fold/test_modeling_train.py tests/fold/test_predict.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/diffusion.py src/oplm/fold/modeling_fold.py src/oplm/fold/cli.py src/oplm/fold/predict.py tests/fold/test_diffusion.py tests/fold/test_modeling.py tests/fold/test_modeling_train.py tests/fold/test_predict.py
git commit -m "feat(fold): add EDR, Pairformer conditioning, no-LM mode, and Stage-1 confidence skip"
```

---

### Task 8: Head-Wise Muon on Fold (`optim.py`) & Additive `load_initial_head` (`training.py`)

**Files:**
- Modify: `src/oplm/training/optim.py`
- Modify: `src/oplm/fold/training.py`
- Modify: `tests/training/test_optim.py`, `tests/fold/test_training.py`, `tests/fold/test_training_distributed.py`

**Interfaces:**
- Consumes (Tasks 3–7): `_is_sigmoid_gate`, `_init_identity`, `AdaptiveLayerNorm`, `AtomBlock`, `PairBiasAttention`, `AtomAttention`, `TriangleAttention`, `OplmForFolding`, `FoldConfig`
- Produces:
  - `partition_optimizer_params(model, cfg)` (`src/oplm/training/optim.py`):
    - Routes `AdaptiveLayerNorm` projections (`isinstance(parent, AdaptiveLayerNorm)` or tagged `_is_adaln = True`), `AtomBlock.adaln_linear`, `_is_sigmoid_gate`-tagged modules (`proj_in_gate`, `proj_gate`, `attn_gate`, `mlp_gate`, `self_attn.gate_proj`), and `_is_output_head`-tagged fold output heads (`distogram_head`, `atom_decoder.output_linear`, `pae_head`, `pde_head`; 3D `plddt_weight`/`resolved_weight` already fail `ndim == 2`) to AdamW (never Muon).
    - Routes remaining 2D hidden weights (TriMul `proj_in_signal`/`proj_emit`, TriAttn `q/k/v/o`, pair/single/DiT/atom FFNs, attention `q/k/v/o`) to Muon when `cfg.optimizer == "muon"`.
    - `_muon_num_heads` preserves existing `q_proj`/`k_proj`/`v_proj` + `model_config.num_attention_heads` behavior for `OplmModel` (keeping all MLM tests intact), and for fold attention modules (where `getattr(parent, "heads", None)` is set and `num_attention_heads` is absent on `FoldConfig`) applies per-head orthogonalization using `parent.heads` on `q_proj.weight` and `k_proj.weight` (leaving `v_proj.weight` whole per Spec §5.4 Axis 6).
  - `load_initial_head(source, target)` (`src/oplm/fold/training.py`):
    - Allows additive Stage-2 transitions (`edr_enabled: False -> True`, `confidence_enabled: False -> True`), permitting `missing_keys` strictly under the newly enabled feature's exact prefixes (`structure_head.edr_*`, `confidence_head.*`) while still raising `ValueError` on any unexpected missing key, unexpected extra key, or core shape mismatch.
  - `FoldTask`: handles `run.lm is None` (skips `load_frozen_lm`), wires `atom_bucket_multiple` and `pad_tokens_to_multiple` into `collate_rows`, draws rank-identical `edr_passes ~ U{1..edr_train_max_passes}` per micro-step when `edr_enabled=True`.

- [ ] **Step 1: Write failing tests for fold head-wise Muon partitioning/stepping and additive `load_initial_head`**

```python
# tests/training/test_optim.py
def test_fold_headwise_muon_partition_and_step():
    cfg_m = tiny_fold_config(trunk_block_type="pairformer", edr_enabled=True, diffusion_atom_width=64, diffusion_atom_heads=4)
    model = OplmForFolding(cfg_m)
    tcfg = TrainConfig(optimizer="muon", muon_per_head=True, muon_adjust_lr_fn="match_rms_adamw", lr=1e-3, weight_decay=1e-8)
    groups = partition_optimizer_params(model, tcfg)
    muon_names = {id_to_name[id(p)]: g.num_heads for g in groups.muon_groups for p in g.params}
    adam_names = {id_to_name[id(p)] for g in groups.adamw_groups for p in g.params}
    # Per-head Q/K use owning module's head count (diffusion_heads=4 vs atom_heads=2/4)
    assert muon_names["structure_head.token_transformer.layers.0.self_attn.q_proj.weight"] == 4
    assert muon_names["input_embedder.atom_encoder.layers.0.self_attn.q_proj.weight"] == 2
    assert "folding_trunk.layers.0.tri_mul_out.proj_in_signal.weight" in muon_names
    # Sigmoid gates, AdaLN, recurrence identity, and output heads stay on AdamW
    for name in (
        "folding_trunk.layers.0.tri_mul_out.proj_in_gate.weight",
        "folding_trunk.layers.0.tri_mul_out.proj_gate.weight",
        "structure_head.token_transformer.layers.0.input_layernorm.gate_proj.weight",
        "structure_head.token_transformer.layers.0.attn_gate.weight",
        "input_embedder.atom_encoder.layers.0.adaln_linear.weight",
        "parcae.input_matrix_continuous",
        "distogram_head.weight",
        "structure_head.atom_decoder.output_linear.weight",
    ):
        assert name in adam_names and name not in muon_names

# tests/fold/test_training.py
def test_load_initial_head_additive_stage2_and_strict_mismatch(tmp_path):
    # Save Stage-1 head (edr_enabled=False, confidence_enabled=False) -> load with both True succeeds
    # and initializes edr_proj to zeros; changing trimul_hidden_width raises ValueError.
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/training/test_optim.py -k fold tests/fold/test_training.py -q`
Expected: FAIL.

- [ ] **Step 3: Update `src/oplm/training/optim.py` and `src/oplm/fold/training.py`**

- In `optim.py`: check module/tag guards (`_is_sigmoid_gate`, `adaln_linear` / `AdaptiveLayerNorm`, fold output head prefixes) to keep those on AdamW; teach `_muon_num_heads` to inspect the attention module's `heads` attribute (keeping existing OPLM LM behavior intact).
- In `training.py`: implement additive `load_initial_head` with explicit allowed-new-prefix verification; support `run.lm is None` in `build_model`; pass `atom_bucket_multiple` and `pad_tokens_to_multiple` in `build_dataloader`; draw rank-identical `edr_passes` in `step`.

- [ ] **Step 4: Run optimizer, fold training, and distributed tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/training/test_optim.py tests/fold/test_training.py tests/fold/test_training_distributed.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/training/optim.py src/oplm/fold/training.py tests/training/test_optim.py tests/fold/test_training.py tests/fold/test_training_distributed.py
git commit -m "feat(fold): enable head-wise Muon and additive Stage-2 init_from"
```

---

### Task 9: Configs, Documentation (`docs/FOLD.md`, `docs/config.md`) & Full Verification Gate

**Files:**
- Modify: `configs/fold/proof-w256.yaml`
- Modify: `docs/FOLD.md`
- Modify: `docs/config.md`

**Interfaces:**
- Consumes (Tasks 1–8): all new `FoldConfig` / `FoldRunConfig` fields and `STRUCTURE_SCHEMA` v2 column names.

- [ ] **Step 1: Update `configs/fold/proof-w256.yaml`, `docs/FOLD.md`, and `docs/config.md`**

- Update `configs/fold/proof-w256.yaml` to remove redundant manual AdamW μP-reset boilerplate now provided by `src/oplm/configs/fold/base.yaml` and note `STRUCTURE_SCHEMA` v2.
- Update `docs/FOLD.md` (*Model and prediction*, *Training data*, *Losses and training*) and `docs/config.md` (*Fold fields (`fold.*`)*) to document `STRUCTURE_SCHEMA` v2, footer-only `StructureDataset`, coarse atom bucketing, `src/oplm/configs/fold/base.yaml`, head-wise Muon support, optional `fold.lm: null`, asymmetric TriMul, Pairformer/TriAttn, EDR, Stage-1 confidence skip, and additive `init_from`.

- [ ] **Step 2: Run full fast test suite, docs guard, linter, formatter, and type checker**

Run:
```bash
.venv/bin/python -m pytest -m "not slow" -q && ruff check src/ && ruff format --check src/ && ty check src/
```
Expected: All tests PASS (including `tests/test_docs.py` and all MLM tests), zero ruff errors, zero formatting diffs, `ty check src/` clean.

- [ ] **Step 3: Commit**

```bash
git add configs/fold/proof-w256.yaml docs/FOLD.md docs/config.md
git commit -m "docs(fold): update FOLD.md, config.md, and proof-w256.yaml for v1 M1"
```
