# `oplm.fold` Overhaul — Phase 1: YAGNI Purge & Self-Contained Parquet Contract Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Delete ~5,500 lines of offline structure curation/evalset builders, upstream `ESMFold2-Fast` 6B weight-parity scaffolding, dead zero-padded model channels, duplicate training entry points, and historical milestone clutter from `oplm.fold`, while migrating training (`StructureDataset`) and monomer evaluation (`oplm.fold.eval`) to self-contained Parquet shard directories matching OPLM's `ShardedProteinDataset` contract.

**Architecture:** `src/oplm/fold/data/complex.py` defines a lean 9-column `STRUCTURE_SCHEMA` (`id`, `is_distillation`, `chain_ids`, `entity_ids`, `sym_ids`, `sequences`, `atom_coords`, `atom_resolved`, `atom_plddt`) and derives all per-token/per-atom index arrays deterministically from `sequences` + `ReferenceConformers`. `StructureDataset` subclasses `ShardedProteinDataset` using native per-row-group `_units` (scanning only `["sequences", "atom_resolved"]` at `__init__` for length/resolved filtering) with zero sidecars (`index.parquet`, `manifest.json`, `targets/*.json`). `oplm.fold.eval` reads the same Parquet shards directly. Fold training unifies into `oplm train` / `python -m oplm.train` via lazy `FoldTask` dispatch in `Trainer.__init__`, leaving `oplm fold` with only `predict`, `eval`, and `compare`.

**Tech Stack:** Python 3.11+, PyTorch, PyArrow/Parquet, NumPy, Transformers, Typer, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-12-05-fold-overhaul-design.md` (Phase 1; Phase 2 and Phase 3 have separate follow-up plans).

## Global Constraints

- Work in a fresh isolated git worktree off `main` (`.worktrees/fold-phase1-yagni-parquet`, branch `feat/fold-phase1-yagni-parquet`); never modify or disturb untracked files in `/home/bryanbriney/git/oplm`.
- Because `.worktrees/<name>` shares `/home/bryanbriney/git/oplm/.venv` (whose editable install points to `/home/bryanbriney/git/oplm/src`), **always** prefix pytest commands with `HOME=/tmp PYTHONPATH=$PWD/src` and run `ty` with `VIRTUAL_ENV=/home/bryanbriney/git/oplm/.venv` so every import resolves to the worktree's `src/`.
- Convert the 6 real PDB fixtures (`1crn`, `1ejg`, `1jb6`, `1l2y`, `2ds7`, `4hhb`) into `tests/fixtures/fold/structures.parquet` under `STRUCTURE_SCHEMA` *before* deleting `src/oplm/fold/data/mmcif.py` and `tests/fixtures/fold/{mmcif,ccd_subset.cif}`, preserving real-protein test data per `AGENTS.md`.
- Keep `src/oplm/fold/esmc.py`, `tests/fold/test_esmc.py`, and `oplm[esmc]` working, annotated with a `# shortcut:` comment for removal once OPLM checkpoints replace the stand-in LM.
- Follow `AGENTS.md` code style: `from __future__ import annotations`, modern `X | Y` typing, `pathlib.Path` only (no `os.path`), no logic in `__init__.py`, documented `# ty: ignore[<rule>]` only when needed.
- Final verification must pass cleanly:
  - `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest -m "not slow" -q`
  - `/home/bryanbriney/git/oplm/.venv/bin/ruff check src/ tests/`
  - `/home/bryanbriney/git/oplm/.venv/bin/ruff format --check src/ tests/`
  - `VIRTUAL_ENV=/home/bryanbriney/git/oplm/.venv /home/bryanbriney/git/oplm/.venv/bin/ty check src/`

## Review Focus

- **Worktree `PYTHONPATH` shadowing:** Running pytest without `PYTHONPATH=$PWD/src` silently imports `/home/bryanbriney/git/oplm/src/oplm`, masking broken imports or deleted modules in the worktree. Verify `python -c "import oplm; print(oplm.__file__)"` points inside `.worktrees/fold-phase1-yagni-parquet/src/oplm/` before running tests.
- **`ShardedProteinDataset` unit-count invariant:** In `StructureDataset`, `self._units[u][3]` must equal `len(self._unit_eligible_rows[u])` (omitting units with 0 eligible rows), `self._rows_per_shard` must sum eligible rows per shard, and `self._total_rows` must equal `sum(u[3] for u in self._units)`, or `stream_length()`, `drop_remainder`, and `set_resume_skip` break.
- **`train_data_fingerprint` compatibility:** `data.train` entries point directly at `.parquet` files or directories of `*.parquet` shards so `Trainer.__init__`'s `train_data_fingerprint(cfg.data.train)` hashes the structure shards without failing or hashing an `index.parquet`.
- **`FoldTargets` collation shapes:** `FoldTargets.is_distillation` has shape `(B,)` bool and concatenates along `dim=0` without `dim=1` padding, whereas `frame_atom_idx` pads on `dim=1` to `L` and `coords`/`resolved`/`plddt` pad on `dim=1` to `A`.
- **`tests/test_docs.py` guards:** Removing `oplm fold` subcommands (`preprocess`, `eval-sets`, `eval-coevolution`, `bench-kernels`, `make-fixtures`, `measure`, `train`), `docs/fold/{m1,m2,m2a,review-2026-11-17}`, and `configs/fold/proof-w128.yaml` requires updating every fenced `oplm ...` block, relative link, and heading anchor across `AGENTS.md`, `docs/FOLD.md`, `docs/config.md`, `docs/data.md`, `docs/slurm.md`, `docs/testing.md`, `docs/training.md`, and `docs/methods/fold.md` (citing historical artifacts via `https://github.com/brineylab/oplm/blob/<sha>/...`), and appending retired paths to `RETIRED` in `tests/test_docs.py`.

---

### Task 1: Self-Contained `STRUCTURE_SCHEMA`, Real PDB Parquet Fixture Migration, and `mmcif`/`ccd` Purge

**Files:**
- Create: `tests/fixtures/fold/structures.parquet` (migrated from the 6 real `.cif.gz` entries before deletion)
- Delete: `src/oplm/fold/data/mmcif.py`, `tests/fold/data/test_mmcif.py`, `tests/fixtures/fold/ccd_subset.cif`, `tests/fixtures/fold/mmcif/`
- Modify: `src/oplm/fold/data/ccd.py` (delete `ChemComp`, `ChemCompTable`, `_cif_value`; keep `MOL_TYPE_*` until Task 3 deletes `FoldFeatures.mol_type`)
- Modify: `src/oplm/fold/data/complex.py` (replace 31-col `COMPLEX_SCHEMA` with 9-col `STRUCTURE_SCHEMA`; lean `ChainInfo` and `MolecularComplex`; derive token/atom spans from `sequences` + `ReferenceConformers`)
- Modify: `src/oplm/fold/data/featurize.py` (`FoldTargets` replaces `bfactor` with `plddt` and adds `is_distillation: Tensor` `(B,)` bool; update `featurize_complex` to use `complex.id`, `complex.is_distillation`, `complex.atom_plddt` without reading `complex.atom_name`)
- Modify: `src/oplm/fold/data/collate.py` (`FoldTargets` collation: concatenate 1D `is_distillation` on `dim=0`, pad `frame_atom_idx` to `L`, pad `coords`/`resolved`/`plddt` to `A`)
- Modify: `src/oplm/fold/data/dataset.py` (temporary compatibility shim only if needed until Task 2 rewrites `dataset.py` in the next commit—keep tests green per task or verify Tasks 1+2 cleanly)
- Modify: `src/oplm/fold/eval/targets.py` (update `_chain_target` if needed before Task 2 rewrites `targets.py`)
- Modify: `tests/fixtures/fold/README.md`, `tests/fold/conftest.py`, `tests/fold/data/conftest.py`, `tests/fold/helpers.py`, `tests/fold/data/test_ccd.py`, `tests/fold/data/test_complex.py`, `tests/fold/data/test_featurize.py`, `tests/fold/data/test_collate.py`, `tests/fold/data/test_crop.py`

**Interfaces:**
- Produces in `oplm.fold.data.complex`:
  - `STRUCTURE_SCHEMA`: PyArrow schema with fields `id` (`string`), `is_distillation` (`bool`), `chain_ids` (`list<string>`), `entity_ids` (`list<int32>`), `sym_ids` (`list<int32>`), `sequences` (`list<string>`), `atom_coords` (`list<float32>`), `atom_resolved` (`list<bool>`), `atom_plddt` (`list<float32>`).
  - `ChainInfo(chain_id: str, entity_id: int, sym_id: int, sequence: str)`
  - `MolecularComplex` with fields `id: str`, `is_distillation: bool`, `atom_coords: np.ndarray`, `atom_resolved: np.ndarray`, `atom_plddt: np.ndarray`, `atom_to_token: np.ndarray`, `token_res_type: np.ndarray`, `token_asym_id: np.ndarray`, `token_entity_id: np.ndarray`, `token_sym_id: np.ndarray`, `token_residue_index: np.ndarray`, `token_center_atom: np.ndarray`, `token_rep_atom: np.ndarray`, `token_atom_start: np.ndarray`, `token_atom_count: np.ndarray`, `chains: list[ChainInfo]`.
  - `from_chains_and_atoms(id, chains, atom_coords, atom_resolved, *, atom_plddt=None, is_distillation=False, conformers=None) -> MolecularComplex`
  - `complex_to_row(c: MolecularComplex) -> dict[str, object]`
  - `rows_to_table(rows: Sequence[Mapping[str, object]]) -> pa.Table`
  - `row_to_complex(row: Mapping[str, object], *, conformers: ReferenceConformers | None = None) -> MolecularComplex` (accepts optional/nullable `is_distillation`, `entity_ids`, `sym_ids`, `atom_plddt`; raises `ValueError` on mismatched atom/chain lengths).
- Produces in `oplm.fold.data.featurize`:
  - `FoldTargets(coords: Tensor, resolved: Tensor, plddt: Tensor, frame_atom_idx: Tensor, is_distillation: Tensor)`

- [ ] **Step 1: Export the 6 real PDB fixtures to `tests/fixtures/fold/structures.parquet` before deleting `mmcif.py`**
  Run a one-shot Python command in the worktree (using the existing `parse_mmcif` and `ChemCompTable`) to parse `1crn`, `1ejg`, `1jb6`, `1l2y`, `2ds7`, `4hhb` in sorted order and write `tests/fixtures/fold/structures.parquet` (`row_group_size=2`) with the 9 `STRUCTURE_SCHEMA` columns (`is_distillation=False`, `atom_plddt=None`, `sequences=[ch.sequence for ch in c.chains]`, `chain_ids=[ch.chain_id for ch in c.chains]`, `entity_ids=[ch.entity_id for ch in c.chains]`, `sym_ids=[ch.sym_id for ch in c.chains]`, `atom_coords=c.atom_coords.astype(np.float32).reshape(-1)`, `atom_resolved=c.atom_resolved.astype(bool)`).
  Verify the written Parquet file has 6 rows, 3 row groups of 2 rows each, and expected atom counts (`1crn`: 327 atoms, `4hhb`: 4 chains, `2ds7`: unresolved residues present, `1jb6`: MSE mapped to `M`).

- [ ] **Step 2: Write updated failing tests in `tests/fold/data/test_ccd.py`, `test_complex.py`, `test_featurize.py`, `test_collate.py`**
  - `test_ccd.py`: remove `ChemCompTable` / `ccd_subset.cif` tests; verify `ReferenceConformers.load()` covers all 21 residue codes (`20 AAs + UNK`), `encode_atom_name`, `PROTEIN_RES_TYPES`, `PROTEIN_1TO3`, `PROTEIN_3TO1`, `RES_TYPE_TO_CODE`.
  - `test_complex.py`: test `STRUCTURE_SCHEMA` round-trip through `complex_to_row` -> `rows_to_table` -> Parquet -> `row_to_complex`; test optional/null `is_distillation`, `entity_ids`, `sym_ids`, `atom_plddt` defaults (`is_distillation=False`, `atom_plddt == atom_resolved.astype(np.float32)`); test distillation row preserves explicit `atom_plddt` in `[0, 1]`; test `select_tokens` compacts chains and preserves `id`, `is_distillation`, `atom_plddt`, residue indices; test `row_to_complex` raises `ValueError` on mismatched `atom_coords` / `atom_resolved` / `atom_plddt` lengths.
  - `test_featurize.py` & `test_collate.py`: assert `FoldTargets.plddt` and `FoldTargets.is_distillation` shapes (`(B, A)` fp32 and `(B,)` bool) and values through `featurize_complex` and `collate_examples`; remove `test_atom_names_must_match_the_template` (superseded by `row_to_complex` atom-count validation).

- [ ] **Step 3: Run targeted tests to confirm failure**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/data/test_complex.py tests/fold/data/test_ccd.py -v`
  Expected: FAIL (`ImportError: cannot import name 'STRUCTURE_SCHEMA'`).

- [ ] **Step 4: Implement `ccd.py`, `complex.py`, `featurize.py`, `collate.py`, delete `mmcif.py` and raw `.cif` fixtures**
  - Delete `src/oplm/fold/data/mmcif.py`, `tests/fold/data/test_mmcif.py`, `tests/fixtures/fold/ccd_subset.cif`, and `tests/fixtures/fold/mmcif/`.
  - Update `src/oplm/fold/data/ccd.py`: remove `ChemComp`, `ChemCompTable`, `_cif_value`, and their `__all__` entries; add `ResidueTemplate.center_atom` property (`self.atoms.index("CA")`) and `ResidueTemplate.num_atoms` property (`len(self.atoms)`).
  - Rewrite `src/oplm/fold/data/complex.py`: define `STRUCTURE_SCHEMA`, `ChainInfo`, `MolecularComplex`, `from_chains_and_atoms`, `complex_to_row`, `rows_to_table`, `row_to_complex` (deriving all token/atom arrays from `sequences` + `ReferenceConformers`). Drop `ComplexMetadata`, `validate()`, `bonds`, `atom_element`, `atom_name`, `atom_charge`, `atom_bfactor`, `token_mol_type`. Add helper `atom_names(self, conformers: ReferenceConformers | None = None) -> list[str]` on `MolecularComplex` for eval layout checks.
  - Update `src/oplm/fold/data/featurize.py` and `src/oplm/fold/data/collate.py`: replace `FoldTargets.bfactor` with `plddt: Tensor` and add `is_distillation: Tensor`; in `collate_examples`, concatenate `is_distillation` on `dim=0` without `dim=1` padding.
  - Update `tests/fixtures/fold/README.md`, `tests/fold/data/conftest.py` (`STRUCTURES_PARQUET = FOLD_FIXTURES / "structures.parquet"`), `tests/fold/conftest.py` (`parsed(entry_id)` reads from `STRUCTURES_PARQUET` via `row_to_complex`; remove `ccd_table`), and `tests/fold/helpers.py` (`dummy_targets` sets `plddt` and `is_distillation`).

- [ ] **Step 5: Verify Task 1 tests pass and commit**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/data/test_ccd.py tests/fold/data/test_complex.py tests/fold/data/test_crop.py tests/fold/data/test_featurize.py tests/fold/data/test_collate.py tests/fold/eval/test_metrics.py -v`
  Expected: All pass.
  Commit: `refactor(fold): switch complex representation to self-contained STRUCTURE_SCHEMA and remove mmcif/ccd parsers`

---

### Task 2: Native `ShardedProteinDataset`-Backed `StructureDataset` and Self-Contained Parquet `oplm.fold.eval`

**Files:**
- Modify: `src/oplm/fold/data/dataset.py` (delete `PreprocessConfig`, `preprocess`, and all ~483L of archive preprocessing; rewrite `StructureDataset(ShardedProteinDataset)`)
- Modify: `src/oplm/fold/eval/targets.py` (rewrite `load_targets` to read self-contained Parquet files or shard directories; drop `index.parquet`, `manifest.json`, `targets/*.json`, `auth_chain_id`, `TargetCoverage.missing`)
- Modify: `src/oplm/fold/eval/monomer.py` (drop `auth_chain_id` from `TargetScore`)
- Modify: `src/oplm/fold/eval/tasks.py` (drop `target_set` from `FoldMonomerTaskConfig`; pass `target_set=self.name` to `load_targets(self.path, ...)`)
- Modify: `src/oplm/fold/training.py` (drop `split="train"` from `StructureDataset(...)` call)
- Modify: `tests/fold/conftest.py` (`fixture_dataset` builds a 2-shard Parquet directory from `structures.parquet`, `fixture_eval_cameo` / `fixture_eval_valid` build single-file or sharded eval Parquet fixtures from `1crn` and `2ds7`; remove `_preprocess_fixtures` and `fixture_dataset_early_cutoff`)
- Modify: `tests/fold/data/test_dataset.py`, `tests/fold/eval/test_targets.py`, `tests/fold/eval/test_monomer.py`, `tests/fold/eval/test_tasks.py`

**Interfaces:**
- `StructureDataset(ShardedProteinDataset)` in `oplm.fold.data.dataset`:
  ```python
  class StructureDataset(ShardedProteinDataset):
      def __init__(
          self,
          path: str | Path,
          *,
          crop_size: int = 384,
          contiguous_prob: float = 0.5,
          max_chain_length: int = 1024,
          min_resolved_residues: int = 4,
          seed: int = 0,
          shuffle_shards: bool = True,
          shuffle_rows: bool = True,
          drop_remainder: bool = False,
          conformers: ReferenceConformers | None = None,
          atom_pad_multiple: int = 32,
      ) -> None: ...
  ```
  - Calls `super().__init__(path, shuffle_shards=shuffle_shards, shuffle_rows=shuffle_rows, seed=seed, drop_remainder=drop_remainder)`.
  - Scans `["sequences", "atom_resolved"]` per `(shard_idx, rg_idx)` unit from `super().__init__`, computing per-chain `resolved_residues` via template atom counts (`np.add.reduceat(resolved, token_starts) > 0`), keeping rows with at least one chain satisfying `len(seq) <= max_chain_length` and `resolved_residues >= min_resolved_residues`.
  - Updates `self._units` (omitting empty units), `self._unit_eligible_rows`, `self._unit_eligible_chains`, `self._rows_per_shard`, and `self._total_rows`.
  - `_read_unit(self, unit_idx, local_indices, epoch_seed)` reads `pq.ParquetFile(self._shards[shard_idx]).read_row_group(rg_idx)` once, converts selected rows with `row_to_complex`, picks an eligible chain, crops with `crop_chain`, and featurizes with `featurize_complex`.
- `load_targets` in `oplm.fold.eval.targets`:
  ```python
  def load_targets(
      path: str | Path,
      *,
      target_set: str | None = None,
      max_length: int | None = None,
      limit: int | None = None,
      conformers: ReferenceConformers | None = None,
  ) -> tuple[list[EvalTarget], TargetCoverage]: ...
  ```
  - Discovers shards via `ShardedProteinDataset._discover_shards(Path(path))`, defaults `target_set = Path(path).stem`, yields every chain in each row sorted by `(entry_id, chain_id)`, applies `max_length`, `limit`, and `>= 3 resolved CA atoms` checks, and populates `TargetCoverage(target_set, listed, skipped, selected)`.

- [ ] **Step 1: Write failing tests in `tests/fold/data/test_dataset.py` and `tests/fold/eval/test_{targets,monomer,tasks}.py`**
  - `test_dataset.py`: remove all `preprocess` / `manifest.json` / `index.parquet` / `checksums.txt` tests; test `StructureDataset` on both a single `.parquet` file (`structures.parquet`) and a multi-shard directory (`fixture_dataset`), eligibility filtering (`max_chain_length`, `min_resolved_residues`, empty eligible set -> `len == 0`), determinism & seed sensitivity, single-process and 2-worker `DataLoader` resume via `set_resume_skip`, `drop_remainder=True`, `InterleavedDataset` resume, and `train_data_fingerprint` compatibility.
  - `test_targets.py`: test `load_targets` on a single `.parquet` file and a shard directory, default `target_set` from path stem vs explicit `target_set`, unresolved-residue preservation (`2ds7`), `max_length` + `limit` + `< 3 resolved CA` skipping, and `FileNotFoundError` on missing/empty path.
  - `test_monomer.py` & `test_tasks.py`: update for self-contained Parquet fixtures, no `auth_chain_id`, and `FoldMonomerTaskConfig` without `target_set` (verify unknown key `target_set` is now rejected cleanly, and `FoldMonomerTask` labels targets with `entry.name`).

- [ ] **Step 2: Run targeted tests to confirm failure**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/data/test_dataset.py tests/fold/eval/ -v`
  Expected: FAIL (`TypeError` / signature mismatches).

- [ ] **Step 3: Implement `dataset.py`, `eval/targets.py`, `eval/monomer.py`, `eval/tasks.py`, and update `training.py` + `tests/fold/conftest.py`**
  - Rewrite `src/oplm/fold/data/dataset.py` (~110 lines total; only `StructureDataset` and `_example_seed`).
  - Rewrite `src/oplm/fold/eval/targets.py` (~100 lines total; `EvalTarget`, `TargetCoverage`, `load_targets`).
  - Update `src/oplm/fold/eval/monomer.py` and `src/oplm/fold/eval/tasks.py`.
  - Update `src/oplm/fold/training.py` (`StructureDataset(entry.path, ...)` with no `split=` kwarg).
  - Update `tests/fold/conftest.py` (`fixture_dataset` creates a 2-shard Parquet directory `shard-00000.parquet` + `shard-00001.parquet` from `structures.parquet` with `row_group_size=2`).

- [ ] **Step 4: Verify Task 2 tests pass and commit**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/data/ tests/fold/eval/ tests/fold/test_training.py -m "not slow" -v`
  Expected: All pass.
  Commit: `refactor(fold): read self-contained Parquet shards in StructureDataset and fold.eval`

---

### Task 3: Strip Upstream 6B Parity Scaffolding, Dead Model Channels, and Dead Internal Abstractions

**Files:**
- Delete: `src/oplm/fold/fixtures.py`, `tests/fold/test_fixtures.py`, `tests/fold/test_parity.py`, `tests/fold/data/esmfold2_fast_config.json`, `tests/fold/data/esmfold2_fast_head_keys.txt`
- Modify: `src/oplm/fold/esmc.py` (add `# shortcut:` annotation)
- Modify: `src/oplm/fold/configuration_fold.py` (`_VALID_TRIMUL_BACKENDS = ("auto", "reference")`, `max_atoms_per_token: int = 14`, `single_inputs_width = self.inputs_token_width + self.num_res_types`)
- Modify: `src/oplm/fold/trimul.py` (delete `_FusedForwardReferenceBackward`, `trimul_mixed`, `"fused"`, `"fused_forward_reference_backward"`; keep `"auto"` and `"reference"`)
- Modify: `src/oplm/fold/pair.py` (delete `select_rows`, `select_cols`, `token_bond_features`, and `rows`/`cols` params)
- Modify: `src/oplm/fold/lm_shim.py` (delete `rows`/`cols` params)
- Modify: `src/oplm/fold/data/ccd.py` (delete `MOL_TYPE_PROTEIN`, `MOL_TYPE_DNA`, `MOL_TYPE_RNA`, `MOL_TYPE_LIGAND`)
- Modify: `src/oplm/fold/data/featurize.py` & `src/oplm/fold/data/collate.py` (delete `FoldFeatures.mol_type`, `FoldFeatures.token_bonds`, and the adjacent-`UNK` bond loop)
- Modify: `src/oplm/fold/atoms.py` (delete `InputsEmbedder.token_bonds`, `InputsEmbedding.bonds`; set `s_inputs = torch.cat([a.float(), res_oh], dim=-1)`)
- Modify: `src/oplm/fold/confidence.py` (delete `bonds` parameter from `ConfidenceInputEmbedder.forward` and `ConfidenceHead.forward`)
- Modify: `src/oplm/fold/diffusion.py` (`self.coords_linear = nn.Linear(3, config.atom_width, bias=False)` applied directly to `r_noisy.to(inp.c.dtype)`)
- Modify: `src/oplm/fold/trunk.py` (`Recurrence.run` drops `return_states` and returns `Tensor` directly)
- Modify: `src/oplm/fold/modeling_fold.py` (delete `#esmc` branches, `return_intermediates`, `FoldOutput.intermediates`, and `bonds=emb.bonds` pass-throughs)
- Modify: `tests/fold/conftest.py` (remove `fixtures_dir` fixture), `tests/fold/data/test_{featurize,collate}.py`, `tests/fold/test_{configuration,trimul,pair,lm_shim,atoms,trunk,diffusion,confidence,modeling,modeling_train,predict}.py`

**Interfaces:**
- `FoldConfig.single_inputs_width == config.inputs_token_width + config.num_res_types` (`417` at defaults).
- `FoldConfig.max_atoms_per_token == 14` (default).
- `FoldConfig.trimul_backend in ("auto", "reference")`.
- `Recurrence.run(...) -> Tensor` (no tuple return).
- `OplmForFolding.forward(...)` no longer accepts `return_intermediates`; `FoldOutput` has fields `distogram_logits`, `coords`, `confidence`, `s_inputs`, `pair`.
- `InputsEmbedding` has fields `s_inputs`, `z_init`, `relpos`, `atom_features`, `rope` (no `bonds`).
- `ConfidenceHead.forward(...)` and `ConfidenceInputEmbedder.forward(...)` take no `bonds` argument.
- `StructureHead.coords_linear.weight.shape == (config.atom_width, 3)`.

- [ ] **Step 1: Delete parity files and write/update failing unit tests**
  - Delete `src/oplm/fold/fixtures.py`, `tests/fold/test_fixtures.py`, `tests/fold/test_parity.py`, `tests/fold/data/esmfold2_fast_config.json`, `tests/fold/data/esmfold2_fast_head_keys.txt`.
  - Update tests for the new leaner contracts:
    - `test_configuration.py`: assert `cfg.single_inputs_width == 417`, `cfg.max_atoms_per_token == 14`, and `"fused"` / `"fused_forward_reference_backward"` raise `ValueError`.
    - `test_trimul.py`: remove `trimul_mixed` and `"fused"` / `"fused_forward_reference_backward"` test cases; keep `"auto"` and `"reference"` equivalence and chunking tests.
    - `test_pair.py` & `test_lm_shim.py`: remove `select_rows`/`select_cols`/`token_bond_features`/`rows`/`cols` tests.
    - `test_featurize.py` & `test_collate.py`: remove `mol_type` and `token_bonds` / adjacent-`UNK` bond assertions.
    - `test_atoms.py`: assert `out.s_inputs.shape == (1, 8, 417)` and no `token_bonds` parameter.
    - `test_diffusion.py`: assert `head.coords_linear.weight.shape == (cfg.atom_width, 3)`.
    - `test_confidence.py`: remove `bonds=` arguments from all calls.
    - `test_trunk.py`: update `parcae.run(...)` calls to expect a bare `Tensor` (no `return_states`).
    - `test_modeling.py` & `test_modeling_train.py`: remove upstream `esmfold2_fast_head_keys.txt` and `#esmc` and `return_intermediates` tests; add a self-contained `test_inference_chunk_size_matches_unchunked` test (`inference_chunk_size=7` vs `None` on a tiny `OplmForFolding`, matching within `1e-5` on CPU) and verify `save_pretrained` / `from_pretrained` round-trip.

- [ ] **Step 2: Run fold model tests to confirm failure**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/test_configuration.py tests/fold/test_atoms.py tests/fold/test_diffusion.py tests/fold/test_modeling.py -v`
  Expected: FAIL on old widths/signatures (`451 != 417`, `token_bonds`, `return_intermediates`).

- [ ] **Step 3: Implement all Task 3 source cleanups**
  - Add `# shortcut: temporary frozen ESM-C adapter for pre-OPLM smoke/pilot runs; delete (with oplm[esmc]) once OPLM checkpoints take over.` at the top of `src/oplm/fold/esmc.py`.
  - Apply edits to `configuration_fold.py`, `trimul.py`, `pair.py`, `lm_shim.py`, `data/ccd.py`, `data/featurize.py`, `data/collate.py`, `atoms.py`, `trunk.py`, `diffusion.py`, `confidence.py`, `modeling_fold.py`, and remove `fixtures_dir` from `tests/fold/conftest.py`.
  - Check `docs/fold/inference_length_sweep.py` to confirm it calls no removed attributes (it only calls `featurize` + `model(feats, lm_hidden_states=...)`, which remains compatible).

- [ ] **Step 4: Verify all fold model and data tests pass and commit**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/ -k "not test_cli and not evalsets" -m "not slow" -v`
  Expected: All pass.
  Commit: `refactor(fold): drop 6B weight-parity scaffolding, dead channels, and unused trimul/pair paths`

---

### Task 4: Unify Fold Training into `oplm train`, Delete `evalsets/`, and Slim `oplm fold` CLI

**Files:**
- Delete: `src/oplm/fold/evalsets/` (entire package: `__init__.py`, `build.py`, `casp.py`, `chain.py`, `coevolution.py`, `gremlin.py`, `msa.py`, `pdb.py`)
- Delete: `tests/fold/evalsets/` (entire directory)
- Delete: `src/oplm/fold/train.py`
- Modify: `src/oplm/training/trainer.py:271-280` (add lazy `elif cfg.fold is not None:` -> `from oplm.fold.training import FoldTask; self.task = FoldTask()`)
- Modify: `src/oplm/slurm/cli.py:92` (always launch `"oplm.train"` instead of branching on `"oplm.fold.train"`)
- Modify: `src/oplm/fold/training.py` (delete `PeakMemoryCallback` and unused `time` / `TrainerCallback` / `Trainer` imports)
- Modify: `src/oplm/fold/cli.py` (trim from ~840 lines to ~180 lines: keep only `predict`, `eval`, and `compare`)
- Modify: `tests/fold/test_cli.py`, `tests/fold/test_training.py`, `tests/fold/test_training_distributed.py`, `tests/fold/_train_worker.py`, `tests/slurm/test_cli.py`, `tests/test_train_entrypoint.py`

**Interfaces:**
- `Trainer(cfg)` automatically selects `FoldTask()` when `task is None and cfg.fold is not None` (lazy import so MLM runs never import `oplm.fold`).
- `oplm train --config <fold.yaml>` and `accelerate launch -m oplm.train --config <fold.yaml>` run fold training identically to MLM training; `oplm slurm generate` always renders `-m oplm.train`.
- `oplm fold` subcommands are strictly `predict`, `eval`, and `compare`:
  - `oplm fold eval --model <dir> --data <[name=]path> [--data <[name=]path> ...] --out <dir>` parses repeatable `--data` specs (`name=path` or bare `path` whose set name defaults to `Path(spec).stem`) via `load_targets(path, target_set=name, max_length=cap, limit=limit)`.

- [ ] **Step 1: Write failing tests for unified `oplm train`, `slurm`, and slimmed `oplm fold` CLI**
  - `tests/fold/test_training.py`: add `test_trainer_auto_selects_fold_task_when_cfg_fold_set` verifying `Trainer(cfg)` (without explicit `task=FoldTask()`) builds `isinstance(trainer.task, FoldTask)` and runs 1 step cleanly; remove `PeakMemoryCallback` tests if any.
  - `tests/fold/_train_worker.py`: construct `Trainer(cfg)` directly without needing explicit `task=FoldTask()` (or keep `task=FoldTask()` if testing explicit injection—verify `Trainer(cfg)` path is tested).
  - `tests/slurm/test_cli.py`: update the fold-config test to assert `oplm slurm generate` emits `oplm.train` (not `oplm.fold.train`).
  - `tests/test_train_entrypoint.py`: verify `oplm.train` handles fold configs cleanly (no reference to `oplm.fold.train`).
  - `tests/fold/test_cli.py`: remove tests for `bench-kernels`, `make-fixtures`, `measure`, `preprocess`, `eval-sets`, `eval-coevolution`, `train`; test `oplm fold --help` lists only `predict`, `eval`, `compare`; test `oplm fold predict`, `oplm fold eval --data cameo=<path>` and bare `--data <path>`, and `oplm fold compare`.

- [ ] **Step 2: Run targeted tests to confirm failure**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/test_cli.py tests/slurm/test_cli.py tests/fold/test_training.py -k "auto_selects or slurm or fold" -v`
  Expected: FAIL (`Trainer` defaults to `MLMTask`, `slurm` emits `oplm.fold.train`, old CLI options).

- [ ] **Step 3: Delete `evalsets/` & `fold/train.py` and implement unified `Trainer` + slim `cli.py`**
  - Delete `src/oplm/fold/evalsets/`, `tests/fold/evalsets/`, and `src/oplm/fold/train.py`.
  - In `src/oplm/training/trainer.py:274-280`:
    ```python
    if task is not None:
        self.task: TrainTask = task
    elif cfg.distill is not None:
        self.task = DistillMLMTask(cfg.distill)
    elif cfg.fold is not None:
        from oplm.fold.training import FoldTask

        self.task = FoldTask()
    else:
        self.task = MLMTask()
    ```
  - In `src/oplm/slurm/cli.py:92`: replace the conditional with `module = "oplm.train"`.
  - In `src/oplm/fold/training.py`: remove `PeakMemoryCallback` and clean up `__all__` and imports.
  - Rewrite `src/oplm/fold/cli.py`: keep `_load_folder`, `_resolve_model_dir`, `predict`, `eval_` (with repeatable `--data` supporting `name=path` and bare `path`), and `compare`.

- [ ] **Step 4: Verify Task 4 tests pass and commit**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/fold/ tests/slurm/ tests/test_train_entrypoint.py -m "not slow" -v`
  Expected: All pass.
  Commit: `refactor(fold): unify fold training into oplm train, remove evalsets and legacy CLIs`

---

### Task 5: Clean Up Milestone Artifacts, Configs, and Docs; Full Verification

**Files:**
- Delete: `docs/fold/b200-fixtures.sbatch`, `docs/fold/b200-m2b-measure.sbatch`, `docs/fold/b200-m2c-eval.sbatch`, `docs/fold/b200-task7.sbatch`, `docs/fold/bench-kernels-b200.json`, `docs/fold/bench-kernels-b200-compiled-reference.json`, `docs/fold/fold-gpu-tests.xml`, `docs/fold/gpu-tests.log`, `docs/fold/mlm-regression.log`, `docs/fold/mlm-regression.xml`, `docs/fold/pip-freeze.txt`, `docs/fold/status.txt`, `docs/fold/m1/`, `docs/fold/m2/`, `docs/fold/m2a/`, `docs/fold/review-2026-11-17/`, `configs/fold/proof-w128.yaml`
- Keep: `docs/fold/inference_length_sweep.py`, `docs/fold/inference-length-sweep.sbatch`, `docs/fold/inference-memory/`
- Modify: `configs/fold/proof-w256.yaml` (drop `target_set: valid`; update header comments for self-contained Parquet shard paths and unified `oplm train`)
- Modify: `docs/FOLD.md` (rewrite to describe `main` today: lean module tree, `STRUCTURE_SCHEMA` self-contained Parquet contract, unified `oplm train`, `oplm fold predict|eval|compare`, inference memory section, and pinned `https://github.com/brineylab/oplm/blob/70b0daf/...` references for historical M1/M2 evidence)
- Modify: `AGENTS.md` (update `src/oplm/fold/` tree summary—no `evalsets/`, no `OPLM_FOLD_FIXTURES`)
- Modify: `pyproject.toml` (clean up comments pointing to deleted `docs/fold/pip-freeze.txt` / `docs/fold/b200-m2b-measure.sbatch`)
- Modify: `docs/config.md` (update `fold.*` section: `oplm train` runs fold configs, `data.train` entries are self-contained Parquet shard dirs, remove `proof-w128.yaml` / `oplm fold train` / `oplm fold measure` mentions, fix heading anchor links into `FOLD.md`)
- Modify: `docs/data.md` (keep provenance for published `brineylab/oplm-structure-evals` citing pinned commits `c0b5f08` and `843a08c6` via `/blob/` links without referencing live `src/oplm/fold/evalsets/` or fenced `oplm fold eval-sets` commands)
- Modify: `docs/slurm.md` (update `generate` description: always launches `oplm.train`, including fold runs)
- Modify: `docs/testing.md` (update `tests/fold/` and `tests/fixtures/` rows; remove `OPLM_FOLD_FIXTURES` and `test_parity.py`)
- Modify: `docs/training.md` (update `FoldTask` description: selected automatically by `Trainer` when `fold:` is set; launched via `oplm train` / `python -m oplm.train`; update anchor link into `FOLD.md`)
- Modify: `docs/methods/fold.md` (update links from `proof-w128.yaml` / `../fold/m2/README.md` to `configs/fold/proof-w256.yaml` and pinned commit `https://github.com/brineylab/oplm/blob/70b0daf/docs/fold/m2/README.md`)
- Modify: `tests/test_docs.py` (append `"docs/fold/m1"`, `"docs/fold/m2"`, `"docs/fold/review-2026-11-17"`, `"proof-w128"` to `RETIRED`)

- [ ] **Step 1: Delete obsolete milestone artifacts and `proof-w128.yaml`**
  Remove the listed files and directories under `docs/fold/` and `configs/fold/proof-w128.yaml`. Keep `docs/fold/inference_length_sweep.py`, `docs/fold/inference-length-sweep.sbatch`, and `docs/fold/inference-memory/`.

- [ ] **Step 2: Update `configs/fold/proof-w256.yaml` and all documentation files**
  - Update `configs/fold/proof-w256.yaml` so `data.eval.valid` has no `target_set` key and comments point to self-contained Parquet shard paths.
  - Rewrite `docs/FOLD.md` cleanly for the post-Phase-1 architecture, documenting `STRUCTURE_SCHEMA`, `StructureDataset`, `oplm train`, `oplm fold predict|eval|compare`, and linking historical M1/M2 evidence at commit `70b0daf`.
  - Update `AGENTS.md`, `pyproject.toml`, `docs/config.md`, `docs/data.md`, `docs/slurm.md`, `docs/testing.md`, `docs/training.md`, `docs/methods/fold.md`, and `RETIRED` in `tests/test_docs.py`.

- [ ] **Step 3: Run `tests/test_docs.py` and confirm all doc guards pass**
  Run: `HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest tests/test_docs.py -v`
  Expected: `6 passed`.

- [ ] **Step 4: Run full verification suite (fast pytest, ruff check, ruff format, ty check)**
  Run:
  ```bash
  HOME=/tmp PYTHONPATH=$PWD/src /home/bryanbriney/git/oplm/.venv/bin/python -m pytest -m "not slow" -q
  /home/bryanbriney/git/oplm/.venv/bin/ruff check src/ tests/
  /home/bryanbriney/git/oplm/.venv/bin/ruff format --check src/ tests/
  VIRTUAL_ENV=/home/bryanbriney/git/oplm/.venv /home/bryanbriney/git/oplm/.venv/bin/ty check src/
  ```
  Expected: All 4 commands exit 0 with zero errors or warnings. Verify `wc -l src/oplm/fold/**/*.py` reflects the expected ~5,000+ line reduction.

- [ ] **Step 5: Commit Task 5**
  Commit: `docs(fold): update fold docs, configs, and remove superseded milestone artifacts`
