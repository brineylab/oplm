# `oplm.fold` v1 Milestone 3 — All-Atom Inference, Complex Eval, Constraints & Geometric MoE Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete `oplm.fold` v1 with zero-dependency AA+RNA+DNA conformers, all-atom JSON/YAML inference and full periodic-table `write_mmcif`, clash-penalized ranking + `complex_iplddt`, streaming `fold_complex` evaluation (BiSyRMSD, lDDT-PLI, clashes, optional DockQ), trunk `SITE`/`CONTACT` interaction constraints + hinge losses, and native-PyTorch `F.grouped_mm` Geometric MoE with EMA router-bias averaging and DDP bias synchronization.

**Architecture:** Build cleanly on M1's modular `FoldConfig`/factories and M2's all-atom multi-chain pipeline. Keep zero chemistry/eval extras required by core training (standard AA+RNA+DNA live in packaged `reference_conformers.json`; CCD reading uses already-installed `gemmi`; `rdkit` and `DockQ` stay strictly lazy-imported behind `oplm[fold-chem]` and `oplm[fold-eval]`). Store routed MoE experts as a `nn.ModuleList` of 2D linear layers stacked for `F.grouped_mm` on CUDA (eager fp32 fallback on CPU) so existing 2D Muon automatically orthogonalizes every expert independently while the fp32 sigmoid router stays on AdamW. Use PyTorch's public `checkpoint(..., context_fn=...)` API to suppress routing-stat accumulation during activation-checkpoint recomputation.

**Tech Stack:** Python 3.11+, PyTorch 2.10–2.11 (`torch.nn.functional.grouped_mm` on CUDA BF16, CPU eager fallback), NumPy, PyArrow, PyYAML, `gemmi` (existing), optional `rdkit` (`oplm[fold-chem]`) and `DockQ` (`oplm[fold-eval]`), pytest, ruff, ty.

**Spec:** [docs/superpowers/specs/2026-12-23-fold-v1-all-atom-modular-design.md](../../specs/2026-12-23-fold-v1-all-atom-modular-design.md) (§§5.4 Axes 3/5/6, 5.5 item 8, 5.6, 6)

## Global Constraints

- Core training MUST NOT import `rdkit` or `DockQ` (strictly lazy-imported inside `inference_featurize.py` / `complex_eval.py` behind `oplm[fold-chem]` / `oplm[fold-eval]`).
- Clean-room permissive MIT/Apache-2.0 code only; zero AGPL code, zero custom Triton MoE kernels (native `torch.nn.functional.grouped_mm` on CUDA, eager loop on CPU).
- `src/oplm/training/` (`optim.py`, `ema.py`, `trainer.py`) MUST NOT import from `oplm.fold` (use module tags `_is_output_head` / `_ema_average_buffers` and the optional `after_optimizer_step` hook on tasks).
- Preserve Phase 3 memory discipline: `interaction_constraint_rows`, `compute_has_clash`, `compute_complex_iplddt`, and pair-level MoE inference all run row-chunked / tiled with zero held `(B, L, L)` or `(A, A)` allocations.
- Keep `lm_encoder`, `coda_blocks`, `DiffusionConditioning`, `AtomBlock.mlp`, and `ConfidenceHead` strictly dense (non-MoE) even when `pair_ffn_type` / `single_ffn_type` / `diffusion_ffn_type == "moe"`.
- Repo quality gates: `from __future__ import annotations`, Python 3.11+ typing, `pathlib.Path`, `ruff check src/`, `ruff format --check src/`, `ty check src/`, `python -m pytest -m "not slow" -q`, `tests/fold/test_training_distributed.py`, and `tests/test_docs.py` clean.

## Review Focus

1. **Explicit covalent inter-chain bonds vs. steric clashes in `compute_has_clash`:** Covalently linked inter-chain heavy atoms (e.g., glycan–protein, covalent inhibitor, inter-chain disulfide at ~1.4–2.1 Å) sit closer than `r_vdw_i + r_vdw_j - 1.5 Å` and MUST be excluded via `atom_bonds` OR `token_bonds` (never false-flagged as clashes), while an unbonded inter-chain pair at `1.2 Å` MUST flag `has_clash=True` and trigger the `-100.0` penalty in `rank_samples`. *(Pinned in Task 2)*
2. **Activation-checkpoint recomputation & skipped-step safety for MoE routing stats:** Under `gradient_checkpointing_enable()`, `GeometricMoE` executes twice per micro-step (forward + backward recompute). Passing `context_fn=moe_checkpoint_context` MUST suppress routing-stat accumulation during recomputation so counts equal the uncheckpointed pass exactly, and `after_optimizer_step(model, stepped=False)` MUST clear pending counts without shifting `bias_global`/`bias_group`. *(Pinned in Tasks 6 & 7)*
3. **EMA export (`sync_ema_buffers`) preserving `_ema_average_buffers` router biases:** `sync_ema_buffers` copies live buffers to `ema.module` before exporting `hf_ema/`; it MUST skip any buffer listed in its owning module's `_ema_average_buffers` (`bias_global`, `bias_group`) so EMA-averaged router biases are never overwritten by live biases, while still copying untagged buffers (`frequencies`, `phases`, `boundaries`). *(Pinned in Task 6)*
4. **DDP `find_unused_parameters=False` on `mode="none"` `SITE`/`CONTACT` batches:** Half of training complexes draw `mode="none"` (zero active obligations). `InteractionConstraintEmbedder` MUST unconditionally project the all-zero `(B, I, L, 3)` slice inside `InputsEmbedder`'s `map_rows` so `site_proj.weight` and `contact_proj.weight` always enter autograd on every DDP rank, and `interaction_site_loss` / `interaction_contact_loss` MUST return `zero_hook`-connected zeros when no obligations are active. *(Pinned in Task 5)*
5. **Zero-dependency AA+RNA+DNA inference, lazy `rdkit` error, and full periodic-table mmCIF round-trip:** `fold_complex` on Prot–DNA / Prot–RNA recipes MUST succeed with `rdkit` unavailable; SMILES inputs without `rdkit` MUST raise a clear `ImportError` naming `oplm[fold-chem]`; `write_mmcif` MUST round-trip `ATOM` vs `HETATM`, non-CHONS elements (`P`, `ZN`, `MG`, `F`, `CL`), and `_struct_conn` covalent bonds cleanly through `gemmi.read_structure`. *(Pinned in Task 3)*

---

## File Map

| File | Responsibility |
|---|---|
| `src/oplm/fold/data/reference_conformers.json`, `src/oplm/fold/data/ccd.py` | Expand packaged conformers with idealized RNA (`A, G, C, U, UNK_RNA`) and DNA (`DA, DG, DC, DT, UNK_DNA`) templates; NA-aware `center_atom`, `representative_atom`, `frame_atoms` |
| `src/oplm/fold/clash.py` *(new)* | Periodic-table element symbols (`1..118`) + Bondi/Alvarez vdW radii, tiled `compute_has_clash` (bond-excluded, S–S `1.03 Å`), and `compute_complex_iplddt` |
| `src/oplm/fold/confidence.py`, `src/oplm/fold/predict.py`, `src/oplm/fold/eval/monomer.py` | Add `complex_iplddt` & `has_clash` to `ConfidenceOutput`; clash-penalized `rank_samples` (`0.8*iptm + 0.2*ptm - 100*has_clash` using `len(f.chain_ids)`); clash rate in `fold_monomer` |
| `src/oplm/fold/data/inference_featurize.py` *(new)*, `src/oplm/fold/predict.py`, `src/oplm/fold/cli.py`, `pyproject.toml` | JSON/YAML complex recipe specs, zero-dep polymer + `gemmi` CCD + lazy `rdkit` SMILES featurizer, `fold_complex`, full periodic-table `write_mmcif` (`ATOM`/`HETATM`/`_struct_conn`), `oplm fold predict --input`, optional extras `fold-chem`/`fold-eval` |
| `src/oplm/fold/eval/complex_eval.py` *(new)*, `src/oplm/fold/eval/tasks.py`, `src/oplm/fold/cli.py` | Streaming `load_complex_targets`, pure-PyTorch `bisy_rmsd` & `lddt_pli`, clash-penalized joint ligand success, lazy `DockQ` adapter, `@register_eval_task("fold_complex")`, `oplm fold eval --mode complex` |
| `src/oplm/fold/interactions.py` *(new)*, `atoms.py`, `featurize.py`, `collate.py`, `losses.py`, `modeling_fold.py`, `training.py`, `configuration_fold.py`, `config.py` | Sparse `InteractionConstraints`, row-chunked `interaction_constraint_rows`, zero-init `InteractionConstraintEmbedder`, `sample_interaction_constraints`, fp32 `interaction_site_loss` & `interaction_contact_loss`, additive `init_from` for `interaction_constraints_enabled` |
| `src/oplm/fold/moe.py` *(new)*, `src/oplm/training/ema.py`, `src/oplm/training/trainer.py` | Native-PyTorch `F.grouped_mm` `GeometricMoE` (2D `nn.ModuleList` experts, fp32 sigmoid router, 1D/2D modality groups, Shannon diversity floor, `moe_checkpoint_context`, DDP `all_reduce` bias updater), `_ema_average_buffers` EMA buffer averaging, `after_optimizer_step` trainer hook |
| `src/oplm/fold/configuration_fold.py`, `ffn.py`, `trunk.py`, `diffusion.py`, `confidence.py`, `modeling_fold.py`, `training.py` | Wire `"moe"` FFN option + `moe_*` config knobs into `folding_trunk` & `DiffusionTransformer` (strictly keeping `lm_encoder`/`coda`/`DiffusionConditioning`/`AtomBlock`/`ConfidenceHead` dense), wire `FoldTask.after_optimizer_step`, add non-shape MoE bias hyperparams to `_STAGE_MUTABLE_FIELDS` |
| `docs/FOLD.md`, `docs/config.md`, `docs/evaluation.md` | Document all-atom inference, `fold_complex` eval, `SITE`/`CONTACT` constraints, Geometric MoE, and all new config/CLI options |

---

### Task 1: Expanded AA+RNA+DNA `reference_conformers.json` & Nucleic-Acid `ResidueTemplate` Properties

**Files:**
- Modify: `src/oplm/fold/data/reference_conformers.json`
- Modify: `src/oplm/fold/data/ccd.py`
- Modify: `tests/fold/data/test_ccd.py`

**Interfaces:**
- Consumes (M1): `RNA_RES_TYPES`, `DNA_RES_TYPES`, `PROTEIN_RES_TYPES`, `RES_TYPE_TO_CODE` (`src/oplm/fold/data/vocab.py`), `token_frames` (`src/oplm/fold/losses.py`).
- Produces (`src/oplm/fold/data/ccd.py` & `reference_conformers.json`):
  - `ReferenceConformers.load()` contains all 31 canonical codes: 20 AA + `UNK` (unchanged verbatim), 4 RNA (`A`, `G`, `C`, `U`) + `UNK_RNA`, 4 DNA (`DA`, `DG`, `DC`, `DT`) + `UNK_DNA`.
  - `ResidueTemplate.center_atom -> int`: `"CA"` if present, else `"C1'"`.
  - `ResidueTemplate.representative_atom -> int`: `"CB"` if present; else `"CA"` if present; else `"C4"` for purines (`A`, `G`, `DA`, `DG`), `"C2"` for pyrimidines (`C`, `U`, `DC`, `DT`), else `center_atom` (`"C1'"` for `UNK_RNA`/`UNK_DNA`).
  - `ResidueTemplate.frame_atoms -> tuple[int, int, int]`: `(N, CA, C)` for protein templates, `(C1', C3', C4')` for nucleic-acid templates.

- [ ] **Step 1: Write failing tests for RNA/DNA conformer templates, atom counts, centering, representative/center/frame atoms, and valid non-collinear frames**

```python
# tests/fold/data/test_ccd.py
def test_reference_conformers_include_rna_dna_with_valid_frames():
    table = ReferenceConformers.load()
    expected_na = {
        "A": (22, "C1'", "C4"),
        "G": (23, "C1'", "C4"),
        "C": (20, "C1'", "C2"),
        "U": (20, "C1'", "C2"),
        "UNK_RNA": (12, "C1'", "C1'"),
        "DA": (21, "C1'", "C4"),
        "DG": (22, "C1'", "C4"),
        "DC": (19, "C1'", "C2"),
        "DT": (20, "C1'", "C2"),
        "UNK_DNA": (11, "C1'", "C1'"),
    }
    for code, (n_atoms, center_name, rep_name) in expected_na.items():
        tmpl = table[code]
        assert tmpl.num_atoms == n_atoms <= 24
        assert tmpl.atoms[tmpl.center_atom] == center_name
        assert tmpl.atoms[tmpl.representative_atom] == rep_name
        assert tuple(tmpl.atoms[i] for i in tmpl.frame_atoms) == ("C1'", "C3'", "C4'")
        torch.testing.assert_close(tmpl.positions.mean(dim=0), torch.zeros(3), atol=1e-5, rtol=0)
        # Non-collinear frame passes token_frames() validation
        fidx = torch.tensor([[list(tmpl.frame_atoms)]], dtype=torch.long)
        _, _, ok = token_frames(
            tmpl.positions.unsqueeze(0),
            fidx,
            torch.ones((1, n_atoms), dtype=torch.bool),
            torch.ones((1, 1), dtype=torch.bool),
        )
        assert bool(ok.item())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/data/test_ccd.py -q`
Expected: FAIL (`KeyError: 'A'`).

- [ ] **Step 3: Add idealized RNA/DNA nucleotide templates to `src/oplm/fold/data/reference_conformers.json` and update `ResidueTemplate` in `src/oplm/fold/data/ccd.py`**

- Preserve all 21 existing protein entries (`ALA`..`VAL`, `UNK`) byte-for-byte in `reference_conformers.json`.
- Add chemically realistic, centered 3D idealized heavy-atom templates for `A`, `G`, `C`, `U`, `UNK_RNA`, `DA`, `DG`, `DC`, `DT`, `UNK_DNA` (standard PDB nucleotide atom names `P, OP1, OP2, O5', C5', C4', O4', C3', O3', C2', [O2' for RNA], C1'` + planar purine/pyrimidine ring heavy atoms; realistic bond lengths 1.32–1.61 Å, valid ring geometry, elements `P=15, O=8, C=6, N=7`, charges `0`).
- Update `ResidueTemplate.center_atom`, `representative_atom`, and add `frame_atoms` property in `src/oplm/fold/data/ccd.py`; re-export `DNA_RES_TYPES`, `RNA_RES_TYPES`, `UNK_DNA_RES_TYPE`, `UNK_RNA_RES_TYPE`, `MolType` if helpful.

- [ ] **Step 4: Run CCD & fold data tests, lint, format, and type check**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/data/ -q && .venv/bin/ruff check src/ tests/fold/ && .venv/bin/ty check src/`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/data/reference_conformers.json src/oplm/fold/data/ccd.py tests/fold/data/test_ccd.py
git commit -m "feat(fold): add idealized RNA and DNA nucleotide templates to reference_conformers.json"
```

---

### Task 2: Pure-PyTorch Clash Detection (`clash.py`), `complex_iplddt`, Clash-Penalized Ranking & `fold_monomer` Clash Rate

**Files:**
- Create: `src/oplm/fold/clash.py`
- Modify: `src/oplm/fold/confidence.py`
- Modify: `src/oplm/fold/modeling_fold.py`
- Modify: `src/oplm/fold/predict.py`
- Modify: `src/oplm/fold/eval/monomer.py`
- Create: `tests/fold/test_clash.py`
- Modify: `tests/fold/test_confidence.py`, `tests/fold/test_predict.py`, `tests/fold/eval/test_monomer.py`

**Interfaces:**
- Consumes (M1–M2): `interface_atom_mask` (`oplm.fold.losses`), `fp32_autocast_off`, `FoldFeatures` (`ref_element`, `token_bonds_*`), `ConfidenceOutput`.
- Produces:
  - `src/oplm/fold/clash.py`:
    - `ELEMENT_SYMBOLS: tuple[str, ...]` (index `0 = "X"`, `1..118 = "H".."OG"` full periodic table) and `element_symbol(atomic_number: int) -> str`.
    - `VDW_RADII: tuple[float, ...]` (length `128`, standard Bondi/Alvarez vdW radii in Å, default `1.70`).
    - `compute_has_clash(coords, asym_id, atom_to_token, atom_mask, ref_element, *, token_bonds_src=None, token_bonds_dst=None, token_bonds_mask=None, atom_bonds_src=None, atom_bonds_dst=None, atom_bonds_mask=None, overlap_tolerance=1.5, ss_min_dist=1.03, tile=1024) -> Tensor` `(N,) bool`: tiled inter-chain heavy-atom clash detector (`asym_i != asym_j`, `elem > 1`, `d < r_i + r_j - overlap_tolerance` or `d < ss_min_dist` for S–S `16–16`, excluding any pair bonded in `atom_bonds` OR whose tokens are connected in `token_bonds`). Monomers short-circuit to all-`False`.
    - `compute_complex_iplddt(plddt_per_atom, coords, asym_id, atom_to_token, atom_mask, *, cutoff=10.0, tile=1024) -> Tensor` `(N,) float32`: mean `plddt_per_atom` over inter-chain interface atoms (`< cutoff` Å; `0.0` for monomers / zero interface atoms).
  - `ConfidenceOutput` (`src/oplm/fold/confidence.py`): adds `complex_iplddt: Tensor` `(N,)` and `has_clash: Tensor` `(N,) bool`. `ConfidenceHead.forward` accepts optional `ref_element`, `token_bonds_src/dst/mask`, `atom_bonds_src/dst/mask` (all defaulting to `None`, falling back to `has_clash=False` when `ref_element is None` so existing unit tests stay compatible); `OplmForFolding` passes `f.ref_element` and `f.token_bonds_*` cleanly!
  - `rank_samples(output: FoldOutput, num_chains: int) -> Tensor` (`src/oplm/fold/predict.py`): `0.8 * iptm + 0.2 * ptm - 100.0 * has_clash` for `num_chains > 1`, `ptm - 100.0 * has_clash` for `num_chains <= 1`; `fold()` passes `len(f.chain_ids)` instead of `f.num_chains` (fixing M1 deferred minor!).
  - `TargetScore` & `summarize` (`src/oplm/fold/eval/monomer.py`): adds `has_clash: bool = False` (or `float = 0.0` matching `_CASTS` CSV round-trip) and `clash_rate` in `summarize` (preserving existing `METRICS` and CSV round-trip!).

- [ ] **Step 1: Write failing tests for `compute_has_clash` (inter-chain clashes, S–S `1.03 Å`, explicit covalent bond exclusion), `compute_complex_iplddt`, clash-penalized `rank_samples`, and `ConfidenceOutput` fields**

```python
# tests/fold/test_clash.py
def test_compute_has_clash_flags_unbonded_clashes_and_excludes_covalent_bonds():
    # Review Focus #1:
    # 1) Unbonded C-C across chains at 1.2 Å (< 1.7 + 1.7 - 1.5 = 1.9 Å) -> has_clash=True
    # 2) Same pair listed in atom_bonds OR token_bonds -> has_clash=False!
    # 3) Inter-chain S-S at 1.95 Å (> 1.03 Å) -> has_clash=False; at 0.95 Å -> has_clash=True
    # 4) Monomer (single asym_id) with close atoms -> has_clash=False
    ...

# tests/fold/test_predict.py
def test_rank_samples_penalizes_clashes_and_uses_08_iptm_02_ptm():
    # Sample 0 has iptm=0.9, ptm=0.9, has_clash=True -> score -99.1
    # Sample 1 has iptm=0.4, ptm=0.5, has_clash=False -> score +0.42 -> ranks first!
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_clash.py tests/fold/test_predict.py tests/fold/test_confidence.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'oplm.fold.clash'`).

- [ ] **Step 3: Implement `src/oplm/fold/clash.py` and wire into `confidence.py`, `modeling_fold.py`, `predict.py`, and `eval/monomer.py`**

- In `clash.py`: implement full periodic table `ELEMENT_SYMBOLS` (`1..118`) and `VDW_RADII` (`1..118`, default `1.70`), tiled `compute_has_clash` under `fp32_autocast_off` + `torch.no_grad()`, and `compute_complex_iplddt` reusing `interface_atom_mask`.
- In `confidence.py` & `modeling_fold.py`: compute `complex_iplddt` and `has_clash` in `ConfidenceHead._score`, pass `ref_element=f.ref_element`, `token_bonds_src=f.token_bonds_src`, `token_bonds_dst=f.token_bonds_dst`, `token_bonds_mask=f.token_bonds_mask` from `OplmForFolding` (eval & train).
- In `predict.py`: update `rank_samples` to `0.8 * iptm + 0.2 * ptm - 100.0 * has_clash.float()` for `num_chains > 1` (`ptm - 100.0 * has_clash.float()` for `num_chains <= 1`), pass `len(f.chain_ids)` to `rank_samples` in `fold()`, and expose `has_clash: bool = False`, `complex_iplddt: float = 0.0`, `ranking_score: float = 0.0` on `FoldResult`.
- In `eval/monomer.py`: record `has_clash` (0.0/1.0 or bool) on `TargetScore` and `clash_rate` in `summarize()` (updating `test_monomer.py` if needed while keeping existing CSV round-trip and `compare_scores` intact).

- [ ] **Step 4: Run tests, lint, format, and type check**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/ -m "not slow" -q && .venv/bin/ruff check src/ tests/fold/ && .venv/bin/ty check src/`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/clash.py src/oplm/fold/confidence.py src/oplm/fold/modeling_fold.py src/oplm/fold/predict.py src/oplm/fold/eval/monomer.py tests/fold/test_clash.py tests/fold/test_confidence.py tests/fold/test_predict.py tests/fold/eval/test_monomer.py
git commit -m "feat(fold): add pure-PyTorch clash detection, complex_iplddt, and clash-penalized ranking"
```

---

### Task 3: All-Atom Inference Featurizer (`inference_featurize.py`), `fold_complex`, Full Periodic-Table `write_mmcif`, and `--input` CLI

**Files:**
- Modify: `pyproject.toml` (add optional extras `fold-chem` and `fold-eval`)
- Create: `src/oplm/fold/data/inference_featurize.py`
- Modify: `src/oplm/fold/predict.py`
- Modify: `src/oplm/fold/cli.py`
- Create: `tests/fold/data/test_inference_featurize.py`
- Modify: `tests/fold/test_predict.py`, `tests/fold/test_cli.py`

**Interfaces:**
- Consumes (Tasks 1–2): `ReferenceConformers`, `MolType`, `PROTEIN_RES_TYPES`, `RNA_RES_TYPES`, `DNA_RES_TYPES`, `encode_atom_name`, `element_symbol`, `FoldFeatures`, `OplmForFolding`, `rank_samples`.
- Produces:
  - `src/oplm/fold/data/inference_featurize.py`:
    - Recipe dataclasses: `ModificationSpec(position: int, ccd: str)`, `PolymerSpec(chain_id: str, mol_type: Literal["protein", "dna", "rna"], sequence: str, copies: int = 1, modifications: tuple[ModificationSpec, ...] = ())`, `LigandSpec(chain_id: str, smiles: str | None = None, ccd: str | None = None, copies: int = 1)`, `BondSpec(chain_a: str, res_a: int, atom_a: str, chain_b: str, res_b: int, atom_b: str)`, `ComplexSpec(polymers: tuple[PolymerSpec, ...] = (), ligands: tuple[LigandSpec, ...] = (), bonds: tuple[BondSpec, ...] = ())`. (`SiteSpec`/`ContactSpec` parsing on `ComplexSpec` is added cleanly in Task 5 alongside `interactions.py`.)
    - `load_complex_spec(path: str | Path) -> ComplexSpec`: parses `.json`, `.yaml`, `.yml` cleanly with clear validation errors.
    - `InferenceComplex`: holds `features: FoldFeatures`, `chain_ids: list[str]`, `chain_mol_types: list[int]`, `sequences: list[str]`, `atom_names: list[str]`, `atom_elements: list[int]`, `atom_residue_names: list[str]`, `atom_residue_index: Tensor`, `atom_chain_index: Tensor`, `atom_is_hetatm: list[bool]`, `explicit_bonds: list[tuple[int, int]]`.
    - `featurize_inference_complex(spec: ComplexSpec, *, conformers: ReferenceConformers | None = None, ccd_path: str | Path | None = None, pad_tokens_to: int | None = None, atom_pad_multiple: int = 32) -> InferenceComplex`:
      - Standard AA/RNA/DNA chains: zero external chemistry deps (uses `ReferenceConformers.load()`).
      - CCD ligands / ions / glycans / modified residues: reads `_chem_comp_atom` idealized coords + `_chem_comp_bond` from `ccd_path` via `gemmi` (already installed!), falling back to lazy `rdkit` only if idealized coords are absent; raises clear `ValueError`/`FileNotFoundError` if `ccd_path` is missing for a CCD code not in `reference_conformers.json`.
      - SMILES ligands: lazy-imports `rdkit.Chem` + `AllChem.ETKDGv3()`; raises `ImportError("SMILES inference requires rdkit; install with `pip install 'oplm[fold-chem]'`")` when `rdkit` is unavailable.
      - Modified polymer residues: atom-tokenized (`token_atom_count=1`), shared `ref_space_uid`, retains parent polymer `mol_type`, `res_type=UNK`/`UNK_RNA`/`UNK_DNA`, protein `lm_positions = res_idx + 1`, plus covalent bonds to adjacent polymer residues (`C` -> `N` / `O3'` -> `P`) added to `token_bonds`!
      - Explicit covalent bonds (cyclic peptides, disulfides, polymer–ligand/glycan linkages): added to both `features.token_bonds_{src,dst,mask}` and `explicit_bonds`!
  - `fold_complex(model, spec_or_path, *, lm_hidden_states=None, num_samples=1, num_loops=None, num_steps=None, seed=None, pad_to_multiple=None, ccd_path=None) -> FoldResult` (`src/oplm/fold/predict.py`).
  - `write_mmcif(result: FoldResult, path: Path, *, name: str = "pred") -> Path`: uses full periodic table `element_symbol`, sets `het_flag = "H"` vs `"A"` from `atom_is_hetatm`, sets up entities via `gemmi`, and writes `gemmi.Connection` (`_struct_conn` `covale`) for every bond in `result.explicit_bonds`!
  - `oplm fold predict`: accepts EITHER positional `chains` OR `--input <recipe.json|yaml>` (plus optional `--ccd <path>`).

- [ ] **Step 1: Write failing tests for zero-dep Prot–DNA/RNA, `gemmi` CCD ligand/ion/glycoprotein/modified-residue/cyclic-peptide featurization, missing-`rdkit` SMILES error + mocked-`rdkit` SMILES path, `fold_complex`, and `write_mmcif` `gemmi` round-trip**

```python
# tests/fold/data/test_inference_featurize.py
def test_prot_dna_rna_recipe_needs_no_rdkit(monkeypatch):
    # Review Focus #5: block rdkit import -> Prot + DNA + RNA recipe featurizes cleanly!
    ...

def test_smiles_without_rdkit_raises_clear_install_error(monkeypatch):
    # Review Focus #5: SMILES recipe with rdkit blocked -> ImportError mentioning oplm[fold-chem]
    ...

def test_ccd_gemmi_glycoprotein_cyclic_peptide_and_ion_round_trip(tmp_path):
    # Minimal local CCD .cif with NAG, ZN, SEP -> glycoprotein (ASN ND2 - NAG C1 bond),
    # cyclic peptide (head-to-tail C-N bond), modified residue SEP, and ZN ion:
    # verify token_bonds, ref_space_uid, lm_positions on SEP, fold_complex(), and write_mmcif()
    # round-tripping ATOM/HETATM, ZN/P elements, and _struct_conn via gemmi.read_structure!
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/data/test_inference_featurize.py tests/fold/test_predict.py tests/fold/test_cli.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'oplm.fold.data.inference_featurize'`).

- [ ] **Step 3: Implement `inference_featurize.py`, upgrade `predict.py` (`fold_complex`, full periodic-table `write_mmcif`), extend `cli.py` (`--input`, `--ccd`), and add `fold-chem`/`fold-eval` extras in `pyproject.toml`**

- Keep `FoldResult` backward-compatible (new fields `atom_is_hetatm`, `atom_residue_names`, `chain_mol_types`, `explicit_bonds` default cleanly so `fold()` and existing tests work unchanged).
- In `write_mmcif`, group atoms by `(atom_chain_index[i], atom_residue_index[i])` using `atom_residue_names[i]` and `atom_is_hetatm[i]` (NOT `len(residues)` into `result.residue_names`, which broke for multi-token ligands/modified residues where multiple tokens share one `(chain, residue_index)`!!), and emit `gemmi.Connection` records with `ConnectionType.Covale` for every `(a_idx, b_idx)` in `result.explicit_bonds`!
- In `cli.py::predict`, reject passing both `chains` and `--input`, or neither, with `typer.BadParameter`.

- [ ] **Step 4: Run inference, predict, CLI, lint, format, and type check**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/ -m "not slow" -q && .venv/bin/ruff check src/ tests/fold/ && .venv/bin/ty check src/`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/oplm/fold/data/inference_featurize.py src/oplm/fold/predict.py src/oplm/fold/cli.py tests/fold/data/test_inference_featurize.py tests/fold/test_predict.py tests/fold/test_cli.py
git commit -m "feat(fold): add all-atom JSON/YAML inference, fold_complex, and full periodic-table write_mmcif"
```

---

### Task 4: Complex & All-Atom Evaluation (`complex_eval.py`, `fold_complex` Eval Task, and `oplm fold eval --mode complex`)

**Files:**
- Create: `src/oplm/fold/eval/complex_eval.py`
- Modify: `src/oplm/fold/eval/tasks.py`
- Modify: `src/oplm/fold/eval/__init__.py`
- Modify: `src/oplm/fold/cli.py`
- Create: `tests/fold/eval/test_complex_eval.py`
- Modify: `tests/fold/eval/test_tasks.py`, `tests/fold/test_cli.py`

**Interfaces:**
- Consumes (Tasks 1–3): `MolecularComplex`, `table_row_to_complex`, `featurize_complex`, `compute_has_clash`, `rank_samples`, `write_mmcif`, `OplmForFolding`, `register_eval_task`.
- Produces:
  - `src/oplm/fold/eval/complex_eval.py`:
    - `ComplexEvalTarget`: holds `target_set`, `entry_id`, `complex: MolecularComplex` (copied writable arrays — zero pinned Arrow buffers).
    - `load_complex_targets(path, *, target_set=None, max_tokens=None, limit=None) -> tuple[list[ComplexEvalTarget], TargetCoverage]`: two-pass streaming loader over `STRUCTURE_SCHEMA` v2 shards (Pass 1 reads `["id", "token_res_type"]` only after footer schema validation; Pass 2 reads only selected row groups).
    - `bisy_rmsd(pred_coords, ref_coords, ref_resolved, pocket_mask, ligand_atoms, *, sym_perms=None) -> float`: Kabsch-aligns predicted pocket atoms (`< 10.0 Å` from ligand in reference) onto reference pocket, returns minimum ligand heavy-atom RMSD over `sym_perms` automorphisms (or identity if `None`).
    - `lddt_pli(pred_coords, ref_coords, ref_resolved, polymer_mask, ligand_atoms, *, cutoff=6.0, sym_perms=None) -> float`: protein/NA–ligand interface lDDT over reference polymer–ligand heavy-atom pairs `< cutoff` Å (`0.5, 1, 2, 4 Å`), maximized over `sym_perms`.
    - `score_dockq_polymer(pred_cif: Path, ref_cif: Path) -> float | None`: lazy-imports `DockQ` (returns `None` if `DockQ` not installed rather than crashing ligand/clash scoring).
    - `ComplexScore`: per-target row with `status`, `error`, `seconds`, `num_chains`, `num_tokens`, `ptm`, `iptm`, `plddt`, `complex_iplddt`, `has_clash`, `bisy_rmsd`, `lddt_pli`, `ligand_success` (`bisy_rmsd < 2.0 and lddt_pli > 0.8 and not has_clash`), `dockq`, `dockq_success` (`dockq >= 0.23`), `dockq_clash_free_success` (`dockq >= 0.23 and not has_clash`), plus `oracle_*` best-across-samples counterparts when `num_samples > 1`.
    - `score_complex_target(model, target, settings) -> ComplexScore` (folds directly from `featurize_complex(target.complex).features` so evaluation works on ANY pre-tokenized all-atom complex with zero `rdkit` requirement!), `summarize_complex_scores`, `write_complex_scores`, `read_complex_scores`.
  - `@register_eval_task("fold_complex")` (`FoldComplexTask`, `FoldComplexTaskConfig`) in `src/oplm/fold/eval/tasks.py`.
  - `oplm fold eval --mode monomer|complex` in `src/oplm/fold/cli.py`.

- [ ] **Step 1: Write failing tests for streaming `load_complex_targets`, `bisy_rmsd` (with ligand symmetry), `lddt_pli`, clash-penalized joint ligand success, mocked `DockQ`, `FoldComplexTask` registry, and `oplm fold eval --mode complex`**

```python
# tests/fold/eval/test_complex_eval.py
def test_bisy_rmsd_and_lddt_pli_respect_ligand_automorphisms():
    # Rigidly rotated + ligand-automorphism-swapped prediction -> bisy_rmsd ~ 0.0, lddt_pli ~ 1.0!
    # Unswapped distorted ligand -> bisy_rmsd > 2.0, ligand_success=False.
    ...

def test_score_complex_target_and_fold_complex_eval_task_end_to_end(tmp_path):
    # Build v2 Parquet with protein+ligand+sym_atom_groups -> load_complex_targets streams without
    # pq.read_table -> FoldComplexTask evaluates and returns finite metrics + clash_rate!
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/eval/test_complex_eval.py tests/fold/eval/test_tasks.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'oplm.fold.eval.complex_eval'`).

- [ ] **Step 3: Implement `complex_eval.py`, register `fold_complex` in `eval/tasks.py`, and add `--mode` to `oplm fold eval` in `cli.py`**

- Ensure `score_complex_target` folds directly from `featurize_complex(target.complex, pad_tokens_to=pad_to).features` so zero `rdkit` / CCD files are needed to evaluate any v2 all-atom Parquet complex!
- Compute both Top-1 (selected by clash-penalized `rank_samples`) and Oracle (best across `num_samples`) metrics cleanly.

- [ ] **Step 4: Run eval & CLI tests, lint, format, and type check**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/eval/ tests/fold/test_cli.py -q && .venv/bin/ruff check src/ tests/fold/ && .venv/bin/ty check src/`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/eval/complex_eval.py src/oplm/fold/eval/tasks.py src/oplm/fold/eval/__init__.py src/oplm/fold/cli.py tests/fold/eval/test_complex_eval.py tests/fold/eval/test_tasks.py tests/fold/test_cli.py
git commit -m "feat(fold): add streaming fold_complex evaluation with BiSyRMSD, lDDT-PLI, and clash metrics"
```

---

### Task 5: Trunk `SITE` / `CONTACT` Interaction Constraints & Hinge Losses (`interactions.py`)

**Files:**
- Create: `src/oplm/fold/interactions.py`
- Modify: `src/oplm/fold/configuration_fold.py`, `src/oplm/config.py`
- Modify: `src/oplm/fold/data/featurize.py`, `src/oplm/fold/data/collate.py`, `src/oplm/fold/data/inference_featurize.py`
- Modify: `src/oplm/fold/atoms.py`, `src/oplm/fold/losses.py`, `src/oplm/fold/modeling_fold.py`, `src/oplm/fold/training.py`
- Create: `tests/fold/test_interactions.py`
- Modify: `tests/fold/test_training.py`

**Interfaces:**
- Consumes (Tasks 1–4): `FoldConfig`, `FoldRunConfig`, `FoldFeatures`, `InputsEmbedder`, `map_rows`, `fp32_autocast_off`, `OplmForFolding`, `load_initial_head`.
- Produces:
  - `src/oplm/fold/interactions.py`:
    - `InteractionConstraints` dataclass: `site_src_tokens: Tensor (B, S_site)` long, `site_partner_asym: Tensor (B, S_site)` long, `site_mask: Tensor (B, S_site)` bool, `site_group_id: Tensor (B, S_site)` long (grouping multiple tokens of the same residue/ligand source so `L_SITE` takes `min` over all atoms of that obligation!), `contact_tok_a: Tensor (B, S_c)` long, `contact_tok_b: Tensor (B, S_c)` long, `contact_mask: Tensor (B, S_c)` bool — with `.to()` and `.pin_memory()`.
    - `interaction_constraint_rows(constraints: InteractionConstraints | None, asym_id: Tensor, n_tokens: int, row_slice: slice) -> Tensor` `(B, I, n_tokens, 3)` float32: `[SITE_forward, SITE_transpose, CONTACT_symmetric]`, strictly block-local (zero `(B, L, L)` allocation!).
    - `InteractionConstraintEmbedder(pair_width: int)`: bias-free zero-init `site_proj = nn.Linear(2, pair_width, bias=False)` and `contact_proj = nn.Linear(1, pair_width, bias=False)` (both tagged `_init_zero = True`); `project_rows(rows_3ch) -> Tensor (B, I, L, pair_width)` called unconditionally inside `InputsEmbedder`'s `map_rows` when `config.interaction_constraints_enabled` is `True` (DDP-safe even on `mode="none"` batches!).
    - `sample_interaction_constraints(coords, resolved, asym_id, residue_index, mol_type, atom_to_token, token_mask, *, none_prob=0.5, single_site_prob=0.2, random_site_prob=0.2, contact_prob=0.1, cutoff=4.5, generator=None) -> InteractionConstraints`: discovers inter-chain heavy-atom contacts `<= cutoff` Å (tiled, under `no_grad`), draws mutually exclusive mode per complex, returns batched `InteractionConstraints`.
    - `interaction_site_loss(pred, atom_mask, atom_to_token, asym_id, constraints, *, cutoff=4.5) -> Tensor (N,)`: fp32 `mean(relu(d_min - 4.5) / 4.5)` over active `SITE` obligations (connected zero via `zero_hook` when none active).
    - `interaction_contact_loss(pred, atom_mask, atom_to_token, constraints, *, cutoff=4.5) -> Tensor (N,)`: fp32 `mean(relu(d_min - 4.5))` over active `CONTACT` obligations (connected zero via `zero_hook` when none active).
  - `FoldConfig.interaction_constraints_enabled: bool = False`.
  - `FoldRunConfig` (`src/oplm/config.py`): `loss_interaction_site: float = 0.0`, `loss_interaction_contact: float = 0.0`, `interaction_none_prob: float = 0.5`, `interaction_single_site_prob: float = 0.2`, `interaction_random_site_prob: float = 0.2`, `interaction_contact_prob: float = 0.1` (validated non-negative finite & summing to `1.0`).
  - `LossWeights` (`losses.py`): adds `interaction_site: float = 0.0`, `interaction_contact: float = 0.0`; `TrainSettings` (`modeling_fold.py`): adds `interaction_none_prob`, `interaction_single_site_prob`, `interaction_random_site_prob`, `interaction_contact_prob`, wired from `FoldRunConfig` in `FoldTask.build_model`.
  - `FoldFeatures.interactions: InteractionConstraints | None = None` (default `None` so existing `FoldFeatures(...)` callers stay untouched; collated when any example carries constraints; `SiteSpec`/`ContactSpec` added to `ComplexSpec` and converted into `FoldFeatures.interactions` in `inference_featurize.py`).
  - `load_initial_head`: permits additive `interaction_constraints_enabled: False -> True` with missing prefix `"input_embedder.interaction_embedder."` (freshly zero-initialized!).

- [ ] **Step 1: Write failing tests for block-local `interaction_constraint_rows` parity, `sample_interaction_constraints`, `interaction_site_loss` & `interaction_contact_loss`, DDP-safe `mode="none"` grad flow, and additive `init_from`**

```python
# tests/fold/test_interactions.py
def test_interaction_constraint_rows_block_local_matches_full_and_preserves_zero_init():
    # 1) Chunked row_slice matches slice(None) across SITE_forward, SITE_transpose, CONTACT_symmetric
    # 2) At init (site_proj == 0, contact_proj == 0), enabling interaction_constraints matches disabled bitwise
    ...

def test_interaction_hinge_losses_and_ddp_mode_none_grad_connection():
    # Review Focus #4:
    # 1) d_min = 9.0 Å -> L_SITE == 1.0, L_CONTACT == 4.5; d_min = 3.5 Å -> both 0.0
    # 2) mode="none" batch still produces non-None zero grads on site_proj.weight & contact_proj.weight!
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_interactions.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'oplm.fold.interactions'`).

- [ ] **Step 3: Implement `src/oplm/fold/interactions.py` and wire config, `InputsEmbedder`, `OplmForFolding`, `FoldTask`, `load_initial_head`, and `inference_featurize.py`**

- Inside `OplmForFolding.forward()` (BEFORE `self.input_embedder(f, ...)`): when `targets is not None` and `cfg.interaction_constraints_enabled` and `f.interactions is None`, move `targets` to `self.device`, sample `constraints = sample_interaction_constraints(...)` using `train or TrainSettings()` probabilities, and attach `f = replace(f, interactions=constraints)` so both `input_embedder` and `_train_branch` consume the exact same `InteractionConstraints`.
- Inside `OplmForFolding._train_branch`: evaluate `interaction_site_loss` & `interaction_contact_loss` unweighted on denoised `x_den` (logging `metrics["interaction_site"]` and `metrics["interaction_contact"]` and adding `w.interaction_site * site_term + w.interaction_contact * contact_term` to `loss`).
- Tag `site_proj` and `contact_proj` with `_init_zero = True` (and verify `OplmFoldPreTrainedModel._init_weights` preserves them at zero!).

- [ ] **Step 4: Run interaction, modeling, training, lint, format, and type check**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_interactions.py tests/fold/ -m "not slow" -q && .venv/bin/ruff check src/ tests/fold/ && .venv/bin/ty check src/`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/interactions.py src/oplm/fold/configuration_fold.py src/oplm/config.py src/oplm/fold/data/featurize.py src/oplm/fold/data/collate.py src/oplm/fold/data/inference_featurize.py src/oplm/fold/atoms.py src/oplm/fold/losses.py src/oplm/fold/modeling_fold.py src/oplm/fold/training.py tests/fold/test_interactions.py tests/fold/test_training.py
git commit -m "feat(fold): add trunk SITE/CONTACT interaction constraints and hinge losses"
```

---

### Task 6: Native-PyTorch `F.grouped_mm` Geometric MoE (`moe.py`) & EMA Router-Bias Buffers (`ema.py`, `trainer.py`)

**Files:**
- Create: `src/oplm/fold/moe.py`
- Modify: `src/oplm/training/ema.py`
- Modify: `src/oplm/training/trainer.py`
- Create: `tests/fold/test_moe.py`
- Modify: `tests/training/test_ema.py`

**Interfaces:**
- Consumes (M1–M2): `GatedMLP`, `make_fold_norm` (`oplm.fold.ffn`), `MolType` (`oplm.fold.data.vocab`), `AveragedModel` (`torch.optim.swa_utils`).
- Produces:
  - `src/oplm/fold/moe.py`:
    - `moe_checkpoint_context() -> tuple[AbstractContextManager[None], AbstractContextManager[None]]`: public PyTorch `checkpoint(..., use_reentrant=False, context_fn=moe_checkpoint_context)` helper returning `(nullcontext(), _RecomputeGuard())` so routing-stat accumulation is suppressed during backward activation-checkpoint recomputation.
    - `modality_1d_groups(mol_type: Tensor) -> Tensor` `(B, L)` long in `0..3`.
    - `modality_2d_groups(mol_type: Tensor, asym_id: Tensor, row_slice: slice = slice(None)) -> Tensor` `(B, I, L)` long in `0..13` (`0..3` intra-chain `(m, m)`, `4..13` unordered inter-chain pairs `(min(m_i, m_j), max(m_i, m_j))`, computed block-locally!).
    - `GeometricMoE(width: int, ffn_hidden: int, *, num_shared: int = 1, num_routed: int = 8, top_k: int = 2, expert_hidden: int | None = None, num_groups: int = 4, diversity_floor: float = 4.0, bias_lr_global: float = 1e-3, bias_lr_group: float = 1e-4, bias_leak: float = 0.99, bias_clip: float = 0.05)`:
      - `self.shared_experts = nn.ModuleList([GatedMLP(width, resolved_exp_h) for _ in range(num_shared)])`
      - `self.experts = nn.ModuleList([GatedMLP(width, resolved_exp_h) for _ in range(num_routed)])` (2D linear weights so Muon orthogonalizes every expert independently!)
      - `self.router = nn.Linear(width, num_routed, bias=False)` tagged `self.router._is_output_head = True` (stays on AdamW!).
      - Persistent buffers `bias_global (E,)` and `bias_group (G, E)`, declared on the module via `self._ema_average_buffers: frozenset[str] = frozenset({"bias_global", "bias_group"})` (module-level attribute survives `.to(device)` and `copy.deepcopy()` inside `AveragedModel`!).
      - Non-persistent buffers `_pending_counts_global (E,)` and `_pending_counts_group (G, E)`.
      - `forward(x: Tensor, *, group_ids: Tensor | None = None, valid_mask: Tensor | None = None) -> Tensor`: fp32 sigmoid affinities `a = sigmoid(router(x.float()))`, selection `topk(a + (bias_global + bias_group[g]).detach(), top_k)`, unbiased renormalization `w = a_sel / (a_sel.sum(-1, keepdim=True) + 1e-9)`, CUDA `F.grouped_mm` in bf16 (casting output delta back to `x.dtype`) / CPU eager loop in fp32, accumulates `_pending_counts_*` ONLY when `self.training and torch.is_grad_enabled() and not _in_moe_recompute()` (respecting `valid_mask` so padded tokens never skew load balancing!).
      - `sync_and_update_biases(model: nn.Module, *, stepped: bool = True) -> dict[str, float]`: `all_reduce`s pending counts across DDP ranks when distributed, updates `bias_global` (sign-based load balance) and `bias_group[g]` (Shannon effective expert count $D_g < \text{diversity\_floor}$), clamps to `[-bias_clip, bias_clip]`, resets pending counts (and clears without updating when `stepped=False`!).
  - `src/oplm/training/ema.py`:
    - `update_ema_parameters(ema: AveragedModel, model: nn.Module, decay: float) -> None`: calls `ema.update_parameters(model)` AND averages any buffer whose local name is in its owning module's `getattr(mod, "_ema_average_buffers", ())` (copy on first update `int(ema.n_averaged) == 1`, `decay * ema_buf + (1 - decay) * live_buf` thereafter).
    - `sync_ema_buffers(ema: AveragedModel, model: nn.Module) -> None`: skips any buffer in its owning module's `getattr(mod, "_ema_average_buffers", ())` so `hf_ema/` export and eval preserve EMA-averaged router biases while copying untagged buffers!
  - `src/oplm/training/trainer.py`:
    - At the optimizer-step boundary (just before EMA update): calls optional `after_optimizer_step = getattr(self.task, "after_optimizer_step", None)` with `(self._unwrapped_model, stepped=stepped)` (keeping `TrainTask` Protocol strictly backward-compatible, matching `step_aux`), then calls `update_ema_parameters(self._ema, self._unwrapped_model, cfg.train.ema_decay)` when `self._ema is not None and stepped`.

- [ ] **Step 1: Write failing tests for `GeometricMoE` forward/backward, checkpoint-replay count guard, Shannon diversity floor bias update, 14-group 2D modality mapping, and `_ema_average_buffers` EMA buffer preservation**

```python
# tests/fold/test_moe.py
def test_geometric_moe_checkpoint_replay_does_not_double_count_and_updates_diversity_floor():
    # Review Focus #2:
    # 1) Pending counts under checkpoint(..., use_reentrant=False, context_fn=moe_checkpoint_context)
    #    after forward+backward equal plain forward+backward counts EXACTLY (no 2x inflation!)
    # 2) Skewed routing (D_g < diversity_floor) updates bias_group and increases underused expert bias
    # 3) sync_and_update_biases(..., stepped=False) clears counts without mutating biases
    ...

# tests/training/test_ema.py
def test_ema_averages_tagged_buffers_and_sync_ema_buffers_preserves_them():
    # Review Focus #3: module declaring _ema_average_buffers = frozenset({"avg_buf"}) has avg_buf
    # EMA-averaged across steps and NOT overwritten by sync_ema_buffers; untagged buffer IS copied.
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_moe.py tests/training/test_ema.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'oplm.fold.moe'`).

- [ ] **Step 3: Implement `src/oplm/fold/moe.py` and update `ema.py` and `trainer.py`**

- Verify `src/oplm/training/ema.py` and `src/oplm/training/trainer.py` have ZERO `oplm.fold` imports!
- Walk `(ema_mod, live_mod)` pairs via `named_modules()` (or build the full dotted-name set from `model.named_modules()`'s `_ema_average_buffers`) so both `update_ema_parameters` and `sync_ema_buffers` accurately identify EMA-averaged buffers across arbitrary module nesting and `.to(device)` / `deepcopy`.
- Also verify `F.grouped_mm` dispatch works cleanly on CUDA when `torch.cuda.is_available()` and unit-test the token-to-expert sorting/grouping helper directly on CPU too!

- [ ] **Step 4: Run MoE, EMA, and training tests, lint, format, and type check**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_moe.py tests/training/test_ema.py tests/training/test_trainer.py -m "not slow" -q && .venv/bin/ruff check src/ tests/fold/ tests/training/test_ema.py && .venv/bin/ty check src/`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/moe.py src/oplm/training/ema.py src/oplm/training/trainer.py tests/fold/test_moe.py tests/training/test_ema.py
git commit -m "feat(fold): add native F.grouped_mm GeometricMoE and EMA router-bias averaging"
```

---

### Task 7: Wire Geometric MoE into `FoldConfig`, `ffn.py`, `trunk.py`, `diffusion.py`, `confidence.py`, `modeling_fold.py`, and `training.py`

**Files:**
- Modify: `src/oplm/fold/configuration_fold.py`
- Modify: `src/oplm/fold/ffn.py`
- Modify: `src/oplm/fold/trunk.py`
- Modify: `src/oplm/fold/diffusion.py`
- Modify: `src/oplm/fold/confidence.py`
- Modify: `src/oplm/fold/modeling_fold.py`
- Modify: `src/oplm/fold/training.py`
- Modify: `tests/fold/test_moe.py`, `tests/fold/test_configuration.py`, `tests/training/test_optim.py`, `tests/fold/test_training.py`, `tests/fold/test_training_distributed.py`

**Interfaces:**
- Consumes (Tasks 5–6): `GeometricMoE`, `moe_checkpoint_context`, `modality_1d_groups`, `modality_2d_groups`, `sync_and_update_biases`, `InteractionConstraints`, `update_ema_parameters`.
- Produces:
  - `FoldConfig` (`src/oplm/fold/configuration_fold.py`): allows `"moe"` in `pair_ffn_type`, `single_ffn_type`, `diffusion_ffn_type`; adds `moe_num_shared: int = 1`, `moe_num_routed: int = 8`, `moe_top_k: int = 2`, `moe_expert_hidden_size: int | None = None`, `moe_diversity_floor: float = 4.0`, `moe_bias_lr_global: float = 1e-3`, `moe_bias_lr_group: float = 1e-4`, `moe_bias_leak: float = 0.99`, `moe_bias_clip: float = 0.05` (with full finite/range validation: `moe_num_shared >= 0`, `moe_num_routed >= 1`, `1 <= moe_top_k <= moe_num_routed`, `moe_diversity_floor > 0`, `0 < moe_bias_leak <= 1.0`, `moe_bias_clip > 0`).
  - `Transition` (`src/oplm/fold/ffn.py`): accepts `ffn_type="moe"` + optional `moe_kwargs`, accepts optional `mol_type`/`asym_id`/`valid_mask` in `forward()` and computes `modality_2d_groups(mol_type, asym_id, sl)` inside `map_rows` for 4D pair inputs (and `modality_1d_groups(mol_type)` for 3D single inputs)!
  - **Strict dense scope** (all 4 non-MoE sites explicitly enforced!):
    - `OplmForFolding.lm_encoder` (`modeling_fold.py`): `PairStack.from_config(..., force_pair_only=True, force_dense_ffn=True)`
    - `ConfidenceHead.folding_trunk` (`confidence.py`): `PairStack.from_config(..., block_type=config.confidence_block_type, force_dense_ffn=True)`
    - `make_recurrence` `coda_blocks` `output_stack` (`trunk.py`): `pair_stack_kwargs(config, force_dense_ffn=True)`
    - `StructureHead.{atom_encoder,atom_decoder}` (`diffusion.py`): `atom_ffn_type = "swiglu" if config.diffusion_ffn_type == "moe" else config.diffusion_ffn_type` (and `DiffusionConditioning` stays `"swiglu"`).
    - `folding_trunk` uses `config.pair_ffn_type` & `config.single_ffn_type` (passing `mol_type` & `asym_id` through `PairStack` & `Recurrence` with `context_fn=moe_checkpoint_context`!).
    - `DiffusionTransformer` (`DiffusionBlock`) uses `config.diffusion_ffn_type` with `modality_1d_groups(mol_type)` (passed via `DenoiserInputs.mol_type`) and `context_fn=moe_checkpoint_context`!
  - `FoldTask.after_optimizer_step(model, *, stepped: bool)` (`training.py`): calls `sync_and_update_biases(_unwrap_model(model), stepped=stepped)` when MoE is active; adds the 5 non-shape MoE bias hyperparameters (`moe_diversity_floor`, `moe_bias_lr_global`, `moe_bias_lr_group`, `moe_bias_leak`, `moe_bias_clip`) to `_STAGE_MUTABLE_FIELDS`.

- [ ] **Step 1: Write failing tests for MoE `FoldConfig` validation, dense scope enforcement (`ConfidenceHead`/`AtomBlock`/`lm_encoder`/`coda` stay dense), head-wise Muon partitioning on MoE (experts -> Muon, routers -> AdamW), and end-to-end MoE + `SITE`/`CONTACT` train/EMA-export/resume/2-rank DDP**

```python
# tests/fold/test_moe.py
def test_oplm_for_folding_moe_scope_muon_partition_and_checkpoint_resume(tmp_path, parsed):
    cfg = tiny_fold_config(
        use_lm=False,
        trunk_block_type="pairformer",
        pair_ffn_type="moe",
        single_ffn_type="moe",
        diffusion_ffn_type="moe",
        moe_num_routed=4,
        moe_top_k=2,
        interaction_constraints_enabled=True,
    )
    model = OplmForFolding(cfg)
    # 1) folding_trunk & DiffusionTransformer contain GeometricMoE;
    #    coda/DiffusionConditioning/AtomBlock/ConfidenceHead contain ZERO GeometricMoE!
    # 2) partition_optimizer_params(..., optimizer="muon"): every routed/shared expert 2D weight
    #    goes to Muon; every router.weight goes to AdamW!
    # 3) Trainer with ema_decay=0.99 runs 2 steps, saves & exports hf_ema with EMA-averaged biases,
    #    and resumes cleanly!
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_moe.py tests/fold/test_configuration.py -k moe -q`
Expected: FAIL (`ValueError: pair_ffn_type must be one of ('swiglu', 'geglu', 'relu2')`).

- [ ] **Step 3: Wire MoE into `configuration_fold.py`, `ffn.py`, `trunk.py`, `diffusion.py`, `confidence.py`, `modeling_fold.py`, and `training.py`**

- Pass `mol_type` and `asym_id` cleanly through `PairStack`, `Recurrence` (`ContractiveRecurrence`/`ResidualRecurrence`/`NoRecurrence`), `StructureHead.prepare` (`DenoiserInputs`), and `DiffusionTransformer` (defaulting to `None` so all existing unit-test call signatures stay 100% compatible!).
- Use `context_fn=moe_checkpoint_context` on `checkpoint(..., use_reentrant=False)` calls wrapping MoE blocks in `trunk.py` and `diffusion.py`.
- Add 2-rank gloo DDP test in `tests/fold/test_training_distributed.py` verifying MoE router-bias synchronization + `SITE`/`CONTACT` constraints + Muon stay identical across ranks!

- [ ] **Step 4: Run full fold, optim, config, and distributed tests, lint, format, and type check**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/ tests/training/test_optim.py tests/training/test_ema.py -m "not slow" -q && TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_training_distributed.py -q && .venv/bin/ruff check src/ tests/fold/ && .venv/bin/ty check src/`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/configuration_fold.py src/oplm/fold/ffn.py src/oplm/fold/trunk.py src/oplm/fold/diffusion.py src/oplm/fold/confidence.py src/oplm/fold/modeling_fold.py src/oplm/fold/training.py tests/fold/test_moe.py tests/fold/test_configuration.py tests/training/test_optim.py tests/fold/test_training.py tests/fold/test_training_distributed.py
git commit -m "feat(fold): wire GeometricMoE into trunk and diffusion with DDP router-bias sync"
```

---

### Task 8: Documentation (`docs/FOLD.md`, `docs/config.md`, `docs/evaluation.md`) & Full Verification Gate

**Files:**
- Modify: `docs/FOLD.md`
- Modify: `docs/config.md`
- Modify: `docs/evaluation.md`

**Interfaces:**
- Consumes (Tasks 1–7): all M3 modules (`clash.py`, `data/inference_featurize.py`, `eval/complex_eval.py`, `interactions.py`, `moe.py`), `FoldConfig` MoE/constraint fields, `FoldRunConfig` interaction loss/prob fields, `oplm fold predict --input`, `oplm fold eval --mode complex`, `fold_complex` eval task, and optional extras `oplm[fold-chem]` / `oplm[fold-eval]`.

- [ ] **Step 1: Update `docs/FOLD.md`, `docs/config.md`, and `docs/evaluation.md`**

- Update `docs/FOLD.md`: package layout (`clash.py`, `interactions.py`, `moe.py`, `data/inference_featurize.py`, `eval/complex_eval.py`), expanded AA+RNA+DNA `reference_conformers.json`, all-atom JSON/YAML inference & full periodic-table `write_mmcif`, clash-penalized ranking + `complex_iplddt`, `fold_complex` evaluation (`BiSyRMSD`, `lDDT-PLI`, clashes, optional `DockQ`), trunk `SITE`/`CONTACT` constraints + hinge losses, and `F.grouped_mm` Geometric MoE + EMA router biases.
- Update `docs/config.md`: document all new `fold.*` fields (`fold.loss_interaction_site`, `fold.loss_interaction_contact`, `fold.interaction_{none,single_site,random_site,contact}_prob`) and `fold_complex` eval task options.
- Update `docs/evaluation.md`: add `fold_complex` alongside `fold_monomer` in the registered eval tasks map.

- [ ] **Step 2: Run full fast test suite, docs guard, distributed fold tests, linter, formatter, and type checker**

Run:
```bash
TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest -m "not slow" -q && \
TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_training_distributed.py -q && \
.venv/bin/ruff check src/ && \
.venv/bin/ruff format --check src/ && \
.venv/bin/ty check --python .venv/bin/python src/
```
Expected: All tests PASS (including `tests/test_docs.py` and all MLM tests), zero ruff/format/ty errors.

- [ ] **Step 3: Commit**

```bash
git add docs/FOLD.md docs/config.md docs/evaluation.md
git commit -m "docs(fold): document all-atom inference, fold_complex eval, constraints, and GeometricMoE"
```
