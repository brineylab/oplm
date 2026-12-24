# `oplm.fold` v1 Milestone 2 — Multi-Chain & All-Atom Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `oplm.fold` from single-chain protein crops and protein-only losses to full multi-chain, all-atom training: component-intact atom-budgeted cropping (`contiguous` / `spatial` / `spatial-interface`), full-complex uncropped-GT homomultimer chain-permutation alignment (AF3 SI §4.2 / Boltz-2), general ligand/glycan atom symmetry, modality-weighted `diffusion_mse` + `interface_mse`, 30 Å/15 Å `smooth_lddt` & `plddt_loss`, sparse `bond_loss`, and general `pae_loss` frames.

**Architecture:** Build cleanly on M1's 32-column `STRUCTURE_SCHEMA` v2, zero-scan `StructureDataset`, and coarse atom bucketing without duplicating or altering any M1 model architectures. Isolate homomultimer reference extraction and AF3/Boltz-2 chain-permutation alignment in a focused module (`src/oplm/fold/permutation.py`), keep all losses fp32 under `fp32_autocast_off` with zero dense `(A, A)` autograd allocations, and carry optional per-example `homomer_refs` and `sym_groups` on `FoldTargets` so single-chain and pure-heteromer batches incur zero tensor padding overhead.

**Tech Stack:** Python 3.11+, PyTorch 2.10–2.11, NumPy, PyArrow, pytest, ruff, ty (zero `scipy`, zero `rdkit`, zero AGPL dependencies in training).

**Spec:** [docs/superpowers/specs/2026-12-23-fold-v1-all-atom-modular-design.md](../../specs/2026-12-23-fold-v1-all-atom-modular-design.md) (§§5.3, 5.5, 6)

## Global Constraints

- Zero chemistry or `scipy` dependencies in core training (PyTorch + PyArrow + NumPy only; Hungarian assignment implemented cleanly in pure Python/NumPy).
- Clean-room permissive MIT/Apache-2.0 code only; zero AGPL code or dependencies.
- All losses and coordinate math run in fp32 under `fp32_autocast_off`; zero `(A, A)` autograd tensor materialization (tiled discovery for `smooth_lddt`, `interface_atom_mask`, and `crop_complex` interface contacts when `L > 2048`).
- Existing Boltz-2 math oracle tests (`tests/fold/test_losses.py`) remain green when M2 optional parameters are omitted (`atom_mol_type=None`, `interface_weight=0.0`, `sym_groups=None`, `frame_valid=None`, `center_atom_idx=None`).
- Repo style and quality gates: `from __future__ import annotations`, Python 3.11+ typing, `pathlib.Path`, `ruff check src/`, `ruff format --check src/`, `ty check src/`, `python -m pytest -m "not slow" -q`, and `tests/test_docs.py` clean.

## Review Focus

1. **Asymmetrically cropped homomer copy reassignment with differing resolved masks:** When a spatial/interface crop takes residues `0..30` of chain A and `15..45` of chain C, and copy C has residues `20..22` unresolved while copy A has them resolved, swapping A ↔ C in `align_chain_permutations` MUST return the reassigned physical copy's `(coords, resolved, plddt)` so unresolved `(0, 0, 0)` coordinates on copy C never supervise `diffusion_mse`, `smooth_lddt`, `bond_loss`, or confidence losses. *(Pinned in Tasks 3 & 6)*
2. **Oversized ligand or nucleotide-heavy crop against `atom_budget`:** On a complex with 23-atom RNA residues and a multi-token ligand cropped under a tight `atom_budget`, `crop_complex` MUST keep every non-polymer `(asym_id, ref_space_uid)` component intact (all tokens or none — never bisecting a ligand/glycan) and strictly enforce `num_atoms <= atom_budget` so `collate_examples` never crashes mid-epoch; if an initial unit exceeds `atom_budget`, skip it gracefully rather than returning 0 tokens. *(Pinned in Task 2)*
3. **Single-atom ion (`token_frame_valid=False`, `frame_atom_idx=[0, 0, 0]`) in `pae_loss` and `plddt_loss`:** An ion token has `frame_valid=False` and dummy `frame_atom_idx=[0, 0, 0]`, while `center_atom_idx` points to the ion's own atom. `pae_loss` MUST mask out the ion's frame row (`i`) while scoring the ion's true position as column (`j`) via `center_atom_idx`, and `plddt_loss` MUST score atoms against `center_atom_idx` (never atom 0 of chain A). *(Pinned in Tasks 1, 5 & 6)*
4. **Monomer or separated-chains complex with `interface_prob=1.0` or `interface_mse_weight > 0`:** A monomer or multimer with no inter-chain contacts `< 15 Å` MUST fall back cleanly from interface cropping to spatial cropping; `diffusion_mse(..., interface_weight=1.0)` MUST return the finite base MSE (with zero NaN gradients) when `interface_mask` is all-False. *(Pinned in Tasks 2 & 5)*
5. **Diffusion augmentation frame vs. uncropped-GT `HomomerReference` & empty `atom_bonds` (`E_atom == 0`):** Because `x_aug` has a random per-sample rigid transform applied before noise while `HomomerReference` stores `copy_coords` in the uncropped GT frame, `align_chain_permutations` aligns each denoised sample `x_den` directly against `HomomerReference` and passes the returned uncropped-GT-frame coordinates to rigid-invariant `resolve_symmetric_atoms` / `diffusion_mse` / `smooth_lddt` / `bond_loss`; when `E_atom == 0` with `loss_bond > 0.0`, `bond_loss` MUST return finite zero connected to `pred` via a zero-hook (no NaN, no DDP unused-parameter errors). *(Pinned in Tasks 4 & 6)*

---

## File Map

| File | Responsibility |
|---|---|
| `src/oplm/fold/permutation.py` *(new)* | `HomomerChainRef`, `HomomerReference`, `build_homomer_reference(cropped, full_complex)`, pure-Python/NumPy Kuhn-Munkres linear assignment, and `align_chain_permutations(...)` |
| `src/oplm/fold/data/featurize.py` | Add `center_atom_idx` to `FoldFeatures`; add optional `sym_groups` and `homomer_refs` to `FoldTargets` (`.to()` / `.pin_memory()`); add `full_complex` parameter to `featurize_complex` |
| `src/oplm/fold/data/collate.py` | Collate `center_atom_idx`, `sym_groups`, and `homomer_refs` across examples |
| `src/oplm/fold/data/crop.py` | Multi-chain component-intact atom-budgeted `crop_complex` (`contiguous` / `spatial` / tiled `spatial-interface`) while retaining `crop_chain` |
| `src/oplm/fold/data/dataset.py` | Switch `StructureDataset._read_unit` to `crop_complex` + `featurize_complex(..., full_complex=complex)` with `atoms_per_token_budget`, `spatial_prob`, `interface_prob` |
| `src/oplm/config.py` | Add `spatial_prob`, `interface_prob`, `loss_bond`, `interface_mse_weight`, and modality MSE weights (`protein_mse_weight`, `dna_mse_weight`, `rna_mse_weight`, `ligand_mse_weight`) to `FoldRunConfig`; default `contiguous_prob = 0.2` |
| `src/oplm/fold/losses.py` | Extend `resolve_symmetric_atoms` with CSR `sym_groups`; add `bond_loss`, `modality_atom_weights`, tiled `interface_atom_mask`; extend `diffusion_mse`, `smooth_lddt`, `plddt_loss`, `express_in_frames`, `pae_loss`, and `LossWeights` |
| `src/oplm/fold/modeling_fold.py` | Wire chain-permutation alignment, general symmetry, modality weights, `interface_mse`, 30 Å/15 Å `smooth_lddt`/`plddt`, `bond_loss`, and `frame_valid` + `center_atom_idx` into `_train_branch` |
| `src/oplm/fold/training.py` | Forward M2 crop probabilities, `atoms_per_token_budget`, and loss weights from `FoldRunConfig` into `StructureDataset` and `TrainSettings` |
| `docs/FOLD.md`, `docs/config.md` | Document M2 cropping, permutation alignment, all-atom symmetry, losses, and new `fold.*` config fields |

---

### Task 1: `FoldFeatures.center_atom_idx` & `FoldTargets` Symmetry / Homomer Metadata Plumbing

**Files:**
- Create: `src/oplm/fold/permutation.py` (data types `HomomerChainRef`, `HomomerReference`, and `build_homomer_reference` builder)
- Modify: `src/oplm/fold/data/featurize.py`
- Modify: `src/oplm/fold/data/collate.py`
- Modify: `tests/fold/helpers.py`, `tests/fold/test_modeling.py`
- Modify: `tests/fold/data/test_featurize.py`, `tests/fold/data/test_collate.py`

**Interfaces:**
- Consumes (M1): `MolecularComplex` (`token_center_atom`, `token_asym_id`, `token_entity_id`, `token_residue_index`, `token_atom_start`, `token_atom_count`, `atom_coords`, `atom_resolved`, `atom_plddt`, `sym_atom_groups`, `sym_group_offsets`), `FoldFeatures`, `FoldTargets`, `collate_examples`.
- Produces:
  - `HomomerChainRef` (`src/oplm/fold/permutation.py`): dataclass holding `entity_id: int`, `orig_copy: int`, `num_copies: int`, `crop_atom_indices: Tensor (A_r,) long`, `copy_coords: Tensor (K, A_r, 3) float32`, `copy_resolved: Tensor (K, A_r) bool`, `copy_plddt: Tensor (K, A_r) float32` (with `.to(device, non_blocking=...)` and `.pin_memory()`).
  - `HomomerReference` (`src/oplm/fold/permutation.py`): dataclass holding `chains: list[HomomerChainRef]` (with `.to(...)` and `.pin_memory()`).
  - `build_homomer_reference(cropped: MolecularComplex, full_complex: MolecularComplex) -> HomomerReference | None`: returns `None` when `full_complex` has no `entity_id` with `>= 2` chains or when `cropped` contains no tokens from any repeated entity; otherwise builds one `HomomerChainRef` per cropped chain belonging to a repeated entity, matching each cropped atom to every physical copy `k in 0..K-1` of that entity in `full_complex` by `(token_residue_index, bytes(atom_name_chars))` when `atom_name_chars` are non-zero and distinct within `(asym_id, res_idx)` else `(token_residue_index, token_offset_within_res, intra_token_slot)` (avoiding collisions on multi-token ligands with zeroed names and shared `residue_index`), and setting `copy_resolved[k, i] = False`, `copy_coords[k, i] = 0.0`, `copy_plddt[k, i] = 0.0` where physical copy `k` lacks that residue/atom.
  - `FoldFeatures.center_atom_idx: Tensor` `(B, L)` long (`CA` for protein, `C1'` for RNA/DNA, self atom for atom-tokenized ligands/ions; `0` on pad).
  - `FoldTargets.sym_groups: list[tuple[Tensor, Tensor] | None]` (default empty / `[None] * B`; each non-`None` entry is `(sym_atom_groups_int32, sym_group_offsets_int32)` on the example's cropped atom indices) and `FoldTargets.homomer_refs: list[HomomerReference | None]` (default empty / `[None] * B`). Both default via `field(default_factory=list)` and are moved by `FoldTargets.to()` and `FoldTargets.pin_memory()`.
  - `featurize_complex(complex, *, pad_tokens_to=None, atom_pad_multiple=32, max_chain_length=None, generator=None, full_complex: MolecularComplex | None = None) -> FoldExample`: populates `center_atom_idx`, `sym_groups`, and `homomer_refs` (using `full_complex or complex` for `build_homomer_reference`).

- [ ] **Step 1: Write failing tests for `center_atom_idx`, `sym_groups`, and `build_homomer_reference` (including asymmetric homomer crops)**

```python
# tests/fold/data/test_featurize.py
def test_center_atom_idx_and_sym_groups_populated(parsed):
    # Protein 1crn: center_atom_idx points to CA (slot 1), distogram_atom_idx to CB/CA
    ex = featurize_complex(parsed("1crn"))
    assert ex.features.center_atom_idx.shape == (1, 46)
    assert ex.features.center_atom_idx[0, 0].item() == 1  # THR CA
    assert ex.targets.homomer_refs == [None]
    assert ex.targets.sym_groups == [None]

    # Non-protein ion with frame_valid=False still has center_atom_idx pointing to its own atom
    c = _rna_ligand_complex()
    ex_lig = featurize_complex(c)
    assert ex_lig.features.center_atom_idx.tolist() == [[0, 3, 4]]

def test_build_homomer_reference_maps_asymmetric_crops_across_uncropped_copies(parsed):
    # 4hhb has 2x alpha (chains 0, 2; entity 0) and 2x beta (chains 1, 3; entity 1)
    hhb = parsed("4hhb")
    tok_a = hhb.chain_tokens(0)[:10]      # residues 0..9 of copy 0
    tok_c = hhb.chain_tokens(2)[5:18]     # residues 5..17 of copy 1 (asymmetric!)
    cropped = hhb.select_tokens(np.concatenate([tok_a, tok_c]))
    ex = featurize_complex(cropped, full_complex=hhb)
    ref = ex.targets.homomer_refs[0]
    assert ref is not None and len(ref.chains) == 2
    c0, c1 = ref.chains
    assert (c0.entity_id, c0.num_copies, c0.orig_copy) == (0, 2, 0)
    assert (c1.entity_id, c1.num_copies, c1.orig_copy) == (0, 2, 1)
    # Physical copy 0 matches cropped chain 0 coords exactly; copy 1 has copy 1's residues 0..9!
    torch.testing.assert_close(c0.copy_coords[0], ex.targets.coords[0, c0.crop_atom_indices])
    assert not torch.allclose(c0.copy_coords[0], c0.copy_coords[1])
    # Collation preserves per-example homomer_refs and sym_groups alongside None entries
    batch = collate_examples([ex, featurize_complex(parsed("1crn"))], crop_size=64)
    assert batch.targets.homomer_refs[0] is not None and batch.targets.homomer_refs[1] is None
    assert batch.features.center_atom_idx.shape == (2, 64)
    moved = batch.to("cpu")
    assert moved.targets.homomer_refs[0] is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/data/test_featurize.py tests/fold/data/test_collate.py -q`
Expected: FAIL (`AttributeError: 'FoldFeatures' object has no attribute 'center_atom_idx'` / missing `homomer_refs`).

- [ ] **Step 3: Implement `HomomerReference`/`build_homomer_reference` in `src/oplm/fold/permutation.py` and plumb `center_atom_idx`, `sym_groups`, `homomer_refs` through `featurize.py` and `collate.py`**

- In `src/oplm/fold/permutation.py`: define `HomomerChainRef`, `HomomerReference`, and `build_homomer_reference(cropped, full_complex)`:
  - Group chains in `full_complex` by `entity_id` (derived from the chain's first token in `full_complex.token_entity_id`); keep only entities with `>= 2` chains.
  - For each cropped chain belonging to a repeated entity, identify its original physical chain index in `full_complex` by matching `(cropped.chains[c_crop].chain_id, sym_id)` against `full_complex.chains`.
  - Map each atom in each physical copy `k` of entity `e` using key `(int(res_idx), bytes(atom_name_chars))` when `atom_name_chars` are non-zero and distinct within `(asym_id, res_idx)`, else `(int(res_idx), int(token_offset_within_res), int(intra_slot))` (where `token_offset_within_res` is the 0-based ordinal of the token among tokens sharing `(asym_id, res_idx)` in the full chain), and fill `(K, A_r, 3)` `copy_coords`, `(K, A_r)` `copy_resolved`, and `(K, A_r)` `copy_plddt` via writable `np.array(..., copy=True)` tensors.
- In `src/oplm/fold/data/featurize.py`:
  - Add `center_atom_idx: Tensor` to `FoldFeatures` (populated in `featurize` using CA atom index — `template.atoms.index("CA")` or `1` matching `frame_atom_idx[..., 1]` — and in `featurize_complex` from `complex.token_center_atom`).
  - Add `sym_groups: list[tuple[Tensor, Tensor] | None] = field(default_factory=list)` and `homomer_refs: list[HomomerReference | None] = field(default_factory=list)` to `FoldTargets`, updating `FoldTargets.to()` and `FoldTargets.pin_memory()` to move non-`None` entries cleanly without breaking existing `FoldTargets(...)` call sites in tests.
  - Add `full_complex: MolecularComplex | None = None` kwarg to `featurize_complex`, populating `sym_groups` (converting `complex.sym_atom_groups` / `complex.sym_group_offsets` when present) and `homomer_refs=[build_homomer_reference(complex, full_complex or complex)]`.
- In `src/oplm/fold/data/collate.py`: add `"center_atom_idx"` to `_TOKEN_FIELDS`, and concatenate `ex.targets.sym_groups` (padding `[None] * B_ex` if empty) and `ex.targets.homomer_refs` into `FoldTargets`.
- Update `tests/fold/data/test_featurize.py` and `tests/fold/data/test_collate.py` (check `tests/fold/helpers.py` and `tests/fold/test_modeling.py` stay green).

- [ ] **Step 4: Run tests, lint, format, and type check**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/ -m "not slow" -q && .venv/bin/ruff check src/ tests/fold/ && .venv/bin/ty check src/`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/permutation.py src/oplm/fold/data/featurize.py src/oplm/fold/data/collate.py tests/fold/data/test_featurize.py tests/fold/data/test_collate.py
git commit -m "feat(fold): add center_atom_idx, sym_groups, and uncropped HomomerReference plumbing"
```

---

### Task 2: Multi-Chain & All-Atom Atom-Budgeted Cropping (`crop_complex`), `StructureDataset`, and `FoldRunConfig`

**Files:**
- Modify: `src/oplm/fold/data/crop.py`
- Modify: `src/oplm/fold/data/dataset.py`
- Modify: `src/oplm/config.py`
- Modify: `tests/fold/data/test_crop.py`, `tests/fold/data/test_dataset.py`, `tests/training/test_config.py`

**Interfaces:**
- Consumes (Task 1): `MolecularComplex`, `MolType`, `featurize_complex(..., full_complex=...)`, `atom_budget`.
- Produces:
  - `crop_complex(complex: MolecularComplex, crop_size: int, *, atom_budget: int | None = None, contiguous_prob: float = 0.2, spatial_prob: float = 0.4, interface_prob: float = 0.4, interface_cutoff: float = 15.0, contact_tile: int = 1024, generator: torch.Generator) -> MolecularComplex` (`src/oplm/fold/data/crop.py`).
  - `StructureDataset(path, *, crop_size=384, contiguous_prob=0.2, spatial_prob=0.4, interface_prob=0.4, atoms_per_token_budget=24, max_chain_length=1024, seed=0, shuffle_shards=True, shuffle_rows=True, drop_remainder=False, atom_pad_multiple=32)` (`src/oplm/fold/data/dataset.py`) — crops whole complexes via `crop_complex` using `atom_budget(crop_size, atoms_per_token_budget, atom_pad_multiple)` and passes `full_complex=complex` to `featurize_complex`.
  - `FoldRunConfig` (`src/oplm/config.py`): `contiguous_prob: float = 0.2`, `spatial_prob: float = 0.4`, `interface_prob: float = 0.4`, `loss_bond: float = 0.0`, `interface_mse_weight: float = 0.0`, `protein_mse_weight: float = 1.0`, `dna_mse_weight: float = 5.0`, `rna_mse_weight: float = 5.0`, `ligand_mse_weight: float = 10.0`.

- [ ] **Step 1: Write failing tests for `crop_complex` (3 modes, intact ligands, hard atom budget, monomer/separated fallback) and new `FoldRunConfig` fields**

```python
# tests/fold/data/test_crop.py
def test_crop_complex_interface_picks_contacting_chains_and_falls_back_on_monomer(parsed):
    hhb = parsed("4hhb")  # 4-chain tetramer (574 tokens)
    sub = crop_complex(
        hhb, crop_size=64, atom_budget=64 * 24,
        contiguous_prob=0.0, spatial_prob=0.0, interface_prob=1.0,
        generator=gen(0),
    )
    assert sub.num_tokens == 64 and len(sub.chains) >= 2
    assert sub.num_atoms <= 64 * 24
    # Single-chain monomer falls back cleanly from interface -> spatial
    crn = parsed("1crn")
    sub_mono = crop_complex(
        crn, crop_size=16, contiguous_prob=0.0, spatial_prob=0.0, interface_prob=1.0,
        generator=gen(0),
    )
    assert sub_mono.num_tokens == 16

def test_crop_complex_keeps_ligand_intact_and_enforces_atom_budget():
    # Review Focus #2: 15-residue RNA (23 atoms/tok) + 12-token ligand (same ref_space_uid)
    # under tight atom_budget=200 and across 50 random seeds never bisects ligand and never
    # exceeds atom_budget; also skips an oversized initial ligand gracefully instead of returning 0 tokens.
    ...

def test_crop_complex_contiguous_multichain_and_separated_interface_fallback(parsed):
    # Review Focus #4: 2 chains shifted 100 Å apart -> interface_prob=1.0 falls back to spatial
    # without crashing; contiguous_prob=1.0 spans multiple chains while respecting atom_budget.
    ...

# tests/training/test_config.py
def test_fold_run_config_m2_crop_and_loss_weight_defaults_and_validation():
    cfg = FoldRunConfig()
    assert (cfg.contiguous_prob, cfg.spatial_prob, cfg.interface_prob) == (0.2, 0.4, 0.4)
    assert (cfg.loss_bond, cfg.interface_mse_weight) == (0.0, 0.0)
    assert (cfg.protein_mse_weight, cfg.dna_mse_weight, cfg.rna_mse_weight, cfg.ligand_mse_weight) == (1.0, 5.0, 5.0, 10.0)
    with pytest.raises(ValueError, match="crop probabilities"):
        FoldRunConfig(contiguous_prob=0.0, spatial_prob=0.0, interface_prob=0.0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/data/test_crop.py tests/fold/data/test_dataset.py tests/training/test_config.py -k "crop or fold" -q`
Expected: FAIL (`ImportError: cannot import name 'crop_complex'` / missing `FoldRunConfig` fields).

- [ ] **Step 3: Implement `crop_complex` in `src/oplm/fold/data/crop.py`, wire `StructureDataset` in `dataset.py`, and extend `FoldRunConfig` in `src/oplm/config.py`**

- In `src/oplm/fold/data/crop.py`:
  - Validate `crop_size >= 1`, `atom_budget is None or atom_budget >= 1`, `interface_cutoff > 0`, `contact_tile >= 1`, all three probabilities finite and `>= 0` with `total = contiguous_prob + spatial_prob + interface_prob > 0`. Draw one `u = float(torch.rand((), generator=generator)) * total` to choose mode cleanly (preserving determinism per seed).
  - Build atomic component units: tokens sharing `(int(asym_id[i]), int(ref_space_uid[atom_start[i]]))` whenever `token_mol_type[i] == MolType.LIGAND` OR multiple tokens share the same `(asym_id, ref_space_uid)` (covers ligands, glycans, and atom-tokenized modified residues); every standard 1-token polymer residue is its own 1-token unit `[i]`.
  - **Contiguous mode**: permute chain order via `torch.randperm(len(complex.chains), generator=generator)`; for non-polymer chains (`MolType.LIGAND`), add intact components that fit both `crop_size` and `atom_budget`; for polymer chains, run AF3 SI §2.7 `[min_len, max_len]` contiguous window selection (clamping to whole component boundaries for any atom-tokenized modified residue and stopping before exceeding `atom_budget`).
  - **Spatial mode**: pick random resolved center token across the complex (fallback to contiguous if none resolved); rank tokens by `(dist, index)` via `np.lexsort`; walk units in order, adding each unseen unit atomically if `n_tok + len(unit) <= crop_size` and `n_atoms + unit_atoms <= atom_budget`, skipping an oversized unit only if `selected` is still empty and stopping otherwise.
  - **Spatial-interface mode**: if `len(complex.chains) < 2`, fall back to spatial; otherwise discover all tokens participating in at least one inter-chain pair (`asym[i] != asym[j]`, both centers resolved, `dist < interface_cutoff`) using tiled row blocks of size `contact_tile` (zero `(L, L)` allocation for large complexes). If no interface tokens exist, fall back to spatial; else draw one interface token uniformly as `pick` and run the component-intact spatial selection around `pick`.
  - Fast path: if `complex.num_tokens <= crop_size` and (`atom_budget is None` or `complex.num_atoms <= atom_budget`), return `complex` directly (still drawing the mode uniform if needed? No — returning early when whole complex fits both token and atom budgets is exact and matches `contiguous_crop` / `spatial_crop`).
  - Raise `ValueError` only if every single atomic unit in `complex` exceeds `crop_size` or `atom_budget`.
- In `src/oplm/fold/data/dataset.py`:
  - Update `StructureDataset.__init__` with `contiguous_prob=0.2`, `spatial_prob=0.4`, `interface_prob=0.4`, `atoms_per_token_budget=24`.
  - In `_read_unit`, call `crop_complex(complex, self._crop_size, atom_budget=atom_budget(self._crop_size, self._atoms_per_token_budget, self._atom_pad_multiple), contiguous_prob=self._contiguous_prob, spatial_prob=self._spatial_prob, interface_prob=self._interface_prob, generator=generator)` and pass `full_complex=complex` to `featurize_complex`.
  - Update `tests/fold/data/test_dataset.py` where tests previously assumed single-chain `4hhb` crops (`asym_id.eq(0).all()` -> now `4hhb` and `1jb6` can produce multi-chain crops with `homomer_refs[0] is not None`, while monomer entries still have `num_chains == 1`!).
- In `src/oplm/config.py`: add `spatial_prob`, `interface_prob`, `loss_bond`, `interface_mse_weight`, `protein_mse_weight`, `dna_mse_weight`, `rna_mse_weight`, `ligand_mse_weight` to `FoldRunConfig` with finite non-negative validation (`contiguous_prob + spatial_prob + interface_prob > 0`, and each prob in `[0, 1]`).

- [ ] **Step 4: Run crop, dataset, config, and fold tests**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/ tests/training/test_config.py -m "not slow" -q && .venv/bin/ruff check src/ tests/fold/ tests/training/test_config.py && .venv/bin/ty check src/`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/data/crop.py src/oplm/fold/data/dataset.py src/oplm/config.py tests/fold/data/test_crop.py tests/fold/data/test_dataset.py tests/training/test_config.py
git commit -m "feat(fold): add multi-chain atom-budgeted crop_complex and M2 FoldRunConfig knobs"
```

---

### Task 3: Full-Complex Uncropped-GT Homomultimer Chain-Permutation Alignment (`align_chain_permutations`)

**Files:**
- Modify: `src/oplm/fold/permutation.py`
- Create: `tests/fold/test_permutation.py`

**Interfaces:**
- Consumes (Task 1): `HomomerChainRef`, `HomomerReference`, `build_homomer_reference`, `weighted_rigid_align` (`oplm.fold.diffusion`).
- Produces (`src/oplm/fold/permutation.py`):
  - `linear_sum_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]`: exact pure-Python/NumPy Kuhn-Munkres Hungarian algorithm for any rectangular `m × K` matrix (`m <= K`) with zero `scipy` dependency.
  - `align_chain_permutations(pred: Tensor, target_coords: Tensor, target_resolved: Tensor, target_plddt: Tensor, homomer_refs: Sequence[HomomerReference | None] | None) -> tuple[Tensor, Tensor, Tensor]`:
    - Runs under `fp32_autocast_off(pred.device)` and `torch.no_grad()`.
    - Broadcasts `(B, ...)` target tensors and `homomer_refs` cleanly to `N = pred.shape[0]` rows (when `N = B * S` for `S` diffusion samples, sample `n` uses base example `b = n // S`).
    - **O(1) fast path**: when `homomer_refs is None` or every entry is `None`, returns `(target_coords.float(), target_resolved, target_plddt.float())` (broadcast to `N` rows) immediately.
    - For each sample `n` whose base example has a non-`None` `ref: HomomerReference`:
      1. Identify anchor candidates:
         - Compute unique (non-repeated) cropped atoms `unique_mask` (`target_resolved[n]` minus all `crop_atom_indices` belonging to `ref.chains`).
         - If `unique_mask.sum() >= 3` (e.g., protein + 2 identical ligands): single anchor alignment using `unique_mask` aligning `pred[n]` onto `target_coords[n]` (`weighted_rigid_align` with `pred[n]` aligned onto `target_coords[n]`), then solve optimal injective copy assignment per repeated entity!
         - Otherwise (all-repeated complexes like `1jb6` homodimer or `4hhb` α2β2 heterotetramer): select the anchor cropped chain `c_anchor` in `ref.chains` with minimum `num_copies`, breaking ties by maximum resolved atoms across copies (`>= 3` resolved preferred); evaluate EVERY candidate physical copy `k_anchor in range(c_anchor.num_copies)` by rigidly aligning `pred[n, c_anchor.crop_atom_indices]` onto `c_anchor.copy_coords[k_anchor]`, transforming all `pred[n]` into the uncropped GT frame, solving exact `linear_sum_assignment` per repeated entity (fixing `c_anchor -> k_anchor` in `c_anchor`'s entity), and scoring total mean squared error over all resolved atoms!
      2. Pick the candidate assignment with minimum total MSE (or keep original copy assignment if no candidate has valid resolved atoms) and scatter the winning `(copy_coords[k], copy_resolved[k], copy_plddt[k])` into cloned `(out_coords[n], out_resolved[n], out_plddt[n])`!
    - Returns detached `(out_coords, out_resolved, out_plddt)` of shapes `(N, A, 3)`, `(N, A)`, `(N, A)`.

- [ ] **Step 1: Write failing tests for Hungarian assignment, homodimer/heterotetramer swap invariance, asymmetric crops with differing resolved masks, and protein + 2× identical ligands**

```python
# tests/fold/test_permutation.py
def test_linear_sum_assignment_matches_brute_force_on_rectangular_matrices():
    rng = np.random.default_rng(0)
    for m, k in [(1, 1), (2, 2), (2, 4), (4, 6), (5, 5)]:
        cost = rng.uniform(0.0, 10.0, size=(m, k))
        rows, cols = linear_sum_assignment(cost)
        assert list(rows) == list(range(m)) and len(set(cols)) == m
        best = min(sum(cost[r, p[r]] for r in range(m)) for p in itertools.permutations(range(k), m))
        assert cost[rows, cols].sum() == pytest.approx(best, abs=1e-9)

def test_align_chain_permutations_handles_asymmetric_homomer_swap_and_resolved_mask(parsed):
    # Review Focus #1: 4hhb asymmetric crop (A[0:12], C[6:22]) where physical copy C has
    # residues 8..10 unresolved while copy A has them resolved; predict swapped rigid copy ->
    # align_chain_permutations recovers exact swapped copy coords AND copy C's resolved/plddt masks!
    ...

def test_align_chain_permutations_protein_plus_two_identical_ligands():
    # Unique protein anchor chain + 2 identical ligand copies -> swaps only the two ligands
    # while anchoring on the protein chain; zero error after alignment.
    ...

def test_align_chain_permutations_short_circuits_when_no_homomers(parsed):
    ex = featurize_complex(parsed("1crn"))
    coords, res, plddt = align_chain_permutations(
        ex.targets.coords, ex.targets.coords, ex.targets.resolved, ex.targets.plddt, ex.targets.homomer_refs
    )
    assert torch.equal(coords, ex.targets.coords)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_permutation.py -q`
Expected: FAIL (`ImportError: cannot import name 'align_chain_permutations'`).

- [ ] **Step 3: Implement `linear_sum_assignment` and `align_chain_permutations` in `src/oplm/fold/permutation.py`**

- Implement clean $O(m^2 K)$ Kuhn-Munkres (`linear_sum_assignment`) in pure NumPy/Python (standard potential-based augmenting-path implementation, handles `m <= K` directly and guards non-finite entries via finite ceiling).
- Implement `align_chain_permutations`: compute rigid alignment `(pred -> target_copy)` via `weighted_rigid_align(pred_anchor[None], target_anchor[None], anchor_w[None])` (or direct Kabsch `R, t` helper sharing the exact SVD reflection-safe math of `weighted_rigid_align` so `pred_all` transforms with the exact same `(R, t)`!). Note: `weighted_rigid_align` currently returns only aligned points, so add a tiny internal `_rigid_transform(src, dst, w) -> tuple[Tensor, Tensor, Tensor]` returning `(R, t_src, t_dst)` (3×3 rotation, centroids) so transforming all atoms `pred_aligned = (pred - t_src) @ R^T + t_dst` is exact and takes 10 lines!
- Handle edge cases: `< 3` resolved atoms on anchor candidate (skip or centroid-only translation fallback), `m > K` impossible by construction (guard with `ValueError`), `N = B * S` multi-sample broadcasting.

- [ ] **Step 4: Run permutation tests, lint, format, and type check**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_permutation.py -q && .venv/bin/ruff check src/oplm/fold/permutation.py tests/fold/test_permutation.py && .venv/bin/ty check src/oplm/fold/permutation.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/permutation.py tests/fold/test_permutation.py
git commit -m "feat(fold): implement uncropped-GT homomultimer chain-permutation alignment"
```

---

### Task 4: General Ligand/Glycan Atom Symmetry (`resolve_symmetric_atoms`) & Sparse `bond_loss`

**Files:**
- Modify: `src/oplm/fold/losses.py`
- Modify: `tests/fold/test_losses.py`

**Interfaces:**
- Consumes (Tasks 1–3): `FoldTargets` (`sym_groups`, `atom_bonds_src`, `atom_bonds_dst`, `atom_bonds_mask`), `weighted_rigid_align`, `fp32_autocast_off`, `masked_mean`, `_match_rows`.
- Produces (`src/oplm/fold/losses.py`):
  - `resolve_symmetric_atoms(pred, target, mask, res_type, token_mask, atom_to_token, atom_mask, *, sym_groups: Sequence[tuple[Tensor, Tensor] | None] | None = None) -> Tensor`:
    - Preserves exact 5-AA planar $C_2$ side-chain resolution when `sym_groups is None`.
    - When `sym_groups` contains non-`None` `(groups, offsets)` CSR tuples for sample `n` (broadcast from `B` to `N = B * S` via `b = n // (N // B)`): excludes atoms inside CSR symmetry groups from `anchor_m` before computing the global rigid alignment `t_aligned`, then for each component `(start, n_atoms, n_perms)` whose `base_idx = perms[0]` are all masked-in (`m[n, base_idx].all()`), evaluates squared error across all `n_perms` automorphisms in one vectorized gather and writes `t_out[n, base_idx] = t_fp32[n, perms[best_p]]`.
  - `bond_loss(pred: Tensor, target: Tensor, resolved: Tensor, src: Tensor, dst: Tensor, bond_mask: Tensor) -> Tensor`:
    - Runs under `fp32_autocast_off(pred.device)`, broadcasts `(B, E)` to `(N, E)` via `_match_rows`.
    - Computes `valid = bond_mask & resolved.gather(1, src) & resolved.gather(1, dst)`, predicted and target Euclidean distances with `eps=1e-8`, and per-sample masked MSE `(N,)` (returning finite `0.0` connected to `pred` via `zero_hook` when `E == 0` or no valid edges exist).

- [ ] **Step 1: Write failing tests for CSR ligand/glycan automorphism resolution (incl. partial-resolution guard & combined 5-AA + ligand) and `bond_loss` (incl. `E_atom == 0`)**

```python
# tests/fold/test_losses.py
def test_resolve_symmetric_atoms_ligand_csr_automorphism_invariance():
    # Asymmetric anchor atoms + symmetric 4-atom phenyl/phosphate group with 2 automorphisms
    # Rigidly rotated + permuted prediction -> resolve_symmetric_atoms picks exact automorphism
    # giving zero MSE; when one symmetric atom is unresolved, swap is safely skipped.
    ...

def test_bond_loss_exact_mse_and_empty_edges_connected_zero():
    # 1) Known bond length error (1.5 Å vs 2.0 Å -> MSE 0.25) with one unresolved bond masked out
    # 2) Review Focus #5: E_atom == 0 returns finite 0.0 with finite zero gradient on pred
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_losses.py -k "ligand_csr or bond_loss" -q`
Expected: FAIL (`ImportError: cannot import name 'bond_loss'` / unexpected `sym_groups` kwarg).

- [ ] **Step 3: Implement CSR `sym_groups` handling in `resolve_symmetric_atoms` and `bond_loss` in `src/oplm/fold/losses.py`**

- Export `"bond_loss"` in `src/oplm/fold/losses.py::__all__`.
- Guard `sym_groups` index bounds (`perms` valid within `[0, A)`) and `n_perms >= 1` cleanly; keep zero Python overhead when `sym_groups is None` or all entries are `None`.
- In `bond_loss`, handle `E == 0` cleanly with `zero_hook = pred[:, :0].sum(dim=(1, 2)).float()` so `loss.backward()` stays connected to `pred` without NaN.

- [ ] **Step 4: Run loss tests (including Boltz-2 oracles), lint, format, and type check**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_losses.py -q && .venv/bin/ruff check src/oplm/fold/losses.py tests/fold/test_losses.py && .venv/bin/ty check src/oplm/fold/losses.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/losses.py tests/fold/test_losses.py
git commit -m "feat(fold): add general CSR ligand symmetry resolution and sparse bond_loss"
```

---

### Task 5: Modality-Weighted `diffusion_mse`, `interface_mse`, 30 Å/15 Å `smooth_lddt` & `plddt_loss`, and General `pae_loss`

**Files:**
- Modify: `src/oplm/fold/losses.py`
- Modify: `tests/fold/test_losses.py`

**Interfaces:**
- Consumes (Tasks 1–4): `MolType`, `fp32_autocast_off`, `weighted_rigid_align`, `_match_rows`, `masked_mean`, `token_frames`.
- Produces (`src/oplm/fold/losses.py`):
  - `LossWeights`: adds `bond: float = 0.0`, `interface_mse: float = 0.0`, `protein_mse: float = 1.0`, `dna_mse: float = 5.0`, `rna_mse: float = 5.0`, `ligand_mse: float = 10.0`.
  - `modality_atom_weights(mol_type: Tensor, atom_to_token: Tensor, coord_mask: Tensor, *, protein_weight: float = 1.0, dna_weight: float = 5.0, rna_weight: float = 5.0, ligand_weight: float = 10.0) -> Tensor`: returns `(B, A)` fp32 per-atom weights (`0.0` where `~coord_mask`).
  - `interface_atom_mask(coords: Tensor, asym_id: Tensor, atom_to_token: Tensor, valid_mask: Tensor, *, cutoff: float = 10.0, tile: int = 2048) -> Tensor`: runs under `fp32_autocast_off` and `torch.no_grad()` in row tiles (zero `(A, A)` allocation!), returning `(N, A)` bool marking valid atoms within `< cutoff` Å of at least one valid atom on a different `asym_id`.
  - `diffusion_mse(pred, target, weights, *, interface_mask: Tensor | None = None, interface_weight: float = 0.0) -> Tensor`: single global `weighted_rigid_align(target, pred.detach(), w)` + optional `interface_weight * interface_mse` term (exact `0.0` contribution when `interface_mask` is all-False or `interface_weight == 0.0`).
  - `smooth_lddt(pred, target, mask, *, cutoff: float = 15.0, tile: int = 2048, atom_mol_type: Tensor | None = None, na_cutoff: float = 30.0) -> Tensor`: per-row cutoff `na_cutoff` (`30.0 Å`) when atom `i` has `atom_mol_type in {MolType.DNA, MolType.RNA}`, else `cutoff` (`15.0 Å`).
  - `plddt_loss(logits, pred, target, resolved, atom_mask, token_mask, rep_atom_idx, *, cutoff: float = 15.0, atom_mol_type: Tensor | None = None, na_cutoff: float = 30.0) -> Tensor`: per-atom cutoff `na_cutoff` (`30.0 Å`) for DNA/RNA atoms, `cutoff` (`15.0 Å`) otherwise.
  - `express_in_frames(frames: Tensor, centers: Tensor, target_points: Tensor | None = None) -> Tensor`: expresses `target_points` (defaulting to `centers`) in each frame centered at `centers`.
  - `pae_loss(logits, pred, target, resolved, token_mask, frame_atom_idx, *, max_dist: float, frame_valid: Tensor | None = None, center_atom_idx: Tensor | None = None) -> Tensor`: masks frame rows `i` by `token_mask & frame_valid` (when given) and scores column `j`'s target position via `center_atom_idx` (defaulting to `frame_atom_idx[..., 1]`).

- [ ] **Step 1: Write failing tests for modality weights, `interface_mse` (multimer + monomer fallback), 30 Å/15 Å `smooth_lddt` & `plddt_loss`, and single-atom ion `pae_loss`**

```python
# tests/fold/test_losses.py
def test_modality_atom_weights_and_interface_mse_monomer_fallback():
    # Protein=1.0, DNA=5.0, RNA=5.0, LIGAND=10.0; unresolved atoms get 0.0
    # Interface mask marks cross-chain atoms < 10 Å only; monomer (all-False interface_mask)
    # with interface_weight=2.0 equals base diffusion_mse with finite gradients (Review Focus #4).
    ...

def test_smooth_lddt_and_plddt_use_30A_cutoff_for_nucleic_acids_and_15A_for_protein():
    # Two atoms 22 Å apart: ignored when both are PROTEIN (15 Å), scored when row atom is DNA/RNA (30 Å).
    # Verify both smooth_lddt and plddt_loss reflect the 22 Å pair only for DNA/RNA rows.
    ...

def test_pae_loss_and_plddt_loss_handle_single_atom_ion_with_frame_valid_false():
    # Review Focus #3: protein token 0 (valid frame, atoms 0..2) + ion token 1 (frame_valid=False,
    # frame_atom_idx=[0,0,0], center_atom_idx=3 at (8, 0, 0)):
    # 1) pae_loss masks row 1 (ion frame) completely, while column 1 scores atom 3 (NOT atom 0!).
    # 2) Perturbing ion logit row 1 produces zero gradient; perturbing column 1 at row 0 produces non-zero gradient.
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_losses.py -k "modality or 30A or single_atom_ion" -q`
Expected: FAIL (`ImportError` / unexpected keyword arguments).

- [ ] **Step 3: Implement modality weights, tiled `interface_atom_mask`, 30 Å/15 Å cutoffs, and `frame_valid`/`center_atom_idx` PAE in `src/oplm/fold/losses.py`**

- Export `"interface_atom_mask"` and `"modality_atom_weights"` in `__all__`.
- Ensure all existing Boltz-2 oracle tests in `tests/fold/test_losses.py` stay bitwise identical when new optional args are omitted.
- In `interface_atom_mask`, compact valid atoms per sample `n` and run tiled `torch.cdist` (`tile=2048`) checking `(d < cutoff) & (asym_tile[:, None] != asym_all[None, :])` under `torch.no_grad()` so peak memory is $O(k \cdot \text{tile})$.

- [ ] **Step 4: Run loss tests, lint, format, and type check**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_losses.py -q && .venv/bin/ruff check src/oplm/fold/losses.py tests/fold/test_losses.py && .venv/bin/ty check src/oplm/fold/losses.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/losses.py tests/fold/test_losses.py
git commit -m "feat(fold): add modality weights, interface MSE, 30A NA lDDT/pLDDT, and frame_valid PAE"
```

---

### Task 6: Wire M2 Losses, Chain-Permutation Alignment & All-Atom Training into `modeling_fold.py` and `training.py`

**Files:**
- Modify: `src/oplm/fold/modeling_fold.py`
- Modify: `src/oplm/fold/training.py`
- Modify: `tests/fold/test_modeling_train.py`, `tests/fold/test_training.py`, `tests/fold/test_training_distributed.py`, `tests/fold/_train_worker.py`

**Interfaces:**
- Consumes (Tasks 1–5): `align_chain_permutations`, `resolve_symmetric_atoms(..., sym_groups=...)`, `modality_atom_weights`, `interface_atom_mask`, `diffusion_mse(..., interface_mask=..., interface_weight=...)`, `smooth_lddt(..., atom_mol_type=...)`, `bond_loss`, `plddt_loss(..., rep_atom_idx=f.center_atom_idx, atom_mol_type=...)`, `pae_loss(..., frame_valid=t.frame_valid, center_atom_idx=f.center_atom_idx)`, `LossWeights`, `FoldRunConfig`, `StructureDataset`.
- Produces:
  - `OplmForFolding._train_branch`:
    - Diffusion losses: runs `align_chain_permutations(x_den, t.coords, t.resolved & f.atom_mask, t.plddt, t.homomer_refs)` -> `(t_perm_coords, t_perm_resolved, t_perm_plddt)` -> recomputes `coord_mask_s` from `(t_perm_resolved, t_perm_plddt, is_distillation)` -> `resolve_symmetric_atoms(..., sym_groups=t.sym_groups)` -> modality `w_s = modality_atom_weights(...)` -> optional `interface_atom_mask(...)` when `w.interface_mse > 0` -> `diffusion_mse`, `smooth_lddt(..., atom_mol_type=...)`, and `bond_loss` (added with `w.bond * bond_term` when `w.bond > 0.0`, logged as `metrics["bond"]`).
    - Confidence losses (when `run_conf`): runs `align_chain_permutations(rollout, t.coords, t.resolved & f.atom_mask, t.plddt, t.homomer_refs)` -> `(t_r_coords, t_r_resolved, t_r_plddt)` -> recomputes `r_coord_mask` -> `resolve_symmetric_atoms(..., sym_groups=t.sym_groups)` -> passes `f.center_atom_idx` and `atom_mol_type` to `plddt_loss`, passes `t_r_sym` and `r_coord_mask` to `pde_loss`, passes `t_r_sym`, `r_coord_mask`, `frame_valid=t.frame_valid`, `center_atom_idx=f.center_atom_idx` to `pae_loss`, and passes `t_r_resolved` to `resolved_loss`.
  - `FoldTask`: forwards `contiguous_prob`, `spatial_prob`, `interface_prob`, `atoms_per_token_budget` into `StructureDataset`, and forwards `loss_bond`, `interface_mse_weight`, `protein_mse_weight`, `dna_mse_weight`, `rna_mse_weight`, `ligand_mse_weight` into `TrainSettings.weights`.

- [ ] **Step 1: Write failing end-to-end tests for all-atom multimer forward/backward, asymmetrically cropped homomer invariance, ligand automorphism invariance, zero-bond safety, Trainer overfit + resume, and 2-rank DDP**

```python
# tests/fold/test_modeling_train.py
def test_train_branch_all_atom_multimer_with_bonds_ion_and_symmetry():
    # Real multi-chain complex: protein chain (with C2 side chains) + RNA chain +
    # covalently bonded multi-token ligand (with sym_atom_groups & token_bonds & atom_bonds) +
    # single-atom ion (frame_valid=False). Runs with loss_bond=1.0, interface_mse=0.5, confidence>0:
    # finite loss, finite grads on all trainable params, metrics["bond"] finite.
    ...

def test_train_branch_asymmetric_homomer_crop_and_ligand_symmetry_invariance(parsed):
    # Review Focus #1 & #5: asymmetric crop of 4hhb + swapped prediction matches unswapped loss
    # (and respects differing resolved masks between copies); E_atom==0 with loss_bond=1.0 is finite.
    ...

# tests/fold/test_training.py
def test_trainer_all_atom_multimer_overfit_and_resume(tmp_path, tiny_lm_dir):
    # Build a v2 Parquet shard containing protein+RNA+ligand+glycan+covalent bonds+ion+homodimer,
    # run Trainer with FoldTask (loss_bond=1.0, interface_mse_weight=0.5, crop_size=32), verify
    # zero collation OOB crashes across epochs, finite loss, and exact checkpoint resume.
    ...

# tests/fold/test_training_distributed.py
def test_two_rank_all_atom_multimer_ddp_step_with_bonds_and_homomers():
    # 2-rank gloo DDP over an all-atom multimer Parquet shard with homomer alignment, bond_loss,
    # interface_mse, and Muon/AdamW completes without unused-parameter or rank-desync errors.
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/test_modeling_train.py -k "all_atom or asymmetric_homomer" tests/fold/test_training.py -k "all_atom_multimer" -q`
Expected: FAIL.

- [ ] **Step 3: Wire M2 pipeline in `src/oplm/fold/modeling_fold.py` and `src/oplm/fold/training.py`**

- In `src/oplm/fold/modeling_fold.py`:
  - Update `_train_branch` to run `align_chain_permutations`, general `resolve_symmetric_atoms(..., sym_groups=t.sym_groups)`, `modality_atom_weights`, optional `interface_atom_mask`, 30 Å/15 Å `smooth_lddt` & `plddt_loss`, sparse `bond_loss`, and `frame_valid` + `center_atom_idx` in `pae_loss` / `plddt_loss`.
  - Note: in diffusion `_train_branch`, compute `x_gt` augmentation with modality weights `w_aug` (`modality_atom_weights(f.mol_type, f.atom_to_token, coord_mask, ...)`), run denoiser microbatches to get `x_den`, then when any `homomer_refs` entry is non-`None`, run `align_chain_permutations(x_den, t.coords, resolved, t.plddt, t.homomer_refs)` to obtain `(t_perm_coords, t_perm_resolved, t_perm_plddt)` (otherwise reuse `x_aug`, `resolved.repeat_interleave(S, 0)`, and `t.plddt.repeat_interleave(S, 0)` directly so monomer/heteromer numerics stay bitwise identical). Compute `coord_mask_s` from `(t_perm_resolved, t_perm_plddt, is_distillation)`, then pass `(x_den, t_perm_coords, coord_mask_s)` to `resolve_symmetric_atoms`, `diffusion_mse`, `smooth_lddt`, and `bond_loss`.
  - Add `"bond"` to `FoldTrainOutput.metrics` (set to `0.0` when `freeze` or `w.bond == 0.0` if skipped, or always compute `bond_loss` under `no_grad` when `w.bond == 0.0`? Better: compute `bond_loss` when `w.bond > 0.0` else `0.0` so zero overhead when `loss_bond == 0.0`!).
- In `src/oplm/fold/training.py`:
  - Forward `contiguous_prob`, `spatial_prob`, `interface_prob`, `atoms_per_token_budget` to `StructureDataset` in `build_dataloader`.
  - Forward `bond=run.loss_bond`, `interface_mse=run.interface_mse_weight`, `protein_mse=run.protein_mse_weight`, `dna_mse=run.dna_mse_weight`, `rna_mse=run.rna_mse_weight`, `ligand_mse=run.ligand_mse_weight` into `LossWeights` in `build_model`.

- [ ] **Step 4: Run fold training, distributed, lint, format, and type check**

Run: `TRITON_CACHE_DIR=/tmp/triton .venv/bin/python -m pytest tests/fold/ tests/fold/test_training_distributed.py -m "not slow" -q && .venv/bin/ruff check src/ tests/fold/ && .venv/bin/ty check src/`
Expected: PASS (plus run `tests/fold/test_training_distributed.py -q` directly to verify multi-rank gloo DDP).

- [ ] **Step 5: Commit**

```bash
git add src/oplm/fold/modeling_fold.py src/oplm/fold/training.py tests/fold/test_modeling_train.py tests/fold/test_training.py tests/fold/test_training_distributed.py tests/fold/_train_worker.py
git commit -m "feat(fold): wire multi-chain cropping, permutation alignment, and all-atom losses into training"
```

---

### Task 7: Documentation (`docs/FOLD.md`, `docs/config.md`) & Full Verification Gate

**Files:**
- Modify: `docs/FOLD.md`
- Modify: `docs/config.md`

**Interfaces:**
- Consumes (Tasks 1–6): all M2 `FoldRunConfig` fields (`contiguous_prob`, `spatial_prob`, `interface_prob`, `loss_bond`, `interface_mse_weight`, `protein_mse_weight`, `dna_mse_weight`, `rna_mse_weight`, `ligand_mse_weight`), `crop_complex`, `align_chain_permutations`, general `resolve_symmetric_atoms`, and all-atom losses.

- [ ] **Step 1: Update `docs/FOLD.md` and `docs/config.md`**

- Update `docs/FOLD.md` (*Package layout* adding `permutation.py`, *Training data* documenting `crop_complex` three-mode component-intact atom-budgeted cropping and `HomomerReference`, *Losses and training* documenting `align_chain_permutations`, CSR ligand/glycan atom symmetry, modality-weighted `diffusion_mse`, `interface_mse_weight`, 30 Å/15 Å `smooth_lddt`/`plddt_loss`, sparse `bond_loss`, and `frame_valid` + `center_atom_idx` in `pae_loss`/`plddt_loss`).
- Update `docs/config.md` (*Fold fields (`fold.*`)*) for `fold.contiguous_prob` (default `0.2`), `fold.spatial_prob` (`0.4`), `fold.interface_prob` (`0.4`), `fold.loss_bond` (`0.0`), `fold.interface_mse_weight` (`0.0`), `fold.protein_mse_weight` (`1.0`), `fold.dna_mse_weight` (`5.0`), `fold.rna_mse_weight` (`5.0`), and `fold.ligand_mse_weight` (`10.0`). Verify zero stale statements claiming single-chain cropping only.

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
git add docs/FOLD.md docs/config.md
git commit -m "docs(fold): document multi-chain cropping, chain-permutation alignment, and all-atom losses"
```
