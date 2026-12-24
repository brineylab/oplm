# `oplm.fold` v1 — All-Atom, Multimer, Modular Architecture Design

**Date:** 2026-12-23
**Status:** Approved on 2026-12-24 (supersedes the protein-only / monomer-only scope of `2026-12-05-fold-overhaul-design.md` and the milestone deferral table of `2026-10-11-fold-m2-pipeline-proof-design.md`, while retaining Phase 3's memory engineering and the core intent of `2026-10-07-structure-prediction-head-design.md`).
**Scope:** Refactor `src/oplm/fold/` into a clean, modular, YAML-configurable **all-atom** (proteins, DNA, RNA, small-molecule ligands, glycans, modified residues, covalent bonds) and **multimer-capable** single-sequence structure prediction head, removing remaining startup data-scanning/validation bloat and dead ESMFold2 parity restrictions so architecture and training ablations are as frictionless as OPLM's language-model stack.

---

## 1. Intent & Why Now

Two earlier passes over `src/oplm/fold/` left the codebase in an awkward middle state:

1. **Oct 2026 (M0–M2)** originally intended a general all-atom representation and multimers, then deferred multimers (M3) and ligands/nucleic acids (M5) to chase a fast monomer proof while accumulating ~5,500 lines of offline mmCIF/CCD curation, `evalsets/`, and ESMFold2-6B parity scaffolding.
2. **Dec 2026 (Overhaul Phases 1–3)** rightly purged that ~5,500 lines of offline curation and parity scaffolding, fixed six training/DDP bugs, and delivered a strong single-GPU memory stack (**5,632-token inference** for any sample count and **2,048-token checkpointed training** on one B200). However, Phase 1 over-corrected by stripping out `token_bonds`, `mol_type`, and the 24-atom nucleotide budget, locking `STRUCTURE_SCHEMA` to sequence-derived 20-AA proteins, banning Muon on fold runs, and leaving behind an unscalable full-dataset startup scan in `StructureDataset.__init__` plus rigid ESMFold2 module couplings.

Now that we are training OPLM fold heads from scratch—and want to empirically test modern folding innovations (asymmetric triangular bottlenecks, Early Diffusion Recycling, head-wise Muon, Pairformer/Triangle Attention vs. pair-only trunks, native-PyTorch Geometric MoE, and learned `SITE`/`CONTACT` interface conditioning)—we want v1 to be **all-atom and multimer from the ground up**, cleanly decoupled from offline data curation, and as experimentally composable as `src/oplm/model/`.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Full all-atom + multimer v1**: predict and train on complexes containing proteins, DNA, RNA, small-molecule ligands, glycans, modified residues, ions/cofactors, and explicit covalent bonds (including cyclic peptides, covalent inhibitors, glycan–protein linkages, and antibody–antigen complexes).
- **Strictly single-sequence (frozen LM or no-LM baseline)**: protein chains receive hidden states from a frozen OPLM (or temporary `esmc:`) language model, or `fold.lm: null` omits the LM stack altogether for clean LM-free baselines; DNA, RNA, ligands, glycans, and ions enter via atom/token features, covalent bonds, and relative-position features with zero MSA or structural-template machinery.
- **Single pre-tokenized all-atom Parquet contract from Milestone 1**: replace the legacy 9-column protein-only schema immediately; `StructureDataset.__init__` reads Parquet footers only (zero startup scan) and `_read_unit` slices Arrow/NumPy buffers directly (zero load-time sequence-to-atom reconstruction or schema validation).
- **OPLM-LM-grade experimental flexibility**: flat, typed `FoldConfig` + small factory builders + `configs/fold/base.yaml` overlays covering all six architectural/training axes (pair-only vs. Pairformer/TriAttn, asymmetric TriMul, dense vs. `F.grouped_mm` Geometric MoE, contractive vs. residual recurrence, EDR, head-wise Muon, Stage-1 confidence skip, additive `init_from`, and trunk `SITE`/`CONTACT` constraints).
- **Preserve single-GPU memory scaling & Fold-CP discipline**: maintain the Phase 3 B200 envelope (2,048-token checkpointed training, 4k–6k dense `w256` inference) and block-local pair-feature semantics for future Fold-CP (`#105`).
- **Clean-room permissive implementation**: all code remains MIT/Apache-2.0 compatible; ideas inspired by external reports (e.g., OFold, which is AGPL-3.0) are re-implemented cleanly from scratch with zero AGPL code or dependencies.

### Non-Goals
- MSA stacks, alignment search (MMseqs2/HMMER), or structural template search/embedders in v1.
- Raw wwPDB mmCIF/CCD ingestion, homology clustering, filtering, or split construction inside `oplm` (all curation happens upstream outside `oplm` when producing Parquet shards).
- Multi-GPU Fold-CP inference implementation (remains deferred to `#105`, though pair features stay block-local).
- Custom Triton MoE kernels (use PyTorch's native `torch.nn.functional.grouped_mm`, verified present in `torch 2.11.0+cu130`).
- Requiring heavy container-only evaluation stacks (`OpenStructure`, `PoseBusters`) inside training or core `uv` venvs.

### Anti-Goals (Failure Modes Even If Tests Pass)
- Maintaining two runtime Parquet schemas (protein-only + all-atom) in parallel.
- Scanning shard data columns in `StructureDataset.__init__` (breaks at multi-million-row distillation scale).
- Retaining dead ESMFold2 checkpoint-parity quirks or parameter-name constraints that distort ablations or block optimizer partitioning.
- Letting training import `rdkit` or parse raw CCD files.
- Crashing mid-epoch during collation because a nucleotide-rich crop exceeded a hardcoded atom budget.

---

## 3. Constraints

- **Toolchain**: Python `>=3.11`, `torch>=2.10,<2.12` (native `torch.nn.functional.grouped_mm` available on CUDA in 2.11; CPU/eager fallback required for tests), `transformers>=4.45,<5.4`, `cuequivariance-torch>=0.12.0` (`triangle_multiplicative_update` and `triangle_attention`), `FlexAttention` static shape buckets (`dynamic=False`, 64-entry recompile cap).
- **Dependency boundary**:
  - Core training: zero chemistry dependencies (PyTorch + PyArrow + NumPy only).
  - Standard polymers at inference (20 AA + UNK + 4 RNA + 4 DNA + UNK_NA): zero extra chemistry dependencies via an expanded packaged `reference_conformers.json`.
  - Non-standard chemistry at inference (SMILES ligands, CCD codes, glycans, modified residues, covalent bonds): optional inference extra (`rdkit` + existing `gemmi` for local CCD lookup and mmCIF writing).
  - Complex evaluation: pure-Python/PyTorch inter-chain clash checks, symmetry-aware BiSyRMSD, and lDDT-PLI, plus pip-installable `DockQ` behind an optional eval extra.
- **Repo contracts**: `ruff check src/`, `ruff format --check src/`, `ty check src/`, and existing MLM regression tests must stay clean. `docs/FOLD.md` and `tests/test_docs.py` update alongside behavior changes.

---

## 4. Approaches Considered

### Approach A: In-Place Modular Evolution of `src/oplm/fold/` (mirroring `src/oplm/model/`) — **Selected**
Keep the existing `src/oplm/fold/` package and Phase 3 memory infrastructure (`map_rows`, on-demand `relpos`, precomputed DiT `pair_biases`, contracted confidence readouts, nested loop+block checkpointing, sparse-tiled `smooth_lddt`) and refactor in place with a flat, typed `FoldConfig`, small factory builders (`make_pair_block`, `make_recurrence`, `make_fold_ffn`), a single pre-tokenized all-atom Parquet contract from Milestone 1, and coarse atom-length bucketing inside FlexAttention's 64-shape cache.

- *Why selected:* Reuses 100% of verified B200 memory engineering, kernels, `Trainer`/EMA/Slurm plumbing, and Boltz-2 math oracles; matches `src/oplm/model/`'s proven config+factory pattern; gives full combinatorial freedom to mix OFold, ESMFold2, and OpenDDE ideas in YAML without duplicating memory optimizations across parallel model classes. Intentionally breaks legacy protein-only fold checkpoints/shards at M1 (acceptable since no production OPLM fold checkpoint exists yet).

### Approach B: Separate Per-Architecture Model Registry (`PairOnlyFolder` / `PairformerFolder` / `OFormerFolder`)
Keep data/losses/trainer shared, but maintain separate model classes and configs per architectural family behind a `fold.arch` registry.

- *Rejected because:* Blocks hybrid ablations (e.g., ESMFold2 contractive recurrence + asymmetric TriMul + OFold EDR + Pairformer single-track + MoE DiT only) without multiplying classes or duplicating Phase 3 memory optimizations across every class, and diverges from `src/oplm/model/`.

### Approach C: Ragged / Zero-Padding Tensor Pipeline (`NestedTensor` / varlen end-to-end)
Replace padded fixed-shape batches with ragged variable-length tensors across trunk and diffusion.

- *Rejected because:* Directly fights our GPU kernel stack—cuEquivariance TriMul and static-shape FlexAttention (`dynamic=False`, where dynamic shapes cost 2–5× on B200) require dense padded tensors. Coarse atom-length bucketing under Approach A captures most of the atom-memory savings on protein-heavy batches without risking the 2,048-token / 5,632-token B200 memory envelope.

---

## 5. Detailed Design

### 5.1 Excised Junk & Lifted Restrictions (Milestone 1)

Remove the following immediately in Milestone 1:

1. **Legacy data-scanning & reconstruction junk**:
   - Delete `StructureDataset.__init__`'s full-dataset column scan (`sequences`, `atom_resolved`) and `_eligible_chain_indices` in `src/oplm/fold/data/dataset.py`.
   - Delete the protein-only 9-column `STRUCTURE_SCHEMA`, `from_chains_and_atoms`, and sequence-derived `row_to_complex` Python reconstruction in `src/oplm/fold/data/complex.py`, plus `featurize_complex`'s 16-list Python atom-by-atom re-encoding loop in `src/oplm/fold/data/featurize.py`.
   - Remove eager full-set loading into Python dicts + atom-name string re-validation in `src/oplm/fold/eval/{targets,monomer}.py`, and clean any untracked `evalsets/__pycache__` remnants.
2. **Arbitrary config & optimizer restrictions**:
   - Remove the `train.optimizer != "adamw"` ban in `validate_fold_compat` (`src/oplm/config.py`) and replace the silent AdamW override in `load_config` with an auto-layered packaged **`src/oplm/configs/fold/base.yaml`** merged by `load_config` between `train/base.yaml` and user `--config`/CLI overrides whenever a `fold:` block is present (keeping `oplm`'s single-`--config` CLI unchanged across `oplm train` and `oplm slurm generate`). `src/oplm/configs/fold/base.yaml` clears MLM's μP defaults (`optimizer: adamw`, `lr: 1e-3`, `adam_eps: 1e-8`, `adamw_lr_mult: 1.0`, `weight_decay_to_init: 0.0`, `embedding_weight_decay: 0.0`, `muon_adjust_lr_fn: match_rms_adamw`, `mup_depth_lr_exponent: 0.0`) while letting any run YAML or CLI override switch freely to `train.optimizer=muon` or any other value.
   - Remove the `crop_size >= 128 and crop_size % 128 == 0` hard ban in `FoldRunConfig.__post_init__` (`src/oplm/config.py`); allow any `crop_size >= 1` and handle CUDA FlexAttention padding-to-128 inside the collator/model (`pad_tokens_to_multiple`, default `128` on CUDA, `1` on CPU).
   - Lift the `diffusion_atom_heads == atom_encoder_heads` constraint and shared `atom_width` coupling in `FoldConfig` (`src/oplm/fold/configuration_fold.py`); expose explicit `input_atom_width`, `input_atom_heads`, `diffusion_atom_width`, `diffusion_atom_heads`, and `inputs_token_width` (no longer hardcoded to `token_width // 2`).
   - Replace untyped `FoldRunConfig.model: Any = field(default_factory=dict)` with a validated `FoldConfig` construction path in `load_config` (mirroring `OplmConfig` validation via `_reject_unknown_keys`, enabling clean CLI dotlist overrides like `fold.model.edr_enabled=true` on top of `src/oplm/configs/fold/base.yaml`).
3. **Dead ESMFold2 parity quirks**:
   - Split `TriangleMultiplication.proj_bundle` (`D -> 4D`) into separate signal (`proj_in_signal: cz -> 2*ch`) and gate (`proj_in_gate: cz -> 2*ch`) linears (decoupling `trimul_hidden_width` from `pair_width` and cleanly separating signal from sigmoid gates for Muon; `fused_trimul` already takes `p_in_weight` and `g_in_weight` separately).
   - Replace the ESMFold2 double-residual quirk in `ConfidenceHead._score` (`scored = pair + delta`) with clean single-residual `scored = self.folding_trunk(...)` by default (`confidence_single_residual: bool = True`).
   - Make `AtomAttention` Q/K/V dtype configurable (`atom_attn_dtype: "fp32" | "bf16"`, default `"bf16"` matching fast FlexAttention on CUDA, or `"fp32"` for precision ablations) rather than hardcoded for upstream parity.
   - Replace `atom_ffn_hidden`'s opaque `((expansion * (width // 3) * 2) + 255) // 256 * 256` formula with an explicit `atom_ffn_hidden_size: int | None` (defaulting to `round_up_to(int(8 * width / 3), 64)` or `expansion * width` via `make_fold_ffn`).
   - Auto-skip the 20-step no-grad diffusion rollout and `ConfidenceHead` forward during training whenever `loss_confidence == 0.0` (or `confidence_enabled=False`).

---

### 5.2 Pre-Tokenized All-Atom Parquet Contract & Zero-Scan Loader (Milestone 1)

`oplm` owns and defines **`STRUCTURE_SCHEMA` (v2)** as the authoritative on-disk contract; all raw mmCIF parsing, CCD/RDKit conformer generation, bioassembly expansion, quality filtering, homology clustering, and split assignment live **upstream outside `oplm`** and write self-contained Parquet shard directories conforming to this schema—one row per biomolecular complex (monomer or multimer).

#### Canonical Token Vocabulary, Molecule Types & Modified-Residue / Bond Semantics (`src/oplm/fold/data/vocab.py`)
AF3/Boltz-compatible 33-class token vocabulary:
- `0`: `<pad>`, `1`: `<gap>` (reserved), `2..21`: 20 standard amino acids (`ALA`..`VAL`), `22`: `UNK` (unknown protein / atom-tokenized ligand / glycan / non-standard residue), `23..26`: RNA (`A`, `G`, `C`, `U`), `27`: `UNK_RNA`, `28..31`: DNA (`DA`, `DG`, `DC`, `DT`), `32`: `UNK_DNA`.
- `MolType` (`int8`): `0 = PROTEIN`, `1 = DNA`, `2 = RNA`, `3 = LIGAND` (small molecules, glycans, ions, cofactors, covalent modifiers).
- **Tokenization & chemistry semantics *(design call — AF3/Boltz/OFold standard conventions, mirrored identically by `inference_featurize.py`)***:
  - **Standard amino acids and standard RNA/DNA nucleotides**: 1 token per residue (up to 14 heavy atoms for protein, up to 23 heavy atoms for nucleotides; `max_atoms_per_token = 24`).
  - **Atom-tokenized modified residues inside a polymer chain** (e.g., `SEP`, `TPO`, `PTR`, or atom-tokenized `MSE`): 1 token per heavy atom (`token_atom_count == 1`), all sharing one `atom_ref_space_uid`. They retain their polymer chain's `token_mol_type` (`PROTEIN` for modified amino acids → `1.0` MSE weight and `15 Å` lDDT cutoff; `DNA`/`RNA` for modified nucleotides → `5.0` MSE weight and `30 Å` lDDT cutoff), use `token_res_type = UNK` (`22`, or `UNK_RNA`/`UNK_DNA`), and for modified protein residues set `token_lm_pos = res_idx + 1` pointing to that residue's slot in `protein_sequences` (encoded via its parent 1-letter code or `X`) so every heavy-atom token inherits its chain LM context.
  - **Non-polymer ligands, glycans, and ions**: 1 token per heavy atom (`token_atom_count == 1`), sharing one `atom_ref_space_uid` per chemical component, with `token_mol_type = LIGAND (3)`, `token_res_type = UNK (22)`, `token_lm_pos = -1` (zero LM features), and `10.0` MSE weight.
  - **`token_bonds_{src,dst}`**: explicit / non-standard inter-token covalent bonds **only**—all internal bonds between atom-tokenized tokens (ligands, glycans, modified residues), polymer–ligand / polymer–glycan linkages, disulfides, cyclic peptide closures, and covalent junctions linking atom-tokenized residues to adjacent standard polymer residues. Ordinary sequential linear peptide and phosphodiester backbone bonds between standard polymer residues are excluded (already encoded by `d_res = ±1` in `relpos`).
  - **`atom_bonds_{src,dst}`**: all supervised non-standard covalent heavy-atom bonds (ligand/glycan internal bonds, polymer–ligand/glycan linkages, disulfides, cyclic closures, and modified-residue internal/junction bonds). `has_clash` excludes any inter-chain atom pair present in `atom_bonds` OR whose tokens are connected in `token_bonds`.

#### `STRUCTURE_SCHEMA` v2 (Arrow Schema in `src/oplm/fold/data/complex.py`)

| Column | Arrow Type | Shape / Semantics |
|---|---|---|
| `id` | `string` | Unique complex/entry identifier |
| `is_distillation` | `bool` | `True` for predicted/teacher structures, `False` for experimental |
| `chain_ids` | `list<string>` | Label chain IDs, length `C` |
| `chain_mol_types` | `list<int8>` | Dominant `MolType` per chain, length `C` |
| `protein_sequences` | `list<string>` | Full 1-letter protein sequence per chain (`""` for non-protein chains; length `C`) |
| `token_res_type` | `list<int8>` | Token vocab ID `0..32`, length `L` |
| `token_mol_type` | `list<int8>` | `MolType` per token (`0..3`), length `L` |
| `token_asym_id` | `list<int32>` | Chain index `0..C-1` per token, length `L` |
| `token_entity_id` | `list<int32>` | Entity index per token (shared by homo-oligomer copies / identical ligands), length `L` |
| `token_sym_id` | `list<int32>` | Copy index `0..k-1` within entity, length `L` |
| `token_residue_index` | `list<int32>` | 0-based residue/component index within chain, length `L` |
| `token_center_atom` | `list<int32>` | Flat atom index of token center (`CA` protein, `C1'` NA, self for atom-token), length `L` |
| `token_rep_atom` | `list<int32>` | Flat atom index of distogram/PDE rep atom (`CB`/`CA` protein, `C4`/`C2` NA, self for atom-token), length `L` |
| `token_atom_start` | `list<int32>` | Start offset into atom arrays, length `L` |
| `token_atom_count` | `list<int32>` | Number of atoms in token, length `L` |
| `token_frame_atoms` | `list<int32>` | Flat `3 * L` atom indices `(a, b, c)` defining each token's PAE frame (N/CA/C, C1'/C3'/C4', or local bonded triplet) |
| `token_frame_valid` | `list<bool>` | Whether token `i` has a valid 3-atom frame (e.g. `False` for single-atom ions), length `L` |
| `token_lm_pos` | `list<int32>` | 1-based position inside the chain's `protein_sequences[asym_id]` row (`<cls>` is 0); `-1` for non-protein tokens, length `L` |
| `atom_coords` | `list<float32>` | Flat `3 * A` ground-truth XYZ coordinates in Å (`0.0` where unresolved) |
| `atom_resolved` | `list<bool>` | Experimental/resolved mask, length `A` |
| `atom_plddt` | `list<float32>` | Nullable per-atom teacher confidence in `[0, 1]` (defaults to `1.0` where resolved if null), length `A` |
| `atom_element` | `list<uint8>` | Atomic number `1..127`, length `A` |
| `atom_charge` | `list<int8>` | Formal charge, length `A` |
| `atom_name_chars` | `list<uint8>` | Flat `4 * A` pre-encoded `ord(c) - 32` atom-name bytes |
| `atom_ref_pos` | `list<float32>` | Flat `3 * A` pre-centered reference conformer coordinates (RDKit/CCD computed upstream) |
| `atom_ref_space_uid` | `list<int32>` | Reference conformer group ID per atom (shared across all atoms of one residue/ligand/glycan component), length `A` |
| `token_bonds_src` | `list<int32>` | Inter-token covalent bond source token indices, length `E_tok` (undirected; stored once or symmetrically, symmetrized on scatter) |
| `token_bonds_dst` | `list<int32>` | Inter-token covalent bond destination token indices, length `E_tok` |
| `atom_bonds_src` | `list<int32>` | Supervised covalent bond source atom indices (for `bond_loss`), length `E_atom` |
| `atom_bonds_dst` | `list<int32>` | Supervised covalent bond destination atom indices, length `E_atom` |
| `sym_atom_groups` | `list<int32>` | Nullable flat CSR-packed per-component atom automorphism permutations for ligand/glycan symmetry (optional; null means use built-in 5-AA planar $C_2$ table only) |
| `sym_group_offsets` | `list<int32>` | Nullable offsets into `sym_atom_groups` describing `(component_atoms, num_perms)` (optional) |

`oplm.fold.data.complex` provides `MolecularComplex` plus lightweight serialization helpers (`complex_to_row`, `rows_to_table`, `row_to_complex`) so external curation scripts can import the schema directly.

#### Zero-Scan Streaming `StructureDataset`
- `StructureDataset(ShardedProteinDataset)` inherits `ShardedProteinDataset.__init__` **without reading any Parquet data columns**: startup reads only Parquet footers (`num_rows` per row group), scaling instantly to 10M+ structures across any DDP world size.
- `_read_unit` reads one row group via PyArrow and slices directly to NumPy arrays (using Arrow zero-copy / list-offset views rather than `to_pylist()` Python loops), applies cropping + per-`ref_space_uid` random conformer rotations, and yields `FoldExample`.
- **Long protein chains for the LM**: when a protein chain's sequence exceeds `lm_max_chain_length`, instead of silently dropping the complex at startup, `_build_lm_row` slices a contiguous window of length `lm_max_chain_length` centered on the cropped tokens' residue span (clamped to `[0, seq_len]`) and remaps `token_lm_pos` into that window. Short/normal chains still pass the full chain to the LM as before.
- **Coarse atom-length bucketing**: rather than padding every batch to worst-case `24 * crop_size` (which wastes ~42% atom compute/VRAM on protein-only batches), `collate_examples` pads atoms to the batch's max atom count rounded up to `atom_bucket_multiple` (default `512`, clamped to `<= atom_budget`). At `crop_size=384` (max 9,216 atoms), there are at most 18 distinct atom buckets—fitting comfortably inside FlexAttention's 64-entry static compile cache while saving substantial memory/compute on protein batches. Setting `atom_bucket_multiple=None` reverts to fixed `atoms_per_token_budget * crop_size`.

---

### 5.3 Multi-Chain & All-Atom Cropping, Rotations & Atom Budgeting (Milestone 2)

`src/oplm/fold/data/crop.py` replaces single-chain `crop_chain` with `crop_complex(complex, crop_size, *, atom_budget, contiguous_prob, spatial_prob, interface_prob, generator)`:

1. **Three cropping modes** (probabilities configurable in `FoldRunConfig`, default `contiguous=0.2, spatial=0.4, interface=0.4`; single-chain complexes fall back from `interface` to `spatial`):
   - **Contiguous multi-chain crop** (AF3/Boltz algorithm): randomly order chains, allocate contiguous slices within the remaining token budget (biasing toward keeping whole chains and **always keeping non-polymer ligand/glycan components intact**—never bisecting a small molecule).
   - **Complex spatial crop**: sample a random resolved token center across the complex, rank all tokens by Euclidean distance to that center (unresolved tokens last), and keep up to `crop_size` tokens while keeping multi-token non-polymer components intact (include all tokens of the same `ref_space_uid` together or stop before exceeding budget).
   - **Spatial-interface crop**: find inter-chain contact pairs (`asym_i != asym_j`, center-atom distance $< 15\text{ Å}$, computed in row chunks if `L > 2048`), sample one interface token uniformly as the crop center, and run the same component-intact spatial selection around it.
2. **Atom-budget enforcement inside cropping**: while adding tokens/components to the crop, track cumulative `token_atom_count` against `atom_budget` (`atoms_per_token_budget * crop_size`, default `24 * crop_size`) and stop adding tokens before exceeding the atom budget. Collation therefore never crashes mid-epoch on nucleotide-heavy crops.
3. **Rigid-body per-`ref_space_uid` conformer rotations**: at featurization time (`generator is not None`), draw one random $SO(3)$ rotation per unique `atom_ref_space_uid` (NOT per token!), so multi-token ligands, glycans, and atom-tokenized modified residues rotate as intact rigid reference conformers.
4. **Bond remapping**: `MolecularComplex.select_tokens(tokens)` remaps `token_bonds_{src,dst}` and `atom_bonds_{src,dst}`, keeping only edges with both endpoints inside the crop, and compacts `sym_atom_groups` to kept components.

---

### 5.4 Modular Model Architecture (`FoldConfig` + Six Experimental Axes)

`FoldConfig(PretrainedConfig)` (`src/oplm/fold/configuration_fold.py`) becomes the single flat, typed configuration class for all fold architecture knobs—validated in `load_config` alongside `FoldRunConfig` and layered on top of packaged `src/oplm/configs/fold/base.yaml`.

#### Axis 1: Trunk & Pair Blocks (`trunk.py`, `trimul.py`, `triattn.py`, `ffn.py`)
- **Asymmetric Triangle Multiplication (`trimul.py`)**:
  - `pair_width: int = 256` (persistent pair residual width $c_z$) decoupled from `trimul_hidden_width: int | None = None` ($c_h$; defaults to `pair_width`, supports e.g. `256 -> 128` or `512 -> 128`).
  - Separate `proj_in_signal` (`cz -> 2*ch`) and `proj_in_gate` (`cz -> 2*ch`) projections, `norm_mix` (`ch`), `proj_emit` (`ch -> cz`), `proj_gate` (`cz -> cz`). Dispatches directly to `cuequivariance_torch.triangle_multiplicative_update` when both `cz % 32 == 0` and `ch % 32 == 0` on CUDA (verified supported by cuEq ≥ 0.12), else staged reference.
- **Pair-Only vs. Pairformer Trunk (`trunk.py`, `triattn.py`)**:
  - `trunk_block_type: Literal["pair_only", "pairformer"] = "pair_only"`.
  - `"pair_only"` (ESMFold2): `tri_mul_out -> tri_mul_in -> pair_transition` (no single track).
  - `"pairformer"` (AF3/OFold/OpenDDE): `tri_mul_out -> tri_mul_in -> tri_attn_start -> tri_attn_end -> pair_transition` + single track (`pair_biased_single_attn -> single_transition`, width `single_width: int = 384`, `single_heads: int = 16`).
  - `TriangleAttention` (`triattn.py`): `tri_attn_head_dim: int = 32`, `tri_attn_heads: int = 4`, dispatches to `cuequivariance_torch.triangle_attention` on CUDA (`auto`) with dense/Flex fallback on CPU and row-chunked inference where memory-bounded.
  - **Non-trunk Pairformer plumbing *(design call)***: `lm_encoder` and `coda_blocks` always stay `pair_only` (TriMul + dense transition) to keep pre/post-trunk memory bounded. When `trunk_block_type == "pairformer"`, `s` is initialized from `s_inputs` + projected LM single mix (`LanguageModelShim.mix`, or `s_inputs` alone when `fold.lm is None`), recycled alongside `z`, and fed into `DiffusionConditioning.single` via AF3-style `concat[s_trunk, s_inputs] -> LN -> Linear` (plain `s_inputs` when `"pair_only"`). In `ConfidenceHead`, `confidence_block_type: "pair_only" | "pairformer"` defaults to `"pair_only"` (using `RowAttentionPooling(z)`); in `"pairformer"` mode, `plddt_weight`/`resolved_weight` read directly from the confidence single track (bypassing `RowAttentionPooling`).
- **Swappable Norm, Dropout & FFN Factories (`ffn.py`)**:
  - `norm_type: Literal["layernorm", "rmsnorm"] = "layernorm"` (fp32 internals).
  - `dropout_mode: Literal["row_shared", "line", "none"] = "row_shared"` (`line` drops whole rows on TriMul/TriAttn-start and whole columns on TriAttn-end, per AF3/OFold).
  - `pair_ffn_type` / `single_ffn_type` / `diffusion_ffn_type`: `"swiglu" | "geglu" | "relu2" | "moe"`.

#### Axis 2: Recurrence / Recycling (`trunk.py`)
- `recurrence_type: Literal["contractive", "residual", "none"] = "contractive"`:
  - `"contractive"` (ESMFold2 `parcae`): learned per-channel decay `a`, continuous input matrix `B`, truncated-normal `z0`, `out_proj` + `coda_blocks`, truncated BPTT through last `recurrence_grad_loops` (default 2). **Hybrid Pairformer + contractive *(design call)***: when combined with `trunk_block_type="pairformer"`, `z` uses contractive `parcae` dynamics while `s` recycles via lightweight zero-initialized AF3 residual recycling (`s_init + s_recycle_proj(LN(s_prev))`).
  - `"residual"` (AF3/OFold): starts from `z = 0` (and `s = 0` for Pairformer), each recycle adds `proj(LN(z_prev))` (zero-initialized; and `s_recycle_proj(LN(s_prev))` for Pairformer) to `z_init + lm_enc`, runs trunk, with `recurrence_grad_loops` (typically 1) carrying gradients.
  - `"none"`: single pass, no recycling.
- Loop count distribution (`recurrence_distribution: "poisson" | "uniform"`, bounds `[min, max]`) drawn from the existing rank-identical step-indexed generator so DDP ranks stay lock-stepped.

#### Axis 3: LM Shim, Optional No-LM Mode, Atom Conditioning, `token_bonds` & `SITE`/`CONTACT` Constraints
- **Optional no-LM baseline (`fold.lm: null`) & all-atom LM masking (`lm_shim.py`)**:
  - `FoldRunConfig.lm: str | None = "esmc:esmc_600m"` and `FoldConfig.use_lm: bool = True` (automatically `False` when `fold.lm is None`): when disabled, `OplmForFolding` omits `LanguageModelShim` and `lm_encoder` cleanly (`inject = z_init`), and `FoldTask.build_model` / `oplm fold predict` run without attaching an LM—enabling direct "no-LM vs. OPLM vs. ESM-C" ablations where the trunk folds purely from `InputsEmbedder` sequence, atom features, relpos, and bonds.
  - When `use_lm=True`, `frozen_lm_hidden_states` runs the frozen LM only on protein chains (`protein_sequences[c] != ""`). If a batch has zero protein chains (e.g., RNA–ligand complex), it skips the LM forward and returns zeros. Gathered states are multiplied by `(token_mol_type == PROTEIN) & token_mask`, so DNA/RNA/ligand/glycan tokens strictly receive zero LM features.
  - `lm_mix_type: Literal["static_softmax", "input_gated", "last_layer"] = "static_softmax"`: `"input_gated"` computes per-token softmax weights over LM layers from local token features; `"last_layer"` reads only the final LM hidden state (no layer-mix weights).
- **Decoupled input vs. diffusion atom encoders (`atoms.py`)**:
  - `input_atom_width: int = 128`, `input_atom_heads: int = 4` vs. `diffusion_atom_width: int = 128`, `diffusion_atom_heads: int = 4` (allows e.g. OFold's `128` input / `512` denoiser split). `InputsEmbedder` builds input RoPE; `StructureHead.prepare` reuses it when `(diffusion_atom_width // diffusion_atom_heads) == (input_atom_width // input_atom_heads)` and builds its own 3D RoPE table otherwise.
- **Zero-held-memory `token_bonds` pair feature (`pair.py`, `atoms.py`)**:
  - `FoldFeatures` stores sparse `token_bonds_src/dst` `(B, E_tok)` + `token_bonds_mask` `(B, E_tok)` (NOT a dense `(B, L, L)` tensor!).
  - Inside `InputsEmbedder` (and `ConfidenceInputEmbedder` if enabled), `token_bond_rows(sl)` scatters active bonds hitting query slice `sl` into a tiny `(B, len(sl), L, 1)` chunk and projects via `nn.Linear(1, pair_width, bias=False)` inside `map_rows`—**0 held pair units** at inference and 100% block-local for Fold-CP.
- **Optional trunk `SITE` / `CONTACT` interaction constraints (`interactions.py`, Milestone 3) *(exact semantics: design call matching OFold schema v1)***:
  - Enabled by `interaction_constraints_enabled: bool = False`.
  - **Obligation definitions**:
    - One `SITE` obligation is `(source, partner_chain)`, where `source` is a polymer residue (all tokens of that residue) or a named non-polymer heavy-atom token on chain `A` and `partner_chain` is a distinct physical chain `B`, asserting `min_{a ∈ source, b ∈ B} ||x_a - x_b|| <= 4.5 Å`. `SITE_forward[u, j] = 1` for all `u ∈ source_tokens, j ∈ partner_tokens`; `SITE_transpose` is its transpose (`SITE_transpose[j, u] = 1`).
    - One `CONTACT` obligation is an unordered token pair `(i, j)` asserting `min_{a ∈ i, b ∈ j} ||x_a - x_b|| <= 4.5 Å`; `CONTACT_symmetric[i, j] = CONTACT_symmetric[j, i] = 1`.
  - Injects these 3 binary pair channels `[SITE_forward, SITE_transpose, CONTACT_symmetric]` into `z_init` before trunk recycling via two zero-initialized, bias-free linear projections (`interaction_site: 2 -> pair_width`, `interaction_contact: 1 -> pair_width`), computed row-chunked from sparse obligations (0 held pair units).
  - **Training sampling & hinge losses**: per complex, sample one mutually exclusive mode (`50% none / 20% single_source_site / 20% random_site / 10% contact`, configurable) from ground-truth contacts `<= 4.5 Å`—where `single_source_site` picks one chain as source and reveals a random subset of its interface residues/atoms targeting a partner chain (unilateral epitope/paratope or pocket conditioning), `random_site` independently samples bilateral interface sites across both partners, and `contact` samples a small subset of inter-chain contacting token pairs. Auxiliary heavy-atom hinge losses `L_SITE` and `L_CONTACT` evaluate on denoised coordinates `x_den` unweighted across all diffusion samples $\sigma$ (same convention as `smooth_lddt`).

#### Axis 4: Diffusion & Early Diffusion Recycling (`diffusion.py`)
- **Early Diffusion Recycling (EDR)**:
  - Config knobs: `edr_enabled: bool = False`, `edr_sigma_threshold: float = 16.0`, `edr_train_max_passes: int = 10`, `edr_eval_passes: int = 2`.
  - Adds bias-free `edr_norm = LayerNorm(token_width)` and zero-initialized `edr_proj = nn.Linear(token_width, token_width, bias=False)` inside `StructureHead` (`token_transformer` wrapper).
  - For samples with $\sigma \ge \text{edr\_sigma\_threshold}$, runs `token_transformer` $D$ times (`u_j = T(h0 + edr_proj(edr_norm(r_{j-1})))`, `r_j = stopgrad(u_j)` for $1 \le j < D$ under `torch.no_grad()`, gradient only through pass $D$). `AtomEncoder` and `AtomDecoder` still run once.
  - **Training sample sorting**: per complex, sort the $S$ noise draws into `[sigma < threshold, sigma >= threshold]` before slicing diffusion microbatches; draw a rank-identical high-noise loop count $D_t \sim U\{1..D_{\max}\}$ per micro-step so pure low-noise microbatches execute in 1 pass and DDP ranks stay synchronized.
- **Precision**: `StructureHead.{prepare,denoise,sample}` coordinates, EDM preconditioning, Kabsch alignment, residual stream, and all losses remain strictly fp32 (`fp32_autocast_off`, TF32 off by default in PyTorch); `atom_attn_dtype` defaults to `"bf16"` and can be switched to `"fp32"` via config.

#### Axis 5: Native-PyTorch Geometric MoE (`moe.py`, `ema.py`, Milestone 3)
- Implemented cleanly from scratch using **`torch.nn.functional.grouped_mm`** on CUDA (with a simple fp32/eager loop fallback on CPU for unit tests—zero custom Triton or AGPL kernels).
- **Module scope & CUDA dtype contract *(design call)***:
  - `pair_ffn_type="moe"` applies to `folding_trunk` pair blocks (`lm_encoder`, `coda_blocks`, and `DiffusionConditioning` transitions stay dense); `single_ffn_type="moe"` applies to `folding_trunk` single blocks (Pairformer mode); `diffusion_ffn_type="moe"` applies to `DiffusionTransformer` token blocks (`AtomBlock.mlp` stays dense); **`ConfidenceHead` always stays dense (non-MoE)** so candidate ranking is deterministic and free of routing shifts.
  - Because CUDA `torch.nn.functional.grouped_mm` in PyTorch 2.11 requires `bfloat16` inputs/weights for differentiable execution, when `diffusion_ffn_type="moe"` runs inside fp32 `StructureHead`, `GeometricMoE` casts expert GEMM operands to `bfloat16` around `F.grouped_mm` and casts the output delta back to `float32` (mirroring `atom_attn_dtype="bf16"`, while keeping coordinates, EDM preconditioning, router affinities, and the residual stream in `float32`).
- Config knobs: `moe_num_shared: int = 1`, `moe_num_routed: int = 8` (or `16`, `64`), `moe_top_k: int = 2`, `moe_expert_hidden_size: int | None` (defaults to `ffn_hidden // (num_shared + top_k)` to match dense active FLOPs), `moe_diversity_floor: float = 4.0`, `moe_bias_lr_global: float = 1e-3`, `moe_bias_lr_group: float = 1e-4`, `moe_bias_leak: float = 0.99`, `moe_bias_clip: float = 0.05`.
- **Routing & auxiliary-loss-free balancing**:
  - Sigmoid router affinities `a = sigmoid(h @ W_router)` (computed in fp32) + detached selection bias `b = b_global + b_group[g(u)]` → `top_k` selection; gating weights renormalized over *unbiased* affinities `a` (no auxiliary load-balancing loss).
  - **Modality-group diversity floor**: 4 groups on 1D tracks (`protein, dna, rna, ligand`) and 14 unordered intra/inter-chain groups on 2D pair tracks (4 intra + 10 inter); updates `b_group` via Shannon-entropy effective expert count $D_g = \exp(-\sum q_{g,e}\log q_{g,e})$ whenever $D_g < D_{\min}$.
  - **Checkpoint replay safety**: a lightweight contextvar flag suppresses routing-stat accumulation during activation-checkpoint backward recomputation so counts aren't double-counted.
  - **DDP sync & EMA router biases**: `TrainTask` gains an optional `after_optimizer_step(model, stepped: bool)` hook (no-op for MLM). On `FoldTask`, when `stepped=True` and MoE is enabled, it `all_reduce`s accumulated expert counts across DDP ranks and updates `b_global` and `b_group`. In `src/oplm/training/ema.py`, buffers marked `_ema_average = True` (the router bias buffers) receive the same EMA update (`decay=0.999`) instead of being overwritten by `sync_ema_buffers`, eliminating EMA/router mismatch jitter.
  - At inference, pair-level MoE transitions run through `map_rows(..., inference_chunk_size)` to keep transient HBM bounded.

#### Axis 6: Confidence, Optimizer (Head-Wise Muon) & Additive `init_from`
- **Confidence head (`confidence.py`)**:
  - `max_atoms_per_token: int = 24` (covers all standard nucleotides up to 23 heavy atoms).
  - `confidence_enabled: bool = True`; during training, if `not confidence_enabled` or `loss_confidence == 0.0`, skip both the 20-step no-grad rollout and the confidence head completely.
  - Add `complex_iplddt` (mean pLDDT over inter-chain interface atoms within 10 Å of another chain) and `has_clash` (deterministic inter-chain heavy-atom clash indicator computed on predicted coordinates) to `ConfidenceOutput`.
- **Head-wise Muon + AdamW (`src/oplm/training/optim.py`)**:
  - Lift the Muon ban in `validate_fold_compat`.
  - Generalize `partition_optimizer_params` using module-type and attribute tags (no fragile name substrings):
    - **Always AdamW**: 1D/scalar params (norms, biases, `layer_weights`, `log_delta`, `log_state_decay`), `nn.Embedding`, identity-initialized recurrence weights (`_init_identity` / `input_matrix_continuous`), `AdaptiveLayerNorm` projections (`gate_proj`, `shift_proj`), `AtomBlock.adaln_linear`, sigmoid gates (`attn_gate`, `mlp_gate`, `gate_proj`, `proj_gate`, `proj_in_gate`), MoE routers, and output heads (`distogram_head`, `atom_decoder.output_linear`, `pae_head`, `pde_head`, `plddt_weight`, `resolved_weight`).
    - **Muon (when `optimizer="muon"`)**: all remaining 2D hidden weight matrices (TriMul signal/emit projections, TriAttn projections, pair/single/DiT/atom FFN & MoE expert weights, attention V/O, conditioning projections), with **per-head orthogonalization** (`_muon_num_heads` reading `parent.heads` on attention modules rather than `model_config.num_attention_heads`) for multi-head `q_proj` and `k_proj`.
    - Supports `match_rms_adamw` ($0.2\sqrt{\max(m,n)}$) at shared LR with AdamW (no forced `adamw_lr_mult=0.333`).
- **Additive `load_initial_head` (`src/oplm/fold/training.py`)**:
  - Mirror `src/oplm/training/initialization.py` (`OPLM.evo` / loop extensions): allow `train.init_from` to load a checkpoint into a new stage that enables newly added zero-initialized or freshly activated modules (`edr_enabled`, `interaction_constraints_enabled`, `confidence_enabled` turning from `False` to `True`, or stage-mutable dropout/loop/schedule/sampling knobs), validating that all core tensor shapes match and that any `missing_keys` belong exclusively to the newly enabled feature set.

---

### 5.5 Multi-Chain & All-Atom Losses (Milestone 2)

All losses run in fp32 with outer autocast disabled (`src/oplm/fold/losses.py`):

1. **Full-complex chain-permutation alignment for homomultimers & multi-copy ligands (`align_chain_permutations`, AF3 SI §4.2 / Boltz-2)**:
   - Whenever a complex has any `entity_id` with `>= 2` chain copies, `StructureDataset` / `FoldTargets` attaches a compact uncropped ground-truth reference bundle for the repeated-entity chains (atom coords, resolved mask, residue/entity/asym/atom-slot mapping) alongside the cropped `FoldTargets`. Single-chain and pure-heteromer examples carry `None`/empty with zero overhead.
   - Runs under `torch.no_grad()` before coordinate, smooth-lDDT, and confidence losses: aligns the predicted crop against the uncropped complex via a greedy anchor-chain alignment, then solves the minimum-squared-distance copy assignment within each repeated `entity_id` equivalence class (both homomeric polymer chains and identical multi-copy ligands) and gathers the exact matching ground-truth residue/atom coordinates from the assigned physical copies—even when spatial-interface crops slice two homomer copies asymmetrically.
   - Single-chain and pure-heteromer complexes short-circuit in $O(1)$.
2. **General atom-level symmetry resolution (`resolve_symmetric_atoms`)**:
   - Retains fast vectorized planar $C_2$ side-chain resolution (`ARG`, `ASP`, `GLU`, `PHE`, `TYR`) and extends it to apply optional per-component ligand/glycan automorphism permutations from `sym_atom_groups` / `sym_group_offsets` (choosing the minimum-error permutation per component after rigid alignment on non-swappable anchor atoms).
3. **Modality-weighted `diffusion_mse`**:
   - Per-atom weights from `token_mol_type` (`protein_weight=1.0`, `dna_weight=5.0`, `rna_weight=5.0`, `ligand_weight=10.0`, configurable in `FoldRunConfig`), applied to both `weighted_rigid_align` and MSE reduction.
   - Optional **`interface_mse_weight`** (default `0.0` in Stage 1, tuned in multimer/Ab–Ag stages): identifies valid reference atoms within 10 Å of a valid atom on another chain (computed once per example under `no_grad` in row tiles) and adds `interface_mse_weight * interface_weighted_MSE` under the same global alignment and EDM weight.
4. **Modality-aware `smooth_lddt` & `plddt_loss`**:
   - Per-row distance cutoff: `30.0 Å` when atom `i` belongs to DNA or RNA (`mol_type in {1, 2}`), `15.0 Å` otherwise. Uses the existing tiled sparse discovery so autograd never materializes dense `(A, A)` distance matrices.
5. **Sparse `bond_loss`**:
   - Mean squared error between predicted and reference bond lengths over valid `atom_bonds_{src,dst}` edges (`loss_bond` weight, default `0.0` if no bonds or configurable e.g. `1.0` in Stage 2+). $O(E_{\text{atom}})$ gather, zero `(A, A)` allocation.
6. **General `pae_loss` frames**:
   - Consumes `token_frame_atoms (B, L, 3)` and `token_frame_valid (B, L)` directly—handles proteins, RNA/DNA, and multi-atom ligands uniformly while masking out single-atom ions (`token_frame_valid == False`).
7. **Distillation & `resolved` masking**:
   - Unchanged semantics: `coord_mask = resolved & (~is_distillation | (plddt >= min_distillation_plddt))` (for distillation complexes with intact ligands, upstream sets ligand `atom_plddt = 1.0`), and `resolved_loss` averages over experimental complexes (`~is_distillation`) only.
8. **Interaction constraint hinge losses (Milestone 3, when enabled)**:
   - `L_SITE = mean(relu(d_min - 4.5) / 4.5)` and `L_CONTACT = mean(relu(d_min - 4.5))` on predicted heavy-atom coordinates, weighted by `loss_interaction_site` and `loss_interaction_contact`.

---

### 5.6 All-Atom Inference & Complex Evaluation (Milestone 3)

#### All-Atom Inference (`predict.py`, `data/inference_featurize.py`, `cli.py`)
- **Input formats**:
  - Retain concise CLI positional protein chains (`A:MVLS... B:ACDE...`) for quick protein folding.
  - Add `--input <recipe.json|yaml>` supporting full biomolecular complexes:
    - `protein`, `dna`, `rna` sequences (with optional `copies` and 0-based `modifications: [{position, ccd}]`).
    - `smiles` ligands and `ccd` components (small molecules, ions, glycans).
    - Explicit covalent `bonds` (inter- or intra-chain, including cyclic peptides and glycan–protein linkages).
    - Optional `interaction_constraints` (`sites`, `contacts`) when using a constraint-enabled checkpoint.
- **Chemistry dependency isolation**:
  - Expand packaged `reference_conformers.json` to include standard RNA (`A, G, C, U`) and DNA (`DA, DG, DC, DT`) + `UNK_RNA`/`UNK_DNA` templates (zero extra deps for any standard protein/NA complex).
  - Lazy-import `rdkit` (ETKDG 3D conformer + bond/element/charge extraction for SMILES/modified residues/glycans) and `gemmi` (reading a user-supplied or cached CCD `components.cif.gz` when a CCD code is requested) strictly inside the inference featurizer, behind an optional extra (`oplm[fold-chem]`). Raise a clear install message only when an input actually needs it.
- **Clash-penalized candidate ranking**:
  - `has_clash`: pure-PyTorch inter-chain heavy-atom clash detector (flags inter-chain non-bonded heavy-atom pairs closer than `r_vdw_i + r_vdw_j - 1.5 Å` or `< 1.03 Å` for S–S, excluding explicit covalent bonds).
  - `ranking_score = 0.8 * iptm + 0.2 * ptm - 100.0 * has_clash` for complexes (`ptm - 100.0 * has_clash` for monomers), plus per-chain-pair `pair_chains_iptm` for ligand–pocket ranking.
- **All-atom `write_mmcif`**:
  - Full periodic table element symbols (`1..118`), `ATOM` for standard polymer residues vs. `HETATM` for ligands/glycans/ions/non-standard residues, proper entity setup (polymer vs. non-polymer vs. branched), and `_struct_conn` records for explicit covalent bonds.

#### Complex & All-Atom Evaluation (`src/oplm/fold/eval/`)
- Keep `fold_monomer` (updated to consume `STRUCTURE_SCHEMA` v2 + report clash rate alongside TM-score, CA/all-atom lDDT, pLDDT, pTM).
- Add **`fold_complex`** (registered in `oplm.eval.registry` for in-training eval and usable offline via `oplm fold eval --mode complex`):
  - **Polymer–polymer interfaces** (Prot–Prot, Ab–Ag, Prot–DNA, Prot–RNA; category cohorts passed as separate `--data name=path` eval sets): `DockQ` (pip-installable optional extra) + inter-chain heavy-atom clash check → report both unfiltered and **clash-penalized DockQ ≥ 0.23 success rate**, mean DockQ, clash rate, ipTM, pLDDT (Top-1 and Oracle when `num_samples > 1`).
  - **Protein–ligand / glycan / macrocycle interfaces** (separate `--data name=path` eval sets): pure-Python/PyTorch symmetry-aware **BiSyRMSD** (pocket-aligned ligand RMSD minimized over ligand automorphisms), **lDDT-PLI** (protein–ligand interface lDDT), and intermolecular steric clash / vdW overlap check → report joint `(BiSyRMSD < 2.0 Å & lDDT-PLI > 0.8 & clash-free)` Top-1 and Oracle success rates.
  - All eval target loaders stream directly from `STRUCTURE_SCHEMA` v2 Parquet shards without loading full datasets into Python dicts upfront.

---

## 6. Milestones & Acceptance Criteria

| Milestone | Scope | Acceptance Criteria |
|---|---|---|
| **M1 — Cleanup, All-Atom Schema & Experiment Harness** | Excise startup shard scan, legacy 9-col schema, Muon ban, ESMFold2 couplings/quirks; land `STRUCTURE_SCHEMA` v2 + footer-only `StructureDataset` + coarse atom bucketing; refactor `FoldConfig` + auto-layered `src/oplm/configs/fold/base.yaml` + module factories; support optional `fold.lm: null` no-LM baselines; implement asymmetric TriMul, `PairformerBlock` (`TriangleAttention` + single track), `ResidualRecurrence`, EDR + sample sorting, head-wise Muon on fold, Stage-1 confidence skip, additive `init_from` | Fast CPU suite, `ruff`, `ty`, and MLM regressions clean; `StructureDataset.__init__` touches Parquet footers only; B200 verification of asymmetric TriMul (`256/128`, `512/128`), Pairformer, EDR, head-wise Muon, and no-LM baseline (loss decreases on real fixture overfit, 2,048-crop training and 5k+ inference preserved) |
| **M2 — Multi-Chain & All-Atom Core** | Multi-chain contiguous / spatial / spatial-interface atom-budgeted cropping; per-`ref_space_uid` conformer rotations; long-chain LM windowing; row-chunked sparse `token_bonds` + `mol_type` LM zero-masking (incl. zero-protein complexes); full-complex uncropped-GT homomultimer chain-permutation alignment (AF3/Boltz-2); general ligand/glycan + 5-AA symmetry; modality-weighted `diffusion_mse`, 30 Å/15 Å `smooth_lddt`/`plddt`, sparse `bond_loss`, general `pae_loss` frames, `interface_mse_weight` | Real multi-chain + nucleic-acid + ligand + glycan + covalent-bond Parquet test fixtures pass forward, backward, DDP overfit, and resume; zero collation OOB crashes under random crops; asymmetrically cropped homomer chain-swap and ligand-automorphism invariance tests pass |
| **M3 — All-Atom Inference, Complex Eval, Constraints & MoE** | Expanded AA+RNA+DNA `reference_conformers.json`; JSON/YAML all-atom inference (`rdkit`+`gemmi` optional extra); full periodic-table `write_mmcif` (`ATOM`/`HETATM`/`_struct_conn`); clash-penalized ranking + `complex_iplddt`; `fold_complex` eval (DockQ, clashes, BiSyRMSD, lDDT-PLI); trunk `SITE`/`CONTACT` conditioning + hinge losses; `F.grouped_mm` Geometric MoE (1D/2D modality diversity floor, checkpoint-replay guard, DDP router-bias sync, EMA router-bias buffers) | End-to-end inference + mmCIF round-trip on protein multimer, Prot–DNA, Prot–RNA, Prot–ligand (SMILES & CCD), cyclic peptide, and glycoprotein; `fold_complex` scores real complex fixtures; `SITE`/`CONTACT` and MoE configs train, checkpoint, EMA-export, and resume cleanly on CPU + GPU |

---

## 7. Left to the Implementation Plans / Builder

The following details are intentionally left to the per-milestone implementation plans (no further product decisions required unless a constraint surprises us):
- Exact internal module/file splits (`ffn.py`, `moe.py`, `triattn.py`, `interactions.py`, `data/vocab.py`, `data/inference_featurize.py`).
- Exact `sym_atom_groups` / `sym_group_offsets` CSR integer packing layout and test fixture construction scripts.
- Exact `FoldConfig` field defaults and YAML preset files under `configs/fold/`.
- Whether `DockQ` lives in `oplm[eval]` or `oplm[fold-eval]` and whether `rdkit` lives in `oplm[fold-chem]` or `oplm[fold]` (so long as training never requires either).
- Exact greedy anchor-chain heuristic details and small-group solver for `align_chain_permutations`, and element van der Waals radius table constants for pure-Python clash checks.
- Backward-compatibility migration of existing test fixtures (`tests/fixtures/fold/structures.parquet`) into `STRUCTURE_SCHEMA` v2.
