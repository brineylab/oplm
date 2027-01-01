# Structure Prediction Head (`oplm.fold`)

Architecture, data, training, and evaluation contract for the all-atom folding head (`OPLMFold`),
in the role [architecture.md](architecture.md) plays for the language model. Field types and
defaults live in [config.md](config.md#fold-fields-fold) and `src/oplm/configs/fold/base.yaml`;
methods provenance and benchmark sweeps live in [methods/fold.md](methods/fold.md).

## Package layout

```
src/oplm/fold/
├── configuration_fold.py   # FoldConfig (modular widths, blocks, recurrence, EDR, confidence, chunking)
├── modeling_fold.py        # OplmFoldPreTrainedModel, OplmForFolding, optional frozen-LM ownership
├── lm_shim.py              # per-layer norm + proj, configurable layer mix, all-atom protein masking
├── esmc.py                 # temporary frozen ESM-C stand-in (FrozenEsmC, load_esmc; extra oplm[esmc])
├── pair.py                 # block-local pair features (relative positions, outer ops, sparse token_bonds)
├── ffn.py                  # norm, FFN (SwiGLU/GeGLU/relu2/moe), Transition, dropout, map_rows factories
├── moe.py                  # GeometricMoE (F.grouped_mm BF16 / eager fallback), modality routing, bias sync
├── trimul.py               # asymmetric triangle multiplication + cuEquivariance dispatch
├── triattn.py              # starting/ending triangle attention + cuEquivariance dispatch
├── trunk.py                # PairOnlyBlock, PairformerBlock, PairStack, contractive/residual/none recurrence
├── interactions.py         # trunk SITE/CONTACT constraint rows, zero-init embedder, sampler, hinge losses
├── clash.py                # periodic-table symbols (1..118), tiled vdW has_clash, complex_iplddt
├── atoms.py                # decoupled atom encoder/decoder, 3D RoPE, inputs embedder
├── attention.py            # pair-biased / sliding-window attention: FlexAttention + dense oracle
├── diffusion.py            # DiT, EDR recycling wrapper, EDM schedule, Karras sampler
├── confidence.py           # pair-only/pairformer confidence + distogram heads, pTM/ipTM, clash/ipLDDT
├── permutation.py          # HomomerChainRef/Reference, Kuhn-Munkres assignment, chain-permutation alignment
├── losses.py               # modality-weighted MSE, smooth lDDT, bond, distogram & confidence losses (fp32)
├── training.py             # FoldTask, build_fold_config, additive load_initial_head, require_fold
├── predict.py              # fold(), fold_complex(), rank_samples(), mmCIF writer, expandable-segments helper
├── cli.py                  # oplm fold predict | eval | compare
├── data/
│   ├── vocab.py            # 33-class all-atom token vocabulary, MolType, atom-name encoding
│   ├── reference_conformers.json  # 31 canonical codes: 20 AA + UNK, 4 RNA + UNK_RNA, 4 DNA + UNK_DNA
│   ├── ccd.py              # packaged reference conformer templates + vocab re-exports
│   ├── complex.py          # STRUCTURE_SCHEMA v2 (32-col Parquet), ChainInfo, MolecularComplex
│   ├── crop.py             # multi-chain atom-budgeted crop_complex + single-chain crop_chain helpers
│   ├── featurize.py        # ChainSpec (predict) or vectorized MolecularComplex -> FoldFeatures (+ FoldTargets)
│   ├── inference_featurize.py  # ComplexSpec JSON/YAML loader, CCD/SMILES conformer resolution, covalent bonds
│   ├── collate.py          # FoldBatch with token padding multiple & coarse atom bucketing
│   └── dataset.py          # zero-scan footer-only StructureDataset on Parquet shards
└── eval/
    ├── metrics.py          # TM-score and lDDT with explicit correspondence and masking
    ├── targets.py          # row-group streaming monomer target loader from STRUCTURE_SCHEMA v2
    ├── monomer.py          # fold and score one chain; score tables, summaries, comparison
    ├── complex_eval.py     # streaming v2 complex loader, BiSyRMSD, lDDT-PLI, lazy DockQ, Top-1 & Oracle
    └── tasks.py            # fold_monomer and fold_complex eval tasks (in-training scoring; EMA when enabled)
tests/fold/                 # mirrors src/oplm/fold/; tests/fixtures/fold/structures.parquet
tests/fold/oracles/         # frozen Boltz-2 loss functions the losses are checked against
```

Dependency direction: `oplm.fold` imports core packages; core imports `oplm.fold` only at two lazy
boundaries: CLI registration in `src/oplm/cli.py` and `FoldTask` auto-selection in
`src/oplm/training/trainer.py` when `cfg.fold` is set. Ported modules name their Biohub source in
their module docstring; [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) carries the Apache 2.0
text.

## Triangle multiplication

`TriangleMultiplication` (`trimul.py`) decouples the persistent pair residual width (`pair_width`,
$c_z$) from the inner contraction width (`trimul_hidden_width`, $c_h$, defaulting to `pair_width`).
Parameters are `norm_start`, `norm_mix` (LayerNorm or RMSNorm per `norm_type`, eps `1e-5`), separate
`proj_in_signal` (`cz -> 2*ch`) and `proj_in_gate` (`cz -> 2*ch`) linears (no biases;
`proj_in_gate` and `proj_gate` are tagged `_is_sigmoid_gate = True` so Muon keeps sigmoid gates on
AdamW), `proj_emit` (`ch -> cz`), and `proj_gate` (`cz -> cz`). The staged reference forward has
three stages:

1. `trimul_pre` (pointwise): fp32-internal norm, signal and gate projections, sigmoid gate,
   pair mask → `left`, `right`, `zn`.
2. `trimul_contract` (the only cross-row/column op): outgoing
   `out[i,j] = Σ_k left[i,k]·right[j,k]`, incoming `out[i,j] = Σ_k left[k,i]·right[k,j]`, fp32
   accumulation, chunked over output rows (`chunk_size`, default 64). Chunking bounds forward /
   no-grad memory only; under autograd the reference saves both fp32 operands. The pair block must
   be square (`I == J`).
3. `trimul_post` (pointwise): fp32-internal norm, `proj_emit`, output gate.

Stages 1 and 3 are block-local by construction (tested on random sub-blocks), preserving the
discipline required for future Fold-CP sharding.

Dispatch (`resolve_trimul_path`) is explicit, per call, from device/dtype/width/backend:

| Path | When | Backward |
| --- | --- | --- |
| `reference` | CPU, no cuEquivariance, `norm_type != "layernorm"`, either `pair_width` or `trimul_hidden_width` not a multiple of 32, unsupported dtype, or `backend="reference"` | autograd through the staged reference |
| `fused_autograd` | CUDA + cuEquivariance with `backend="auto"`, `norm_type == "layernorm"`, supported dtype (`fp32`/`bf16`/`fp16`), and both widths multiples of 32 | cuEquivariance library backward |

`TriangleMultiplication.backend` accepts `"auto"` (default) or `"reference"`. On one B200 with
cuEquivariance 0.12.0+ and bf16 (pinned benchmark report at
[`bench-kernels-b200.json`](https://github.com/brineylab/oplm/blob/a86b2b3/docs/fold/bench-kernels-b200.json)),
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
- `TriangleAttention` (`triattn.py`): starting-node (row) and ending-node (column) triangular
  self-attention (`tri_attn_heads`, `tri_attn_head_dim`), controlled by **`FoldConfig.trimul_backend`**
  (`"auto"` or `"reference"`, wired in `PairformerBlock`). On CUDA with `"auto"`, dtype in
  `{fp32, bf16, fp16}`, `head_dim <= 128`, and `head_dim % 8 == 0`, it dispatches to
  `cuequivariance_torch.triangle_attention` (passing `kv_lengths` on Blackwell SM100f), falling
  back to an fp32-softmax dense reference otherwise.

For `pair_biased_attention` and `sliding_window_attention`, `FoldConfig.attention_backend="auto"`
(`"auto" | "flex" | "dense"`) selects compiled FlexAttention with block masks on CUDA and the dense
oracle on CPU (FlexAttention has no CPU backward). Q/K/V dtypes are never changed by these functions.

**Compilation and shapes.** `_compiled_flex` uses `torch.compile(..., dynamic=False)`, so every
new `(B, H, N, d, dtype, grad_mode)` specialization compiles once (~1 s on a B200). A
dynamic-shape graph runs 2–4× slower forward and 2.5–5× slower forward+backward on token and atom
shapes from 384 to 32768. Past dynamo's recompile limit (`ensure_flex_recompile_limit`: `512`
per-frame, `1024` accumulated), FlexAttention would silently run eagerly and materialize the full
score matrix, so `_flex` raises on limit hit, resets dynamo, and recompiles afresh (#107).
`fold.pad_tokens_to_multiple` (default `128` on CUDA, `1` on CPU) and coarse `512`-atom bucketing
(`fold.atom_bucket_multiple`, default `512`, plus `cuda_atom_pad_multiple` on CUDA inference and
evaluation) keep training and evaluation shape counts well inside the `512`-entry cache; `PairStack`
and diffusion callers pass precomputed `BlockMask`s once per stack pass.

## Model and prediction

`FoldConfig` (`configuration_fold.py`) is the single flat, typed configuration class for all head
widths, block counts, modularity toggles, diffusion/sampler schedules, `max_atoms_per_token = 24`
(all-atom capacity covering protein heavy atoms up to 14 and standard nucleotides up to 23),
`inputs_token_width` (defaults to `token_width // 2`, giving `single_inputs_width =
inputs_token_width + num_res_types`, `417` by default), and `inference_chunk_size` (default `128`).
`OplmForFolding` (`modeling_fold.py`, `base_model_prefix = "oplm_fold"`) owns the inputs embedder
(`input_embedder`), optional LM shim (`language_model`) and `lm_encoder`, folding trunk
(`folding_trunk`), recurrence module (`parcae`), distogram head, diffusion structure head
(`structure_head`), and optional confidence head (`confidence_head`).

- **Modular architecture axes (`ffn.py`, `trunk.py`, `triattn.py`, `atoms.py`).**
  - *Trunk blocks:* `trunk_block_type` selects `"pair_only"` (default: `tri_mul_out -> tri_mul_in
    -> pair_transition`) or `"pairformer"` (adds `tri_attn_start -> tri_attn_end` and a single track
    with `single_width`, `single_heads`, and pair-biased gated single attention). `lm_encoder` and
    `coda_blocks` always remain `pair_only`. Under `"pairformer"`, `DiffusionConditioning`
    conditions on `concat[s_trunk, s_inputs]`.
  - *Norms, dropout, and FFNs:* `norm_type` (`"layernorm"` or `"rmsnorm"`, fp32 internals)
    switches all `make_fold_norm` sites (`AtomAttention`/`AtomBlock` always use `F.rms_norm`, and
    `AdaptiveLayerNorm` always uses `F.layer_norm` on `a`, applying `make_fold_norm` only to
    `cond_norm`); `dropout_mode` (`"row_shared"`, `"line"`, or `"none"`); and `pair_ffn_type`,
    `single_ffn_type`, `diffusion_ffn_type` (`"swiglu"`, `"geglu"`, `"relu2"`, or `"moe"`).
  - *Geometric MoE (`moe.py`).* Selecting `"moe"` for `pair_ffn_type`, `single_ffn_type`, or
    `diffusion_ffn_type` replaces the dense FFN with `GeometricMoE` (shared + top-`k` routed
    SwiGLU experts with aux-loss-free global and per-group load balancing; see
    [config.md](config.md#fold-model-fields-foldmodel) for all `moe_*` defaults). Scope is strictly
    restricted: `lm_encoder`, `coda_blocks`, `DiffusionConditioning`, `AtomBlock.mlp`, and
    `ConfidenceHead` always stay dense (`force_dense_ffn=True`). On CUDA when `width % 8 == 0` and
    `expert_hidden % 8 == 0`, routed tokens dispatch through BF16 `F.grouped_mm`; otherwise they
    use an eager loop (passing empty `(0, D)` slices through unused experts for DDP). Routing uses
    fp32 sigmoid affinities plus detached persistent buffers `bias_global` and `bias_group`
    (unbiased affinities for gating weights), enforcing per-group diversity floors across 4 1D
    modality groups (`single_transition` / `DiffusionTransformer`) and 14 2D modality groups
    (`pair_transition`). `moe_checkpoint_context()` prevents double-counting during activation
    checkpoint replay; `router` stays on AdamW (`_is_output_head = True`) while expert weights use
    Muon. `FoldTask.after_optimizer_step` calls `sync_and_update_biases` across DDP ranks, and EMA
    averages both buffers via `_ema_average_buffers`.
  - *Trunk `SITE` / `CONTACT` interaction constraints (`interactions.py`).* Setting
    `interaction_constraints_enabled = true` adds zero-initialized, bias-free `site_proj` (`2 ->
    pair_width`) and `contact_proj` (`1 -> pair_width`) on `InputsEmbedder` over 3 block-local
    channels computed on `row_slice`: `[SITE_forward, SITE_transpose, CONTACT_symmetric]`. Both
    run unconditionally so DDP `find_unused_parameters=False` stays safe on `mode="none"` batches.
    Training samples obligations from resolved ground-truth heavy atoms (`cutoff = 4.5 Å`,
    `max_sites = 32`, `max_contacts = 16`, honoring `fold.min_distillation_plddt`) across 4 modes
    (`fold.interaction_*_prob` summing to `1.0`), supervised by fp32 hinge losses
    `fold.loss_interaction_site` and `fold.loss_interaction_contact` (knobs in
    [config.md](config.md#fold-fields-fold)).
  - *Recurrence:* `make_recurrence` selects `recurrence_type`: `"contractive"` (default, learned
    per-channel decay and input matrix with `coda_blocks`), `"residual"` (zero-initialized
    `z_recycle_proj(norm(z_prev))`), or `"none"` (single pass). Under `"pairformer"`, the single
    track recycles via a zero-initialized residual projection (`s_recycle_norm` / `s_recycle_proj`).
    Training loop counts follow `recurrence_distribution` (`"poisson"` or `"uniform"`).
  - *Decoupled atom encoders:* `input_atom_width` and `input_atom_heads` (defaulting to
    `atom_width` and `atom_encoder_heads`) are independent of `diffusion_atom_width` and
    `diffusion_atom_heads` (defaulting to `atom_width` and `4`); `atom_ffn_hidden_size` overrides
    the atom FFN hidden width explicitly; `atom_attn_dtype` selects `"bf16"` (default) or `"fp32"`
    for Q/K/V and 3D RoPE tables.
  - *Sparse `token_bonds`:* `FoldFeatures` stores sparse `token_bonds_src/dst/mask` rather than a
    dense `(B, L, L)` tensor; `token_bond_rows` (`pair.py`) scatters active bonds per row slice
    inside `InputsEmbedder` (zero held pair memory, block-local for Fold-CP).
  - *Early Diffusion Recycling (EDR):* `edr_enabled` (`false` by default) adds bias-free `edr_norm`
    and zero-initialized `edr_proj` on `StructureHead` to iterate `token_transformer` on high-noise
    draws (`σ >= edr_sigma_threshold`, default `16.0`): `edr_train_max_passes` (`10`) during
    training (earlier passes under `torch.no_grad()`, gradient only through the final pass) and
    `edr_eval_passes` (`2`) at inference. `AtomEncoder` and `AtomDecoder` still run once.
  - *Confidence head:* `confidence_enabled` (`true` by default) instantiates `ConfidenceHead`;
    `confidence_block_type` selects `"pair_only"` (default, `RowAttentionPooling`) or `"pairformer"`
    (reading `plddt_weight`/`resolved_weight` directly from the confidence single track);
    `confidence_single_residual` (`true` by default) uses `scored = folding_trunk(...)` instead of
    ESMFold2's `pair + delta` double residual (`false`).
- **Optional frozen LM & all-atom masking (`lm_shim.py`).** Setting `fold.lm: null` sets
  `use_lm = false`, omitting `LanguageModelShim` and `lm_encoder` completely for LM-free baselines.
  When `use_lm = true`, the frozen LM lives outside the module parameter tree via `attach_lm` /
  `lm_name_or_path` so it never appears in trainable parameters, optimizer state, or EMA copies
  (`__deepcopy__` shares the frozen LM reference). `from_pretrained` (including `device=...` and
  subsequent `.to()` / `.cuda()` / `.cpu()` moves on the head) keeps an auto-resolved LM on the
  head's device (`bf16` on CUDA, `fp32` on CPU, reloading `esmc:*` across device types so
  load-time kernels match); an explicitly attached LM (`attach_lm(lm)` or `from_pretrained(...,
  lm=lm)`) keeps the caller's device and dtype. `lm_mix_type`
  selects `"static_softmax"` (default), `"input_gated"`, or `"last_layer"`.
  `frozen_lm_hidden_states` skips the LM forward and returns zeros on zero-protein batches, and
  strictly zeroes gathered states outside `token_mask & (mol_type == MolType.PROTEIN) &
  (lm_positions > 0)`.
- **Temporary ESM-C stand-in (`esmc.py`).** `fold.lm: esmc:esmc_600m` (via optional extra
  `oplm[esmc]`, Python ≥ 3.12) wraps `biohub/ESMC-*` as `FrozenEsmC` so pilot training runs can
  exercise the fold head before a production OPLM checkpoint is ready. Once an OPLM base checkpoint
  replaces ESM-C, `esmc.py` and the `esmc` extra can be removed.
- **All-atom prediction, confidence, and mmCIF output (`predict.py`, `clash.py`,
  `data/inference_featurize.py`).**
  - *Protein chains:* `featurize()` builds protein `FoldFeatures` from `ChainSpec` sequences (one
    LM row per chain with BOS/EOS; atoms padded to 32; tokens padded to 128 on CUDA).
  - *All-atom complexes (`fold_complex`, `--input`):* `load_complex_spec()` loads `.json`, `.yaml`,
    or `.yml` recipes describing:
    - `polymers`: `{chain_id, mol_type: protein|dna|rna, sequence, copies=1, modifications=[{position, ccd}]}`
    - `ligands`: `{chain_id, ccd | smiles, copies=1}` (exactly one of `ccd` or `smiles`)
    - `bonds`: explicit covalent links `{chain_a, res_a, atom_a, chain_b, res_b, atom_b}` (0-based
      residue indices; `0` for ligands)
    - optional `sites` (`{chain, partner_chain, residue?, atom?}`) and `contacts`
      (`{chain_a, res_a, chain_b, res_b, atom_a?, atom_b?}`), placed either at top level or inside
      `interaction_constraints: {sites, contacts}` (not both); supplying them requires
      `interaction_constraints_enabled = true` on the loaded checkpoint.
    Standard protein, DNA, and RNA residues resolve from the packaged
    `data/reference_conformers.json` (31 canonical codes: 20 AA + `UNK`, 4 RNA + `UNK_RNA`, 4 DNA +
    `UNK_DNA`). Non-standard CCD codes resolve from `--ccd <path>` (a local `.cif`/`.cif.gz` file
    or directory via `gemmi`). Optional extra `oplm[fold-chem]` (`rdkit`) is lazy-imported only for
    SMILES ligands or CCD entries lacking coordinates; standard AA+RNA+DNA complexes and
    `gemmi`-readable CCDs with coordinates need zero extra chemistry dependencies.
  - *Confidence and clash-penalized ranking (`clash.py`, `confidence.py`):* `ConfidenceOutput`
    reports `complex_iplddt` (mean `plddt_per_atom` over inter-chain interface atoms `< 10 Å`,
    reusing `interface_atom_mask`) and `has_clash` from pure-PyTorch upper-triangle tiled
    `compute_has_clash` (`tile = 1024`, fp32, `no_grad`). Heavy atoms (`ref_element > 1`) across
    distinct chains clash when `d < max(r_vdw_i + r_vdw_j - 1.5, 0)` (Bondi/Mantina/Alvarez vdW
    radii), `d < metal_min_dist` (`1.30 Å`) when either atom is a metal (`_METAL_ELEMENTS`), or
    `d < 1.03 Å` for S–S (`atomic_number == 16`) pairs (S–S takes precedence), excluding undirected
    explicit bonds in `atom_bonds_*` or `token_bonds_*`. `rank_samples()` ranks multi-chain
    predictions by
    `0.8 * iptm + 0.2 * ptm - 100 * has_clash` and monomers by `ptm - 100 * has_clash`.
  - *Execution and mmCIF writing:* `fold()` and `fold_complex()` run eval-mode inference with
    deterministic `torch.Generator` seeding and `return_pair_logits=False` (skipping
    `distogram_logits`, dropping final `pair` after the confidence input embedder, and releasing
    `pae_logits`/`pde_logits` as soon as `pae`, `pde`, `ptm`, `iptm`, and `pair_chains_iptm` are
    computed), returning a `FoldResult`. Coordinates, the sampler, and confidence math disable
    outer autocast locally (fp32), while the trunk and confidence pair stack run under bf16
    autocast on CUDA. `write_mmcif()` writes gemmi mmCIF with `label_asym_id` matching chain IDs,
    deduplicated homo-oligomer entities (`1..E`) with `_entity_poly_seq` (`label_seq_id` `1..L`
    on polymers, `.` on non-polymers), full periodic-table IUPAC element symbols (`1..118`, `"X"`
    if unknown), `ATOM`/`HETATM` records, B-factor `pLDDT × 100`, and explicit covalent bonds in
    `_struct_conn` (`Covale`).
- **Historical parity evidence.** The initial inference port was verified against upstream
  `biohub/ESMFold2-Fast` across 5 protein/complex fixtures; those archived logs live at pinned
  commit [`a86b2b3`](https://github.com/brineylab/oplm/blob/a86b2b3/docs/fold/m1/parity-rerun.log).

```bash
oplm fold predict A:MVLSPADKTNVKAAWGKVGA --model <checkpoint-dir> --out pred.cif
oplm fold predict --input complex.yaml --ccd /path/to/ccd --samples 5 --model <checkpoint-dir> --out complex.cif
```

## Training data

`oplm.fold.data` consumes **self-contained Parquet shard directories** (matching the rest of
OPLM's data layer) rather than parsing raw mmCIF archives or maintaining sidecar index files.
wwPDB dataset curation, homology clustering, anti-leakage screening, split assignment, and shard
writing live in `tools/fold_data/` (`python -m tools.fold_data`; see
[*wwPDB v2 curation pipeline (`tools/fold_data`)*](#wwpdb-v2-curation-pipeline-toolsfold_data)).
Each training or evaluation split is a directory of Parquet shards (or a single `.parquet` file)
conforming to `STRUCTURE_SCHEMA`.

### `STRUCTURE_SCHEMA` v2 (`oplm.fold.data.complex`)

One row per biomolecular complex (monomer or multimer), stored pre-tokenized in a 32-column Arrow
schema with zero sequence-to-atom derivation on read. Token vocabulary (`0..32`, AF3/Boltz order:
standard AA + `UNK`, RNA `A/G/C/U` + `UNK_RNA`, DNA `DA/DG/DC/DT` + `UNK_DNA`), `MolType`
(`0=PROTEIN`, `1=DNA`, `2=RNA`, `3=LIGAND`), `encode_atom_name`, and `SYMMETRIC_SWAP_PAIRS` live in
`oplm.fold.data.vocab`:

| Column | Arrow type | Contents |
| --- | --- | --- |
| `id` | `string` | Unique complex/entry identifier |
| `is_distillation` | `bool` | `True` for predicted/teacher structures, `False` for experimental |
| `chain_ids` | `list<string>` | Label chain IDs, length `C` |
| `chain_mol_types` | `list<int8>` | Dominant `MolType` per chain, length `C` |
| `protein_sequences` | `list<string>` | Full 1-letter protein sequence per chain (`""` for non-protein chains), length `C` |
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
| `token_frame_atoms` | `list<int32>` | Flat `3 * L` atom indices `(a, b, c)` defining each token's PAE frame |
| `token_frame_valid` | `list<bool>` | Whether token `i` has a valid 3-atom frame, length `L` |
| `token_lm_pos` | `list<int32>` | 1-based position inside `protein_sequences[asym_id]` (`<cls>` is 0); `-1` for non-protein tokens, length `L` |
| `atom_coords` | `list<float32>` | Flat `3 * A` ground-truth XYZ coordinates in Å (`0.0` where unresolved) |
| `atom_resolved` | `list<bool>` | Experimental/resolved mask, length `A` |
| `atom_plddt` | `list<float32>` | Nullable per-atom teacher confidence in `[0, 1]` (defaults to `1.0` where resolved if null), length `A` |
| `atom_element` | `list<uint8>` | Atomic number `1..127`, length `A` |
| `atom_charge` | `list<int8>` | Formal charge, length `A` |
| `atom_name_chars` | `list<uint8>` | Flat `4 * A` pre-encoded `ord(c) - 32` atom-name bytes |
| `atom_ref_pos` | `list<float32>` | Flat `3 * A` pre-centered reference conformer coordinates |
| `atom_ref_space_uid` | `list<int32>` | Reference conformer group ID per atom, length `A` |
| `token_bonds_src` | `list<int32>` | Inter-token covalent bond source token indices, length `E_tok` |
| `token_bonds_dst` | `list<int32>` | Inter-token covalent bond destination token indices, length `E_tok` |
| `atom_bonds_src` | `list<int32>` | Supervised covalent bond source atom indices, length `E_atom` |
| `atom_bonds_dst` | `list<int32>` | Supervised covalent bond destination atom indices, length `E_atom` |
| `sym_atom_groups` | `list<int32>` | Nullable flat CSR-packed per-component atom automorphism permutations |
| `sym_group_offsets` | `list<int32>` | Nullable flat `int32` triplets `(start, n_atoms, n_perms)` indexing `sym_atom_groups` |

`MolecularComplex` mirrors these flat arrays plus `chains: list[ChainInfo]` (`chain_id`,
`mol_type`, `protein_sequence`) and `is_distillation: bool`. Helpers `protein_complex_from_sequences`,
`complex_to_row`, `rows_to_table`, `row_to_complex`, and `table_row_to_complex` build and
round-trip Parquet rows; `atom_names()` decodes `atom_name_chars` back to strings.

### Runtime (`StructureDataset`, cropping, featurization, collation)

`StructureDataset(path, crop_size=384, contiguous_prob=0.2, spatial_prob=0.4, interface_prob=0.4,
atoms_per_token_budget=24, max_chain_length=1024, use_sampling_weights=True, ...)` subclasses
`ShardedProteinDataset`: rank/worker striping, per-epoch shuffling, `InterleavedDataset` source
mixing, and the data-exact resume contract (`set_resume_skip`, `_iter_pass`) are inherited.
`__init__` reads Parquet footers only (zero row-group reads or column scans) and builds a per-shard
column projection reading only present `STRUCTURE_SCHEMA` columns plus `sampling_weight` when
`use_sampling_weights=True` (wired from `fold.use_sampling_weights`) and present, skipping offline
provenance columns.

`_read_unit` reads one Parquet row group via
`pq.ParquetFile(...).read_row_group(rg_idx, columns=...)` and converts rows via
`table_row_to_complex` (Arrow/NumPy buffer slicing, no Python row-dict loops). When
`use_sampling_weights=True` and a shard carries `sampling_weight`, weights are sanitized
(non-finite and negative values become `0.0`; all-zero row groups fall back to uniform) and each
slot performs exact-marginal within-row-group replacement sampling: it keeps itself with probability
`p_keep = w / w.max()` and otherwise draws from the normalized within-row-group CDF under a
distinct `_sampling_seed`. This stays 1-in/1-out (preserving DDP lockstep and `DataCursor`/`Reshard`
exactness). A generator seeded per slot by `_example_seed(epoch_seed, shard, row)` crops the
selected complex with `crop_complex` (`oplm.fold.data.crop`)—decorrelating repeated draws—and
calls `featurize_complex(..., full_complex=complex)`. `crop_complex`
draws one of three modes from `(contiguous_prob, spatial_prob, interface_prob)` normalized by their
sum (defaults `0.2`, `0.4`, `0.4`):

- **Contiguous multi-chain** (AF3 SI §2.7): shuffles chains, keeps whole ligand chains when they
  fit, and samples contiguous slices on polymer chains within the remaining token budget.
- **Complex spatial**: samples a resolved center token across the complex and keeps the nearest
  tokens (unresolved tokens last).
- **Spatial-interface**: discovers inter-chain contacts (`asym_i != asym_j`, center-atom distance
  `< 15 Å`, computed in row tiles of `contact_tile = 1024`), samples an interface center uniformly,
  and runs the same spatial selection.

Tokens sharing `(asym_id, ref_space_uid)` are grouped into indivisible atomic units so
non-polymer ligands, glycans, and atom-tokenized modified residues are never bisected. While adding
units, `crop_complex` tracks cumulative `token_atom_count` against the hard `atom_budget`
(`atoms_per_token_budget × crop_size` rounded up to `atom_pad_multiple`), preventing mid-epoch
collation overflows on nucleotide-rich crops. Single-chain complexes or complexes with no
inter-chain contact `< 15 Å` fall back from interface mode to spatial mode; complexes with no
resolved center fall back from spatial mode to contiguous mode. `contiguous_crop`, `spatial_crop`,
and `crop_chain` remain in `crop.py` as single-chain helpers.

`featurize_complex` slices flat NumPy buffers directly (no Python atom-by-atom loop or
`ReferenceConformers` lookup), applies one random $SO(3)$ rotation per unique `atom_ref_space_uid`
so multi-token conformers rotate rigidly, populates `FoldFeatures.center_atom_idx` (`CA` protein,
`C1'` RNA/DNA, self atom for atom-tokenized ligands/ions) alongside `distogram_atom_idx`, and
builds LM rows only for chains with non-empty `protein_sequence` (yielding shape `(0, 0)` when none
exist). When a protein chain exceeds `max_chain_length`, `_build_lm_features` slices a centered
window of length `max_chain_length` and remaps `token_lm_pos` into it rather than dropping the
entry. When `full_complex` contains repeated `entity_id` chains, `build_homomer_reference`
(`oplm.fold.permutation`) attaches a compact uncropped `HomomerReference` bundle (per-copy
`copy_coords`, `copy_resolved`, and `copy_plddt` indexed onto crop atom slots); single-chain and
pure-heteromer complexes attach `None` with zero overhead.

Rows yield `{"id": "<entry>_<chain ids>", "example": FoldExample(features, targets)}`.
`collate_rows(rows, crop_size=..., atoms_per_token_budget=24, atom_pad_multiple=32,
atom_bucket_multiple=512, pad_tokens_to_multiple=1)` pads tokens to
`ceil(crop_size / pad_tokens_to_multiple) * pad_tokens_to_multiple` (`FoldTask` resolves
`fold.pad_tokens_to_multiple=null` to `128` on CUDA and `1` on CPU). Atoms pad to the batch's max
atom count rounded up to `atom_bucket_multiple` (capped at `atoms_per_token_budget × crop_size`
rounded up to `atom_pad_multiple`, default `24 × crop_size` rounded to `32`); setting
`atom_bucket_multiple=None` pads to the fixed budget. Over-budget examples raise instead of
truncating. Sparse `token_bonds_*` and `atom_bonds_*` pad to the batch max edge count; LM rows are
stacked and `lm_rows` is offset only on tokens with `token_mask & (lm_positions > 0)`.
`FoldTargets` carries `coords`, `resolved`, `plddt`, `frame_atom_idx`, `frame_valid`,
`atom_bonds_src`, `atom_bonds_dst`, `atom_bonds_mask`, 1D `is_distillation` `(B,)`,
`sym_groups` (optional CSR `(groups, offsets)` ligand/glycan automorphism tuples or `None`), and
`homomer_refs` (per-example `HomomerReference | None`). `FoldFeatures`, `FoldTargets`,
`InteractionConstraints`, and `HomomerChainRef` serialize across `DataLoader` worker IPC as inline
NumPy buffers (`__getstate__` / `__setstate__`), allocating zero shared-memory file descriptors
regardless of assembly chain count.

### wwPDB v2 curation pipeline (`tools/fold_data`)

`python -m tools.fold_data` (`tools/fold_data/cli.py`) curates raw wwPDB mmCIF archives into
verified `STRUCTURE_SCHEMA` v2 shards across eight subcommands: `download`, `index-ccd`,
`parse-wwpdb`, `cluster-and-split`, `write-shards`, `verify`, `screen-distill`, and `run-all`
(which runs the first five stages — `download`, `index-ccd`, `parse-wwpdb`, `cluster-and-split`,
and `write-shards` — with `_SUCCESS` resume markers and always runs `verify` at the end; `verify`
writes no `_SUCCESS` marker).

- **Temporal split and anti-leakage screening (`cluster-and-split`, `screen-distill`).**
  `--cutoff-date` defaults to `2021-09-30` (inclusive for `train/`; later entries feed eval unless
  bounded by `--eval-end-date`). Cohort-scoped screening writes `eval_screen_db/` with six files:
  `monomer_40.fasta`, `na_80.fasta`, `abag_antigens_70.fasta`, `abag_cdrh3_85.tsv`,
  `prot_prot_interfaces.json`, and `prot_ligand_pairs.parquet` (matching protein identity `>= 40%`
  and ligand Tanimoto `>= 0.85` or identical CCD); when `write-shards` builds `eval/casp15_16/`,
  it also writes `eval/eval_screen_db/casp15_16_40.fasta` before `manifest.parquet`.
  `run_cluster_and_split` reverse-screens `train` against `eval_screen_db/` and fails on any leak;
  `screen-distill` reuses the same screen (plus `casp15_16_40.fasta` and optional repeatable
  `--extra-monomer-eval-dir` shards) for candidate distillation metadata shards.
- **AF3 cluster weighting (`weights.py`).** Each `train/` row receives a `float32`
  `sampling_weight` summed over its *unique* entity clusters (`alpha_protein=0.5`, `alpha_na=3.0`,
  `alpha_ligand=1.0`) and unordered contacting interface clusters (`alpha_interface=2.0`), clipped
  at `clip_quantile=0.99` and divided by that quantile into `(0, 1]`.
- **SAbDab `ab_ag` handling.** Antibody–antigen assemblies are identified from
  `sabdab_summary_all.tsv`, kept unsliced in `train/`, and sliced eval-only in `write-shards` via
  `MolecularComplex.select_tokens` to one Fv/Fab plus its contacting antigen chain(s) and
  transitively contacting ligand/glycan chains.
- **Output layout (`writer.py`, `verify.py`).** Out-of-core bucket shuffling writes
  `train/shard-*.parquet` (`STRUCTURE_SCHEMA`, present provenance columns `source_dataset`,
  `release_date`, `resolution`, `method`, and `sampling_weight`),
  `eval/{valid,test}_{monomer,prot_prot,ab_ag,na,prot_ligand}/` (appending `scored_ligand_chains`
  on complex eval cohorts), optional `eval/casp15_16/`, `eval/eval_screen_db/`, `manifest.parquet`,
  `summary.json`, and `_SUCCESS`. `verify` checks schemas, row invariants, live `StructureDataset`
  / eval-loader reads, and manifest hashes.

#### Distillation shard curation

`python -m tools.fold_data` also provides four predicted-structure curation commands (`distill.py`)
emitting standalone `STRUCTURE_SCHEMA` v2 shard directories (`is_distillation=True`, per-atom
`atom_plddt` in `[0, 1]`, AF3 `sampling_weight`) for flexible YAML `data.train` mixing via
`InterleavedDataset`:

- **`download-openproteinset <raw_dir>`:** Resumably syncs only `.pdb`/`.cif` (and `.gz`) files
  from `s3://openfold/uniclust30/` via `aws s3 sync --no-sign-request`, skipping multi-TB MSA/HHR
  alignments.
- **`parse-distill <inputs...> <parsed_dir>`:** Streams loose directories and unextracted
  `.tar`/`.tar.gz`/`.tgz`/`.zip` archives (deduplicating `.cif` > `.pdb`, chunkable via
  `--num-chunks` / `--chunk-index`) through the shared `mmcif_parser.py` core into cached
  `part-*.parquet` (`PART_SCHEMA`) and `meta-*.parquet` (`DISTILL_META_SCHEMA`) shards. Requires
  an explicit `--plddt-scale` (`100.0` default, or `1.0`); `--ccd-index` is optional for canonical
  AA/RNA/DNA polymers and enables full non-canonical ligand/modres tokenization when supplied.
- **`build-distill <parsed_dir> <out_dir>`:** Fast re-filtering over cached `parsed_dir` with
  AF2/OpenFold defaults (`--min-tokens 200`, `--max-tokens 1024`, `--min-mean-plddt 0.70`,
  `--min-plddt70-frac 0.50`, `--min-chain-resolved-frac 0.70`, `--min-long-range-contacts 10`,
  `--min-interface-contacts 0`), mandatory `--eval-screen-db` anti-leakage screening unless
  `--skip-eval-screen` is passed (auto-detecting sibling `<eval_screen_db>/../casp15_16/` when
  `casp15_16_40.fasta` is absent, supporting repeatable `--extra-monomer-eval-dir`, and requiring
  `--ccd-index` if surviving candidates carry qualifying drug ligands against non-empty
  `prot_ligand_pairs.parquet`), MMseqs2 clustering + AF3 weighting, bucket-shuffled
  `train/shard-*.parquet` writing, `manifest.parquet`, `summary.json`, and `verify_dataset_dir`.
- **`curate-distill <inputs...> --work-dir <work_dir> --out-dir <out_dir>`:** Chains
  `parse-distill` (using `--parse-max-tokens`, default `5120`, so `<work_dir>/parsed` stays
  uncropped for fast re-filtering) → `build-distill` (using `--max-tokens`, default `1024`) →
  `verify`.

## Losses and training

**One training step** runs inside `OplmForFolding.forward(features, targets=...)` so DDP
synchronizes through a single forward pass. In train mode (when `use_lm=True`), inner residue tokens
on the LM rows are masked with probability `lm_input_mask_fraction` (`0.1`; mask id `32`; never BOS,
EOS, or padding). `FoldTask` draws a rank-identical loop count from `recurrence_distribution`
(`"poisson"`, mean 3 clamped to 1–6, or `"uniform"`; eval uses `inference_num_loops`)—and, when
`edr_enabled=True`, a rank-identical `edr_passes` in `[1, edr_train_max_passes]`—from a step-indexed
CPU generator (restored on resume via `sync_aux_schedule`). The trunk runs with gradient through
the last `recurrence_grad_loops` (`2`) loops and per-loop LM-pair dropout (when `use_lm=True`), and
the distogram logits come from the symmetrized final pair. Next, `diffusion_samples` copies of the
reference are centered, randomly rotated and translated (replacing unresolved/masked-out atoms with
the sample's augmented centroid so no crystallographic origin leaks into the denoiser), noised at
`σ = 16 · exp(N(−1.2, 1.5))` (sorted per example by `σ` when `edr_enabled=True` so low-noise
microbatches execute in 1 pass), and denoised in microbatches of `diffusion_microbatch` samples
(default `4`; each chunk checkpointed when `diffusion_microbatch < diffusion_samples`, sharing the
precomputed 12-layer DiT `pair_biases` across microbatches). When `confidence_enabled=True` and `loss_confidence > 0`, a no-grad `confidence_rollout_steps`-step
sampler rollout (`num_samples=1` per base example) feeds the confidence head on detached trunk
outputs; otherwise (Stage-1 skip) both the rollout and confidence head forward are skipped
completely. Before coordinate, smooth-lDDT, bond, and confidence losses,
two detached fp32 symmetry passes run under `torch.no_grad()`:

- *Chain-permutation alignment (`align_chain_permutations`, `permutation.py`).* When any example
  carries a non-empty `HomomerReference`, aligns predicted crops against the uncropped ground-truth
  complex (anchoring on resolved unique atoms when `>= 3` exist, otherwise choosing an anchor chain
  by resolvedness tier `>= 3` / `1..2` / `0`, fewest copies, and largest resolved count, and
  testing every physical copy with `>= 1` resolved atom). Optimal per-entity copy assignment uses a
  pure-NumPy Kuhn-Munkres solver (`linear_sum_assignment`), propagating copy-specific `coords`,
  `resolved`, and `plddt` masks before downstream losses (so `resolved_loss` and distillation
  filtering track the assigned physical copies). Single-chain and pure-heteromer batches
  short-circuit in $O(1)$.
- *Atom-level symmetry resolution (`resolve_symmetric_atoms`, `losses.py`).* Applies both
  vectorized planar $C_2$ side-chain swaps (`ARG`, `ASP`, `GLU`, `PHE`, `TYR`) and optional CSR
  ligand/glycan automorphism permutations from `FoldTargets.sym_groups` (`(groups, offsets)`
  triplets `(start, n_atoms, n_perms)`). All swappable atoms are excluded from anchor alignment
  before rigid alignment (falling back to all masked atoms if fewer than 3 anchors exist), and a
  residue or component may swap only when every atom in its permutations is masked in.

For distillation examples (`is_distillation=True`), coordinate and distance losses mask out atoms
below `fold.min_distillation_plddt` (`0.7`), while `resolved` supervision is averaged only over
experimental examples (`~is_distillation`). Setting `fold.freeze_trunk=true` (requires
`confidence_enabled=True` and `fold.loss_confidence > 0`) freezes every non-confidence submodule in
`.eval()` mode, runs the trunk under `torch.no_grad()`, skips the noisy diffusion training loop, and
optimizes only `confidence_head`. `FoldTrainOutput` returns the weighted loss, detached per-term
metrics (`diffusion_mse`, `smooth_lddt`, `distogram`, `confidence`, `plddt`, `pde`, `pae`,
`resolved`, `bond`, `clash`, `interaction_site`, `interaction_contact`, `loops`, `sigma_mean`, plus MoE
`moe_max_bias_abs`, `moe_min_eff_experts`, `moe_mean_eff_experts` when active), valid token count,
and example count.

**Losses** (`losses.py`; all fp32 with outer autocast disabled, one value per sample, finite on
empty masks):

| Term | Definition | Default weight |
| --- | --- | --- |
| Diffusion MSE | Reference aligned onto detached prediction, modality-weighted `Σ w ‖Δ‖² / (3 Σ w)` (`modality_atom_weights`: `fold.protein_mse_weight` `1.0`, `fold.dna_mse_weight` `5.0`, `fold.rna_mse_weight` `5.0`, `fold.ligand_mse_weight` `10.0`) × EDM weight `(σ² + σ_d²) / (σ σ_d)²` (`σ_d = 16`), plus optional `fold.interface_mse_weight` (`0.0`) × inter-chain `< 10 Å` interface MSE under the same global alignment (`interface_atom_mask`, row-tiled `no_grad`; zero on monomers or separated crops) | `fold.loss_diffusion_mse` (`4.0`) |
| Smooth lDDT | Pairs `< 30 Å` for DNA/RNA row atoms and `< 15 Å` otherwise (discovered in `no_grad` row tiles into a sparse 1-D neighbor list), both atoms resolved, `i ≠ j`; `1 − mean ¼ Σ_t sigmoid(t − \|Δd\|)` for `t ∈ {0.5, 1, 2, 4}` Å | `fold.loss_smooth_lddt` (`1.0`) |
| Bond | Sparse $O(E_{\text{atom}})$ MSE between predicted and reference covalent bond lengths over resolved `atom_bonds_{src,dst}` edges | `fold.loss_bond` (`0.0`) |
| Clash | Differentiable tiled inter-chain heavy-atom steric hinge over non-bonded pairs (`clash_loss`, `clash.py`: same vdW / S–S / metal / bond rules as `compute_has_clash` with `fold.clash_overlap_tolerance` `1.2` Å). Single-step training evaluates `clash_loss` on `coord_mask` heavy atoms (resolved atoms meeting `fold.min_distillation_plddt`, avoiding centroid-masked unresolved placeholders), gated to low-noise diffusion samples `σ ≤ fold.clash_sigma_threshold` (`1.5` Å) and skipped when `fold.loss_clash == 0`; inference/evaluation `compute_has_clash` checks all valid `atom_mask` heavy atoms | `fold.loss_clash` (`0.0`) |
| Interaction `SITE` | Normalized hinge `mean_g relu(d_min(g) - 4.5) / 4.5` over sampled or specified `SITE` obligations (fp32, zero-hooked when empty) | `fold.loss_interaction_site` (`0.0`) |
| Interaction `CONTACT` | Hinge `mean_(a,b) relu(d_min(a, b) - 4.5)` over sampled or specified `CONTACT` token pairs (fp32, zero-hooked when empty) | `fold.loss_interaction_contact` (`0.0`) |
| Distogram | Representative-atom distances (`CB`/`CA` protein, `C4`/`C2` NA, self for atom-token) in 64 bins over 2–22 Å (`distogram_{min,max}_dist`), masked mean cross-entropy | `fold.loss_distogram` (`0.03`) |
| Confidence | Compacted pLDDT (50 bins, token-contracted readout, against `center_atom_idx` with 30 Å DNA/RNA and 15 Å protein/ligand cutoffs) + PDE (64 bins, 0–32 Å, representative atoms) + resolved (class 0 = resolved) + `fold.loss_pae` × PAE (64 bins, 0–32 Å, `center_atom_idx` target columns in `token_frame_atoms` frames masked by `frame_valid` so single-atom ion rows are excluded) | `fold.loss_confidence` (`1e-4`) |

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

`FoldTask.build_model` constructs `FoldConfig` from `fold.model` (`build_fold_config`), optionally
attaches the frozen LM on the process device (bf16 on CUDA; skipped when `fold.lm: null`; guarding
`lm_max_chain_length + 2 <= max_position_embeddings` for `OplmModel`), freezes `confidence_head` in
`.eval()` mode when `fold.loss_confidence == 0`, enables non-reentrant activation checkpointing across
every pair stack, outer recurrence iteration (`Recurrence.run` / `ResidualRecurrence.run`), pair
embedders (`LanguageModelShim`, `InputsEmbedder`, `DiffusionConditioning`,
`ConfidenceInputEmbedder`), and diffusion/atom stacks (`DiffusionTransformer`, `AtomEncoder`,
`AtomDecoder`), and loads a saved `hf/` or `hf_ema/` head when `train.init_from` is set.
`load_initial_head` permits stage-mutable training/runtime hyperparameters (dropout, chunk sizes,
loop/EDR schedules, sampler settings, and MoE bias hyperparameters: `moe_diversity_floor`,
`moe_bias_lr_global`, `moe_bias_lr_group`, `moe_bias_leak`, `moe_bias_clip`) and additive
activations (`edr_enabled: False -> True`, allowing missing
`structure_head.edr_norm.*`/`structure_head.edr_proj.*`;
`interaction_constraints_enabled: False -> True`, allowing missing
`input_embedder.interaction_embedder.*`; and `confidence_enabled: False -> True`, allowing missing
`confidence_head.*` and confidence-only config overrides) while still rejecting incompatible
architecture changes, unexpected keys, and shape mismatches.

`load_config` layers [`src/oplm/configs/fold/base.yaml`](../src/oplm/configs/fold/base.yaml)
automatically whenever `fold:` is set (see [config.md, *Fold fields (`fold.*`)*](config.md#fold-fields-fold)),
validates `fold.model` keys against `FoldConfig.__init__`, allows both `adamw` and `muon`, and
rejects token mode (`train.batch_tokens`). Under `train.optimizer=muon`,
`partition_optimizer_params` keeps 1D/scalar parameters, `nn.Embedding`, `_init_identity`
recurrence weights, `_is_adaln`, `_is_sigmoid_gate` (`TriangleMultiplication.proj_in_gate`/`proj_gate`),
and `_is_output_head` (`GeometricMoE.router`) on AdamW while routing remaining 2D hidden weights
(including MoE experts) to Muon (`train.muon_per_head=true` splits fold `q_proj`/`k_proj` per
head). `FoldTask.after_optimizer_step` syncs and updates MoE router bias buffers across DDP ranks.
`train.ema_decay` maintains an EMA of trainable head weights plus `_ema_average_buffers`, exported
as `hf_ema/` without duplicating the frozen LM ([training.md, *Fault tolerance*](training.md#fault-tolerance))
and evaluated in-loop once `n_averaged > 0` ([evaluation.md, *Scheduling during training*](evaluation.md#scheduling-during-training)).
`flops_per_token` is `None`. Pair-width selection (`256` vs `128`) is recorded in
[methods/fold.md](methods/fold.md).

## Held-out evaluation

### Monomer evaluation (`fold_monomer`)

**Metrics** (`oplm.fold.eval.metrics`). Reference atoms are stored pre-tokenized in
`STRUCTURE_SCHEMA` v2 (`target.coords`), which aligns by index with `featurize()` conformer
templates for canonical protein chains (`score_result` verifies coordinate shape equality);
unresolved reference atoms are never scored.

- **TM-score**: resolved CA atoms normalized by resolved CA count, `d0 = 1.24·(L−15)^⅓ − 1.8`
  (`0.5` for `L ≤ 21`), fragment-seeded iterative superposition matching TM-align to machine
  precision on identity alignments.
- **lDDT**: global lDDT over reference pairs < 15 Å at thresholds `0.5 / 1 / 2 / 4` Å (excluding
  intra-residue pairs for all-atom lDDT, after resolving planar $C_2$ symmetric side-chain swaps
  for `ARG`, `ASP`, `GLU`, `PHE`, and `TYR`).
- **pLDDT / pTM / `clash_rate`**: mean residue pLDDT (`0–1`), best-sample pTM, and fraction of
  `ok` targets flagged by `has_clash`.

**Targets** (`oplm.fold.eval.targets`). `load_targets(path, *, target_set=None, max_length=None,
limit=None)` streams monomer protein chains row group by row group via `table_row_to_complex` from a
`STRUCTURE_SCHEMA` v2 Parquet file or shard directory (skipping non-protein or empty-sequence
chains). Chains longer than `max_length` (model `lm_max_chain_length`, default `1024`) or with fewer
than 3 resolved CA atoms are skipped and reported in `TargetCoverage`. `score_result` checks
coordinate shape equality against `target.coords` directly (no atom-name string re-validation).

**In-training evaluation.** Add a `data.eval` entry with `type: fold_monomer` (see
[config.md, *Eval datasets*](config.md#eval-datasets) for task keys and `configs/fold/proof-w256.yaml`
for an example). It shards targets across ranks, gathers metrics, and logs
`eval/<name>/{tm_score, lddt_ca, lddt, plddt, ptm, clash_rate, targets, failed}`.

### Complex evaluation (`fold_complex`)

`oplm.fold.eval.complex_eval` scores pre-tokenized `STRUCTURE_SCHEMA` v2 complexes directly via
`featurize_complex()` (zero `rdkit` or external CCD files). `load_complex_targets()` validates
Parquet footers, streams row groups in two passes without calling `pq.read_table()`, and reads the
optional `scored_ligand_chains` column when present (`None` scores all multi-atom ligands; `()`
disables ligand scoring). `score_complex_target()` re-checks steric clashes via `compute_has_clash`
(with both `atom_bonds_*` and `token_bonds_*`), ranks samples by the clash-penalized score
(`0.8 * iptm + 0.2 * ptm - 100 * has_clash` for multi-chain complexes, `ptm - 100 * has_clash` for
monomers), and reports both Top-1 and Oracle (best across `num_samples`) aggregates. Before ligand
scoring, `score_complex_target()` skips monoatomic ions (`< 2` heavy atoms), filters against
`scored_ligand_chains` when set, and—for homomers—aligns repeated chain copies via
`build_homomer_reference` and `align_chain_permutations` (excluding unique non-polymer bystander
atoms from the Kabsch anchor before restoring their resolved mask):

- **BiSyRMSD (`bisy_rmsd`, `oracle_bisy_rmsd`)**: Kabsch-aligned on `< 10 Å` resolved polymer
  pocket heavy atoms, taking the minimum ligand heavy-atom RMSD (Å) across CSR `sym_atom_groups` /
  `sym_group_offsets` automorphisms.
- **lDDT-PLI (`lddt_pli`, `oracle_lddt_pli`)**: polymer–ligand interface lDDT over resolved
  reference heavy-atom pairs `< 6.0 Å` at thresholds `0.5 / 1 / 2 / 4` Å, maximized over ligand
  automorphisms.
- **Joint ligand success (`ligand_success`, `oracle_ligand_success`)**: fraction of valid ligands
  meeting `bisy_rmsd < 2.0 and lddt_pli > 0.8 and not has_clash`.
- **Optional `DockQ` (`oplm[fold-eval]`)**: lazy-imported only when installed and the complex has
  at least two polymer chains; evaluates all resolved native polymer–polymer interfaces (using
  homomer-aligned reference chains when repeated entities are present) and reports `dockq`,
  `dockq_success` (`>= 0.23`), and `dockq_clash_free_success` (`>= 0.23 and not has_clash`) plus
  `oracle_*` variants. If fewer than two polymer chains have resolved interfaces or `DockQ` fails
  on a degenerate target, `dockq*` metrics degrade to `nan` with a warning while confidence, clash,
  and ligand metrics are preserved.
- **Confidence / clash**: `ptm`, `iptm`, `plddt`, `complex_iplddt`, `clash_rate`, `targets`, and
  `failed`.

**In-training evaluation.** Add a `data.eval` entry with `type: fold_complex` pointing `path` at a
`STRUCTURE_SCHEMA` v2 Parquet shard directory (task keys in
[config.md, *Eval datasets*](config.md#eval-datasets)).

### Offline evaluation and comparison

Pass one or more repeatable `--data [name=]path` Parquet shard directories. `--mode monomer`
(default) writes `targets.csv` and `summary.json`; `--mode complex` writes `scores.csv` and
`summary.json`:

```bash
oplm fold eval --model <run>/checkpoint-50000 --weights ema \
    --data cameo=/path/to/cameo --data casp14=/path/to/casp14 --out <dir>
oplm fold eval --mode complex --model <run>/checkpoint-50000 --weights ema \
    --data complexes=/path/to/complexes --max-tokens 1024 --out <dir>
oplm fold compare <run-a-eval-dir> <run-b-eval-dir> --metric tm_score
```

Key CLI flags (`oplm fold <subcmd> --help`):

- `predict`: `--input`, `--ccd`, `--model`, `--weights {ema,model}`, `--lm`, `--loops`, `--steps`,
  `--samples`, `--seed`, `--device`, `--out`.
- `eval`: `--mode {monomer,complex}`, `--model`, `--weights`, `--lm`, `--data`, `--loops`,
  `--steps`, `--samples`, `--seed`, `--max-length` / `--max-tokens`, `--pad-to-multiple`,
  `--no-dockq`, `--limit`, `--device`, `--out`.
- `compare`: **monomer-only** (reads `targets.csv`, not `scores.csv`); reports paired `B − A`
  differences with bootstrap 95% CIs via `--metric {tm_score,lddt_ca,lddt,plddt,ptm}`,
  `--target-set`, `--samples`, `--seed`.

## Inference memory and maximum length

Peak memory on long complexes scales with *pair units* — one bf16 pair tensor
(`L² × pair_width × 2` bytes, with `L` padded to a multiple of 128 on CUDA). From ~1,536 tokens
upward, maximum length on a device of `M` GiB is approximately
`sqrt(M · 2³⁰ / (units · pair_width · 2))`.

Current memory bounds are achieved by: row-chunked per-position pair ops (`oplm.fold.ffn.map_rows`),
per-layer LM gather + commuted `layer_weights` mix, on-demand row-sliced `relpos_fn` / sparse
`token_bonds` / sparse interaction constraints, bf16 `ConfidenceHead` scoring one sample at a time
with `return_pair_logits=False`, per-block-band sliding-window `BlockMask`s, Blackwell SM100f
`kv_lengths` `TriangleAttention`, tiled sparse `< 15 Å` / `< 30 Å` `smooth_lddt`, compacted
`plddt_loss`, coarse atom bucketing, and `moe_checkpoint` nested loop + block activation
checkpointing.

**Memory knobs** (execution footprint only; numerical outputs match unchunked `None` per
`tests/fold/test_modeling.py::test_inference_chunk_size_matches_unchunked`):

- `inference_chunk_size` (`FoldConfig`, default `128` rows): runs per-position pair ops
  (`LanguageModelShim`, `InputsEmbedder`, dense & `GeometricMoE` pair transitions, diffusion pair
  conditioning/`pair_biases`, confidence input/distance/readout projections) `rows` at a time via
  `oplm.fold.ffn.map_rows` when gradients are off (`None` disables chunking).
- `return_pair_logits` (`OplmForFolding.forward` / `ConfidenceHead.forward`, `False` in `fold()`
  and `fold_complex()`): drops `distogram_logits`, final `pair`, `pae_logits`, and `pde_logits`
  after computing summary metrics so confidence memory stays independent of `num_samples`.
- `prefer_expandable_segments` (`oplm.fold.predict`): `oplm fold predict|eval` defaults
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to prevent `L²` allocator fragmentation.
- Training memory knobs: `fold.atoms_per_token_budget` (`24`), `fold.atom_bucket_multiple` (`512`),
  and `fold.diffusion_microbatch`.

B200 length ceilings, crop-scaling tables, and archived raw sweep JSONs live in
[methods/fold.md](methods/fold.md). Open items on the board: fused trimul transient (#101) and
multi-GPU Fold-CP (#105).
