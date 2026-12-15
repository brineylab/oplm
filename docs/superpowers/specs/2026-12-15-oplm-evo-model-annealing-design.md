# `OPLM.evo` Model Architecture, Annealing Strategy, and Evaluation Harness

**Date:** 2026-12-15
**Status:** Approved 2026-12-15 (builder-checked).
**Companion spec:** Project 1 ([`2026-12-14-oplm-evo-data-pipeline-design.md`](2026-12-14-oplm-evo-data-pipeline-design.md)), which produces the Layer 2 evolutionary pair Parquet contract consumed here.

---

## 1. Intent & Why

We want an open, encoder-only, clean-room evolutionary variant of OPLM (**`OPLM.evo`**) annealed off OPLM's pretrained 170M (and later 600M/1B+) stable, batch-ramped (`4M → 8M → 16M/32M`), and distilled checkpoints. Unlike classical phylogenetic simulators (site-independent LG/WAG) or encoder–decoder evolutionary models (e.g., PEINT, which requires an external decoder and cannot natively serve as a bidirectional PLM), `OPLM.evo` augments OPLM's existing `OplmForMaskedLM` architecture with continuous-time Markov chain (CTMC) / Edit-Flow rate heads and zero-initialized evolutionary conditioning so one model checkpoint natively supports:

1. **Autonomous phylogenetic evolution (Mode 1b):** continuous-time simulation of substitutions, insertions, and deletions over arbitrary evolutionary distance $t \in [0.01, 2.5]$ (expected substitutions/site).
2. **Controllable protein engineering (Mode 1a):** sampling diverse, foldable homologs under explicit `(sub_budget, indel_budget)` targets (including `indel_budget = 0` for substitution-only wet-lab campaigns) and hard per-position `locked_mask` constraints (e.g., frozen catalytic sites, binding interfaces, or antibody frameworks) trained in-distribution so the encoder routes compensating mutations around locked residues.
3. **Zero-shot variant effect prediction (VEP) for both substitutions and indels:** retaining base `OplmForMaskedLM` masked-marginal LLR at `t=None` while adding exact bidirectional CTMC log-rate ratios for arbitrary deletions, insertions, and multi-mutants.
4. **Drop-in backwards compatibility with OPLM:** when `evo_time=None`, conditioning bypasses completely so the checkpoint executes bit-for-bit identically to `OplmForMaskedLM` for embeddings, contact/structure heads (`FoldTask`), and MLM.

Because we already have a suite of 170M checkpoints on `alava` (standard stable plateau, `4M → 8M → 16M/32M` batch-ramped checkpoints, and 1D+2D distilled checkpoints) and Project 1's Day-1 `pairs/trrosetta/` dataset (~10–14M pairs), Project 2 is structured to unblock systematic **30–50B token annealing trials** immediately while Gate 1 / Gate 2 and Layer 1 UniRef50 scaling run in parallel.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Dual-mode `OplmForMaskedLM` extension:** Add zero-initialized per-block FiLM conditioning (`(1 + scale) * norm + shift`), per-position `locked_mask` embedding, and factorized CTMC rate heads (`sub` reusing `lm_head`, `del`, `ins` + `ins_aa`) toggled by `OplmConfig.evo_enabled` (default `False`), staying bit-for-bit identical to base `OplmForMaskedLM` when `evo_time=None` and supporting `trust_remote_code=True` HF exports.
2. **Weights-only `train.init_from` with zero step-0 shock:** Extend `src/oplm/training/initialization.py` so any existing `OplmForMaskedLM` checkpoint (`evo_enabled=False`) loads cleanly into `evo_enabled=True` with zero-init FiLM/lock params, warm-started `ins_aa` decoder from `lm_head.decoder`, and prior-calibrated rate head biases.
3. **First-class `EvoTask` inside `Trainer`:** Implement `TrainTask` (`src/oplm/training/task.py`) for Layer 2 Parquet shards (`{short,medium,deep}` via `InterleavedDataset`, on-the-fly `p=0.5` `(seq_a, seq_b)` flip, packed `varlen` batching, exact CIGAR bridge sampling, time-scaled CTMC Bregman loss), with optional `t=None` MLM or 1D+2D distillation anchor batch mixing so standalone Evo, MLM-anchored Evo, and joint Distill+Evo anneals run in one codebase.
4. **Clean-room continuous-time inference & VEP API (`src/oplm/evo/`):** Provide batched $\tau$-leaping simulation (`evolve_sequence` / `evolve_batch` for Mode 1b and Mode 1a with hard lock/budget enforcement) and bidirectional CTMC VEP scoring for substitutions, insertions, and deletions.
5. **Comprehensive Tier-1 (in-training) and Tier-2 (full benchmark) evals:** Register `evo_bridge` (bridge loss by bin & edit type, length balance, Chapman–Kolmogorov consistency) and `proteingym_indels` (66 DMS indel assays + clinical indels) in `src/oplm/eval/tasks/`, plus a standalone Tier-2 cluster benchmark runner (`tools/evo_eval/`) covering PEINT's 553 TrRosetta test trees (incl. 80 novel-Pfam OOD), Historian indels, $L > 1022$ `uniref50_test` trees, and engineering diversity-vs-foldability Pareto / spatial-locking stress tests.
6. **Systematic 170M annealing & Gate 2 experiment plan:** Define concrete YAML configs and matched-compute 30–50B token trials comparing checkpoint origins (stable vs. batch-ramped vs. distilled), objective anchors (pure Evo vs. MLM-anchored vs. joint Distill+Evo), schedules (linear vs. `wsd_power` vs. batch-ramp decay), and Gate 2 data arms.

### Non-Goals
- **No Layer 1 MSA or Layer 2 pair generation code.** Handled by Project 1 (`tools/evo_data/`).
- **No `train.branch_from` partial optimizer-state transfer.** Because both the data mix and new conditioning/rate parameters change, `train.init_from` (weights-only + short warmup) is cleaner and sufficient; full-state `branch_from` remains unchanged for same-shape runs.
- **No encoder–decoder cross-attention architecture or separate sequence-to-sequence tokenizer.** `OPLM.evo` stays strictly encoder-only on OPLM's 33-token ESM-C-compatible vocabulary.
- **No RL / preference fine-tuning (DPO/GRPO) for wet-lab property optimization in v1.** Mode 1a builds the supervised controllable foundation; downstream reward-guided steering builds on top later.
- **No multi-chain complex evolution or 3D structure conditioning in v1.** Single-chain protein evolution (`50 ≤ L ≤ 2046`) only.

### Anti-Goals
- **Breaking `OplmForMaskedLM` base performance or `t=None` parity.** Zero-init FiLM must be bypassed completely at `evo_time=None` (0 extra FLOPs, bit-identical outputs), and annealing must be monitored against `pdb40`/`cameo` P@L and ProteinGym 217 DMS substitutions so base representations don't collapse.
- **Zero-gating pretrained residual outputs (DiT-style `gate_out = 0`).** Zeroing attention/FFN residual writes destroys a pretrained backbone at step 0; FiLM must use residual-preserving `(1 + scale) * norm + shift` initialized at `scale=0, shift=0`.
- **Unweighted $1/t_{\text{rem}}$ rate-matching loss.** Dividing by $t_{\text{rem}} \to 0$ causes severe gradient variance spikes; use the exact time-scaled Bregman form (Section 5.3) with identical minimizer and bounded $O(1)$ per-edit gradients.
- **Leaking mutation locations via `locked_mask`.** Locked positions during training must ONLY be sampled from unchanged (`=`) columns (never revealing where edits occur) and excluded from the rate loss.
- **Copying code from `songlab-cal/peint` or CC BY-NC repos (`flow_matching`).** All model, bridge, loss, sampler, and eval code is clean-room MIT/Apache-2.0.

---

## 3. Constraints & Codebase Integration

- **Model runtime (`src/oplm/model/`):**
  - `OplmForMaskedLM` and all helper modules must preserve HuggingFace `trust_remote_code=True` compatibility: every new file under `src/oplm/model/` (specifically `src/oplm/model/evo_modules.py`) must be directly imported in `modeling_oplm.py` (and `configuration_oplm.py` if referenced there) per the depth-1 copy rule.
  - Must remain compatible with `torch.compile` (`mode="max-autotune-no-cudagraphs"`, `compile_dynamic=False` / `True`), selective activation checkpointing (SAC) and full gradient checkpointing in `OplmBlock.forward`, `Canon` depthwise 1D convolutions (positions A/B/C/D across all supported `norm_strategy` variants; production `alava` 170M checkpoints use `norm_strategy="pre"` and `max_position_embeddings=2049`), and packed `varlen` attention (`segment_ids` + `cu_seqlens`).
  - Under packed `varlen` batching, multiple evolutionary transitions of different `(t_rem, sub_budget, indel_budget)` share a single packed row `(B, T)`. Conditioning must therefore be passed as per-token `evo_cond: (B, T, d_cond)` (expanded once per packed segment before the layer stack), never assuming one scalar `t` per batch row!
- **Training runtime (`src/oplm/training/`):**
  - `Trainer` (`src/oplm/training/trainer.py`) owns DDP/HSDP, μP + Muon + AdamW, `train.batch_schedule`, `wsd_power` / `wsd_linear` / `warmup_cosine`, EMA, checkpointing, and eval cadence. `EvoTask` implements the 4-method `TrainTask` protocol (`build_model`, `build_dataloader`, `step`, `flops_per_token`) plus optional `DistillMLMTask`-style `AuxContactManager` hooks when joint 2D contact distillation is active.
  - Note on `weight_decay_to_init` (`0.1` in `configs/train/base.yaml`): newly added 1D `evo_*` rate biases (`b_sub`, `b_del`, `b_ins`) and FiLM biases must either decay toward their *post-init* prior values (already handled if `_init_value` / snapshot is taken after `load_initial_model`, which `Trainer` captures at optimizer construction!) — verify in `optim.py` that `weight_decay_to_init` snapshots the initialized prior biases, not raw zeros.
- **Layer 2 Parquet input contract (from Project 1):**
  - Reads `<pairs_dir>/<source>/{short,medium,deep}/shard-*.parquet` with `PAIR_SCHEMA` (`pair_id`, `seq_a`, `seq_b`, `cigar`, `distance_t`, `seq_identity`, `n_sub`, `n_ins`, `n_del`, `max_indel_len`, `family_id`, `c30_cluster_id`, `source`, `db_source`).
  - Divergence bins are separate directories (`short`: `[0.01, 0.20]`, `medium`: `(0.20, 0.70]`, `deep`: `(0.70, 2.50]`) mixed at training time via OPLM's `InterleavedDataset` weights (zero offline re-sharding).
- **Compute, data & toolshed (`alava` & `coreweave-barcelona`):**
  - All Stage 1 `alava` 170M checkpoints (`A1` stable, `A2` batch-ramped, `A3` post-distillation) share `max_position_embeddings: 2049` and `norm_strategy: pre` (controlled comparison with zero context-widening mismatch).
  - Existing 1D+2D UniRef50 distillation shards are already staged on both `alava` and `coreweave-barcelona` at `/mnt/data/briney/oplm-data/uniref-distillation/`, enabling immediate `B3` joint Distill+Evo trials on `alava`.
  - 170M mid-training/annealing runs on `alava` (8× B200 nodes) at 4M–16M tokens/step: a 30B–50B token trial is ~3,750–12,500 steps (~2–4h on 1–4 nodes of 8× B200).
  - Tier-2 structure/inverse-folding evals leverage pre-staged toolshed containers (`esmfold2-fast@1.0.0`, `boltz-2@1.0.2`, `esm-if1@1.0.0`, `datascience@1.2.0`) and Zenodo `23315010` (`aux.tar.zst` Pfam labels + `sim.tar.zst` 553 held-out trees + `figure_data.tar.zst` PEINT baseline tables).

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs |
|---|---|---|
| **1. Factorized Edit-Flow CTMC + Per-Layer AdaLN-Zero/FiLM Conditioning** *(Chosen)* | Add shared `EvoConditioner` MLP + zero-init per-block FiLM `(1 + scale) * norm + shift` (bypassed at `evo_time=None`), zero-init `lock_embed`, shared `lm_head` for subs × learned $\lambda_{\text{sub}}$, plus $\lambda_{\text{del}}$ and $(\lambda_{\text{ins}}, q_{\text{ins}})$ heads; train with exact time-scaled CTMC Bregman bridge loss. | Native variable-length indels + continuous-time $\tau$-leaping + exact Chapman–Kolmogorov + native sub & indel VEP; respects `Canon` 1D convs & RoPE; bit-exact `OplmForMaskedLM` at `t=None`; ~3% param overhead. Touches `OplmBlock` guarded by `if evo_cond is not None`. |
| **2. Prefix-Token Conditioning + Same CTMC Heads** | Keep `OplmBlock` untouched; prepend 1–3 continuous conditioning prefix tokens before `<bos>`. | Zero edits to `OplmBlock`, *but* prefix tokens bleed into N-terminal residues through `Canon` depthwise 1D convs, shift RoPE indices, and attenuate across 24–48 layers during short 30–50B anneals. |
| **3. Discrete One-Step / Masked-Diffusion Edit Model** | Predict direct 1-step edit distribution $P(y \mid x, t)$ with standard cross-entropy instead of instantaneous CTMC rates. | Simplest loss, *but* encoder-only transformers cannot emit arbitrary multi-residue indels in one step without an encoder–decoder (like PEINT) or fixed expansion slots, and lose continuous-time trajectory simulation and native CTMC indel VEP. |

### Chosen Decision: **Approach 1 (Factorized Edit-Flow CTMC + Per-Layer FiLM Conditioning)**
Selected by the user because it is the only encoder-only architecture that preserves OPLM's `Canon` convolutions and bit-exact `OplmForMaskedLM` compatibility at `t=None` while supporting full Hybrid 1a+1b continuous-time substitutions, insertions, deletions, spatial locking, and native indel VEP.

---

## 5. Model Architecture & Mathematical Formulation

### 5.1 Config Fields (`OplmConfig`)
All fields default to off/inert so existing OPLM configs and checkpoints are unaffected:
- `evo_enabled: bool = False` — instantiates `evo_conditioner`, per-block `evo_film`, `evo_lock_embed`, and `evo_head`.
- `evo_cond_dim: int = 128` — bottleneck width of the shared `EvoConditioner` output vector `c` *(my call)*.
- `evo_t_min: float = 0.005` and `evo_t_max: float = 2.5` — log-time normalization bounds for Fourier encoding of $t_{\text{rem}}$.
- `evo_prior_sub_rate: float = 0.5` and `evo_prior_indel_rate: float = 0.05` — initial rate-head bias targets (via $\text{softplus}^{-1}$) matching empirical protein evolution priors *(my call)*.
- `evo_max_rate: float = 500.0` — soft clamp ceiling on predicted instantaneous rates (`[1e-5, 500.0]` in `fp32`), high enough to accommodate up to 50-aa insertion runs at small $t_{\text{rem}}$ without clipping *(my call)*.

### 5.2 Conditioning Modules (`src/oplm/model/evo_modules.py`)
1. **`EvoConditioner(cond_dim)`:**
   - Encodes three continuous per-token scalars:
     - Normalized log remaining time: $u_t = \frac{\log(\text{clamp}(t_{\text{rem}}, t_{\min}, t_{\max})) - \log t_{\min}}{\log t_{\max} - \log t_{\min}} \in [0, 1]$, projected via sinusoidal Fourier features (`64` dims).
     - Optional `sub_budget` ($\in [0, 1]$) + binary validity indicator `has_sub_budget` (`1.0` when conditioned, `0.0` when dropped to Mode 1b null — multiplied by a learned `null_sub_embed` when `0.0`).
     - Optional `indel_budget` ($\in [0, 1]$) + binary validity indicator `has_indel_budget` (`1.0` when conditioned, `0.0` when dropped to Mode 1b null — multiplied by a learned `null_indel_embed` when `0.0`; note `indel_budget = 0.0` with `has_indel_budget = 1.0` explicitly signals **sub-only engineering**!).
   - Passes the concatenated features through a 2-layer SiLU MLP (`d_in → cond_dim → cond_dim`, LayerNorm on output) producing `evo_cond: (B, T, cond_dim)`.
   - When `evo_time is None`, `EvoConditioner` is not called and `evo_cond = None`.
2. **Per-position `evo_lock_embed`:**
   - A single `nn.Parameter(torch.zeros(hidden_size))` in `OplmStack` (zero-initialized). When `locked_mask: (B, T)` (bool/float, `1` at frozen residues, `0` elsewhere) is supplied, add `locked_mask.unsqueeze(-1).to(h.dtype) * evo_lock_embed` to token embeddings before layer 0. When `locked_mask is None`, no-op.
3. **Per-block `EvoBlockModulator(cond_dim, hidden_size)` inside `OplmBlock`:**
   - Single zero-initialized projection `Linear(cond_dim, 4 * hidden_size, bias=True)` (`_init_zero = True`) producing `(scale_attn, shift_attn, scale_ffn, shift_ffn)`.
   - Applied inside `OplmBlock._forward_impl` **only when `evo_cond is not None`**:
     - After `attn_norm(x)` (before `conv_a` / `attention`): `attn_base = attn_base * (1.0 + scale_attn) + shift_attn`. *(Under `norm_strategy="hybrid"`, applied to `x` directly before attention.)*
     - After `ffn_norm(h)` (before `conv_c` / `ffn`): `h_norm = h_norm * (1.0 + scale_ffn) + shift_ffn`.
   - At step 0, `scale = 0, shift = 0`, so the block is an **exact identity** with respect to the pretrained checkpoint, and at `evo_cond is None` the linear layer is skipped completely.
   - **Param overhead at 170M (`hidden_size=768, layers=24, cond_dim=256`):** `24 × (256 × 3072) ≈ 18.9M`? Wait — **keep overhead lean!** Using a low-rank shared projection or `cond_dim=128` (`24 × 128 × 3072 = 9.4M`, ~5.5%) OR shared-base + per-layer low-rank (`cond_dim=128`, rank-64 per block = `24 × (128×64 + 64×3072)` ≈ 4.9M, ~2.8%) keeps param overhead **< 3% at 170M** and **< 1.5% at 600M/1B** while remaining blazing fast! *(My call: `cond_dim=128` with per-block `Linear(128, 4 * hidden_size)` if `hidden_size <= 768` or factorized bottleneck `128 → 64 → 4 * hidden_size` (~4.9M params at 170M, ~2.8% overhead) — exact choice finalized in the plan, both zero-init on the output projection.)*

### 5.3 Factorized CTMC Rate Heads (`EvoCTMCHead`)
Given final hidden states $h \in \mathbb{R}^{B \times T \times D}$ (where token `0` of each segment is `<bos>`, tokens `1..L` are canonical amino acids, and token `L+1` is `<eos>`) and `lm_head` logits $z = \text{lm\_head}(h) \in \mathbb{R}^{B \times T \times V}$:

Let $\mathcal{A}$ be the 20 canonical amino-acid token IDs in OPLM's tokenizer (`A..Y`, indexed `0..19`).

1. **Substitution rate $\lambda_{\text{sub}, i}$ and target distribution $q_{\text{sub}}(a \mid h_i, a \neq x_i)$** (for residue positions $i \in \{1..L\}$):
   - Scalar total substitution rate at site $i$: $\lambda_{\text{sub}, i} = \text{softplus}(w_{\text{sub}}^\top h_i + b_{\text{sub}})$ (computed in `fp32`, clamped to $[\epsilon_{\text{rate}}, \text{evo\_max\_rate}]$).
   - Target AA distribution reuses `lm_head` logits restricted to $\mathcal{A}$ with the current residue $x_i$ masked to $-\infty$:
     $$q_{\text{sub}}(a \mid h_i) = \text{softmax}_{a \in \mathcal{A} \setminus \{x_i\}}(z_{i, a})$$
   - Per-target substitution rate: $\lambda_{\text{sub}}(i \to a) = \lambda_{\text{sub}, i} \cdot q_{\text{sub}}(a \mid h_i)$.
2. **Deletion rate $\lambda_{\text{del}, i}$** (for residue positions $i \in \{1..L\}$):
   - $\lambda_{\text{del}, i} = \text{softplus}(w_{\text{del}}^\top h_i + b_{\text{del}})$ in `fp32`.
3. **Insertion rate $\lambda_{\text{ins}, i}$ and inserted-AA distribution $q_{\text{ins}}(a \mid h_i)$** (for insertion slots $i \in \{0..L\}$, where slot `i` inserts immediately to the **right** of token `i`: slot `0` = N-terminal insertion after `<bos>`, slot `L` = C-terminal insertion after residue $L$):
   - $\lambda_{\text{ins}, i} = \text{softplus}(w_{\text{ins}}^\top h_i + b_{\text{ins}})$ in `fp32`.
   - $q_{\text{ins}}(a \mid h_i) = \text{softmax}_{a \in \mathcal{A}}(W_{\text{ins}} \cdot \text{norm}_{\text{ins}}(\text{gelu}(\text{dense}_{\text{ins}}(h_i))))$, initialized directly from `lm_head` weights (`dense`, `norm`, and `decoder[AA_IDS]`) on `train.init_from` so step-0 insertion amino-acid probabilities start calibrated to natural protein composition!
   - *(Note: `<eos>` never emits sub/del/ins events; `<bos>` only serves as slot `0` for N-terminal insertions and never emits sub/del events!)*

### 5.4 Bridge Sampling & Exact Time-Scaled CTMC Bregman Loss
For each Layer 2 pair `(seq_a, seq_b, cigar, distance_t)`:
1. **Bidirectional flip:** With `p = 0.5`, swap `(seq_a, seq_b)` and call `flip_cigar(cigar)` (`I ↔ D`).
2. **Parse atomic edits from `cigar`:**
   - Walk `seq_a` (`len = L_a`) and `cigar`:
     - `=`: unchanged residue (eligible for `locked_mask`).
     - `X`: substitution at `pos_a` to target residue `aa_b`.
     - `D`: deletion at `pos_a`.
     - Contiguous `I` run of residues `(a_1, ..., a_k)` immediately following the last consumed `seq_a` index `slot` (`0..L_a`): ordered insertion run at `slot`.
3. **Sample intermediate bridge state $(x_u, t_{\text{rem}})$:**
   - Sample $u \sim \text{Uniform}[0, 1 - \epsilon_u]$ with $\epsilon_u = 0.02$ *(my call; avoids degenerate $t_{\text{rem}} = 0$ where zero edits remain)*, and set $t_{\text{rem}} = \max((1 - u) \cdot T, t_{\min})$.
   - Independently apply each `X` and `D` with probability $u$.
   - For each contiguous `I` run of length $k$, draw $m \sim \text{Binomial}(k, u)$, insert the first $m$ residues `(a_1, ..., a_m)` into $x_u$, and attach the remaining $r = k - m$ pending insertions `(a_{m+1}, ..., a_k)` to the insertion slot immediately following the last emitted residue (i.e., after `a_m` if $m > 0$, else after the preceding `seq_a` residue or `<bos>`).
   - If the sampled $x_u$ has zero remaining edits (possible at large $u$ on short-$T$ pairs), re-sample $u \sim \text{Uniform}[0, 0.5]$ once (or retain with zero positive-edit term — the rate integral alone still properly teaches low rates when $x_u = z_1$!). *My call:* retain zero-edit bridge samples cleanly without dropping them so the model also sees calibrated zero-remaining-edit examples at small $t_{\text{rem}}$, preventing positive rate drift!
   - Enforce `len(x_u) + 2 <= max_position_embeddings` (if an unusually long intermediate exceeds `2046`, cap/resample; Layer 2 already caps `seq_a, seq_b ≤ 2046` and monotonic CIGAR interpolation satisfies $\min(L_a, L_b) \le L_u \le \max(L_a, L_b) \le 2046$ — wait: if `seq_a` has deletions AND insertions, $L_u$ can transiently exceed $\max(L_a, L_b)$ by at most `n_ins`! So check `len(x_u) <= 2046` and drop/resample if exceeded!).
4. **Construct Option A conditioning targets on $x_u$ (length $L_u$):**
   - `sub_budget = n_rem_sub / L_u`, `indel_budget = (n_rem_del + n_rem_ins) / L_u`.
   - Conditioning dropout *(my call)*:
     - With `p = 0.50`: drop both budgets (`has_sub_budget = 0, has_indel_budget = 0`) → **autonomous Mode 1b**.
     - With `p = 0.35`: provide both budgets (`has_sub_budget = 1, has_indel_budget = 1`) → **full Mode 1a**.
     - With `p = 0.15`: provide `indel_budget` only (`has_sub_budget = 0, has_indel_budget = 1`) → teaches clean **sub-only (`indel_budget = 0`)** engineering without constraining exact substitution count!
   - `locked_mask`: with `p = 0.50`, leave all-zero; otherwise sample $f_{\text{lock}} \sim \text{Uniform}(0.05, 0.60)$ and randomly lock that fraction of residue positions having **no remaining `X` and no remaining `D`**. To keep locked-motif insertion semantics 100% consistent with inference (and ensure zero label leakage), define sentinel values `locked[0] = 0` (`<bos>`) and `locked[L_u + 1] = 0` (`<eos>`) and an insertion-slot lock mask `slot_locked[i] = locked[i] & locked[i + 1]` for `i ∈ {0..L_u}` (locking insertions strictly *inside* contiguous locked motifs while keeping motif-flanking slots unlocked in-distribution). If any remaining insertion ($r_i > 0$) falls on a slot where `slot_locked[i] == 1`, unlock residue `i + 1` before finalizing `locked_mask` and `slot_locked`.
5. **Exact Time-Scaled CTMC Bregman Loss:**
   For unlocked residue positions $\mathcal{U}_{\text{res}} = \{i \in \{1..L_u\} : \text{locked}[i] = 0\}$ and unlocked insertion slots $\mathcal{U}_{\text{slot}} = \{i \in \{0..L_u\} : \text{slot\_locked}[i] = 0\}$:
   $$\mathcal{L}_{\text{seq}} = \frac{1}{L_u} \left[ t_{\text{rem}} \left( \sum_{i \in \mathcal{U}_{\text{res}}} (\lambda_{\text{sub}, i} + \lambda_{\text{del}, i}) + \sum_{i \in \mathcal{U}_{\text{slot}}} \lambda_{\text{ins}, i} \right) - \sum_{(i, a) \in E_{\text{sub}}} \log\bigl(t_{\text{rem}} \lambda_{\text{sub}, i} q_{\text{sub}}(a \mid h_i)\bigr) - \sum_{i \in E_{\text{del}}} \log\bigl(t_{\text{rem}} \lambda_{\text{del}, i}\bigr) - \sum_{(i, r_i, a_{\text{next}}) \in E_{\text{ins}}} \Bigl( r_i \log\bigl(t_{\text{rem}} \lambda_{\text{ins}, i}\bigr) + \log q_{\text{ins}}(a_{\text{next}} \mid h_i) \Bigr) \right]$$
   *(For multi-residue remaining insertion runs $r_i \ge 1$ at slot $i$, weighting $-\log(t_{\text{rem}} \lambda_{\text{ins}, i})$ by $r_i$ gives exact minimizer $\lambda_{\text{ins}, i}^* = \mathbb{E}[r_i \mid x_u, t_{\text{rem}}] / t_{\text{rem}}$, while $q_{\text{ins}}$ is supervised directly on $a_{\text{next}}$ — the next un-emitted residue in the ordered insertion run — matching sequential left-to-right insertion during $\tau$-leaping. Log both raw Bregman and shifted non-negative Bregman by adding $\sum_{e} (\log r_e - 1)$ per active event for intuitive W&B curves.)*
   - **Why time-scaling by $t_{\text{rem}}$ works:** Multiplying the standard per-unit-time CTMC Bregman divergence by $t_{\text{rem}} > 0$ does not change its stationary point ($\nabla_\lambda (t_{\text{rem}} \lambda - r \log(t_{\text{rem}} \lambda)) = 0 \iff \lambda^* = r / t_{\text{rem}}$), while completely eliminating $1/t_{\text{rem}}$ gradient blow-up for short-branch pairs ($T \approx 0.01$)!

---

## 6. `EvoTask`, Dataloader, and Multi-Objective Mixing

### 6.1 Layer 2 Pair Dataset & Packed Collator (`src/oplm/evo/data.py`)
- **`EvoPairDataset(IterableDataset)`:** Streams Project 1's sharded `PAIR_SCHEMA` Parquet files (supporting multiple source/bin directories mixed via OPLM's existing `InterleavedDataset`, with rank/worker striping and deterministic `set_epoch` / resume-cursor forwarding matching `FoldTask`).
- **Default divergence-bin mixing weights *(my call, YAML-configurable)*:** `short: 0.30, medium: 0.40, deep: 0.30` (tunable per run via `data.train` entry weights with zero re-sharding).
- **On-the-fly bridge sampling & sequence packing:**
  - Worker-side CPU collator flips `(seq_a, seq_b)` with `p=0.5`, runs the fast $O(L)$ CIGAR bridge sampler, builds `input_ids`, `segment_ids`, `cu_seqlens`, per-token `evo_time`, `sub_budget`, `has_sub_budget`, `indel_budget`, `has_indel_budget`, `locked_mask`, and sparse edit target tensors (`sub_indices`, `sub_targets`, `del_indices`, `ins_indices`, `ins_counts`, `ins_targets`).
  - Packs multiple variable-length intermediate sequences $x_u$ up to `max_position_embeddings` (`2048`) per row (greedy bin-packing identical to `pack_sequences=True` in MLM), achieving >95% token utilization under `packed_attention="varlen"`!

### 6.2 `EvoTask` & Optional MLM / Distillation Anchor (`src/oplm/evo/training.py`)
- New config block `evo: EvoRunConfig | None = None` in `src/oplm/config.py` (following `fold: FoldRunConfig | None = None` and `distill: DistillConfig | None = None`), carrying `anchor_mode: "none" | "mlm" | "distill"`, `anchor_fraction: float` (e.g., `0.0`, `0.10`, `0.20`), `anchor_loss_weight: float = 1.0` *(my call — balances per-token MLM/Distill CE against per-token time-scaled CTMC Bregman loss)*, `evo_head_lr_mult: float = 2.0` *(my call — optional LR multiplier on freshly initialized `evo_*` parameters)*, and `distill_aux_init_from: str | None = None` (optional path to warm-start `AuxContactManager` from `A3`'s `distill_aux.pt`, default `None` = cold-start).
- `EvoTask` implements `TrainTask`:
  - `build_model(cfg, initialization_source)`: constructs `OplmForMaskedLM(cfg.model)` with `evo_enabled=True`, loading pretrained backbone + `lm_head` via `load_initial_model` (extending `initialization.py` allowlist for `evo_*` keys and copying `lm_head` weights into `evo_head.ins_*` + initializing prior rate biases).
  - `build_dataloader(cfg)` & **DDP `find_unused_parameters=False` safety *(my call)***:
    - Keeps OPLM's `find_unused_parameters=False` DDP fast path completely intact (never forcing `find_unused_parameters=True`, which degrades multi-node DDP and `torch.compile`).
    - When `anchor_fraction > 0`, every optimizer step **always** executes Evo (`evo_*` parameters always receive real gradients): if `grad_accum >= 2`, anchor micro-batches are placed deterministically on the final micro-step(s) of scheduled anchor optimizer steps; if `grad_accum == 1`, scheduled anchor steps pair one Evo forward + one `t=None` anchor forward inside the same `step()` call (`loss = loss_evo + anchor_loss_weight * loss_anchor`). Each forward still sees a pure `"evo"` or pure `"anchor"` packed tensor, keeping two clean `torch.compile` graphs.
  - `step(model, batch)`: returns `StepResult` with rich `evo/*` metrics (`loss_sub`, `loss_del`, `loss_ins`, `loss_short`, `loss_medium`, `loss_deep`, `ins_del_ratio`, `rate_calibration_ratio`, plus `anchor/loss` on anchored steps).
  - When `evo.anchor_mode == "distill"` and `distill.contact_weight > 0`, reuses `DistillMLMTask`'s `AuxContactManager` hooks (`contact_head: "attention"`, `contact_weight: 0.25`, `alpha: 0.5`), gating `step_aux()` on a `self._aux_ran_in_window` flag so `AuxContactManager` only steps AdamW and advances its LR schedule on optimizer steps that actually ran a distillation micro-batch!

---

## 7. Inference Sampler & Bidirectional CTMC VEP (`src/oplm/evo/sampler.py`, `vep.py`)

### 7.1 Continuous-Time Adaptive $\tau$-Leaping Sampler (`evolve_sequence` / `evolve_batch`)
Given input sequence $x_0$, target evolutionary time $T$, base max step $\Delta t_{\max} = 0.05$ (`max_total_steps = 512`), optional `sub_budget`, `indel_budget`, `locked_positions`, `lock_flanking_indels: bool = False`, and `temperature` (`1.0` for calibrated phylogeny, `< 1.0` for high-foldability engineering):
- Maintain current sequence $x$, remaining time $t_{\text{rem}} = T$, and tracked `locked_mask` (updated dynamically as insertions/deletions shift indices so locked residues stay pinned to the exact original residues throughout the trajectory!).
- Loop while $t_{\text{rem}} > 0$ (up to `max_total_steps`):
  1. Run one encoder forward pass with `(t_rem, rem_sub_budget, rem_indel_budget, locked_mask)` → rates $(\lambda_{\text{sub}}, \lambda_{\text{del}}, \lambda_{\text{ins}})$ and distributions $(q_{\text{sub}}, q_{\text{ins}})$.
  2. Enforce hard constraints: zero $\lambda_{\text{sub}}, \lambda_{\text{del}}$ on `locked_mask == 1`; zero $\lambda_{\text{ins}}$ on interior locked-motif slots (`locked[i] & locked[i + 1]`, matching training §5.4 — or also zero flanking slots `locked[i] | locked[i + 1]` when `lock_flanking_indels=True`); if `indel_budget == 0`, zero $\lambda_{\text{del}}$ and $\lambda_{\text{ins}}$ strictly.
  3. **Adaptive step size *(my call — eliminates truncation bias on multi-residue insertions)*:** set
     $$\Delta t = \min\left(\Delta t_{\max},\; t_{\text{rem}},\; \frac{0.25}{\max_i \lambda_{\text{ins}, i} + 10^{-6}}\right)$$
     (enforcing a minimum floor $\Delta t \ge T / \text{max\_total\_steps}$ so termination is guaranteed). Because $\lambda_{\text{ins}, i} \Delta t \le 0.25$ naturally whenever below the step cap, $\Pr(n_i \ge 2) < 0.026$, allowing 10–50 aa multi-residue insertions to unfold autoregressively across adaptive sub-steps without biasing `ins_del_ratio` or Chapman–Kolmogorov consistency!
  4. Sample events over $\Delta t$:
     - At each residue $i$: total leaving rate $\Lambda_i = \lambda_{\text{sub}, i} + \lambda_{\text{del}, i}$; event occurs with probability $1 - e^{-\Lambda_i \Delta t}$, choosing `DEL` with prob $\lambda_{\text{del}, i}/\Lambda_i$ else `SUB` with AA drawn from $\text{softmax}(\log q_{\text{sub}} / \tau)$.
     - At each slot $i$: sample $n_i \sim \text{Poisson}(\lambda_{\text{ins}, i} \Delta t)$ (without hard-clamping at coarse $\Delta t$; in the rare $n_i \ge 2$ tail, emit $n_i$ draws from $\text{softmax}(\log q_{\text{ins}} / \tau)$ while respecting `max_len`).
  5. Apply all sampled edits cleanly in a single left-to-right pass, updating `locked_mask` indices, decrementing $t_{\text{rem}} \leftarrow \max(0, t_{\text{rem}} - \Delta t)$ and remaining Mode 1a budgets.

### 7.2 Bidirectional CTMC Zero-Shot VEP (`score_variants_ctmc`)
For any variant `(wt, mut)` (single/multi substitution, deletion, insertion, or compound indel) aligned via `align_pair(wt, mut)` (or directly parsed from ProteinGym's `mutated_sequence`):
- Compute instantaneous forward log-rate $\log \lambda(\text{wt} \to \text{mut}; t_{\text{vep}})$ and reverse log-rate $\log \lambda(\text{mut} \to \text{wt}; t_{\text{vep}})$ at small probe time $t_{\text{vep}} = 0.05$ (autonomous Mode 1b, `budget=null`, `locked_mask=0`):
  - For each substitution $i: a \to b$: $\log(\lambda_{\text{sub}, i}(\text{wt}) q_{\text{sub}}(b \mid \text{wt}, i)) - \log(\lambda_{\text{sub}, i}(\text{mut}) q_{\text{sub}}(a \mid \text{mut}, i))$.
  - For a deletion of residues $a_1 \dots a_k$ at position $i$: forward sums $\sum_{j=0}^{k-1} \log \lambda_{\text{del}, i+j}(\text{wt})$, reverse sums $k \log \lambda_{\text{ins}, i-1}(\text{mut}) + \sum_{j=0}^{k-1} \log q_{\text{ins}}(a_j \mid \text{mut}, i-1)$.
  - For an insertion of $b_1 \dots b_k$ after slot $i$: exact symmetric negation of the deletion formula.
- By detailed balance ($\frac{\lambda(\text{wt}\to\text{mut})}{\lambda(\text{mut}\to\text{wt})} = \frac{\pi(\text{mut})}{\pi(\text{wt})}$), constant global rate/length offsets cancel out automatically, yielding a unified, calibrated fitness score $\log \frac{p(\text{mut})}{p(\text{wt})}$ across substitutions AND indels!

---

## 8. Evaluation Harness & Baselines

### 8.1 Tier 1 — Fast In-Training Evals (`src/oplm/eval/tasks/`)
Run automatically during every annealing run via `Evaluator`:
1. **`evo_bridge` (`@register_eval_task("evo_bridge")`):**
   - Evaluates held-out Layer 2 Parquet shards (`pairs/uniref50_val/` + a 2,000-pair TrRosetta val slice) on deterministic fixed seeds.
   - Logs: `loss`, `loss_short`, `loss_medium`, `loss_deep`, `loss_sub`, `loss_del`, `loss_ins`, `ins_del_ratio` ($\sum \lambda_{\text{ins}} / \sum \lambda_{\text{del}}$, healthy target $\approx 0.85\text{--}1.15$), `rate_calibration_ratio` (target $\approx 1.0$), `mode1a_budget_mae` (predicted expected edits vs. conditioned budget), and **`ck_consistency_jsd` / `ck_rate_error`** (Chapman–Kolmogorov self-consistency: comparing predicted marginal edit distribution at $t = 0.6$ against 2-step rollout $2 \times 0.3$ on 256 val sequences).
2. **`proteingym_indels` (`@register_eval_task("proteingym_indels")`):**
   - Loads ProteinGym's **66 DMS indel assays** (plus ProteinGym clinical indels) and scores every variant using bidirectional CTMC LLR (`score_variants_ctmc`), reporting mean `spearman`, `auroc`, and `top_k_precision` (sharded across ranks identically to `ProteinGymEvalTask`).
3. **Existing OPLM guardrails (already registered in `src/oplm/eval/tasks/`):**
   - `proteingym` (217 DMS substitutions at `t=None` masked-marginals — plus optional `scoring="ctmc"` mode to compare CTMC vs. MLM substitution VEP!).
   - `proteingym_clinical` (clinical substitutions).
   - `structure` (`pdb40_256` / `cameo` P@L contact guardrail at `t=None` — ensures annealing doesn't erode OPLM's structural representations).

### 8.2 Tier 2 — Full Offline Benchmark Suite (`tools/evo_eval/`)
Executed on winning checkpoints after each trial phase via `flyloft` using toolshed containers (`esmfold2-fast@1.0.0`, `boltz-2@1.0.2`, `esm-if1@1.0.0`):
1. **PEINT 553 TrRosetta Held-Out Phylogenetic Trees** (using `sim.tar.zst` trees/roots and `aux.tar.zst` `annotations/pfam_domains_seq1.json` from Zenodo `23315010` — strictly held out under Bit 0!):
   - Tree-guided Mode 1b simulation from each family's root along branch lengths (512 leaves/family or matched leaf count).
   - Metrics: site-wise conservation JSD vs. real MSA, ProstT5/structure foldability (`esmfold2-fast` pLDDT & TM-score vs. ground-truth PDB), `esm-if1` self-consistency likelihood, **80 novel-Pfam OOD subset** breakdown, **Historian progressive indel-length fidelity**, and **$L > 1022$ `uniref50_test`** long-protein trajectory benchmark.
2. **Engineering Diversity-vs-Foldability Pareto & Spatial-Locking Stress Test:**
   - Wild-types: ~150 held-out proteins drawn strictly from existing holdouts (Bits 0, 1, 3 + held-out antibodies, per Project 1 decision 2A — zero leakage).
   - Sweep target divergences (`5%`, `10%`, `20%`, `35%`, `50%` sequence identity change) across three modes:
     - Autonomous Mode 1b
     - Mode 1a `indel_budget=0` (sub-only engineering)
     - Mode 1a with active-site / interface / antibody-framework `locked_mask` (30–60% locked)
   - Metrics: lock violation rate (must be `0.0%`), achieved vs. target edit budget MAE, mean pairwise diversity among 16 samples per WT, fraction folding with `pLDDT >= 70` & `TM-score >= 0.7` (`esmfold2-fast` / `boltz-2`), and active-site motif RMSD preservation.
3. **Contextual Baselines:**
   - Evolutionary simulators: **PEINT** (`ESM2-150M`, `ESMC-300M` from Zenodo `23315010`), **DPLM-Evo**, **EditJumps**, **IQ-TREE2 AliSim** (`WAG`, `LG`, `LG+S256`).
   - General PLMs: **OPLM base / distilled** (own ablation control), **ESM-C 300M/600M**, **ProGen2/3**, **ESM3-Open / DPLM-2**.
   - MSA-conditioned upper bound: **PoET-2 / ProFam** (labeled explicitly as MSA-prompted ceiling).

---

## 9. 170M Mid-Training / Annealing Exploration & Gate 2 Experiment Matrix (`alava`)

Following OPLM's **`stable → mid-train (anneal data mix at stable-like LR) → decay`** lifecycle, all initial runs use **170M checkpoints** (`norm_strategy: pre`, `max_position_embeddings: 2049`) initialized via `train.init_from`, **5% linear warmup** (~1.5–2.5B tokens), peak backbone `lr: 0.002` (matching `configs/scaling.yaml` / stable plateau final LR) with `evo_head_lr_mult: 2.0` on newly added `evo_*` params *(my call)*, `optimizer: muon` (`mup_enable: true`, `adam_eps: 1e-15`), `packed_attention: varlen`, `ema_decay: 0.999` *(my call — stabilizes rate heads at inference, matching `FoldTask`)*, and `30B–50B` token budgets (~2–4h/arm on `alava` B200s):

### Stage 1 — Mid-Training & Annealing Strategy Ablation (30B tokens/arm, Day-1 `pairs/trrosetta/` immediately!)
1. **Checkpoint origin (fixed 90% Evo + 10% MLM anchor, 3-phase `wsd_linear`: 5% warmup → 65% mid-train plateau → 30% linear decay at 4M tokens/step):**
   - `A1`: 170M standard stable checkpoint (4M batch)
   - `A2`: 170M batch-ramped checkpoint (`4M → 8M → 16M` / `32M`)
   - `A3`: 170M post-1D+2D-distillation checkpoint
2. **Objective & anchor mix (on winning checkpoint from A1–A3, `anchor_loss_weight: 1.0`):**
   - `B1`: 100% Evo (pure CTMC)
   - `B2`: 90% Evo + 10% MLM (`t=None`)
   - `B3`: 80% Evo + 20% 1D+2D Distillation (`t=None`, `/mnt/data/briney/oplm-data/uniref-distillation/`, `contact_head: "attention"`, `contact_weight: 0.25`, `alpha: 0.5`; cold-start `AuxContactManager` by default, with optional `distill_aux_init_from` arm to compare reloading `A3`'s `distill_aux.pt`)
3. **Mid-train / decay schedule & batch-size ramp (on winning checkpoint + mix):**
   - `C1`: **3-phase `wsd_linear`** (5% warmup → 65% stable mid-train plateau → 30% linear decay at constant 4M tokens/step)
   - `C2`: **3-phase `wsd_power`** (5% warmup → 75% `wsd_power` gentle mid-train decay → 20% linear cooldown, plus optional `warmup_cosine` arm for direct comparison)
   - `C3`: **3-phase `wsd_linear` + batch-size ramp during decay** (`train.batch_schedule`: `4M → 8M → 16M` tokens/step at fixed peak `lr: 0.002`, matching `alava`'s batch-ramped anneal recipe)

### Stage 2 — Gate 2 Data Mix Trial (50B tokens/arm, winning Stage 1 recipe)
- `D1`: `pairs/trrosetta/` only (apples-to-apples benchmark vs. PEINT `ESM2-150M` / `ESMC-300M`)
- `D2`: `trrosetta + openproteinset + uniref50_pilot_uniref30` (Approach 1 proxy)
- `D3`: `trrosetta + openproteinset + uniref50_pilot_full` (Approach 2 proxy — only if Project 1 Gate 1 carries `envdb`)
- *(Optional `D4`: `uniref50_pilot_uniref30` only — isolates HHblits twilight-zone value)*

### Stage 3 — Anneal Horizon & Scale-Up
- Sweep anneal budget (`30B` vs. `50B` vs. `100B` vs. `20%` of full pretraining tokens) on the winning Stage 1+2 recipe, then scale to 600M / 1B+ checkpoints.

---

## 10. Verification & Acceptance Criteria

1. **Bit-exact `t=None` backwards compatibility:** Unit test confirming `OplmForMaskedLM(cfg_evo_enabled)` loaded via `load_initial_model` from a base checkpoint produces outputs within `atol=0` (exact) of the base model when `evo_time=None`, and within `1e-6` at step 0 with `evo_time=0.5` (because FiLM & `lock_embed` are zero-initialized).
2. **Packed `varlen` parity:** Unit test confirming a packed 3-sequence batch with distinct `(t_rem, sub_budget, indel_budget, locked_mask)` per segment produces identical CTMC rates and loss to running the 3 sequences separately unpacked (`atol=1e-4` in bf16, `1e-6` in fp32).
3. **CTMC Bregman & bridge correctness:** Synthetic constant-rate LG/indel Markov chain smoke test verifying that training `EvoCTMCHead` (or a tiny 2-layer `OplmForMaskedLM`) on simulated pairs recovers the true substitution, insertion, and deletion rates within 10% and achieves `rate_calibration_ratio ≈ 1.0`, `ins_del_ratio ≈ 1.0`, and `ck_rate_error < 0.05`.
4. **Hard Mode 1a safety:** Sampler tests verifying `0.0%` mutation/deletion at locked positions (even across trajectories with insertions and deletions shifting coordinates!), `0` indels when `indel_budget=0`, and clean length clamping at `max_len`.
5. **End-to-end `Trainer` + `EvoTask` smoke test:** Multi-step CPU/GPU `Trainer` run with `train.init_from`, `EvoTask` (both pure Evo and 10% MLM anchor), `evo_bridge` + `proteingym_indels` evals, checkpoint save/resume, and HF `save_pretrained` / `from_pretrained` round-trip.
6. **Code & docs quality:** `pytest -m "not slow"`, `ruff check src/`, `ruff format --check src/`, `ty check src/`, and `pytest tests/test_docs.py` all green; home doc updated in the same PR.

---

## 11. Decisions Made & What's Left to the Builder

### User-Confirmed Decisions
- **Dual-mode `OplmForMaskedLM` compatibility:** Zero-init conditioning bypassed at `t=None`, sharing `lm_head`, supporting standalone Evo, post-distillation Evo, and joint Evo + MLM/distill mixing in one model class.
- **Option A Hybrid 1a+1b trained in-distribution:** Time $t$ + optional `(sub_budget, indel_budget)` (with dropout to null for Mode 1b and explicit `0` for sub-only engineering) + per-position `locked_mask` trained on unchanged columns.
- **Approach 1 architecture:** Factorized Edit-Flow CTMC + per-layer zero-init FiLM conditioning (`(1 + scale) * norm + shift`).
- **Initialization, checkpoints & mid-training lifecycle:** All `alava` 170M checkpoints (`A1–A3`) are `norm_strategy: pre`, `max_position_embeddings: 2049`, with 1D+2D distillation shards staged at `/mnt/data/briney/oplm-data/uniref-distillation/` on both `alava` and `barcelona`; weights-only `train.init_from` with short warmup into a `stable → mid-train → decay` lifecycle starting at `30B–50B` tokens (with horizon scaling toward ~20% full-train budget).

### Designer Calls (marked for user check during approval)
1. **Time-scaled CTMC Bregman loss (§5.4):** Multiply the exact CTMC Bregman divergence by $t_{\text{rem}}$ to eliminate $1/t_{\text{rem}}$ gradient spikes as $u \to 1$ while keeping the exact instantaneous rate minimizer $\lambda^* = \mathbb{E}[r]/t_{\text{rem}}$; supervise `q_ins` on `a_next` (sequential left-to-right insertion) and set `evo_max_rate = 500.0` so 50-aa insertion runs aren't clipped at small $t_{\text{rem}}$.
2. **Consistent locked-motif insertion-slot semantics (§5.4 & §7.1):** Lock insertions strictly *inside* contiguous locked motifs (`slot_locked[i] = locked[i] & locked[i + 1]`, with `<bos>`/`<eos>` unlocked) during both training and default inference (`lock_flanking_indels=False`), unlocking `i + 1` if a training insertion falls inside a locked pair so motif-flanking slots stay in-distribution.
3. **Adaptive $\Delta t$ $\tau$-leaping (§7.1):** Choose $\Delta t = \min(0.05,\; t_{\text{rem}},\; 0.25 / (\max_i \lambda_{\text{ins}, i} + 10^{-6}))$ instead of hard-clamping $n_i \le 1$ at coarse $\Delta t$, preserving unbiased `ins_del_ratio`, exact Chapman–Kolmogorov consistency, and 10–50 aa insertions over short $T$.
4. **DDP `find_unused_parameters=False` safety for anchored runs (§6.2):** Pair anchor micro-batches inside the same optimizer step as Evo micro-batches (never enabling `find_unused_parameters=True`), gate `AuxContactManager.step()` on `self._aux_ran_in_window`, and default `anchor_loss_weight = 1.0`.
5. **Conditioning bottleneck, prior bias & `ins_aa` warm-start (§5.1–§5.3):** `evo_cond_dim = 128` (<3% param overhead at 170M), `50%` null / `35%` full / `15%` indel-only budget dropout, `50%` random `locked_mask`, `b_sub = softplus^-1(0.5)`, `b_del = b_ins = softplus^-1(0.05)`, and copying `lm_head` weights into `evo_head.ins_*` on `init_from`.
6. **Mid-training LR, `B3` aux head, schedules & EMA (§9):** Peak backbone `lr: 0.002` (matching `configs/scaling.yaml` / stable final LR) + `evo_head_lr_mult: 2.0`, 3-phase `wsd_linear` (`C1`) vs. 3-phase `wsd_power` (`C2`, + optional `warmup_cosine`) vs. batch-ramped decay (`C3`), cold-start `AuxContactManager` on `B3` (with optional `distill_aux_init_from` to test reloading `A3`), and `ema_decay: 0.999`.

### Left to the Builder
- Exact low-rank vs. direct linear shape for `EvoBlockModulator` (within `<3%` param overhead at 170M) and exact Triton/compiled tensor fusion choices.
- Exact `EvoPairDataset` prefetch/buffer sizing and CPU worker count for on-the-fly CIGAR bridge sampling.
- Exact `tools/evo_eval/` job-sharding layout across `esmfold2-fast@1.0.0` / `boltz-2@1.0.2` / `esm-if1@1.0.0` on `coreweave-barcelona`.
- Exact `configs/evo/` YAML preset filenames and W&B metric grouping names.
