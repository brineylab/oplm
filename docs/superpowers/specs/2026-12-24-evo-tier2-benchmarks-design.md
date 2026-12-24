# OPLM.evo Tier-2 Evolutionary Benchmark Wave — Design Spec

**Date:** 2026-12-24
**Scope:** Offline Tier-2 evolutionary evaluation suite under `tools/evo_eval/` (Approach A: modular offline suite delivered in two focused PRs, keeping `src/oplm/` lean and training-dependency-free).

## 1. Intent & Why

Tier-1 in-training evaluations (`evo_bridge`, `proteingym`, `proteingym_indels`, `proteingym_clinical`, `structure`, `uniref`) track training convergence and base-model guardrails cheaply during annealing. Once a checkpoint is trained, we need a comprehensive offline benchmark suite that tests how `OPLM.evo` actually behaves across the four scientific axes that distinguish modern evolutionary protein models (**PEINT**, **DPLM-Evo**, **EvoFlows**, **MuseDrift**, **Pinion**, **PHYLA**, **PoET-2**):

1. **Higher-order epistasis & structural coevolution in simulated families:** Does tree-guided simulation recover long-range 3D contacts (beyond single-site conservation JSD)?
2. **Phylogenetic dynamics & tree geometry:** Do instantaneous CTMC rates rank real evolutionary substitutions along ancestral branches (Pinion-style), and do model distances reconstruct phylogenetic branch lengths and tree topologies (PHYLA-style)?
3. **Identity-controlled generative manifold & functional retention:** Across 30%–95% sequence identity targets (MuseDrift-style), how accurately does `OPLM.evo` hit the requested identity while preserving foldability, Pfam homology, and enzyme function without mode collapse?
4. **External VEP, epistasis, and indel generalization beyond ProteinGym:** How do bidirectional CTMC scores compare against base MLM marginals on **Topolska Indelome** (*Nature Comm.* 2025), **Human Domainome 1.0** (*Nature* 2025), and **Tsuboyama Mega-scale** (stability, indels, and double-mutant epistasis)?

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Modular offline modules under `tools/evo_eval/`**, runnable on any `OplmForMaskedLM` HF checkpoint (`evo_enabled=True`, and MLM-only baselines where applicable) with pure-Python/NumPy/PyTorch cores and zero mandatory external binary dependencies.
- **Full backwards compatibility** with existing `tools/evo_eval/{trees,engineering,cluster_eval}.py` APIs and all tests in `tests/evo_eval/test_tier2_eval.py`.
- **Reuse existing `oplm` primitives** rather than re-implementing math: `oplm.eval.metrics.contact.{apply_apc,compute_contact_map,contact_positions_valid}`, `oplm.data.structure.loader.load_structures`, `oplm.eval.metrics.{ranking,classification}`, `oplm.evo.{sampler,vep}`, and `oplm.eval.tasks.variant_scoring`.
- **Optional external oracle hooks** (`hmmsearch`, `CLEAN`, `esmfold2-fast`, `boltz-2`, `FoldX`) with strict pure-Python output parsers and dry-run `flyloft` orchestration in `tools/evo_eval/cluster_eval.py`.
- **Deterministic, self-contained unit tests** on realistic synthetic & real-format data under `tests/evo_eval/`.

### Non-Goals
- Do **not** add external benchmark loaders (Indelome, Domainome, Mega-scale) into `src/oplm/eval/tasks/` or the in-loop training evaluator.
- Do **not** commit internal cluster/S3/`s5cmd` download plumbing into `oplm`. All CLIs take explicit local paths to staged data directories or manifests.
- Do **not** require `hmmer`, `CLEAN`, `FoldX`, `scipy`, or `scikit-learn` to be installed in the Python environment; pure-NumPy/PyTorch math runs everywhere, and external oracles are invoked as separate cluster container stages whose outputs are parsed offline.

### Anti-Goals
- **No silent length/alphabet corruption:** Invalid sequences, mismatched lengths between MSA and PDB structure, or missing columns must raise explicit `ValueError`s or be explicitly counted as skipped in summary JSONs (never silently scored as `0.0` in an average).
- **No `O(M^2)` GPU forward blowups** on phylogenetic trees: tree-recovery distances must require $O(M)$ forward passes per family (one per leaf), never $O(M^2)$.
- **No `O(L^6)` CPU OOMs** in mfDCA: enforce an explicit `dca_max_len` cap (default `512`, using GPU `torch.linalg.inv` when CUDA is available and skipping DCA cleanly with `dca_skipped_long=True` while still computing $O(L^2)$ MI+APC when $L > \text{dca\_max\_len}$).

## 3. Approaches Considered

- **Approach A (Selected): Modular offline suite in `tools/evo_eval/` across 2 PRs.**
  - *PR 1 (Evolutionary Physics):* `tools/evo_eval/coevolution.py` (+ `trees.py` opt-in hook) and `tools/evo_eval/phylogeny.py`, wired into `cluster_eval.py` and `docs/evo.md`.
  - *PR 2 (Controlled Generation & External VEP):* `tools/evo_eval/manifold.py` (MuseDrift 30%–95% identity sweep + HMMER/CLEAN/FoldX parsers) and `tools/evo_eval/vep_benchmarks.py` (Indelome, Domainome 1.0, Tsuboyama Mega-scale + double-mutant epistasis + CTMC indel length-entropy calibration), wired into `cluster_eval.py` and `docs/evo.md`.
  - *Why selected:* Zero coupling to the training loop, clean separation of concerns, easy to run against arbitrary checkpoints and baseline models, and matches existing `tools/evo_eval/` conventions.
- **Approach B (Rejected): Split external VEP into `src/oplm/eval/tasks/` (`oplm eval`) and generative/phylo into `tools/evo_eval/`.**
  - *Why rejected:* Bloats the core `oplm` package with dataset-specific CSV/TSV quirks for three external benchmarks that are only evaluated offline post-training.

## 4. Detailed Design — PR 1: Evolutionary Physics

### 4.1 Simulated-MSA Coevolution & Contact Recovery (`tools/evo_eval/coevolution.py`)

**Public API:**
- `compute_sequence_weights(msa_int: np.ndarray, *, theta: float = 0.8) -> tuple[np.ndarray, float]`
  - Encodes aligned equal-length sequences over 21 states (`EVO_AA_ORDER` indices `0..19`, gap `'-'` / `'.'` / unknown -> index `20`).
  - Computes 80%-identity cluster weights $w_s = 1 / \sum_{s'} \mathbb{I}[\text{id}(s, s') \ge \theta]$ and $M_{\text{eff}} = \sum_s w_s$.
  - If $N > \text{max\_seqs}$ (default `2048`), deterministically subsamples `max_seqs` rows with a fixed seed (always retaining row 0 = query/root if present).
- `compute_mi_apc(msa: Sequence[str], *, theta: float = 0.8, pseudocount: float = 1.0, max_seqs: int = 2048) -> tuple[np.ndarray, float]`
  - Weighted empirical single-site frequencies $f_i(a)$ and joint pair frequencies $f_{ij}(a, b)$ over 21 states with uniform Laplace pseudocount $\alpha$ (`(counts + alpha / q) / (meff + alpha)` and `(pair_counts + alpha / q^2) / (meff + alpha)`).
  - Computes $MI_{ij} = \sum_{a,b=0}^{20} f_{ij}(a, b) \ln \frac{f_{ij}(a, b)}{f_i(a) f_j(b)}$, zeroes the diagonal, applies `oplm.eval.metrics.contact.apply_apc`, symmetrizes, and returns `(score_matrix_L_x_L, meff)`.
- `compute_mfdca_apc(msa: Sequence[str], *, theta: float = 0.8, pseudocount_ratio: float = 0.5, max_seqs: int = 2048, ridge: float = 1e-4, device: torch.device | None = None) -> tuple[np.ndarray, float]`
  - Mean-field Direct Coupling Analysis (Morcos et al. 2011):
    - Pseudocount-regularized frequencies $\tilde{f}_i(a) = (1 - \lambda) f_i(a) + \lambda / 21$, $\tilde{f}_{ij}(a, b) = (1 - \lambda) f_{ij}(a, b) + \lambda / 21^2$ with $\lambda = \text{pseudocount\_ratio}$.
    - Builds connected covariance matrix $C \in \mathbb{R}^{20L \times 20L}$ over non-gap states $a, b \in \{0, \dots, 19\}$: $C_{(i,a),(j,b)} = \tilde{f}_{ij}(a, b) - \tilde{f}_i(a)\tilde{f}_j(b)$ (with $C_{(i,a),(i,b)} = \tilde{f}_i(a)\delta_{ab} - \tilde{f}_i(a)\tilde{f}_i(b)$ on diagonal blocks + `ridge * I`).
    - Computes $J = -C^{-1}$ using `torch.linalg.inv` on `device` (CUDA float32 when available, else CPU float64 for $L \le 256$ / float32 for $L > 256$).
    - Embeds each $20 \times 20$ block $J_{ij}$ into $21 \times 21$ (gap row/col = 0), transforms to zero-sum (Ising) gauge $\tilde{J}_{ij}(a, b) = J_{ij}(a, b) - J_{ij}(a, \cdot) - J_{ij}(\cdot, b) + J_{ij}(\cdot, \cdot)$, computes Frobenius norm over the $20 \times 20$ amino-acid sub-block $F_{ij} = \|\tilde{J}_{ij}[:20, :20]\|_F$, zeroes diagonal, applies `apply_apc`, symmetrizes, and returns `(score_matrix_L_x_L, meff)`.
- `score_contact_recovery(score_matrix: np.ndarray, *, contact_map: np.ndarray | None = None, valid_mask: np.ndarray | None = None, ref_matrix: np.ndarray | None = None, min_seq_sep: int = 24) -> dict[str, float]`
  - Restricts to upper-triangular pairs $(i, j)$ with $j - i \ge \text{min\_seq\_sep}$ where both `valid_mask[i]` and `valid_mask[j]` are True (all True if `valid_mask is None`).
  - When `contact_map` is provided: computes `p_at_L`, `p_at_L_2`, `p_at_L_5` using $k = \min(\max(1, L_{\text{valid}} // d), n_{\text{pairs}})$ (exact convention of `src/oplm/eval/tasks/structure.py`).
  - When `ref_matrix` is provided: computes `coupling_spearman` (via `oplm.eval.metrics.ranking.spearman_corr`) and `top_L_overlap` ($|M \cap P| / k$ at $d=1$) over finite upper-triangular pairs.
- `load_contact_truth(path: Path, *, expected_seq: str | None = None, contact_threshold: float = 8.0, use_cbeta: bool = True) -> tuple[np.ndarray, np.ndarray]`
  - Supports PDB/mmCIF via `oplm.data.structure.loader.load_structures` + `compute_contact_map` + `contact_positions_valid`, AND `.npy`/`.npz` contact maps (accepting keys `"contact_map"`, `"contacts"`, `"dist_map"` with `< threshold`, or single 2D array).
  - If `expected_seq` is given and differs in length from the loaded PDB structure, raises a clear `ValueError` (caught/recorded as `contact_truth_mismatch` by batch drivers so mismatched files are skipped cleanly and counted).
- `evaluate_msa_coevolution(sim_msa: Sequence[str], *, real_msa: Sequence[str] | None = None, contact_map: np.ndarray | None = None, valid_mask: np.ndarray | None = None, min_seq_sep: int = 24, dca_max_len: int = 512, theta: float = 0.8, device: torch.device | None = None) -> dict[str, Any]`
  - Runs MI+APC (always) and mfDCA+APC (when $L \le \text{dca\_max\_len}$; otherwise sets `dca_skipped_long=True`) on `sim_msa` and (when given) `real_msa`.
  - Returns `neff_sim`, `neff_real`, `mi_vs_real_spearman`, `dca_vs_real_spearman`, `mi_p_at_L{,_2,_5}`, `dca_p_at_L{,_2,_5}`, `real_dca_p_at_L{,_2,_5}`, and `dca_contact_recovery_ratio` (`sim / real` when `real_dca_p_at_L > 0`).
- **Integration in `tools/evo_eval/trees.py`:**
  - Add optional keyword args to `evaluate_peint_trees(..., compute_coevolution: bool = False, structures_dir: Path | None = None, dca_max_len: int = 512, min_seq_sep: int = 24, device: torch.device | None = None)`.
  - Default `compute_coevolution=False` keeps all existing behavior identical. When `True`, attaches `"coevolution"` dict per family and aggregates mean coevolution metrics into `overall`, `novel_pfam_ood`, and `long_proteins`.
  - CLI `python -m tools.evo_eval.coevolution` scores already-simulated FASTA/A3M dirs directly against real MSAs and optional PDB/contact directories.

### 4.2 Phylogenetic Dynamics & Tree Recovery (`tools/evo_eval/phylogeny.py`)

**Sub-benchmark A — Pinion-Style Ancestral Branch Next-Substitution Ranking:**
- `@dataclass(frozen=True) class BranchTransition`: `branch_id: str`, `parent_seq: str`, `child_seq: str`, `branch_length: float`, `family_id: str = ""`.
- `load_branch_transitions(path: Path, *, max_branches: int | None = None) -> list[BranchTransition]`: reads either:
  1. JSON/JSONL/Parquet manifest (`parent_seq`, `child_seq`, `branch_length`, optional `branch_id`/`family_id`), OR
  2. PEINT `zenodo_meta` text format (confirmed on staged `peint__local_data__unaligned__test_transitions_dir__output_transitions_dir__<family_id>.txt`: single `.txt` file or directory of `.txt` files with optional first header line `<int> transitions` followed by 3 whitespace-separated tokens `<parent_seq> <child_seq> <branch_length>`, extracting `family_id` after the last `__` in the stem).
  - Gap characters (`-`/`.`), if present in aligned inputs, are stripped before substitution comparison only when aligned columns aren't preserved; unequal-length (indel) or identical transitions are explicitly counted in `n_skipped_indel_or_identical`.
- `evaluate_branch_substitutions(model, tokenizer, transitions, *, scoring: str = "ctmc", batch_size: int = 32, device: torch.device | None = None) -> dict[str, Any]`
  - Filters transitions to equal-length parent/child pairs with $\ge 1$ substitution (recording `n_skipped_indel_or_identical` and `n_skipped_too_long` explicitly in the output).
  - For `scoring="ctmc"`: runs a single batched Mode 1b forward on `parent_seq` at `evo_time = max(branch_length, model.config.evo_t_min)`, giving $\lambda_{\text{sub}}(i)$ and $\log q_{\text{sub}}(a \mid i)$ and joint log-rate $\log r(i, a) = \log \lambda_{\text{sub}}(i) + \log q_{\text{sub}}(a \mid i)$ across all $19 L$ non-self substitutions.
  - For `scoring="wt_marginals"`: runs `evo_time=None` (base MLM mode) and scores each $(i, a)$ by $\log P(a \mid x) - \log P(x_i \mid x)$ and site mutability by $1 - P(x_i \mid x)$ (or site entropy), enabling apples-to-apples comparison against the un-annealed base pLM!
  - Reports macro-averaged across scorable branches:
    - `site_mutation_auroc` (AUROC of site rate predicting mutated vs. conserved positions)
    - `next_sub_auroc` (AUROC across all $19 L$ candidate substitutions)
    - `next_sub_mrr` (mean reciprocal rank of each observed substitution among all non-other-observed candidates in the $19 L$ space)
    - `top_10_recall`, `top_50_recall`
    - `aa_given_site_top1_acc`, `aa_given_site_nll`
    - `expected_vs_observed_rate_ratio` (`ctmc` only: $(\Delta t \sum_i \lambda_{\text{sub}}(i)) / N_{\text{obs\_subs}}$)

**Sub-benchmark B — PHYLA-Style Distance Correlation & Tree Topology Recovery:**
- `patristic_distance_matrix(tree: TreeNode, leaf_names: Sequence[str]) -> np.ndarray`: exact $O(M^2)$ pairwise shortest-path distances along the parsed `TreeNode`.
- `neighbor_joining(dist_matrix: np.ndarray, leaf_names: Sequence[str]) -> TreeNode`: clean-room Saitou–Nei Neighbor-Joining ($O(M^3)$ pure NumPy, clamping negative branch lengths to `0.0`), returning a `TreeNode`.
- `tree_bipartitions(tree: TreeNode) -> set[frozenset[str]]`: canonical unrooted non-trivial splits (excluding trivial 1-leaf and $M$-leaf splits, canonicalized to the smaller side or lexicographically on tie).
- `normalized_rf_distance(tree_a: TreeNode, tree_b: TreeNode) -> float`: symmetric difference $|S_A \triangle S_B| / (|S_A| + |S_B|) \in [0, 1]$ (`0.0` if both trees have no non-trivial splits, i.e. $M \le 3$; raises `ValueError` if leaf sets differ).
- `load_tree_recovery_families(path: Path, *, max_families: int | None = None) -> list[dict[str, Any]]`: reads either:
  1. JSON/JSONL manifest (`{"families": [{"family_id", "newick", "leaf_sequences": {leaf_name: seq}}]}`), OR
  2. Directory of sibling `<family_id>.{nwk,treefile}` + `<family_id>.{fasta,fa,a3m,a3m.gz}` files (matching `evo_bridge.py`'s `trees_dir` / PHYLA layout), mapping FASTA headers to Newick leaf labels by exact header, first whitespace token, or `Path(token).stem` (stripping `.a3m` lowercase insertions when reading aligned columns).
- `evaluate_tree_recovery(model, tokenizer, families, *, methods: Sequence[str] = ("ctmc_divergence", "embedding_evo_cosine", "embedding_mlm_cosine", "hamming_jc"), t_probe: float = 0.3, batch_size: int = 32, device: torch.device | None = None) -> dict[str, Any]`
  - Each family provides `family_id`, `newick`, and `leaf_sequences: dict[str, str]` (optionally aligned; if unequal lengths, `ctmc_divergence` aligns pairs via `extract_variant_edits` or projects onto aligned columns when equal-length).
  - **$O(M)$ forward passes per family:**
    - `ctmc_divergence`: caches `_forward_rate_arrays` once per leaf at `t_probe`, then scores every pair $(u, v)$ by symmetric length-normalized CTMC edit cost $-\frac{1}{2 L}(\log \lambda(u \to v) + \log \lambda(v \to u))$ (with non-negative clamping and zero diagonal).
    - `embedding_evo_cosine` / `embedding_mlm_cosine`: mean-pooled final-layer residue hidden states (`output_hidden_states=True`, excluding BOS/EOS/PAD) at `evo_time=t_probe` vs. `evo_time=None`, cosine distance $1 - \cos(h_u, h_v)$.
    - `hamming_jc`: Poisson/Jukes–Cantor distance $-\ln(\max(\text{seq\_id}, 0.05))$ as a zero-model baseline.
  - Per method, macro-averaged across families:
    - `patristic_spearman`, `patristic_pearson` (upper-triangular pairwise distance correlation with true tree patristic distances)
    - `normalized_rf` (lower is better; `0.0` = exact topology) and `split_recovery` ($1 - \text{normalized\_rf}$)
- **CLI:** `python -m tools.evo_eval.phylogeny {branches,trees}` + optional stages wired into `tools/evo_eval/cluster_eval.py`.

---

## 5. Detailed Design — PR 2: Controlled Manifold & External VEP Suite

### 5.1 MuseDrift-Style Identity-Controlled Manifold Sweep (`tools/evo_eval/manifold.py`)

**Goal:** Measure sequence quality, controllability, diversity, and functional/structural retention across the full evolutionary divergence spectrum (**95%, 90%, 80%, 70%, 60%, 50%, 40%, 30%** target identity).

**Public API:**
- `DEFAULT_TARGET_IDENTITIES = (0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30)`
- `@dataclass(frozen=True) class ManifoldTarget`: `target_id: str`, `sequence: str`, `locked_positions: tuple[int, ...] = ()`, `pfam_id: str | None = None`, `ec_number: str | None = None`, `pdb_path: str | None = None`, `category: str = "general"`.
- `run_identity_manifold_sweep(model, tokenizer, targets, *, target_identities=DEFAULT_TARGET_IDENTITIES, modes=("mode1a_sub_only", "mode1a_sub_and_indel", "mode1b_calibrated"), samples_per_target=16, out_dir=None, temperature=1.0, seed=42, device=None) -> dict[str, Any]`
  - Maps each `target_id` $\in (0, 1)$ to target divergence $d = 1 - \text{target\_id}$ and calibrated Poisson/Jukes–Cantor time $t(d) = -\ln(\max(\text{target\_id}, 0.05))$:
    - `mode1a_sub_only`: `EvolveConfig(target_t=t(d), sub_budget=d, indel_budget=0.0)` — **enforces `locked_positions`** whenever non-empty.
    - `mode1a_sub_and_indel`: `EvolveConfig(target_t=t(d), sub_budget=d, indel_budget=None)` — **enforces `locked_positions`** whenever non-empty.
    - `mode1b_calibrated`: `EvolveConfig(target_t=t(d))` — unconstrained autonomous baseline (`locks_enforced=False`).
  - Intrinsic metrics per `(mode, target_identity)` cell and macro-averaged across cells:
    - `mean_achieved_identity`, `std_achieved_identity`, `identity_mae` (exact alignment identity against WT via `extract_variant_edits`!)
    - `mean_blosum62` (mean BLOSUM62 score over substituted positions)
    - `aa_composition_jsd` (base-2 JSD between generated vs. WT 20-AA frequencies)
    - `length_ratio_mean`, `length_ratio_std`
    - `intra_library_diversity` (mean pairwise fractional difference among the `samples_per_target` variants per WT)
    - `lock_violation_rate` (`0.0` invariant for all locked `mode1a_*` cells; `None` for unlocked `mode1b_calibrated`)
  - Exports `fastas/wildtypes.fasta` (one `>target_id` WT record per target), per-`(mode, identity)` FASTA files (`>target_id|mode=...|target_id_pct=...|sample=...`), and `manifold_manifest.json` (recording exact `expected_counts` per `(mode, target_id_pct)` plus per-target `pfam_id`/`ec_number`) so downstream oracle parsers always divide by true total generated counts.
- **External oracle output parsers (pure Python, strictly unit-tested):**
  - `parse_hmmer_tblout(tblout_path: Path, *, expected_counts: Mapping[tuple[str, int], int] | None = None, target_pfams: Mapping[str, str] | None = None, wt_scores: Mapping[str, float] | None = None, evalue_threshold: float = 1e-5) -> dict[str, Any]`:
    - Auto-extracts WT bitscores from plain `>target_id` rows in `tblout_path` when `wt_scores` is omitted.
    - When `target_pfams` specifies a target's expected Pfam accession/name, filters hits to matching Pfam (ignoring `.version` suffixes on `PFxxxxx.xx`); otherwise takes the highest-bitscore hit with `E <= evalue_threshold` per query.
    - Divides `hmmer_hit_rate` by `expected_counts[(mode, pct)]` (recording `denominator_source: "manifest" | "observed_hits"`), and reports both `hmmer_bitscore_ratio_all` (missing hits = `0.0`) and `hmmer_bitscore_ratio_hits` (hitting variants only).
  - `parse_clean_ec_predictions(csv_path: Path, *, target_ecs: Mapping[str, str], expected_counts: Mapping[tuple[str, int], int] | None = None) -> dict[str, Any]`:
    - Accepts both upstream CLEAN headerless variable-width CSV (`seq_id,EC:1.2.3.4/dist,...`) and headered tabular CSV (`seq_id`/`query_id`, `ec_number`/`predicted_ec`).
    - Computes `clean_ec4_top1_retention`, `clean_ec3_top1_retention`, and `clean_ec4_any_retention` over `expected_counts` (unpredicted sequences count as non-matches).
  - `parse_fold_stability_metrics(json_or_csv_path: Path, *, expected_counts: Mapping[tuple[str, int], int] | None = None, plddt_threshold: float = 70.0, tm_threshold: float = 0.7) -> dict[str, Any]`:
    - Accepts per-sequence JSON (`{"sequences": [{"id": ..., "plddt": ..., ...}]}` or `{seq_id: {...}}`) or CSV (`seq_id`/`id`/`name`, `plddt`, optional `tm_score`, `rmsd`, `ddg`/`foldx_ddg`), grouping by structured manifold header into per-`(mode, target_identity)` `mean_plddt`, `mean_tm_score`, `mean_ddg`, and `foldability_rate`.
- **CLI:** `python -m tools.evo_eval.manifold {sweep,parse-oracles}` + optional stages in `cluster_eval.py`.

### 5.2 External VEP, Epistasis & Indel Benchmarks (`tools/evo_eval/vep_benchmarks.py`)

**Goal:** Unified offline benchmark runner for **Topolska Indelome**, **Human Domainome 1.0**, and **Tsuboyama Mega-scale** (plus any custom DMS/indel/epistasis CSV/TSV/Parquet directory), supporting dual-mode scoring (`ctmc`, `wt_marginals`, `masked_marginals`) and CTMC indel length-entropy calibration ablations.

**Normalized Data Model:**
- `@dataclass(frozen=True) class BenchmarkVariant`: `mutant_id: str`, `mutated_sequence: str`, `score: float`, `variant_type: str` (`"sub_single"`, `"sub_multi"`, `"del"`, `"ins"`, `"delins"`), `mutation_code: str | None = None` (e.g. `"A42T"` or `"A42T:G50S"` for substitution epistasis & MLM marginals), `bin_label: float | None = None`, `category: str = ""`.
- `@dataclass(frozen=True) class BenchmarkAssay`: `assay_id: str`, `benchmark: str`, `wildtype: str`, `variants: tuple[BenchmarkVariant, ...]`, `wt_score: float = 0.0`.
- **Universal score-sign invariant:** `BenchmarkVariant.score` is **always higher = more fit / more stable** (positively aligned with CTMC and MLM LLR). Every loader records `score_column` and `negated: bool` in the summary metadata and supports an explicit `invert_scores: bool = False` override for non-standard community redistributions.
- **Three dataset-specific loaders** (handling both raw published CSV/TSV layouts and per-assay directories):
  1. `load_indelome_assays(path: Path, *, max_assays: int | None = None, invert_scores: bool = False) -> list[BenchmarkAssay]` (Topolska Indelome *Nature Comm.* 2025: accepts `domain_id`/`assay_id`/`protein`, `wt_seq`/`wildtype`, `mut_seq`/`aa_seq`/`mutated_sequence`, score precedence `fitness` > `DMS_score` > `score` > `ddg_score` [all higher-is-better], optional `indel_type`/`mut_type`).
  2. `load_domainome_assays(path: Path, *, max_assays: int | None = None, invert_scores: bool = False) -> list[BenchmarkAssay]` (Human Domainome 1.0 *Nature* 2025: accepts `dom_ID`/`domain_id`, `wt_seq`/`wildtype`, `aa_seq`/`mutated_sequence` and/or `mut_code`/`mutant`, score precedence `scaled_fitness` > `fitness` > `DMS_score` > `ddG` — automatically negating `ddG` / `ddG_folding` since published Domainome `ddG` is destabilizing-positive, optional `core_surface`/`category`).
  3. `load_tsuboyama_megascale_assays(path: Path, *, max_assays: int | None = None, invert_scores: bool = False) -> list[BenchmarkAssay]` (Tsuboyama Mega-scale `Dataset2_Dataset3`: accepts `WT_name`, `aa_seq`, optional `wt_seq` [inferred from `mut_type == "wt"` row when absent], `mut_type` — parsing `"wt"` row as `wt_score`, `"ins..."` / `"del..."` as indels, single subs, and `":"`-separated double mutants — and score precedence `ddG_ML` > `deltaG_ML`, both higher-is-more-stable in official Tsuboyama `Dataset2_Dataset3`, skipping `"-"` / non-finite placeholders and averaging replicate protease rows sharing identical `(mut_type, aa_seq)`).
- **Scoring & Indel Calibration Modes (`score_benchmark_assay`)**:
  - `ctmc`: bidirectional CTMC LLR via `oplm.evo.vep.score_variants_ctmc(wt, muts, model, tok, device, t_vep=t_vep, batch_size=batch_size)`.
  - `ctmc_len_norm`: exact cardinality-corrected CTMC LLR `llr + (len(mut) - len(wt)) * math.log(20.0)` (removes the `±k·ln(20)` sequence-space offset between lengths $L$ and $L + \Delta L$, enabling direct evaluation of mixed deletion+insertion assays without modifying `src/oplm/evo/vep.py`).
  - `wt_marginals` / `masked_marginals`: via `oplm.eval.tasks.variant_scoring.compute_variant_llrs` on substitution variants (`sub_single` / `sub_multi`), automatically skipping indel rows with clear accounting (`n_unscorable_indels`).
- **Metrics (`evaluate_vep_benchmark`)**:
  - Macro-averaged across scorable assays: `spearman`, `pearson`, `top_k_precision`, and `auroc` (when binary labels exist).
  - Automatic stratified breakdowns whenever the slice is non-empty:
    - `by_variant_type`: `sub_single`, `sub_multi`, `del`, `ins`, `delins`, plus `all_indels` (`del` + `ins` + `delins`)!
    - `by_category`: e.g., `core` vs `surface` on Domainome 1.0.
    - **`epistasis`** (computed automatically on any assay containing double mutants `"A:B"` whose matching single mutants `"A"` and `"B"` are also present in the same assay):
      - $E_{\text{obs}}(A, B) = y(A, B) - (y(A) + y(B) - y_{\text{wt}})$
      - $E_{\text{pred}}(A, B) = s(A, B) - (s(A) + s(B))$
      - Reports `n_epistasis_pairs`, `epistasis_spearman`, `epistasis_pearson`, and `epistasis_sign_auroc` (positive $E_{\text{obs}} > 0$ vs negative $E_{\text{obs}} < 0$).
- **CLI:** `python -m tools.evo_eval.vep_benchmarks --checkpoint ... --benchmark {indelome,domainome,tsuboyama} --data-path ... --scorers ctmc,ctmc_len_norm,wt_marginals --out-dir ...` + wired into `cluster_eval.py`.

## 6. `cluster_eval.py` Wiring & Documentation

- `build_tier2_eval_cmds(...)` keeps its exact existing signature and 6 default stages unchanged, adding optional keyword parameters:
  - **PR 1:** `compute_coevolution: bool = False`, `structures_dir: Path | None = None` (appends `--compute-coevolution` / `--structures-dir` onto `simulate_trees`, keeping `python -m tools.evo_eval.coevolution` available standalone), `phylogeny_branches_path: Path | None = None` (`phylogeny_branches` stage), `phylogeny_trees_path: Path | None = None` (`phylogeny_trees` stage).
  - **PR 2:** `manifold_targets_json: Path | None = None` (`manifold_sweep` stage; also feeds `manifold/fastas` into `fold_esmfold` / `fold_boltz2`), `vep_benchmarks: Mapping[str, Path] | None = None` (`vep_<name>` stages), `hmmer_db: Path | None = None` + `hmmer_image: str | None = None` (`hmmer_search` stage running standard `hmmsearch --tblout`), `clean_cmd_template: str | None = None` + `clean_image: str | None = None` (optional `clean_predict` stage without hardcoding an unverified container tag; FoldX stays parser-only), and `manifold_parse_oracles` stage before `aggregate_summary` whenever manifold + any oracle output is enabled.
- `execution_order` in `cluster_eval.py plan` places all GPU inference stages (`simulate_trees`, `engineering_pareto`, `phylogeny_*`, `manifold_sweep`, `vep_*`) in Tier 1, folding/HMMER/CLEAN in Tier 2, `score_esmif` + `manifold_parse_oracles` in Tier 3, and `aggregate_summary` last.
- `aggregate_tier2_results(...)` remains backwards-compatible and automatically merges optional `phylogeny`, `manifold`, `manifold_oracles`, and `vep_benchmarks` JSON artifacts into `tier2_summary.json` when present (alongside `trees` which includes `coevolution` when enabled).
- `docs/evo.md` (*Commands* and *What to check*) updated in each PR; `tests/test_docs.py` verified clean.

## 7. Builder Calls & Verification Plan

- **Verification per PR:**
  - Dedicated unit test modules (`tests/evo_eval/test_coevolution.py`, `tests/evo_eval/test_phylogeny.py` in PR 1; `tests/evo_eval/test_manifold.py`, `tests/evo_eval/test_vep_benchmarks.py` in PR 2) testing:
    - Exact analytical invariants (MI+APC recovers injected covarying column pairs; mfDCA+APC separates direct $i-j$ from transitive $i-k-j$ couplings; NJ recovers exact tree with `normalized_rf == 0.0` from additive patristic distances; `ctmc_len_norm` zeroes out constant-rate del-vs-ins offset; additive `wt_marginals` gives zero epistasis while non-additive `ctmc` produces non-zero epistasis; zero lock violations across all 30%–95% identity bins; HMMER/CLEAN/FoldX parser accuracy on realistic outputs).
    - End-to-end CLI smoke tests (`main([...])`) on synthetic fixtures and `cluster_eval.py` plan/aggregate wiring.
  - Full checks: `.venv/bin/python -m pytest tests/evo_eval/ tests/test_docs.py -m "not slow" -q`, `ruff check src/ tools/evo_eval/ tests/evo_eval/`, `ruff format --check`, and `ty check --python .venv src/`.
