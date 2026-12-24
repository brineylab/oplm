# OPLM.evo Tier-2 Evolutionary Benchmark Wave Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the offline Tier-2 evolutionary evaluation wave under `tools/evo_eval/` across two clean PRs: PR 1 (Simulated-MSA Coevolution/DCA + Phylogenetic Dynamics & Tree Recovery) and PR 2 (MuseDrift 30%–95% Identity-Controlled Manifold + External VEP/Epistasis/Indel Benchmarks).

**Architecture:** Modular offline evaluation modules in `tools/evo_eval/` reusing existing `oplm` primitives (`contact.py`, `structure/loader.py`, `ranking.py`, `classification.py`, `evo/sampler.py`, `evo/vep.py`, `variant_scoring.py`) with zero coupling to the training loop, zero mandatory external binaries, and backwards-compatible extensions to `tools/evo_eval/{trees,cluster_eval}.py` and `docs/evo.md`.

**Tech Stack:** Python 3.11+, NumPy, PyTorch, PyArrow, existing `oplm` package, `pytest`, `ruff`, `ty`.

**Spec:** [docs/superpowers/specs/2026-12-24-evo-tier2-benchmarks-design.md](../specs/2026-12-24-evo-tier2-benchmarks-design.md)

## Global Constraints

- `from __future__ import annotations` in every file; `pathlib.Path` only (never `os.path`); type hints on all function signatures; Google-style docstrings on public APIs; 100-char line length (`ruff check`, `ruff format --check`, `ty check src/` clean).
- Zero mandatory external binaries or new dependencies (`scipy`, `scikit-learn`, `hmmer`, `CLEAN`, `FoldX` must NOT be required in Python); pure NumPy/PyTorch cores only.
- Never commit internal cluster/S3/`s5cmd` download plumbing into `oplm`.
- Preserve 100% backwards compatibility with existing `tools/evo_eval/{trees,engineering,cluster_eval}.py` signatures and every existing test in `tests/evo_eval/test_tier2_eval.py`.
- All tree-recovery methods MUST use $O(M)$ forward passes per family (one per leaf), never $O(M^2)$.
- `compute_mfdca_apc` MUST enforce `dca_max_len` (default `512`), cleanly setting `dca_skipped_long=True` while still computing MI+APC for longer sequences.
- Every external VEP loader MUST normalize `BenchmarkVariant.score` so higher = more fit/more stable, recording `score_column` and `negated` in metadata and supporting `invert_scores: bool = False`.
- `docs/evo.md` updated in each PR; `tests/test_docs.py` clean.

## Review Focus

1. **Degenerate MSAs & singular covariance in mfDCA:** 1-sequence/identical MSAs, all-gap columns, and $L > \text{dca\_max\_len}$ must produce finite outputs (never NaN/Inf) and set `dca_skipped_long=True` when skipped. (Pinned in Task 1)
2. **PDB/MSA length mismatch & NaN backbone atoms:** `load_contact_truth` + `score_contact_recovery` must drop NaN-coordinate residues via `contact_positions_valid` (never treating missing atoms as non-contacts) and explicitly raise/count length mismatches. (Pinned in Task 1)
3. **Branch transitions with indels, identical sequences, non-canonical AAs, or tiny/zero `branch_length`:** `evaluate_branch_substitutions` must clamp `evo_time = max(branch_length, evo_t_min)`, skip invalid/indel/identical branches with explicit counters, and never emit NaN metrics. (Pinned in Task 2)
4. **HMMER / CLEAN dropped variants & `.version` Pfam suffixes:** `parse_hmmer_tblout` and `parse_clean_ec_predictions` must divide hit/retention rates by `expected_counts` from `manifold_manifest.json` (not observed hits alone), strip `.version` on `PFxxxxx.xx`, and emit both `hmmer_bitscore_ratio_all` (0 for misses) and `hmmer_bitscore_ratio_hits`. (Pinned in Task 4)
5. **Tsuboyama/Domainome raw CSV quirks (`"-"`, replicates, missing `wt_seq`, inverted `ddG`, epistasis sign):** loaders must extract WT sequence/`wt_score` from `mut_type == "wt"`, skip `"-"`/NaN scores, average identical `(mut_type, aa_seq)` replicates, auto-negate Domainome `ddG`, and compute exact `E_obs = y(A,B) - (y(A) + y(B) - y_wt)` and `E_pred = s(A,B) - (s(A) + s(B))`. (Pinned in Task 5)

---

## PR 1: Evolutionary Physics (`feat/evo-tier2-physics`)

### Task 1: Simulated-MSA Coevolution & Contact Recovery

**Files:**
- Create: `tools/evo_eval/coevolution.py`
- Modify: `tools/evo_eval/trees.py` (opt-in `compute_coevolution` hook on `evaluate_peint_trees` and CLI)
- Test: `tests/evo_eval/test_coevolution.py`

**Interfaces:**
- Consumes: `oplm.eval.metrics.contact.{apply_apc,compute_contact_map,contact_positions_valid}`, `oplm.data.structure.loader.load_structures`, `oplm.eval.metrics.ranking.spearman_corr`, `oplm.model.evo_modules.EVO_AA_ORDER`, `tools.evo_eval.trees.{_align_leaves_to_root,_project_real_msa_to_root}`.
- Produces:
  - `compute_sequence_weights(msa_int: np.ndarray, *, theta: float = 0.8) -> tuple[np.ndarray, float]`
  - `compute_mi_apc(msa: Sequence[str], *, theta: float = 0.8, pseudocount: float = 1.0, max_seqs: int = 2048) -> tuple[np.ndarray, float]`
  - `compute_mfdca_apc(msa: Sequence[str], *, theta: float = 0.8, pseudocount_ratio: float = 0.5, max_seqs: int = 2048, ridge: float = 1e-4, device: torch.device | None = None) -> tuple[np.ndarray, float]`
  - `score_contact_recovery(score_matrix: np.ndarray, *, contact_map: np.ndarray | None = None, valid_mask: np.ndarray | None = None, ref_matrix: np.ndarray | None = None, min_seq_sep: int = 24) -> dict[str, float]`
  - `load_contact_truth(path: Path, *, expected_seq: str | None = None, contact_threshold: float = 8.0, use_cbeta: bool = True) -> tuple[np.ndarray, np.ndarray]`
  - `evaluate_msa_coevolution(sim_msa: Sequence[str], *, real_msa: Sequence[str] | None = None, contact_map: np.ndarray | None = None, valid_mask: np.ndarray | None = None, min_seq_sep: int = 24, dca_max_len: int = 512, theta: float = 0.8, device: torch.device | None = None) -> dict[str, Any]`
  - `main(argv: Sequence[str] | None = None) -> int` in `tools/evo_eval/coevolution.py`
  - Extended `evaluate_peint_trees(..., compute_coevolution: bool = False, structures_dir: Path | None = None, dca_max_len: int = 512, min_seq_sep: int = 24, device: torch.device | None = None)` in `tools/evo_eval/trees.py`

- [ ] **Step 1: Write failing unit tests in `tests/evo_eval/test_coevolution.py`**

Tests to include:
- `test_sequence_weights_reweights_duplicate_clusters`: 10 identical sequences + 1 distinct sequence gives `meff == pytest.approx(2.0)` at `theta=0.8`.
- `test_mi_apc_and_mfdca_recover_direct_couplings_and_suppress_transitive`: build a synthetic `L=30`, `N=600` MSA with direct coupled pairs `(2, 27)` and `(5, 29)` plus transitive chain `10 - 20 - 28` (where `10` couples to `20`, `20` couples to `28`, but `10` and `28` have no direct coupling); assert both MI+APC and mfDCA+APC rank direct contacts in top-`L/5` (`p_at_L_5 == 1.0` with `min_seq_sep=6`), and mfDCA ranks direct `(10, 20)` / `(20, 28)` strictly higher than transitive `(10, 28)`.
- `test_degenerate_msas_and_dca_max_len_guard`: single-sequence MSA, all-gap column MSA, and `L=20` with `dca_max_len=12` all return finite scores with `dca_skipped_long is True` on the capped case.
- `test_load_contact_truth_and_nan_masking`: `.npy`/`.npz` contact maps (`contact_map` and `dist_map` keys), NaN-masked residue exclusion (asserting a high-scoring pair on an invalid residue is dropped, not scored as a false positive), and explicit `ValueError` on `expected_seq` length mismatch.
- `test_trees_opt_in_coevolution_and_cli`: `evaluate_peint_trees(..., compute_coevolution=True, structures_dir=...)` populates per-family and slice-mean coevolution fields while `compute_coevolution=False` keeps output unchanged; `coevolution.main([...])` writes finite `coevolution_summary.json`.

- [ ] **Step 2: Run failing tests to verify failure**

Run: `TRITON_CACHE_DIR=/tmp/triton_cache HOME=/tmp .venv/bin/python -m pytest tests/evo_eval/test_coevolution.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'tools.evo_eval.coevolution'`).

- [ ] **Step 3: Implement `tools/evo_eval/coevolution.py` and extend `tools/evo_eval/trees.py`**

Implement:
- Vectorized 21-state integer encoding (`EVO_AA_ORDER` -> `0..19`, gap/other -> `20`), deterministic subsampling to `max_seqs` retaining row 0, and 80%-identity weighting.
- `compute_mi_apc`: weighted empirical frequencies with Laplace `pseudocount`, exact MI, zero diagonal, `apply_apc`, symmetrize.
- `compute_mfdca_apc`: pseudocount-mixed frequencies $\tilde{f}_i, \tilde{f}_{ij}$ (`pseudocount_ratio=0.5`), $(20L \times 20L)$ connected covariance $C + \text{ridge} \cdot I$, `torch.linalg.inv` (`float64` on CPU for $L \le 256$, `float32` on CUDA or $L > 256$), zero-sum (Ising) gauge over $21 \times 21$ (gap row/col = 0), Frobenius norm over `[:20, :20]`, zero diagonal, `apply_apc`, symmetrize.
- `load_contact_truth`, `score_contact_recovery` ($k = \min(\max(1, L_{\text{valid}} // d), n_{\text{pairs}})$ matching `structure.py`), `evaluate_msa_coevolution`, and standalone CLI `main()`.
- Wire opt-in `compute_coevolution`, `structures_dir`, `dca_max_len`, `min_seq_sep` into `tools/evo_eval/trees.py` (`evaluate_peint_trees`, `_summarize_family_slice`, and CLI flags `--compute-coevolution`, `--structures-dir`, `--dca-max-len`, `--min-seq-sep`).

- [ ] **Step 4: Run tests, lint, format, and type checks**

Run: `TRITON_CACHE_DIR=/tmp/triton_cache HOME=/tmp .venv/bin/python -m pytest tests/evo_eval/test_coevolution.py tests/evo_eval/test_tier2_eval.py -v && .venv/bin/ruff check tools/evo_eval/ tests/evo_eval/ && .venv/bin/ruff format --check tools/evo_eval/ tests/evo_eval/`
Expected: PASS, 0 lint/format errors.

- [ ] **Step 5: Commit Task 1**

```bash
git add tools/evo_eval/coevolution.py tools/evo_eval/trees.py tests/evo_eval/test_coevolution.py
git commit -m "feat(evo-eval): add simulated-MSA MI/mfDCA coevolution and contact recovery"
```

---

### Task 2: Phylogenetic Dynamics & Tree Recovery (`tools/evo_eval/phylogeny.py`)

**Files:**
- Create: `tools/evo_eval/phylogeny.py`
- Test: `tests/evo_eval/test_phylogeny.py`

**Interfaces:**
- Consumes: `tools.evo_eval.trees.{TreeNode,parse_newick}`, `oplm.evo.vep.{_forward_rate_arrays,_extract_aligned_edits,_require_aa_index}`, `oplm.eval.metrics.classification.roc_auc_score`, `oplm.eval.metrics.ranking.spearman_corr`, `oplm.data.sequence.collate.tokenize_and_pad`, `oplm.model.evo_modules.{EVO_AA_ORDER,EVO_AA_TO_INDEX,EVO_AA_TOKEN_IDS}`.
- Produces:
  - `BranchTransition` dataclass (`branch_id`, `parent_seq`, `child_seq`, `branch_length`, `family_id`)
  - `load_branch_transitions(path: Path, *, max_branches: int | None = None) -> list[BranchTransition]`
  - `evaluate_branch_substitutions(model, tokenizer, transitions, *, scoring: str = "ctmc", batch_size: int = 32, device: torch.device | None = None) -> dict[str, Any]`
  - `patristic_distance_matrix(tree: TreeNode, leaf_names: Sequence[str]) -> np.ndarray`
  - `neighbor_joining(dist_matrix: np.ndarray, leaf_names: Sequence[str]) -> TreeNode`
  - `tree_bipartitions(tree: TreeNode) -> set[frozenset[str]]`
  - `normalized_rf_distance(tree_a: TreeNode, tree_b: TreeNode) -> float`
  - `load_tree_recovery_families(path: Path, *, max_families: int | None = None) -> list[dict[str, Any]]`
  - `evaluate_tree_recovery(model, tokenizer, families, *, methods: Sequence[str] = ("ctmc_divergence", "embedding_evo_cosine", "embedding_mlm_cosine", "hamming_jc"), t_probe: float = 0.3, batch_size: int = 32, device: torch.device | None = None) -> dict[str, Any]`
  - `main(argv: Sequence[str] | None = None) -> int` (`branches` and `trees` subcommands)

- [ ] **Step 1: Write failing unit tests in `tests/evo_eval/test_phylogeny.py`**

Tests to include:
- `test_load_branch_transitions_peint_txt_and_jsonl_parquet`: parses exact PEINT `zenodo_meta` `<N> transitions` + `<parent> <child> <t>` text files (extracting `family_id` after `__`), JSONL, and Parquet manifests.
- `test_evaluate_branch_substitutions_oracle_and_edge_cases`: stub model placing highest `sub_rate` and `sub_log_probs` on true branch mutation achieves `site_mutation_auroc == 1.0`, `next_sub_auroc == 1.0`, `next_sub_mrr == 1.0`, `aa_given_site_top1_acc == 1.0`; verifies `wt_marginals` scoring on a tiny `OplmForMaskedLM(evo_enabled=True)`; verifies indel, identical, non-canonical (`X`), oversized, and `branch_length=0.0` transitions are handled cleanly with exact skip counters and clamped `t_min`.
- `test_patristic_neighbor_joining_and_normalized_rf_exactness`: exact additive 6-leaf Newick tree -> `patristic_distance_matrix` -> `neighbor_joining` recovers exact topology (`normalized_rf_distance == 0.0`); swapping two leaves gives strictly positive nRF in `(0, 1]`; mismatched leaf sets raise `ValueError`; 3-leaf tree gives `normalized_rf_distance == 0.0`.
- `test_load_tree_recovery_families_dir_and_json_and_om_forwards`: loads both JSON manifest and `<fam>.nwk` + `<fam>.a3m` directory (stripping lowercase inserts); verifies `evaluate_tree_recovery` runs all 4 methods (`ctmc_divergence`, `embedding_evo_cosine`, `embedding_mlm_cosine`, `hamming_jc`) with finite metrics and strictly $O(M)$ model forward calls (verified by monkeypatching `model.forward` counter on a 5-leaf tree -> `<= 5` batched forward batches per mode, never `10 = C(5,2)`).
- `test_phylogeny_cli_branches_and_trees`: end-to-end CLI `main(["branches", ...])` and `main(["trees", ...])` writing JSON summaries.

- [ ] **Step 2: Run failing tests to verify failure**

Run: `TRITON_CACHE_DIR=/tmp/triton_cache HOME=/tmp .venv/bin/python -m pytest tests/evo_eval/test_phylogeny.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'tools.evo_eval.phylogeny'`).

- [ ] **Step 3: Implement `tools/evo_eval/phylogeny.py`**

Implement:
- `BranchTransition`, `load_branch_transitions`, and `evaluate_branch_substitutions` (supporting `scoring="ctmc"` and `"wt_marginals"`, computing `site_mutation_auroc`, `next_sub_auroc`, `next_sub_mrr`, `top_10_recall`, `top_50_recall`, `aa_given_site_top1_acc`, `aa_given_site_nll`, and `expected_vs_observed_rate_ratio`).
- `patristic_distance_matrix`, Saitou–Nei `neighbor_joining`, `tree_bipartitions`, `normalized_rf_distance`, `load_tree_recovery_families`, and `evaluate_tree_recovery` with $O(M)$ cached leaf forwards (`ctmc_divergence`, `embedding_evo_cosine`, `embedding_mlm_cosine`, `hamming_jc`), reporting `patristic_spearman`, `patristic_pearson`, `normalized_rf`, and `split_recovery`.
- CLI `main()` with `branches` and `trees` subcommands.

- [ ] **Step 4: Run tests, lint, and format checks**

Run: `TRITON_CACHE_DIR=/tmp/triton_cache HOME=/tmp .venv/bin/python -m pytest tests/evo_eval/test_phylogeny.py tests/evo_eval/test_tier2_eval.py -v && .venv/bin/ruff check tools/evo_eval/ tests/evo_eval/ && .venv/bin/ruff format --check tools/evo_eval/ tests/evo_eval/`
Expected: PASS, 0 lint/format errors.

- [ ] **Step 5: Commit Task 2**

```bash
git add tools/evo_eval/phylogeny.py tests/evo_eval/test_phylogeny.py
git commit -m "feat(evo-eval): add Pinion branch substitution and PHYLA tree recovery evals"
```

---

### Task 3: PR 1 `cluster_eval.py` Wiring & `docs/evo.md` Update

**Files:**
- Modify: `tools/evo_eval/cluster_eval.py`
- Modify: `docs/evo.md`
- Modify: `tests/evo_eval/test_tier2_eval.py`

**Interfaces:**
- Consumes: CLI contracts of `tools.evo_eval.{trees,coevolution,phylogeny}`.
- Produces: Backwards-compatible extensions to `build_tier2_eval_cmds(..., compute_coevolution=False, structures_dir=None, phylogeny_branches_path=None, phylogeny_trees_path=None)` and `aggregate_tier2_results(...)` merging optional `phylogeny` (`branches` / `trees`) JSONs.

- [ ] **Step 1: Write failing tests in `tests/evo_eval/test_tier2_eval.py`**

Tests to include:
- `test_cluster_eval_pr1_opt_in_coevolution_and_phylogeny_stages`:
  - Default `build_tier2_eval_cmds(ckpt, out_dir)` still returns the exact original 6 stage keys (zero breaking change).
  - With `compute_coevolution=True`, `structures_dir=...`, `phylogeny_branches_path=...`, `phylogeny_trees_path=...`, `simulate_trees` carries `--compute-coevolution` and `--structures-dir`, and `phylogeny_branches` + `phylogeny_trees` stages are emitted and included in Tier 1 of `cluster_eval plan` `execution_order`.
  - `aggregate_tier2_results` merges optional `phylogeny/branches_summary.json` and `phylogeny/trees_summary.json` into `summary["phylogeny"]` when present (and sets `None` cleanly when absent).

- [ ] **Step 2: Run failing test to verify failure**

Run: `TRITON_CACHE_DIR=/tmp/triton_cache HOME=/tmp .venv/bin/python -m pytest tests/evo_eval/test_tier2_eval.py -k pr1_opt_in -v`
Expected: FAIL (`TypeError: unexpected keyword argument`).

- [ ] **Step 3: Update `tools/evo_eval/cluster_eval.py` and `docs/evo.md`**

- Add `compute_coevolution`, `structures_dir`, `phylogeny_branches_path`, `phylogeny_trees_path` to `build_tier2_eval_cmds`, CLI `plan` flags, `execution_order`, and `aggregate_tier2_results`.
- Document the new coevolution/DCA and phylogenetic benchmark CLIs and metrics in `docs/evo.md` (*Commands* and *What to check*).

- [ ] **Step 4: Run full PR 1 verification suite**

Run: `TRITON_CACHE_DIR=/tmp/triton_cache HOME=/tmp .venv/bin/python -m pytest tests/evo_eval/ tests/test_docs.py -m "not slow" -v && .venv/bin/ruff check src/ tools/evo_eval/ tests/evo_eval/ && .venv/bin/ruff format --check src/ tools/evo_eval/ tests/evo_eval/ && .venv/bin/ty check --python .venv src/`
Expected: PASS, 0 errors/diagnostics.

- [ ] **Step 5: Commit Task 3**

```bash
git add tools/evo_eval/cluster_eval.py docs/evo.md tests/evo_eval/test_tier2_eval.py
git commit -m "feat(evo-eval): wire coevolution and phylogeny stages into cluster_eval and docs"
```

---

## PR 2: Controlled Manifold & External VEP Suite (`feat/evo-tier2-manifold-vep`)

### Task 4: MuseDrift-Style 30%–95% Identity-Controlled Manifold Sweep & Oracle Parsers

**Files:**
- Create: `tools/evo_eval/manifold.py`
- Test: `tests/evo_eval/test_manifold.py`

**Interfaces:**
- Consumes: `oplm.evo.sampler.{EvolveConfig,EvolveResult,evolve_batch}`, `oplm.evo.vep.extract_variant_edits`, `oplm.data.tokenizer.get_tokenizer`, `oplm.model.{OplmForMaskedLM,OplmTokenizerFast}`, `oplm.model.evo_modules.EVO_AA_ORDER`, `tools.evo_eval.engineering.{_count_lock_violations,_mean_pairwise_diversity,_safe_filename}`.
- Produces:
  - `DEFAULT_TARGET_IDENTITIES = (0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30)`
  - `ManifoldTarget` dataclass (`target_id`, `sequence`, `locked_positions`, `pfam_id`, `ec_number`, `pdb_path`, `category`)
  - `run_identity_manifold_sweep(model, tokenizer, targets, *, target_identities=DEFAULT_TARGET_IDENTITIES, modes=("mode1a_sub_only", "mode1a_sub_and_indel", "mode1b_calibrated"), samples_per_target=16, out_dir=None, temperature=1.0, seed=42, device=None) -> dict[str, Any]`
  - `parse_hmmer_tblout(tblout_path: Path, *, expected_counts=None, target_pfams=None, wt_scores=None, evalue_threshold: float = 1e-5) -> dict[str, Any]`
  - `parse_clean_ec_predictions(csv_path: Path, *, target_ecs: Mapping[str, str], expected_counts=None) -> dict[str, Any]`
  - `parse_fold_stability_metrics(json_or_csv_path: Path, *, expected_counts=None, plddt_threshold: float = 70.0, tm_threshold: float = 0.7) -> dict[str, Any]`
  - `main(argv: Sequence[str] | None = None) -> int` (`sweep` and `parse-oracles` subcommands)

- [ ] **Step 1: Write failing unit tests in `tests/evo_eval/test_manifold.py`**

Tests to include:
- `test_identity_manifold_sweep_locks_modes_and_exports`: runs `run_identity_manifold_sweep` on 2 targets with locked active-site residues across `(0.90, 0.60, 0.30)` and all 3 modes; asserts `lock_violation_rate == 0.0` on both `mode1a_sub_only` and `mode1a_sub_and_indel`, `locks_enforced is False` on `mode1b_calibrated`, `total_indels == 0` on `mode1a_sub_only`, finite `identity_mae`, `mean_blosum62`, `aa_composition_jsd`, `length_ratio_mean`, `intra_library_diversity`, and verifies `fastas/wildtypes.fasta`, per-cell FASTAs, `manifold_manifest.json` (`expected_counts`), and `manifold_summary.json` are written.
- `test_parse_hmmer_tblout_manifest_denominators_pfam_version_and_wt_scores`: realistic HMMER3 `--tblout` with comment lines, WT row `enz_1` hitting `PF00069.28`, generated variants hitting `PF00069.28` vs wrong domain `PF99999.1`, and 2 of 4 variants omitted (no hit); asserts `hmmer_hit_rate == pytest.approx(0.5)` (using `expected_counts=4`, NOT `1.0`), `denominator_source == "manifest"`, `hmmer_bitscore_ratio_hits` excludes misses, and `hmmer_bitscore_ratio_all` scores misses as `0.0`.
- `test_parse_clean_ec_predictions_both_formats_and_missing_denominator`: tests both headerless CLEAN `seq_id,EC:1.2.3.4/0.12,EC:1.2.3.5/0.30` and headered `seq_id,ec_number` CSVs with missing sequences against `expected_counts`; verifies exact `clean_ec4_top1_retention`, `clean_ec3_top1_retention`, and `clean_ec4_any_retention`.
- `test_parse_fold_stability_metrics_json_and_csv`: verifies both per-sequence JSON and CSV parsing into per-`(mode, target_id_pct)` `mean_plddt`, `mean_tm_score`, `mean_ddg`, `foldability_rate`, plus CLI `main(["parse-oracles", ...])`.

- [ ] **Step 2: Run failing tests to verify failure**

Run: `TRITON_CACHE_DIR=/tmp/triton_cache HOME=/tmp .venv/bin/python -m pytest tests/evo_eval/test_manifold.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'tools.evo_eval.manifold'`).

- [ ] **Step 3: Implement `tools/evo_eval/manifold.py`**

Implement:
- `ManifoldTarget`, `DEFAULT_TARGET_IDENTITIES`, `run_identity_manifold_sweep` with Poisson/JC time calibration $t = -\ln(\max(\text{target\_id}, 0.05))$, exact alignment identity, NCBI BLOSUM62 mean score, AA composition JSD, length ratios, intra-library diversity, lock enforcement on both `mode1a_*` modes, and export of `wildtypes.fasta`, per-cell FASTAs, `manifold_manifest.json`, and `manifold_summary.json`.
- Pure-Python parsers `parse_hmmer_tblout`, `parse_clean_ec_predictions`, `parse_fold_stability_metrics`, and CLI `main()` (`sweep` and `parse-oracles`).

- [ ] **Step 4: Run tests, lint, and format checks**

Run: `TRITON_CACHE_DIR=/tmp/triton_cache HOME=/tmp .venv/bin/python -m pytest tests/evo_eval/test_manifold.py tests/evo_eval/test_tier2_eval.py -v && .venv/bin/ruff check tools/evo_eval/ tests/evo_eval/ && .venv/bin/ruff format --check tools/evo_eval/ tests/evo_eval/`
Expected: PASS, 0 lint/format errors.

- [ ] **Step 5: Commit Task 4**

```bash
git add tools/evo_eval/manifold.py tests/evo_eval/test_manifold.py
git commit -m "feat(evo-eval): add MuseDrift identity-controlled manifold sweep and oracle parsers"
```

---

### Task 5: External VEP, Epistasis & Indel Benchmark Suite (`tools/evo_eval/vep_benchmarks.py`)

**Files:**
- Create: `tools/evo_eval/vep_benchmarks.py`
- Test: `tests/evo_eval/test_vep_benchmarks.py`

**Interfaces:**
- Consumes: `oplm.evo.vep.score_variants_ctmc`, `oplm.eval.tasks.variant_scoring.compute_variant_llrs`, `oplm.data.variant.loader.VariantAssay`, `oplm.eval.metrics.ranking.{spearman_corr,top_k_precision}`, `oplm.eval.metrics.classification.roc_auc_score`, `oplm.data.tokenizer.get_tokenizer`, `oplm.model.{OplmForMaskedLM,OplmTokenizerFast}`.
- Produces:
  - `BenchmarkVariant`, `BenchmarkAssay` dataclasses
  - `load_indelome_assays(path: Path, *, max_assays: int | None = None, invert_scores: bool = False) -> list[BenchmarkAssay]`
  - `load_domainome_assays(path: Path, *, max_assays: int | None = None, invert_scores: bool = False) -> list[BenchmarkAssay]`
  - `load_tsuboyama_megascale_assays(path: Path, *, max_assays: int | None = None, invert_scores: bool = False) -> list[BenchmarkAssay]`
  - `score_benchmark_assay(assay: BenchmarkAssay, model, tokenizer, device, *, scorer: str = "ctmc", t_vep: float = 0.05, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]` (scores array + valid boolean mask)
  - `compute_epistasis_metrics(assay: BenchmarkAssay, scores: np.ndarray, valid_mask: np.ndarray) -> dict[str, float] | None`
  - `evaluate_vep_benchmark(assays, model, tokenizer, *, scorers=("ctmc", "ctmc_len_norm", "wt_marginals"), t_vep=0.05, batch_size=32, top_k_fraction=0.1, device=None) -> dict[str, Any]`
  - `main(argv: Sequence[str] | None = None) -> int`

- [ ] **Step 1: Write failing unit tests in `tests/evo_eval/test_vep_benchmarks.py`**

Tests to include:
- `test_loaders_indelome_domainome_and_tsuboyama_quirks`:
  - Indelome CSV with `del`/`ins`/`delins` rows -> classifies `variant_type` accurately and respects score precedence.
  - Domainome CSV with `ddG` (destabilizing positive) automatically negates (`negated=True`), while `scaled_fitness` takes precedence over `ddG` without negation; preserves `core`/`surface` categories.
  - Tsuboyama CSV without `wt_seq` column, containing `mut_type == "wt"` row (`wt_score = 3.2`), `"-"` placeholder row (skipped), duplicate protease rows for same `(mut_type, aa_seq)` (averaged), `"ins..."`/`"del..."` indel rows, single subs, and `":"`-joined double mutants.
- `test_ctmc_len_norm_cancels_constant_rate_indel_cardinality_bias`: constant-rate CTMC stub (`sub_rate=0.4, del_rate=0.05, ins_rate=0.05`, uniform `ins_log_probs = -ln(20)`) on a mixed 1-aa del + 1-aa ins assay gives `raw ctmc` LLR `+ln(20)` for del and `-ln(20)` for ins, whereas `ctmc_len_norm` gives `0.0` for both!
- `test_epistasis_metrics_additive_wt_marginals_vs_nonadditive_ctmc`:
  - Exact analytical check on synthetic single+double mutant assay: `E_obs = y(A,B) - (y(A) + y(B) - y_wt)` and `E_pred = s(A,B) - (s(A) + s(B))` give `epistasis_spearman == 1.0`, `epistasis_sign_auroc == 1.0` for oracle non-additive scores.
  - Under `wt_marginals` on an `OplmForMaskedLM`, `E_pred` is identically zero (handled gracefully without NaN); under `ctmc`, double-mutant reverse forward yields non-zero `E_pred` and finite metrics.
- `test_evaluate_vep_benchmark_and_cli`: end-to-end multi-scorer (`ctmc,ctmc_len_norm,wt_marginals`) run reporting `overall`, `by_variant_type`, `by_category`, `epistasis`, and `n_unscorable_indels` for MLM scorers, plus CLI `main([...])`.

- [ ] **Step 2: Run failing tests to verify failure**

Run: `TRITON_CACHE_DIR=/tmp/triton_cache HOME=/tmp .venv/bin/python -m pytest tests/evo_eval/test_vep_benchmarks.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'tools.evo_eval.vep_benchmarks'`).

- [ ] **Step 3: Implement `tools/evo_eval/vep_benchmarks.py`**

Implement:
- `BenchmarkVariant`, `BenchmarkAssay`, and the 3 dataset loaders (`load_indelome_assays`, `load_domainome_assays`, `load_tsuboyama_megascale_assays`) honoring exact sign conventions, column precedence, WT extraction, `"-"` filtering, and replicate averaging.
- `score_benchmark_assay` supporting `ctmc`, `ctmc_len_norm` (`llr + (len(mut) - len(wt)) * math.log(20.0)`), `wt_marginals`, and `masked_marginals`.
- `compute_epistasis_metrics`, `evaluate_vep_benchmark` (with `by_variant_type`, `all_indels`, `by_category`, and `epistasis` aggregations), and CLI `main()`.

- [ ] **Step 4: Run tests, lint, and format checks**

Run: `TRITON_CACHE_DIR=/tmp/triton_cache HOME=/tmp .venv/bin/python -m pytest tests/evo_eval/test_vep_benchmarks.py tests/evo_eval/test_tier2_eval.py -v && .venv/bin/ruff check tools/evo_eval/ tests/evo_eval/ && .venv/bin/ruff format --check tools/evo_eval/ tests/evo_eval/`
Expected: PASS, 0 lint/format errors.

- [ ] **Step 5: Commit Task 5**

```bash
git add tools/evo_eval/vep_benchmarks.py tests/evo_eval/test_vep_benchmarks.py
git commit -m "feat(evo-eval): add Indelome, Domainome, and Tsuboyama VEP/epistasis benchmarks"
```

---

### Task 6: PR 2 `cluster_eval.py` Wiring & `docs/evo.md` Update

**Files:**
- Modify: `tools/evo_eval/cluster_eval.py`
- Modify: `docs/evo.md`
- Modify: `tests/evo_eval/test_tier2_eval.py`

**Interfaces:**
- Consumes: CLI contracts of `tools.evo_eval.{manifold,vep_benchmarks}`.
- Produces: Backwards-compatible extensions to `build_tier2_eval_cmds(..., manifold_targets_json=None, vep_benchmarks=None, hmmer_db=None, hmmer_image=None, clean_cmd_template=None, clean_image=None)` and `aggregate_tier2_results(...)` merging optional `manifold`, `manifold_oracles`, and `vep_benchmarks`.

- [ ] **Step 1: Write failing tests in `tests/evo_eval/test_tier2_eval.py`**

Tests to include:
- `test_cluster_eval_pr2_opt_in_manifold_oracles_and_vep_stages`:
  - Default `build_tier2_eval_cmds(ckpt, out_dir)` remains unchanged.
  - With `manifold_targets_json`, `vep_benchmarks={"indelome": ..., "tsuboyama": ...}`, `hmmer_db=...`, emits `manifold_sweep`, `vep_indelome`, `vep_tsuboyama`, `hmmer_search`, `manifold_parse_oracles`, feeds `manifold/fastas` into folding stages, and places them in the exact 4-tier `execution_order`.
  - `aggregate_tier2_results` merges optional `manifold/manifold_summary.json`, `manifold/oracle_metrics.json`, and `vep_benchmarks/<name>/vep_summary.json` into `tier2_summary.json`.

- [ ] **Step 2: Run failing test to verify failure**

Run: `TRITON_CACHE_DIR=/tmp/triton_cache HOME=/tmp .venv/bin/python -m pytest tests/evo_eval/test_tier2_eval.py -k pr2_opt_in -v`
Expected: FAIL (`TypeError: unexpected keyword argument`).

- [ ] **Step 3: Update `tools/evo_eval/cluster_eval.py` and `docs/evo.md`**

- Wire PR 2 stages (`manifold_sweep`, `vep_<name>`, `hmmer_search`, optional `clean_predict`, `manifold_parse_oracles`) into `build_tier2_eval_cmds`, CLI `plan`, `execution_order`, and `aggregate_tier2_results`.
- Document `manifold.py`, `vep_benchmarks.py`, and the expanded `cluster_eval.py` options in `docs/evo.md` (*Commands* and *What to check*).

- [ ] **Step 4: Run full PR 2 verification suite**

Run: `TRITON_CACHE_DIR=/tmp/triton_cache HOME=/tmp .venv/bin/python -m pytest tests/evo_eval/ tests/test_docs.py -m "not slow" -v && .venv/bin/ruff check src/ tools/evo_eval/ tests/evo_eval/ && .venv/bin/ruff format --check src/ tools/evo_eval/ tests/evo_eval/ && .venv/bin/ty check --python .venv src/`
Expected: PASS, 0 errors/diagnostics.

- [ ] **Step 5: Commit Task 6**

```bash
git add tools/evo_eval/cluster_eval.py docs/evo.md tests/evo_eval/test_tier2_eval.py
git commit -m "feat(evo-eval): wire manifold, oracle, and external VEP stages into cluster_eval and docs"
```
