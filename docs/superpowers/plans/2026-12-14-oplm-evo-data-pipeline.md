# `OPLM.evo` Data Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and validate the standalone two-layer `OPLM.evo` data pipeline (`tools/evo_data/`) producing community UniRef50 full-A3M Parquet shards (Layer 1) and modular, holdout-screened evolutionary pair Parquet shards (Layer 2), then execute Step 0 holdout freeze, Day-1 `pairs/trrosetta/`, and Gate 1 (`uniref30`-only vs. `uniref30 + envdb` 10k-cluster probe) on `coreweave-barcelona`.

**Architecture:** Offline curation modules live under `tools/evo_data/` (keeping runtime `src/oplm/` free of curation scripts) with unit/integration tests in `tests/evo_data/`. Shared schemas, CIGAR/canonicalization primitives, and pure-NumPy LG MLE + symmetric global alignment (`parasail` with `Bio.Align.PairwiseAligner` fallback) underpin four decoupled stages: Step 0 holdout freeze & upfront hash-shuffled manifest prep, Step 1 GPU MMseqs2 full-A3M extractor (forked from `extract_distill_uniref50_worker.py` without `MSAPairformer`/`hhfilter`, with `--include-envdb` toggle), Layer 2 unified CPU pair extractor with mandatory partner-endpoint holdout screening and non-destructive `{short,medium,deep}` bin sharding, and Gate 1 analysis + §9 verification/HF card rendering.

**Tech Stack:** Python 3.11+, `numpy`, `pyarrow` (`zstd`, `pa.large_string`), `biopython` (`Bio.Align.PairwiseAligner`), optional `parasail` (SIMD NW on cluster), Blackwell CUDA 13 MMseqs2-GPU (`/mnt/data/colabfold_db/mmseqs_gpu/bin/mmseqs`), `flyloft` (`coreweave-barcelona`, `datascience@1.2.0`, `msa-pairformer@1.0.2`), `pytest`, `ruff`.

**Spec:** [`docs/superpowers/specs/2026-12-14-oplm-evo-data-pipeline-design.md`](../specs/2026-12-14-oplm-evo-data-pipeline-design.md)

## Global Constraints

- Python 3.11+, `from __future__ import annotations` in every file, full type hints, `pathlib.Path` (no `os.path`), no logic in `__init__.py`, 100-char line length (`ruff check` / `ruff format` clean).
- Clean-room implementation only (MIT/Apache-2.0 compatible); never copy code from `songlab-cal/peint` or Meta's CC BY-NC `flow_matching` repo.
- Never run `keep_insertions=False`, `--query-identity-cap 0.8`, or `hhfilter` on Layer 1 MSAs; always preserve lowercase insertion characters and real homolog headers.
- Never delete held-out families from Layer 1; record bitmask `holdout_flags: uint16` (Bit 0 = TrRosetta test exemplars@30% + leaves@70%, Bit 1 = `pdb40`/`cameo`/`casp15_16`@30%, Bit 2 = `uniref/{eval,test}`@70%, Bit 3 = 2,000 reserved UniRef50 val/test clusters@30%).
- Layer 2 training sources (`trrosetta`, `openproteinset`, `uniref50`) must enforce `50 ≤ L ≤ 2046`, canonical 20 AAs, reciprocal aligned span coverage `≥ 0.80`, `max_indel_len ≤ 50`, `(n_ins + n_del) / max(len_a, len_b) ≤ 0.25`, `0.01 ≤ distance_t ≤ 2.5`, mandatory partner-endpoint MMseqs2 holdout screening (`seq_a ∪ seq_b`), and globally shuffled `{short,medium,deep}` zstd Parquet shards (`10,000` rows/RG).
- All cluster jobs submit via `flyloft job submit` (never manual `#SBATCH`/`sbatch`); GPU workers use atomic micro-batch checkpoints (`.tmp` → `os.replace`) and check cgroup/shm limits before staging DBs into `/dev/shm`.

## Review Focus

- **Canonical flip symmetry with terminal gaps:** Flipping `(seq_a, seq_b)` when `seq_b < seq_a` must swap `I ↔ D`, swap `n_ins ↔ n_del`, swap `cov_a ↔ cov_b`, and yield identical `pair_id` and `distance_t` regardless of input order (pinned in Task 1 & Task 2 tests).
- **Ragged `.a3m` insertions, `.` pads, and trailing `*`:** `unalign_a3m_seq` must preserve lowercase insertions as uppercase AAs while stripping `-`/`.`/`*`, whereas `compute_neff` must strip lowercase/`.` insertion columns to align match columns cleanly without failing on variable-length A3M lines (pinned in Task 1 & Task 4 tests).
- **LG MLE numerical edge cases:** Indel-only or near-identical pairs (0–1 subs → $T < 0.01$), saturated pairs ($T > 2.5$), and tiny-$T$ transition probabilities must never produce `NaN`/`inf` in $\log P_{ab}(T)$ and must be cleanly bounded/filtered (pinned in Task 2 tests).
- **Singleton MSAs and non-standard AAs (`X`, `B`, `Z`, `U`, `O`):** Query-only MSAs (`msa_depth == 1`) must emit valid Layer 1 rows (`neff == 1.0`, `c30_cluster_id == sequence_id`) and zero Layer 2 pairs; non-standard-AA or out-of-length homologs must be skipped before alignment without dropping valid siblings (pinned in Task 4 & Task 5 tests).
- **Bitmask accumulation, Bit 3 stratification edge cases, and `seq_b`-only holdout hits:** Multiple holdout matches must bitwise-OR into `holdout_flags` without overwriting; Bit 3 draw must exclude Bits 0–2 and handle under-populated strata without duplicating IDs; Layer 2 endpoint screening must reject a pair even when only `seq_b` hits a holdout (pinned in Task 3 & Task 5 tests).

---

## File Map

| File | Responsibility |
|---|---|
| `tools/evo_data/__init__.py` | Empty package marker |
| `tools/evo_data/schemas.py` | Constants, holdout bit flags, Arrow schemas (`MANIFEST_SCHEMA`, `MSA_SCHEMA`, `MSA_TMP_SCHEMA`, `PAIR_SCHEMA`), CIGAR/canonicalization/A3M/hash-shuffle primitives |
| `tools/evo_data/alignment.py` | Symmetric global pairwise alignment (`parasail` / `Bio.Align.PairwiseAligner`, BLOSUM62 open=11 extend=1) and pure-NumPy LG MLE pairwise distance $T$ |
| `tools/evo_data/holdouts.py` | Step 0a/0b: build Bits 0–2 holdout FASTAs, MMseqs2 screen helper, stratified Bit 3 selection, upfront globally shuffled manifest writer |
| `tools/evo_data/msa_worker.py` | Step 1: 8× B200 `/dev/shm`-staged GPU MMseqs2 full-A3M extractor (`uniref30_2iter_trim4000_evo` + optional `--include-envdb`, `c30_cluster_id` extraction, atomic checkpoints) |
| `tools/evo_data/pair_extractor.py` | Layer 2: unified CPU pair extractor for Layer 1 Parquet, TrRosetta `.a3m`, and OpenProteinSet `.a3m` (stratified proposal, alignment, filters, LG MLE, dedup, `c30` cap, endpoint holdout screen, `{short,medium,deep}` bin-sharded Parquet) |
| `tools/evo_data/gate1_probe.py` | Gate 1: stratified 10k-cluster sampler and `uniref30` vs. `uniref30+envdb` vs. HHblits diagnostic report (`gate1_report.json`) |
| `tools/evo_data/verify.py` | §9 verification for Layer 1 and Layer 2 shards + HF `README.md` dataset-card renderer |
| `tools/evo_data/cluster_jobs.py` | Thin `flyloft job submit` command builders & wave ledger checker for Step 0, Day-1 TrRosetta, Gate 1, Gate 2, and Full Scale |
| `tests/evo_data/conftest.py` | Adds repo root to `sys.path` for `tools.evo_data` imports during pytest |
| `tests/evo_data/test_*.py` | Fast, deterministic unit/integration test suite mirroring every module above |

---

### Task 1: Shared Schemas, CIGAR, Canonicalization, and A3M Primitives

**Files:**
- Create: `tools/evo_data/__init__.py`
- Create: `tools/evo_data/schemas.py`
- Create: `tests/evo_data/conftest.py`
- Create: `tests/evo_data/test_schemas.py`

**Interfaces:**
- Consumes: none (foundation module).
- Produces (in `tools/evo_data/schemas.py`):
  - Constants: `STANDARD_AAS: frozenset[str]`, `MIN_SEQ_LEN = 50`, `MAX_SEQ_LEN = 2046`, `MIN_DISTANCE_T = 0.01`, `MAX_DISTANCE_T = 2.5`, `SHORT_T_MAX = 0.20`, `MEDIUM_T_MAX = 0.70`, `MIN_RECIPROCAL_COV = 0.80`, `MAX_INDEL_LEN = 50`, `MAX_INDEL_FRAC = 0.25`, `BIT_TRROSETTA = 1`, `BIT_STRUCTURE = 2`, `BIT_UNIREF_EVAL = 4`, `BIT_EVO_VALTEST = 8`, `DIVERGENCE_BINS = ("short", "medium", "deep")`.
  - Arrow schemas: `MANIFEST_SCHEMA`, `MSA_SCHEMA`, `MSA_TMP_SCHEMA`, `PAIR_SCHEMA`.
  - `flip_cigar(cigar: str) -> str`
  - `canonicalize_pair(seq_a: str, seq_b: str, cigar: str) -> tuple[str, str, str, str]`
  - `apply_cigar(seq_a: str, cigar: str, seq_b: str) -> CigarStats` (dataclass with `n_match`, `n_sub`, `n_ins`, `n_del`, `max_indel_len`, `cov_a`, `cov_b`, `seq_identity`)
  - `divergence_bin(distance_t: float) -> str`
  - `shard_bucket(key: str, num_shards: int, seed: int = 42) -> tuple[int, bytes]`
  - `parse_a3m_text(text: str) -> list[tuple[str, str]]`
  - `unalign_a3m_seq(a3m_seq: str) -> str`
  - `is_valid_protein(seq: str, *, min_len: int = MIN_SEQ_LEN, max_len: int = MAX_SEQ_LEN) -> bool`

- [ ] **Step 1: Create `tests/evo_data/conftest.py` and write failing tests in `tests/evo_data/test_schemas.py`**

Create `tests/evo_data/conftest.py` inserting `Path(__file__).resolve().parents[2]` onto `sys.path`.
Write tests in `tests/evo_data/test_schemas.py`:

```python
def test_schemas_exact_fields_and_types() -> None:
    assert [f.name for f in MSA_SCHEMA] == [
        "sequence_id", "sequence", "msa_a3m", "msa_depth", "neff", "neff_sqrt_l",
        "n_insert_seqs", "n_uniref30_hits", "n_envdb_hits", "c30_cluster_id", "holdout_flags",
    ]
    assert MSA_SCHEMA.field("msa_a3m").type == pa.large_string()
    assert MSA_SCHEMA.field("holdout_flags").type == pa.uint16()
    assert [f.name for f in PAIR_SCHEMA] == [
        "pair_id", "seq_a", "seq_b", "cigar", "distance_t", "seq_identity",
        "n_sub", "n_ins", "n_del", "max_indel_len",
        "family_id", "c30_cluster_id", "source", "db_source",
    ]

def test_canonicalize_pair_symmetry_with_terminal_gaps() -> None:
    # seq_a = "MMACDEFGH" (len 9), seq_b = "ACWDEPPFGH" (len 10)
    # 2D (MM), 2= (AC), 1I (W), 2= (DE), 2I (PP), 3= (FGH)
    cigar_ab = "2D2=1I2=2I3="
    stats_ab = apply_cigar("MMACDEFGH", cigar_ab, "ACWDEPPFGH")
    assert (stats_ab.n_match, stats_ab.n_sub, stats_ab.n_ins, stats_ab.n_del) == (7, 0, 3, 2)
    assert stats_ab.max_indel_len == 2
    assert stats_ab.cov_a == pytest.approx(7 / 9)
    assert stats_ab.cov_b == pytest.approx(10 / 10)

    c1_a, c1_b, c1_c, pid1 = canonicalize_pair("MMACDEFGH", "ACWDEPPFGH", cigar_ab)
    c2_a, c2_b, c2_c, pid2 = canonicalize_pair("ACWDEPPFGH", "MMACDEFGH", flip_cigar(cigar_ab))
    assert (c1_a, c1_b, c1_c, pid1) == (c2_a, c2_b, c2_c, pid2)
    assert c1_a == "ACWDEPPFGH" and c1_b == "MMACDEFGH"
    assert len(pid1) == 16
    stats_canon = apply_cigar(c1_a, c1_c, c1_b)
    assert stats_canon.n_ins == stats_ab.n_del and stats_canon.n_del == stats_ab.n_ins
    assert stats_canon.cov_a == pytest.approx(stats_ab.cov_b)
    assert stats_canon.cov_b == pytest.approx(stats_ab.cov_a)

def test_apply_cigar_rejects_mismatch_on_eq_or_bad_length() -> None:
    with pytest.raises(ValueError):
        apply_cigar("ACDE", "4=", "ACDF")
    with pytest.raises(ValueError):
        apply_cigar("ACDE", "3=", "ACDE")

def test_parse_a3m_and_unalign_preserves_lowercase_insertions() -> None:
    raw = ">q1 desc\nACDE\n>h1\nA-c.dE*\n\x00>h2\nAC\nfgDE\n"
    recs = parse_a3m_text(raw)
    assert recs == [("q1", "ACDE"), ("h1", "A-c.dE*"), ("h2", "ACfgDE")]
    assert unalign_a3m_seq("A-c.dE*") == "ACDE"
    assert unalign_a3m_seq("ACfgDE") == "ACFGDE"

def test_divergence_bin_bounds() -> None:
    assert divergence_bin(0.01) == "short"
    assert divergence_bin(0.20) == "short"
    assert divergence_bin(0.2001) == "medium"
    assert divergence_bin(0.70) == "medium"
    assert divergence_bin(0.7001) == "deep"
    assert divergence_bin(2.50) == "deep"
    with pytest.raises(ValueError):
        divergence_bin(0.009)
    with pytest.raises(ValueError):
        divergence_bin(2.51)

def test_is_valid_protein_and_shard_bucket_determinism() -> None:
    assert is_valid_protein("A" * 50)
    assert is_valid_protein("A" * 2046)
    assert not is_valid_protein("A" * 49)
    assert not is_valid_protein("A" * 2047)
    assert not is_valid_protein("A" * 49 + "X")
    b1, d1 = shard_bucket("UniRef100_A", 354, seed=42)
    b2, d2 = shard_bucket("UniRef100_A", 354, seed=42)
    assert (b1, d1) == (b2, d2) and 0 <= b1 < 354
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/evo_data/test_schemas.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'tools'`)

- [ ] **Step 3: Implement `tools/evo_data/__init__.py` and `tools/evo_data/schemas.py`**

Create empty `tools/evo_data/__init__.py` and implement `tools/evo_data/schemas.py` matching every exact schema, constant, and signature in **Interfaces**. For `apply_cigar`: parse `(\d+)([=XID])` runs, verify full consumption of `cigar`, verify `seq_a[ia:ia+n] == seq_b[ib:ib+n]` on `=`, verify character inequality on `X`, verify exact final lengths, and compute `lead_D`/`trail_D` (leading/trailing `D` runs only) and `lead_I`/`trail_I` (leading/trailing `I` runs only) for `cov_a = (len_a - lead_D - trail_D) / len_a` and `cov_b = (len_b - lead_I - trail_I) / len_b`.

- [ ] **Step 4: Run tests and lint**

Run: `.venv/bin/python -m pytest tests/evo_data/test_schemas.py -v && ruff check tools/evo_data/ tests/evo_data/`
Expected: PASS, 0 ruff errors.

- [ ] **Step 5: Commit**

```bash
git add tools/evo_data/__init__.py tools/evo_data/schemas.py tests/evo_data/conftest.py tests/evo_data/test_schemas.py
git commit -m "feat(evo-data): add shared Layer 1/2 schemas and CIGAR/A3M primitives"
```

---

### Task 2: Symmetric Global Pairwise Alignment & Closed-Form LG MLE Distance

**Files:**
- Create: `tools/evo_data/alignment.py`
- Test: `tests/evo_data/test_alignment.py`

**Interfaces:**
- Consumes (`tools/evo_data/schemas.py`): `CigarStats`, `apply_cigar`, `flip_cigar`.
- Produces (`tools/evo_data/alignment.py`):
  - `LG_ALPHABET = "ARNDCQEGHILKMFPSTWYV"` (standard Le & Gascuel 2008 order), `LG_PI: np.ndarray`, `LG_Q: np.ndarray` (normalized so $\sum_i \pi_i (-Q_{ii}) = 1.0$).
  - `lg_transition_matrix(t: float) -> np.ndarray` (20×20 row-stochastic $e^{t Q_{\text{LG}}}$ via precomputed `np.linalg.eigh` on $D_\pi^{1/2} Q D_\pi^{-1/2}$).
  - `compute_lg_distance(seq_a: str, seq_b: str, cigar: str, *, t_min: float = 0.005, t_max: float = 3.0) -> float` (symmetrized counts $\tilde{C} = \frac{1}{2}(C + C^\top)$, pure-NumPy 1D Brent maximization over $[t_{\min}, t_{\max}]$; raises `ValueError` on 0 aligned non-gap pairs).
  - `AlignmentResult` dataclass (`cigar: str`, `stats: CigarStats`, `score: float`).
  - `align_pair(seq_a: str, seq_b: str, *, backend: str = "auto") -> AlignmentResult` (BLOSUM62, gap open `11`, gap extend `1`; `"auto"` uses `parasail` if installed else `Bio.Align.PairwiseAligner`; supports `"biopython"` and `"parasail"` explicitly).

- [ ] **Step 1: Write failing tests in `tests/evo_data/test_alignment.py`**

```python
def test_lg_matrix_detailed_balance_and_unit_rate() -> None:
    assert np.isclose(LG_PI.sum(), 1.0, atol=1e-6)
    assert np.allclose(LG_Q.sum(axis=1), 0.0, atol=1e-12)
    assert np.isclose(-np.sum(LG_PI * np.diag(LG_Q)), 1.0, atol=1e-12)
    # Detailed balance: pi_i Q_ij == pi_j Q_ji
    flux = LG_PI[:, None] * LG_Q
    assert np.allclose(flux, flux.T, atol=1e-10)
    P = lg_transition_matrix(0.5)
    assert np.all(P > 0.0) and np.allclose(P.sum(axis=1), 1.0, atol=1e-12)

def test_lg_mle_recovers_simulated_branch_lengths_and_symmetry() -> None:
    rng = np.random.default_rng(0)
    for true_t in (0.05, 0.25, 0.80, 1.80):
        idx_a = rng.choice(20, size=2000, p=LG_PI)
        P = lg_transition_matrix(true_t)
        idx_b = np.array([rng.choice(20, p=P[i]) for i in idx_a])
        seq_a = "".join(LG_ALPHABET[i] for i in idx_a)
        seq_b = "".join(LG_ALPHABET[i] for i in idx_b)
        cigar = "".join("=" if a == b else "X" for a, b in zip(seq_a, seq_b))
        # run-length encode cigar or pass through align_pair / helper
        t_ab = compute_lg_distance(seq_a, seq_b, _rle(cigar))
        t_ba = compute_lg_distance(seq_b, seq_a, _rle(cigar))
        assert t_ab == pytest.approx(t_ba, abs=1e-6)
        assert abs(t_ab - true_t) / true_t < 0.08

def test_lg_mle_edge_cases_no_nan_or_inf() -> None:
    seq = "ACDEFGHIKLMNPQRSTVWY" * 10
    # Identical (0 subs) -> hits t_min cleanly without NaN
    t0 = compute_lg_distance(seq, seq, f"{len(seq)}=")
    assert math.isfinite(t0) and t0 == pytest.approx(0.005, abs=1e-4)
    # Indel-only pair (0 subs, 2 insertions) -> finite t_min
    t_indel = compute_lg_distance(seq, seq[:50] + "GG" + seq[50:], "50=2I150=")
    assert math.isfinite(t_indel) and t_indel < 0.01
    # Highly saturated random pair -> finite <= t_max
    rng = np.random.default_rng(1)
    rand_b = "".join(LG_ALPHABET[i] for i in rng.integers(0, 20, size=len(seq)))
    t_sat = compute_lg_distance(seq, rand_b, _rle("".join("=" if a == b else "X" for a, b in zip(seq, rand_b))))
    assert math.isfinite(t_sat) and t_sat > 2.0
    # Zero aligned non-gap columns -> ValueError
    with pytest.raises(ValueError):
        compute_lg_distance("AAAA", "CCCC", "4D4I")

def test_align_pair_roundtrip_and_order_symmetry() -> None:
    seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE"
    # Mutate 5 sites + insert 3 residues + delete 2 residues
    seq_b = seq_a[:20] + "GGS" + seq_a[20:45] + seq_a[47:60] + "W" + seq_a[61:]
    res_ab = align_pair(seq_a, seq_b, backend="biopython")
    res_ba = align_pair(seq_b, seq_a, backend="biopython")
    stats = apply_cigar(seq_a, res_ab.cigar, seq_b)
    assert stats == res_ab.stats
    assert res_ab.score == pytest.approx(res_ba.score)
    assert res_ab.stats.n_ins == 3 and res_ab.stats.n_del == 2 and res_ab.stats.n_sub == 1
    assert res_ab.stats.cov_a == pytest.approx(1.0) and res_ab.stats.cov_b == pytest.approx(1.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/evo_data/test_alignment.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `tools/evo_data/alignment.py`**

Implement:
- Exact Le & Gascuel (2008) 20×20 exchangeability triangle & stationary frequencies `LG_PI` (verified from LG08 / PAML `lg.dat`), symmetrized normalized `LG_Q`, and precomputed `np.linalg.eigh` factors `(LG_SQRT_PI, LG_INV_SQRT_PI, LG_EIGVALS, LG_EIGVECS)`.
- `lg_transition_matrix(t)` clamping entries to `>= 1e-300` before logs.
- Pure-NumPy 1D Brent maximization (`_brent_maximize`) with tolerance `1e-5` and max 60 iterations.
- `align_pair` supporting `parasail` (`nw_trace_striped_16` with `nw_trace_striped_32` fallback if saturated, `open=11, extend=1`, `parasail.blosum62` — note parasail open penalty includes first gap residue as `open`, matching `Bio.Align.PairwiseAligner(mode="global", open_gap_score=-11.0, extend_gap_score=-1.0)` where a length-$k$ gap scores `-11 - (k-1)*1`! Double-check and test parity on 1-aa and 3-aa gaps!) and `Bio.Align.PairwiseAligner` converting aligned block coordinates directly to run-length-encoded `=`/`X`/`I`/`D` CIGAR.

- [ ] **Step 4: Run tests and lint**

Run: `.venv/bin/python -m pytest tests/evo_data/test_alignment.py -v && ruff check tools/evo_data/ tests/evo_data/`
Expected: PASS, 0 ruff errors.

- [ ] **Step 5: Commit**

```bash
git add tools/evo_data/alignment.py tests/evo_data/test_alignment.py
git commit -m "feat(evo-data): add symmetric NW aligner and closed-form LG MLE distance"
```

---

### Task 3: Step 0 Holdout Freeze & Upfront Shuffled Manifest Builder

**Files:**
- Create: `tools/evo_data/holdouts.py`
- Test: `tests/evo_data/test_holdouts.py`

**Interfaces:**
- Consumes (`tools/evo_data/schemas.py`): `BIT_TRROSETTA`, `BIT_STRUCTURE`, `BIT_UNIREF_EVAL`, `BIT_EVO_VALTEST`, `MANIFEST_SCHEMA`, `MIN_SEQ_LEN`, `MAX_SEQ_LEN`, `is_valid_protein`, `parse_a3m_text`, `shard_bucket`, `unalign_a3m_seq`.
- Produces (`tools/evo_data/holdouts.py`):
  - `run_mmseqs_screen(mmseqs_bin: Path, query_fa: Path, target_fa: Path, tmp_dir: Path, *, min_seq_id: float, cov: float, cov_mode: int, threads: int, sensitivity: float = 5.7) -> set[str]`
  - `extract_trrosetta_test_fastas(a3m_paths: Sequence[Path], out_dir: Path, *, mmseqs_bin: Path | None = None, threads: int = 16) -> tuple[Path, Path, dict[str, int]]` (writes `bit0_exemplars.fa` and `bit0_leaves95.fa`; clusters leaves at 95% id when `mmseqs_bin` is provided else deduplicates exact sequences)
  - `extract_structure_and_uniref_fastas(struct_eval_dir: Path, uniref_root: Path, out_dir: Path) -> tuple[Path, Path, dict[str, int]]` (writes `bit1_struct.fa` from `pdb40`/`cameo`/`casp15_16` and `bit2_uniref.fa` from `uniref/{eval,test}.parquet`)
  - `select_bit3_valtest(clean_rows: Sequence[tuple[str, str, int]], *, n_val: int = 1000, n_test: int = 1000, seed: int = 42) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]` (3 length bins `[50,512]`, `(512,1022]`, `(1022,2046]` × 3 `n_members` bins `1`, `2..10`, `>10`; backfills smoothly from remaining clean rows if any stratum has fewer rows than its quota, with zero duplicate IDs)
  - `accumulate_holdout_flags(seq_ids: Sequence[str], bit_hits: Mapping[int, set[str]]) -> list[int]` (bitwise-OR across all bits, returning `uint16`-safe ints)
  - `write_shuffled_manifest(rows: Sequence[tuple[str, str, int]], out_dir: Path, *, num_shards: int, seed: int = 42) -> dict[str, Any]` (writes `shard-00000.parquet` … `shard-{N-1:05d}.parquet` matching `MANIFEST_SCHEMA`, keeping ALL flagged and unflagged rows)
  - CLI `main(argv: list[str] | None = None)` supporting `--mode freeze-and-manifest` and `--mode freeze-only` (writes `holdouts/bit{0_exemplars,0_leaves95,1_struct,2_uniref,3_evo_val,3_evo_test}.fa`, `holdouts/bit3_split.json`, `holdouts/holdout_summary.json`, and `.work/manifest/shard-XXXXX.parquet`).

- [ ] **Step 1: Write failing tests in `tests/evo_data/test_holdouts.py`**

```python
def test_accumulate_holdout_flags_bitwise_or() -> None:
    flags = accumulate_holdout_flags(
        ["s0", "s1", "s2", "s3"],
        {
            BIT_TRROSETTA: {"s1", "s3"},
            BIT_STRUCTURE: {"s2", "s3"},
            BIT_UNIREF_EVAL: {"s3"},
            BIT_EVO_VALTEST: {"s2"},
        },
    )
    assert flags == [0, 1, 10, 7]

def test_select_bit3_valtest_stratified_and_handles_sparse_strata() -> None:
    # Mix of lengths across all 3 bins and member counts across all 3 bins, with 1 sparse stratum
    rows = []
    for i in range(90):
        L = [100, 700, 1500][i % 3]
        nm = [1, 5, 20][(i // 3) % 3]
        if L == 1500 and nm == 20 and i > 20:
            nm = 1  # make (long, >10) sparse
        rows.append((f"id_{i}", "A" * L, nm))
    val, test = select_bit3_valtest(rows, n_val=18, n_test=18, seed=42)
    assert len(val) == 18 and len(test) == 18
    val_ids = {r[0] for r in val}
    test_ids = {r[0] for r in test}
    assert len(val_ids) == 18 and len(test_ids) == 18
    assert val_ids.isdisjoint(test_ids)
    # Deterministic on repeat
    val2, test2 = select_bit3_valtest(rows, n_val=18, n_test=18, seed=42)
    assert val == val2 and test == test2
    # Both val and test include L > 1022 sequences
    assert any(len(seq) > 1022 for _, seq in val)
    assert any(len(seq) > 1022 for _, seq in test)

def test_extract_trrosetta_test_fastas_preserves_insertions(tmp_path: Path) -> None:
    a3m = tmp_path / "fam1.a3m"
    a3m.write_text(">ex1\n" + "A" * 60 + "\n>leaf1\n" + "A" * 30 + "gg" + "-" * 5 + "A" * 25 + "\n")
    ex_fa, lf_fa, stats = extract_trrosetta_test_fastas([a3m], tmp_path / "out")
    assert stats["exemplars"] == 1 and stats["leaves_raw"] == 2
    assert "A" * 30 + "GG" + "A" * 25 in lf_fa.read_text()

def test_write_shuffled_manifest_preserves_all_rows_and_flags(tmp_path: Path) -> None:
    rows = [(f"id_{i}", "A" * (50 + (i % 500)), i % 16) for i in range(400)]
    summary = write_shuffled_manifest(rows, tmp_path / "manifest", num_shards=4, seed=42)
    assert summary["total_rows"] == 400 and summary["num_shards"] == 4
    reloaded = []
    for p in sorted((tmp_path / "manifest").glob("shard-*.parquet")):
        t = pq.read_table(p)
        assert t.schema.equals(MANIFEST_SCHEMA)
        reloaded.extend(zip(t["sequence_id"].to_pylist(), t["sequence"].to_pylist(), t["holdout_flags"].to_pylist()))
    assert sorted(reloaded) == sorted(rows)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/evo_data/test_holdouts.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `tools/evo_data/holdouts.py`**

Implement all functions in **Interfaces**. Reuse the PDB/mmCIF SEQRES parsing pattern from `prep_distill_uniref50_manifest.py` for `pdb40`/`cameo`/`casp15_16`. In `run_mmseqs_screen`, invoke `mmseqs createdb` + `mmseqs search --min-seq-id <id> -c <cov> --cov-mode <mode> -s 5.7 --db-load-mode 0` + `mmseqs convertalis --format-output query,target,fident,qcov,tcov`, returning the set of hit query IDs. For Bit 0, run two calls: `bit0_exemplars.fa` at `(0.30, 0.50, cov_mode=1)` and `bit0_leaves95.fa` at `(0.70, 0.80, cov_mode=0)`, taking their union for `BIT_TRROSETTA`.

- [ ] **Step 4: Run tests and lint**

Run: `.venv/bin/python -m pytest tests/evo_data/test_holdouts.py -v && ruff check tools/evo_data/ tests/evo_data/`
Expected: PASS, 0 ruff errors.

- [ ] **Step 5: Commit**

```bash
git add tools/evo_data/holdouts.py tests/evo_data/test_holdouts.py
git commit -m "feat(evo-data): add Step 0 holdout freezer and upfront shuffled manifest builder"
```

---

### Task 4: Step 1 GPU MMseqs2 Full-A3M Worker (Layer 1)

**Files:**
- Create: `tools/evo_data/msa_worker.py`
- Test: `tests/evo_data/test_msa_worker.py`

**Interfaces:**
- Consumes (`tools/evo_data/schemas.py`): `MANIFEST_SCHEMA`, `MSA_SCHEMA`, `MSA_TMP_SCHEMA`, `parse_a3m_text`.
- Produces (`tools/evo_data/msa_worker.py`):
  - `build_uniref30_commands(mmseqs_bin: Path, fasta_path: Path, target_dir: Path, work_dir: Path, *, threads: int, db_load_mode: int, max_seqs: int = 2000, max_seq_id: float = 0.99, diff: int = 512) -> list[tuple[str, list[str]]]` (includes `convertalis` on `res` → `c30_hits.tsv` with `--format-output query,target,fident,qcov,evalue`!)
  - `build_envdb_commands(mmseqs_bin: Path, qdb: Path, prof_res: Path, target_dir: Path, work_dir: Path, *, threads: int, db_load_mode: int, max_seqs: int = 2000, max_seq_id: float = 0.99, diff: int = 512) -> list[tuple[str, list[str]]]`
  - `parse_top_c30_hits(hits_tsv: Path, *, min_fident: float = 0.30, min_qcov: float = 0.50, max_evalue: float = 1e-3) -> dict[str, str]`
  - `filter_envdb_hits(entries: Sequence[tuple[str, str]], query_len: int, *, min_cov: float = 0.50) -> list[tuple[str, str]]`
  - `compute_neff_from_a3m(query_seq: str, entries: Sequence[tuple[str, str]], *, identity_threshold: float = 0.80, max_seqs: int = 512) -> float` (strips lowercase/`.` insertion characters cleanly so every row has exact length `len(query_seq)` before computing 80%-id reweighted `Neff`!)
  - `assemble_msa_row(seq_id: str, sequence: str, holdout_flags: int, uniref30_entries: Sequence[tuple[str, str]], envdb_entries: Sequence[tuple[str, str]], top_c30: str | None) -> dict[str, Any]`
  - `assemble_final_shard(tmp_parquets: Sequence[Path], out_path: Path, expected_rows: int) -> dict[str, Any]` (sorts by `row_idx`, strips `row_idx`, writes atomic `MSA_SCHEMA` zstd Parquet with `10,000` rows/RG)
  - Cluster execution runtime: `stage_dbs_to_shm`, `LocalGpuServer`, `gpu_worker_main`, CLI `main(argv)` with `--include-envdb`, `--max-seq-id 0.99`, `--diff 512`, `--batch-size 2500`.

- [ ] **Step 1: Write failing tests in `tests/evo_data/test_msa_worker.py`**

```python
def test_build_uniref30_commands_flags_and_c30_export(tmp_path: Path) -> None:
    cmds = dict(build_uniref30_commands(
        Path("/bin/mmseqs"), tmp_path / "q.fa", tmp_path / "db", tmp_path / "w",
        threads=16, db_load_mode=2,
    ))
    assert "--max-seq-id" in cmds["expandaln"] and cmds["expandaln"][cmds["expandaln"].index("--max-seq-id") + 1] == "0.99"
    assert "--diff" in cmds["result2msa"] and cmds["result2msa"][cmds["result2msa"].index("--diff") + 1] == "512"
    assert cmds["result2msa"][cmds["result2msa"].index("--max-seq-id") + 1] == "0.99"
    assert cmds["result2msa"][cmds["result2msa"].index("--msa-format-mode") + 1] == "6"
    assert cmds["result2msa"][cmds["result2msa"].index("--qid") + 1] == "0.0,0.2,0.4,0.6,0.8,1.0"
    assert "convertalis_c30" in cmds

def test_parse_top_c30_hits_filters_thresholds(tmp_path: Path) -> None:
    tsv = tmp_path / "hits.tsv"
    tsv.write_text(
        "r0\tUniRef30_BADCOV\t0.80\t0.30\t1e-10\n"
        "r0\tUniRef30_GOOD1\t0.45\t0.85\t1e-20\n"
        "r0\tUniRef30_GOOD2\t0.60\t0.90\t1e-5\n"
        "r1\tUniRef30_LOWID\t0.25\t0.90\t1e-10\n"
    )
    top = parse_top_c30_hits(tsv)
    assert top == {"r0": "UniRef30_GOOD1"}

def test_filter_envdb_hits_drops_short_fragments_and_tags_prefix() -> None:
    entries = [
        ("frag1", "A" * 20 + "-" * 80),           # cov 0.20 -> drop
        ("good1", "A" * 60 + "gg" + "-" * 40),    # 60 match cols / 100 -> keep (cov 0.60)
        ("envdb:already", "A" * 80 + "-" * 20),   # keep without double prefix
    ]
    kept = filter_envdb_hits(entries, query_len=100, min_cov=0.50)
    assert [h for h, _ in kept] == ["envdb:good1", "envdb:already"]
    assert "gg" in kept[0][1]  # lowercase insertions preserved!

def test_compute_neff_and_assemble_msa_row_singleton_and_insertions() -> None:
    q = "A" * 60
    # Singleton MSA
    row_single = assemble_msa_row("q0", q, 0, [], [], None)
    assert row_single["msa_depth"] == 1
    assert row_single["neff"] == pytest.approx(1.0)
    assert row_single["n_insert_seqs"] == 0
    assert row_single["c30_cluster_id"] == "q0"
    assert row_single["msa_a3m"] == f">q0\n{q}"

    # Multi-seq with ragged lowercase insertions + '.' pads
    u30 = [
        ("UniRef100_H1", "A" * 30 + "ggg" + "C" * 30),   # 50% id, has insertions
        ("UniRef100_H2", "A" * 30 + "..." + "A" * 30),   # 100% id to query (no insertions)
    ]
    env = [("envdb:E1", "D" * 60)]
    row = assemble_msa_row("q1", q, 4, u30, env, "UniRef30_X")
    assert row["msa_depth"] == 4
    assert row["n_insert_seqs"] == 1
    assert row["n_uniref30_hits"] == 2 and row["n_envdb_hits"] == 1
    assert row["c30_cluster_id"] == "UniRef30_X"
    assert row["holdout_flags"] == 4
    assert "ggg" in row["msa_a3m"]
    assert 2.0 <= row["neff"] <= 3.5  # q1+H2 cluster together (weight 0.5 each -> 1.0) + H1 (1.0) + E1 (1.0) = 3.0
    assert row["neff"] == pytest.approx(3.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/evo_data/test_msa_worker.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `tools/evo_data/msa_worker.py`**

Implement all pure helpers cleanly plus the 8× B200 runtime forked from `extract_distill_uniref50_worker.py` (with `MSAPairformer` and `hhfilter` removed, `c30_hits.tsv` parsed per micro-batch, optional second `LocalGpuServer` for `colabfold_envdb_202108_db` when `--include-envdb` is passed, and atomic `.tmp` → `os.replace` micro-batch and shard writes).

- [ ] **Step 4: Run tests and lint**

Run: `.venv/bin/python -m pytest tests/evo_data/test_msa_worker.py -v && ruff check tools/evo_data/ tests/evo_data/`
Expected: PASS, 0 ruff errors.

- [ ] **Step 5: Commit**

```bash
git add tools/evo_data/msa_worker.py tests/evo_data/test_msa_worker.py
git commit -m "feat(evo-data): add Layer 1 GPU MMseqs2 full-A3M worker"
```

---

### Task 5: Layer 2 Unified CPU Evolutionary Pair Extractor

**Files:**
- Create: `tools/evo_data/pair_extractor.py`
- Test: `tests/evo_data/test_pair_extractor.py`

**Interfaces:**
- Consumes:
  - `tools/evo_data/schemas.py`: `PAIR_SCHEMA`, `DIVERGENCE_BINS`, `MIN_SEQ_LEN`, `MAX_SEQ_LEN`, `MIN_DISTANCE_T`, `MAX_DISTANCE_T`, `MIN_RECIPROCAL_COV`, `MAX_INDEL_LEN`, `MAX_INDEL_FRAC`, `BIT_TRROSETTA`, `BIT_STRUCTURE`, `BIT_UNIREF_EVAL`, `BIT_EVO_VALTEST`, `canonicalize_pair`, `divergence_bin`, `is_valid_protein`, `parse_a3m_text`, `shard_bucket`, `unalign_a3m_seq`.
  - `tools/evo_data/alignment.py`: `align_pair`, `compute_lg_distance`.
  - `tools/evo_data/holdouts.py`: `run_mmseqs_screen`.
- Produces (`tools/evo_data/pair_extractor.py`):
  - `SOURCE_PRESETS: dict[str, SourceBudget]` (`trrosetta`: proposals=1500, cap=1000; `openproteinset`: proposals=300, cap=200; `uniref50_pilot`: proposals=64, cap=128; `uniref50`: proposals=24, cap=128; `uniref50_val`/`uniref50_test`: proposals=64, cap=32).
  - `propose_candidates(a3m_text: str, *, max_proposals: int, rng: random.Random, source: str) -> list[tuple[str, str, str, str, str]]` (returns `(id_a, seq_a, id_b, seq_b, db_source)` after unaligning with lowercase insertions intact, skipping invalid lengths & non-standard AAs, deduplicating identical sequences, stratifying across crude `.a3m` identity buckets `80–99%`, `50–80%`, `20–50%`, combining query-anchored + leaf–leaf pairs).
  - `extract_pairs_from_msa(family_id: str, c30_cluster_id: str, source: str, a3m_text: str, *, max_proposals: int, max_retained: int, seed: int, align_backend: str = "auto") -> list[dict[str, Any]]`
  - `dedup_and_cap_pairs(records: Iterable[dict[str, Any]], *, c30_cap: int, exclude_pair_ids: set[str] | None = None, seed: int = 42) -> list[dict[str, Any]]`
  - `filter_pairs_by_endpoint_hits(pairs: Sequence[dict[str, Any]], hit_seq_ids: set[str], seq_to_id: Mapping[str, str]) -> list[dict[str, Any]]` and `screen_pair_endpoints(pairs: Sequence[dict[str, Any]], holdout_dir: Path, *, mmseqs_bin: Path, threads: int, screen_bit3: bool = True) -> tuple[list[dict[str, Any]], dict[str, int]]`
  - `write_bin_sharded_pairs(pairs: Sequence[dict[str, Any]], out_dir: Path, *, pairs_per_shard: int = 250_000, seed: int = 42) -> dict[str, Any]` (writes `{short,medium,deep}/shard-XXXXX.parquet` in `PAIR_SCHEMA`)
  - CLI `main(argv)` accepting `--source`, `--input-dir`, `--input-format parquet|a3m-dir`, `--holdout-dir`, `--out-dir`, `--exclude-pairs-dir` (repeatable for priority subtraction), `--bit3-split-json` (for `uniref50_val`/`uniref50_test`), `--workers`, `--mmseqs-bin`, `--align-backend`.

- [ ] **Step 1: Write failing tests in `tests/evo_data/test_pair_extractor.py`**

```python
def test_extract_pairs_preserves_insertions_skips_bad_aas_and_filters_fragments() -> None:
    rng = np.random.default_rng(7)
    base = "".join(LG_ALPHABET[i] for i in rng.choice(20, size=120, p=LG_PI))
    # Mutate 18 sites (~15% divergence) + insert 3 aa lowercase in a3m + delete 2 aa
    mut_chars = list(base)
    for pos in range(5, 110, 6):
        mut_chars[pos] = LG_ALPHABET[(LG_ALPHABET.index(mut_chars[pos]) + 1) % 20]
    h1_a3m = "".join(mut_chars[:40]) + "ggs" + "".join(mut_chars[40:70]) + "--" + "".join(mut_chars[72:])
    # Bad homologs: non-standard AA 'X', truncated fragment (cov 0.40), huge 60-aa insertion
    bad_x = "X" + base[1:]
    bad_frag = base[:48] + "-" * 72
    bad_indel = base[:50] + ("g" * 60) + base[50:]
    a3m = f">q0\n{base}\n>h1\n{h1_a3m}\n>bad_x\n{bad_x}\n>bad_frag\n{bad_frag}\n>bad_indel\n{bad_indel}\n"

    pairs = extract_pairs_from_msa(
        "q0", "c30_0", "uniref50", a3m, max_proposals=16, max_retained=16, seed=42, align_backend="biopython"
    )
    assert len(pairs) == 1
    p = pairs[0]
    assert p["n_ins"] + p["n_del"] == 5
    assert 0.01 <= p["distance_t"] <= 2.5
    assert p["max_indel_len"] == 3
    assert p["db_source"] == "uniref30"
    assert apply_cigar(p["seq_a"], p["cigar"], p["seq_b"]).n_sub == p["n_sub"]

def test_extract_pairs_singleton_returns_empty() -> None:
    assert extract_pairs_from_msa("q0", "q0", "uniref50", f">q0\n{'A'*80}\n", max_proposals=16, max_retained=16, seed=42) == []

def test_dedup_priority_subtraction_and_c30_cap() -> None:
    # Build 12 pairs under same c30 across short/medium/deep + 1 duplicate pair_id + 1 excluded pair_id
    recs = []
    for i in range(12):
        t = [0.1, 0.4, 1.2][i % 3]
        recs.append({"pair_id": f"pid_{i:02d}", "c30_cluster_id": "C1", "distance_t": t})
    recs.append({"pair_id": "pid_00", "c30_cluster_id": "C1", "distance_t": 0.1})  # dup
    out = dedup_and_cap_pairs(recs, c30_cap=6, exclude_pair_ids={"pid_01"}, seed=42)
    assert len(out) == 6
    assert "pid_01" not in {r["pair_id"] for r in out}
    # Bin-balanced cap keeps all 3 divergence bins represented
    assert {divergence_bin(r["distance_t"]) for r in out} == {"short", "medium", "deep"}

def test_filter_pairs_by_endpoint_hits_catches_seq_b_only() -> None:
    pairs = [
        {"pair_id": "p1", "seq_a": "AAA", "seq_b": "BBB"},
        {"pair_id": "p2", "seq_a": "AAA", "seq_b": "CCC"},
    ]
    seq_to_id = {"AAA": "u0", "BBB": "u1", "CCC": "u2"}
    kept = filter_pairs_by_endpoint_hits(pairs, {"u1"}, seq_to_id)
    assert [p["pair_id"] for p in kept] == ["p2"]

def test_write_bin_sharded_pairs_roundtrip(tmp_path: Path) -> None:
    # Verify short/medium/deep directory routing and PAIR_SCHEMA compliance
    base = "ACDEFGHIKLMNPQRSTVWY" * 4
    pairs = []
    for i, t in enumerate([0.05, 0.15, 0.35, 0.65, 1.10, 2.10]):
        sb = base[:-1] + LG_ALPHABET[(i + 1) % 20]
        pairs.append({
            "pair_id": f"000000000000000{i}", "seq_a": base, "seq_b": sb,
            "cigar": f"{len(base)-1}=1X", "distance_t": t, "seq_identity": 79/80,
            "n_sub": 1, "n_ins": 0, "n_del": 0, "max_indel_len": 0,
            "family_id": f"f{i}", "c30_cluster_id": f"c{i}", "source": "trrosetta", "db_source": "hhblits",
        })
    summary = write_bin_sharded_pairs(pairs, tmp_path / "pairs_out", pairs_per_shard=10, seed=42)
    assert summary["bins"]["short"]["rows"] == 2
    assert summary["bins"]["medium"]["rows"] == 2
    assert summary["bins"]["deep"]["rows"] == 2
    for b in DIVERGENCE_BINS:
        t_tbl = pq.read_table(tmp_path / "pairs_out" / b / "shard-00000.parquet")
        assert t_tbl.schema.equals(PAIR_SCHEMA)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/evo_data/test_pair_extractor.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `tools/evo_data/pair_extractor.py`**

Implement all functions in **Interfaces** plus `iter_layer1_parquet_msas` (reads `sequence_id`, `msa_a3m`, `msa_depth`, `c30_cluster_id`, `holdout_flags` sequentially per shard), `iter_a3m_dir_msas` (reads `.a3m` / `.a3m.gz` files), multiprocessing extraction pool, `load_pair_ids_from_dirs` (for priority subtraction), and full CLI.

- [ ] **Step 4: Run tests and lint**

Run: `.venv/bin/python -m pytest tests/evo_data/test_pair_extractor.py -v && ruff check tools/evo_data/ tests/evo_data/`
Expected: PASS, 0 ruff errors.

- [ ] **Step 5: Commit**

```bash
git add tools/evo_data/pair_extractor.py tests/evo_data/test_pair_extractor.py
git commit -m "feat(evo-data): add Layer 2 unified evolutionary pair extractor"
```

---

### Task 6: Gate 1 Diagnostic Probe & §9 Verification / HF Card Generator

**Files:**
- Create: `tools/evo_data/gate1_probe.py`
- Create: `tools/evo_data/verify.py`
- Test: `tests/evo_data/test_gate1_and_verify.py`

**Interfaces:**
- Consumes (`tools/evo_data/schemas.py`): `MSA_SCHEMA`, `PAIR_SCHEMA`, `DIVERGENCE_BINS`, `BIT_TRROSETTA`, `BIT_STRUCTURE`, `BIT_UNIREF_EVAL`, `BIT_EVO_VALTEST`, `apply_cigar`, `parse_a3m_text`.
- Produces:
  - In `tools/evo_data/gate1_probe.py`:
    - `sample_gate1_manifest(manifest_dir: Path, uniref_members: Mapping[str, int] | None, out_shard: Path, *, n_queries: int = 10_000, seed: int = 42) -> dict[str, Any]` (draws 10,000 `holdout_flags == 0` queries stratified across length `[50,1022]` vs `[1023,2046]` and `n_members` when available).
    - `compute_gate1_report(u30_msa_pq: Path, full_msa_pq: Path, u30_pairs_dir: Path, full_pairs_dir: Path, hhblits_pairs_dir: Path | None, *, timing: Mapping[str, float], disk_limit_tb: float = 2.5) -> dict[str, Any]` (emits exact dark-cluster rescue rate, deep-pair yield & survival, indel-length histograms `{"1", "2-3", "4-10", "11-50"}`, terminal-gap stats, 35.36M calibrated wall-clock & TB projections, and `recommendation` `"approach_1_early_exit"` vs `"carry_both_to_gate2"`).
  - In `tools/evo_data/verify.py`:
    - `verify_layer1(msa_dir: Path, *, deep_check_shards: int = 20, deep_check_rows: int = 500, require_all_bits: bool = True) -> dict[str, Any]` (raises `AssertionError` on any §9 violation).
    - `verify_layer2(pairs_dir: Path, *, source: str, deep_check_rows: int = 10_000, exclude_pair_ids_dirs: Sequence[Path] = ()) -> dict[str, Any]` (verifies schema, uniqueness, length/distance/indel/bin bounds, CIGAR round-trip, cross-dir disjointness, and adjacent-row length/`distance_t` autocorrelation `|r| < 0.01` when `n >= 2000`).
    - `render_hf_dataset_card(layer: str, summary: Mapping[str, Any]) -> str` (`layer in {"msa", "pairs"}`, outputs valid YAML frontmatter with `configs:` + markdown summary).

- [ ] **Step 1: Write failing tests in `tests/evo_data/test_gate1_and_verify.py`**

```python
def test_verify_layer1_passes_valid_and_catches_stripped_insertions(tmp_path: Path) -> None:
    msa_dir = tmp_path / "msa"
    msa_dir.mkdir()
    q = "A" * 60
    rows = [
        {
            "sequence_id": f"q{i}", "sequence": q,
            "msa_a3m": f">q{i}\n{q}\n>h{i}\n{'A'*30}gg{'C'*30}",
            "msa_depth": 2, "neff": 2.0, "neff_sqrt_l": 2.0 / math.sqrt(60),
            "n_insert_seqs": 1, "n_uniref30_hits": 1, "n_envdb_hits": 0,
            "c30_cluster_id": f"c{i}", "holdout_flags": [0, 1, 2, 4, 8][i % 5],
        }
        for i in range(40)
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=MSA_SCHEMA), msa_dir / "shard-00000.parquet")
    summary = verify_layer1(msa_dir, deep_check_shards=1, deep_check_rows=40, require_all_bits=True)
    assert summary["total_rows"] == 40 and summary["global_duplicates"] == 0

    # Strip all lowercase insertions -> must fail verification
    bad_rows = [{**r, "msa_a3m": f">{r['sequence_id']}\n{q}\n>h\n{'C'*60}", "n_insert_seqs": 0} for r in rows]
    pq.write_table(pa.Table.from_pylist(bad_rows, schema=MSA_SCHEMA), msa_dir / "shard-00000.parquet")
    with pytest.raises(AssertionError, match="insertion"):
        verify_layer1(msa_dir, deep_check_shards=1, deep_check_rows=40, require_all_bits=True)

def test_verify_layer2_passes_valid_and_catches_bad_cigar_or_bin_leak(tmp_path: Path) -> None:
    base = "ACDEFGHIKLMNPQRSTVWY" * 4
    sb = base[:-1] + "A"
    valid_row = {
        "pair_id": "0123456789abcdef", "seq_a": base, "seq_b": sb,
        "cigar": "79=1X", "distance_t": 0.05, "seq_identity": 79 / 80,
        "n_sub": 1, "n_ins": 0, "n_del": 0, "max_indel_len": 0,
        "family_id": "f0", "c30_cluster_id": "c0", "source": "trrosetta", "db_source": "hhblits",
    }
    pdir = tmp_path / "pairs"
    (pdir / "short").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([valid_row], schema=PAIR_SCHEMA), pdir / "short" / "shard-00000.parquet")
    res = verify_layer2(pdir, source="trrosetta", deep_check_rows=10)
    assert res["total_rows"] == 1

    # Wrong divergence bin (0.50 in short/) -> AssertionError
    pq.write_table(pa.Table.from_pylist([{**valid_row, "distance_t": 0.50}], schema=PAIR_SCHEMA), pdir / "short" / "shard-00000.parquet")
    with pytest.raises(AssertionError, match="bin"):
        verify_layer2(pdir, source="trrosetta", deep_check_rows=10)

    # Corrupt CIGAR -> AssertionError
    pq.write_table(pa.Table.from_pylist([{**valid_row, "cigar": "80="}], schema=PAIR_SCHEMA), pdir / "short" / "shard-00000.parquet")
    with pytest.raises((AssertionError, ValueError)):
        verify_layer2(pdir, source="trrosetta", deep_check_rows=10)

def test_compute_gate1_report_early_exit_logic(tmp_path: Path) -> None:
    # u30 has 10 shallow clusters (depth=2); envdb rescues 0/10 -> "approach_1_early_exit"
    # envdb rescues 3/10 (30% >= 10%) with clean deep pairs and projected disk < 2.5 TB -> "carry_both_to_gate2"
    rep_exit = compute_gate1_report(
        _write_synth_msa(tmp_path / "u30.parquet", depths=[2] * 10),
        _write_synth_msa(tmp_path / "full_no_rescue.parquet", depths=[2] * 10),
        _write_synth_pairs(tmp_path / "p_u30", n_deep=2),
        _write_synth_pairs(tmp_path / "p_full_no", n_deep=2),
        None,
        timing={"u30_sec": 100.0, "full_sec": 300.0},
    )
    assert rep_exit["recommendation"] == "approach_1_early_exit"

    rep_carry = compute_gate1_report(
        _write_synth_msa(tmp_path / "u30.parquet", depths=[2] * 10),
        _write_synth_msa(tmp_path / "full_rescue.parquet", depths=[15, 15, 15] + [2] * 7),
        _write_synth_pairs(tmp_path / "p_u30", n_deep=2),
        _write_synth_pairs(tmp_path / "p_full_yes", n_deep=6, family_ids=["q0", "q1", "q2"]),
        None,
        timing={"u30_sec": 100.0, "full_sec": 300.0},
    )
    assert rep_carry["recommendation"] == "carry_both_to_gate2"
    assert rep_carry["dark_cluster_rescue_rate"] == pytest.approx(0.30)

def test_render_hf_dataset_card_configs_yaml() -> None:
    card_msa = render_hf_dataset_card("msa", {"total_rows": 35360000, "num_shards": 354})
    assert "config_name: msa" in card_msa and "msa/shard-*.parquet" in card_msa
    card_pairs = render_hf_dataset_card("pairs", {"sources": ["trrosetta", "openproteinset", "uniref50"]})
    assert "config_name: trrosetta" in card_pairs and "config_name: uniref50_short" in card_pairs
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/evo_data/test_gate1_and_verify.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `tools/evo_data/gate1_probe.py` and `tools/evo_data/verify.py`**

Implement all functions in **Interfaces** plus CLIs (`python -m tools.evo_data.gate1_probe` and `python -m tools.evo_data.verify`).

- [ ] **Step 4: Run full test suite & lint**

Run: `.venv/bin/python -m pytest tests/evo_data/ -v && ruff check tools/evo_data/ tests/evo_data/`
Expected: All tests PASS, 0 ruff errors.

- [ ] **Step 5: Commit**

```bash
git add tools/evo_data/gate1_probe.py tools/evo_data/verify.py tests/evo_data/test_gate1_and_verify.py
git commit -m "feat(evo-data): add Gate 1 probe analyzer, Layer 1/2 verifiers, and HF card renderer"
```

---

### Task 7: `flyloft` Cluster Job Helpers & First-Wave Launch on `coreweave-barcelona`

**Files:**
- Create: `tools/evo_data/cluster_jobs.py`
- Test: `tests/evo_data/test_cluster_jobs.py`

**Interfaces:**
- Consumes: CLI entry points of `tools.evo_data.{holdouts,msa_worker,pair_extractor,gate1_probe,verify}`.
- Produces (`tools/evo_data/cluster_jobs.py`):
  - `build_step0_cmd(corpus_dir: Path, trrosetta_dir: Path, *, threads: int = 32) -> list[str]` (renders exact `flyloft job submit --cluster coreweave-barcelona --tool msa-pairformer@1.0.2` command bundling `tools/evo_data` to download/stage TrRosetta Zenodo `10.5281/zenodo.23315010` + run Step 0a/0b holdout freeze & manifest prep).
  - `build_trrosetta_pairs_cmd(corpus_dir: Path, trrosetta_dir: Path, *, workers: int = 32) -> list[str]` (renders `flyloft job submit --cluster coreweave-barcelona --gpus 0 --tool datascience@1.2.0` installing `parasail` if absent and building + verifying Day-1 `pairs/trrosetta/`).
  - `build_gate1_cmd(corpus_dir: Path, *, include_envdb: bool) -> list[str]` (renders 1× or 8× B200 Gate 1 probe command on the 10k stratified sample).
  - `build_msa_wave_cmds(corpus_dir: Path, shard_ids: Sequence[int], *, shards_per_job: int = 4, include_envdb: bool = False) -> list[dict[str, Any]]` (chunks shard IDs into preemption-safe ~4–6h 8× B200 jobs).

- [ ] **Step 1: Write failing tests in `tests/evo_data/test_cluster_jobs.py`**

```python
def test_build_commands_use_flyloft_and_bundle_tools() -> None:
    cmd0 = build_step0_cmd(Path("/mnt/data/briney/oplm-data/oplm-evo-data"), Path("/mnt/data/trrosetta"))
    assert cmd0[:3] == ["flyloft", "job", "submit"]
    assert "tools/evo_data" in cmd0 and "coreweave-barcelona" in cmd0
    cmd_tr = build_trrosetta_pairs_cmd(Path("/mnt/data/briney/oplm-data/oplm-evo-data"), Path("/mnt/data/trrosetta"))
    assert "--gpus" in cmd_tr and cmd_tr[cmd_tr.index("--gpus") + 1] == "0"
    wave = build_msa_wave_cmds(Path("/mnt/data/briney/oplm-data/oplm-evo-data"), list(range(10)), shards_per_job=4)
    assert [w["shards"] for w in wave] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/evo_data/test_cluster_jobs.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `tools/evo_data/cluster_jobs.py`**

Implement all command builders cleanly (explicitly verifying container paths `/mnt/data/colabfold_db`, `/mnt/data/datasets/plm-training-data/uniref`, `/mnt/data/datasets/plm-training-data/structure-evals/2026-10-12`, and `/mnt/data/briney/oplm-data/oplm-evo-data`).

- [ ] **Step 4: Run full fast test suite + ruff + ty**

Run: `.venv/bin/python -m pytest tests/evo_data/ -v && .venv/bin/python -m pytest tests/test_docs.py -v && ruff check tools/evo_data/ tests/evo_data/ && ty check src/`
Expected: All PASS, 0 lint/type issues.

- [ ] **Step 5: Commit**

```bash
git add tools/evo_data/cluster_jobs.py tests/evo_data/test_cluster_jobs.py
git commit -m "feat(evo-data): add flyloft cluster job builders for Step 0, TrRosetta pilot, and Gate 1/2"
```

- [ ] **Step 6: Cluster Readback & Kickoff (follows `flyloft manual` §4)**

Before submitting the first live `coreweave-barcelona` jobs, check `/mnt/data/briney/oplm-data/oplm-evo-data` write permissions (same `chmod 777` check as `uniref-distillation/`), present the concise `flyloft` direct-job readback (Goal, Data, Compute, Timing, Commands) for:
1. **Step 0a/0b (`evo-step0-holdouts`):** Download TrRosetta Zenodo + freeze Bits 0–3 holdouts + build upfront shuffled 35.36M manifest (~1.5–2h, 2× B200 / 32 CPUs).
2. **Day-1 `pairs/trrosetta/` (`evo-pairs-trrosetta`):** Build & verify ~10–14M TrRosetta train pairs (~1h, 0 GPUs / 32 CPUs) — immediately unblocks Project 2.
3. **Gate 1 Probe (`evo-gate1-u30` & `evo-gate1-full`):** Run 10k stratified UniRef50 MSAs + Layer 2 pair extraction under both `uniref30`-only and `uniref30 + envdb` (~30–60 min, 1 full 8× B200 node) and return `gate1_report.json`.
Once approved, submit via `flyloft job submit` and monitor in the background while brainstorming Project 2.
