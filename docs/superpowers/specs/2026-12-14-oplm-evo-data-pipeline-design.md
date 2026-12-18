# `OPLM.evo` Data Pipeline: Layered UniRef50 MSA & Evolutionary Pair Parquet Dataset

**Date:** 2026-12-14
**Status:** Approved 2026-12-14 (builder-checked).
**Companion work:** Project 2 (`OPLM.evo` Hybrid 1a+1b model architecture, annealing strategies, and eval harness — designed next, consuming the Layer 2 Parquet contract defined here).

---

## 1. Intent & Why

We are building `OPLM.evo`, an encoder-only, clean-room Continuous-Time Markov Chain (CTMC) / Edit-Flow evolutionary variant of OPLM supporting autonomous phylogenetic evolution (Mode 1b), controllable budgeted protein engineering (Mode 1a), and zero-shot substitution + indel variant effect prediction (VEP).

We already built a 34.3M-row UniRef50 1D+2D distillation corpus on `coreweave-barcelona` (`/mnt/data/briney/oplm-data/uniref-distillation/`, 343 shards) with post-`hhfilter` MSAs (`msa/`). Inspection of those distillation MSAs (`sample_msa_shard.parquet`) confirms they cannot train `OPLM.evo` (and are suboptimal as a general-purpose community MSA dataset):

1. `msa-pairformer`'s preprocessor stripped **all lowercase insertion characters** (`has_lower=False`), erasing insertion supervision for `OPLM.evo`.
2. `--query-identity-cap 0.8` removed **all `>80%`-identity homologs**, removing the short-branch ($T \in [0.01, 0.2]$) pairs critical for Mode 1b instantaneous rate calibration and VEP.
3. Post-`hhfilter` capped depth at `256`, dropped sequences with `L > 1022` (1.22M multi-domain UniRef50 clusters that OPLM's 2048 context natively supports), and only screened against `pdb40`/`cameo`/`casp`/`uniref` at `≥70%` sequence identity rather than `≥30%` sequence identity against PEINT's 553 held-out TrRosetta test trees.

Because our existing GPU-accelerated MMseqs2 pipeline (`uniref30_2iter_trim4000`, `/dev/shm`-staged on 8× B200) runs at **~1.38M MSAs/day per 8× B200 node** once `MSAPairformer` and `hhfilter` are removed, we can run a dedicated, clean, two-layer MSA + pair pipeline that:

- **Layer 1 (`uniref50-msa-a3m`):** Produces a complete, Hugging Face–publishable community UniRef50 `.a3m` Parquet dataset preserving lowercase insertions, near-clones, shallow MSAs, real homolog IDs, `c30_cluster_id`, and non-destructive holdout-flag metadata.
- **Layer 2 (`oplm-evo-pairs`):** Runs one unified CPU pair-extraction pipeline across Layer 1 UniRef50 MSAs, TrRosetta's 14,487 HHblits train trees, and OpenProteinSet's ~270k Uniclust30 HHblits MSAs to produce modular, globally shuffled, leakage-screened sharded Parquet datasets directly streamable by `OPLM.evo`.

Before committing 25–75 node-days to a full 35.4M-cluster MSA build, the pipeline is gated by a **two-stage empirical trial** (Gate 1: 30-min data diagnostic on 10k clusters; Gate 2: matched 170M `OPLM.evo` training trial) to determine whether `uniref30_2302` alone (supplemented by TrRosetta + OpenProteinSet HHblits pairs) suffices or whether adding `colabfold_envdb_202108` with fragment filtering justifies its ~3× compute/storage cost.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Two-layer Hugging Face–ready Parquet architecture:**
   - **Layer 1 (`msa/`):** Full-coverage UniRef50 `.a3m` MSAs (`50 ≤ L ≤ 2046`, ~35.36M clusters) in globally shuffled `zstd` Parquet (`pa.large_string`, ~1–2 GB shards, well under HF's 10k file limit), preserving lowercase insertions, near-clones (`≤99%` id), shallow MSAs (`depth ≥ 1`), real homolog headers, `c30_cluster_id`, and non-destructive `holdout_flags`.
   - **Layer 2 (`pairs/`):** Independent per-source, divergence-bin-sharded, globally shuffled, strictly holdout-screened evolutionary pairs `(seq_a, seq_b, cigar, distance_t, ...)` in `zstd` Parquet ready for both HF publication and drop-in streaming by `OPLM.evo` (Project 2), plus held-out `uniref50_val/` and `uniref50_test/` pair splits.
2. **One codebase & schema for both `uniref30`-only and `uniref30 + envdb`:** Controlled via a single `--include-envdb` toggle so Gate 1, Gate 2, and full-scale production execute the exact same pipeline and emit identical schemas.
3. **One unified Layer 2 pair extractor across all sources:** Consumes Layer 1 UniRef50 Parquet, TrRosetta `.a3m` trees (14,487 train families), and OpenProteinSet Uniclust30 `.a3m` (~270k families) with source-specific pair budgets and identical alignment, reciprocal-coverage filtering, LG MLE distance estimation, deduplication, and partner-endpoint holdout exclusion.
4. **Day-1 unblocking of Project 2:** Freezing the holdout reference sets takes minutes; generating `pairs/trrosetta/` takes <1h on CPU and produces ~10–14M drop-in pilot pairs in the exact production schema while Gate 1 / Gate 2 and Layer 1 scale-up run.
5. **Airtight eval holdout hygiene:** Layer 2 training pairs strictly screen **both `seq_a` and `seq_b`** against every held-out benchmark set (PEINT's 553 TrRosetta test exemplars at `≥30%` + test-tree leaves at `≥70%`, OPLM structure evals at `≥30%`, `uniref/{eval,test}` at `≥70%`, and `OPLM.evo`'s reserved UniRef50 val/test clusters at `≥30%`).

### Non-Goals
- **No `OPLM.evo` model, loss, bridge sampler, or trainer code.** Those belong to Project 2.
- **No phylogenetic tree inference (`FastTree`) during training-pair generation.** Pairwise evolutionary distance $T$ is estimated via closed-form pairwise LG MLE directly on aligned pairs.
- **No `MSAPairformer` inference or distillation logits/contacts.** That corpus is already complete.
- **No HF Hub upload execution in this design.** Output directories are laid out HF-ready (with `README.md` dataset-card template and `summary.json`); upload happens separately after verification.
- **No packaging of offline cluster curation scripts inside runtime `src/oplm/` training modules.** Consistent with the `oplm.fold` overhaul (`docs/superpowers/specs/2026-12-05-fold-overhaul-design.md`), runtime `oplm` reads pre-curated Parquet shards only; offline MSA/pair build scripts live under `tools/evo_data/` (*my call, §10*).

### Anti-Goals
- **Destroying insertions or near-clones in Layer 1.** Never run `keep_insertions=False`, `--query-identity-cap 0.8`, or `hhfilter` over Layer 1 MSAs.
- **Deleting held-out families from Layer 1.** Community HF users expect complete UniRef50 coverage; holdout exclusions live in a bitmask column (`holdout_flags`) on Layer 1 and are enforced strictly when materializing Layer 2.
- **Length-sorted or cluster-sorted final Parquet shards.** Both Layer 1 and Layer 2 must be globally shuffled (adjacent-row length autocorrelation `≈ 0`), avoiding correlated batches, straggler spikes, and epoch-boundary loss jumps.
- **Teaching fake terminal deletions from query-clipped `.a3m` ends or fragmented metagenomic ORFs.** Layer 2 must unalign `.a3m` sequences, run symmetric global pairwise alignment, and enforce reciprocal coverage + indel sanity filters.
- **Silent remote-homolog leakage through partner endpoints.** Never skip partner-endpoint holdout screening on `seq_b` in Layer 2.

---

## 3. Constraints & Existing Infrastructure

- **Primary compute cluster (`coreweave-barcelona` via `flyloft`):**
  - 8× NVIDIA B200 (183 GB VRAM/GPU), 128 CPUs, 2.0 TiB RAM, 1,007 GB `/dev/shm` per full node (1-GPU jobs have ~230 GB cgroup RAM limit; only stage DBs to `/dev/shm` when `/dev/shm` free ≥ 350 GB and cgroup RAM ≥ 450 GB, or ≥ 650 GB / 900 GB when staging `envdb` too).
  - Storage volume `/mnt/data` (8 TB DFS): **~2.9 TB free** after the distillation run. Output root: `/mnt/data/briney/oplm-data/oplm-evo-data/` (requires `chmod 777` from login node due to container NFS root-squash).
  - Pre-staged tools & databases on `/mnt/data/colabfold_db/`:
    - Blackwell CUDA 13 MMseqs2-GPU binary (`mmseqs_gpu/bin/mmseqs`, `ae60ef69`)
    - `uniref30_2302_db` (8.14 GB consensus + 216.4 GB `.idx` ≈ **225 GB**)
    - `colabfold_envdb_202108_db` (35.64 GB consensus + 268.1 GB `.idx` ≈ **304 GB**)
  - Input UniRef50 source on `/mnt/data/datasets/plm-training-data/uniref/train/`:
    - 365 globally shuffled Parquet shards, **36,436,440** clusters (`sequence_id`, `sequence`, `subcluster_rep_*`, `member_*`, `n_members`, `n_subclusters`; 0% non-standard AAs; **does not carry `c30_id`** — verified from `probe-uniref-distill-750cfae0`).
    - Length distribution: `L < 50`: 0.87M (2.38%); `50 ≤ L ≤ 1022`: 34.35M (94.30%); `1023 ≤ L ≤ 2046`: ~1.01M (2.78%); `L > 2046`: ~0.20M (0.54%).
  - Pre-staged evals: `/mnt/data/datasets/plm-training-data/structure-evals/2026-10-12/{pdb40,cameo,casp15_16}` and `/mnt/data/datasets/plm-training-data/uniref/{eval,test}.parquet`.
  - Preemption resilience: `coreweave-barcelona` jobs can be preempted around ~7–8h; GPU workers must use atomic micro-batch checkpointing (`.tmp` → `os.replace`) and auto-skip completed batches on requeue, matching `extract_distill_uniref50_worker.py`.
- **Hugging Face dataset constraints:**
  - `< 10,000` files per directory; target **~1–2 GB per Parquet shard**, `10,000` rows/row group, `zstd` compression, `pa.large_string()` for `msa_a3m` (avoids Arrow's 2 GiB 32-bit string offset limit per table).
- **Openness / clean-room hygiene:**
  - Clean-room Python/PyTorch/MMseqs2/parasail code only (Apache-2.0/MIT compatible). Do not copy code from `songlab-cal/peint` or Meta's CC BY-NC `flow_matching` repo. External training datasets: UniRef50 + ColabFoldDB (`CC BY 4.0`), TrRosetta (`MIT`/public academic), OpenProteinSet (`CC BY 4.0`).

---

## 4. Approaches Considered

| Approach | Summary | Compute / Disk (Full Scale) | Trade-offs |
|---|---|---|---|
| **1. `uniref30_2302` Full-A3M + Derived Pairs** *(Recommended baseline)* | Full ~35.36M UniRef50 (`50 ≤ L ≤ 2046`) searched against `uniref30_2302_db` only; deep twilight-zone pairs supplemented by TrRosetta + OpenProteinSet HHblits in Layer 2. | ~25 node-days (~19–22h at 32 nodes); **~0.8–1.1 TB** Layer 1 + ~40–60 GB Layer 2. | Fast (<1 day), comfortable on 2.9 TB free disk, cleaner full-length UniProt sequences (less metagenomic ORF fragmentation). Shallower on dark/viral/environmental families. |
| **2. ColabFold-Full (`uniref30_2302` + `colabfold_envdb_202108`) + Derived Pairs** | Same two-layer architecture searching both staged databases, with per-hit DB tagging and fragment filtering. | ~65–75 node-days (~2.5–3 days at 32 nodes); **~1.5–2.2 TB** Layer 1 (~535 GB `/dev/shm` staging). | Richest community HF MSA dataset and deeper dark-proteome coverage, *but* ~3× slower, tight on `/mnt/data` free disk, and `envdb` carries higher metagenomic fragment/truncation noise for indels. |
| **3. 30%-Clustered Representative Subset (~8–12M Families) First** | Cluster UniRef50 at 30% id first and run Layer 1+2 only on superfamily reps. | ~6–8h at 32 nodes; ~250–350 GB. | Captures most superfamily diversity for Layer 2 cheaply, *but* Layer 1 is not a complete UniRef50 community lookup resource. |

### Chosen Decision: **Approach 1 architecture with `--include-envdb` toggle, gated by a Two-Stage Trial (Gate 1 + Gate 2)**
We build one unified pipeline supporting both Approach 1 (`--include-envdb=false`, default) and Approach 2 (`--include-envdb=true`) under identical Parquet schemas, and defer the full 35.36M-cluster launch until **Gate 1** (10k-cluster MSA diagnostic) and **Gate 2** (matched 170M `OPLM.evo` training comparison across TrRosetta, OpenProteinSet, `uniref30`-only, and `uniref30+envdb`) empirically settle whether `envdb` justifies Approach 2.

---

## 5. Evaluation Holdout Screening Contract (Shared Across Both Layers)

All holdout reference FASTAs are frozen upfront in a fast (~3-minute) **Step 0a (`freeze_holdouts`)** job before any Layer 1 or Layer 2 extraction runs. Every training source (`trrosetta`, `openproteinset`, `uniref50`) screens against this exact frozen holdout bundle.

### Holdout Reference Sets & Thresholds (`uint16` bitmask)
| Bit | Mask | Eval Set | Source | Screen Threshold |
|---|---|---|---|---|
| 0 | `1 << 0` (`1`) | **PEINT TrRosetta Test Trees (553 families)** *(includes the 80 novel-Pfam OOD subset & Historian indel eval trees)* | Zenodo `10.5281/zenodo.23315010` | **User decision (1A):** `≥30%` seq id, `--cov-mode 1 -c 0.5` against the **553 test exemplar queries**, **PLUS** `≥70%` seq id, `--cov-mode 0 -c 0.8` against **all test-tree leaves** (95%-deduped leaf FASTA for fast search) |
| 1 | `1 << 1` (`2`) | **OPLM Structure Evals (`pdb40`, `cameo`, `casp15_16`)** | `/mnt/data/datasets/plm-training-data/structure-evals/2026-10-12/` (~29,965 chains) | `≥30%` seq id, `--cov-mode 1 -c 0.5` *(my call)* |
| 2 | `1 << 2` (`4`) | **OPLM Sequence Evals (`uniref/eval`, `uniref/test`)** | `/mnt/data/datasets/plm-training-data/uniref/{eval,test}.parquet` (2,900 clusters) | `≥70%` seq id, `--cov-mode 0 -c 0.8` (matches OPLM pretraining) |
| 3 | `1 << 3` (`8`) | **`OPLM.evo` Held-Out UniRef50 Val/Test Clusters** *(2,000 clusters: 1,000 `val` + 1,000 `test`, including `L > 1022`)* | Drawn deterministically upfront in Step 0a from `uniref/train/` rows with Bits 0–2 == 0, stratified by `length × n_members` (`[50,512]`, `(512,1022]`, `(1022,2046]` × `n_members ∈ {1, 2..10, >10}`) *(my call)* | `≥30%` seq id, `--cov-mode 1 -c 0.5` against the 2,000 reserved representatives (exact membership also sets Bit 3 on the 2,000 rows themselves, with a companion `val`/`test` ID list so Layer 2 extracts eval pairs only from those exact 2,000 clusters) |

### Key Holdout Policies
- **Engineering benchmark wild-types (User decision 2A):** The ~100–200 engineering test proteins (enzymes, multi-domain chains, antibodies/nanobodies) are drawn exclusively from proteins **already inside Bits 0, 1, and 3** (plus existing held-out antibody evals) — zero extra holdout bit, zero waiting, and zero post-hoc Layer 1 patching.
- **Why `--cov-mode 1 -c 0.5` at `≥30%` id *(my call)*:** `--cov-mode 1` measures coverage of the *eval target* (e.g., a 150-aa single-domain TrRosetta test family), catching 600-aa multi-domain proteins that contain a 35%-identical copy of a held-out domain (which symmetric `--cov-mode 0 -c 0.8` would miss).
- **Mandatory Layer 2 partner-endpoint screening *(my call)*:** Because 2-iter MMseqs2 profile searches (`align -e 10`), `envdb`, and HHblits MSAs (TrRosetta/OPS) routinely pull remote hits at 15–28% id to the query, query-level screening alone cannot stop a remote hit `seq_b` from matching a held-out test protein. Therefore, **every Layer 2 build collects all unique extracted endpoint sequences (`seq_a` ∪ `seq_b`) and runs MMseqs2 (`-s 5.7`) against the frozen Bits 0–3 holdout FASTAs**, dropping any pair where *either* `seq_a` or `seq_b` hits any holdout! (Benchmark runtime: <3 min for TrRosetta, ~25 min for OPS, ~1–1.5h on 128 CPUs for full UniRef50.)
- **ProteinGym (217 DMS subs + 66 DMS indels + clinical):** Not excluded from unsupervised evolutionary pretraining (matches standard zero-shot ProteinGym evaluation for ESM-C, ProGen2/3, DPLM-Evo, and PoET-2; no DMS fitness labels enter training).

---

## 6. Layer 1 Design: Community UniRef50 MSA Parquet (`uniref50-msa-a3m`)

### 6.1 Manifest Prep & Zero-Scratch Global Shuffle (Step 0)
1. **Step 0a (`freeze_holdouts`, ~3 min CPU + ~1.5h MMseqs2 screen on 32–128 CPUs):**
   - Assemble frozen holdout FASTAs for Bits 0, 1, and 2 under `<out>/holdouts/` (`bit0_exemplars.fa`, `bit0_leaves95.fa`, `bit1_struct.fa`, `bit2_uniref.fa`).
   - Load all 365 shards of `/mnt/data/datasets/plm-training-data/uniref/train/` (36,436,440 clusters), filter to **`50 ≤ L ≤ 2046`** and canonical 20 AAs (~**35.36M** rows), deduplicate by `sequence_id`.
   - Screen all ~35.36M reps against Bits 0, 1, and 2 using MMseqs2 (`-s 5.7`).
   - From rows with `Bits 0–2 == 0`, deterministically draw the 2,000 Bit 3 reserved clusters (`seed = 42`, stratified across 3 length bins × 3 `n_members` bins: 1,000 `val` + 1,000 `test`), save `bit3_evo_val.fa` and `bit3_evo_test.fa` (exact IDs in `bit3_split.json`), and run one fast MMseqs2 screen (`35.36M` vs `2,000` targets, ~5 min) to set Bit 3 on every UniRef50 homolog (`≥30%` id, `--cov-mode 1 -c 0.5`). *(Note: this Step 0a freeze takes <2h total and immediately unlocks Day-1 `pairs/trrosetta/` extraction!)*
2. **Upfront global hash-shuffle (Step 0b):**
   - Deterministically partition all ~35.36M rows (retaining ALL rows, flagged or unflagged, for complete HF UniRef50 coverage) into `354` balanced manifest shards (~100k rows/shard; adjustable to `708` × 50k if Gate 1 shows >2.5 GB/shard) via `blake2b(f"{seed}:{sequence_id}") % num_shards`, sorted within each shard by hash digest.
   - Because manifest shards are globally shuffled upfront, Step 1 GPU workers write final `msa/shard-XXXXX.parquet` files directly in manifest order with **zero post-extraction global shuffle scratch** and **zero post-Layer-1 rewrite pass**.

### 6.2 MMseqs2-GPU Worker Architecture (Step 1)
Fork `extract_distill_uniref50_worker.py` (8× B200 full node, 128 CPUs, 2 TiB RAM, 1 TB `/dev/shm`), removing `MSAPairformer` and `hhfilter` entirely:

1. **Shared `/dev/shm` DB staging:** Stage `uniref30_2302_db*` (~225 GB) once into `/dev/shm` (`--db-load-mode 2`, zero-copy mmap shared across 8 workers). When `--include-envdb` is enabled, also stage `colabfold_envdb_202108_db*` (~304 GB; combined ~529 GB, staged when `/dev/shm` free ≥ 650 GB and cgroup RAM ≥ 900 GB, else read `envdb` from `/mnt/data`).
2. **8 persistent GPU workers (`CUDA_VISIBLE_DEVICES=0..7`, 16 CPUs each):**
   - Keep `mmseqs gpuserver` resident on `uniref30_2302_db` (`--max-seqs 2000`, 9.2 GB VRAM). If `--include-envdb`, run a second resident `gpuserver` on `colabfold_envdb_202108_db` (35.6 GB VRAM; combined ~45 GB of 183 GB B200 VRAM).
   - Process assigned manifest shards in **resumable micro-batches of 2,500 rows/GPU** (atomic `.tmp` → `os.replace` checkpoints; skips completed batches on Slurm preemption/requeue).
3. **Tweaked `uniref30_2iter_trim4000_evo` MMseqs2 recipe:**
   Same 2-iter GPU `search` + `result2profile` + `expandaln` + `align` + `filterresult` + `result2msa` pipeline as `extract_distill_uniref50_worker.py`, with **four targeted changes**:
   - `expandaln`: raise `--max-seq-id 0.95` → **`0.99`** (retains 95–99%-id near-clones for short-branch calibration & VEP).
   - `result2msa --msa-format-mode 6`: raise `--max-seq-id 0.95` → **`0.99`**, set `--filter-min-enable 512 --diff 512` (retains up to ~512 diverse sequences stratified across `--qid 0.0,0.2,0.4,0.6,0.8,1.0` bins).
   - **Zero stripping of `.a3m`:** Parse `out.a3m` directly in memory from `/tmp` RAM-disk, **preserving all lowercase insertion characters** and real UniRef100/UniRef30 headers verbatim (query normalized to `>{sequence_id}\n{sequence}`).
   - **Free `c30_cluster_id` assignment *(my call)*:** Read each query's top hit from `res` (the 2-iter search directly against 30%-clustered `uniref30_2302_db`, requiring `fident ≥ 0.30` and aligned query coverage `≥ 0.50` via `convertalis` or alignment columns). Record that `uniref30` cluster representative ID as `c30_cluster_id`; queries with no qualifying hit fall back to their own `sequence_id`. This avoids a fragile multi-day CPU `mmseqs cluster --min-seq-id 0.3` pass over 35.36M sequences while providing exact 30%-id superfamily grouping for Layer 2 capping.
4. **Optional `--include-envdb` branch (Approach 2 / Gate 1 / Gate 2):**
   - Reuse the iteration-2 profile (`prof_res`) from `uniref30` to search `colabfold_envdb_202108_db` (1-iter profile→envdb GPU search + `expandaln --max-seq-id 0.99` + `align --max-accept 4000 --alt-ali 0` + `filterresult` + `result2msa --max-seq-id 0.99 --filter-min-enable 512 --diff 512`).
   - Drop `envdb` hits with aligned query coverage `< 0.50` before archiving (prevents blatantly truncated metagenomic scraps from bloating Layer 1 disk), tag surviving `envdb` headers with `envdb:` prefix, and append behind the `uniref30` hits in `msa_a3m`.
5. **Lightweight per-MSA metadata computed in memory:**
   - `msa_depth` (`≥ 1`), `neff` & `neff_sqrt_l` (80%-id reweighted on uppercase match columns, matching `compute_neff` in `extract_distill_uniref50_worker.py`), `n_insert_seqs` (homologs with ≥1 lowercase insertion), `n_uniref30_hits`, `n_envdb_hits` (`0` in Approach 1).

### 6.3 Layer 1 Canonical Arrow Schema (`MSA_SCHEMA`)
Written directly into `<out>/msa/shard-00000.parquet` … (`10,000` rows/row group, `zstd` level 3):

| Column | Arrow Type | Nullable | Description |
|---|---|---|---|
| `sequence_id` | `pa.string()` | No | Canonical UniRef cluster rep ID from input corpus |
| `sequence` | `pa.string()` | No | Raw uppercase query sequence (`50 ≤ L ≤ 2046`, standard 20 AAs) |
| `msa_a3m` | `pa.large_string()` | No | Full A3M string (`>{id}\n{seq}` records, lowercase insertions and `-` gaps intact) |
| `msa_depth` | `pa.int32()` | No | Number of sequences in `msa_a3m` (including query; `≥ 1`) |
| `neff` | `pa.float32()` | No | 80%-id reweighted effective sequence count (`≥ 1.0`) |
| `neff_sqrt_l` | `pa.float32()` | No | `neff / sqrt(len(sequence))` |
| `n_insert_seqs` | `pa.int32()` | No | Homologs in `msa_a3m` carrying ≥1 lowercase insertion |
| `n_uniref30_hits` | `pa.int32()` | No | Non-query hits from `uniref30_2302_db` |
| `n_envdb_hits` | `pa.int32()` | No | Non-query hits from `colabfold_envdb_202108_db` (`0` in Approach 1) |
| `c30_cluster_id` | `pa.string()` | No | Top qualifying `uniref30_2302` cluster ID (or `sequence_id` fallback if unmapped) |
| `holdout_flags` | `pa.uint16()` | No | Bitmask (§5): `0` = clean for `OPLM.evo` training; non-zero = held-out / contaminated |

---

## 7. Layer 2 Design: Derived `OPLM.evo` Evolutionary Pair Parquet (`oplm-evo-pairs`)

One shared, CPU-only pair-extraction pipeline converts each `.a3m` source independently into **modular, per-source, divergence-bin-sharded Parquet directories**:

```text
<out>/pairs/
├── trrosetta/{short,medium,deep}/shard-XXXXX.parquet           # 14,487 TrRosetta train families
├── openproteinset/{short,medium,deep}/shard-XXXXX.parquet      # ~270k OPS Uniclust30 families
├── uniref50/{short,medium,deep}/shard-XXXXX.parquet            # Full UniRef50 train (or pilot_uniref30 / pilot_full in Gate 2)
├── uniref50_val/{short,medium,deep}/shard-XXXXX.parquet        # Held-out Bit 3 val (1,000 clusters)
└── uniref50_test/{short,medium,deep}/shard-XXXXX.parquet       # Held-out Bit 3 test (1,000 clusters)
```

**Why per-source + divergence-bin directories *(my call)*:**
1. Eliminates cross-source global shuffle barriers — `pairs/trrosetta/` builds independently on Day 1 (<1h CPU), and Gate 2 mixes arms (`trrosetta_only`, `trrosetta + ops + u50_uniref30`, `trrosetta + ops + u50_full`) directly via OPLM's `InterleavedDataset` with zero re-shuffling.
2. **Non-destructive divergence stratification:** Keeps all clean pairs organized into `short` ($T \in [0.01, 0.20]$), `medium` ($T \in (0.20, 0.70]$), and `deep` ($T \in (0.70, 2.50]$), so Project 2 can tune the Mode 1a/1b divergence mix (e.g., `30/40/30` vs. `50/30/20`) at training time via `InterleavedDataset` fractions with zero re-alignment.
3. Maps cleanly to Hugging Face `configs:` (exposing both per-source configs like `uniref50` and bin configs like `uniref50_short`).

### 7.1 Source-Specific Pair Proposal & Superfamily Budgets *(my call)*
Because TrRosetta has 14.5k deep MSAs while UniRef50 has 35.36M MSAs, per-MSA proposal and retention caps are **explicitly source-specific** CLI parameters (avoiding both under-sampling TrRosetta and aligning 2B+ redundant pairs on UniRef50):

| Source | Input MSAs | Proposals / MSA (stratified across rough `.a3m` id bins) | Retention cap | Target Undirected Pairs *(~2× directed transitions)* |
|---|---|---|---|---|
| `trrosetta` | 14,487 train trees | Up to `1,500` (query-anchored + dense leaf–leaf) | `1,000` / family | **~10–14M** *(matches PEINT's ~15M directed scale)* |
| `openproteinset` | ~270k Uniclust30 | Up to `300` (query-anchored + leaf–leaf) | `200` / family | **~30–50M** |
| `uniref50_pilot_*` (Gate 2) | 500k UniRef50 | Up to `64` | `128` / `c30_cluster_id` | **~10–15M** |
| `uniref50` (Full Scale) | ~35.36M UniRef50 | Up to `24` (query-anchored + leaf–leaf) | `64`–`128` / `c30_cluster_id` *(tuned after Gate 1)* | **~150–200M** (~35–50 GB zstd) |
| `uniref50_{val,test}` | 1,000 clusters each (Bit 3 exact IDs) | Up to `64` | `32` / cluster | **~20k–30k** each |

### 7.2 Extraction, Symmetric Alignment, Distance & Screening Pipeline
For each source independently:

1. **Filter eligible MSAs:**
   - For training sources (`trrosetta`, `openproteinset`, `uniref50`): keep only `holdout_flags == 0` and `msa_depth >= 2`.
   - For `uniref50_val` / `uniref50_test`: keep only the exact 1,000 `val` / 1,000 `test` cluster IDs from `bit3_split.json` (which are guaranteed `Bits 0–2 == 0`).
2. **Unalign & clean sequences within each MSA:**
   - Parse every `(seq_id, a3m_seq)` record. Strip `-` and `.` gaps, uppercase all characters (**retaining former lowercase insertions**).
   - Drop sequences with non-standard amino acids or outside **`50 ≤ L ≤ 2046`**. Deduplicate exact identical sequences within the MSA.
3. **Stratified candidate proposal:**
   - Bucket sequences by crude `.a3m` column identity to the query (`80–99%`, `50–80%`, `20–50%`) and propose up to the source's proposal budget combining query-anchored `(query, hit)` and leaf–leaf `(hit_j, hit_k)` pairs.
4. **Symmetric global pairwise alignment (`parasail` / `WFA2`, BLOSUM62, gap open `11`, extend `1`):**
   - Align unaligned `(seq_a, seq_b)` symmetrically (eliminates `.a3m`'s unaligned hit-vs-hit insertion artifact). Emit extended CIGAR (`=`/`X`/`I`/`D`).
5. **Reciprocal-coverage & fragment-noise filters:**
   - **Reciprocal aligned span coverage `≥ 0.80`:** `(len(seq_a) - lead_D - trail_D) / len(seq_a) >= 0.80` and `(len(seq_b) - lead_I - trail_I) / len(seq_b) >= 0.80`.
   - **Indel sanity cap:** reject `max_indel_len > 50` aa OR `(n_ins + n_del) / max(len(seq_a), len(seq_b)) > 0.25`.
   - Require `n_sub + n_ins + n_del >= 1`.
6. **Closed-form pairwise LG MLE evolutionary distance $T$:**
   - Form symmetrized 20×20 match/mismatch counts $\tilde{C} = \frac{1}{2}(C + C^\top)$ over non-gap aligned columns and maximize $\ell(T) = \sum_{a,b} \tilde{C}_{ab} \log [e^{T Q_{\text{LG}}}]_{ab}$ over $T \in [0.005, 3.0]$ via 1D Brent's method using precomputed eigendecomposition of $Q_{\text{LG}}$.
   - Filter to **`0.01 ≤ distance_t ≤ 2.5`**.
7. **Canonical `pair_id`, within-source & priority cross-source deduplication, and `c30` capping:**
   - Canonicalize sequence orientation deterministically (lexicographically smaller sequence as `seq_a`, swapping `I ↔ D` in `cigar` if flipped) so `pair_id = blake2b(f"{seq_a}\t{seq_b}".encode(), digest_size=8).hexdigest()` (**omits `source`** so collisions across sources share the exact same `pair_id`).
   - Deduplicate globally within the source by `pair_id` and apply the source's `c30_cluster_id` retention cap (distributed proportionally across `short`/`medium`/`deep` bins).
   - **Priority cross-source subtraction *(my call)*:** When finalizing `pairs/uniref50/`, drop any `pair_id` already present in `pairs/trrosetta/` or `pairs/openproteinset/` (tiny bloom/hash set of ~40–60M 8-byte hashes ≈ 500 MB RAM; keeps `trrosetta` and `openproteinset` independent while ensuring zero duplicate pairs across sources).
8. **Mandatory Layer 2 partner-endpoint holdout screen (training sources only):**
   - Collect all unique sequences (`seq_a` ∪ `seq_b`) across the source's surviving pairs.
   - Run MMseqs2 (`-s 5.7`) against the frozen Bits 0–3 holdout FASTAs with the exact thresholds in §5 (Bit 0 exemplars@30% + leaves@70%, Bit 1@30%, Bit 2@70%, Bit 3@30%).
   - Drop every pair where *either* `seq_a` or `seq_b` matches any holdout bit.
   - *(For `uniref50_val` / `uniref50_test`, screen endpoints against Bits 0–2 so eval pairs never leak Bits 0–2 either, and verify zero `pair_id` overlap with training sources.)*
9. **Out-of-core global hash shuffle per bin:**
   - Partition each bin (`short`, `medium`, `deep`) into globally shuffled `zstd` Parquet shards (~250k–500k pairs/shard, `10,000` rows/RG) via `blake2b(f"{seed}:{pair_id}")`, verifying adjacent-row length and `distance_t` autocorrelation `|r| < 0.01`.
   - At training time, Project 2's collator randomly flips `(seq_a, seq_b)` (and swaps `I ↔ D`) with `p = 0.5` on the fly for exact bidirectional supervision at half the storage cost.

### 7.3 Layer 2 Canonical Arrow Schema (`PAIR_SCHEMA`)

| Column | Arrow Type | Nullable | Description |
|---|---|---|---|
| `pair_id` | `pa.string()` | No | 16-char blake2b hex of canonical sorted `(seq_a, seq_b)` (source-agnostic) |
| `seq_a` | `pa.string()` | No | Canonical first sequence (`50 ≤ L ≤ 2046`, uppercase canonical 20 AAs, no gaps) |
| `seq_b` | `pa.string()` | No | Canonical second sequence (`50 ≤ L ≤ 2046`, uppercase canonical 20 AAs, no gaps) |
| `cigar` | `pa.string()` | No | Extended CIGAR aligning `seq_a` → `seq_b` using `=` (match), `X` (sub), `I` (insert into `seq_b`), `D` (delete from `seq_a`). Reconstructs `(z_0, z_1)` in $O(L)$; flipping `a ↔ b` swaps `I ↔ D`. |
| `distance_t` | `pa.float32()` | No | Symmetric pairwise LG MLE evolutionary distance (expected subs/site, in `[0.01, 2.5]`) |
| `seq_identity` | `pa.float32()` | No | `n_match / n_aligned_columns` in `(0, 1)` |
| `n_sub` | `pa.int32()` | No | Count of `X` columns |
| `n_ins` | `pa.int32()` | No | Count of `I` columns (`seq_a` gap → `seq_b` residue) |
| `n_del` | `pa.int32()` | No | Count of `D` columns (`seq_a` residue → `seq_b` gap) |
| `max_indel_len` | `pa.int32()` | No | Longest contiguous `I` or `D` run in `cigar` |
| `family_id` | `pa.string()` | No | Source MSA query ID |
| `c30_cluster_id` | `pa.string()` | No | 30%-id superfamily ID (`family_id` for TrRosetta/OPS, top `uniref30` hit for UniRef50) |
| `source` | `pa.string()` | No | `"uniref50"`, `"trrosetta"`, or `"openproteinset"` |
| `db_source` | `pa.string()` | No | `"uniref30"`, `"envdb"`, `"uniref30+envdb"`, or `"hhblits"` |

---

## 8. Two-Gate Validation Protocol (Before Launching Full 35.36M Build)

No 35.36M-cluster GPU wave launches until Gate 1 and Gate 2 empirically select Approach 1 (`--include-envdb=false`) vs. Approach 2 (`--include-envdb=true`).

### Gate 1 — 30-Minute MSA-Recipe Diagnostic Probe (1× B200 + CPU)
- **Sample:** **10,000 stratified UniRef50 clusters** (`holdout_flags == 0`, stratified across `[50, 1022]` vs `[1023, 2046]` and `n_members ∈ {1, 2..10, >10}`).
- **Runs:** Execute Layer 1 worker on the exact same 10,000 queries under (a) `uniref30_2302` only and (b) `uniref30_2302 + colabfold_envdb_202108` (`envdb` hit cov ≥ 0.50). Run Layer 2 pair extraction on both + a 10,000-MSA reference sample from TrRosetta & OpenProteinSet.
- **Metrics in `gate1_report.json`:**
  1. **Dark-cluster rescue rate:** % of queries with `depth < 5` under `uniref30`-only that gain `depth ≥ 10` *and* ≥1 clean `≥80%`-cov pair with `envdb`.
  2. **Clean deep-pair yield ($T \in (0.7, 2.5]$):** reciprocal-coverage + indel-cap survival rate for `uniref30` vs. `envdb` vs. HHblits.
  3. **Indel-length fidelity:** empirical `I`/`D` run-length histograms (1, 2–3, 4–10, 11–50 aa) and terminal-gap rates across `uniref30`, `envdb`, and HHblits.
  4. **Calibrated full-scale cost:** exact measured `seq/s/GPU` and zstd `KB/row` → calibrated 35.36M wall-clock and TB footprint (and whether to use 354 vs. 708 shards).
- **Early-exit rule:** If `envdb` fails to rescue ≥10% of shallow clusters with clean `≥80%`-cov pairs, shows severe indel-length distortion after filtering, or exceeds available `/mnt/data` disk budget, lock **Approach 1** immediately after Gate 1 and skip the `envdb` arm in Gate 2.

### Gate 2 — 170M Training Trial (Data Recipe + Annealing Validation)
Run once Project 2 (`OPLM.evo` model + `EvoTask` + eval harness) is wired up, using pilot Layer 2 directories built with the exact production pipeline:
- `pairs/trrosetta/` (~10–14M pairs; built on Day 1 in <1h CPU, immediately unblocking Project 2).
- `pairs/openproteinset/` (~30–50M pairs; few hours CPU).
- `pairs/uniref50_pilot_uniref30/` (500k stratified UniRef50 clusters, `uniref30`-only, ~1h on 8 × 8× B200 → ~10–15M pairs).
- `pairs/uniref50_pilot_full/` *(if Gate 1 passes `envdb`)*: exact same 500k clusters with `uniref30 + envdb` (~3h on 8 × 8× B200).
- `pairs/uniref50_val/` & `pairs/uniref50_test/` (extracted from the 2,000 Bit 3 clusters once Layer 1 runs on them — takes ~2 min on 1 GPU!).
- **Matched-compute 170M arms** evaluated on our full Tier-1 + Tier-2 eval suite (545 held-out TrRosetta trees including 80 novel-Pfam OOD + Historian indels + `uniref50_val` long-protein bridge loss + ProteinGym DMS subs/indels + engineering Pareto on held-out Bit 0/1/3 WTs):
  1. `trrosetta_only` (apples-to-apples benchmark vs. Berkeley's `PEINT ESM2-150M / ESMC-300M`)
  2. `trrosetta + ops + u50_pilot_uniref30` (Approach 1 proxy)
  3. `trrosetta + ops + u50_pilot_full` (Approach 2 proxy, if Gate 1 passes)
  4. *(Optional)* `u50_pilot_uniref30_only` (isolates HHblits twilight-zone value)
- **Full-scale launch rule:** Select Approach 2 (`--include-envdb`) only if Arm 3 beats Arm 2 clearly on novel-Pfam OOD trees, deep-$t$ foldability, or ProteinGym subs/indels without degrading Historian indel-length realism; otherwise launch the full 35.36M Layer 1 build under **Approach 1**.

---

## 9. Verification & Acceptance Criteria

1. **Layer 1 verification (all shards):**
   - Exact Arrow schema (`MSA_SCHEMA`), zero duplicate `sequence_id`s globally, zero null `msa_a3m`, `msa_depth >= 1`, `neff >= 1.0`, non-empty `c30_cluster_id`.
   - Deep spot check (20+ shards): record 0 matches `>{sequence_id}\n{sequence}`, lowercase insertions present (`frac_with_insertions > 0.3` among multi-seq MSAs), 95–99%-id hits present, adjacent-row length autocorrelation `|r| < 0.01`.
   - Holdout sanity: verify non-zero counts on Bits 0–3 on full-scale builds (and on Step 0a manifest), and confirm zero Bit 0–3 hits among `holdout_flags == 0` rows.
2. **Layer 2 verification (all shards across every source & bin):**
   - Exact Arrow schema (`PAIR_SCHEMA`), zero duplicate `pair_id`s within each source (and zero `uniref50` overlap with `trrosetta`/`openproteinset`), zero non-standard AAs, `50 ≤ len(seq_a), len(seq_b) ≤ 2046`, `0.01 ≤ distance_t ≤ 2.5`, `max_indel_len ≤ 50`, and exact `distance_t` bin boundaries (`short`/`medium`/`deep`).
   - **Holdout purity:** zero training-source endpoints (`seq_a` or `seq_b`) matching Bits 0–3; zero `uniref50_{val,test}` endpoints matching Bits 0–2 or sharing a `pair_id` with any training source.
   - **CIGAR round-trip invariant** on 10,000 sampled rows per source: applying `cigar` to `seq_a` reconstructs `seq_b` with exact match on `=`, mismatch on `X`, insertion on `I`, deletion on `D`, and exact `n_sub`/`n_ins`/`n_del`/`max_indel_len`.
   - **Global shuffle check:** adjacent-row length and `distance_t` autocorrelation `|r| < 0.01` per bin.

---

## 10. Decisions Made & What's Left to the Builder

### User-Confirmed Decisions
- Two-layer HF Parquet architecture: complete community UniRef50 MSA Parquet (Layer 1) + derived `OPLM.evo` pair-training Parquet (Layer 2).
- Two-gate empirical trial (Gate 1 data diagnostic + Gate 2 170M training trial across TrRosetta, OpenProteinSet, `uniref30`-only, and `uniref30+envdb`) gating the full 35.36M build.
- **Bit 0 holdout strictness (1A):** `≥30%` id (`--cov-mode 1 -c 0.5`) against the 553 PEINT TrRosetta test exemplar queries + `≥70%` id (`--cov-mode 0 -c 0.8`) against all test-tree leaves.
- **Engineering benchmark WTs (2A):** Drawn from existing holdouts (Bits 0, 1, 3 + held-out antibody evals); no custom extra holdout bit.

### Designer Calls (marked for user check during approval)
1. **Standalone code location:** Place offline data-build pipeline scripts under `tools/evo_data/` rather than runtime `src/oplm/`.
2. **Layer 1 bounds & depth:** `50 ≤ L ≤ 2046`, `--max-seq-id 0.99`, `--diff 512`, `pa.large_string` `zstd` Parquet (~100k rows/shard, or 50k if Gate 1 exceeds ~2.5 GB/shard), `envdb` hit cov ≥ 0.50 when `--include-envdb` is on.
3. **Free `c30_cluster_id` via `uniref30_2302`:** Derive `c30_cluster_id` from each query's top qualifying `uniref30_2302_db` hit during Step 1 (singleton fallback to `sequence_id`) instead of a multi-day CPU `mmseqs cluster --min-seq-id 0.3` pass.
4. **Bit 3 upfront stratification + emitted eval splits:** Stratify the 2,000 reserved UniRef50 val/test clusters upfront in Step 0a by `length × n_members` (zero post-Layer-1 rewrite) and emit ready-to-use `pairs/uniref50_{val,test}/` splits in Layer 2.
5. **Mandatory Layer 2 partner-endpoint holdout screening:** Screen all unique `seq_a ∪ seq_b` in Layer 2 against frozen Bits 0–3 FASTAs so remote homologs cannot leak across 30%-id superfamily boundaries.
6. **Modular Layer 2 topology & source-specific pair budgets:** Emit independent per-source, non-destructive `{short,medium,deep}` bin directories with source-agnostic `pair_id`, priority cross-source dedup (`trrosetta > openproteinset > uniref50`), and source-specific caps (`trrosetta`: ~10–14M pairs; `openproteinset`: ~30–50M; `uniref50` full: ~150–200M).
7. **Alignment & indel filters:** Symmetric global alignment (`parasail`/`WFA2`, BLOSUM62, open 11, extend 1), `≥80%` reciprocal span coverage, `max_indel_len ≤ 50`, total indel fraction `≤ 0.25`, extended CIGAR (`=`/`X`/`I`/`D`), closed-form LG MLE `distance_t ∈ [0.01, 2.5]`, single canonical orientation (flipped on the fly in Project 2's collator).

### Left to the Builder
- Choice of exact SIMD alignment package (`parasail` vs. `pywfa`/`WFA2`) and multiprocessing layout for CPU pair extraction.
- Exact `flyloft` job chunking (e.g., 2 vs. 4 shards per 8× B200 job to stay well under the ~7–8h preemption window), `.work/` checkpoint layout, and monitoring/auto-resume helper script.
- Source acquisition plumbing for TrRosetta (`gjoni/trRosetta` + Zenodo `10.5281/zenodo.23315010`) and OpenProteinSet (`s3://openfold` or existing cluster cache).
- HF dataset card (`README.md` with `configs:` YAML block) for publishing `uniref50-msa-a3m` and `oplm-evo-pairs`.
