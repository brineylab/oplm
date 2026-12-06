# Data

How OPLM's training and evaluation data are defined, and how sequences (and
structures, variants, labeled datasets) become model-ready batches. Code lives
under `src/oplm/data/`. For the `data.*` field reference, see
[config.md](config.md).

## Training data

The training set is two UniRef-derived sequence sets, mixed by rows:

- **uniref70**: UniRef90 release 2026_03 clustered at 70% identity, one row per cluster,
  75.7M train rows, about 27.5B tokens. Built by `oplm data uniref70` (see
  *How the training set was built*).
- **deepclust70**: the deep-clustered 70% identity set, 5.35B rows, about 721B tokens.

The mix is set in `data.train` of [`configs/scaling.yaml`](../configs/scaling.yaml):
uniref70 `fraction: 0.05` and deepclust70 `fraction: 0.95`. Fractions are **rows**,
not tokens, because the loader samples a source per row. Sequences differ in length
between the two sets, so the token share is not the row share.

That is the **stable-phase** mix: 0.05 rows of uniref70, about 12% of tokens. The **decay**
(anneal) branch changes it (#58, #78):

| source | token share | rows (1/35 proxy) |
| --- | --: | --: |
| uniref70, `sample_members: true` | 25% | 0.109678 |
| antibody (unpaired) | 1.5% | 0.020676 |
| deepclust70 | the rest | 0.869646 |

In the 1/35 overfit proxy, contact P@L was flat from 12% to 50% uniref70 tokens and dipped at
65%; more uniref70 only traded uniref70 held-out CE against deepclust70's. The rows come from the
proxy's sources; recompute them for the antibody set the production anneal uses.

> **Pending:** the antibody training set for the anneal and its rows (waiting on #121).

Rows to tokens: `tokens = rows x mean tokens per row`, with the mean taken per source.

| source | rows | tokens | mean tokens per row |
| --- | --: | --: | --: |
| uniref70 | 75.7M | about 27.5B | about 363 |
| deepclust70 | 5.35B | about 721B | about 135 |

uniref70 tokens come from `uniref70/summary.json` (`stages.write.train`), before
truncation. The tokenizer adds `<cls>` and `<eos>` to each sequence, so a row is its
residues plus 2 tokens:

- **Phase 1** (representatives): `27,363,613,505 residues / 75,718,236 rows` = 361.4
  residues, so about 363.4 tokens per row and `27,363,613,505 + 2 x 75,718,236` =
  27,515,049,977 tokens per epoch.
- **Phase 2** (`sample_members: true`): each row serves one member, drawn uniformly
  within its cluster. The expected member length per row is 361.5 residues (measured
  over the train shards; not in `summary.json`), so about 363.5 tokens per row and
  about 27.5B tokens per epoch, the same as phase 1. The member-weighted mean,
  `45,532,832,579 member residues / 121,461,869 members` = 374.9 residues, is higher,
  but it weights each cluster by its size, and the loader draws per cluster.

deepclust70: `710,712,957,639 residues / 5,353,896,515 rows` = 132.7 residues, so about
134.7 tokens per row and `710,712,957,639 + 2 x 5,353,896,515` = 721,420,750,669 tokens
per epoch. The residue count is not in a build record: it was summed over the
pre-reshard shards (same row stream; the first 10M rows' `(sequence_id, sequence)`
sha256 matches the published shards) plus the 46,856,178 residues of the returned
held-out reps.

With 0.05 / 0.95 as row fractions, `0.05 x 363 / (0.05 x 363 + 0.95 x 135)` is about
12% of tokens from uniref70. One epoch of the natural mix (every row of both sources
once) is about 749B tokens (27.5B + 721B), which is `749B / 4,194,304 tokens per step`,
about 179k steps at 4M tokens per step (`train.tokens_per_step`).

## Download the exact training set

Published at [`brineylab/oplm-sequence-data`](https://huggingface.co/datasets/brineylab/oplm-sequence-data)
under tag `2026-11-04` (commit `f903cd98`), about 504 GB. The tag pins the exact files the
production runs train on. Check downloads against `manifest.parquet`.

```bash
# everything
hf download brineylab/oplm-sequence-data --repo-type dataset --revision 2026-11-04 \
    --local-dir $OPLM_DATA/hf/oplm-sequence-data
# held-out sets only
hf download brineylab/oplm-sequence-data --repo-type dataset --revision 2026-11-04 \
    --include "*/eval_*" --include "*/test_*" --local-dir $OPLM_DATA/hf/oplm-sequence-data
```

Publishing: `hf upload-large-folder brineylab/oplm-sequence-data <folder> --repo-type
dataset --num-workers 4`. With the default worker count the upload hits the Hub's API
limit (1,000 requests per 5 minutes) and exits; it resumes when re-run.

The dataset folder (`$OPLM_DATA/hf/oplm-sequence-data/`) holds both sources. Its dataset
card (`README.md`) has the rebuild commands; `manifest.parquet` (one row per file: path,
rows, bytes, sha256; written by `oplm data manifest`) sits beside it.

```
oplm-sequence-data/
  README.md
  manifest.parquet
  uniref70/
    summary.json                 # build record: every uniref70 number below
    train/shard-00000.parquet    # 758 shards, 100,000 rows each (the last has 18,236)
    eval_singletons.parquet      # 5,000 held-out clusters with 1 member
    eval_gte2.parquet            # 5,000 held-out clusters with 2+ members
    test_singletons.parquet      # 5,000
    test_gte2.parquet            # 5,000
  deepclust70/
    train/summary.json           # re-cut record
    train/shard-00000.parquet    # 5,354 shards, 1,000,000 rows each (the last has 896,515)
    heldout.json                 # eval/test screen record
    returned.json                # record of unused held-out reps returned to train/
    eval_singletons.parquet      # 5,000 held-out singleton-cluster reps
    eval_gte2.parquet            # 5,000 held-out reps of 2+-member clusters
    test_singletons.parquet      # 5,000
    test_gte2.parquet            # 5,000
```

uniref70 rows have `sequence_id`, `sequence` (the representative), `member_ids` and
`member_sequences`; deepclust70 rows have `sequence_id` and `sequence`. See
*Dataset formats*. Training reads only the two `train/` folders.

## How the training set was built

Provenance for the methods section: every value is copied from the build artifact
named beside it. uniref70 values come from `uniref70/summary.json` unless another
artifact is named; deepclust70 re-cut values come from `deepclust70/train/summary.json`.

uniref70 was built by `oplm data uniref70` (oplm 0.4.1.dev252+ga400dfede; MMseqs2
18.8cc5c), seed 0, 32 threads. Clustering ran 2026-10-30 at commit `ea4b33a`; the eval
screen ran at `e6f331c` and the write at `a400dfe`; output written 2026-11-01. The
`oplm_version` in `summary.json` was corrected by hand: the editable install's metadata
was stale (`summary.json`, `oplm_version_note`). Design and rationale:
`docs/superpowers/specs/2026-10-30-sequence-pretraining-dataset-design.md`.

### Primary sources

| source | origin | obtained | version, size, checksum |
|---|---|---|---|
| UniRef90 | `https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref90/uniref90.fasta.gz` | 2026-10-30, 19:31:50–19:54:09 UTC | release 2026_03 (02-Sep-2026), 121,494,192 clusters; 32,107,879,019 bytes; sha256 `f6fa665e27d14fa3dadcff39df6db0052f125ffcf40ba7806f0863c1f262b8dc`; CC BY 4.0 (UniProt Consortium) |
| DeepClust | `DeepClustParquet` from <https://objectstore.hpccloud.mpcdf.mpg.de/deepclust/index.html> ([file guide](https://github.com/bbuchfink/diamond/wiki/DeepClust-data-files)) | August 2026 (exact date not recorded) | archive dated 2024-04-12 on the server; no license stated (a compilation of public databases, each under its own terms) |
| deepclust70 | the shuffled deepclust70 copy, 10,708 shards (`source_shards`) | 2026-10-20 (shuffled copy) | 5,353,586,520 rows |

UniRef90 values are from `$OPLM_DATA/uniref90/SOURCES.txt`, `SHA256SUMS`,
`download_started_utc.txt`, `download_finished_utc.txt` and `uniref90.release_note`.
`summary.json` records the same input sha256 (`input_sha256`).

deepclust70 was built by the maintainers from DeepClust (Buchfink et al., *Nature Methods*
23, 724–727 (2026), doi:10.1038/s41592-026-03030-z), the sequence set behind DIAMOND
DeepClust. The `DeepClustParquet` files on the server have not changed since then.

### Filtering

uniref70: none beyond UniRef's own. Every UniRef90 2026_03 entry is in exactly one
uniref70 cluster: 121,494,192 sequences in (`uniref90_sequences_in`), 121,494,192 member
rows out (train 121,461,869 + eval 16,119 + test 16,204). No length, residue or
taxonomy filter is applied.

deepclust70: DeepClust ships a deduplicated FASTA (about 19B sequences). Before
clustering, every terminal stop codon (a trailing `*`) was removed; internal `*` were
left as they are. No length, residue or taxonomy filter was applied. The result was
converted to a DIAMOND database (`deepclust_dedup-19B.dmnd`).
Internal `*` survive into the shards (18,283 of 1,000,000 rows in `shard-01234`) and
tokenize to `<unk>`.

### Clustering

uniref70: the UniRef90 sequences were clustered with MMseqs2 18.8cc5c `easy-linclust`:

```
mmseqs easy-linclust uniref90.fasta.gz <prefix> <tmp> \
  --min-seq-id 0.7 -c 0.8 --cov-mode 0 --dbtype 1 --threads 32 --split-memory-limit 80G
```

`-c 0.8 --cov-mode 0` follows UniRef's own rule (members overlap the seed by at least
80%). `--dbtype 1` forces amino-acid input. The run took 2,473 s. It ran through
`oplm.data.build.uniref70.cluster_uniref90` at commit `ea4b33a`, not through the full
CLI, so its `summary.json` entry was written by hand from that run's record
(`cluster.manual.json`; `stages.cluster.note`).

A cluster's representative is the sequence MMseqs2 picks as the cluster center; its
members are the UniRef90 entries assigned to it, representative included. Result:
75,738,236 clusters (`clusters_out`).

Members per train cluster (`stages.write.train.members_per_cluster`): min 1, median 1,
mean 1.604, max 2,370.

| members | 1 | 2–3 | 4–7 | 8–15 | 16–31 | 32–63 | 64–127 | 128–255 | 256–511 | 512–1023 | 1024–2047 | 2048–4095 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| clusters | 60,298,749 | 11,193,570 | 3,011,528 | 842,621 | 262,141 | 80,833 | 22,036 | 5,458 | 1,128 | 153 | 17 | 2 |

deepclust70: one round of DIAMOND v2.2.5.185 `linclust` over the deduplicated DeepClust
sequences (`deepclust_dedup-19B.dmnd`), at about 70% identity with 90% member coverage:

```
diamond linclust -d deepclust_dedup-19B.dmnd -o deepclust70_memcov90.tsv \
  --reps deepclust70_memcov90_reps.fasta --approx-id 70 --member-cover 90 \
  -p 256 -M 800G -t <tmp> --log
```

The rows are the cluster representatives (`--reps`), one sequence per row. Members are
not kept.

### Shuffling

uniref70 was shuffled once, before the eval split, by a seeded out-of-core shuffle
(`shuffle_clusters`; `stages.shuffle.params`: seed 0, 512 buckets). Pass 1 sends each
cluster to a uniformly random bucket (`numpy.random.default_rng(0)`); pass 2 permutes
each bucket `b` with `default_rng([0, b])`. The buckets, in order, are the shuffled
order. It shuffled 75,738,236 clusters (121,494,192 members) in 2,645 s. Eval and test
candidates are drawn in this order, and train is written in it, so shard and row order
carry no cluster order.

deepclust70 was shuffled globally across shards, and the published copy is the
shuffled one. See *Why the data is shuffled* below. The re-cut to 1,000,000-row shards
(`oplm data reshard`) kept every row and the global row order: the sha256 of the
`(sequence_id, sequence)` stream is
`dbf6da39210da1dbbe1f1e63794d91f0b94debbe30a556ccca56e612220a44a4` before and after
(`sha256_in`, `sha256_out`), over 5,353,586,520 rows from 10,708 source shards.
The 309,995 unused held-out reps returned afterwards (see *Held-out sequences*) were
shuffled into the last shard only, so every other shard is unchanged.

The cluster representatives were randomly shuffled across shards (seed 0) before
sharding. The shuffle script was not kept with the dataset, so treat the published shard
order, not a replay, as the reference: it is the order the training runs read.

deepclust70's held-out files are random draws of representatives from singleton clusters
(`*_singletons`) and from clusters with 2+ members (`*_gte2`), made when deepclust70 was
built.

### Final counts

| file | rows (clusters) | member rows | representative residues | member residues |
|---|--:|--:|--:|--:|
| `uniref70/train/` | 75,718,236 | 121,461,869 | 27,363,613,505 | 45,532,832,579 |
| `uniref70/eval_singletons.parquet` | 5,000 | 5,000 | 1,749,551 | 1,749,551 |
| `uniref70/eval_gte2.parquet` | 5,000 | 11,119 | 1,973,383 | 4,469,677 |
| `uniref70/test_singletons.parquet` | 5,000 | 5,000 | 1,701,713 | 1,701,713 |
| `uniref70/test_gte2.parquet` | 5,000 | 11,204 | 1,891,172 | 4,295,018 |
| `deepclust70/train/` | 5,353,896,515 | | 710,712,957,639 | |
| `deepclust70/eval_singletons.parquet` | 5,000 | | 486,576 | |
| `deepclust70/eval_gte2.parquet` | 5,000 | | 887,835 | |
| `deepclust70/test_singletons.parquet` | 5,000 | | 488,725 | |
| `deepclust70/test_gte2.parquet` | 5,000 | | 877,340 | |

uniref70 train is 758 shards of 100,000 rows (`stages.write`: row groups of 10,000,
zstd). deepclust70 train is 5,354 shards of 1,000,000 rows (zstd; the last has 896,515). deepclust70 row counts
are read from the parquet metadata; its held-out files are screened (see *Held-out
sequences*). Tokens per
source are in *Training data* above.

## Evaluation data

### Held-out sequences

`oplm data uniref70` writes the held-out clusters as `eval_singletons.parquet` and
`eval_gte2.parquet` (and `test_*` likewise), split by whether the cluster has one member.
The held-out sequence evals are `uniref70_singletons` and `uniref70_gte2` (`type: sequence`),
configured under `data.eval` in [`configs/scaling.yaml`](../configs/scaling.yaml). They are
scored by masked-LM loss with deterministic masking on the representatives (see
*Deterministic eval masking*). For `data.eval` fields, see [evaluation.md](evaluation.md),
*`data.eval` schema*.

**Selection** (`select_eval`; values from `uniref70/summary.json`, `parameters` and
`stages.screen`). Walking the shuffled order, the first 250,000 singleton clusters and
the first 250,000 gte2 clusters are candidates. Every member of every candidate is
searched with MMseqs2 18.8cc5c against deepclust70 `train/` and against every member of
every other uniref70 cluster (a candidate's hits against its own cluster don't count;
hits against other candidates do):

```
--min-seq-id 0.7 -c 0.8 --cov-mode 0 -s 1 --max-seqs 100000 -e 1e6
```

These are the clustering thresholds. `-s 1` is the cheapest prefilter: hits at ≥ 70%
identity share many exact k-mers, so it still finds nearly all of them (`-s 4` was
projected at about 2 days over deepclust70). `--max-seqs` and `-e` are set so identity
and coverage alone decide a hit. A candidate with any hit is dropped. Within each stratum
the first 5,000 survivors, in shuffled order, are eval and the next 5,000 are test.
Eval and test are disjoint and are not in `train/`; candidates not chosen go back into
`train/` at their shuffled position.

| stratum | candidates | hits | survivors | survival |
|---|--:|--:|--:|--:|
| singletons | 250,000 | 185,247 | 64,753 | 25.9% |
| gte2 | 250,000 | 239,168 | 10,832 | 4.3% |
| total | 500,000 | 424,415 | 75,585 | 15.1% |

Of the 500,000 candidates, 412,231 hit deepclust70 and 214,223 hit another uniref70
cluster (a candidate can hit both).

The build stops if a stratum's survival is under 5%, because the survivors are then a
narrow slice. gte2 tripped it. On 2026-11-01 the user chose to use the survivors anyway,
since 10,832 is enough for 5,000 eval and 5,000 test, and reran with
`--min-survival 0.04` (commit `a400dfe`). So the gte2 eval and test sets come from the
4.3% of multi-member clusters with no ≥ 70%-identity relative anywhere in training. They
are a narrower slice than a random gte2 draw: clusters with a close relative elsewhere
in training are excluded. A bigger pool would not help: the pool is a uniform draw from the
stratum, so 4.3% estimates the share of all gte2 clusters with no relative, and more
candidates give more survivors at the same rate and of the same kind.

The old `uniref70/eval.parquet` is dropped: its provenance is unknown and it is not
published. Loss on the new evals is not comparable with earlier runs' curves.

**deepclust70 held-out** (`oplm data deepclust70-heldout`; values from
`deepclust70/heldout.json`). deepclust70's original held-out files (15,000 eval and
150,000 test representatives per stratum) were never screened against uniref70. They
are now screened the same way: every representative is searched with the arguments
above against deepclust70 `train/` and against every uniref70 `train/` member. Per
stratum the pool is the old eval file then the old test file, in file order. The first
5,000 survivors are eval and the next 5,000 test.

| stratum | candidates | hits | survivors | survival |
|---|--:|--:|--:|--:|
| singletons | 165,000 | 49,721 | 115,279 | 69.9% |
| gte2 | 165,000 | 75,316 | 89,684 | 54.4% |
| total | 330,000 | 125,037 | 204,963 | 62.1% |

Of the 330,000 candidates, 122,696 hit deepclust70 and 13,461 hit a uniref70 member (a
candidate can hit both).

```
oplm data deepclust70-heldout <original held-out dir> <out>/deepclust70 \
  --deepclust70 <out>/deepclust70/train --uniref70 <out>/uniref70/train \
  --workdir <work> --threads 32
```

**Returning unused deepclust70 held-out reps** (`oplm data deepclust70-return`; values
from `deepclust70/returned.json`). The other 310,000 candidates (hits and unused
survivors alike) go back to deepclust70 `train/`. They were never in it, so first each
is searched with the same arguments against every eval/test sequence: deepclust70's 20,000
and every member of uniref70's 20,000 eval/test clusters. The uniref70 eval/test screen
ran against `train/` without them, so this closes that gap. 5 candidates hit a uniref70
eval/test member (none hit deepclust70's) and are left out of the dataset. The other
309,995 (154,998 singletons, 154,997 gte2) are concatenated with the last `train/`
shard, `shard-05353.parquet` (586,520 rows → 896,515), and that shard is shuffled with
`default_rng(0)`. Every other shard is unchanged. Run at commit `fa6d689` (2026-11-04).

```
oplm data deepclust70-return <original held-out dir> <out>/deepclust70 \
  --uniref70 <out>/uniref70 --workdir <work> --threads 32 --seed 0
```

### Antibody sequences

The antibody train sources and held-out sets are the Hugging Face dataset
[`brineylab/oplm-antibody-sequences`](https://huggingface.co/datasets/brineylab/oplm-antibody-sequences),
tag [`v2.0.0`](https://huggingface.co/datasets/brineylab/oplm-antibody-sequences/tree/v2.0.0),
built from AntiRef v2022.12.14. Its README is the home for the files, columns, recipe and
caveats. v2.0.0 adds a heavy-chain CDR3-identity holdout (`eval_cdrh3`, `test_cdrh3`: no CDR3
left in train is 85% identical to a held-out one) and four screened train sets,
`antiref{90,92,94,96}/train`, read with `sample_members: true`; train results are not
comparable with `v1.0.0`'s. `eval_cdrh3.parquet`, `eval_singletons.parquet` and
`eval_gte2.parquet` are the `antibody_cdrh3`, `antibody_singletons` and `antibody_gte2` evals
(`type: antibody_cdr3`, see [evaluation.md](evaluation.md), *antibody_cdr3*) in
[`configs/scaling.yaml`](../configs/scaling.yaml); read `antibody_cdrh3`'s `*_heavy` metrics.
About 60 per million train rows hold a literal lowercase `nan` inside the sequence, which
tokenizes to `<unk>`. The held-out files have none.

### Structure evaluation sets

Provenance for the methods section: every value is copied from the build artifact
named beside it.

Sets: `casp15_16`, `cameo`, `pdb40`, and the seed-42 subsets `cameo_256`, `pdb40_2048`
and `pdb40_256`. They were built with the historical `oplm fold eval-sets` tool
([`build.py` at `c0b5f08`](https://github.com/brineylab/oplm/blob/c0b5f08/src/oplm/fold/evalsets/build.py))
and published as the Hugging Face dataset
[`brineylab/oplm-structure-evals`](https://huggingface.co/datasets/brineylab/oplm-structure-evals).
They are scored by the `structure` eval type (see *Scoring* below).

Built 2026-10-27 at commit [`c0b5f08`](https://github.com/brineylab/oplm/blob/c0b5f08/src/oplm/fold/evalsets/build.py)
(oplm 0.4.1.dev180+gc0b5f08aa; MMseqs2 18.8cc5c, installed from bioconda). Output: `$OPLM_DATA/hf/structure-evals/2026-10-12/`,
with a `README.md`, `summary.json` (per-stage counts) and `manifest.parquet` (one row per
structure, with its sha256). Design and rationale:
`docs/superpowers/specs/2026-10-27-structure-eval-sets-design.md`.

#### Sources

| source | origin | obtained | version, size, checksum |
|---|---|---|---|
| wwPDB mmCIF archive | `rsync.rcsb.org::ftp_data/structures/divided/mmCIF/` (port 33444) | 2026-10-12, 13:10–16:49 UTC | snapshot 2026-10-12; 260,626 entries, 92.3 GB |
| Chemical Component Dictionary | `files.wwpdb.org` `components.cif.gz` | 2026-10-12 | 51,389 components; sha256 `405da7e5d06527d45292db9400378d9788c024830cad4e3b43890b6c6a0dd4c3` |
| Preprocessed PDB (fold dataset) | historical `oplm fold preprocess`, code [`e0ea2fd`](https://github.com/brineylab/oplm/blob/e0ea2fd/src/oplm/fold/data/dataset.py) (PR #34) | 2026-10-12 | 1,080,220 chains; HF `brineylab/oplmfold-training-data`, tag `wwpdb-2026-10-12` |
| CAMEO target list | CAMEO one-year exports: Wayback capture (2023-08-07) of `to_date=2022-01-15`, and the Biodataset4AI mirror of `to_date=2022-12-31` (CAMEO's archive returned HTTP 503) | 2026-10-12 | 755 chains, weekly releases 2021-10-02 .. 2022-09-24 |
| CASP15 domain targets | `predictioncenter.org/download_area/CASP15/targets/casp15.targets.TS-domains.public_12.20.2022.tar.gz` | 2026-10-27, 08:36 UTC | sha256 `ac159c284a1506b460143ef6e22832272c5da1b4078fdb5fec8292b373b6239b` |
| CASP15 target sequences | `predictioncenter.org/download_area/CASP15/sequences/casp15.seq.txt` | 2026-10-27, 08:36 UTC | sha256 `84dd04c1fda2a550af73e77ad25be94da23f16bd7ff6632f2c22c1978b9ee0a5` |
| CASP16 domain targets | `predictioncenter.org/download_area/CASP16/targets/casp16.targets_monomer_trimmed2domains.tgz` | 2026-10-27, 08:36 UTC | sha256 `30e6bf992baed08695ebebe481711adea867b483015d30e18d170a0eee66ceb9` |
| CASP16 target sequences | `predictioncenter.org/download_area/CASP16/sequences/casp16.T1.seq.txt` | 2026-10-27, 08:36 UTC | sha256 `77d0b5c4ffda52ca1be7563a92eabae7ca59a3aab814e79a377ddd962783e286` |
| CASP domain classifications | `predictioncenter.org/casp15/domains_summary.cgi`, `/casp16/domains_summary.cgi` (saved HTML in `sources/`) | 2026-10-27, 15:28 UTC | CASP15 labels domains FM, FM/TBM, TBM-hard or TBM-easy (sha256 `2b8b37076a310e500dd6619b357323f6a56bb01946e44cccc63b15ed9ba3067f`); CASP16 gives a difficulty label (easy, medium or hard), not FM/TBM (sha256 `023a1a0e2dc05dceea93bfaba039a8ec497c60e5a477e5b72fa78bb0466b49c1`). Neither is used for filtering |

#### Processing

1. **Structure parsing** (the preprocessed PDB). gemmi mmCIF parsing of L-peptide polymer
   entities in the asymmetric unit; first model; highest-occupancy alternate location per
   atom; hydrogens removed. Non-standard residues are mapped to their CCD parent when the
   component is a non-D peptide, otherwise to unknown. Entries with resolution > 9 Å and
   chains with fewer than 4 resolved residues are dropped. Each chain keeps its full entity
   sequence, with a per-atom resolved mask.
2. **Input convention.** Each structure is one chain. The model receives the full sequence:
   the deposited entity sequence (CAMEO, PDB40) or the full target sequence (CASP).
   Residues without coordinates stay in the sequence and are not scored: any residue pair
   that involves one is excluded from evaluation.
3. **Quality filter** (CAMEO, PDB40): X-ray diffraction at ≤ 2.5 Å or cryo-EM at ≤ 3.0 Å;
   NMR structures are excluded.
4. **Curation rules** (all sets). Only the 20 standard amino acids. Full-sequence length
   50–1024 (CASP, PDB40) or 50–512 (CAMEO). At least 70% of residues with backbone N, Cα and
   C (CAMEO, PDB40). At least L/5 long-range contacts, where L is the number of modeled
   residues and a contact is virtual Cβ–Cβ < 8 Å with sequence separation ≥ 24.
5. **CASP15 and CASP16.** Official domain-trimmed target coordinates. Combined
   (multi-domain) evaluation units are excluded. CASP16 phase-2 copies (`T2xxx`) and
   monomer-file aliases (`T0xxx`) are mapped to their `T1xxx` target. For versioned targets,
   the lowest version is kept. One structure per (target, domain), with only that domain's
   residues carrying coordinates.
6. **CAMEO.** The listed chains that pass the quality filter and the curation rules.
7. **PDB40.** The 175,496 distinct protein entity sequences of length ≥ 30 in the snapshot were
   clustered with MMseqs2 (`mmseqs easy-cluster --min-seq-id 0.4 -c 0.8 --cov-mode 0 -s 7.5
   --dbtype 1`; `--dbtype 1` forces amino-acid input, because without it MMseqs2 guessed
   nucleotide from the sorted FASTA's leading poly-A sequences) into 49,986 clusters. For each
   cluster, candidate chains passing the quality filter, the length range, the standard-residue
   rule and a screen of at least 70% resolved residues were ranked by resolution, then resolved
   fraction, then entry and chain id. Up to five candidates were tried in that order; the first
   passing the curation rules became the cluster's representative.
8. **Subsets.** Seed-42 random subsets of chains ≤ 512 residues: `cameo_256`, `pdb40_2048`
   and `pdb40_256`, with `pdb40_256` contained in `pdb40_2048`.
9. **Scoring** (the `structure` eval type). Unsupervised contact precision from the model's
   categorical Jacobian (20 single-substitution forward passes per residue of the full input
   sequence; centered, symmetrized, APC-corrected), reported as precision at L, L/2 and L/5 over
   long-range pairs (sequence separation ≥ 24). Pairs involving a residue without backbone
   coordinates are excluded, and L is the number of residues with N, Cα and C coordinates, not
   the full sequence length.

#### Counts

| set | candidates | removed (reason: count) | exported |
|---|---|---|---|
| `casp15_16` | 204 domain files, 122 distinct domains | duplicates: 82 (CASP16 `T2xxx`/`T0xxx` copies and higher versions); length: 12; contacts: 9 | 101 |
| `cameo` | 755 | missing: 3; skipped: 0; quality: 246; length: 54; modeled: 13; contacts: 4 | 435 |
| `pdb40` | 49,986 clusters | no_candidate: 19,298; exhausted: 917; max_rounds: 342 | 29,429 |
| `cameo_256`, `pdb40_2048`, `pdb40_256` | | | 256, 2,048, 256 |

CASP15 has 45 domain files (no duplicates); CASP16 has 159, of which 82 are duplicates, so 45 + 77 =
122 distinct domains. CAMEO `skipped` counts listed chains with fewer than three resolved Cα atoms;
`quality` is 46 NMR structures and 200 X-ray structures above 2.5 Å. The `pdb40` removed counts are
clusters and sum with the 29,429 exported to 49,986. `no_candidate` clusters had no chain passing
the quality filter, length, standard-residue and 70%-resolved screen; `exhausted` clusters had
candidates that all failed the curation rules; `max_rounds` clusters still had untried candidates
after 5 attempts. The build also counted individual candidates rejected by the curation rules while
searching clusters (`contacts`: 3,940; `modeled`: 6). These are candidate-level counts, not
clusters; don't add them to the removed total.

Overlap: 202 of the 435 CAMEO chains are also PDB40 representatives, and all 435 fall in a 40%
sequence cluster that has a PDB40 representative (measured). CAMEO is therefore not held out
from PDB40. Both counts are reported; nothing is removed.

#### Distribution

Published 2026-10-27 as the Hugging Face dataset
[`brineylab/oplm-structure-evals`](https://huggingface.co/datasets/brineylab/oplm-structure-evals),
folder `2026-10-12/`, tag `2026-10-12` (commit `08f188a3`). The Hub limits a directory to
10,000 files, so `pdb40/` is distributed as `2026-10-12/pdb40.tar.gz` (29,429 files; sha256
`2aa92cc7a9b715d7374df1af04bb068be468fabb4afd73b73ff1e2615cc4cc08`), which extracts to `pdb40/`;
the other sets are plain folders, byte-identical to the build output. Licenses: `cameo` and
`pdb40` derive from the wwPDB archive (CC0 1.0); `casp15_16` and the CASP files in `sources/`
fall under the Protein Structure Prediction Center's terms.

### Coevolution data

MSA-derived Potts contact maps for `casp15_16`, `cameo_256`, `pdb40_256` and `pdb40_2048`. They
back the `coevo_*` and `p_at_L_*` structure-eval metrics ([evaluation.md](evaluation.md)). They
were built into a `coevolution/` folder beside the sets using the historical
`oplm fold eval-coevolution` pipeline
([`coevolution.py` at `6b7c06c`](https://github.com/brineylab/oplm/blob/6b7c06c/src/oplm/fold/evalsets/coevolution.py)).
Design and rationale:
`docs/superpowers/specs/2026-11-07-coevolution-eval-design.md`.

Built 2026-11-10 at commit `6b7c06c` (oplm 0.4.1.dev290+g6b7c06cdb). The build's `README.md`
and `summary.json` carry this commit.

1. **Sequences.** The 2,372 distinct full sequences across the four sets, keyed by sha256.
   `pdb40_256` is inside `pdb40_2048`, and CAMEO and CASP overlap PDB40, so files are shared.
   CASP domains use the full target sequence.
2. **MSAs.** MSAs were fetched from the lab's ColabFold-API server
   ([mmseqs2-server-randy](https://github.com/brineylab/mmseqs2-server-randy),
   `http://randy.scripps.edu:8765`) on 2026-11-09/10 (23:00–02:43 UTC), in batches of 100
   sequences.
   - Mode `env`: the UniRef30 2302 hits, then the ColabFoldDB 2023 environmental hits. The query
     appears once.
   - The server runs ColabFold's own search and filtering, which caps and diversifies hits
     (about 3,000 per identity band, at most 95% identity to each other).
   - Stored as returned in `msas/<sha256>.a3m.gz`.
   - Median depth is 6,092 rows. 16 sequences got no hits; their maps come from the query
     alone and fall in the `low` bin.
3. **Preprocessing.**
   - Insertions (lowercase) are removed, and the first 20,000 rows are kept.
   - Non-standard residues are treated as gaps.
   - Rows covering less than 75% of the query are dropped (as hhfilter `-cov 75`). This keeps a
     median 51% of rows.
   - Columns with 50% or more gaps are dropped (GREMLIN_TF's cutoff).
   - ColabFold MSAs are full of local hits. An earlier fit that only dropped columns more than
     25% gapped kept no columns for 205 sequences, and lowered long-range Potts P@L from 0.32
     to 0.20 on 100 `pdb40_256` chains.
4. **Neff.** Each row is weighted by 1 / (number of rows at ≥ 80% identity over the kept
   columns, gaps included). Neff is the sum of the weights.
5. **Potts fit.** A GREMLIN pseudolikelihood fit, a PyTorch port of GREMLIN_TF v2.1 with its
   defaults: λ_v = 0.01, λ_w = 0.01 · ½(L−1)(A−1), its modified Adam at lr 1.0, 100 full-batch
   iterations. One A100.
   - The map is the Frobenius norm over the 20 amino-acid states, symmetrized and
     APC-corrected.
   - It is stored as float16 `couplings/<sha256>.npy` over the full sequence, NaN on dropped
     columns.
   - There is no explicit zero-sum gauge; the L2 penalty fixes the gauge, as in the reference.
     Settings are archived in [`gremlin.py` at `6b7c06c`](https://github.com/brineylab/oplm/blob/6b7c06c/src/oplm/fold/evalsets/gremlin.py).
6. **Neff bins.** Neff / √L, with L the full sequence length. The edges are the terciles over
   all 2,372 sequences: 24.40 and 185.32 (`low` < 24.40 ≤ `mid` < 185.32 ≤ `high`).

| set | low | mid | high |
|---|---|---|---|
| `casp15_16` | 68 | 23 | 10 |
| `cameo_256` | 81 | 87 | 88 |
| `pdb40_256` | 85 | 86 | 85 |
| `pdb40_2048` | 663 | 690 | 695 |

**Sanity check.** Mean long-range Potts P@L (top-L Potts pairs at sequence separation ≥ 24
against virtual Cβ contacts < 8 Å) rises with Neff in every set:

| set | low | mid | high |
|---|---|---|---|
| `casp15_16` | 0.061 | 0.232 | 0.437 |
| `cameo_256` | 0.093 | 0.362 | 0.530 |
| `pdb40_256` | 0.097 | 0.317 | 0.523 |
| `pdb40_2048` | 0.092 | 0.326 | 0.504 |

Every structure has at least L finite long-range Potts pairs.

**Rebuild check.** 10 `pdb40_256` sequences (3 low, 4 mid, 3 high; L ≤ 300) were refit on CPU
from the published MSAs. Their top-L long-range Potts pairs and P@L match the GPU build exactly.
The largest map difference was 1.2e-4, at float16 precision.

**Licenses.** The MSAs and the maps derived from them come from UniRef30 and ColabFoldDB. The
ColabFold databases page (`colabfold.mmseqs.com`) gives them under CC BY 4.0.

**Distribution.** Published 2026-11-10 in
[`brineylab/oplm-structure-evals`](https://huggingface.co/datasets/brineylab/oplm-structure-evals),
folder `2026-10-12/coevolution/`, tag `2026-11-10` (commit `843a08c6`). The folder has 7,119
files: `msas/`, `couplings/` and `stats/` (2,372 each), `manifest.parquet`, `summary.json` and
`README.md`. They are byte-identical to the build output, except that `README.md` and
`summary.json` record the commit and `README.md` adds the checks and license above. The tag
`2026-10-12` still points at the sets alone (commit `08f188a3`). The evals read only
`manifest.parquet` and `couplings/` (about 330 MB).

## Dataset formats

The pretraining substrate is **parquet**: a single `.parquet` / `.parq` / `.pq`
file or a directory of shards (`src/oplm/data/sequence/dataset.py`). Required
columns:

| Column | Type | Notes |
| --- | --- | --- |
| `sequence_id` | `str` | Stable identifier (cluster representative in cluster-per-row datasets). |
| `sequence` | `str` | Raw one-letter amino acids, **no special tokens**. |
| `subcluster_rep_ids` | `list[str]` | Optional parallel subcluster representative IDs (`K` per row). Read only when `sample_members="subcluster_rep"`. |
| `subcluster_rep_sequences` | `list[str]` | Parallel to `subcluster_rep_ids`. Read only when `sample_members="subcluster_rep"`. |
| `member_ids` | `list[str]` | Optional parallel cluster member IDs (`M` per row). Read only when `sample_members` is `true`, `"uniform"`, or `"subcluster"`. |
| `member_sequences` | `list[str]` | Parallel to `member_ids`. Read only when `sample_members` is `true`, `"uniform"`, or `"subcluster"`. |
| `subcluster_offsets` | `list[int]` | Optional CSR offsets (`int32`/`int64`, length `K + 1`) grouping `member_*` into `K` non-empty subclusters. Read only when `sample_members="subcluster"`. |
| `masking_weights` | `list[float]` | Optional, one weight per residue. Read only when `data.weighted_masking=true`. |
| `teacher_logits` | `binary` / `large_binary` | Optional little-endian `float16` bytes of shape `(len(sequence), 20)` in `distill.teacher_alphabet` channel order (`null` falls back to plain CE). Read only when `distill:` is set (skipped on pure-2D runs with `alpha=0` and `contact_weight > 0`). |
| `teacher_contacts` | `binary` / `large_binary` | Optional 4-byte `<BBH` header `(version=1, stored_min_sep, stored_len)` followed by row-major upper-triangle `uint8` quantized Cβ contact probabilities (`round(p * 255)`) for `0 ≤ i < j < stored_len` with `j - i ≥ stored_min_sep` (`null` skips contact supervision). Read only when `distill.contact_weight > 0`. |
| `teacher_neff` | `float32` | Optional MSA raw effective sequence count (`Neff`). Read only when `distill.min_neff` is set. |
| `teacher_neff_sqrt_l` | `float32` | Optional length-normalized `Neff / sqrt(L)`. Read only when `distill.min_neff_sqrt_l` is set. |

Cluster-per-row datasets (one row per cluster, the representative in `sequence_id` / `sequence`)
can carry optional list columns so one unified shard directory serves multiple sampling modes via
`data.train.<name>.sample_members` (with column-pruned reads so unused list columns are never
loaded from disk):

| `sample_members` | Behavior | Parquet columns read |
| --- | --- | --- |
| `false` (default) | Always yield the cluster representative (`sequence_id`, `sequence`). | `sequence_id`, `sequence` |
| `"subcluster_rep"` | Draw uniform subcluster `k = h1 % K`, yield `subcluster_rep_*[k]`. | `subcluster_rep_ids`, `subcluster_rep_sequences` |
| `true` or `"uniform"` | Draw uniform member `j = h1 % M`, yield `member_*[j]`. | `member_ids`, `member_sequences` |
| `"subcluster"` | Draw uniform subcluster `k = h1 % K`, then uniform member `j = offsets[k] + h2 % (offsets[k+1] - offsets[k])`, yield `member_*[j]`. | `member_ids`, `member_sequences`, `subcluster_offsets` |

In two-level hierarchical datasets (such as 50% cluster → 90% subcluster → 100% member),
`subcluster_offsets` has length `K + 1` with `offsets[0] == 0`, `offsets[K] == len(member_ids)`,
and strictly increasing entries (`offsets[k+1] > offsets[k]`), aligned 1-to-1 with
`subcluster_rep_*` (length `K`). Because capped subclusters may sample members without forcing the
subcluster representative into `member_*`, `"subcluster_rep"` reads only `subcluster_rep_*` while
`"subcluster"` draws strictly from `member_*[offsets[k]:offsets[k+1]]`. Both modes use the same
splitmix64 hash `h1` of `(pass seed, shard, row)` for `k` (with `h2` folding one extra constant
for the within-subcluster draw), so resume, loader reshard layers (any-topology resume), and
multi-rank/worker striping serve the exact same sequence, and every epoch or refill pass redraws
it. Extra metadata columns (such as `n_members`, `n_subclusters`, or held-out `c30_id`) are
ignored by training and sequence-eval loaders and preserved by `oplm data reshard`. Re-cutting
files with `oplm data reshard` changes shard and row indices, and so the members drawn.

Optional distillation shards carry `teacher_logits` and/or `teacher_contacts` (plus
`teacher_neff` and/or `teacher_neff_sqrt_l` when runtime gating is configured via
[config.md, *Distillation fields (`distill.*`)*](config.md#distillation-fields-distill)).
When `distill:` is unset, these columns are ignored. When `distill:` is set, distilled
sources may be interleaved freely with plain sources (including plain `sample_members`
sources); shards that carry `teacher_logits` or `teacher_contacts` themselves reject
`sample_members` and require any configured `Neff` gate column at dataset construction.
Rows with null, non-finite, or below-threshold `Neff` values fall back to plain CE (and
drop contact supervision). During 1D collation, only `<mask>`-replaced canonical
amino-acid positions are decoded (aligned to the pre-truncation prefix if the sequence is
clipped to `model.max_position_embeddings - 2`); BERT's kept-unchanged and random-AA
replacement positions, non-canonical residues (`X`, `B`, `U`, `Z`, `O`), and any position
with a non-finite (`NaN`/`±inf`) teacher channel stay on plain CE so query-masked teacher
logits only supervise `<mask>` inputs (also supporting partial-fold teachers like `K=2`).
During 2D collation (`distill.contact_weight > 0`), valid `teacher_contacts` payloads are
decoded for `min(seg_res_len, stored_len)` prefix residues at `contact_min_sep ≥ stored_min_sep`,
length-sorted, and packed into `teacher_contact_meta` (list of `(row_idx, start_pos,
seg_res_len, contact_len, value_offset)` tuples) plus one flat `uint8` tensor
`teacher_contact_values` for both unpacked and packed batches. When `distill.contact_max_residues`
is set to `M` and `contact_len > M`, `M` sorted residue indices are sampled without replacement,
packing the `k = 1` upper triangle (`0` where `orig_j - orig_i < contact_min_sep`) and appending
the sorted `int32` original residue indices as a 6th tuple element on `teacher_contact_meta`.
Evaluation dataloaders never load teacher logits or contacts.

Only the needed columns are read, one row group at a time
(`ParquetFile.read_row_group(rg_idx, columns=[...])`). There is no
HuggingFace `datasets` integration; parquet is the only on-disk format.

`ShardedProteinDataset` is an `IterableDataset` (streaming, not map-style). It
discovers shards and their non-empty row groups from parquet footer metadata at
construction (no data loaded), shuffles per epoch via `set_epoch(epoch)` at two
independent granularities (row-group order across shards, and within-row-group
row order), and partitions the surviving logical stream into disjoint, gap-free
**contiguous slices** across the joint `(world_rank, worker_id)` index
independent of launcher behavior. Each worker therefore reads only the row
groups overlapping its slice (rather than every worker reading every shard),
keeping read amplification near `1×` and bounding per-worker memory to a single
row group. `InterleavedDataset` mixes multiple sources by sampling fraction
(normalized to 1.0); exhausted sources re-initialize so unequal sizes keep
mixing at the target ratio. With `data.reshuffle_on_refill` (the default) each
such refill reads the source in a fresh order, so an oversampled source is not
replayed as the same sequence of rows. With `data.drop_last` (the default) every
`(rank, worker)` stream gets the same number of rows per epoch and partial
batches are dropped, so all ranks run the same number of full batches per epoch.

## Tokenizer

`OplmTokenizerFast` (`src/oplm/model/tokenization_oplm.py`) is a 33-token
WordLevel tokenizer with per-character pre-tokenization. Each sequence is wrapped
`<cls> … <eos>`. The special-token IDs are:

| Token | ID | Role |
| --- | --: | --- |
| `<cls>` | 0 | BOS / pooling token |
| `<pad>` | 1 | padding |
| `<eos>` | 2 | end of sequence |
| `<unk>` | 3 | unknown |
| `<mask>` | 32 | MLM mask |

The 20 canonical amino acids occupy IDs 4–23 (`canonical_amino_acid_ids()` in
`src/oplm/data/tokenizer.py`); the remaining IDs cover ambiguous/gap/structure
tokens. The data layer uses this one tokenizer, so data token IDs are exactly the IDs
the model's embedding table expects. Every downstream constant (`mask_token_id`,
`pad_token_id`, `non_maskable_ids`, the canonical-AA set) is derived from the live
tokenizer instance, never hardcoded (`src/oplm/data/tokenizer.py`). The canonical-AA
set is also the random-replacement pool for masking and the masked-marginal scoring
pool for eval. An earlier data-side tokenizer defined a different, off-by-one
vocabulary (its IDs did not match the model's embedding rows) and was removed;
`tests/data/test_tokenizer.py` checks every derived constant against the live tokenizer.

Per-residue features (such as masking weights) follow the same truncation,
`<cls>`/`<eos>` insertion and padding as `input_ids` via `align_per_residue`
(0.0 at `<cls>`/`<eos>`/pad), which lives in the tokenizer layer.

## Collation

Two composable pieces (`src/oplm/data/sequence/collate.py`):

- **`tokenize_and_pad(batch)`**: the shared primitive. Truncates each raw
  sequence to `max_length - 2` (room for `<cls>`/`<eos>`), tokenizes, pads to the
  batch max with `<pad>`, and returns `{input_ids, attention_mask}`. No masking,
  no labels. Reused by the variant/structure/downstream consumers.
- **`MLMCollator`**: calls the primitive, applies masking, and adds `labels`.

Every sequence batch (train and eval) has exactly three keys:

| Key | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `input_ids` | `(B, T)` | long | canonical IDs, `<cls>…<eos>`, padded |
| `attention_mask` | `(B, T)` | long | `1` = real token, `0` = pad |
| `labels` | `(B, T)` | long | original id at masked positions, `-100` elsewhere |

`T` is the batch-max length, capped at `model.max_position_embeddings`.
`masking_weights`, when used, are consumed inside the collator and never emitted.

With `data.pack_sequences: true` (training only), the collator masks as above and
then packs the rows: each batch's sequences go back to back into as few rows of
at most `model.max_position_embeddings` tokens as first-fit-decreasing finds. The
batch then has `R ≤ B` rows and two more keys: `segment_ids` `(R, T)` long (`1..n`
for the sequences in a row, `0` at pads) and `num_sequences` (a plain `int`, `B`).

## Masking

Masking is **dynamic** (RoBERTa-style): masks are regenerated every time an
example is drawn, so a sequence is masked differently across epochs. Only the
80/10/10 replacement split is borrowed from BERT. The full algorithm
(`MLMCollator.__call__` / `_replace`):

1. **Eligibility**: a position is maskable iff `attention_mask == 1` and its id
   is not in `non_maskable_ids` (the special tokens).
2. **Selection**: a **fixed count** `k = round(mask_prob · n_eligible)`
   positions are chosen by weighted sampling without replacement
   (Gumbel-top-k). Uniform masking is the special case where all weights are
   equal. Gumbel noise is resampled per draw, so *which* positions are masked
   varies across epochs; only the count `k` is fixed.
3. **Targets**: `labels` holds the original id at the selected positions and
   `-100` (the cross-entropy ignore index) everywhere else.
4. **Replacement**: of the selected positions, `mask_token_prob` (0.8) become
   `<mask>`, `random_token_prob` (0.1) become a uniform random canonical AA
   (IDs 4–23 only), and the remainder (0.1) keep the original token.

> **Fixed-k rounding is a deliberate policy.** `k = round(mask_prob · n_eligible)`
> uses PyTorch's `torch.round`, which rounds `.5` cases to the nearest even
> integer (banker's rounding). This is intentional: masking a fixed per-row count
> (rather than independent Bernoulli draws per position) keeps the masked-token
> budget stable across a batch. The behavior is pinned by tests in
> `tests/data/sequence/test_collate.py`. If a future change wants
> independent-Bernoulli or half-up rounding instead, treat it as a policy change
> and update those tests.

### Gumbel-top-k weighted selection

For each eligible position `i` with weight `w_i ≥ 0`, the selection key is
`key_i = log(w_i) + g_i` where `g_i = -log(-log(u_i))`, `u_i ~ U(0,1)`; the `k`
positions with the largest keys are masked (Efraimidis–Spirakis weighted
reservoir sampling). First-order inclusion probability is proportional to `w_i`,
sampling is without replacement, and the count is fixed regardless of weight
scale. A position with `w_i = 0` is never selected; weights are relative
(scale-invariant). If fewer than `k` positions have positive weight, all of them
(and only them) are masked.

**Per-position weighted masking** is gated by `data.weighted_masking` (default
`false`), *not* by mere presence of the `masking_weights` column. When off,
weights are ignored and masking is uniform. A row with `None` weights falls
back to uniform; an entirely-absent column warns once and falls back to uniform;
a length-mismatched weight array raises (a data-integrity bug surfaced loudly).

### Deterministic eval masking

The sequence-eval dataloader builds the same `MLMCollator` with
`deterministic=True`: each row gets its own RNG, seeded from the eval seed and a
hash of the row's sequence, and the ambient RNG is left alone. A sequence therefore
gets the same mask on every pass, whichever batch, DataLoader worker or GPU it lands
in, and however wide the batch is padded. This makes MLM eval loss comparable across
training steps, and across runs on different GPU or worker counts (#122). Training uses `deterministic=False`. There is no separate
eval collator class; it is a policy flag, not a fork (`build_train_dataloader`
vs `build_sequence_eval_dataloader` in `src/oplm/data/sequence/loaders.py`).
The sequence-eval builder also turns shard and row shuffling off.

## Truncation, padding, packing

- **Truncation**: raw sequences are clipped to `max_length - 2` residues before
  tokenization.
- **Padding**: batches pad to the batch-max length with `<pad>`; the emitted
  `attention_mask` marks real vs pad positions.
- **Packing**: opt-in for training batches (`data.pack_sequences`; see
  [config.md](config.md)). The model keeps packed sequences apart: a
  block-diagonal attention mask, and Canon taps that would cross a sequence
  boundary contribute zero. Each sequence's logits and loss match its own padded
  row. Evaluation batches are never packed. `data.pack_sequences` is incompatible
  with `model.mask_dropout`.
- **Length grouping / bucketing**: not implemented; the iterable dataset uses
  straightforward streaming with per-epoch shuffling.

## Other modalities

The sequence path above is the pretraining substrate. Three further modalities
reuse the canonical tokenizer (via `tokenize_and_pad`, **no masking**) and feed
the eval harness. The harness owns task logic, scoring and metrics; the loaders
below only load. The harness gets all its data through `oplm.data`; there is no
`src/oplm/eval/data/`. See [evaluation.md](evaluation.md), *Tasks and metrics*.

- **Structure** (`src/oplm/data/structure/`): parses `*.pdb`/`*.cif`/`*.ent`/
  `*.mmcif` with BioPython into `StructureData` (`name`, `sequence`, `coords`
  `(L,3,3)` backbone N, CA, C with NaN for missing atoms, `chain_id`) for the
  contact-prediction eval task, via `load_structures(directory, max_structures=None)`.
  Parsing policy: first model, first chain; modified residues mapped to canonical
  parents (`MSE→M`, `SEP→S`, `PTR→Y`); other heteroatoms skipped; unparseable files
  skipped with a warning; results sorted by filename. BioPython is imported lazily,
  so `import oplm.data` never hard-requires it.
- **Variant** (`src/oplm/data/variant/`): zero-shot variant-effect assays loaded
  and validated from CSV (one per assay). The wild-type comes from, in order: an explicit
  override (`EvalDatasetEntry.extra["wildtype"]` or a sidecar), then a constant
  `wildtype` column (`protein_sequence` for clinical assays), then reconstruction from
  `mutated_sequence`. DMS-substitution assays (`mutant`, `DMS_score`) load via
  `load_variant_assays`, which reconstructs the wild-type from `mutated_sequence`
  when no explicit WT is given and reads the optional `DMS_score_bin` column into
  `VariantAssay.bin_labels` (used for AUROC). ProteinGym **clinical**-substitution
  assays (`mutant`, `DMS_bin_score` = `Pathogenic`/`Benign`, `protein_sequence`)
  load via `load_clinical_variant_assays`, which takes the wild-type directly from
  the constant `protein_sequence` column (no reconstruction) and maps labels to
  `1.0`/`0.0`. Scoring is masked-marginal with position-specific masking, not
  `MLMCollator`.
- **Downstream / embedding** (`src/oplm/data/downstream/`): labeled sequences
  (TAPE, ProteinGLUE) with per-residue or sequence-level labels for
  probing/fine-tuning, stored as parquet/CSV with a `sequence` column plus label
  column(s). Per-residue labels are aligned to non-special positions and padded
  with `-100`; sequence-level labels are one scalar (regression) or class index
  (classification) per sequence.

## Why the data is shuffled

Shuffling in the loader is per row group: each `(rank, worker)` reads a
contiguous slice of row groups independently, so different ranks read distinct
row groups concurrently while each worker stays inside one row group for many
consecutive steps. That is only iid if each row group is a random sample of its
source. Data written in a sorted or clustered order (for example, by cluster)
must be shuffled globally across shards before training.

The late-loss investigation found why: the loss jump at epoch boundaries was
train-loss flattery, not harder data. Cluster-ordered deepclust70 shards, read in
lockstep, gave batches of near-duplicate sequences, so training loss in the first
epoch was flattered and then jumped when the order changed. It was resolved by
replacing deepclust70 `train/` with a globally shuffled copy (2026-10-20). The full
record is
[LATE_LOSS_INVESTIGATION.md](https://github.com/brineylab/oplm/blob/7db9c1bf0155fc9b4c05c8b358b3cf4cd6648f2c/docs/LATE_LOSS_INVESTIGATION.md).
