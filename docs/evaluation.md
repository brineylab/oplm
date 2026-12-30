# Evaluation

How OPLM evaluates a model during training: the eval tasks and their metrics, when
evals run, the `data.eval` schema, and the published structure eval sets. Code lives
under `src/oplm/eval/`. For every `data.eval` key and default, see
[config.md](config.md), *Eval datasets*. For how the eval data was built, see
[data.md](data.md), *Evaluation data*.

Evaluations run in-loop during training and offline on saved checkpoints via
[`oplm eval`](#offline-evaluation) (`oplm eval --help`).

## Tasks and metrics

Eval tasks are registered by a string `type` with `@register_eval_task(...)`
(`src/oplm/eval/registry.py`) and resolved when `Evaluator` (or `oplm eval`) instantiates them
(`fold_monomer` and `fold_complex` register lazily when `oplm.fold.eval` is imported on fold runs).
Every task subclasses `EvalTask` (`src/oplm/eval/tasks/base.py`) and implements
`evaluate(model, accelerator) -> dict[str, float]` returning bare metric names. The
evaluator namespaces them as `eval/<task_name>/<metric>`. Metrics go to W&B and to
callbacks (`on_eval_end`); there are no eval output files.

| `type` | Status | Default metrics | What it computes |
| --- | --- | --- | --- |
| `sequence` | implemented | `loss`, `accuracy`, `perplexity` | Masked-LM metrics over held-out parquet (same schema as training data). |
| `structure` | implemented | `precision_at_L` | Unsupervised contact prediction from the categorical Jacobian over PDB/CIF structures. Also `precision_at_L_2`, `precision_at_L_5`. |
| `antibody_cdr3` | implemented | `{loss,accuracy,perplexity}_{heavy,light,all}` | Per-position masked-LM metrics over antibody CDR3 residues, by chain type. |
| `proteingym` | implemented | `spearman`, `spearman_single`, `spearman_multi`, `auroc`, `top_k_precision` | ProteinGym DMS variant-effect prediction by per-position log-likelihood ratio (`masked_marginals`, `wt_marginals`, or `ctmc`), with single- and multi-mutant Spearman stratification. |
| `proteingym_clinical` | implemented | `auroc` | ProteinGym clinical pathogenicity (Pathogenic vs Benign) by per-position log-likelihood ratio (`masked_marginals`, `wt_marginals`, or `ctmc`). |
| `proteingym_indels` | implemented | `spearman`, `auroc`, `top_k_precision` (+ `pooled_auroc` when `clinical: true`) | ProteinGym DMS or clinical indel variant-effect prediction via bidirectional CTMC rate ratio (`score_variants_ctmc`). |
| `evo_bridge` | implemented | `loss`, `loss_{short,medium,deep}`, `loss_{sub,del,ins}`, `loss_mode1a`, `loss_mode1b`, `ins_del_ratio`, `rate_calibration_ratio`, `rate_cal_*`, `sub_aa_entropy`, `ins_aa_entropy`, `mode1a_budget_mae`, `ck_*`, `rollout_*` (+ optional `mini_tree_*`; `rollout_*` omitted when `rollout_num_sequences: 0`) | Held-out Layer 2 pair bridge loss (distance-bin, operation, and Mode 1a/1b breakdowns), calibration/entropy diagnostics, Chapman–Kolmogorov consistency, Mode 1b/1a rollout probes, and opt-in mini-tree evaluation. |
| `fold_monomer` | implemented | `tm_score`, `lddt_ca`, `lddt`, `plddt`, `ptm`, `clash_rate`, `targets`, `failed` | Held-out monomer accuracy and clash rate on `OplmForFolding` models over `STRUCTURE_SCHEMA` v2 Parquet sets. |
| `fold_complex` | implemented | `ptm`, `iptm`, `plddt`, `complex_iplddt`, `clash_rate`, `bisy_rmsd`, `lddt_pli`, `ligand_success`, `dockq`, `dockq_success`, `dockq_clash_free_success`, `oracle_*`, `targets`, `failed` | Held-out all-atom complex accuracy (Top-1 and Oracle; optional lazy `DockQ` via `oplm[fold-eval]`) on `OplmForFolding` models over `STRUCTURE_SCHEMA` v2 Parquet sets. |
| `tape`, `proteinglue`, `everest` | stub | | Registered so configs parse; they raise `NotImplementedError` when run. |

### sequence

`loss` is cross-entropy over masked positions, `accuracy` the fraction of masked
positions predicted correctly, `perplexity` is `exp(loss)` capped at 1000
(`src/oplm/eval/metrics/mlm.py`). Masking is deterministic and frozen, with no shuffle,
so values are comparable across checkpoints (see [data.md](data.md), *Deterministic
eval masking*).

### structure

The task (`src/oplm/eval/tasks/structure.py`,
`src/oplm/eval/metrics/categorical_jacobian.py`) predicts residue-residue contacts
with no supervised head, by probing how each position's logits respond to point
mutations elsewhere:

1. Run the model on the wild-type sequence for reference logits `(L, A)` over the
   canonical amino acids.
2. For every (position, amino acid) substitution run a forward pass and subtract the
   wild-type logits, giving a coupling tensor `(L, A, L, A)`. Mutations are batched
   (`categorical_jacobian_mutation_batch_size`, clamped to `[1, 20]`).
3. Center across all four axes, symmetrize, reduce to `(L, L)` by the Frobenius norm
   over the amino-acid axes, zero the diagonal, apply Average Product Correction
   (APC), and symmetrize.
4. Score against the ground-truth contact map from backbone coordinates (virtual Cβ,
   so glycine works; contact iff Cβ-Cβ distance is below `contact_threshold`),
   restricted to pairs with `|i - j| >= min_seq_sep`. Pairs involving a residue
   without coordinates are dropped (unknown, not non-contacts). Precision is taken
   over the top `L / l_divisor` predicted pairs, where L is the number of residues
   with coordinates.

`precision_at_L_2` and `precision_at_L_5` are the same score over the top `L/2` and
`L/5` pairs. Defaults for the keys above are in [config.md](config.md), *structure*.

The model reads the full sequence. For a PDB file whose numbering fits its SEQRES that
includes unmodeled residues, which load as NaN rows (the ESM-C convention). A
sequence is eligible only if `len + 2 <= model.max_position_embeddings`. A structure
with no full-backbone residue is skipped. With no valid pairs or no loaded structures
the precision is `0.0` (finite, not an error). Structures are sharded across ranks
(`structures[rank::world_size]`) and gathered with `all_gather_object`.

> The Jacobian costs `L x 20` forward passes per structure. Use
> `categorical_jacobian_sample_size` for a deterministic subset and `max_structures`
> to cap how many load.

#### Coevolution metrics

Optional: set `coevolution: <path to the coevolution folder>` on a `structure` entry and the
Jacobian's pair scores are also compared with MSA Potts couplings (GREMLIN contact maps,
precomputed and keyed by sequence sha256: `manifest.parquet` plus `couplings/<sha256>.npy`).
The metrics join the entry's default metrics; an explicit `metrics:` list still filters.
Without the key the task is unchanged. A structure with no coevolution row is scored for
`precision_at_L` as usual and left out of these metrics, with one warning per eval.

Per sequence, over the same scorable pairs as `precision_at_L`, with `k` as for `precision_at_L`:
`k = min(max(1, L // d), n_pairs)`, L = modeled residues, `d` = 1, 2, 5 for the `_at_L`,
`_at_L_2`, `_at_L_5` suffixes. Pairs without a finite Potts value never enter **P** (a structure
with fewer than `k` such pairs keeps `k` as the denominator; one with none is left out): **M** is the top-`k` pairs by
Jacobian score, **P** the top-`k` by Potts score, **T** the true contacts.

| Metric | Definition | Reads as |
| --- | --- | --- |
| `coevo_precision_at_L` | `\|M ∩ P\| / k` | agreement of the model's top pairs with Potts |
| `p_at_L_shared` | `\|M ∩ T ∩ P\| / k` | correct contacts coevolution also finds |
| `p_at_L_beyond` | `\|M ∩ T \ P\| / k` | correct contacts Potts misses |
| `p_at_L_potts_only` | `\|P ∩ T \ M\| / k` | coevolution contacts the model has not picked up |
| `potts_precision_at_L` | `\|P ∩ T\| / k` | the Potts reference's own P@L (constant over training) |
| `coevo_spearman` | Spearman rho of Jacobian vs Potts scores over all scorable pairs | whole-matrix agreement (no `d`) |

Identity: `p_at_L_shared + p_at_L_beyond == precision_at_L`, per sequence and so in the mean
(over the structures that have coevolution data).

Every metric is also reported per Neff bin as `<metric>_neff_<low|mid|high>` (bin edges are
fixed in the published manifest); an empty bin is omitted. The unsuffixed
`coevo_precision_*` and `coevo_spearman` average over `mid` and `high` only; the other
metrics average over all sequences.

> Agreement with Potts is **not** higher-is-better. A model can be right where coevolution
> is silent (`p_at_L_beyond`), so read `coevo_*` next to `precision_at_L`: rising
> agreement with flat or falling P@L means the model is learning coevolution, not contacts.

### antibody_cdr3

The task (`src/oplm/eval/tasks/antibody_cdr3.py`) scores antibody CDR3s, the
non-templated region that whole-sequence loss hides behind easy germline frameworks. It
reads one parquet file with `sequence`, `locus` (`IGH`, `IGK` or `IGL`) and `cdr_mask_aa`
(one digit per residue, `3` marks CDR3): the held-out files of
`brineylab/oplm-antibody-sequences` (see [data.md](data.md), *Antibody sequences*).

Each CDR3 residue gets its own forward pass with `<mask>` at that position only, the rest of
the chain (the rest of the CDR3 included) left visible: a CDR3-restricted
pseudo-log-likelihood. Nothing is random, so values are comparable across checkpoints. `loss`,
`accuracy` and `perplexity` (capped at 1000) are computed over CDR3 residues for heavy chains
(`_heavy`), light chains (`_light`, `IGK` and `IGL`) and both (`_all`). Read `_heavy`: light
chains are low-diversity and easy.

Cost is one forward per CDR3 residue, about 12 per chain (15 for heavy chains), so a
5,000-chain file is about 61,000 forwards of about 120 tokens. The held-out sets can sit
under 90% identity from train sequences (the dataset README's *Gotchas*), so compare runs on
the same files rather than reading absolute values.

### proteingym and proteingym_clinical

Both share one scoring core (`src/oplm/eval/tasks/variant_scoring.py`). A variant's
score is the summed per-position log-likelihood ratio
`LLR = log P(mut | ctx) - log P(wt | ctx)`; a higher LLR means the substitution is
more tolerated. The `scoring` key picks the cost:

- `masked_marginals` (default): mask each unique mutated position and read its
  log-probabilities from that forward pass (the ESM-1v protocol). Most accurate.
- `wt_marginals`: one wild-type forward pass serves every mutation. Cheapest, for
  frequent in-training eval.
- `ctmc`: bidirectional detailed-balance CTMC log-rate ratio via `score_variants_ctmc` at
  probe time `t_vep` (requires `model.evo_enabled=true`; see [evo.md](evo.md)).

`proteingym` reads DMS CSVs (`mutant`, `DMS_score`, `mutated_sequence`, optional
`DMS_score_bin`; the wild-type is rebuilt from `mutated_sequence`). Metrics:
`spearman` (rank correlation of LLR with `DMS_score`), `spearman_single`
(restricted to single-substitution rows without `:`), `spearman_multi` (restricted
to `:`-joined multi-mutant rows), `auroc` (against `DMS_score_bin`, when present)
and `top_k_precision` (overlap of the top `top_k_fraction` of variants by
`DMS_score` and by model score). `spearman_single` and `spearman_multi` are
omitted from the returned dict when no scorable assay produces that split. Ranking
metrics are in `src/oplm/eval/metrics/ranking.py`.

`proteingym_clinical` reads one-protein CSVs (`protein_sequence`, `mutant`,
`DMS_bin_score` of `Pathogenic` or `Benign`). A high LLR is Benign-like, so the
pathogenicity score is `-LLR` and a good model gets `auroc` above 0.5. AUROC is in
`src/oplm/eval/metrics/classification.py`.

Per-assay metrics are macro-averaged across assays. Assays whose wild-type exceeds the
model context are skipped, as are assays degenerate for a metric (one AUROC class, a
constant Spearman input). With no scorable assay the metric is `0.0`.

### proteingym_indels

`proteingym_indels` (`src/oplm/eval/tasks/proteingym_indels.py`) scores deletion, insertion,
and compound indel assays via `score_variants_ctmc` (requiring `model.evo_enabled=true`),
with length-entropy normalization (`+(len(mut) - len(wt)) * ln(20)`) enabled by default
(`length_normalize: true`). It
reports `spearman`, `auroc`, and `top_k_precision` macro-averaged across scorable assays;
setting `clinical: true` loads clinical indel CSVs (`DMS_score_bin` or `DMS_bin_score`,
`mutated_sequence` or `protein_sequence_mutated`, resolving missing wild-types from
`reference_files/clinical_indels.csv`), negates the CTMC LLR so higher scores predict
pathogenicity, and adds `pooled_auroc` across all scorable variants (capturing single-class
ClinVar and gnomAD genes alongside two-class genes). Per-task keys are in
[config.md](config.md), *proteingym_indels*.

### evo_bridge

`evo_bridge` (`src/oplm/eval/tasks/evo_bridge.py`) evaluates held-out Layer 2 evolutionary
pair shards (`short`, `medium`, `deep`) on deterministic per-pair seeds (requiring
`model.evo_enabled=true`). It reports:

- **Bridge loss & calibration:** `loss`, `loss_{short,medium,deep}`, `loss_{sub,del,ins}`,
  `loss_mode1a`, `loss_mode1b`, `ins_del_ratio`, `rate_calibration_ratio`, per-operation
  calibration (`rate_cal_{sub,del,ins}`), per-distance-bin calibration
  (`rate_cal_{short,medium,deep}`), mean AA distribution entropies in nats
  (`sub_aa_entropy`, `ins_aa_entropy`), and `mode1a_budget_mae`.
- **Chapman–Kolmogorov consistency:** `ck_consistency_jsd` and `ck_rate_error` comparing
  direct `t = 0.6` predictions against `2 × 0.3` rollouts over `ck_num_sequences` unique
  sequences.
- **Lightweight rollout probes** (`rollout_num_sequences`, set `0` to disable): autonomous
  Mode 1b rollouts at `t = 0.3` and `t = 0.6` (`rollout_len_ratio_t03`,
  `rollout_len_ratio_t06`, `rollout_seq_id_t03`, `rollout_seq_id_t06`,
  `rollout_blosum62_t03`, `rollout_aa_jsd_t03`) plus controllable Mode 1a rollouts
  (`target_t=0.5`, `sub_budget=0.15`, `indel_budget=0.0`, deterministic interior locked
  span: `rollout_mode1a_id_mae`, `rollout_lock_preserved`).
- **Opt-in mini-tree probes** (enabled automatically when `trees_dir` is configured):
  `mini_tree_jsd` (mean column-wise site conservation JSD across up to `tree_max_families`
  held-out families pruned to `≤ tree_max_leaves` leaves) and
  `mini_tree_site_rate_spearman` (mean Spearman correlation between predicted `t = 0.3`
  Mode 1b `sub_rate` and empirical per-column natural MSA entropy).

Per-task keys are in [config.md](config.md), *evo_bridge*.

### fold_monomer and fold_complex

`fold_monomer` and `fold_complex` (`src/oplm/fold/eval/tasks.py`) evaluate `OplmForFolding`
models on pre-tokenized `STRUCTURE_SCHEMA` v2 Parquet datasets (`fold_monomer` adds `clash_rate`;
`fold_complex` adds symmetry-aware BiSyRMSD, lDDT-PLI, clash-penalized joint ligand success, and
optional lazy `DockQ` via `oplm[fold-eval]`, reporting both Top-1 and Oracle metrics). Metric
definitions and offline commands (`oplm fold eval --mode monomer|complex`) live in
[fold.md, *Held-out evaluation*](fold.md#held-out-evaluation); per-task keys live in
[config.md](config.md), *fold_monomer and fold_complex*.

## Scheduling during training

When `data.eval` is non-empty the trainer builds an `Evaluator(cfg)`
(`src/oplm/eval/evaluator.py`). Each optimizer step it builds an `EvalContext`
(`src/oplm/eval/context.py`) and calls `evaluator.run_due(ctx, model, accelerator)`.
The evaluator:

1. asks each task's schedule whether it is due, returning early if none are;
2. when `train.ema_decay` is active and at least one EMA update has occurred
   (`n_averaged > 0`), syncs buffers into the EMA copy and evaluates `ema.module`;
   otherwise unwraps the distributed live model;
3. switches the target model to `.eval()`, runs every due task, and namespaces its metrics;
4. restores the model's prior training mode (`was_training`) in a `finally` block so the
   live model returns to `.train()` and `ema.module` remains in `.eval()`.

Metrics are logged at `ctx.global_step`, and the progress bar shows
`eval/<name>/loss`.

**Cadence.** Each `data.eval` entry may set `every` with exactly one of `{steps: N}`
or `{tokens: N}`, plus `at_start` (default `false`) and `at_end` (default `true`).
Entries that omit `every` inherit `train.eval_every`
(`src/oplm/configs/train/base.yaml`). The schedules (`EveryNSteps`, `EveryNTokens` in
`src/oplm/eval/schedule.py`) are pure functions of the context. They fire when the
counter crosses a multiple of N: `curr // n > (curr - delta) // n`. A modulo test would
miss token cadences, because tokens advance by a whole batch. A schedule fires at most
once per optimizer step. Entries on different cadences fire independently and merge on
shared steps.

- `at_start` fires on the first eval call (the counter before the step was zero), a
  pre-training baseline that also fails fast on broken eval data.
- `at_end` guarantees metrics on the final step, for every task including expensive
  ones. Set `at_end: false` to opt a costly task out.
- Resume is safe with nothing to persist: a checkpoint at step K already fired any eval
  due at K, and the crossing test excludes K on resume.
- Epoch cadence is not supported (in token mode ranks roll epochs independently). `every: {epochs: N}`
  is rejected at parse time.

**Rank-sync invariant.** Eval tasks run collectives (`accelerator.reduce`,
`all_gather_object`), which complete only when every rank enters them. Every
`EvalContext` field is therefore identical on every rank, so each rank computes the
same `is_due` with no communication. For that, the trainer all-reduces the per-step
token count (`tokens_delta`) every step, rather than estimating it as
`local_tokens x num_processes`, which diverges across ranks on ragged batches. Under
gradient accumulation it sums micro-batch tokens locally and reduces once per
optimizer step. `is_final` is `global_step >= total_steps`.

## `data.eval` schema

`data.eval` maps an entry name you choose to a spec, parsed into `EvalDatasetEntry`
(`src/oplm/data/config.py`):

```yaml
data:
  eval:
    heldout:
      path: /data/eval.parquet
      type: sequence
      every: { tokens: 20_000_000 }
    structures:
      path: /data/pdb
      type: structure
      every: { steps: 20_000 }
      categorical_jacobian_sample_size: 12   # task key, same level as path/type
```

- `path`: file or directory consumed by the task.
- `type`: a registry key from the table above.
- `every`: optional cadence (see *Scheduling during training*).
- `metrics`: optional list of metric names to keep (defaults to the task's).
- Task-specific keys sit at the same level as `path` and `type`, not under `extra:`.
  `fold_monomer` and `fold_complex` reject unknown task keys; LM tasks validate known option values
  in their constructors.

The per-task key tables (names, types, defaults) live in [config.md](config.md),
*Eval datasets*. The recipe's eval entries are in `data.eval` of
[`configs/scaling.yaml`](../configs/scaling.yaml).

## Published structure eval sets

The structure sets are published as the Hugging Face dataset
[`brineylab/oplm-structure-evals`](https://huggingface.co/datasets/brineylab/oplm-structure-evals),
tag `2026-10-12`. Provenance, curation rules and counts are in [data.md](data.md),
*Structure evaluation sets*. To use them as `type: structure` entries, download the tag
and point `path` at a set's folder:

| set | use | needs `model.max_position_embeddings` |
| --- | --- | --- |
| `casp15_16` | CASP15 and CASP16 domains | at least 820 |
| `cameo`, `cameo_256` | CAMEO chains; seed-42 256-chain subset | at least 514 (both are capped at 512 residues) |
| `pdb40`, `pdb40_2048`, `pdb40_256` | PDB40 representatives; seed-42 subsets | full `pdb40` at least 1026; `pdb40_2048` and `pdb40_256` at least 514 (subsets are capped at 512 residues) |

Sequences too long for the context are skipped, not errors, so a too-small
`model.max_position_embeddings` silently shrinks the set. The `2026-10-12` folder
distributes full `pdb40` as `pdb40.tar.gz` (the Hub caps a directory at 10,000
files); extract it to get `pdb40/`. Full `pdb40` is expensive (29,429 structures at
`L x 20` forwards each), so the recipe evaluates the 256 and 2048 subsets. See
`data.eval` in [`configs/scaling.yaml`](../configs/scaling.yaml).

## Offline evaluation

In-loop eval cannot run under `train.parallelism: hsdp`. `fully_shard` leaves the
evaluator holding the sharded module, tasks stripe work across ranks so ranks run
different numbers of forwards, and the early finishers never issue the matching
all-gathers. The group hangs until `dist_timeout_minutes`. `load_config` refuses the
combination up front (`validate_parallelism_compat` in `src/oplm/config.py`), so an
HSDP run must have an empty `data.eval`.

`oplm eval` scores a saved checkpoint's `hf/` export on a `data.eval` block outside training. It
runs every listed task once per checkpoint (`every:` is ignored) and prints one JSON line per
checkpoint and task: `ckpt`, `task`, `seconds`, then the task's metrics under their bare names.

```bash
oplm eval outputs/run/checkpoint-10000 outputs/run/checkpoint-20000 \
  --config eval.yaml --only casp15_16,uniref70_gte2 --output results.jsonl

# Multi-GPU offline eval (e.g. structure, proteingym_indels, evo_bridge)
accelerate launch -m oplm eval outputs/run/checkpoint-10000 --config eval.yaml --output results.jsonl
```

- `--config` is a training config or a YAML holding only `data:`. Without it, each checkpoint's
  own `config.yaml` is used, which reproduces that run's in-loop evals. An HSDP run's config has
  no `data.eval`, so pass one.
- Passing `<ckpt>` resolves `<ckpt>/hf` (live weights). To score EMA weights offline (matching
  in-loop eval when `train.ema_decay` is set), pass `<ckpt>/hf_ema --config <ckpt>/config.yaml`.
- The model architecture always comes from the `hf/` export, so one config can score checkpoints
  of different architectures.
- `--only` limits the run to the named tasks, `--output` appends the lines to a file, and
  `--override KEY=VALUE` changes a config value, such as a dataset `path`.
- Precision follows `train.mixed_precision` (from the first checkpoint's config when scoring
  multiple checkpoints) unless `--precision` is given.

`sequence` eval masks are seeded deterministically per sequence via Blake2b (`drop_last=False`),
so offline 1-GPU and multi-rank in-loop evals mask the exact same positions; expect agreement to
within bf16 reduction noise (~1e-4). `structure` metrics are identical for any number of ranks.

`fold_monomer` and `fold_complex` are not supported here: they score an `OplmForFolding` model,
which this command does not load. Run them offline with `oplm fold eval --mode monomer|complex`
([fold.md, *Offline evaluation and comparison*](fold.md#offline-evaluation-and-comparison)).
