# Testing

How the OPLM test suite is organized, how to run it, what the end-to-end (E2E) training tests
exercise, and the opt-in real-cluster recovery drills. The E2E test docstrings reference the
shared harness (*Shared harness*) and the scenario gallery (*End-to-end scenario gallery*).

## Commands

```bash
pip install -e ".[dev,train]"   # optional extras for full coverage: s3, fold, fold-chem, fold-eval, esmc

.venv/bin/python -m pytest -m "not slow" -q   # fast inner loop: skips E2E and heavy integration
.venv/bin/python -m pytest                    # full suite, including the slow E2E Trainer scenarios
.venv/bin/python -m pytest tests/model/test_canon_semantics.py -q   # a focused subsystem
.venv/bin/python -m pytest --cov=oplm         # with coverage

ruff check src/         # lint
ruff format src/        # format
ty check src/           # type check (Astral's `ty`, not mypy)
```

Run tests through `python -m pytest`, not bare `pytest`: the standalone executable can resolve
outside the active environment (where `oplm` is not importable). The same applies to
`torchrun`, which becomes `python -m torch.distributed.run`. CUDA-only scenarios (mixed
precision, Muon, compiled training, GPU kernels) skip automatically on CPU-only machines.

Tests prefer real data over synthetic data, mirror the source tree, and mark heavy tests
`@pytest.mark.slow`; large fixtures are session-scoped.

## Test layout

Tests mirror the source layout under `tests/`:

| Area | Covers |
| --- | --- |
| `tests/model/` | Architecture and components: attention (SDPA, FlexAttention, varlen, manual parity), RoPE/partial RoPE, norms, FFN, Canon convs and Triton kernels (`test_canon_kernel.py`, `test_canon_semantics.py`), looping, evo modules, embeddings, tokenizer, config, outputs, save/load, auto-classes. |
| `tests/training/` | `Trainer`, `config.py` / `base.yaml` guards, optimizers (Muon/AdamW/per-head), schedulers (`wsd_*`), checkpoint rotation/branch/resume, DCP/HSDP, EMA, distillation, straggler/GC diagnostics, `torch.compile`, and 24 `test_e2e_*.py` suites. |
| `tests/eval/` | Eval harness: scheduling cadences, `sequence`/`structure`/`coevolution`/`antibody_cdr3`/`proteingym*`/`evo_bridge` tasks, registry, token accounting, categorical Jacobian, trainer integration. |
| `tests/data/` | Sequence/structure/variant/downstream loaders, `TokenBatcher`/collation, MLM masking, determinism, member sampling, double-sharding guard, cursor resharding, `oplm data` builders. |
| `tests/fold/` | OPLMFold v1: TriMul/TriAttn/MoE/interaction constraints/clash kernels, `STRUCTURE_SCHEMA` v2 all-atom multimer data & cropping, homomer chain-permutation alignment, Boltz-2 loss oracles (`tests/fold/oracles/`), `FoldTask` training/DDP, `fold()`/`fold_complex()` prediction, and `fold_monomer`/`fold_complex` eval. |
| `tests/evo/`, `tests/evo_data/`, `tests/evo_eval/` | `OPLM.evo` CTMC bridge/loss, `EvoTask`, sampler & VEP, Layer 2 MSA/CIGAR pair pipeline (`tools/evo_data/`), and Tier-2 phylogeny/coevolution/manifold/VEP benchmarks (`tools/evo_eval/`). |
| `tests/slurm/` | `slurm:` config parsing, `PhaseTable`, batch/token plan resolution, sbatch/array rendering, requeue/signal wrapper, `oplm slurm` CLI, and recovery harness unit tests. |
| `tests/sweep/` | `oplm sweep` phases (`smoke`–`confirm`, `coord-check`, `status`, `analyze`), token-mode job rendering, candidate ranking. |
| `tests/` (root) | Cross-module: `test_docs.py` (links, retired docs, CLI/config/methods guards), `test_cli_eval.py`, `test_inference.py`, `test_scaling_config.py`, `test_e2e_default_recipe.py`, `test_e2e_lifecycle.py`, `test_train_entrypoint.py`, `test_version.py`. |
| `tests/fixtures/` | Real data: `training/test_sequences.parquet`, `eval/structures/` (PDB fixtures), and `fold/structures.parquet` (wwPDB structures in `STRUCTURE_SCHEMA` v2). |

## Markers and selection

The only custom marker is `slow`, registered in `pyproject.toml` (`-m "not slow"` skips it). All
E2E training scenarios and heavy model/eval/GPU-parity tests are tagged `@pytest.mark.slow`.

## Shared harness

Root session fixtures live in `tests/conftest.py`:

- **`_reset_accelerator_state`** (autouse across the entire suite) — resets the `AcceleratorState`
  singleton between tests.
- **Real-data fixtures** — `full_training_parquet`, `training_parquet` (first 256 rows),
  `tiny_training_parquet` (16 rows for cheap epoch boundaries), `second_eval_parquet`, and
  `structure_fixtures_dir`. Tests skip when a fixture file is absent.

The slow training tests share one harness in `tests/training/conftest.py`:

- **`tiny_train_cfg(...)`** — builds a tiny 2-layer, 32-hidden, 4-head end-to-end config over real
  fixture data (defaults to 6 steps, no W&B, no clipping).
- **`FullRecordingCallback`** — records train start/end, step logs, eval metrics, and checkpoints
  (`train_log_steps`, `eval_steps`, `checkpoint_steps`).
- **`reset_dynamo` & `restore_optimize_ddp`** — clears the `torch.compile` cache and
  saves/restores process-global `_dynamo.config.{cache_size_limit,specialize_float,optimize_ddp}`.
- **`DEVICE_PRECISION_PARAMS` & `configure_accelerator_device`** — parametrize CPU/CUDA + dtype
  scenarios cleanly.

## End-to-end scenario gallery (G1–G13)

Each scenario drives the real `Trainer` (or full model graph) and asserts a specific contract
(the `G#` labels appear in the test-module docstrings):

| ID | File | Scenario & key assertions |
| --- | --- | --- |
| **G1** | `tests/training/test_e2e_logging.py` | Logging cadence (`log_every`), metric contract (`train/{loss,lr,epoch,samples,tokens,flops}`), FLOP accounting. |
| **G2** | `tests/training/test_e2e_eval.py` | Step/token eval cadences, independent multi-dataset schedules, `eval/<name>/` namespaces. |
| **G3** | `tests/training/test_e2e_checkpoint.py` | Checkpoint rotation (`save_total_limit`), artifact completeness, smooth resume, `save_final`. |
| **G4** | `tests/training/test_e2e_accumulation.py` | Gradient accumulation micro-batch loss mean and once-per-step counter reductions. |
| **G5** | `tests/training/test_e2e_precision.py` | CUDA bf16/fp16 autocast, grad clipping, finite HF export logits. |
| **G6** | `tests/training/test_e2e_optim.py` | CUDA Muon + auxiliary AdamW two-optimizer path. |
| **G7** | `tests/training/test_e2e_optim.py` | Exact LR trajectories for `warmup_linear`, `warmup_cosine`, `wsd_linear`, `wsd_cosine`, `wsd_sqrt`. |
| **G8** | `tests/training/test_e2e_epochs.py` | Epoch-bounded runs and monotone `train/epoch` across dataset rollover. |
| **G9** | `tests/training/test_e2e_gradckpt.py` | Full and selective (SAC) gradient checkpointing loss parity. |
| **G10** | `tests/model/test_e2e_attention_parity.py` | SDPA vs manual-softmax MLM loss parity (`rtol=atol=1e-4`). |
| **G11** | `tests/test_train_entrypoint.py` | Distributed training entrypoint bootstrap and execution. |
| **G12** | `tests/test_e2e_lifecycle.py` | Train → save → `from_pretrained` / `AutoModelForMaskedLM` (`trust_remote_code`) → inference roundtrip. |
| **G13** | `tests/training/test_e2e_wandb.py` | Offline W&B tracker init, flat `/`-namespaced config logging (`test_e2e_default_recipe.py` covers `base.yaml` end-to-end). |

Additional `tests/training/test_e2e_*.py` suites cover: `branch` (`train.branch_from` decay
branching), `compile` (AOT-eager & CUDA Inductor/bf16), `data_exact` / `token_batching` /
`token_resume` (world-size-independent cursor & token-mode resume), `dcp` / `checkpoint_pg` /
`hsdp` (native FSDP2/HSDP sharded checkpointing), `drain` / `nonfinite` (SIGUSR1 drain & non-finite
guard), `ema` (EMA shadow weights & `hf_ema/` export), and `looping` / `looping_distributed`
(weights-only looped stage transitions, Step-2 loop extensions, and two-rank DDP/HSDP parity).

## Cluster recovery drills

Six opt-in Python modules under `oplm.slurm.recovery` exercise the real `Trainer` and production
Slurm renderer from a login/controller host with `sbatch`, `squeue`, `scontrol`, `sacct`, and
shared storage. They **only prepare files by default**; `--submit` submits the job and enables
failure injection (injected via the drill-only `worker.py` subclass without touching production
code):

| Module (`oplm.slurm.recovery.*`) | Injection and expected outcome |
| --- | --- |
| `graceful_drain` | SIGUSR1 to rank 0 after first checkpoint → drain checkpoint commits, Slurm requeues, training finishes. |
| `rank_kill` | SIGKILL one rank between checkpoints → wrapper requeues, resumes from last committed checkpoint. |
| `checkpoint_write` | SIGKILL a rank mid-async-save after DCP write → staging dir is never selected as a resume target. |
| `worker_node_loss` | Pause after first checkpoint and invoke operator adapter on a non-batch node → replacement node at same world size. |
| `batch_node_loss` | Same drill targeting Slurm's `BatchHost` → recovery succeeds without the original batch shell. |
| `crash_loop` | Kill between checkpoints, then kill immediately post-restore → no-progress guard terminates instead of looping. |

### Prepare, submit, and verify

Start from a working training YAML with a `slurm:` block (e.g. `configs/scaling.yaml` or
`configs/recovery_400M.yaml`; see [slurm.md](slurm.md)). `--out` must be a fresh absolute path on
shared storage with no shell metacharacters or whitespace:

```bash
# 1. Prepare (writes train.yaml, job.sbatch, drill.json; never submits)
python -m oplm.slurm.recovery.rank_kill \
  --config configs/scaling.yaml --preset 170M \
  --out /mnt/shared/recovery/rank-kill-001 \
  --nodes 2 --save-every 16 --fail-step 24 --max-steps 64 \
  --install 'pip install "oplm[train]"'

# 2. Submit and wait (keep controller alive, e.g. in tmux)
python -m oplm.slurm.recovery.rank_kill --out /mnt/shared/recovery/rank-kill-001 --submit

# 3. Re-run evidence / W&B checks later without submitting
python -m oplm.slurm.recovery.rank_kill --out /mnt/shared/recovery/rank-kill-001 --check
```

Key preparation rules and flags (`src/oplm/slurm/recovery/runner.py`):

- **Hard validation rules:** `runner.py` enforces `save_every % max(1, data.num_workers) == 0`,
  `data.num_workers <= save_every`, `save_every < fail_step < 2 * save_every`, and
  `max_steps > 2 * save_every` (raising `ValueError` otherwise).
- **Flags:** `--nodes` (default `2`), `--max-steps` (`64`), `--save-every` (`16`), `--fail-step`
  (`24`), `--kill-rank` (`1`; `0` allows single-GPU diagnostics), `--time-limit` (`01:00:00`, must
  exceed init + 10-min drain margin), `--wandb-project` (`oplm-recovery-tests`), `--reservation`,
  `--timeout` (`7200` s), and repeatable `--set key=value`.
- **Immutability:** `--install` and config overrides are baked at preparation time; use a new
  `--out` directory to change settings. Warmup is capped at `min(cfg, max_steps // 10)` and stable
  steps at `min(cfg, max_steps // 2)`; evals and remote checkpoint mirroring are disabled (this
  drills shared-filesystem recovery).
- **Result codes (`result.json`):** `0` passed, `1` failed, `2` incomplete (e.g. `--no-wandb`).
  Checks verify exact injection + one restart, consistent restored optimizer step / sample & token
  counters / learning rates (sequence-mode drills also check data-cursor batch counts; token-mode
  drills snapshot `batches=None`), expected terminal state, and gapless/duplicate-free online W&B
  history (`wandb_rewind`: `applied`, `unavailable`, or `not needed`; see
  [training.md, *Fault tolerance*](training.md#fault-tolerance)).

### Node-loss drills

`worker_node_loss` and `batch_node_loss` require an operator-supplied executable invoked without a
shell as `EXECUTABLE JOB_ID NODE`:

```bash
python -m oplm.slurm.recovery.worker_node_loss \
  --out /mnt/shared/recovery/worker-loss-001 --submit \
  --node-failure-command /path/to/inject-test-node-failure
```

The adapter must take `NODE` out of service administratively (merely marking `DRAIN` usually does
not interrupt the job) without manually requeuing the job. Reserve spare capacity (e.g. 3 healthy
nodes via `--reservation NAME` for a 2-node drill) and raise `--node-wait-seconds` (default `300`)
if site failure detection takes longer.
