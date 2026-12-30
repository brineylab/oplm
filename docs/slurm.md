# Running OPLM training on Slurm

A practical guide to turning an oplm training config into Slurm job scripts and submitting them
via `oplm.slurm` — a general layer with no μP or sweep concepts in it. It targets Slurm clusters
with Pyxis/enroot containers, though nothing about the schema is vendor-specific.

Related pages:

- [training.md](training.md) — launching, schedules, checkpointing, resume, and fault tolerance.
- [config.md](config.md) — every `model.*`, `train.*`, `data.*`, `distill.*`, `fold.*`, and `evo.*` field.
- [mup-lr.md](mup-lr.md) — the μP learning-rate sweep built on top of this layer.
- [testing.md](testing.md#cluster-recovery-drills) — opt-in failure-injection drills exercising recovery.

## Overview

Add a `slurm:` block to any oplm training config, then run `oplm slurm generate` to write an
`sbatch` script and `jobs.json` manifest, `oplm slurm submit` to queue it, and `oplm slurm status`
to inspect scheduler state.

`load_config` tolerates `slurm:` as a top-level block and `serialize_config` omits it, so Slurm
settings never leak into a run's saved `config.yaml`:

```bash
oplm slurm generate --config configs/scaling.yaml --preset 400M --out jobs/400M train.batch_tokens=32768
```

## The `slurm:` block

Every field, type, and default (`SlurmConfig` in `src/oplm/slurm/config.py`):

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `partition` | string | *required* | `#SBATCH --partition`. |
| `time_limit` | scalar or table | *required* | Wall-clock limit(s); see [`nodes` and `time_limit`](#nodes-and-time_limit-four-accepted-forms). |
| `nodes` | scalar or table | *required* | Node count(s); same four forms. |
| `max_batch_tokens` | map of preset → int | `{}` | Per-preset memory cap on a device's token micro-batch (`resolve_token_plan`; read by token-mode sweeps and `scale`). |
| `max_batch_size` | map of preset → int | `{}` | Per-preset memory cap on per-device sequence batch (`resolve_batch_plan`). |
| `log_dir` | path | *required* | Directory for `--output`/`--error` logs. |
| `env_file` | path | *required* | Shell script `source`d on the batch node at job start; exports `$JOB_WORK_DIR` and storage/W&B credentials. |
| `container_image` | path | *required* | Enroot/Pyxis `.sqsh` container image (`--container-image`). |
| `container_mounts` | list of `host:container` | *required* | Extra bind mounts beyond the automatic `/mnt/home/${SLURM_JOB_USER}` mount added at render time. |
| `install` | string | *required* | Shell command run in-container before training (e.g. `pip install oplm[train]`). |
| `gpus_per_node` | positive int | `8` | `--gres=gpu:N`. |
| `cpus_per_task` | positive int | `128` | `--cpus-per-task`. |
| `mem` | string | `"0"` | `--mem` (`"0"` = all node memory). |
| `exclusive` | bool | `true` | Pass `--exclusive`. |
| `max_concurrent` | positive int | `4` | Array-job throttle (`--array=0-N%max_concurrent`). |
| `account` | string or null | `null` | Optional `--account`. |
| `max_requeues` | positive int | `20` | Requeue budget for the rendered wrapper. |
| `nccl_debug` | string | `"WARN"` | Exported as `NCCL_DEBUG` (`INFO` for verbose rendezvous logs). |

See the `slurm:` block of [`configs/scaling.yaml`](../configs/scaling.yaml) for a complete example
(replace cluster-specific partition, paths, and container for your site). `bool` values are
rejected everywhere an int is expected (`gpus_per_node`, `cpus_per_task`, `max_concurrent`,
`max_requeues`, and every `max_batch_size` / `max_batch_tokens` entry).

## `nodes` and `time_limit`: four accepted forms

Both fields use `PhaseTable` (`src/oplm/slurm/config.py`):

```yaml
nodes: 4                                                # scalar for every job
nodes: {170M: 8, 400M: 8}                               # per preset
nodes: {default: {170M: 8}, confirm: {800M: 8}}         # per phase, then per preset
time_limit: {default: "168:00:00", analyze: "01:00:00"} # per phase, no preset dimension
```

A `default` key distinguishes phase tables from a bare per-preset map. Resolution searches the
requested phase first (exact preset, then `*` wildcard), then falls back to `default` the same way.
`oplm slurm generate` resolves with `phase=None` (scalar or `default`/per-preset only); phase-aware
callers such as `oplm sweep` pass a phase name. If `nodes` has no `default`/wildcard entry (as in
`configs/scaling.yaml`), `--preset` is required unless `--nodes` is passed explicitly.

## Token and batch plan derivation

Phase-aware generators (such as `oplm sweep`) derive per-device micro-batch size and gradient
accumulation from node count and memory caps, raising `ValueError` if a global budget is not
divisible by `world_size = nodes * gpus_per_node`:

- **Token mode (production default):** `resolve_token_plan(*, global_tokens, world_size, max_batch_tokens, width)`
  in `src/oplm/slurm/config.py` splits `global_tokens` across `world_size` replicas into whole
  `width`-token (`model.max_position_embeddings`) packed rows and picks the smallest accumulation
  factor keeping per-device `batch_tokens <= max_batch_tokens`. For example, `4,194,304` tokens
  across `32` GPUs at width `2048` with cap `65,536` resolves to `batch_tokens=65536`,
  `gradient_accumulation_steps=2` (and at `64` GPUs, `batch_tokens=65536`, accumulation `1`).
- **Sequence mode:** `resolve_batch_plan(*, global_examples, world_size, max_batch_size)` finds the
  smallest accumulation dividing `global_examples // world_size` so `per_device_batch <= max_batch_size`.

**`oplm slurm generate` does not call either planner** — it renders the `train.batch_tokens` /
`train.batch_size` / `train.gradient_accumulation_steps` from your config and CLI overrides.

## Rendered launcher and environment

Every rendered job — single-node or multi-node — uses the same `srun` + `accelerate launch` body
(`src/oplm/slurm/render.py:render_job`):

1. **Rendezvous and per-node workdir:** On the batch node, `render_job` sources `env_file`,
   computes `MASTER_ADDR=$(hostname --ip-address)` and `MASTER_PORT=$((10000 + SLURM_JOB_ID % 50000))`
   (separate assignment + `export` so `set -euo pipefail` catches failures), creates `$JOB_WORK_DIR`
   on every allocated node via `srun --nodes=$SLURM_NNODES --ntasks-per-node=1 mkdir -p "$JOB_WORK_DIR"`,
   and exports NCCL/OMP diagnostics (`NCCL_DEBUG`, `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`,
   `TORCH_NCCL_TRACE_BUFFER_SIZE=2000`, `TORCH_NCCL_DUMP_ON_TIMEOUT=1`,
   `TORCH_FR_DUMP_TEMP_FILE`, `OMP_NUM_THREADS=1`).
2. **Training step with signal forwarding:**

```bash
srun --nodes=$SLURM_NNODES --ntasks-per-node=1 \
  --kill-on-bad-exit=1 \
  --export=ALL \
  --container-image=<container_image> \
  --container-mounts=<home-mount>,<mounts> \
  --container-workdir="$JOB_WORK_DIR" \
  --no-container-mount-home \
  bash -c 'trap "" USR1; <install> || exit; \
    accelerate launch \
    --multi_gpu \
    --mixed_precision bf16 \
    --num_machines $SLURM_NNODES \
    --num_processes $((SLURM_NNODES * <gpus_per_node>)) \
    --machine_rank $SLURM_PROCID \
    --main_process_ip "$MASTER_ADDR" \
    --main_process_port $MASTER_PORT \
    -m oplm.train \
    --config <config> & \
    L=$!; trap "pkill -USR1 -P \$L" USR1; while kill -0 $L 2>/dev/null; do wait $L; done; wait $L'
```

Wrapping the container command in single quotes delays expansion of `$SLURM_NNODES`, `$SLURM_PROCID`,
and `$MASTER_ADDR` until each node's container shell runs.

## Job arrays and dependencies

- **Arrays:** `JobSpec` supports `array_size` + `array_index_file` (one run ID per line), adding
  `#SBATCH --array=0-N%<max_concurrent>` and mapping `$SLURM_ARRAY_TASK_ID` to `RUN_DIR`. Because
  one array shares one `#SBATCH --nodes`, jobs with different resource shapes need separate arrays
  (as `oplm sweep` emits per preset). Setting `JobSpec.gres=False` omits `--gres` for CPU-only
  post-processing jobs.
- **Dependencies:** `render_submit_script` chains dependent jobs with `--dependency=afterany:<id>`
  (never `afterok`), so downstream analysis scripts still run to report failed or diverged upstream
  tasks instead of sticking in `DependencyNeverSatisfied`.

## Requeue semantics: drain, budget, and the no-progress guard

Every generated script includes `#SBATCH --requeue`, `#SBATCH --signal=USR1@600`, and
`#SBATCH --open-mode=append` (preserving logs across restarts).

- **Signal delivery:** Slurm delivers `SIGUSR1` (600 s before wall-time or via
  `scancel --signal=USR1 <jobid>`) to the task wrapper, not to torchelastic's rank sessions.
  The rendered command ignores `USR1` in `accelerate launch` and traps `USR1` in the wrapper shell
  to forward it to the ranks via `pkill -USR1 -P $L`. (`SIGTERM` is left untouched for `scancel`.)
  The trainer also reasserts its `SIGUSR1` handler every step against Triton/LLVM overwrites and
  checks `SLURM_JOB_END_TIME` directly ([training.md, *Fault tolerance*](training.md#fault-tolerance)).
- **`.drained` marker vs exit 85:** Training ranks exit `85` on drain, which `accelerate launch`
  flattens to exit `1`. The trainer therefore writes a `.drained` marker in `train.output_dir`; the
  wrapper treats *marker present OR exit 85* as a clean drain and deletes the marker when acting on
  it (and the trainer clears any stale marker at startup).
- **`--kill-on-bad-exit=1`:** Ensures a rank failure on one node tears down peer nodes promptly so
  the batch shell reaches its requeue wrapper instead of hanging in NCCL.
- **Wrapper decisions (`oplm.slurm.render._requeue_wrapper`):**

| Outcome | Wrapper behavior |
| --- | --- |
| exit `0` | Clean completion; logs `training complete` and exits `0`. |
| drain (`.drained` or exit `85`) | Deletes `.drained` and requeues unconditionally while `SLURM_RESTART_COUNT < max_requeues` (bypasses no-progress guard). |
| other nonzero | Requeues only if `SLURM_RESTART_COUNT < max_requeues` **and** committed numeric `checkpoint-<step>` advanced past `.last_requeue_step` (always requeues on first restart `SLURM_RESTART_COUNT == 0`). |

`oplm slurm generate` injects `train.auto_resume=true` into the rendered command so every requeued
attempt picks up from the newest committed checkpoint in `train.output_dir` (an explicit
`train.resume_from` takes precedence).

## `oplm slurm generate`, `submit` and `status`

### `generate`

```text
oplm slurm generate --config FILE --out DIRECTORY [--preset TEXT] [--nodes INT]
                     [--name TEXT] [--time-limit TEXT] [KEY=VALUE]...
```

Writes `<name>.sbatch` and `jobs.json` into `--out`. Rules and details:

- Positional `KEY=VALUE` overrides are appended verbatim after `train.auto_resume=true` and
  **cannot contain single quotes `'`** (the container command is single-quoted `bash -c '...'`).
- `generate` does **not** read `slurm.max_batch_tokens`; when generating presets from
  `configs/scaling.yaml` other than `170M`, pass `train.batch_tokens=<cap>` from that file's
  `slurm.max_batch_tokens` table (and verify node counts in `slurm.nodes` of `configs/scaling.yaml`).
- `--config` is resolved to an absolute path, relative `train.output_dir` is refused (jobs run from
  node-local `$JOB_WORK_DIR`), and a `train.output_dir=` override steers the no-progress guard.
- Always launches `oplm.train` (auto-selecting `EvoTask`, `DistillMLMTask`, `FoldTask`, or
  `MLMTask`; see [fold.md, *Losses and training*](fold.md#losses-and-training) and
  [training.md, *Training tasks (`TrainTask`)*](training.md#training-tasks-traintask)).

```bash
oplm slurm generate --config configs/scaling.yaml --preset 400M --out jobs/400M train.batch_tokens=32768
```

### `submit` and `status`

```bash
oplm slurm submit jobs/400M   # calls sbatch --parsable, records job IDs in jobs.json
oplm slurm status jobs/400M   # queries squeue --jobs (30 s timeout)
```

`status` reports each recorded job as `active`, `finished or unknown`, or `no jobs submitted yet`
before submission. If `squeue` is unavailable or times out, it reports that explicitly and lists
the recorded IDs rather than claiming jobs finished.

## See also

- [training.md](training.md) — training loop, checkpointing, resume, and fault tolerance.
- [config.md](config.md) — full `model.*` / `train.*` / `data.*` reference.
- [mup-lr.md](mup-lr.md) — the μP learning-rate sweep built on this layer.
