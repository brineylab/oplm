# Python cyclic GC runs synchronously across ranks every 500 optimizer steps

**Status:** settled

## Question

Whether to disable automatic CPython cyclic garbage collection inside the main training process
and run rank-synchronized collections (`train.gc_collect_every: 500` in
`src/oplm/configs/train/base.yaml`) instead of leaving CPython's automatic generational GC on
(`train.gc_collect_every: null`). On 16–32 node DDP runs with `train.compile: true`, step times
showed periodic ~250–460-step Gaussian slow waves and multi-day floor creep; had synchronized GC
not removed them without changing held-out loss or growing host memory, automatic GC would have
stayed.

## Arms

Both arms run `oplm` at `28af76c` on the same 32 B200 nodes (256 GPUs, DDP) on `coreweave-alava`,
with `--preset 1B` (`hidden_size=1600`, `num_hidden_layers=50`), `train.tokens_per_step=4194304`
(`train.batch_tokens=16384`, no accumulation), `model.packed_attention=flex`, `train.compile=true`
(`train.compile_dynamic=false`), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, seed 42, the
production `uniref70` (0.05) + `deepclust70` (0.95) sequence mix, and sequence evals every 500
steps.

- **baseline:** `train.gc_collect_every: null`, 1,200 optimizer steps (~4.8 cycles of the 1B
  step-time wave).
- **gc500:** `train.gc_collect_every: 500`, 2,200 optimizer steps (>8 wave periods, four
  synchronized collection boundaries at steps 500, 1000, 1500, and 2000).

## Result

`train.gc_collect_every: 500` eliminates 100% of in-step GC pauses, flattens step time at the
`0.588s` floor across 2,200 steps, cuts mean step time by 16.7% (+20.1% throughput), holds host
RSS flat, and leaves held-out loss unchanged.

Steady-state summary (`train/global_step > 50`; `step_time_*_s` are summary statistics of W&B
`train/step_time_s` across 10-step log windows, `perf/*` are window maxima across all 256 ranks,
and `eval/*` in `results.csv` are at the last eval before run end — step 1000 for `baseline`,
step 2000 for `gc500`):

| Arm | Step | `step_time_median_s` | `step_time_mean_s` | `step_time_p95_s` | `step_time_max_s` | `perf/gc_gen2_max_s` | `perf/gc_max_s` | `perf/gc_sync_s` | `perf/cuda_alloc_retries` | `perf/rss_max_gb` |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 1200 | 0.5891 | 0.7084 | 1.5327 | 1.6237 | 1.2015 | 1.2026 | — | 0 | 5.90 |
| gc500 | 2200 | 0.5878 | 0.5899 | 0.5992 | 0.6424 | 0.0000 | 0.0000 | 0.8467 | 0 | 6.34 |

Under `baseline`, `DDPOptimizer`'s 285 compiled subgraphs and runtime state keep hundreds of
thousands of long-lived Python objects in Generation 2, so each automatic `gc.collect(2)` freezes
one rank's CPU thread for `0.60–1.20s` mid-`forward` (`25 / 115` steady windows, in four waves at
steps `180–250`, `450–520`, `720–800`, and `990–1070`), stalling all 255 peers at DDP bucket
all-reduces. As ranks de-phase over multi-day runs (`256 ranks / ~270 steps ≈ 0.95` Gen-2
collections per step across the world), those waves broaden and raise the step-time floor. Under
`gc500`, `perf/gc_max_s` is `0.0000s` on all `215 / 215` steady windows, `perf/rss_min_gb` and
`perf/rss_max_gb` hold at `5.896 GiB` and `6.339 GiB` (`0.000 GiB` drift from step 510 through
step 2200), and synchronized collections at steps 500/1000/1500/2000 take `1.45s`, `0.88s`,
`0.83s`, and `0.85s` outside the throughput timer (~`0.17%` amortized overhead).

Matched held-out loss at shared evaluation steps:

| Step | `eval/uniref70_gte2/loss` (baseline / gc500) | `eval/deepclust70_gte2/loss` (baseline / gc500) |
|---|---|---|
| 500 | 2.5862 / 2.5863 | 2.5553 / 2.5541 |
| 1000 | 2.4811 / 2.4821 | 2.4576 / 2.4571 |

## Runs

W&B project `thebrineylab/oplm_mini-prod` (`1fzs5cby` and `ogpyazen`). Cluster configs and outputs
under `/mnt/data/briney/oplm-runs/gc-verify-161/` on `coreweave-alava`; Slurm logs at
`/mnt/home/briney/logs/gc-verify-1B-arm1-baseline_38646.{out,err}` and
`/mnt/home/briney/logs/gc-verify-1B-arm2-gc500_38647.{out,err}`. Mechanism:
[training.md](../../../training.md), *Logging and monitoring*. Discussion: brineylab/oplm#161 and
PR #162.

## Caveats

- `baseline` ran 1,200 steps (~4.8 wave periods) and `gc500` ran 2,200 steps (>2,000-step
  verification target); step-500 and step-1000 evaluations are matched.
- At `28af76c`, `GcController.maybe_collect` had no cross-rank barrier before restarting the step
  timer, so rank-to-rank variance in `gc.collect(2)` duration bled ~`0.04s/step` into the single
  post-eval windows `510`, `1010`, `1510`, and `2010` (`0.623–0.642s` vs `≤0.609s` on all other
  211 steady windows). The PR landing the `500` default adds `accelerator.wait_for_everyone()`
  after synchronized collections.
- Both arms ran with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`perf/cuda_alloc_retries = 0`).
