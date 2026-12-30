# μP and learning rate

How OPLM scales and tunes its learning rate: μP with Muon, tuned once on the 170M proxy and
reused across every model width, plus the `oplm sweep` funnel. Empirical results and arm tables
live in [methods/optimization.md](methods/optimization.md) and `docs/methods/evidence/`.

Related pages:

- [training.md](training.md): launching runs, schedules, and branching a decay off a checkpoint.
- [slurm.md](slurm.md): the `slurm:` block and job generation that `oplm sweep` builds on.
- [config.md](config.md#μp-maximal-update-parametrization): the `mup_*` fields.
- [architecture.md](architecture.md#μp-hooks): where the model applies μP.

## Recipe

μP + Muon is the default. The tuned set lives across two files (do not change one knob without
re-validating the others):

- `src/oplm/configs/train/base.yaml`: `train.optimizer` (`muon`), `train.muon_adjust_lr_fn`
  (`original`), `train.lr`, `train.mup_depth_lr_exponent`, `train.mup_depth_reference_layers`,
  `train.adamw_lr_mult`, `train.adam_eps`, `train.embedding_weight_decay`, and
  `train.weight_decay_to_init`.
- `src/oplm/configs/model/base.yaml`: `model.mup_enable`, `model.mup_base_width`, and
  `model.mup_output_mult`.

The method:

1. **Base width 768:** `model.mup_base_width` matches the `170M` preset (`m = 1`), where μP is an
   exact identity. Every sweep cell pins `model.mup_base_width=768`.
2. **Tune `train.lr` once at 170M** at the production global token batch, context length, packing,
   and data mix, and rank candidates on held-out loss **after an LR decay**.
3. **Reuse `train.lr` across every preset width.** μP transfers across width (and depth via the
   depth exponent below), not across `tokens_per_step`, context length, or total horizon.

The run-default vs library-fallback split (bare `OplmConfig()` / `TrainConfig()` keep μP off) is in
[architecture.md, *Run defaults and library fallbacks*](architecture.md#run-defaults-and-library-fallbacks).

### Parameterization

Symbols: `d0 = mup_base_width`, `L = num_hidden_layers`, `σ = initializer_range`, fixed
`head_dim = 64` across presets. Per-matrix fan-in multiplier `m_W = fan_in(W) / fan_in_base(W)`
(`OplmConfig.mup_fanin_mult`): `m = hidden_size / d0` for width-`D` inputs, and
`m_ffn = intermediate_size / mup_base_intermediate_size()` for FFN `down_proj` (absorbing
256-rounding exactly). Every rule is a no-op when `model.mup_enable=false` or `m_W = 1`.

| Component | Init std (μP) | Forward multiplier | Muon LR | AdamW LR |
| --- | --- | --- | --- | --- |
| `embed_tokens` (input) | `σ` | ×1 | (AdamW) | `lr` ×1 |
| `q/k/v/o_proj`, `gate/up_proj`, `lm_head.dense`, `evo_head.ins_dense` | `σ/√m_W` | none | `lr` (×1 via `original`) | `lr/m_W` |
| residual writers `o_proj`, `down_proj` | `σ/(√(2L)·√m_W)` | none | `lr` | `lr/m_W` |
| `lm_head.decoder` (readout, untied) | `σ` (constant) | logits ×`mup_output_mult/m` | (AdamW) | `lr` ×1 |
| norms, biases, 3-D Canon kernels, `evo_conditioner.*`/`evo_film.*`/readouts | ones / zeros / `σ` | none | (AdamW) | `lr` ×1 |
| attention softmax / residual add | | `1/√head_dim`, `1/√L` | | |

Optimizer routing (`src/oplm/training/optim.py`, `src/oplm/training/mup.py`):

- **Muon mode (`train.optimizer=muon`):** 2-D hidden matrices go to Muon at constant `lr`
  (excluding embeddings, `lm_head.*`, `evo_head.*`, rank-1 2-D matrices `min(shape) <= 1`,
  identity-initialized recurrence weights, sigmoid gates, AdaLN, and output heads). With
  `train.muon_per_head=true`, per-head Q/K/V slices use unclamped `√(head_dim / d_in)` (`∝ 1/√m`)
  instead of PyTorch's clamped `√(max(1, d_out / d_in))` so width invariance holds. Everything else
  goes to AdamW (`lm_head.dense` and `evo_head.ins_dense` at `lr/m`, others at `lr` ×1), multiplied
  by `train.adamw_lr_mult` (and `evo.evo_head_lr_mult` for `evo_*` params).
- **AdamW-only mode (`train.optimizer=adamw`):** Hidden matrices take `lr/m_W`; embeddings,
  readouts, norms, biases, and 3-D Canon kernels take `lr` ×1.
- **`train.muon_adjust_lr_fn=original` is mandatory under μP + Muon:** `match_rms_adamw` scales by
  `0.2·√(max(d_out, d_in))` (`∝ √width`) and breaks transfer; `build_optimizers` and `oplm sweep`
  reject it when `model.mup_enable=true`.
- **`train.adam_eps` (`1e-15` in `train/base.yaml`):** Prevents small AdamW-routed gradients (Canon
  `conv_b_{q,k}`, QK-norms, `conv_d`) from hitting an ε-floor at large width/depth/batch.

### Depth correction

Parameters inside repeated blocks (`oplm.backbone.layers.*`, both optimizers) get:

```text
effective_block_lr(L) = width_aware_lr * (mup_depth_reference_layers / L) ** mup_depth_lr_exponent
```

Embeddings, final norm, and heads are unaffected. Under `model.residual_scaling=sqrt_num_layers`
(`1/√L` per branch), `L` blocks sum to `∝ η·L^(1/2−e)`, pinning `e = 0.5` with
`mup_depth_reference_layers = 24` (`170M`). Evidence:
[mup-coordinate-check](methods/evidence/mup-coordinate-check/README.md) and
[base-lr-funnel](methods/evidence/base-lr-funnel/README.md).

### Multipliers across the presets

`m = hidden_size / 768`, `m_ffn = intermediate_size / 2048`, and `depth factor = (24 / L) ** 0.5`
(dimensions from `src/oplm/configs/model/presets/*.yaml`):

| Preset | `hidden_size` | `intermediate_size` | `L` | `m` | `m_ffn` | depth factor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `50M` | 512 | 1536 | 16 | 0.67 | 0.75 | 1.225 |
| `170M` | 768 | 2048 | 24 | 1.00 | 1.00 | 1.000 |
| `400M` | 1024 | 2816 | 32 | 1.33 | 1.38 | 0.866 |
| `600M` | 1152 | 3072 | 36 | 1.50 | 1.50 | 0.816 |
| `800M` | 1280 | 3584 | 40 | 1.67 | 1.75 | 0.775 |
| `1B` | 1600 | 4352 | 50 | 2.08 | 2.125 | 0.693 |
| `3B` | 2048 | 5632 | 64 | 2.67 | 2.75 | 0.612 |
| `6B` | 2560 | 6912 | 80 | 3.33 | 3.38 | 0.548 |
| `12B` | 3200 | 8704 | 100 | 4.17 | 4.25 | 0.490 |

### LR vs training length

The optimal base LR decreases with total training horizon (power-law fit `~ steps^-0.33` in
[methods/evidence/lr-vs-training-length/README.md](methods/evidence/lr-vs-training-length/README.md)).
`src/oplm/configs/train/base.yaml` keeps the 24k-step funnel base LR for sweeps and short runs,
while [`configs/scaling.yaml`](../configs/scaling.yaml) sets the horizon-adjusted `train.lr` for
the 1.2M-step mini-prod schedule. Width transfer still holds: the extrapolated value is a base LR
reused unchanged at every preset.

> **Pending:** the production LR for a run of about 10M steps (waiting on #70).

### Decay recipe

The 20% linear decay in the funnel is a ranking device. For production, the decay phase is **20% of
the stable steps, `wsd_linear`, to `min_lr: 0.0`**, keeping optimizer momentum across the
stable-to-decay transition (no momentum reset or second warmup) while switching `data.train` to the
decay anneal mix ([data.md, *Training data*](data.md#training-data)). Linear, sqrt, and cosine
shapes tie at the end of decay; see
[methods/evidence/decay-shape/README.md](methods/evidence/decay-shape/README.md). Branching
mechanics live in [training.md, *Branching a decay off a checkpoint*](training.md#branching-a-decay-off-a-checkpoint).

## Commands

The funnel runs: coordinate check → `smoke` → `coarse` → `refine` (170M) → decay every refine cell
→ `replicate` top two + decay → `confirm` at 800M + decay. From `refine` onward, rank on **decayed**
eval loss (the harness ranks undecayed loss automatically; only `coarse`'s bracket selection is
used from the harness). (`oplm sweep` also exposes `transfer`, `bridge`, and `scale`, which are
unused in this production-batch recipe.)

### Sweep config

1. Copy [`configs/scaling.yaml`](../configs/scaling.yaml) to an absolute path on shared storage
   (e.g. `$HOME/oplm-sweep/sweep.yaml`).
2. Keep one cheap sequence eval under `data.eval` (e.g. `uniref70_gte2` every 500 steps), or pass
   `--metric eval/<name>/loss` to every `oplm sweep <phase>` command if keeping multiple evals.
3. Set `train.wandb_project` for the campaign.
4. Size `slurm:` (`nodes`, `max_batch_tokens`, and `time_limit: {default: ..., analyze: "01:00:00"}`
   so the 1-CPU `analyze` job does not inherit a 7-day limit; see [slurm.md](slurm.md)).

Run generators inside the training container with **absolute** `--config`/`--out` paths (container
workdir is node-local `/tmp`) and pin `oplm` in `slurm.install`. `_write_run_config`
(`src/oplm/sweep/phases.py`) pins `model.mup_enable=true`, `model.mup_base_width=768`,
`train.mup_depth_reference_layers=24`, `train.scheduler=wsd_linear` (`stable_steps = max_steps - warmup_steps`),
`train.save_every = max(1, max_steps // 8)`, `train.save_total_limit=1`, `train.max_epochs=null`,
and in token mode `train.tokens_per_step`, `train.batch_tokens`, derived accumulation, and
`data.pack_sequences=true` (sequence-mode sweeps also pin `model.gradient_checkpointing=true`).

### Run the coordinate check

Run before any sweep and after any change to init, forward multipliers, or optimizer routing:

```bash
CONFIG=$HOME/oplm-sweep/sweep.yaml
SWEEP=$HOME/oplm-sweep/sweeps

oplm sweep coord-check --config $CONFIG \
  --scaling width --widths 384,768,1536 --depth 24 --base-width 768 --out $SWEEP/coord-width
oplm sweep coord-check --config $CONFIG --no-mup \
  --scaling width --widths 384,768,1536 --depth 24 --base-width 768 --out $SWEEP/coord-width-control
oplm sweep coord-check --config $CONFIG \
  --scaling preset_ray --widths 512,768,1024,1280 --base-width 768 --out $SWEEP/coord-ray
oplm sweep coord-check --config $CONFIG \
  --scaling depth --widths 768 --depths 16,24,40,80 --base-width 768 --out $SWEEP/coord-depth
```

`coord-check` inherits optimizer, LR, `adamw_lr_mult`, depth exponent, and `mup_output_mult` from
`--config` (with weight decay zeroed) and writes `coord_check_*.{csv,png}` plus a pass/fail table.

### Smoke, coarse and refine at 170M

```bash
oplm sweep smoke --config $CONFIG --global-tokens 4194304 --out $SWEEP/smoke --submit
oplm sweep coarse --config $CONFIG --from $SWEEP/smoke/phase.json --global-tokens 4194304 \
  --lrs 0.00063,0.001,0.0016,0.0025,0.004,0.0063,0.01,0.016 --out $SWEEP/coarse --submit
oplm sweep refine --config $CONFIG --from $SWEEP/coarse/phase.json --global-tokens 4194304 \
  --out $SWEEP/refine --submit
```

Wait for each phase's dependent `analyze` job before generating the next. `coarse`'s winner must
be interior (not at either grid endpoint) for `refine` to bracket it.

### Decay every refine cell

Branch each finished cell into a 20% linear decay (`D = N / 5`) from `run.yaml` + your `slurm:`
block. Keeping `NODES` matched to the cell's node count preserves the baked
`train.gradient_accumulation_steps` in `run.yaml` (if changing `NODES`, also reset
`train.gradient_accumulation_steps=1` so token-mode accumulation re-derives cleanly; token-mode
cursors reshard across any node count):

```bash
PHASE=refine NODES=4 N=20000 W=2000 D=4000

for run in $SWEEP/$PHASE/runs/*; do
  id=$(basename $run)
  out=$SWEEP/$PHASE-decay/$id
  mkdir -p $out
  { cat $run/run.yaml; awk '/^[^ #]/{p=/^slurm:/} p' $CONFIG; } > $out/decay.yaml
  oplm slurm generate --config $out/decay.yaml --nodes $NODES --name $PHASE-decay-$id \
    --out $out/jobs train.branch_from=$run/output/checkpoint-$N train.output_dir=$out/output \
    train.stable_steps=$((N - W)) train.max_steps=$((N + D)) train.wandb_run_name=$PHASE-decay-$id
  oplm slurm submit $out/jobs
done
```

### Replicate the top two and confirm at 800M

```bash
# Replicate top 2 decayed refine cells (adds seeds 43 & 44)
oplm sweep replicate --config $CONFIG --from $SWEEP/refine/phase.json \
  --candidates 0.0063:1,0.004:1 --out $SWEEP/replicate --submit

# Confirm winner + neighbors at 800M (lr:output_mult:depth_exponent:batch_mult)
oplm sweep confirm --config $CONFIG --from $SWEEP/replicate/phase.json \
  --candidates 0.004:1:0.5:1,0.0063:1:0.5:1,0.01:1:0.5:1 --global-tokens 4194304 \
  --diagnostics --out $SWEEP/confirm --submit
```

Decay the new `replicate` cells (`N=20000, W=2000, D=4000`) and `confirm` cells (`NODES=8, N=10000,
W=1000, D=2000`) with the loop above and rank on decayed eval loss.

### Status, resubmission and phase artifacts

`oplm sweep status $SWEEP/<phase>/phase.json` reports each cell (`complete`, `non-finite`,
`running`, `missing`, `unknown`) and prints an `sbatch --array=...` resubmit command for
incomplete cells; re-rank afterwards with `oplm sweep analyze $SWEEP/<phase>/phase.json`. Pass
`--local` (mutually exclusive with `--submit`) to test a phase sequentially on one node. Each
phase directory holds `phase.json`, `commands.txt`, `jobs/` (`<preset>.sbatch`, `<preset>.jobs`,
`analyze.sbatch`, `submit.sh`), and `runs/<id>/{run.yaml,result.json,output/}`.

### ESM-C funnel

To run the same funnel in AdamW-only μP mode (`src/oplm/configs/train/esm-c.yaml`), merge
`esm-c.yaml` over your sweep config into a separate W&B project and sweep directory:

```bash
python -c "import sys; from omegaconf import OmegaConf as O; \
  O.save(O.merge(O.load(sys.argv[1]), O.load(sys.argv[2])), sys.argv[3])" \
  $HOME/oplm-sweep/sweep.yaml src/oplm/configs/train/esm-c.yaml $HOME/oplm-sweep/sweep-esmc.yaml
```

Run `coord-check`, `smoke`, `coarse` (shifting `--lrs` if `smoke` peaks at `0.0004`), `refine`,
`replicate`, and `confirm` (keeping `depth_exponent = 0.5`, since `esmc` `1/√(L/36)` scales like
`1/√L`). Record winners in `src/oplm/configs/train/esm-c.yaml` (not `base.yaml`).

## What to check

### Coordinate check

At step `t = steps >= 1`, `coord-check` evaluates a two-sided oracle on activation deltas
(`delta_rms = ||h_t - h_0||`) and own-parameter updates (`update_rms = ||ΔW x_0||`) across every
`nn.Linear`, `nn.Embedding`, `CanonConv`, `OplmBlock`, `final_norm`, and `residual_final`:

- `width` mode with μP on: every checked module's `delta_rms` and `update_rms` must be non-zero
  and within `[0.5×, 2.0×]` (`μP oracle holds`). The `--no-mup` control must blow up.
- `depth` and `preset_ray` modes: gates end-to-end feature deltas within `[0.5×, 2.0×]` while
  printing per-block `update_rms` ratios (`~ (L_ref / L)^e`).
- Attention pre-softmax logits live inside SDPA and are not hooked.

### Expected funnel behavior and stability diagnostics

- **Funnel checkpoints:** Reference loss curves and 3-seed / 800M confirmation numbers live in
  [methods/evidence/base-lr-funnel/README.md](methods/evidence/base-lr-funnel/README.md) and
  [methods/evidence/mup-coordinate-check/README.md](methods/evidence/mup-coordinate-check/README.md).
  Always verify that the `coarse` winner is interior and that the decayed `confirm` ranking at 800M
  matches decayed `refine`/`replicate` at 170M.
- **Stability diagnostics (`--diagnostics` / `train.stability_diagnostics=true`):** Logs
  `diag/grad_norm` every log step (when `max_grad_norm > 0`) and runs an eager rank-0 probe every
  `train.stability_probe_every` steps for `diag/residual_rms/{max,mean,argmax_layer,final_layer}`
  and `diag/logit_rms` (no forward hooks, so `train.compile` stays active). Look for flat
  `diag/logit_rms` and spike-free grad norms.

## How to change it

- **Different preset:** Keep `train.lr` unchanged.
- **Different `tokens_per_step`, context length, data mix, or horizon:** Re-run the funnel (or
  extrapolate horizon per [lr-vs-training-length](methods/evidence/lr-vs-training-length/README.md)).
- **Different optimizer or architecture:** Re-run `coord-check` and the full funnel (see
  [ESM-C funnel](#esm-c-funnel)).
- **Coupled μP knobs (`mup_base_width`, `mup_output_mult`, `adamw_lr_mult`, `mup_depth_lr_exponent`,
  `weight_decay_to_init`):** Re-validate together; moving `mup_base_width` changes the LR anchor.
- **μP off:** `model.mup_enable=false` restores standard parameterization (`train.lr` must be tuned
  per size).

## Why and what was ruled out

Every settled choice and its numbers live in [methods/optimization.md](methods/optimization.md):

- **Rank after decay:** Undecayed rankings favor lower LRs and reverse after decay
  ([base-lr-funnel](methods/evidence/base-lr-funnel/README.md)).
- **Proxy at production batch (no `transfer`/`bridge`):** Tuning at `4,194,304` tokens/step removes
  batch transfer, and 800M `confirm` checks width + depth transfer together.
- **Residual gate dropped:** Duplicates sandwich post-norm gain with no loss benefit
  ([residual-gate](methods/evidence/residual-gate/README.md)).
- **`train.weight_decay_to_init` (`0.1`) & `train.adamw_lr_mult` (`0.333`):** Bound post-norm gains
  and AdamW-side weight drift at no measurable loss cost
  ([weight-decay-to-init](methods/evidence/weight-decay-to-init/README.md),
  [adamw-lr-multiplier](methods/evidence/adamw-lr-multiplier/README.md)).
- **Linear decay over sqrt/cosine:** All three tie at end of decay under Muon
  ([decay-shape](methods/evidence/decay-shape/README.md)).
- **Historical pre-token-mode funnel:** Archived at pinned commits
  [LR_SWEEP.md](https://github.com/brineylab/oplm/blob/509494ec100e2defd949e9c41ef2680f64fb2563/docs/LR_SWEEP.md)
  and [MUP.md](https://github.com/brineylab/oplm/blob/509494ec100e2defd949e9c41ef2680f64fb2563/docs/MUP.md).
