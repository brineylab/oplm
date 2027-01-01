# OPLM config reference

The canonical, field-by-field reference for configuring OPLM models and training
runs. For the *semantics* of the architecture toggles (what `norm_strategy`,
Canon convolutions, or partial RoPE actually do), see
[architecture.md](architecture.md). For the eval harness, see
[evaluation.md](evaluation.md). For the training loop, see
[training.md](training.md). For the data behind `data.*`, see [data.md](data.md).

## Top-level blocks

A run config composes three required blocks plus four optional blocks:

| Block | Backing object | Notes |
| --- | --- | --- |
| `model.*` | `oplm.model.OplmConfig` (HF `PretrainedConfig`) | Model architecture; serialized into `hf/config.json`. |
| `train.*` | `oplm.config.TrainConfig` | Optimizer, schedule, logging, checkpointing, parallelism. |
| `data.*` | `oplm.config.DataConfig` | Datasets, masking, packing, DataLoader, `data.eval`. |
| `distill.*` | `oplm.config.DistillConfig` | Optional 1D/2D teacher distillation ([Distillation fields](#distillation-fields-distill)). |
| `fold.*` | `oplm.config.FoldRunConfig` (+ `fold.model` → `FoldConfig`) | Optional structure-head run ([Fold fields](#fold-fields-fold)). |
| `evo.*` | `oplm.config.EvoRunConfig` | Optional `OPLM.evo` annealing ([Evo fields](#evo-fields-evo)). |
| `slurm.*` | `oplm.slurm.config.SlurmConfig` | Optional Slurm rendering block; tolerated by `load_config` and omitted by `serialize_config` ([slurm.md, *The `slurm:` block*](slurm.md#the-slurm-block)). |

Only `model.*` travels with a saved HF model (`hf/config.json`). Unknown keys in `model.*`,
`train.*`, `data.*`, `distill.*`, `fold.*`, `fold.model`, and `evo.*` raise `ValueError` at
`load_config()` time (`OplmConfig.from_pretrained()` stays permissive for legacy checkpoint metadata).

## Merge order

Config sources are merged in this order; later sources win:

1. In-package defaults — `src/oplm/configs/{model,train,data}/base.yaml` (plus
   `src/oplm/configs/fold/base.yaml` automatically layered next whenever overrides activate a
   non-null `fold:` block)
2. Optional size preset — `--preset {50M,170M,400M,600M,800M,1B,3B,6B,12B}`
3. Optional YAML file — `--config path.yaml`
4. Dotlist overrides — e.g. `model.num_hidden_layers=24 train.lr=3e-4`

Notes:

- `model.head_dim`, `model.intermediate_size`, and `model.rope_dim` / `nope_dim`
  are **derived** from the core dimensions unless you set them explicitly (see
  [Derived fields](#derived-and-validated-fields)).
- `train.config_path` is populated automatically when `--config` is used.
- The `max_length` key under `data:` was **removed**. Use `model.max_position_embeddings` as the
  sequence-length setting; passing `max_length` under `data:` raises an error.

## Config assembly

`oplm.config.OplmConfig` composes `{model, train, data}` plus optional `{distill, fold, evo}`
(and tolerates top-level `slurm:`). `train`, `data`, `distill`, `fold`, and `evo` are OmegaConf
dataclasses; `model` resolves to a dict and instantiates `oplm.model.OplmConfig(**model_dict)`,
which owns derivation and validation (import sites alias it as `OplmModelConfig`).

## Override syntax

```bash
oplm train --preset 170M train.max_steps=100_000 data.train=/data/train.parquet
oplm info --preset 1B model.num_hidden_layers=40
oplm encode SEQ1 SEQ2 --model outputs/run/checkpoint-10000 --override model.attention_dropout=0.0
accelerate launch -m oplm.train --config configs/scaling.yaml train.resume_from=outputs/run/checkpoint-10000
```

Flags: `--preset` (`-p` on Typer CLI), `--config` (`-c` on Typer CLI), and `--name` (`-n` on Typer
CLI; sets **both** `train.wandb_run_name` and `train.output_dir=./<name>` unless explicitly set in
YAML or CLI overrides; `load_config()` itself parses long flags only).

## Size presets

`--preset <name>` loads `src/oplm/configs/model/presets/<name>.yaml`, which sets
only the core dimensions; everything else inherits the defaults below.

| Preset  | Parameters | Layers | Hidden | Heads | Head dim |
|---------|-----------:|-------:|-------:|------:|---------:|
| `50M`   |      ~50M   |     16 |    512 |     8 |       64 |
| `170M`  |     ~170M   |     24 |    768 |    12 |       64 |
| `400M`  |     ~400M   |     32 |   1024 |    16 |       64 |
| `600M`  |     ~625M   |     36 |   1152 |    18 |       64 |
| `800M`  |     ~800M   |     40 |   1280 |    20 |       64 |
| `1B`    |     ~1.6B   |     50 |   1600 |    25 |       64 |
| `3B`    |     ~3.3B   |     64 |   2048 |    32 |       64 |
| `6B`    |       ~6B   |     80 |   2560 |    40 |       64 |
| `12B`   |     ~12.5B  |    100 |   3200 |    50 |       64 |

The `800M`/`1B`/`3B`/`6B`/`12B` YAMLs also carry a commented-out `gradient_checkpointing` block
you can uncomment for large runs; no preset enables it automatically. Run `oplm info --preset <name>`
for exact parameter counts.

## Model fields (`model.*`)

Backed by `oplm.model.OplmConfig`. Defaults shown are the effective defaults
from `src/oplm/configs/model/base.yaml` (the `400M` preset dimensions). The bare `OplmConfig()` fallback is 768 hidden, 12 layers, 12 heads.

### Core dimensions

| Override | Type | Default | Notes |
| --- | --- | --- | --- |
| `model.vocab_size` | `int` | `33` | Tokenizer size. Values other than `33` warn (custom vocabularies are not yet supported). |
| `model.hidden_size` | `int` | `1024` | Residual-stream width. Must be divisible by `num_attention_heads`. |
| `model.num_hidden_layers` | `int` | `32` | Number of transformer blocks. |
| `model.num_attention_heads` | `int` | `16` | Standard multi-head attention (no GQA). |
| `model.head_dim` | `int \| null` | derived | Defaults to `hidden_size // num_attention_heads`. |
| `model.intermediate_size` | `int \| null` | derived | FFN inner width. Defaults to `round_up_to(8/3 · hidden_size, 256)` for `swiglu`/`geglu`, or `round_up_to(4 · hidden_size, 256)` for `relu2`. |
| `model.max_position_embeddings` | `int` | `1024` | Context length used by train, eval, and inference. |

### Shared-layer looping

`num_hidden_layers` counts unique blocks. The selected contiguous range repeats
while its prefix and suffix run once. One loop reproduces ordinary execution.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `model.num_loops` | `int` | `1` | Total executions of each selected layer, not extra repeats. |
| `model.loop_strategy` | `str` | `stack` | Repeat the complete region (`stack`) or each layer (`interleave`). |
| `model.loop_start` | `int` | `0` | Inclusive zero-based start. |
| `model.loop_end` | `int \| null` | `null` | Exclusive end; null means `num_hidden_layers`. |
| `model.loop_input_injection` | `str` | `none` | Prelude-anchor injection at every core revisit (`k >= 1`): `none`, `concat_proj`, `decayed`, or `orthogonal`. |
| `model.loop_gate` | `str` | `none` | Per-pass core residual gate on revisits (`k >= 1`): `none`, `scalar`, or `channel`. |
| `model.loop_gate_init` | `float` | `1.0` | Initial value for `loop_gate` parameters (`0.0` gives exact identity warm-start on revisits). Must be finite; inert unless `loop_gate != none`. |
| `model.loop_untie_norms` | `bool` | `false` | Give each revisit pass (`k >= 1`) of core layers its own block norms and (under `value_residual=learnable`) `value_residual_lambda`. |
| `model.loop_step_conditioning` | `str` | `none` | Core-entry pass conditioning on revisits (`k >= 1`): `none` or `sinusoidal` (zero-init residual FiLM). |

Require positive integer loop counts and `0 <= loop_start < loop_end <=
num_hidden_layers` after resolving null. Booleans and fractional indices/counts
are rejected, including for one loop. Effective depth is
`L + (num_loops - 1) * (loop_end - loop_start)`.

Non-default values of `model.loop_input_injection`, `model.loop_gate`,
`model.loop_untie_norms`, or `model.loop_step_conditioning` require
`model.num_loops >= 2` and `model.loop_strategy == "stack"`. When all four are
at their defaults, execution is bit-for-bit identical to vanilla looping with no
extra parameters.

### Positional encoding

| Override | Type | Default | Notes |
| --- | --- | --- | --- |
| `model.rope_theta` | `float` | `10000.0` | RoPE base frequency. |
| `model.rope_fraction` | `float \| null` | `1.0` | Fraction of `head_dim` rotated by RoPE, in `[0, 1]` (run default `1.0`; dataclass fallback `null` → `1.0`). Used to derive `rope_dim` (rounded to the nearest even integer) and `nope_dim` when both are `null`. After resolution, stores `rope_dim / head_dim`. |
| `model.rope_dim` | `int \| null` | derived | Rotated channels per head. When omitted, resolves to `head_dim − nope_dim` (if `nope_dim` is set) or from `rope_fraction`. Must be even. |
| `model.nope_dim` | `int \| null` | derived | Un-rotated (NoPE) channels per head. When omitted, resolves to `head_dim − rope_dim` (if `rope_dim` is set) or from `rope_fraction`. Setting either `model.nope_dim=32` or `model.rope_fraction=0.5` works standalone. |

### Normalization

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `model.norm_type` | `str` | `layernorm` | `layernorm` or `rmsnorm`. |
| `model.norm_eps` | `float` | `1e-6` | Norm epsilon. |
| `model.norm_strategy` | `str` | `sandwich` | `pre`, `sandwich`, `hybrid`, or `post_sdpa` (run default `sandwich`; dataclass fallback `pre`). |
| `model.qk_norm` | `bool` | `true` | Normalize Q and K before attention. |
| `model.qk_norm_mode` | `str` | `channel` | `channel` (per-head LayerNorm/RMSNorm + fixed `1/√head_dim` scale, the current behavior), `l2` (fp32 L2-normalize over `head_dim` + a learned per-head scale), or `full` (ESM-C's: one bias-free norm over the full `hidden_size`, all heads jointly, + `1/√head_dim`). Inert when `qk_norm=false`. |
| `model.qk_norm_l2_scale_init` | `float \| null` | `null` | `l2` mode only: initial value of the learned per-head scale. `null` initializes to `√head_dim`. Must be positive when set. |
| `model.post_embed_norm` | `bool` | `false` | Apply a norm after the token-embedding lookup. |
| `model.mask_dropout` | `bool` | `false` | Zero every `<mask>` embedding row and rescale surviving embeddings by `(1 − reference_ratio) / (1 − observed_ratio)`. `input_ids` path only; the `inputs_embeds` path is unchanged. |
| `model.mask_dropout_reference_ratio` | `float` | `0.12` | Expected fraction of real tokens that are `<mask>` under the training masking policy (`mask_prob · mask_token_prob`), **not** a fraction of mask tokens to drop. Must satisfy `0 ≤ ratio < 1`. |
| `model.residual_scaling` | `str` | `sqrt_num_layers` | `sqrt_num_layers` (scale each sublayer's residual write by `1/√L`), `esmc` (ESM-C's `1/√(L/36)`), or `none`. |
| `model.residual_gate` | `str` | `none` | Learnable multiplicative gate refining each residual write on top of `residual_scaling`: `none` (no new params), `scalar` (one param per attention/FFN write), or `channel` (`(hidden_size,)` param per write). Run default `none`: under sandwich norm a `channel` gate duplicates the post-norm gain (Oct 2026 μP refresh dropped it at no loss cost). Dataclass fallback `none`. |
| `model.residual_gate_init` | `float` | `1.0` | Initial value for residual gate parameters. Must be finite. |
| `model.attn_output_gate` | `str` | `sigmoid` | Post-SDPA attention output gate (arXiv:2505.06708, G1): `none` (no new params), `sigmoid`, or `silu`. Adds a bias-free `(hidden_size, hidden_size)` `gate_proj` per layer; the merged attention output is multiplied elementwise by `act(gate_proj(x))` before `o_proj`. Run default `sigmoid`; dataclass fallback `none`. |
| `model.value_residual` | `str` | `learnable` | ResFormer value residual (arXiv:2410.17897): `none` (no new params), `fixed` (constant λ buffer, no new params), or `learnable` (one scalar λ per layer after the first). Layer 0 exposes its post-V-norm values `v₁`; every later layer blends `v' = λ·v + (1 − λ)·v₁` right after the V projection. Run default `learnable`; dataclass fallback `none`. |
| `model.value_residual_lambda_init` | `float` | `0.5` | Constant λ under `fixed`; initial value of the learnable λ under `learnable`. Must be finite. Inert when `value_residual=none`. |
| `model.init_scale_output_projections` | `bool` | `true` | Shrink residual-writing projections by `1/√(2L)` at init. |

### Feed-forward and dropout

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `model.ffn_activation` | `str` | `swiglu` | `swiglu` / `geglu` (gated, 3 projections) or `relu2` (non-gated squared-ReLU, 2 projections; derived `intermediate_size` uses ~4·D instead of ~8/3·D for param parity). |
| `model.ffn_bias` | `bool` | `false` | Bias terms on FFN projections. |
| `model.attention_dropout` | `float` | `0.0` | Dropout on attention probabilities. |
| `model.hidden_dropout` | `float` | `0.0` | Dropout on hidden states. |

### Embeddings and MLM head

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `model.tie_word_embeddings` | `bool` | `false` | Tie the MLM decoder to the input embedding. |
| `model.mlm_head_activation` | `str` | `gelu` | `gelu`, `silu`, or `relu`. |

### Canon depthwise convolution (on by default)

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `model.canon_enabled` | `bool` | `true` | Master switch for Canon conv sublayers. Supported under `norm_strategy` in `{pre, sandwich, post_sdpa}`; `hybrid` raises at validation (no outer attention pre-norm for Canon-A). Run default `true`; dataclass fallback `false`. |
| `model.canon_residual` | `bool` | `true` | Use residual Canon updates (`z + Canon(z)`) by default. |
| `model.canon_positions` | `list[str]` | `[A, B, C, D]` | Subset of `{A, B, C, D}`; required and non-empty when `canon_enabled=true`. Position semantics are specified in [architecture.md, *Canon semantics*](architecture.md#canon-semantics). Run default all four positions; dataclass fallback `[]`. |
| `model.canon_kernel_sizes` | `int \| list[int] \| dict` | `7` | `int` broadcasts to every layer; a `list[int]` must have length `num_hidden_layers`; a `dict` uses `schedule: linear` (`min`, `max`) or `schedule: constant` (`value`). All entries must be `≥ 2`. Run default `7`; dataclass fallback `4`. |
| `model.canon_activation` | `str` | `none` | `none`, `silu`, or `gelu`. |

### Fine-tuning heads

Consumed by `OplmForSequenceClassification` / `OplmForTokenClassification`.

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `model.num_labels` | `int` | `2` | Output classes for classification heads. |
| `model.classifier_pool` | `str` | `mean` | `mean` or `cls`; sequence-level pooling. |
| `model.classifier_dropout` | `float` | `0.0` | Dropout before the classifier. |
| `model.pre_head_norm` | `bool` | `false` | Apply a norm before the classification head. |

### Runtime and special tokens

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `model.initializer_range` | `float` | `0.02` | Truncated-normal init std. |
| `model.gradient_checkpointing` | `bool` | `false` | Activation checkpointing in the encoder. |
| `model.gradient_checkpointing_mode` | `str` | `full` | `full` \| `selective` (SAC; see [architecture.md](architecture.md#initialization-huggingface-integration-and-runtime-contract)). Inert unless `gradient_checkpointing=true`. |
| `model.packed_attention` | `str` | `sdpa` | Packed-batch attention kernel: `sdpa`, `flex` (needs `train.compile`, no CPU backward), or `varlen` (Ampere+ CUDA `bf16`/`fp16`, `head_dim <= 256`). Both `flex` and `varlen` require `attention_dropout == 0`. See [architecture.md](architecture.md#attention). |
| `model.pad_token_id` | `int` | `1` | `<pad>`. |
| `model.bos_token_id` | `int` | `0` | `<cls>` (prepended to every sequence). |
| `model.eos_token_id` | `int` | `2` | `<eos>`. |
| `model.unk_token_id` | `int` | `3` | `<unk>`. |
| `model.mask_token_id` | `int` | `32` | `<mask>`. |

### Evolutionary annealing (`OPLM.evo`)

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `model.evo_enabled` | `bool` | `false` | Instantiate `evo_conditioner`, per-block `evo_film`, `evo_lock_embed`, and `evo_head`. When `false`, the model is identical to base `OplmForMaskedLM`. |
| `model.evo_cond_dim` | `int` | `128` | Output bottleneck dimension of the shared `EvoConditioner` MLP (`> 0`). |
| `model.evo_t_min` | `float` | `0.005` | Lower log-time bound for Fourier encoding of remaining evolutionary time (`0 < evo_t_min < evo_t_max`). |
| `model.evo_t_max` | `float` | `2.5` | Upper log-time bound for Fourier encoding of remaining evolutionary time (`> evo_t_min`). |
| `model.evo_prior_sub_rate` | `float` | `0.5` | Initial target substitution rate (via `softplus^-1`) for the rate-head bias (`> 0`, finite). |
| `model.evo_prior_indel_rate` | `float` | `0.05` | Initial target deletion and insertion rate (via `softplus^-1`) for the rate-head biases (`> 0`, finite). |
| `model.evo_max_rate` | `float` | `500.0` | Upper clamp on predicted instantaneous CTMC rates in `fp32` (`> 0`, finite). |

### μP (maximal update parametrization)

μP makes a learning rate tuned on a small proxy model transfer to much larger
models without re-sweeping at every scale. It is **on by default** for `oplm train`
runs (with `train.optimizer=muon`, `train.muon_adjust_lr_fn=original`,
`train.lr=0.0063`), and a no-op at the base width. See [mup-lr.md](mup-lr.md) for the full
recipe and the tune-once-reuse-`train.lr` workflow, and for retuning the ESM-C comparison
recipe (`configs/train/esm-c.yaml`, AdamW-only μP).

> **Run defaults vs. dataclass fallbacks.** The `Default` column below (and in the
> Train table) is the **run default** from `configs/*/base.yaml` — what `oplm train`
> loads. Bare Python construction (`OplmConfig()` / `TrainConfig()`) and
> `from_pretrained` use conservative fallbacks instead (`mup_enable=false`,
> `optimizer=adamw`, `lr=1e-4`, `norm_strategy=pre`, `residual_gate=none`,
> `attn_output_gate=none`, `value_residual=none`, `canon_enabled=false`), so
> direct use and existing checkpoints are unaffected.

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `model.mup_enable` | `bool` | `true` | Master switch (run default; dataclass fallback `false`). When `false`, init, forward multipliers, and per-group LRs are identical to non-μP runs. |
| `model.mup_base_width` | `int` | `768` | `hidden_size` of the proxy/base model where `m = hidden_size / mup_base_width` equals 1. Matches the production sweep's forced 768-wide (170M) anchor; dataclass fallback `512`. Must be `≥ 1`. |
| `model.mup_output_mult` | `float` | `1.0` | Tunable O(1) multiplier on the output logits (applied as `mup_output_mult / m` on the readout matmul path). Run default is the μP refresh winner (Oct 2026); dataclass fallback `1.0`. Must be `> 0`. |

### Derived and validated fields

When omitted, derived fields resolve from the core dimensions:

- `head_dim = hidden_size // num_attention_heads`
- `intermediate_size = round_up_to(8/3 · hidden_size, 256)` (`round_up_to(4 · hidden_size, 256)` for `ffn_activation="relu2"`)
- `rope_dim` and `nope_dim`: if either is set, the other resolves as `head_dim − other`; if both are omitted, `rope_dim` derives from `rope_fraction` (default `1.0` → full RoPE, rounded to the nearest even integer) and `nope_dim = head_dim − rope_dim`

Config construction raises `ValueError` if any of these fail:

- `num_attention_heads > 0` and `hidden_size % num_attention_heads == 0`
- `head_dim · num_attention_heads == hidden_size`
- `rope_fraction`, when set, is finite and in `[0, 1]`
- `rope_dim + nope_dim == head_dim`, both `≥ 0`, and `rope_dim` even
- enum fields (`norm_type`, `norm_strategy`, `qk_norm_mode`, `residual_scaling`,
  `residual_gate`, `attn_output_gate`, `value_residual`, `ffn_activation`,
  `mlm_head_activation`, `canon_activation`, `classifier_pool`,
  `gradient_checkpointing_mode`, `packed_attention`, `loop_strategy`,
  `loop_input_injection`, `loop_gate`, `loop_step_conditioning`) hold valid values
- `packed_attention in {"flex", "varlen"}` rejects `attention_dropout > 0`
- `0 ≤ mask_dropout_reference_ratio < 1`
- `qk_norm_l2_scale_init`, when set, is positive; `residual_gate_init` and
  `value_residual_lambda_init` are finite
- when `canon_enabled`, `canon_positions` is a non-empty, duplicate-free subset
  of `{A, B, C, D}`
- `mup_base_width ≥ 1` and `mup_output_mult > 0`
- `evo_cond_dim > 0`, `evo_t_min` and `evo_t_max` finite with `0 < evo_t_min < evo_t_max`, and `evo_prior_sub_rate`, `evo_prior_indel_rate`, `evo_max_rate` finite and `> 0`

## Train fields (`train.*`)

Backed by `oplm.config.TrainConfig`.

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `train.max_steps` | `int` | `50_000` | Step budget; used when `max_epochs` is unset. |
| `train.max_epochs` | `int \| null` | `null` | Optional epoch-based stop. |
| `train.batch_size` | `int` | `32` | Per-process batch size, before accumulation (eval batch size in token mode). |
| `train.tokens_per_step` | `int \| null` | `null` | Token mode, with `train.batch_tokens`: global token capacity per optimizer step. Must be a multiple of `batch_tokens` × processes; the quotient becomes `gradient_accumulation_steps` at startup. Needs `max_steps` (not `max_epochs`) and `data.pack_sequences: true`. |
| `train.batch_tokens` | `int \| null` | `null` | Token mode: each process's micro-batch capacity, a multiple of `model.max_position_embeddings` (rows × width). Every micro-batch is exactly that shape. `train.batch_size` then only sizes eval batches. |
| `train.batch_schedule` | `list[dict] \| null` | `null` | Token mode only: optional token-indexed batch-size ramp. List of `{tokens: N, tokens_per_step: M}` milestones with strictly increasing `tokens > 0` and each `tokens_per_step` divisible by `batch_tokens` × processes. Switches `gradient_accumulation_steps` at the optimizer step after cumulative `tokens_seen` reaches `tokens`. |
| `train.gradient_accumulation_steps` | `int` | `1` | Must be `≥ 1`. |
| `train.optimizer` | `str` | `muon` | `adamw` or `muon` (hybrid Muon + AdamW). Run default `muon` (dataclass fallback `adamw`). |
| `train.lr` | `float` | `0.0063` | Peak learning rate. With μP on (the default) this is the **μP base LR** (μP refresh winner, Oct 2026, at 4M tokens/step) — it transfers across width, so do not retune per size; retune if μP is disabled or the batch is very different. Dataclass fallback `1e-4`. |
| `train.min_lr` | `float` | `0.0` | Must be `≥ 0` and `≤ lr`. |
| `train.weight_decay` | `float` | `0.01` | Decoupled weight decay. |
| `train.adam_beta1` | `float` | `0.9` | AdamW β₁ (also Muon's auxiliary AdamW). |
| `train.adam_beta2` | `float` | `0.98` | AdamW β₂. |
| `train.adam_eps` | `float` | `1e-15` | AdamW ε (avoids the ε-floor on small residual-block gradients at large width, depth, and batch size). Run default `1e-15`; dataclass fallback `1e-8`. |
| `train.muon_adjust_lr_fn` | `str` | `original` | `match_rms_adamw` or `original`. Run default `original` (required by μP+Muon); dataclass fallback `match_rms_adamw`. |
| `train.muon_momentum` | `float` | `0.95` | Must be `≥ 0`. |
| `train.muon_nesterov` | `bool` | `true` | Muon Nesterov momentum. |
| `train.muon_ns_steps` | `int` | `5` | Newton–Schulz steps; must be `≥ 1`. |
| `train.muon_per_head` | `bool` | `false` | Per-Head Muon (Kimi K3 §2.5): orthogonalize attention `q_proj`/`k_proj`/`v_proj` weights independently per head (`(num_heads, head_dim, hidden_size)`) with spectral `√(head_dim / hidden_size)` scaling under `muon_adjust_lr_fn=original` to preserve μP width transfer. On fold models (`train.optimizer=muon`), orthogonalizes `q_proj`/`k_proj` using each attention module's `heads` attribute. DDP only (incompatible with `train.parallelism=hsdp`). |
| `train.mup_depth_lr_exponent` | `float` | `0.5` | Repeated-block LR exponent; finite and `>= 0`. Zero is a no-op; the run default `0.5` is the sweep-verified correction (no-op at the 24-layer reference depth). Dataclass fallback `0.0`. |
| `train.mup_depth_reference_layers` | `int` | `24` | Reference layer count in `(reference/L)^exponent`; must be `>= 1`. |
| `train.adamw_lr_mult` | `float` | `0.333` | Multiplier on the AdamW-side LR only (under Muon: embeddings, head, norms, biases, residual gates, Canon kernels; under `adamw`: every group). Muon matrices are untouched. Must be finite and `> 0`. Run default `0.333` (μP refresh); dataclass fallback `1.0`. |
| `train.embedding_weight_decay` | `float` | `0.01` | Decoupled weight decay on the token embedding, toward 0 (`0`: undecayed). Finite and `>= 0`. Run default `0.01`; dataclass fallback `0`. |
| `train.weight_decay_to_init` | `float` | `0.1` | Decoupled weight decay toward each parameter's initial value: norm gains toward 1, residual gates toward `model.residual_gate_init`, biases toward 0 (`0`: undecayed). Value-residual lambdas and L2 QK scales are never decayed. Finite and `>= 0`. Turning this or `embedding_weight_decay` on or off changes the AdamW param groups, so a resume or branch must keep the setting (on or off) its checkpoint was saved with; changing a nonzero value is fine. Run default `0.1`, which bounds the sandwich post-norm gains on long runs; dataclass fallback `0`. |
| `train.max_grad_norm` | `float` | `1.0` | Set `0` to disable clipping. |
| `train.scheduler` | `str` | `warmup_linear` | `warmup_linear`, `warmup_cosine`, `wsd_linear`, `wsd_cosine`, `wsd_sqrt`, or `wsd_power`. |
| `train.warmup_steps` | `int` | `5_000` | Must be `≥ 0`. |
| `train.stable_steps` | `int` | `0` | WSD plateau / pre-decay length; must be `≥ 0`. |
| `train.wsd_power_alpha` | `float` | `0.5` | `wsd_power` decay exponent (`(1 + elapsed / scale)^(-alpha)`); must be finite and `> 0`. |
| `train.wsd_power_tokens` | `int \| null` | `null` | `wsd_power` token scale `D_0` (must be `> 0` when set). Makes the power-law pre-decay token-indexed (batch-size invariant); `null` falls back to step-indexed scaling by `max(1, warmup_steps)`. |
| `train.log_every` | `int` | `10` | Train-metric logging cadence (optimizer steps). |
| `train.eval_every` | `dict \| null` | `null` | Default eval cadence for datasets that omit `every`. Exactly one of `{steps: N}` / `{tokens: N}`. `null` resolves to `{steps: 10_000}`. |
| `train.wandb_project` | `str` | `oplm` | W&B project. |
| `train.wandb_run_name` | `str \| null` | `null` | W&B run name (also settable via `--name`). |
| `train.wandb_enabled` | `bool` | `true` | Toggle W&B logging. |
| `train.save_final` | `bool` | `true` | Write a final checkpoint when training completes, even if the last step is not a multiple of `save_every`. Skipped when the last step already saved. |
| `train.save_every` | `int` | `10_000` | Checkpoint cadence (optimizer steps). |
| `train.save_total_limit` | `int` | `3` | Rolling checkpoints to keep. Permanent checkpoints (see `keep_every_n_steps` / `keep_every_n_hours`) are exempt from both the count and rotation. |
| `train.init_from` | `str \| null` | `null` | Weights-only warm start for a fresh stage (looped stage or `OPLM.evo`) from a local HF export or `<ckpt>` (`hf/`). Restores weights/buffers only; mutually exclusive with `branch_from` and overridden by a resolved `resume_from`/`auto_resume`. See [training.md](training.md#training-a-separate-looped-stage). |
| `train.resume_from` | `str \| null` | `null` | Path to a checkpoint directory. Explicit; wins over `auto_resume`. |
| `train.branch_from` | `str \| null` | `null` | Branch a new run off a checkpoint's full state with **this** config's LR/schedule/weight decay; needs a fresh `output_dir` ([training.md](training.md#branching-a-decay-off-a-checkpoint)). |
| `train.save_every_minutes` | `int \| null` | `null` | Optional wall-clock checkpoint interval in minutes (`> 0`), in addition to `save_every`. |
| `train.keep_every_n_steps` | `int \| null` | `null` | Exempt checkpoints on multiples of N steps from `save_total_limit` rotation (`> 0`). |
| `train.keep_every_n_hours` | `float \| null` | `null` | Exempt a checkpoint at least N wall-clock hours after the previous permanent one (`> 0`). |
| `train.auto_resume` | `bool` | `false` | Resume from the newest committed checkpoint in `output_dir` (injected `true` by `oplm slurm generate`). |
| `train.resume_data_position` | `bool` | `true` | Data-exact cursor replay (`false` restarts epoch at row 0; see [training.md, *Resuming on different hardware*](training.md#resuming-on-different-hardware)). |
| `train.dist_timeout_minutes` | `int` | `15` | Process-group collective timeout in minutes (`> 0`). |
| `train.remote_checkpoint_uri` | `str \| null` | `null` | Optional fsspec URI (`s3://`, `gs://`, `file://`) for background checkpoint mirroring ([training.md, *Remote checkpoint mirror*](training.md#remote-checkpoint-mirror)). |
| `train.ema_decay` | `float \| null` | `null` | EMA decay in `(0, 1)` for trainable weights; adds `ema.pt` + `hf_ema/`. DDP only (refused under `hsdp`). |
| `train.parallelism` | `str` | `ddp` | `ddp` or `hsdp` (FSDP2 2-D mesh, requires world size `> 1`). `hsdp` refuses **six** combinations: configured `data.eval`, `mixed_precision=fp16`, `stability_diagnostics` with `stability_probe_every > 0`, `ema_decay != null`, `weight_diag_every > 0`, and `muon_per_head=true` under `optimizer=muon` ([training.md, *Fault tolerance*](training.md#fault-tolerance)). |
| `train.ddp_bucket_cap_mb` | `int \| null` | `256` | DDP gradient bucket cap in MB (run default `256`; dataclass fallback `null` → PyTorch 25 MB; ignored under `hsdp`). |
| `train.seed` | `int` | `42` | Global seed. |
| `train.output_dir` | `str` | `outputs` | Base directory for logs and checkpoints (overridden to `./<name>` by `--name` unless set explicitly). |
| `train.mixed_precision` | `str` | `bf16` | `bf16`, `fp16`, or `no`. |
| `train.compile` | `bool` | `false` | Enable `torch.compile` (opt-in; adds first-step latency). |
| `train.compile_mode` | `str` | `default` | Compile mode: `default` \| `reduce-overhead` \| `max-autotune` \| `max-autotune-no-cudagraphs`. |
| `train.compile_dynamic` | `bool \| null` | `true` | `torch.compile(dynamic=...)`: `true` = one dynamic graph (default), `false` = static graph per shape (best with `data.pad_to_multiple_of` to bound shapes), `null` = Dynamo auto. When `false`, the trainer raises `torch._dynamo.config.cache_size_limit` to accommodate the expected number of shape buckets. |
| `train.weight_diag_every` | `int` | `0` | Every N optimizer steps, log per-group weight RMS (`diag/weight_rms/<group>`) and update-RMS / weight-RMS (`diag/update_ratio/<group>`); groups are `embed`, `head_dense`, `head_decoder`, `attn`, `mlp`, `norm_gain`, `residual_gate`, `canon`, `bias`, `other`. `0` disables. Use a multiple of `log_every`. `ddp` only (refused under `hsdp`). Backfill from checkpoints offline with `oplm weight-rms <ckpt>...`. See [training.md, *Logging and monitoring*](training.md#logging-and-monitoring). |
| `train.stability_diagnostics` | `bool` | `false` | Attach the stability-diagnostics callback: logs the pre-clip global grad norm every log, and every `stability_probe_every` logs runs one eager diagnostic forward on the unwrapped model recording per-depth residual-stream RMS, output-logit RMS and attention entropy under `diag/*`. For deep-model μP debugging. Refused with `hsdp` when `stability_probe_every > 0`. |
| `train.stability_probe_every` | `int` | `25` | Probe cadence in log emissions. `0` logs only the grad norm. Must be `≥ 0`; consulted only when `stability_diagnostics` is `true`. |
| `train.profile_start` | `int \| null` | `null` | Opt-in profiling: from this optimizer step, CUDA-sync-time each phase of `profile_steps` steps, then `torch.profiler`-trace the next `profile_steps` steps; results go to `<output_dir>/profile/`. Also times all-reduces at train start. `null` disables. Must be `≥ 1` when set. |
| `train.profile_steps` | `int` | `20` | Length of each profiling window; must be `≥ 1`. |
| `train.throughput_warmup_steps` | `int` | `50` | Exclude the first N optimizer steps from throughput accounting (covers compile/warmup latency). Set to `0` to include all steps. Must be `≥ 0`. |
| `train.peak_tflops` | `float \| null` | `null` | Device peak throughput in TFLOPs (e.g. `1979.0` for H100 BF16). When set, the trainer also logs `train/mfu` (achieved TFLOPs / peak). `null` → log only `train/achieved_tflops`. Must be `> 0` when set. |
| `train.gc_collect_every` | `int \| null` | `500` | Disable automatic Python cyclic GC in the training process (keeping automatic GC enabled in `DataLoader` workers) and run rank-synchronized `gc.collect(1)` every N optimizer steps plus full `gc.collect(2)` at eval/checkpoint boundaries and every `10 * N` steps, followed by a cross-rank barrier outside step-time accounting (`perf/gc_sync_s`). Run default `500` (dataclass fallback `null`, which leaves automatic GC untouched). Must be an `int > 0` when set. See [training.md, *Logging and monitoring*](training.md#logging-and-monitoring). |
| `train.config_path` | `str \| null` | `null` | Auto-populated with the source path passed to `--config`. |

## Data fields (`data.*`)

Backed by `oplm.config.DataConfig`.

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `data.train` | `str \| dict \| null` | `null` | A single parquet path/directory, or a named map of `{path, fraction}` (see below). |
| `data.eval` | `dict \| null` | `null` | Named map of eval datasets (see [Eval datasets](#eval-datasets)). |
| `data.anchor_train` | `str \| dict \| list[dict] \| null` | `null` | Optional anchor training dataset(s) for `EvoTask` (MLM or 1D+2D distillation anchor). Accepts the same `str` / `{name: {path, fraction, sample_members?}}` shapes as `data.train`, or a list of `{path, name?, fraction?, sample_members?}` dicts. Required when `evo.anchor_fraction > 0`. |
| `data.mask_prob` | `float` | `0.15` | Fraction of eligible positions selected for masking. |
| `data.mask_token_prob` | `float` | `0.8` | Of masked positions, fraction replaced with `<mask>`. In `[0, 1]`. |
| `data.random_token_prob` | `float` | `0.1` | Of masked positions, fraction replaced with a random amino acid. `mask_token_prob + random_token_prob ≤ 1`; the remainder is left unchanged. |
| `data.weighted_masking` | `bool` | `false` | Honor a per-row `masking_weights` column when selecting positions. |
| `data.pack_sequences` | `bool` | `false` | Training batches only: pack each batch's sequences back to back into as few rows of at most `model.max_position_embeddings` tokens as fit. The model keeps sequences apart (block-diagonal attention, Canon taps stop at boundaries), so the loss is unchanged. `train.batch_size` still counts sequences. Eval batches are never packed. See [data.md, *Truncation, padding, packing*](data.md#truncation-padding-packing). |
| `data.pad_to_multiple_of` | `int \| null` | `null` | Pad each batch to the smallest multiple of N ≥ batch-longest sequence. `null` = pad to batch-longest (default behavior). Must be `≥ 1` when set. **Divisibility requirement:** `model.max_position_embeddings % pad_to_multiple_of == 0` is enforced at config load to prevent position-id overflow. Pairs with `train.compile_dynamic=false` + large N (64/128/256) to bound the Dynamo shape space to a small fixed set of static graphs. |
| `data.num_workers` | `int` | `4` | DataLoader workers. |
| `data.pin_memory` | `bool` | `true` | Pin host memory for batches. |
| `data.prefetch_factor` | `int` | `4` | Batches prefetched per worker. |
| `data.shuffle_shards` | `bool` | `true` | Shuffle row-group order across all shards (including single multi-row-group Parquet files). |
| `data.shuffle_rows` | `bool` | `true` | Shuffle rows within each row group. |
| `data.reshuffle_on_refill` | `bool` | `true` | Reshuffle exhausted mixed sources on refill (`false` replays epoch order). |
| `data.drop_last` | `bool` | `true` | Equalize row counts across `(rank, worker)` streams and drop partial tail batches. |

### Training data format

`data.train` accepts a single `.parquet` file or shard directory, or a named map of either bare
paths (`{name: "/path"}`) or `{path, fraction?, sample_members?}` entries (fractions normalize to
`1.0`; omitted fractions split the remainder evenly). `sample_members` (`false` | `true` |
`"uniform"` | `"subcluster"` | `"subcluster_rep"`) is incompatible with `data.weighted_masking`
and distilled shards, and is excluded from `data_fingerprint` so flipping it on `branch_from`
preserves the cursor. See [data.md, *Dataset formats*](data.md#dataset-formats) for Parquet
schemas.

## Eval datasets

Each entry under `data.eval` is keyed by a name you choose:

```yaml
data:
  eval:
    heldout:
      path: /data/eval_sequences.parquet
      type: sequence
```

Shared keys on every entry:

- `path` — file or directory consumed by the task.
- `type` — one of `sequence`, `structure`, `antibody_cdr3`, `proteingym`,
  `proteingym_clinical`, `proteingym_indels`, `evo_bridge`, `fold_monomer`,
  `fold_complex`, `tape`, `proteinglue`, `everest`.
- `every` — optional per-dataset cadence: exactly one of `{steps: N}` /
  `{tokens: N}`, plus optional `at_start` (default `false`) and `at_end`
  (default `true`). Datasets that omit `every` inherit `train.eval_every`.
- `metrics` — optional list of metric names to keep.

Task-specific keys sit at the **same level** as `path` and `type` (not nested
under `extra:`). See [evaluation.md](evaluation.md) for the full harness
documentation.

### sequence

Masked-language-model metrics (loss, accuracy, perplexity) over the same parquet
schema as training data. No task-specific keys.

### structure

Unsupervised contact prediction — `precision_at_L{,_2,_5}` from the model's
categorical Jacobian over PDB/CIF structures.

| Key | Type | Default | Notes |
| --- | --- | --- | --- |
| `contact_threshold` | `float` | `8.0` | Contact distance threshold (Å). |
| `min_seq_sep` | `int` | `24` | Minimum sequence separation for scoring (long-range contacts, matching the reference paper). |
| `l_divisor` | `int` | `1` | Score the top `L / l_divisor` contacts. |
| `use_cbeta` | `bool` | `true` | Use virtual C-β distances. |
| `categorical_jacobian_sample_size` | `int \| null` | `null` | Optional deterministic subset of structures (the Jacobian costs `L × 20` forwards each). |
| `categorical_jacobian_sample_seed` | `int` | `42` | Seed for subset sampling. |
| `categorical_jacobian_mutation_batch_size` | `int` | `20` | Mutant sequences per Jacobian forward pass. |
| `max_structures` | `int \| null` | `null` | Optional cap on structures loaded. |
| `coevolution` | `str \| null` | `null` | Path to the coevolution folder (MSA Potts couplings); enables the [coevolution metrics](evaluation.md#coevolution-metrics). |

### antibody_cdr3

Per-position masked-LM metrics over antibody CDR3 residues, by chain type (see
[evaluation.md](evaluation.md), *antibody_cdr3*). Reads one parquet file with `sequence`,
`locus` and `cdr_mask_aa`.

| Key | Type | Default | Notes |
| --- | --- | --- | --- |
| `mask_batch_size` | `int` | `256` | Masked sequences per forward pass; must be in `[1, 4096]`. |

### proteingym

Zero-shot DMS variant-effect prediction — `spearman`, `spearman_single`,
`spearman_multi`, `auroc` (vs `DMS_score_bin`), and `top_k_precision`,
macro-averaged across assays (`spearman_single` and `spearman_multi` are omitted
when no scorable assay provides that split). Reads a directory of DMS substitution
CSVs (`mutant`, `DMS_score`, `mutated_sequence`; optional `DMS_score_bin`); the
wild-type is reconstructed from `mutated_sequence`.

| Key | Type | Default | Notes |
| --- | --- | --- | --- |
| `scoring` | `str` | `masked_marginals` | `masked_marginals` (mask each mutated position), `wt_marginals` (single wild-type forward), or `ctmc` (bidirectional CTMC rate ratio; requires `model.evo_enabled=true`). |
| `mask_batch_size` | `int` | `64` | Sequences per forward pass (`masked_marginals` / `ctmc`); in `[1, 1024]`. Also accepts fallback alias `batch_size`. |
| `top_k_fraction` | `float` | `0.1` | Top fraction (by `DMS_score`) for `top_k_precision`; must be in `(0, 1]`. |
| `max_assays` | `int \| null` | `null` | Optional cap on assays (CSV files) loaded. |
| `t_vep` | `float` | `0.05` | Probe evolutionary time when `scoring=ctmc`; finite and `> 0`. |

### proteingym_clinical

Zero-shot clinical-variant pathogenicity — `auroc` (Pathogenic vs Benign),
macro-averaged across per-protein assays. Reads a directory of one-protein
clinical-substitution CSVs (`protein_sequence`, `mutant`, `DMS_bin_score`).

| Key | Type | Default | Notes |
| --- | --- | --- | --- |
| `scoring` | `str` | `masked_marginals` | `masked_marginals` (mask each mutated position), `wt_marginals` (single wild-type forward), or `ctmc` (bidirectional CTMC rate ratio; requires `model.evo_enabled=true`). |
| `mask_batch_size` | `int` | `64` | Sequences per forward pass (`masked_marginals` / `ctmc`); in `[1, 1024]`. Also accepts fallback alias `batch_size`. |
| `max_assays` | `int \| null` | `null` | Optional cap on assays (CSV files) loaded. |
| `t_vep` | `float` | `0.05` | Probe evolutionary time when `scoring=ctmc`; finite and `> 0`. |

### proteingym_indels

Zero-shot DMS or clinical indel variant-effect prediction via bidirectional CTMC
VEP (`spearman`, `auroc`, `top_k_precision`, plus `pooled_auroc` when `clinical=true`).
Requires `model.evo_enabled=true`.

| Key | Type | Default | Notes |
| --- | --- | --- | --- |
| `max_assays` | `int \| null` | `null` | Optional cap on assays (CSV files) loaded (`≥ 0` when set). |
| `clinical` | `bool` | `false` | Load clinical indel CSVs (`DMS_score_bin` or `DMS_bin_score`; `mutated_sequence` or `protein_sequence_mutated`), negate CTMC LLR so pathogenic variants score higher, and add `pooled_auroc` to the default metrics. |
| `t_vep` | `float` | `0.05` | Probe evolutionary time passed to `score_variants_ctmc`; finite and `> 0`. |
| `batch_size` | `int` | `32` | Mutant sequences per forward pass; in `[1, 1024]`. |
| `top_k_fraction` | `float` | `0.1` | Top fraction for `top_k_precision`; in `(0, 1]`. |
| `length_normalize` | `bool` | `true` | Add `(len(mut) - len(wt)) * ln(20)` to each CTMC LLR (before clinical negation) to cancel the per-residue insertion alphabet-entropy offset. |

### evo_bridge

Held-out Layer 2 pair bridge loss (including Mode 1a/1b and distance-bin
breakdowns), overall/per-op/per-bin rate calibration, AA distribution entropies,
Mode 1a budget MAE, Chapman–Kolmogorov (`0.6` vs `2 × 0.3`) rollout consistency,
lightweight Mode 1b/1a rollout probes, and optional mini-tree conservation/site-rate
diagnostics. Requires `model.evo_enabled=true`.

| Key | Type | Default | Notes |
| --- | --- | --- | --- |
| `seed` | `int` | `42` | Deterministic RNG seed (`≥ 0`). |
| `max_pairs` | `int \| null` | `null` | Optional deterministic subsample cap on held-out pairs (`≥ 0` when set). |
| `batch_size` | `int` | `32` | Sequences per eval batch; in `[1, 1024]`. |
| `ck_num_sequences` | `int` | `256` | Unique sequences used for the Chapman–Kolmogorov rollout (`≥ 0`; `0` skips rollout). |
| `ck_dt_max` | `float` | `0.05` | Maximum `tau`-leaping step size during rollout probes and mini-tree simulation; finite and `> 0`. |
| `rollout_num_sequences` | `int` | `64` | Unique sequences used for the Mode 1b (`t=0.3`, `t=0.6`) and Mode 1a (`sub_budget=0.15`, `indel_budget=0.0`, locked interior span) rollout probes (`≥ 0`; `0` disables rollout probes). |
| `trees_dir` | `str \| null` | `null` | Optional path to a held-out tree bundle directory (`<family>.nwk` + `<family>.{a3m,a3m.gz,fa,fasta}`) or JSON/JSONL manifest. When set, adds opt-in `mini_tree_jsd` and `mini_tree_site_rate_spearman` to the default metrics. |
| `tree_max_families` | `int` | `16` | Maximum held-out families sampled from `trees_dir` (`≥ 1`). |
| `tree_max_leaves` | `int` | `32` | Maximum leaves retained per family tree (deterministically pruned while preserving branch lengths; `≥ 2`). |

### fold_monomer and fold_complex

Structure-head evaluation on pre-tokenized `STRUCTURE_SCHEMA` v2 Parquet files or
shard directories (run on `OplmForFolding` models during fold training or offline via
`oplm fold eval --mode monomer|complex`). Metric definitions live in
[fold.md, *Held-out evaluation*](fold.md#held-out-evaluation).

`fold_monomer` options:

| Key | Type | Default | Notes |
| --- | --- | --- | --- |
| `max_targets` | `int \| null` | `null` | Optional cap on monomer targets scored (`≥ 1` when set). |
| `max_length` | `int \| null` | `null` | Optional max chain length (`null`: model `lm_max_chain_length`, default `1024`). |
| `num_loops` | `int \| null` | `null` | Recurrence iterations (`null`: checkpoint default). |
| `num_steps` | `int \| null` | `null` | Sampler steps (`null`: checkpoint default). |
| `num_samples` | `int` | `1` | Diffusion samples per target. |
| `seed` | `int` | `0` | Deterministic sampling seed. |

`fold_complex` options:

| Key | Type | Default | Notes |
| --- | --- | --- | --- |
| `max_tokens` | `int \| null` | `null` | Skip complexes with more than `max_tokens` tokens (`≥ 1` when set). |
| `limit` | `int \| null` | `null` | Score only the first `limit` eligible complexes (`≥ 1` when set). |
| `num_samples` | `int` | `1` | Diffusion samples per complex (scores Top-1 and Oracle). |
| `num_loops` | `int \| null` | `null` | Recurrence iterations (`null`: checkpoint default). |
| `num_steps` | `int \| null` | `null` | Sampler steps (`null`: checkpoint default). |
| `seed` | `int` | `0` | Deterministic sampling seed. |
| `pad_to_multiple` | `int \| null` | `null` | Token padding multiple (`null`: `128` on CUDA, none on CPU). |
| `compute_dockq` | `bool` | `true` | Score polymer interfaces with lazy-imported `DockQ` (`oplm[fold-eval]`) when installed. |

### tape, proteinglue, everest

Registered but currently documented stubs; they consume no task-specific keys
yet. See [evaluation.md](evaluation.md), *Tasks and metrics* for status.

## Distillation fields (`distill.*`)

Backed by `oplm.config.DistillConfig`; optional per-residue 1D teacher-logit KL and/or 2D
contact-pair distillation for MLM runs
([training.md, *Training tasks (`TrainTask`)*](training.md#training-tasks-traintask)).
The block is absent (`null`) by default, leaving plain MLM training, collation, and batch
keys untouched. Setting both `fold:` and `distill:` raises a `ValueError` at load and
trainer-construction time. When `distill.contact_weight > 0`, `distill.contact_layers` must
not exceed the model's effective layer depth (`len(resolve_layer_execution_order(...))`),
also validated at config load and trainer construction. On-disk Parquet column requirements
are in [data.md, *Dataset formats*](data.md#dataset-formats).

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `distill.alpha` | `float` | `0.5` | Weight of the temperature-scaled KL term on distilled masked tokens (CE weight on those tokens is `1 - alpha`); finite, in `[0, 1]`. `0.0` matches plain MLM loss and gradients (useful for 2D-only runs when `contact_weight > 0`, or logging `train/loss_kl` and `train/distill_frac` without 1D KL gradients). |
| `distill.temperature` | `float` | `1.5` | Softmax temperature `T` applied to both student and teacher 20-channel logits (divergence is scaled by `T²`); finite, `> 0`. |
| `distill.loss_type` | `str` | `forward_kl` | Divergence between teacher `p` and student `q` at temperature `T`: `forward_kl` (`KL(p \|\| q)`, mean-seeking), `reverse_kl` (`KL(q \|\| p)`, mode-seeking), or `js` (Jensen-Shannon `0.5·KL(p \|\| m) + 0.5·KL(q \|\| m)`). |
| `distill.teacher_alphabet` | `str` | `ARNDCEQGHILKMFPSTWYV` | 20-character permutation of the uppercase canonical amino acids giving the teacher payload's channel order (default matches `msa-pairformer`). Mapped dynamically to `OplmTokenizerFast` token IDs rather than assuming ESM-C order. |
| `distill.min_neff` | `float \| null` | `null` | Optional minimum `teacher_neff` threshold; finite `≥ 0` when set. Shards carrying `teacher_logits` or `teacher_contacts` must include `teacher_neff`; rows with missing, non-finite, or smaller values fall back to plain CE / skip contact supervision. |
| `distill.min_neff_sqrt_l` | `float \| null` | `null` | Optional minimum `teacher_neff_sqrt_l` threshold; finite `≥ 0` when set. Shards carrying `teacher_logits` or `teacher_contacts` must include `teacher_neff_sqrt_l`; rows with missing, non-finite, or smaller values fall back to plain CE / skip contact supervision. |
| `distill.contact_weight` | `float` | `0.0` | Weight on the auxiliary 2D contact soft-BCE loss; finite, `≥ 0`. `0.0` disables 2D contact loading, tapping, and auxiliary head creation completely. Refuses `train.mixed_precision=fp16` when `> 0` (use `bf16` or `no`). |
| `distill.contact_head` | `str` | `attention` | Training-only discarded student 2D head: `attention` (ESM-style logistic regression over symmetrized APC-corrected upper-layer post-RoPE `(Q, K)` maps) or `pair` (symmetric `[u_i * u_j, \|u_i - u_j\|]` MLP over a learned softmax mix of top-`K` hidden states). |
| `distill.contact_layers` | `int` | `6` | Number of final executed layers (`K ≥ 1`, `≤` effective model depth) tapped by the 2D contact head when `distill.contact_layer_frac` is `null`. |
| `distill.contact_layer_frac` | `float \| null` | `null` | Optional fraction of executed model depth (`(0, 1]`) tapped by the 2D contact head; when set, overrides `distill.contact_layers` with `max(1, round(frac * effective_depth))` (e.g. `0.25` gives `6` at 170M, `8` at 400M, `9` at 600M, `12` at 1B). |
| `distill.contact_min_sep` | `int` | `6` | Minimum sequence separation `j - i` scored in the 2D contact loss (`≥ 1`). Must be `≥` the shard header's `stored_min_sep` (rows with larger `stored_min_sep` raise). |
| `distill.contact_pos_weight` | `float` | `1.0` | Positive-pair weight multiplier `1 + (w - 1) * p_teacher` applied inside soft BCE (`> 0`, finite). |
| `distill.contact_pair_dim` | `int` | `128` | Projection width `d_p` for `contact_head=pair` (`≥ 16`). |
| `distill.contact_head_lr` | `float` | `0.001` | Peak learning rate for the auxiliary contact head's standalone AdamW optimizer (`> 0`, finite). |
| `distill.contact_head_warmup_steps` | `int` | `200` | Linear warmup ramp applied to the auxiliary head when initialized fresh (including on `branch_from` off a plain MLM checkpoint); `≥ 0`. |
| `distill.contact_head_nonneg` | `bool` | `false` | When `true` (`contact_head=attention` only), initializes `proj.weight` positive and clamps `proj.weight ≥ 0` after each auxiliary step, preventing cross-head negative background subtraction inside the discarded probe. |
| `distill.contact_head_norm` | `str` | `l2` | Norm ball used with `distill.contact_head_max_norm` (`contact_head=attention` only): `l2` (`‖w‖₂ ≤ C`) or `l1` (`‖w‖₁ ≤ C`, exact Euclidean simplex projection when combined with `contact_head_nonneg=true`, bounding total probe gain independently of head count `K × H` and permitting sparse head selection). Setting `l1` requires `distill.contact_head_max_norm` to be set. |
| `distill.contact_head_max_norm` | `float \| null` | `null` | Optional norm ceiling `C > 0` (`contact_head=attention` only) projected onto `proj.weight` in the `distill.contact_head_norm` ball (`l2` or `l1`) after each auxiliary step (`proj.bias` stays unconstrained), preventing gain-takeover where the discarded head amplifies weak contact ripples in backbone attention. |
| `distill.contact_max_chunk_pairs` | `int` | `2_000_000` | Maximum padded `C * (L_max + 2)^2` pair elements materialized per chunked contact-head forward (`≥ 10_000`). |
| `distill.contact_max_residues` | `int \| null` | `null` | Optional per-chain residue cap `M` for 2D contact distillation (`> distill.contact_min_sep` when set). When `null` (default) or `contact_len ≤ M`, all residues are scored; when `contact_len > M`, `M` sorted residues are sampled without replacement per chain while preserving original-coordinate `distill.contact_min_sep`. |

## Fold fields (`fold.*`)

Backed by `oplm.config.FoldRunConfig`; the structure-head training block
([fold.md, *Losses and training*](fold.md#losses-and-training)). The
block is absent (`null`) for MLM runs; when `fold:` is set, `oplm train` and
`python -m oplm.train` automatically select `FoldTask` (`oplm.fold.training`). Unknown
`fold.*` keys are rejected at load time. In a fold run every `data.train` entry is a
self-contained `STRUCTURE_SCHEMA` Parquet shard directory
(see [fold.md, *Training data*](fold.md#training-data)) and the
top-level `model.*` block (the MLM architecture) is not used.

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `fold.lm` | `str \| null` | `esmc:esmc_600m` | The frozen language model: `esmc:<name>` (`esmc_300m`, `esmc_600m`, `esmc_6b`; needs `oplm[esmc]` on Python `≥ 3.12`; the `biohub/ESMC-*` weights are public, MIT-licensed and ungated), an OPLM checkpoint path, a Hub id, or `null` to omit the LM stack completely (`use_lm=false`). Must be non-empty when set. |
| `fold.lm_revision` | `str \| null` | `null` | Hub revision of the LM weights; recorded in the saved head's config. |
| `fold.lm_max_chain_length` | `int` | `1024` | Max protein chain length passed to the LM; longer chains are sliced to a centered window of this length with `token_lm_pos` remapped; `≥ 1`. |
| `fold.model` | `dict` | `{}` | `FoldConfig` overrides (all keys listed in [Fold model fields](#fold-model-fields-foldmodel); see [fold.md, *Model and prediction*](fold.md#model-and-prediction)). Unknown keys raise; `lm_name_or_path`, `lm_revision`, and `lm_max_chain_length` may not be set here (owned by `fold.lm*`); `use_lm` may not conflict with `fold.lm`. `lm_hidden_size` and `lm_num_hidden_states` are inferred from the loaded LM when attached. |
| `fold.crop_size` | `int` | `384` | Tokens per crop; `≥ 1` (token-axis padding for FlexAttention is handled by `fold.pad_tokens_to_multiple`). |
| `fold.contiguous_prob` | `float` | `0.2` | Non-negative weight for AF3 SI §2.7 contiguous multi-chain crops; in `[0, 1]`. Normalized with `spatial_prob` and `interface_prob` (sum must be `> 0`). |
| `fold.spatial_prob` | `float` | `0.4` | Non-negative weight for complex spatial crops around a random resolved token; in `[0, 1]`. Normalized with `contiguous_prob` and `interface_prob` (sum must be `> 0`). |
| `fold.interface_prob` | `float` | `0.4` | Non-negative weight for spatial-interface crops centered on an inter-chain contact (`< 15 Å`; falls back to spatial on single-chain or separated complexes); in `[0, 1]`. Normalized with `contiguous_prob` and `spatial_prob` (sum must be `> 0`). |
| `fold.atoms_per_token_budget` | `int` | `24` | Atom-axis budget per token (covers protein heavy atoms up to 14 and standard nucleotides up to 23): upper bound is `atoms_per_token_budget × crop_size` rounded up to `fold.model.atom_pad_multiple` (32), and an example over the budget is rejected, not truncated; `≥ 1`. |
| `fold.atom_bucket_multiple` | `int \| null` | `512` | Round each batch's max atom count up to this multiple (capped at the atom budget and rounded to `fold.model.atom_pad_multiple`); `null` pads every batch to the fixed atom budget. `≥ 1` when set. |
| `fold.pad_tokens_to_multiple` | `int \| null` | `null` | Token-axis padding multiple for collation (`null` resolves to `128` on CUDA and `1` on CPU). `≥ 1` when set. |
| `fold.diffusion_samples` | `int` | `8` | Noised copies of each example denoised per step; `≥ 1`. |
| `fold.diffusion_microbatch` | `int \| null` | `4` | Samples per denoiser call. Below `diffusion_samples`, each chunk runs under activation checkpointing so one chunk's activations are live at a time; `null` (or `≥ diffusion_samples`) denoises all samples in one unchecked call, and activations scale with `diffusion_samples`. `≥ 1` when set. |
| `fold.confidence_rollout_steps` | `int` | `20` | Sampler steps of the no-grad rollout the confidence head is scored on; `≥ 1`. |
| `fold.loss_diffusion_mse` | `float` | `4.0` | Weight of the EDM-weighted diffusion MSE; `≥ 0`. |
| `fold.loss_smooth_lddt` | `float` | `1.0` | Weight of the smooth-lDDT term; `≥ 0`. |
| `fold.loss_distogram` | `float` | `0.03` | Weight of the distogram cross-entropy; `≥ 0`. |
| `fold.loss_confidence` | `float` | `1e-4` | Weight of the confidence composite (pLDDT + PDE + resolved + `loss_pae` × PAE); `0.0` skips the no-grad rollout and confidence head forward during training; `≥ 0`. |
| `fold.loss_pae` | `float` | `1.0` | Weight of the PAE sub-term inside the confidence composite; `≥ 0`. |
| `fold.loss_bond` | `float` | `0.0` | Weight of the sparse $O(E_{\text{atom}})$ covalent bond-length MSE over resolved `atom_bonds_{src,dst}` edges; finite and `≥ 0`. |
| `fold.loss_clash` | `float` | `0.0` | Weight of the low-σ-gated inter-chain heavy-atom steric clash hinge loss (`clash_loss`); `0.0` skips clash scanning during training; finite and `≥ 0`. |
| `fold.clash_sigma_threshold` | `float` | `1.5` | Maximum diffusion noise level `σ` (Å) at which `fold.loss_clash` is evaluated (`σ ≤ fold.clash_sigma_threshold`); higher-noise samples skip clash scanning and contribute `0.0`; finite and `> 0`. |
| `fold.clash_overlap_tolerance` | `float` | `1.2` | Van der Waals overlap tolerance (Å) for `fold.loss_clash` (`max(r_vdw_i + r_vdw_j - tolerance, 0)`), tighter than the eval clash detector's `1.5` Å; finite and `≥ 0`. |
| `fold.loss_interaction_site` | `float` | `0.0` | Weight of the fp32 trunk `SITE` hinge loss (`mean_g relu(d_min(g) - 4.5) / 4.5`); finite and `≥ 0`. |
| `fold.loss_interaction_contact` | `float` | `0.0` | Weight of the fp32 trunk `CONTACT` hinge loss (`mean_(a,b) relu(d_min(a, b) - 4.5)`); finite and `≥ 0`. |
| `fold.interaction_none_prob` | `float` | `0.5` | Probability of sampling no trunk interaction constraints; finite, in `[0, 1]`. The four `fold.interaction_*_prob` fields must sum to `1.0`. |
| `fold.interaction_single_site_prob` | `float` | `0.2` | Probability of sampling `SITE` constraints from one contacting chain pair; finite, in `[0, 1]`. |
| `fold.interaction_random_site_prob` | `float` | `0.2` | Probability of sampling `SITE` constraints across contacting chain pairs; finite, in `[0, 1]`. |
| `fold.interaction_contact_prob` | `float` | `0.1` | Probability of sampling explicit inter-chain `CONTACT` token pairs; finite, in `[0, 1]`. |
| `fold.interface_mse_weight` | `float` | `0.0` | Weight on the optional inter-chain `< 10 Å` interface diffusion MSE added under the same global alignment and EDM weight; finite and `≥ 0`. |
| `fold.protein_mse_weight` | `float` | `1.0` | Per-atom diffusion MSE and rigid-alignment weight for `MolType.PROTEIN` atoms; finite and `≥ 0`. |
| `fold.dna_mse_weight` | `float` | `5.0` | Per-atom diffusion MSE and rigid-alignment weight for `MolType.DNA` atoms; finite and `≥ 0`. |
| `fold.rna_mse_weight` | `float` | `5.0` | Per-atom diffusion MSE and rigid-alignment weight for `MolType.RNA` atoms; finite and `≥ 0`. |
| `fold.ligand_mse_weight` | `float` | `10.0` | Per-atom diffusion MSE and rigid-alignment weight for `MolType.LIGAND` atoms; finite and `≥ 0`. |
| `fold.min_distillation_plddt` | `float` | `0.7` | Minimum per-atom reference pLDDT (`[0, 1]`) required to supervise coordinate and distance losses on distillation examples (`is_distillation=True`). |
| `fold.freeze_trunk` | `bool` | `false` | Freeze every non-confidence submodule in `.eval()` mode, run the trunk under `torch.no_grad()`, skip the noisy diffusion training loop, and train only `confidence_head`. Requires `fold.loss_confidence > 0` and `confidence_enabled=true`. |
| `fold.use_sampling_weights` | `bool` | `true` | Enable exact-marginal within-row-group replacement sampling from the optional `sampling_weight` Parquet column in `StructureDataset` (see [fold.md, *Training data*](fold.md#training-data)). |

When a non-null `fold:` block is present, `load_config` automatically layers packaged
[`src/oplm/configs/fold/base.yaml`](../src/oplm/configs/fold/base.yaml) (plain AdamW, μP resets,
EMA defaults — see that file for values) between `src/oplm/configs/train/base.yaml` and user
YAML/CLI overrides. User overrides may freely switch `train.optimizer` between `adamw` and `muon`
([fold.md, *Losses and training*](fold.md#losses-and-training)); token mode (`train.batch_tokens`)
is rejected. [`configs/fold/proof-w256.yaml`](../configs/fold/proof-w256.yaml) is the reference
pair-width-256 fold run config.

### Fold model fields (`fold.model.*`)

Backed by `oplm.fold.FoldConfig` (`src/oplm/fold/configuration_fold.py`). Pass any key below under
`fold.model:` (except `lm_name_or_path`, `lm_revision`, and `lm_max_chain_length`, which are
populated from `fold.lm*`):

| Group | Keys (`default`) |
| --- | --- |
| **LM interface** | `use_lm` (`true`), `lm_mix_type` (`"static_softmax"` \| `"input_gated"` \| `"last_layer"`), `lm_hidden_size` (`768`, inferred), `lm_num_hidden_states` (`25`, inferred), `lm_pad_token_id` (`1`), `lm_bos_token_id` (`0`), `lm_eos_token_id` (`2`), `lm_mask_token_id` (`32`), `lm_input_mask_fraction` (`0.1`) |
| **Vocab & atoms** | `num_res_types` (`33`), `max_atomic_number` (`128`), `atom_name_chars` (`4`), `atom_name_vocab` (`64`), `atom_pad_multiple` (`32`), `max_atoms_per_token` (`24`), `token_width` (`768`), `inputs_token_width` (`null` → `token_width // 2`), `atom_width` (`128`), `input_atom_width` (`null`), `input_atom_heads` (`null`), `diffusion_atom_width` (`null`), `atom_ffn_hidden_size` (`null`), `atom_attn_dtype` (`"bf16"` \| `"fp32"`), `atom_encoder_blocks` (`3`), `atom_encoder_heads` (`4`), `atom_window` (`128`), `spatial_rope_base` (`20.0`), `spatial_rope_pairs_per_axis` (`2`), `uid_rope_pairs` (`10`), `uid_rope_base` (`10000.0`), `relpos_r_max` (`32`), `relpos_s_max` (`2`) |
| **Trunk & modularity** | `pair_width` (`256`), `trimul_hidden_width` (`null` → `pair_width`), `trunk_block_type` (`"pair_only"` \| `"pairformer"`), `single_width` (`384`), `single_heads` (`16`), `tri_attn_heads` (`4`), `tri_attn_head_dim` (`32`), `trunk_blocks` (`24`), `lm_encoder_blocks` (`4`), `coda_blocks` (`2`), `transition_expansion` (`4`), `norm_type` (`"layernorm"` \| `"rmsnorm"`), `layer_norm_eps` (`1e-5`), `dropout_mode` (`"row_shared"` \| `"line"` \| `"none"`), `pair_dropout` (`0.25`), `trunk_dropout` (`0.0`), `pair_ffn_type` / `single_ffn_type` / `diffusion_ffn_type` (`"swiglu"` \| `"geglu"` \| `"relu2"` \| `"moe"`), `interaction_constraints_enabled` (`false`) |
| **Geometric MoE** | `moe_num_shared` (`1`), `moe_num_routed` (`8`), `moe_top_k` (`2`), `moe_expert_hidden_size` (`null`), `moe_diversity_floor` (`4.0`), `moe_bias_lr_global` (`1e-3`), `moe_bias_lr_group` (`1e-4`), `moe_bias_leak` (`0.99`), `moe_bias_clip` (`0.05`) |
| **Recurrence** | `recurrence_type` (`"contractive"` \| `"residual"` \| `"none"`), `recurrence_distribution` (`"poisson"` \| `"uniform"`), `recurrence_poisson_mean` (`3.0`), `recurrence_min_loops` (`1`), `recurrence_max_loops` (`6`), `recurrence_grad_loops` (`2`), `inference_num_loops` (`10`) |
| **Diffusion, EDR & sampler** | `sigma_data` (`16.0`), `fourier_dim` (`256`), `diffusion_blocks` (`12`), `diffusion_heads` (`16`), `diffusion_transition_multiplier` (`2`), `diffusion_atom_blocks` (`3`), `diffusion_atom_heads` (`4`), `edr_enabled` (`false`), `edr_sigma_threshold` (`16.0`), `edr_train_max_passes` (`10`), `edr_eval_passes` (`2`), `train_noise_log_mean` (`-1.2`), `train_noise_log_std` (`1.5`), `inference_num_steps` (`14`), `inference_sigma_max` (`160.0`), `inference_sigma_min` (`4e-4`), `inference_rho` (`7.0`), `inference_sigma_cap` (`256.0`), `gamma_0` (`0.8`), `gamma_min` (`1.0`), `noise_scale` (`1.003`), `step_scale` (`1.5`), `inference_num_samples` (`1`) |
| **Distogram & confidence** | `distogram_bins` (`64`), `distogram_min_dist` (`2.0`), `distogram_max_dist` (`22.0`), `confidence_enabled` (`true`), `confidence_block_type` (`"pair_only"` \| `"pairformer"`), `confidence_single_residual` (`true`), `confidence_blocks` (`4`), `plddt_bins` (`50`), `pae_bins` (`64`), `pde_bins` (`64`), `pae_max_dist` (`32.0`), `confidence_dist_bins` (`39`), `confidence_min_dist` (`3.25`), `confidence_max_dist` (`50.75`) |
| **Kernels & chunking** | `trimul_backend` (`"auto"` \| `"reference"`, also controls `TriangleAttention`), `trimul_chunk_size` (`64`), `inference_chunk_size` (`128`), `attention_backend` (`"auto"` \| `"flex"` \| `"dense"`) |

## Evo fields (`evo.*`)

Backed by `oplm.config.EvoRunConfig`; the evolutionary annealing training block
([evo.md](evo.md)). The block is absent (`null`) by default; when `evo:` is set,
`Trainer` selects `EvoTask` (`oplm.evo.training`). `validate_evo_compat` requires
`fold:` to be unset, `model.evo_enabled=true`, agreement between
`evo.anchor_mode` and `evo.anchor_fraction`, `data.anchor_train` when
`evo.anchor_fraction > 0`, and `distill:` when `evo.anchor_mode="distill"`.

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `evo.anchor_mode` | `str` | `none` | `none` (pure CTMC), `mlm` (`t=None` masked-LM anchor), or `distill` (`t=None` 1D+2D distillation anchor; requires `distill:`). |
| `evo.anchor_fraction` | `float` | `0.0` | Fraction of training micro-batches routed to the anchor objective; finite, in `[0, 1)`. Must be `0.0` when `anchor_mode=none` and `> 0` otherwise. |
| `evo.anchor_loss_weight` | `float` | `1.0` | Scalar weight multiplying the anchor loss relative to the Evo CTMC Bregman loss; finite, `≥ 0`. |
| `evo.evo_head_lr_mult` | `float` | `2.0` | LR multiplier applied to newly initialized `evo_*` parameter groups relative to the backbone LR; finite, `> 0`. |
| `evo.distill_aux_init_from` | `str \| null` | `null` | Optional path to a checkpoint directory or `distill_aux.pt` sidecar to warm-start `AuxContactManager` when `anchor_mode=distill` (`null` = cold-start). |
| `evo.p_flip` | `float` | `0.5` | Probability of reversing `(seq_a, seq_b)` and flipping the CIGAR (`I ↔ D`) on each sampled pair; in `[0, 1]`. |
| `evo.p_drop_budget` | `float` | `0.50` | Probability of dropping both Mode 1a budgets (`has_sub_budget=0`, `has_indel_budget=0` → autonomous Mode 1b); in `[0, 1]`. |
| `evo.p_indel_only_budget` | `float` | `0.15` | Probability of conditioning on `indel_budget` only (`has_sub_budget=0`, `has_indel_budget=1`); in `[0, 1]`. |
| `evo.p_sub_only_budget` | `float` | `0.10` | Probability of conditioning on `sub_budget` only (`has_sub_budget=1`, `has_indel_budget=0`); `p_drop_budget + p_indel_only_budget + p_sub_only_budget ≤ 1.0`. |
| `evo.p_lock` | `float` | `0.50` | Probability of sampling a random per-position `locked_mask` over unchanged residues; in `[0, 1]`. |
| `evo.t_min` | `float` | `0.005` | Minimum remaining evolutionary time `t_rem` assigned to a bridge sample; finite, `> 0`. |
| `evo.eps_u` | `float` | `0.02` | Upper endpoint exclusion when drawing bridge progress `u ~ Uniform[0, 1 - eps_u]`; finite, in `(0, 1)`. |
| `evo.diag_every` | `int` | `100` | Cadence (optimizer steps) for `EvoDiagnosticsCallback` (`evo_diag/*` per-group grad norms, FiLM scale/shift/weight RMS, and backbone/`lm_head` relative weight drift). `0` disables. DDP / single-GPU only (skipped with a warning under `hsdp`). |

For worked training, resume, branching, and inference examples, see [training.md](training.md) and
[inference.md](inference.md).
