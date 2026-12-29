# OPLM config reference

The canonical, field-by-field reference for configuring OPLM models and training
runs. For the *semantics* of the architecture toggles (what `norm_strategy`,
Canon convolutions, or partial RoPE actually do), see
[architecture.md](architecture.md). For the eval harness, see
[evaluation.md](evaluation.md). For the training loop, see
[training.md](training.md). For the data behind `data.*`, see [data.md](data.md).

## Two config namespaces

A run config has three top-level blocks, each mapping to a different object:

| Block     | Backing object                              | Notes |
|-----------|---------------------------------------------|-------|
| `model.*` | `oplm.model.OplmConfig` (a HuggingFace `PretrainedConfig`) | The model architecture. Serialized into `config.json`. |
| `train.*` | `oplm.config.TrainConfig` (dataclass)        | Optimizer, schedule, logging, checkpointing. |
| `data.*`  | `oplm.config.DataConfig` (dataclass)         | Datasets, masking, DataLoader. |

Structure-head runs add an optional fourth block, `fold.*`
(`oplm.config.FoldRunConfig`; see [Fold fields](#fold-fields-fold)), distillation
runs add `distill.*` (`oplm.config.DistillConfig`; see [Distillation fields](#distillation-fields-distill)),
and evolutionary annealing runs add `evo.*` (`oplm.config.EvoRunConfig`; see
[Evo fields](#evo-fields-evo)). All three optional blocks are `null` for plain MLM runs.

Only the `model.*` block travels with a saved model. `train.*` and `data.*`
describe a *run* and are not part of the `hf/` export.

> **Unknown `model.*` keys are rejected.** `load_config()` validates `model.*`
> keys against the `OplmConfig` constructor signature (plus the HuggingFace
> metadata keys a serialized config carries), so a misspelled key such as
> `hidden_dimm` or `cannon_enabled` under `model:` raises at load time rather than
> being silently retained. `train.*` and `data.*` are likewise validated against
> their dataclasses. (`OplmConfig.from_pretrained()` stays permissive so saved
> checkpoints with extra metadata still load.)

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

`oplm.config.OplmConfig` is the run config, composing `{model, train, data}` (plus the optional
`fold`). `train` and `data` are OmegaConf-structured dataclasses. `model` is an untyped mapping so
OmegaConf can carry arbitrary HF field keys without a parallel schema. `load_config` merges the
sources in the order above, resolves the `model` subtree to a plain dict and instantiates
`oplm.model.OplmConfig(**model_dict)`, so the HF config owns derivation and validation. Derived
fields are simply omitted unless you set them. The root run config and the model config share a class
name, so import sites alias the model one: `from oplm.model import OplmConfig as OplmModelConfig`.
`train.eval_every` is the canonical global eval cadence.

## Override syntax

```bash
# bare key=value positional overrides (train, info)
oplm train --preset 170M \
  train.max_steps=100_000 \
  data.train=/data/train.parquet

oplm info --preset 1B model.num_hidden_layers=40

# encode keeps --override, since its positional slot holds the sequences
oplm encode SEQ1 SEQ2 --model outputs/base-run/checkpoint-10000 \
  --override model.attention_dropout=0.0

# the distributed entry point forwards trailing dotlist args to load_config()
accelerate launch -m oplm.train --config configs/my_run.yaml \
  train.resume_from=outputs/base-run/checkpoint-10000
```

Flags: `--preset/-p` (size preset), `--config/-c` (YAML file), `--name/-n`
(sets `train.wandb_run_name` unless explicitly set elsewhere).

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

The recipes set only the core dimensions. The `1B`/`3B`/`6B`/`12B` YAMLs also
carry a commented-out `gradient_checkpointing` block you can uncomment for the
larger sizes; no preset enables it automatically. Run
`oplm info --preset <name>` to print the resolved architecture and exact
parameter count.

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
| `model.intermediate_size` | `int \| null` | derived | FFN inner width. Defaults to `round_up_to(8/3 · hidden_size, 256)`. |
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
| `model.gradient_checkpointing_mode` | `str` | `full` | `full` \| `selective`. `full` recomputes the whole block (max memory savings, ~+30% compute); `selective` keeps matmul/SDPA/FlexAttention/varlen-attention outputs resident and recomputes only cheap ops (less memory savings, much less extra compute). Inert unless `gradient_checkpointing` is `true`. On multi-GPU with `train.compile` and `gradient_checkpointing=true`, `selective` makes the trainer auto-disable DDPOptimizer (`torch._dynamo.config.optimize_ddp = False`) so SAC isn't fragmented into a full recompute — see [training.md](training.md#what-a-training-step-does). |
| `model.packed_attention` | `str` | `sdpa` | Attention kernel for packed batches (`data.pack_sequences`). `sdpa` passes a dense block-diagonal mask, so cost grows with the row width. `flex` uses FlexAttention with a block mask built once per forward, skipping the 128×128 blocks between sequences; it needs `train.compile` for speed on GPU (with `train.compile_dynamic: false` it recompiles per new batch shape), has no attention dropout, and has no backward on CPU. `varlen` runs variable-length FlashAttention directly on contiguous `(B, T, H, d)` Q/K/V using precomputed `cu_seqlens` (preferring `flash_attn`'s compile-safe varlen kernel on Ampere+ CUDA GPUs, falling back to PyTorch native `varlen_attn`, and to block-diagonal SDPA on pre-Ampere GPUs such as V100/T4, CPU, or fp32); it has no attention dropout and works with `train.compile_dynamic: false` without per-batch recompiles. Eval (unpacked) batches always use SDPA. |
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
- `intermediate_size = round_up_to(8/3 · hidden_size, 256)`
- `rope_dim` and `nope_dim`: if either is set, the other resolves as `head_dim − other`; if both are omitted, `rope_dim` derives from `rope_fraction` (default `1.0` → full RoPE, rounded to the nearest even integer) and `nope_dim = head_dim − rope_dim`

Config construction raises `ValueError` if any of these fail:

- `num_attention_heads > 0` and `hidden_size % num_attention_heads == 0`
- `head_dim · num_attention_heads == hidden_size`
- `rope_fraction`, when set, is finite and in `[0, 1]`
- `rope_dim + nope_dim == head_dim`, both `≥ 0`, and `rope_dim` even
- enum fields (`norm_type`, `norm_strategy`, `qk_norm_mode`, `residual_scaling`,
  `residual_gate`, `attn_output_gate`, `value_residual`, `ffn_activation`,
  `mlm_head_activation`, `canon_activation`, `classifier_pool`) hold a valid value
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
| `train.resume_from` | `str \| null` | `null` | Path to an Accelerate checkpoint directory. Explicit; always wins over `auto_resume` when both are set. |
| `train.branch_from` | `str \| null` | `null` | Branch a new run off a checkpoint directory: restores model, optimizer state, step counters, and (if `data.train` is unchanged) the data position like `resume_from`, but the LR, `adamw_lr_mult`, weight decay, and schedule come from **this** config. Needs a fresh `output_dir`; mutually exclusive with `resume_from`/`init_from`; a resolved `auto_resume` checkpoint in `output_dir` takes precedence (requeued branches resume themselves). See [training.md, *Branching a decay off a checkpoint*](training.md#branching-a-decay-off-a-checkpoint). |
| `train.save_every_minutes` | `int \| null` | `null` | Also checkpoint every N wall-clock minutes, in addition to (not instead of) the `save_every` step cadence. `null` disables the timer. Must be `> 0` when set. |
| `train.keep_every_n_steps` | `int \| null` | `null` | Checkpoints whose step is a multiple of this value are permanent — excluded from `save_total_limit` rotation. `null` disables the exemption. Must be `> 0` when set. |
| `train.keep_every_n_hours` | `float \| null` | `null` | Marks a checkpoint permanent at least this many wall-clock hours after the previous permanent one. Independent of `keep_every_n_steps`. `null` disables the exemption. Must be `> 0` when set. |
| `train.auto_resume` | `bool` | `false` | Resume from the newest committed checkpoint under `output_dir` automatically at trainer start, with no `resume_from` needed. `oplm slurm generate` injects `true` into every rendered job (see [slurm.md, *Requeue semantics*](slurm.md#requeue-semantics-drain-budget-and-the-no-progress-guard)). |
| `train.resume_data_position` | `bool` | `true` | **Data-exact resume.** When `true` and the checkpoint carries a data cursor, resume replays the exact row-level data position instead of restarting the current epoch from row 0 — no row re-seen or skipped, same order as an uninterrupted run. The cursor's recorded layout (world size, worker count, per-rank batch size, seed) must match the live run or resume raises. Set `false` to opt back into restart-from-row-0 (the escape hatch for a different layout, or an older checkpoint written before the data cursor existed). See [training.md, *Fault tolerance*](training.md#fault-tolerance). |
| `train.dist_timeout_minutes` | `int` | `15` | Timeout (minutes) passed to Accelerate's `InitProcessGroupKwargs`, bounding every NCCL/gloo collective's wait. Must be `> 0`. |
| `train.remote_checkpoint_uri` | `str \| null` | `null` | An fsspec URI (`s3://`, `gs://`, `file://`, ...) that every committed checkpoint is additionally mirrored to in the background, and that `auto_resume` also consults. `null` disables it entirely (zero behavior change). See [training.md, *Remote checkpoint mirror*](training.md#remote-checkpoint-mirror). |
| `train.ema_decay` | `float \| null` | `null` | Exponential moving average of the trainable weights, updated once per successful optimizer step (never on accumulation micro-steps or a skipped fp16 step). Every checkpoint then also writes `ema.pt` (tracker state + update count, restored on resume) and an `hf_ema/` export next to `hf/`; a later stage selects it with `train.init_from=<ckpt>/hf_ema`. Must be in `(0, 1)` when set. `ddp` only (refused under `hsdp`). See [training.md, *Fault tolerance*](training.md#fault-tolerance). |
| `train.parallelism` | `str` | `ddp` | `ddp` (one full model replica per rank, gradients all-reduced) or `hsdp` (FSDP2 `fully_shard` over a 2-D mesh: shard within a node, replicate across nodes; requires world size `> 1`). Checkpoints are parallelism-agnostic, so the same checkpoint resumes under either setting at any world size. `hsdp` refuses three combinations that would otherwise hang or silently diverge: configured `data.eval`, `mixed_precision=fp16`, and `stability_diagnostics` with `stability_probe_every > 0`. See [training.md, *Fault tolerance*](training.md#fault-tolerance) for the full memory/limitation picture. |
| `train.ddp_bucket_cap_mb` | `int \| null` | `256` (in `train/base.yaml`; dataclass fallback `null`) | Optional `DistributedDataParallel` gradient all-reduce bucket cap in MB, passed via Accelerate's `DistributedDataParallelKwargs` alongside `gradient_as_bucket_view=True` and `broadcast_buffers=False`. `null` keeps PyTorch's 25 MB default. Raising it (default `256`) avoids NCCL small-message latency cliffs and reduces `DDPOptimizer` compiled subgraph count on large DDP runs. Must be an `int > 0` when set; ignored under `hsdp`. |
| `train.seed` | `int` | `42` | Global seed. |
| `train.output_dir` | `str` | `outputs` | Base dir for logs and checkpoints. |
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
| `data.shuffle_shards` | `bool` | `true` | Shuffle shard order (sharded parquet directories). |
| `data.shuffle_rows` | `bool` | `true` | Shuffle rows within each shard. |
| `data.reshuffle_on_refill` | `bool` | `true` | A mixed source sampled above its row share runs out mid-epoch and is read again: `true` gives each such pass its own order, `false` replays the epoch's order every pass (the pre-October-2026 behavior, for replaying older runs' data streams). |
| `data.drop_last` | `bool` | `true` | Give every (rank, worker) stream the same number of rows per epoch (dropping the remainder, fewer than `world_size × num_workers` rows) and drop each worker's partial last batch, so every rank runs the same number of full batches. `false` is the earlier behavior: up to one extra row per stream and short tail batches. |

### Training data format

Training and sequence-eval data are parquet with `sequence_id` and `sequence` columns, plus
`masking_weights` when `weighted_masking=true`; the column contract is in
[data.md, *Dataset formats*](data.md#dataset-formats).

`data.train` accepts a single `.parquet` file, a directory of shards, or a named
multi-dataset map with fractional sampling (fractions normalize to 1.0; omitted
fractions split the remainder evenly):

```yaml
data:
  train:
    uniref50: { path: /data/uniref50/, fraction: 0.6 }
    bfd:      { path: /data/bfd/,      fraction: 0.4 }
```

`data.train.<name>.sample_members` (`false` | `true` | `"uniform"` | `"subcluster"` |
`"subcluster_rep"`, default `false`) enables cluster-member or hierarchical subcluster sampling:
each served row of a cluster-per-row dataset yields a sampled sequence instead of the cluster
representative. `true` and `"uniform"` draw a member uniformly from `member_*`; `"subcluster_rep"`
draws a uniform subcluster representative from `subcluster_rep_*`; `"subcluster"` draws a uniform
subcluster via `subcluster_offsets`, then a uniform member within it (e.g., 50% cluster → 90%
subcluster → 100% member). Only the columns required by the selected mode are read (see
[data.md, *Dataset formats*](data.md#dataset-formats)), and it cannot be combined with
`data.weighted_masking` or shards carrying `teacher_logits` / `teacher_contacts`. It is not part of
the data fingerprint, so a `branch_from` that only flips the mode keeps the data cursor.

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
| `mask_batch_size` | `int` | `64` | Sequences per forward pass (`masked_marginals` / `ctmc`); must be in `[1, 1024]`. |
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
| `mask_batch_size` | `int` | `64` | Sequences per forward pass (`masked_marginals` / `ctmc`); must be in `[1, 1024]`. |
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
[FOLD.md, *Held-out evaluation*](FOLD.md#held-out-evaluation).

`fold_monomer` options: `max_targets`, `max_length`, `num_loops`, `num_steps`,
`num_samples` (`1`), and `seed` (`0`).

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
([FOLD.md, *Losses and training*](FOLD.md#losses-and-training)). The
block is absent (`null`) for MLM runs; when `fold:` is set, `oplm train` and
`python -m oplm.train` automatically select `FoldTask` (`oplm.fold.training`). Unknown
`fold.*` keys are rejected at load time. In a fold run every `data.train` entry is a
self-contained `STRUCTURE_SCHEMA` Parquet shard directory
(see [FOLD.md, *Training data*](FOLD.md#training-data)) and the
top-level `model.*` block (the MLM architecture) is not used.

| Override | Type | Default | Valid values / notes |
| --- | --- | --- | --- |
| `fold.lm` | `str \| null` | `esmc:esmc_600m` | The frozen language model: `esmc:<name>` (`esmc_300m`, `esmc_600m`, `esmc_6b`; needs `oplm[esmc]` on Python `≥ 3.12`; the `biohub/ESMC-*` weights are public, MIT-licensed and ungated), an OPLM checkpoint path, a Hub id, or `null` to omit the LM stack completely (`use_lm=false`). Must be non-empty when set. |
| `fold.lm_revision` | `str \| null` | `null` | Hub revision of the LM weights; recorded in the saved head's config. |
| `fold.lm_max_chain_length` | `int` | `1024` | Max protein chain length passed to the LM; longer chains are sliced to a centered window of this length with `token_lm_pos` remapped; `≥ 1`. |
| `fold.model` | `dict` | `{}` | `FoldConfig` overrides (`pair_width`, `trimul_hidden_width`, `trunk_block_type`, `recurrence_type`, `edr_enabled`, `interaction_constraints_enabled`, `pair_ffn_type`, `moe_*`, `confidence_enabled`, ...; see [FOLD.md, *Model and prediction*](FOLD.md#model-and-prediction)). Keys are validated against `FoldConfig.__init__` at `load_config()` time and again in `build_fold_config()` (`oplm.fold.training`): unknown keys raise, the LM identity fields (`lm_name_or_path`, `lm_revision`, `lm_max_chain_length`) may not be set here, and `use_lm` may not conflict with `fold.lm`. `lm_hidden_size` and `lm_num_hidden_states` are inferred from the loaded LM when attached. |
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

When a non-null `fold:` block is present, `load_config` automatically layers packaged
[`src/oplm/configs/fold/base.yaml`](../src/oplm/configs/fold/base.yaml) between
`src/oplm/configs/train/base.yaml` and user YAML/CLI overrides, setting plain AdamW and μP-reset
defaults (`train.optimizer: adamw`, `train.lr: 1e-3`, `train.adam_eps: 1e-8`,
`train.adam_beta2: 0.95`, `train.adamw_lr_mult: 1.0`, `train.weight_decay_to_init: 0.0`,
`train.embedding_weight_decay: 0.0`, `train.muon_adjust_lr_fn: match_rms_adamw`,
`train.mup_depth_lr_exponent: 0.0`, `train.warmup_steps: 1000`, `train.ema_decay: 0.999`). User
YAML or CLI overrides can switch freely between `train.optimizer=adamw` and `train.optimizer=muon`
(see [FOLD.md, *Losses and training*](FOLD.md#losses-and-training) for tag-based AdamW/Muon routing).
`validate_fold_compat` accepts both `adamw` and `muon` and rejects token mode (`train.batch_tokens`).
[`configs/fold/proof-w256.yaml`](../configs/fold/proof-w256.yaml) is the reference pair-width-256
fold run config.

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

## Examples

### Minimal CPU smoke train

```yaml
model:
  hidden_size: 64
  num_hidden_layers: 2
  num_attention_heads: 4
  max_position_embeddings: 128

train:
  max_steps: 10
  batch_size: 4
  warmup_steps: 0
  wandb_enabled: false
  mixed_precision: no
  output_dir: outputs/smoke

data:
  train: tests/fixtures/training/test_sequences.parquet
  num_workers: 0
  pin_memory: false
```

### Train with eval

```yaml
train:
  eval_every: { steps: 500 }

data:
  train: /data/train_sequences.parquet
  eval:
    heldout:
      path: /data/eval_sequences.parquet
      type: sequence
    structures:
      path: /data/pdb
      type: structure
      every: { steps: 2_000 }
      contact_threshold: 8.0
      categorical_jacobian_sample_size: 12
```

### Checkpoint resume

```yaml
train:
  output_dir: outputs/base-run
  resume_from: outputs/base-run/checkpoint-10000
```

### Inference / embedding extraction

CLI:

```bash
oplm encode MKWVTFISLLLLFSSAYS MLPGLALLLLAAWTARA \
  --model outputs/base-run/checkpoint-10000 \
  --output embeddings.pt
```

Python:

```python
import torch
from oplm import OplmForMaskedLM, LogitsConfig

model = OplmForMaskedLM.from_pretrained("outputs/base-run/checkpoint-10000").eval()

with torch.no_grad():
    out = model.logits(
        ["MKWVTFISLLLLFSSAYS"],
        LogitsConfig(sequence=True, return_embeddings=True),
    )

out.sequence_logits   # (1, T, 33)
out.embeddings        # (1, T, hidden_size)
```

See [inference.md](inference.md) for more inference examples.

`train.init_from` (default `null`) initializes a fresh training stage from a local
HF export or a checkpoint directory containing `hf/`. Only weights and persistent
model buffers transfer. Configure a new output directory and stage-local LR,
warmup, and step budget. A resolved full-state resume always takes precedence and
never reads the initialization source. See [the staged training example](training.md#training-a-separate-looped-stage).
