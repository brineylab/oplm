# OPLM model architecture

OPLM is a HuggingFace-native, encoder-only (BERT/RoBERTa-style) protein language model trained
with masked-language modeling (plus optional continuous-time evolutionary conditioning via
`OPLM.evo`). This document states the semantics contract for `src/oplm/model/`: norm strategies,
attention and packed kernels, RoPE, Canon, residual scaling, looping, evolutionary conditioning,
and μP hooks. Every field, type, and default lives in [config.md](config.md) and
`src/oplm/configs/model/base.yaml`.

## Default architecture

`oplm train` layers `src/oplm/configs/model/base.yaml` under any selected size preset in
`src/oplm/configs/model/presets/*.yaml` (`50M` through `12B`, 32:1 width:depth ray). Key default
architectural choices (see `base.yaml` and [config.md](config.md#model-fields-model) for values):

- **Norms & residual stream:** fp32-internal LayerNorm in `sandwich` placement (pre- and post-norm
  around each sublayer), per-head `channel` QK-norm, `sqrt_num_layers` residual scaling
  (`a = 1/sqrt(L)`), and no residual gate.
- **Attention & FFN:** bidirectional multi-head attention (no GQA) with post-SDPA `sigmoid` output
  gate, `learnable` ResFormer value residual, full RoPE (`model.rope_fraction`), SwiGLU FFN
  (`round_up(8/3 * hidden_size, 256)`), and untied embeddings with a two-layer GELU MLM head.
- **Canon & μP:** residual bidirectional Canon depthwise convolutions at sites `[A, B, C, D]`,
  μP enabled (`model.mup_enable`, `model.mup_base_width`), no dropout.

One default block, with `a = 1/sqrt(L)`, `A` the attention sublayer with its output gate and value
residual, and Canon sites A–D inserted as described in *Canon semantics*:

```text
h = x + a * Norm2(A(Norm1(x)))
y = h + a * Norm4(FFN(Norm3(h)))
```

The last block passes a final norm before the head. The paired optimizer recipe (Muon + μP) lives
in `src/oplm/configs/train/base.yaml` ([mup-lr.md](mup-lr.md)); the ESM-C comparison recipe lives
in `src/oplm/configs/train/esm-c.yaml`.

### Run defaults and library fallbacks

Packaged `model/base.yaml` holds the run defaults above. Bare `OplmConfig()` construction and
`from_pretrained` of older configs use conservative library fallbacks so existing checkpoints load
unchanged: pre-norm, no Canon (`k=4` if enabled), no attention output gate, no value residual,
`mup_enable=false`, `mup_base_width=512` (vs `768` in `base.yaml`), `pre_head_norm=false`, and
768 hidden / 12 layers / 12 heads. [config.md](config.md#model-fields-model) notes every field
whose run default differs from its library fallback.

### Available ablation toggles

Literature-backed toggles that are off by default (for ablations or the ESM-C baseline): RMSNorm,
`hybrid` and `post_sdpa` norm placement, `l2` QK-norm, partial RoPE (`rope_fraction < 1.0`),
residual gates, `geglu` and `relu2` FFNs, mask dropout, tied embeddings, and `post_embed_norm`.

## Transformer block and norm placement

`norm_type` selects one operator globally across all norm sites; `norm_strategy` selects placement
and composes orthogonally with `residual_scaling`:

| `norm_strategy` | Attention sublayer | FFN sublayer |
| --- | --- | --- |
| `pre` | `h = x + a*Attn(Norm(x))` | `y = h + a*FFN(Norm(h))` |
| `sandwich` (default) | `h = x + a*Norm2(Attn(Norm1(x)))` | `y = h + a*FFN_post(FFN(Norm3(h)))` |
| `post_sdpa` | `h = x + a*Norm(Attn(Norm(x)))` | `y = h + a*FFN(Norm(h))` |
| `hybrid` | `h = x + a*Attn_QKVNorm(x)`, no outer pre-norm; Q, K, V normed inside attention | `y = Norm(h) + a*FFN(Norm(h))`, one `Norm(h)` reused as FFN input and residual stream |

`hybrid` follows arXiv:2503.04598 ("QKV-Post"): the outer attention pre-norm is suppressed and V is
normed alongside Q and K. For `pre`, `sandwich`, and `post_sdpa`, `qk_norm` (Q and K only) is
independent of `norm_strategy`. The final post-stack norm applies in every strategy.

### Residual scaling

Each sublayer contributes `O(1/sqrt(L))` to the residual stream (`residual_scaling`):
`sqrt_num_layers` (`a = 1/sqrt(L)`), `esmc` (`a = 1/sqrt(L/36)`), or `none` (`a = 1`).
`init_scale_output_projections` (default on) additionally divides the init std of `o_proj` and FFN
`down_proj` by `sqrt(2L)`.

### Residual gate

`residual_gate` (`none` default, `scalar`, or `channel`) adds a learnable multiplicative gate per
sublayer write (`h = x + a * attn_gate * Attn(...)`), initialized at `residual_gate_init`. Gates
are routed to AdamW's `weight_decay_to_init` group (pulling toward `residual_gate_init` under the
`train/base.yaml` default, undecayed only when `train.weight_decay_to_init == 0`). See
[methods/evidence/residual-gate/README.md](methods/evidence/residual-gate/README.md) for why it is
off by default.

## Attention

Standard bidirectional multi-head attention (`num_attention_heads`, no GQA, key-padding mask only).
`x (B, T, D)` goes through Q/K/V projections and stays in contiguous `(B, T, H, d)` layout
(`d = D / H`) through QK/V-norm, optional Canon-B, value residual, and RoPE (`bthd=True` in
`src/oplm/model/rope.py`). Only SDPA, FlexAttention, and manual-softmax paths transpose to
`(B, H, T, d)`; `varlen` operates directly on `(B, T, H, d)`. The merged output passes a bias-free
`(D, D)` `o_proj`.

**QK-norm (`qk_norm_mode`, active when `qk_norm=true`):**

- `channel` (default): separate fp32 norms over `head_dim` for Q and K, gain `(head_dim,)` shared
  across heads; score scale `1/sqrt(head_dim)`.
- `l2`: fp32 L2-normalization over `head_dim`, with Q multiplied by a learned undecayed per-head
  scale `(num_attention_heads,)` initialized to `qk_norm_l2_scale_init` or `sqrt(head_dim)`; score
  scale `1.0`.
- `full` (ESM-C): one bias-free norm over full `hidden_size` before the head split; score scale
  `1/sqrt(head_dim)`.

V is normed only under `norm_strategy="hybrid"`.

**Attention output gate (`attn_output_gate`, default `sigmoid`):** Post-SDPA gate (arXiv:2505.06708,
G1): a bias-free `(D, D)` `gate_proj` computes `act(gate_proj(x))` (`sigmoid` or `silu`),
multiplying the merged attention output before `o_proj`. As a 2-D hidden matrix it joins Muon and
does not receive the `1/sqrt(2L)` residual-writer init shrink.

**Value residual (`value_residual`, default `learnable`):** ResFormer value residual
(arXiv:2410.17897). Layer 0 exposes its values `v1` **after V-norm (if any) and Canon-B** (when
Canon-B is enabled), and later layers blend `v' = lambda * v + (1 - lambda) * v1` at the same point
(after V-norm and Canon-B, before the attention kernel). `learnable` gives layers `1..L-1` a raw
scalar lambda initialized to `value_residual_lambda_init` (undecayed AdamW); `fixed` uses a
constant buffer; `none` disables it. `v1` is threaded internally through the stack and checkpoint
boundaries and never leaves the stack.

**Kernel paths:** With `output_attentions=false`, unpacked batches run `F.scaled_dot_product_attention`
with a `(B, 1, 1, T)` boolean key mask. With `output_attentions=true`, a manual fp32 softmax path
returns full `(B, H, T, T)` weights (`O(B*H*T^2)` memory; for inspection, not training).

**Packed attention (`packed_attention`):** Selects the kernel for packed rows (`data.pack_sequences`;
[data.md](data.md)):

- `sdpa`: dense block-diagonal mask (cost grows with row width).
- `flex`: `FlexAttention` block mask skipping inter-sequence 128-token blocks; requires
  `train.compile` on GPU, `attention_dropout == 0`, and has no CPU backward.
- `varlen`: variable-length FlashAttention on contiguous `(B, T, H, d)` Q/K/V using `cu_seqlens`
  (prefers `flash_attn`, falls back to PyTorch native `varlen_attn`). Requires CUDA SM >= 8.0
  (Ampere+), `bf16` or `fp16`, `head_dim <= 256`, and `attention_dropout == 0`; falls back to
  block-diagonal SDPA on pre-Ampere CUDA, CPU, or fp32.

Eval (unpacked) batches always use SDPA.

## Positional encoding

Rotary embedding (`src/oplm/model/rope.py`) rotates paired Q and K channels in fp32 after QK-norm
and Canon-B (never V), with frequencies `theta_i = rope_theta^(-2i / rope_dim)`. `cos`/`sin`
buffers pre-populate up to `max_position_embeddings` and extend dynamically for longer inputs
(no YaRN/NTK extrapolation).

For partial RoPE / NoPE (arXiv:2502.14837), setting `rope_fraction < 1.0`, `rope_dim`, or
`nope_dim > 0` splits `head_dim = rope_dim + nope_dim` (even `rope_dim` enforced), rotating only
the first `rope_dim` channels (`theta_i` divided by `rope_dim`) while leaving the trailing
`nope_dim` channels position-invariant.

## Feed-forward

- `swiglu` (default): `W_d(silu(W_g(x)) * W_u(x))`, three bias-free projections of width
  `F = round_up(8/3 * D, 256)` unless `intermediate_size` is set.
- `geglu`: swaps `silu` for `gelu` (same three projections).
- `relu2`: non-gated `W_d(relu(W_u(x))^2)` with two projections and derived width
  `round_up(4 * D, 256)`.

## Normalization

`norm_type` (`layernorm` default, or `rmsnorm`) computes in fp32 regardless of autocast across all
sites: optional `post_embed_norm`, attention pre-norm (omitted under `hybrid`), QK-norm, `hybrid`
V-norm, FFN pre-norm, sandwich/post-SDPA post-norms, final stack norm, MLM-head norm, and optional
`pre_head_norm`.

## Embeddings and heads

- **Token embedding:** `nn.Embedding(vocab_size, D)` with no positional table (`<pad>` row not
  zeroed). Optional `mask_dropout` zeroes `<mask>` embeddings on the `input_ids` path and rescales
  each sequence by `(1 - mask_dropout_reference_ratio) / (1 - observed_mask_ratio)`.
- **MLM head (`OplmForMaskedLM`):** `Linear(D, D)` + `mlm_head_activation` + norm + untied
  `Linear(D, vocab_size)` decoder (`cross_entropy(..., ignore_index=-100)`).
- **Classification heads:** `OplmForSequenceClassification` pools (`mean` over real tokens or
  `cls`), applies optional `pre_head_norm` (when `pre_head_norm=true`), `classifier_dropout`, and
  `Linear(D, num_labels)`. Its loss infers `problem_type` when `None`: `regression` (`F.mse_loss`
  for `num_labels == 1`), `single_label_classification` (`F.cross_entropy`), or
  `multi_label_classification` (`F.binary_cross_entropy_with_logits` for float labels).
  `OplmForTokenClassification` applies optional `pre_head_norm`, dropout, and `Linear(D, num_labels)`
  per token (`F.cross_entropy(..., ignore_index=-100)`). Pooling helpers live in
  `src/oplm/model/embedding.py`.

## Canon semantics

Paper-exact encoder Canon (arXiv:2512.17351) is controlled by `canon_enabled`, `canon_positions`,
`canon_kernel_sizes`, `canon_activation`, and `canon_residual`. Supported under `norm_strategy` in
`{pre, sandwich, post_sdpa}`; `hybrid` is rejected at config validation because it omits the outer
attention pre-norm that Canon-A acts on.

### Convolution kernels

Each Canon site is a depthwise `nn.Conv1d(D, D, kernel_size=k, groups=D, bias=False)` applied in
`(B, T, D)` layout with pad-token zeroing and packed-row segment isolation enforced by the model.
On CUDA, `src/oplm/model/canon_kernel.py` registers two custom Triton ops (each with custom
backward and deterministic weight-gradient reduction so `torch.compile` sees one opaque op):

- `oplm::canon_conv`: single-stream convolution (sites A, C, D, and fallback B).
- `oplm::canon_conv_qkv`: fused 3-stream kernel executing Q, K, and V Canon-B convolutions in a
  single launch (`src/oplm/model/attention.py`).

Outside CUDA/Triton, `canon_conv_reference` runs the exact shifted multiply-add reference. Training
runs verify the Triton kernel against the reference on the first micro-batch's leading rows (in
fp32) and abort on mismatch. Even kernels pad `k/2` left and `k/2 - 1` right; odd kernels (default
`k = 7` in `base.yaml`) are centered.

### Insertion sites, residual form, and Canon-D space

- **A:** on the attention pre-norm stream before Q/K/V projections.
- **B:** inside attention after Q/K/V projections and QK/V-norm, before value residual and RoPE
  (`conv_b_q`, `conv_b_k`, `conv_b_v`).
- **C:** on the FFN pre-norm stream before FFN projections.
- **D:** inside the FFN at `intermediate_size` channels before the activation (`silu`/`gelu` gate
  branch for SwiGLU/GEGLU; `up` branch for `relu2`).

With `canon_residual=true` (default), each site computes `z + Canon(z)` (or `z + act(Canon(z))`);
setting `canon_residual=false` runs replacement-style `Canon(z)` / `act(Canon(z))`.

## Shared-layer looping

`num_hidden_layers` is physical depth `L`; `num_loops` (default `1`) repeats blocks in the
half-open range `[loop_start, loop_end)` (`stack` or `interleave`), giving effective depth
`D = L + (num_loops - 1) * (loop_end - loop_start)`. Physical blocks and Canon indices are reused,
residual scaling and init shrink stay indexed by physical `L`, `layer_execution_order` maps
occurrences to physical blocks, `output_hidden_states=true` returns `D + 1` tensors, and
`output_attentions=true` returns `D` tensors. When `value_residual` is on, the first execution of
block 0 sets `v1` for all later blocks.

For stacked looping (`loop_strategy="stack"`, `num_loops >= 2`), four composable default-off
extensions (`src/oplm/model/loop_modules.py`; knobs in [config.md](config.md#shared-layer-looping))
act on revisit passes `k >= 1` (leaving pass 0 unchanged):

- **`loop_input_injection` (`concat_proj` | `decayed` | `orthogonal`):** re-injects the
  post-prelude anchor `e` before each revisit pass (`concat_proj` adds `(K-1) * 4D^2` forward
  FLOPs; `decayed` adds `(K-1) * 2D^2` with identity-initialized `B` in AdamW no-decay;
  `orthogonal` projects out the parallel component in fp32).
- **`loop_gate` (`scalar` | `channel`, `loop_gate_init`):** per-pass residual gate
  `z_k = z_{k-1} + g_k * (core_out - z_{k-1})` (AdamW no-decay; `0.0` gives exact identity warm
  start).
- **`loop_untie_norms`:** allocates separate pre/post norms (and learnable value-residual lambdas
  for `layer_idx > 0`) per core pass while sharing attention/FFN projections.
- **`loop_step_conditioning="sinusoidal"`:** zero-initialized residual FiLM conditioned on
  normalized pass progress `t = k / (K - 1)` at core entry.

## Evolutionary conditioning and CTMC head (`OPLM.evo`)

When `model.evo_enabled=true`, `src/oplm/model/evo_modules.py` attaches continuous-time
evolutionary conditioning and CTMC rate heads directly to `OplmBlock`, `OplmStack`, and
`OplmForMaskedLM` (see [evo.md](evo.md) for training, sampling, and VEP):

- **`EvoConditioner` & `EvoBlockModulator`:** encodes log remaining time `evo_time` plus optional
  Mode 1a `(sub_budget, indel_budget)` targets (with learned null embeddings for Mode 1b) and
  applies zero-initialized residual-preserving FiLM `(1 + scale) * norm + shift` inside each
  `OplmBlock`. When `evo_time=None`, the conditioning path is bypassed completely, preserving
  bit-exact `OplmForMaskedLM` outputs.
- **`evo_lock_embed`:** zero-initialized `nn.Embedding(2, hidden_size)` in `OplmStack` added to
  token embeddings when `evo_locked_mask` is passed.
- **`EvoCTMCHead`:** attached to `OplmForMaskedLM` (`return_evo_rates=True` returns
  `OplmEvoOutput`), predicting per-site substitution rates (reusing `lm_head` logits masked to
  canonical non-self amino acids), deletion rates, and slot insertion rates/distributions.

## μP hooks

With `mup_enable=true`, `OplmConfig` computes per-matrix fan-in multipliers `m_W`
(`mup_fanin_mult`): `m = hidden_size / mup_base_width` for width-`D` inputs, and
`m_ffn = intermediate_size / mup_base_intermediate_size()` for FFN `down_proj` (absorbing
256-rounding exactly). Init divides hidden weight stds by `sqrt(m_W)` while skipping
`nn.Embedding`, `_is_readout`, and `_mup_fixed_width` modules (including loop/evo conditioners and
readout heads). Forward scales `OplmMLMHead` decoder *inputs* by `mup_output_mult / m` so
`decoder.bias` stays unscaled. Per-group optimizer LR rules live in [mup-lr.md](mup-lr.md#recipe).

## Initialization, HuggingFace integration, and runtime contract

- **Initialization:** Truncated normal (`std = initializer_range`), zero biases, unit norm gains;
  residual writers (`o_proj`, `down_proj`) divide init std by `sqrt(2L)` when
  `init_scale_output_projections=true`.
- **HuggingFace integration:** `import oplm` registers `AutoConfig`, all four `AutoModel*` classes,
  and `AutoTokenizer` (`OplmTokenizerFast`). `save_pretrained` / `push_to_hub` also emit `auto_map`
  entries and copy sibling modules listed in `_REMOTE_CODE_DEPS` (defined in both
  `modeling_oplm.py` and `configuration_oplm.py`, which lists `["looping"]`) for
  `trust_remote_code=True` loading without `oplm` installed.
- **State-dict keys:** `OplmModel` owns `self.backbone` (`OplmStack`) and task models wrap it under
  `self.oplm`, with `OplmEmbeddings` wrapping `embed_tokens` and `OplmBlock` naming attention
  `attention`. Thus `OplmForMaskedLM` keys have the form
  `oplm.backbone.embed_tokens.embed_tokens.weight` and `oplm.backbone.layers.0.attention.q_proj.weight`
  (`backbone.*` on bare `OplmModel`).
- **Gradient checkpointing:** `full` recomputes the entire block; `selective` (SAC) keeps matmul,
  SDPA, FlexAttention, and `varlen` (`oplm::fa2_varlen_fwd`, `torch_attn::_varlen_attn`) outputs
  resident and recomputes cheap ops. Both modes are `torch.compile`-compatible; under multi-GPU
  `train.compile`, `Trainer` disables `DDPOptimizer` for `selective`.

## Forward-pass contract

All `Oplm*` classes share the backbone forward signature (unused kwargs ignored):

| Argument | Type / shape | Default | Notes |
| --- | --- | --- | --- |
| `input_ids` / `inputs_embeds` | `(B, T)` int64 or `(B, T, D)` float | mutually exclusive | `input_ids` from `OplmTokenizerFast` |
| `attention_mask` | `(B, T)` int64 in `{0, 1}` | `None` (all ones) | `1` real, `0` pad |
| `segment_ids`, `cu_seqlens` | `(B, T)` int64, `(N+1,)` int32 | `None` | packed-batch sequence boundaries (`flex` / `varlen` / Canon) |
| `labels` | `(B, T)` or `(B,)` | `None` | task-specific loss target (`-100` ignored for MLM/token) |
| `output_attentions`, `output_hidden_states` | bool | `False` | `output_hidden_states` returns `D + 1` tensors; `output_attentions` forces manual softmax (`D` tensors) |
| `return_qk_layers`, `return_hidden_layers` | `Sequence[int] \| None` | `None` | distillation hooks populating `qk_states` / selected hidden layers (`OplmBaseModelOutput` / `OplmMaskedLMOutput`) |
| `evo_time`, `evo_sub_budget`, `evo_indel_budget`, `evo_locked_mask`, `return_evo_rates` | tensors / bool | `None` / `False` | `OPLM.evo` conditioning & CTMC rates (`OplmEvoOutput`) |

## Numerical precision and determinism

Training runs under CUDA bf16 autocast with fp32 master weights; norms, attention softmax, RoPE,
and Canon accumulation compute in fp32 internally. At inference, `from_pretrained` and
`load_model_for_inference` preserve the checkpoint's saved dtype unless `dtype=` is passed
explicitly (do not use deprecated `torch_dtype=`). Manual attention (`output_attentions=True`) is
bitwise reproducible on fixed hardware; fused SDPA/Flex/varlen kernels vary within ~1e-3 across
hardware/CUDA builds.

## Parameter count

With `n_norm = 2` (LayerNorm) or `1` (RMSNorm), per-layer parameters are:

- Attention: `4*D^2` (`5*D^2` with default `attn_output_gate="sigmoid"`), plus QK-norm
  (`2*n_norm*d` for `channel`, `2*D` for `full`), plus `pre-norm` (`n_norm*D`) and sandwich
  `post-norm` (`n_norm*D`), plus `1` scalar for `value_residual="learnable"` (`l > 0`).
- FFN: `3*D*F` (`2*D*F` for `relu2`), plus `pre-norm` and sandwich `post-norm`.
- Canon: `k_l*D` each for A and C, **`3*k_l*D`** for B (Q/K/V), and **`k_l*F`** for D.
- Plus embeddings (`V*D`), final norm (`n_norm*D`), MLM head (`D^2 + D + n_norm*D + D*V + V`), and
  any enabled loop/evo modules.

Because presets inherit `base.yaml` (sandwich norms, `attn_output_gate="sigmoid"`, Canon A–D
`k = 7`), `oplm info --preset 170M` reports **185.8M** parameters. Always use
`oplm info --preset <name>` (or `--config <file>`) for exact counts.

## `src/oplm/model/` layout

| Module | Owns |
| --- | --- |
| `configuration_oplm.py` | `OplmConfig` (HF `PretrainedConfig`) validation, μP helpers, `_REMOTE_CODE_DEPS`. |
| `tokenization_oplm.py` | `OplmTokenizerFast` (33-token ESM-C-compatible vocabulary). |
| `modeling_oplm.py` | Public `OplmModel`, `OplmForMaskedLM`, `OplmForSequenceClassification`, `OplmForTokenClassification`. |
| `transformer.py` | `OplmBlock` and `OplmStack` (norms, residual scaling, looping, SAC policy). |
| `attention.py`, `rope.py` | Multi-head attention (SDPA, Flex, varlen, manual), QK-norm, output gate, value residual, RoPE/NoPE. |
| `conv.py`, `canon_kernel.py` | Canon depthwise 1-D convs, reference implementation, and CUDA Triton `canon_conv` / `canon_conv_qkv` ops. |
| `ffn.py`, `norm.py`, `embedding.py`, `masking.py`, `outputs.py` | SwiGLU/GEGLU/relu2 FFN, fp32 norms, embeddings/pooling, pad-mask helpers, `LogitsConfig`/`LogitsOutput`. |
| `looping.py`, `loop_modules.py` | Layer execution schedules and Step-2 loop extensions. |
| `evo_modules.py` | `EvoConditioner`, `EvoBlockModulator`, and `EvoCTMCHead` for `OPLM.evo`. |
