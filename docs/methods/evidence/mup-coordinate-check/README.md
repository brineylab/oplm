# The μP implementation passes the coordinate check

**Status:** settled

## Question

Is μP implemented correctly — across width, across the 32:1 preset ray, and across depth — so that a
base learning rate tuned at one size carries over to the other model sizes? The test is two-sided at
step `t = 3`: with μP on, activation deltas `delta_rms = ||h_t - h_0||` and (in width mode)
own-parameter updates `update_rms = ||ΔW x_0||` must be non-zero and stay within `[0.50×, 2.00×]`
across the swept axis; with μP off (or broken scaling), they must fail.

## Arms

`oplm sweep coord-check`, 3 optimizer steps on 1×B200 (commit `7e43f48`), recording total activation
RMS, `delta_rms`, and `update_rms` across every `nn.Linear`, `nn.Embedding`, `CanonConv`,
`OplmBlock`, `final_norm`, and pre-norm `residual_final`, inheriting each recipe's actual optimizer,
base LR, `adamw_lr_mult`, `mup_output_mult`, and depth exponent (with weight decay zeroed):

- **oplm:** the production recipe (`configs/oplm-production.yaml`: Muon `lr=0.0063`,
  `muon_adjust_lr_fn=original`, `adamw_lr_mult=0.333`, `mup_output_mult=1.0`, sandwich norm, Canon
  A/B/C/D, `residual_scaling=sqrt_num_layers`).
- **esmc:** the ESM-C comparison recipe (`configs/esm-c.yaml`: AdamW `lr=0.0008`,
  `mup_output_mult=0.5`, pre-norm, no Canon, `residual_scaling=esmc`).

Arms run:

- **width, μP on / off:** widths 384, 768, 1536 at depth 24, base width 768 (both recipes).
- **preset ray, μP on:** widths 512, 768, 1024, 1280 with depth co-scaled at 32:1 (`L = 16 → 40`),
  `mup_depth_lr_exponent=0.5` (both recipes).
- **depth, `e=0.5` vs `e=0.0`:** fixed width 768, depths 16, 24, 40, 80 (`5×` depth range,
  `mup_depth_reference_layers=24`), testing the production depth LR correction on OPLM.

## Result

Both recipes pass width and preset-ray checks with wide margin, both μP-off controls blow up, and
the depth check confirms `mup_depth_lr_exponent=0.5` keeps residual-stream delta growth less than
half as steep as `e=0.0` across a `5×` depth span.

| arm | axis | passed | worst checked `delta_rms` | worst `update_rms` |
|---|---|---|---|---|
| oplm-width-mup | width 384 → 1536 | true | `lm_head.decoder` 0.94× | `lm_head.dense` 0.85× |
| oplm-width-control | width 384 → 1536 | false | `ffn.down_proj` 8.82× | `ffn.down_proj` 3.91× |
| oplm-ray-mup | width 512 → 1280 (32:1) | true | `lm_head.dense` 1.10× | — (blocks 0.61×–0.68×) |
| oplm-depth-e0.5 | depth 16 → 80 (`w=768`) | true | `residual_final` 1.30× | — (blocks 0.42×–0.47×) |
| oplm-depth-e0.0 | depth 16 → 80 (`w=768`) | true | `residual_final` 1.74× | — (blocks 0.92×–1.06×) |
| esmc-width-mup | width 384 → 1536 | true | `layers.*` 1.68× | `lm_head.decoder` 1.10× |
| esmc-width-control | width 384 → 1536 | false | `ffn.down_proj` 26.16× | `ffn.down_proj` 12.55× |
| esmc-ray-mup | width 512 → 1280 (32:1) | true | `layers.*` 0.72× | — (blocks 0.56×–0.65×) |

Key details:

- **OPLM width (`384 → 1536`):** every backbone module — including all Canon convolutions
  (`conv_a`, `conv_b_{q,k,v}`, `conv_c`, `conv_d`) — sits within `0.96×–1.05×` on `delta_rms` and
  `0.98×–1.06×` on `update_rms`; `residual_final` `delta_rms` is `1.00×`.
- **OPLM depth (`L = 16 → 80`, `w = 768`):** with `e = 0.5`, per-block `update_rms` tracks
  `(16 / 80)^0.5 = 0.45×` (`0.42×–0.47×`) and `residual_final` `delta_rms` grows `1.30×`
  (`2.03 → 2.64`, empirical `~ L^0.16`). With `e = 0.0`, per-block updates stay `~ 1.0×`
  (`0.92×–1.06×`) and `residual_final` grows `1.74×` on `delta_rms` (`1.95 → 3.38`, `~ L^0.34`,
  `1.85×` total RMS), approaching the `2.0×` bound by `L = 80`. On the 32:1 preset ray
  (`512/16L → 1280/40L`), `e = 0.5` keeps `residual_final` `delta_rms` at `1.06×`.
- **ESM-C width (`384 → 1536`):** every module's `update_rms` sits within `1.00×–1.10×`, and
  residual/down-projection `delta_rms` stays within `1.68×` (`1.61×` at `residual_final`), while
  the μP-off control explodes (`26.16×` on `ffn.down_proj`, `15.31×` on `residual_final`).
- **Oracle negative controls (same job):** forcing broken `muon_adjust_lr_fn=match_rms_adamw` on
  OPLM (`384 → 1536`) fails on `update_rms` (`2.01×` on `attention.k_proj` and `ffn.gate_proj`)
  even though total activation `rms` (`1.95×`) and `delta_rms` (`1.83×`) stayed below `2.0×`;
  freezing updates (`lr = 0`) fails on zero-update detection.

`growth.csv` has every module for every arm, and `raw/` has the tool's per-layer, per-step output
(columns `width`, `depth`, `module`, `step`, `rms`, `delta_rms`, `update_rms`).

## Runs

- Slurm job `14563` on `coreweave-barcelona` (1× NVIDIA B200, PyTorch `2.13.0+cu130`, 522 s),
  flyloft job `mup-coord-check-gpu-011b4a43`, remote path
  `/mnt/data/flyloft/briney/jobs/mup-coord-check-gpu-011b4a43/out/`.
- `configs/` holds the recipe config each run was given (`configs/oplm-production.yaml` and
  `configs/esm-c.yaml`), not a per-width resolved config: the tool builds its own models across the
  swept widths and depths. These runs do not log to W&B.
- How to run it and how to read it: [mup-lr.md](../../../mup-lr.md), *Run the coordinate check* and
  *Coordinate check*.

## Caveats

- **Attention pre-softmax logits live inside SDPA** and are not hooked.
- **Three steps at initialization scale.** The check verifies the parameterization and catches
  broken scaling rules, not full-horizon LR transfer; that is tested by the 800M cells of
  [base-lr-funnel](../base-lr-funnel/README.md).
- **Fixed-width depth check stops at `L = 80`.** Even with `e = 0.0`, OPLM's `1 / √(2L)` branch
  init damping keeps 3-step `residual_final` growth at `1.74×` through `L = 80` (below `2.0×`
  though growing as `~ L^0.34` vs `~ L^0.16` for `e = 0.5`). Full-run depth transfer for `e = 0.5`
  versus `e = 0.0` at 800M+ has not been swept directly.
- The preset ray co-scales depth with width, so it is an empirical check of the combined behavior
  alongside the fixed-depth width and fixed-width depth checks.
