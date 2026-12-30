# Architecture

How the model works: [../architecture.md](../architecture.md). Sizes are the presets in
`src/oplm/configs/model/presets/`; defaults are in `src/oplm/configs/model/base.yaml`.

| Choice | Where the value lives | Evidence |
|---|---|---|
| OPLM architecture against an ESM-C-style baseline | `src/oplm/configs/model/base.yaml` | [oplm-vs-esmc-recipe](evidence/oplm-vs-esmc-recipe/README.md) |
| 32:1 width:depth preset scaling ray (50M–12B) | `src/oplm/configs/model/presets/` | [mup-coordinate-check](evidence/mup-coordinate-check/README.md) (preset ray) |
| Sandwich norm & per-channel QK-norm | `model.norm_strategy`, `model.qk_norm_mode` in `src/oplm/configs/model/base.yaml` | [oplm-vs-esmc-recipe](evidence/oplm-vs-esmc-recipe/README.md) (confounded with full OPLM recipe; isolated ablation `to backfill`) |
| Post-SDPA sigmoid attention output gate | `model.attn_output_gate` in `src/oplm/configs/model/base.yaml` | [oplm-vs-esmc-recipe](evidence/oplm-vs-esmc-recipe/README.md) (isolated ablation `to backfill`) |
| Learnable ResFormer value residual | `model.value_residual` in `src/oplm/configs/model/base.yaml` | [oplm-vs-esmc-recipe](evidence/oplm-vs-esmc-recipe/README.md) (isolated ablation `to backfill`) |
| Canon layers are on | `model.canon_enabled` in `src/oplm/configs/model/base.yaml` | [canon-ablation](evidence/canon-ablation/README.md) |
| RoPE frequency, rotation fraction, and context length | `model.rope_theta`, `model.rope_fraction` in `src/oplm/configs/model/base.yaml`; `model.max_position_embeddings` in `configs/scaling.yaml` | `to backfill` |
| Packed attention backend (`flex` / `varlen` / `sdpa`) | `model.packed_attention` in `configs/scaling.yaml` | [../architecture.md](../architecture.md), *Packed attention* (throughput choice; numerically equivalent to padded SDPA) |
| Layer looping (off by default; not decided for production) | `model.num_loops`, `model.loop_strategy` in `src/oplm/configs/model/base.yaml` | [looping](evidence/looping/README.md) |
| Residual gate is off | `model.residual_gate` in `src/oplm/configs/model/base.yaml` | [residual-gate](evidence/residual-gate/README.md) |
| Residual scaling and μP hooks | `src/oplm/configs/model/base.yaml` | [mup-coordinate-check](evidence/mup-coordinate-check/README.md) |
| Evolutionary conditioning and CTMC head (`OPLM.evo`) | `model.evo_enabled` in `configs/evo/170m_full_uniref50.yaml` | `to backfill` ([../evo.md](../evo.md)) |
