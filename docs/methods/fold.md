# Structure prediction head

How the fold head works and what has been measured: [../FOLD.md](../FOLD.md). Configs are in
`configs/fold/`.

> **Pending:** the pair-width comparison; the two proof runs (jobs 35927 and 35928, 50k steps) are still training (waiting on #48).

| Choice | Where the value lives | Evidence |
|---|---|---|
| Language-model base for the fold head | `fold.lm` in `configs/fold/proof-w256.yaml` | A temporary stand-in, not a comparison: frozen ESM-C 600M, because no OPLM checkpoint exists yet. The rerun on an OPLM base is #49 |
| PDB-only, single-chain training data | [../FOLD.md](../FOLD.md), *Training data* | The scope of the pipeline proof, not a tested choice. Distillation data and multi-chain examples are deferred to #49 |
| Pair width (128 vs 256) | `fold.model.pair_width` in `configs/fold/proof-w256.yaml` | Width 256 beat 128 by +0.016 pooled TM at step 20k (95% CI [0.013, 0.020]); cost, memory, and held-out scores archived at [`docs/fold/m2/README.md`](https://github.com/brineylab/oplm/blob/a86b2b3/docs/fold/m2/README.md) |
| Inference memory and maximum length | [../FOLD.md](../FOLD.md), *Inference memory and maximum length* | Same section, *Current* and *Why and what was ruled out*; raw 24-block sweeps archived at [`65bbf5a.json`](https://github.com/brineylab/oplm/blob/ddf4c2e/docs/fold/inference-memory/65bbf5a.json) and [`65bbf5a-training.json`](https://github.com/brineylab/oplm/blob/ddf4c2e/docs/fold/inference-memory/65bbf5a-training.json) |
