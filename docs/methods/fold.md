# Structure prediction head

How the fold head works and how to run it: [../fold.md](../fold.md). Defaults live in
`src/oplm/configs/fold/base.yaml` and `FoldConfig` (`src/oplm/fold/configuration_fold.py`);
example proof config: `configs/fold/proof-w256.yaml`.

| Choice | Where the value lives | Evidence |
|---|---|---|
| Language-model base for the fold head | `fold.lm` in `configs/fold/proof-w256.yaml` | A temporary stand-in, not a comparison: frozen ESM-C 600M, because no OPLM checkpoint exists yet. The rerun on an OPLM base is #49 |
| All-atom multimer training data and multi-chain cropping (`STRUCTURE_SCHEMA` v2) | `fold.contiguous_prob`, `fold.spatial_prob`, `fold.interface_prob`, `fold.atoms_per_token_budget` in `src/oplm/configs/fold/base.yaml` ([../fold.md](../fold.md), *Training data*) | `to backfill` (replaces single-chain PDB proof pipeline) |
| Modular v1 trunk (`pairformer`, asymmetric `TriMul`, contractive recurrence, `EDR`, optional `GeometricMoE`, `SITE`/`CONTACT` constraints) | `fold.model` (`FoldConfig` in `src/oplm/fold/configuration_fold.py`) | `to backfill` |
| Modality-weighted all-atom diffusion, smooth-lDDT, bond, and confidence losses | `fold.loss_*` in `src/oplm/configs/fold/base.yaml` | `to backfill` |
| Pair width (128 vs 256) | `fold.model` (`pair_width`) in `configs/fold/proof-w256.yaml` | Width 256 beat 128 by +0.016 pooled TM at step 20k (95% CI [0.013, 0.020]); cost, memory, and held-out scores archived at [`docs/fold/m2/README.md`](https://github.com/brineylab/oplm/blob/a86b2b3/docs/fold/m2/README.md) |
| Inference memory and maximum length | [../fold.md](../fold.md), *Inference memory and maximum length* | On 1× NVIDIA B200 (178.4 GiB, `pair_width=256`, `inference_chunk_size=128`, `return_pair_logits=False`, `expandable_segments:True`), row-chunking + bf16 confidence + per-sample scoring cut peak memory from 35/131 pair units (`S=1/5` at `28c97ac`) to 11 units for both `S=1` and `S=5` (up to 5,632 tokens dense `pair_only` at `65bbf5a`, 167.8 GiB; 5,120-token 4-chain all-atom v1 at `8533d66` uses 138.2 GiB dense / 138.3 GiB MoE; 2,048-token checkpointed training uses 110.2–163.6 GiB). Raw sweeps archived at [`28c97ac-baseline.json`](https://github.com/brineylab/oplm/blob/ddf4c2e/docs/fold/inference-memory/28c97ac-baseline.json), [`788fece.json`](https://github.com/brineylab/oplm/blob/ddf4c2e/docs/fold/inference-memory/788fece.json), [`65bbf5a.json`](https://github.com/brineylab/oplm/blob/ddf4c2e/docs/fold/inference-memory/65bbf5a.json), and [`65bbf5a-training.json`](https://github.com/brineylab/oplm/blob/ddf4c2e/docs/fold/inference-memory/65bbf5a-training.json) |
