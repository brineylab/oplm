# Data

How the data was built and how to download it: [../data.md](../data.md). Defaults are in
`src/oplm/configs/data/base.yaml`.

| Choice | Where the value lives | Evidence |
|---|---|---|
| Training set composition and clustering thresholds | [../data.md](../data.md), *Training data* | provenance, not an experiment: [../data.md](../data.md), *How the training set was built* |
| uniref70 share of decay-phase tokens | production config, not committed yet | [decay-uniref70-share](evidence/decay-uniref70-share/README.md) |
| Stable-phase mix between sources | `data.train` in `configs/scaling.yaml` ([../data.md](../data.md), *Training data*) | not varied in any run; [training-length-and-overfitting](evidence/training-length-and-overfitting/README.md) shows no overfitting at row fraction 0.05 |
| Antibody fraction in the decay phase | production config, not committed yet; proxy row fractions are in the record | [antibody-fraction](evidence/antibody-fraction/README.md) |
| Member sampling for uniref70 in the decay phase | production config, not committed yet (`sample_members` on the `data.train` source) | [member-sampling-check](evidence/member-sampling-check/README.md) (correctness only; effect on quality not isolated) |
| Global shuffle of the training shards | [../data.md](../data.md), *Shuffling* | `to backfill`: [../data.md](../data.md), *Why the data is shuffled*, cites the investigation at a pinned commit |
| Sequence packing and token-budget batching | `data.pack_sequences`, `train.tokens_per_step` in `configs/scaling.yaml` | Throughput choice with identical masking/loss semantics ([../training.md](../training.md), *Sequence packing*) |
| 1D + 2D MSA Pairformer teacher distillation corpus and `Neff` gating | `distill.*` in [../config.md](../config.md) | `to backfill` |
| Evolutionary pair corpus (`OPLM.evo`) | `evo.*` in `configs/evo/170m_full_uniref50.yaml` ([../evo.md](../evo.md)) | `to backfill` |
