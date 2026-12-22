# `OPLM.evo` Model, Mid-Training/Annealing & Eval Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the dual-mode encoder-only `OPLM.evo` CTMC/Edit-Flow extension to `OplmForMaskedLM`, its `EvoTask` training pipeline for Layer 2 evolutionary pair Parquet shards (with optional MLM and 1D+2D distillation anchoring), adaptive $\tau$-leaping inference and bidirectional CTMC VEP, Tier-1 in-training and Tier-2 offline eval harnesses, and Stage 1–2 170M annealing configs for `alava`.

**Architecture:** `OplmConfig` gains opt-in `evo_*` fields (`evo_enabled: bool = False`) wired into `src/oplm/model/evo_modules.py`, `transformer.py`, and `modeling_oplm.py` with zero-initialized per-block FiLM (`(1 + scale) * norm + shift`) bypassed completely when `evo_time is None`, keeping base `OplmForMaskedLM` bit-exact. Training, bridge sampling, time-scaled Bregman loss, adaptive $\tau$-leaping, and CTMC VEP live cleanly under `src/oplm/evo/`, plugging into `Trainer` via `EvoTask` (keeping DDP `find_unused_parameters=False` via paired anchor steps and gated `AuxContactManager`). Tier-1 evals register in `src/oplm/eval/tasks/`, Tier-2 tree/engineering benchmarks live in `tools/evo_eval/`, and `alava` 170M configs live under `configs/evo/`.

**Tech Stack:** Python 3.11+, PyTorch (DDP/HSDP, `torch.compile`, SAC, `varlen` packed attention), `transformers` (`PreTrainedModel` + `trust_remote_code`), `pyarrow`, `numpy`, `pytest`, `ruff`, `ty`, `flyloft` (`alava`, `coreweave-barcelona`, `esmfold2-fast@1.0.0`, `boltz-2@1.0.2`, `esm-if1@1.0.0`).

**Spec:** [`docs/superpowers/specs/2026-12-15-oplm-evo-model-annealing-design.md`](../specs/2026-12-15-oplm-evo-model-annealing-design.md)

## Global Constraints

- Python 3.11+, `from __future__ import annotations` in every file, full type hints, `pathlib.Path` (no `os.path`), no logic in `__init__.py`, 100-char line length, Google-style docstrings on public APIs (`ruff check src/ tools/evo_eval/ tests/`, `ruff format --check`, `ty check src/` clean).
- Clean-room implementation only (MIT/Apache-2.0); never copy code from `songlab-cal/peint` or CC BY-NC repos (`flow_matching`).
- `trust_remote_code=True` depth-1 rule: `src/oplm/model/evo_modules.py` must be directly imported in `src/oplm/model/modeling_oplm.py` (and referenced in `_REMOTE_CODE_DEPS` if needed).
- Bit-exact `OplmForMaskedLM` compatibility when `evo_time=None` (bypass FiLM completely; zero extra FLOPs; never zero-gate pretrained residual writes).
- Packed `varlen` conditioning: pass per-token `evo_cond: (B, T, cond_dim)` derived from per-segment `(t_rem, sub_budget, indel_budget)`, never assuming one scalar `t` per batch row.
- Locked-motif insertion-slot invariant across training and default inference: `slot_locked[i] = locked[i] & locked[i + 1]` (with `<bos>` and `<eos>` sentinel `0`); training unlocks `i + 1` if any remaining insertion falls on `slot_locked[i] == 1`; inference supports `lock_flanking_indels: bool = False`.
- Exact time-scaled CTMC Bregman loss (§5.4) with `evo_max_rate = 500.0` (clamped `[1e-5, 500.0]` in `fp32`), `q_ins` supervised on `a_next`, and zero-remaining-edit bridge samples retained.
- Keep `Trainer` DDP `find_unused_parameters=False` intact: every optimizer step runs Evo; when `anchor_fraction > 0`, pair anchor micro-batches inside scheduled optimizer steps and gate `AuxContactManager.step()` on `self._aux_ran_in_window`.
- `alava` 170M checkpoints (`A1–A3`) are `norm_strategy: pre`, `max_position_embeddings: 2049`, initialized via `train.init_from` with 1D+2D distillation shards at `/mnt/data/briney/oplm-data/uniref-distillation/`.
- Update `docs/evo.md`, `docs/README.md`, and `docs/config.md` so `tests/test_docs.py` stays green.

## Review Focus

- **Packed `varlen` segment leakage in FiLM and `<bos>`/`<eos>` masks:** In a packed row containing 3 transitions with different `t_rem`, `locked_mask`, and insertion slots, `<eos>` of segment $k$ must NEVER be treated as `<bos>` slot 0 of segment $k+1$ or emit `sub`/`del`/`ins` loss terms, and `evo_cond` must match unpacked forwards to `1e-6` in fp32 (pinned in Task 2 & Task 3 tests).
- **Transient length overshoot during CIGAR bridge interpolation:** When a pair has both deletions and insertions (e.g., `L_a = 2030`, `30` deletions, `30` insertions), applying insertions before deletions can transiently yield `L_u = 2060 > max_seq_len`; `sample_evo_bridge` must detect and cleanly resample/guard `L_u + 2 <= max_position_embeddings` without truncating edit indices out of bounds (pinned in Task 3 tests).
- **DDP unused-parameter crash and `AuxContactManager` drift at `grad_accum == 1` vs `>= 2`:** Anchored runs (`B2`, `B3`) at 64 GPUs (`grad_accum == 1`) and 8 GPUs (`grad_accum == 8`) must produce non-None gradients on ALL `evo_*` parameters on every optimizer step and step `AuxContactManager` ONLY when a distillation micro-batch ran in that window (pinned in Task 4 tests).
- **Dynamic coordinate shift of `locked_mask` across multi-step insertions & deletions:** During $\tau$-leaping, inserting 3 residues upstream of a locked motif and deleting 2 residues downstream must shift locked indices accurately so `0.0%` of originally locked residues are ever mutated or deleted (pinned in Task 5 tests).
- **Indel VEP alignment edge cases (N-terminal, C-terminal, compound sub+indel, and length-mismatch assays):** `score_variants_ctmc` must handle insertions at slot `0` (N-term) and slot `L` (C-term), multi-residue deletions, and compound sub+indel variants with exact antisymmetry `LLR(wt, mut) == -LLR(mut, wt)` and finite scores (pinned in Task 5 & Task 6 tests).

---

## File Map

| File | Responsibility |
|---|---|
| `src/oplm/model/evo_modules.py` | `EvoConditioner`, `EvoBlockModulator`, `EvoCTMCHead`, `_inverse_softplus` |
| `src/oplm/model/configuration_oplm.py` | Add & validate `evo_enabled`, `evo_cond_dim`, `evo_t_min`, `evo_t_max`, `evo_prior_sub_rate`, `evo_prior_indel_rate`, `evo_max_rate` |
| `src/oplm/model/transformer.py` | Guarded FiLM modulation in `OplmBlock` (all 4 norm strategies + SAC/full checkpoint) and `evo_conditioner`/`evo_lock_embed` in `OplmStack` |
| `src/oplm/model/modeling_oplm.py` | `OplmEvoOutput`, `evo_head` on `OplmForMaskedLM`, `forward_evo` / optional `evo_*` args, `trust_remote_code` depth-1 import |
| `src/oplm/training/initialization.py` | Allow `evo_enabled: False -> True` in `load_initial_model`, zero-init FiLM/lock, warm-start `evo_head.ins_*` from `lm_head`, prior biases |
| `src/oplm/training/optim.py` & `mup.py` | Route `evo_head.*` as AdamW (never Muon), add `evo_head` readout suffixes to `mup.py`, apply `evo_head_lr_mult`, preserve `_init_bias` decay targets |
| `src/oplm/evo/__init__.py` | Empty package marker |
| `src/oplm/evo/bridge.py` | `flip_cigar`, `parse_cigar_edits`, `BridgeSample`, `sample_evo_bridge` (Option A budgets, locked-motif invariant, length guard) |
| `src/oplm/evo/loss.py` | `EvoLossBreakdown`, `compute_evo_bregman_loss` (exact time-scaled CTMC Bregman + bin/edit decompositions) |
| `src/oplm/evo/data.py` | `EvoPairDataset`, `collate_evo_batch` (greedy `varlen` packing), `build_evo_dataloader` |
| `src/oplm/config.py` | `EvoRunConfig`, root `OplmConfig.evo`, `DataConfig.anchor_train`, `validate_evo_compat` (called in `load_config` & `Trainer`) |
| `src/oplm/evo/training.py` | `EvoTask` (TrainTask + paired DDP-safe anchor stepping + gated `AuxContactManager` + optional `distill_aux_init_from`) |
| `src/oplm/training/trainer.py` | Dispatch `cfg.evo is not None` to `EvoTask` and call `validate_evo_compat` |
| `src/oplm/evo/sampler.py` | `EvolveConfig`, `EvolveResult`, `evolve_sequence`, `evolve_batch` (adaptive $\Delta t$ $\tau$-leaping, dynamic lock tracking) |
| `src/oplm/evo/vep.py` | `VariantEdit`, `extract_variant_edits`, `score_variants_ctmc` (bidirectional detailed-balance CTMC LLR for subs & indels) |
| `src/oplm/data/variant/loader.py` | `IndelVariantAssay`, `load_indel_variant_assays` (ProteinGym 66 DMS indels & clinical indels) |
| `src/oplm/eval/tasks/evo_bridge.py` | `@register_eval_task("evo_bridge")` (held-out bridge loss, `ins_del_ratio`, calibration, budget MAE, Chapman–Kolmogorov) |
| `src/oplm/eval/tasks/proteingym_indels.py` | `@register_eval_task("proteingym_indels")` (Spearman, AUROC, top-k precision via `score_variants_ctmc`) |
| `src/oplm/eval/tasks/proteingym.py` & `variant_scoring.py` & `__init__.py` | Optional `scoring="ctmc"` on `proteingym`, register `evo_bridge` and `proteingym_indels` |
| `tools/evo_eval/{__init__,trees,engineering,cluster_eval}.py` | Tier-2 offline PEINT 553-tree + 80 novel-Pfam OOD + engineering Pareto + `flyloft` toolshed eval runners |
| `configs/evo/*.yaml` | Stage 1 (`A1–A3`, `B1–B3`, `C1–C3`) and Stage 2 Gate 2 (`D1–D3`) 170M `alava` configs |
| `docs/evo.md`, `docs/README.md`, `docs/config.md` | Home doc for `OPLM.evo` + config reference updates |
| `tests/{model,evo,eval,evo_eval}/test_*.py` | Fast, deterministic TDD unit & integration suite mirroring every module |

---

### Task 1: `OplmConfig` Evo Fields & Conditioning / CTMC Head Modules

**Files:**
- Create: `src/oplm/model/evo_modules.py`
- Modify: `src/oplm/model/configuration_oplm.py`
- Test: `tests/model/test_evo_modules.py`

**Interfaces:**
- Consumes: `src/oplm/model/norm.py` (`make_norm`), `src/oplm/data/tokenizer.py` (canonical 20-AA token ID ordering `ARNDCQEGHILKMFPSTWYV` or ESM-C vocab IDs derived from tokenizer).
- Produces:
  - In `OplmConfig`: `evo_enabled: bool = False`, `evo_cond_dim: int = 128`, `evo_t_min: float = 0.005`, `evo_t_max: float = 2.5`, `evo_prior_sub_rate: float = 0.5`, `evo_prior_indel_rate: float = 0.05`, `evo_max_rate: float = 500.0`.
  - In `src/oplm/model/evo_modules.py`:
    - `inverse_softplus(y: float) -> float`
    - `EvoConditioner(cond_dim: int, t_min: float = 0.005, t_max: float = 2.5, norm_type: str = "layernorm", norm_eps: float = 1e-6)` with `forward(evo_time: Tensor, sub_budget: Tensor | None = None, has_sub_budget: Tensor | None = None, indel_budget: Tensor | None = None, has_indel_budget: Tensor | None = None) -> Tensor` returning `(B, T, cond_dim)`.
    - `EvoBlockModulator(cond_dim: int, hidden_size: int, rank: int = 64)` with `down: nn.Linear(cond_dim, min(rank, cond_dim), bias=False)` and `proj: nn.Linear(min(rank, cond_dim), 4 * hidden_size, bias=True)` (`proj._init_zero = True`) returning `(scale_attn, shift_attn, scale_ffn, shift_ffn)` each `(B, T, hidden_size)` (~2.9% param overhead at 170M, <1.2% at 600M/1B).
    - `EvoRateOutputs` dataclass (`sub_rate: Tensor`, `sub_log_probs: Tensor`, `del_rate: Tensor`, `ins_rate: Tensor`, `ins_log_probs: Tensor` — all `fp32`, shapes `(B, T)` and `(B, T, 20)`).
    - `EvoCTMCHead(config: OplmConfig, aa_token_ids: tuple[int, ...])` with `sub_rate_proj`, `del_rate_proj`, `ins_rate_proj` (each `Linear(hidden_size, 1, bias=True)` tagged `_init_zero = True`, `_is_readout = True`, `_init_bias = inverse_softplus(prior)`), `ins_dense`, `ins_norm`, `ins_decoder` (`_is_readout = True`), `forward(hidden_states: Tensor, lm_logits: Tensor, input_ids: Tensor) -> EvoRateOutputs`, `warm_start_from_mlm_head(lm_head: nn.Module) -> None`, and `reset_rate_biases() -> None`.

- [ ] **Step 1: Write failing tests in `tests/model/test_evo_modules.py`**

```python
def test_oplm_config_evo_defaults_and_validation() -> None:
    cfg = OplmConfig()
    assert cfg.evo_enabled is False
    assert cfg.evo_cond_dim == 128
    assert cfg.evo_max_rate == 500.0
    with pytest.raises(ValueError):
        OplmConfig(evo_enabled=True, evo_t_min=1.0, evo_t_max=0.5)
    with pytest.raises(ValueError):
        OplmConfig(evo_enabled=True, evo_prior_sub_rate=0.0)

def test_evo_block_modulator_is_exact_identity_at_init() -> None:
    mod = EvoBlockModulator(cond_dim=128, hidden_size=64)
    cond = torch.randn(2, 10, 128)
    s_a, b_a, s_f, b_f = mod(cond)
    assert all(torch.equal(t, torch.zeros(2, 10, 64)) for t in (s_a, b_a, s_f, b_f))

def test_evo_conditioner_distinguishes_null_budget_from_zero_indel_budget() -> None:
    cond_mod = EvoConditioner(cond_dim=128)
    t = torch.full((1, 8), 0.3)
    c_null = cond_mod(t, indel_budget=torch.zeros(1, 8), has_indel_budget=torch.zeros(1, 8))
    c_zero = cond_mod(t, indel_budget=torch.zeros(1, 8), has_indel_budget=torch.ones(1, 8))
    assert c_null.shape == (1, 8, 128)
    assert not torch.allclose(c_null, c_zero)

def test_evo_ctmc_head_prior_biases_self_masking_and_rate_clamps() -> None:
    cfg = OplmConfig(hidden_size=64, vocab_size=33, evo_enabled=True)
    aa_ids = tuple(range(4, 24))
    head = EvoCTMCHead(cfg, aa_token_ids=aa_ids)
    # Zero hidden states -> rates equal exact priors (0.5 sub, 0.05 del/ins)
    h = torch.zeros(1, 6, 64)
    logits = torch.zeros(1, 6, 33)
    ids = torch.tensor([[0, 4, 5, 6, 7, 2]])
    out = head(h, logits, ids)
    assert out.sub_rate.dtype == torch.float32
    assert torch.allclose(out.sub_rate, torch.full((1, 6), 0.5), atol=1e-4)
    assert torch.allclose(out.del_rate, torch.full((1, 6), 0.05), atol=1e-4)
    assert torch.allclose(out.ins_rate, torch.full((1, 6), 0.05), atol=1e-4)
    # Self-substitution at residue position 1 (token id 4 -> aa index 0) is masked out (-inf)
    assert math.isinf(out.sub_log_probs[0, 1, 0].item()) and out.sub_log_probs[0, 1, 0].item() < 0
    assert torch.allclose(out.sub_log_probs[0, 1].exp().sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(out.ins_log_probs[0, 1].exp().sum(), torch.tensor(1.0), atol=1e-5)
    # Extreme logits stay clamped within [1e-5, 500.0]
    out_hi = head(torch.full((1, 6, 64), 1e4), logits, ids)
    assert (out_hi.sub_rate <= 500.0).all() and (out_hi.sub_rate >= 1e-5).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/model/test_evo_modules.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'oplm.model.evo_modules'`)

- [ ] **Step 3: Implement `OplmConfig` evo fields and `src/oplm/model/evo_modules.py`**

Add the 7 `evo_*` fields and validation (`evo_cond_dim > 0`, `0 < evo_t_min < evo_t_max`, `evo_prior_sub_rate > 0`, `evo_prior_indel_rate > 0`, `evo_max_rate > 0`) to `OplmConfig.__init__` in `src/oplm/model/configuration_oplm.py`. Implement `src/oplm/model/evo_modules.py` with fp32 Fourier encoding (`64` dims), learned `null_sub_embed`/`null_indel_embed`, zero-init `EvoBlockModulator`, and `EvoCTMCHead` (zero-init rate projection weights + `_init_bias = inverse_softplus(prior)` so `h=0` hits exact priors and `weight_decay_to_init` decays toward priors).

- [ ] **Step 4: Run tests, lint, and type check**

Run: `.venv/bin/python -m pytest tests/model/test_evo_modules.py -v && .venv/bin/ruff check src/oplm/model/ tests/model/test_evo_modules.py && env -u CONDA_PREFIX .venv/bin/ty check --python .venv src/`
Expected: PASS, 0 lint/type issues.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/model/configuration_oplm.py src/oplm/model/evo_modules.py tests/model/test_evo_modules.py
git commit -m "feat(evo): add OplmConfig evo fields and conditioning/CTMC rate modules"
```

---

### Task 2: Dual-Mode `OplmBlock` / `OplmStack` / `OplmForMaskedLM`, `init_from`, and Optimizer Routing

**Files:**
- Modify: `src/oplm/model/transformer.py`
- Modify: `src/oplm/model/modeling_oplm.py`
- Modify: `src/oplm/training/initialization.py`
- Modify: `src/oplm/training/mup.py`
- Modify: `src/oplm/training/optim.py`
- Test: `tests/model/test_evo_model.py`

**Interfaces:**
- Consumes (Task 1): `oplm.model.OplmConfig` `evo_*` fields, `EvoConditioner`, `EvoBlockModulator`, `EvoCTMCHead`, `EvoRateOutputs`.
- Produces:
  - `OplmBlock.forward(..., evo_cond: Tensor | None = None)` (applies `(1 + scale) * norm + shift` on `attn_base` and `h_norm` across `pre`/`sandwich`/`post_sdpa`/`hybrid`; bypassed when `evo_cond is None`; forwarded cleanly through SAC & full `torch.utils.checkpoint`).
  - `OplmStack.forward` and `OplmModel.forward(..., evo_time: Tensor | None = None, sub_budget: Tensor | None = None, has_sub_budget: Tensor | None = None, indel_budget: Tensor | None = None, has_indel_budget: Tensor | None = None, locked_mask: Tensor | None = None)` (`OplmStack` adds `evo_lock_embed` when `locked_mask is not None` and computes `evo_cond` once when `evo_time is not None`; `OplmModel` forwards all 6 kwargs to `self.backbone`).
  - `OplmPreTrainedModel._init_weights` honors `float(getattr(module, "_init_bias", 0.0))` on `nn.Linear` bias init (in both `_init_zero` and normal branches) so `post_init()` preserves `EvoCTMCHead` prior biases.
  - `OplmEvoOutput(OplmMaskedLMOutput)` carrying `evo_rates: EvoRateOutputs | None = None` (coexists cleanly with `qk_states`).
  - `OplmForMaskedLM.forward(..., evo_time: Tensor | None = None, sub_budget: Tensor | None = None, has_sub_budget: Tensor | None = None, indel_budget: Tensor | None = None, has_indel_budget: Tensor | None = None, locked_mask: Tensor | None = None, return_evo_rates: bool = False)` — bit-exact `MaskedLMOutput` (or `OplmMaskedLMOutput` if `return_qk_layers`) when `evo_time is None and not return_evo_rates`; returns `OplmEvoOutput` with `evo_rates` when `evo_time is not None or return_evo_rates`.
  - `load_initial_model(source, target)` in `initialization.py` permits `evo_enabled: False -> True`, zero-inits FiLM/lock, calls `evo_head.warm_start_from_mlm_head(model.lm_head)` and `evo_head.reset_rate_biases()`, and rejects `True -> False`.
  - `mup.py`: adds `evo_head.{ins_decoder,sub_rate_proj,del_rate_proj,ins_rate_proj}.weight` to `_READOUT_WEIGHT_SUFFIXES`.
  - `partition_optimizer_params(model, cfg, *, evo_head_lr_mult: float = 1.0)` and `build_optimizers(model, cfg, *, evo_head_lr_mult: float = 1.0)` route all `evo_head.*` weights to AdamW (never Muon, matching `lm_head.*`), multiply `lr_mult` by `evo_head_lr_mult` for all `evo_*` params (across both Muon and AdamW groups), and preserve `_init_bias` targets for `weight_decay_to_init`.

- [ ] **Step 1: Write failing tests in `tests/model/test_evo_model.py`**

```python
def test_dual_mode_bit_exact_when_evo_time_none_and_zero_shock_on_init_from(tmp_path: Path) -> None:
    base_cfg = OplmConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=33, norm_strategy="pre")
    base = OplmForMaskedLM(base_cfg).eval()
    base.save_pretrained(tmp_path / "base")

    evo_cfg = OplmConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=33, norm_strategy="pre", evo_enabled=True)
    evo = load_initial_model(tmp_path / "base", evo_cfg).eval()

    ids = torch.tensor([[0, 4, 5, 6, 7, 8, 2]])
    mask = torch.ones_like(ids)
    with torch.no_grad():
        base_logits = base(input_ids=ids, attention_mask=mask).logits
        evo_none_logits = evo(input_ids=ids, attention_mask=mask).logits
        evo_t_out = evo(input_ids=ids, attention_mask=mask, evo_time=torch.full((1, 7), 0.5), locked_mask=torch.tensor([[0, 1, 0, 0, 0, 0, 0]]))
    assert torch.equal(base_logits, evo_none_logits)
    assert torch.allclose(base_logits, evo_t_out.logits, atol=1e-6)
    assert evo_t_out.evo_rates is not None

def test_packed_varlen_evo_matches_unpacked_per_segment() -> None:
    cfg = OplmConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=33, norm_strategy="pre", evo_enabled=True, packed_attention="sdpa")
    model = OplmForMaskedLM(cfg).eval()
    # Perturb FiLM weights to non-zero so conditioning differences actually show up!
    with torch.no_grad():
        for layer in model.oplm.backbone.layers:
            layer.evo_film.proj.weight.normal_(0.0, 0.05)
        model.oplm.backbone.evo_lock_embed.normal_(0.0, 0.1)
    # 3 segments with distinct (t_rem, sub_budget, indel_budget, locked_mask)
    seqs = [torch.tensor([0, 4, 5, 6, 2]), torch.tensor([0, 7, 8, 9, 10, 2]), torch.tensor([0, 11, 12, 2])]
    times = [0.05, 0.45, 1.80]
    locks = [torch.tensor([0, 1, 0, 0, 0]), torch.tensor([0, 0, 1, 1, 0, 0]), torch.tensor([0, 0, 0, 0])]
    # Run unpacked vs single packed row with segment_ids [1..1, 2..2, 3..3]
    ...
    assert torch.allclose(packed_sub_rate, unpacked_sub_rate, atol=1e-5)
    assert torch.allclose(packed_ins_rate, unpacked_ins_rate, atol=1e-5)

def test_evo_save_pretrained_roundtrip_and_optimizer_routing(tmp_path: Path) -> None:
    cfg = OplmConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=33, evo_enabled=True, mup_enable=True)
    model = OplmForMaskedLM(cfg)
    model.save_pretrained(tmp_path / "evo_hf")
    reloaded = OplmForMaskedLM.from_pretrained(tmp_path / "evo_hf", local_files_only=True)
    assert reloaded.config.evo_enabled is True
    # Check optimizer routing: all evo_head.* weights on AdamW (never Muon), rate biases decay toward _init_bias, evo_head_lr_mult applied
    train_cfg = TrainConfig(optimizer="muon", muon_adjust_lr_fn="original", weight_decay_to_init=0.1)
    groups = partition_optimizer_params(model, train_cfg, evo_head_lr_mult=2.0)
    muon_ids = {id(p) for g in groups.muon_groups for p in g.params}
    for p in model.evo_head.parameters():
        assert id(p) not in muon_ids
    opts = build_optimizers(model, train_cfg, evo_head_lr_mult=2.0)
    assert len(opts) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/model/test_evo_model.py -v`
Expected: FAIL (`TypeError` / unexpected keyword `evo_time` or missing `evo_head`)

- [ ] **Step 3: Implement wiring across `transformer.py`, `modeling_oplm.py`, `initialization.py`, `mup.py`, and `optim.py`**

Wire `evo_cond` through `OplmBlock` (including `gradient_checkpointing` full & selective paths), `OplmStack`, and `OplmModel`, import `evo_modules` directly in `modeling_oplm.py` (`_REMOTE_CODE_DEPS`), respect `_init_bias` inside `_init_weights`, add `evo_head` + `OplmEvoOutput(OplmMaskedLMOutput)` on `OplmForMaskedLM`, allow `evo_enabled: False -> True` in `initialization.py` (ignoring `evo_t_min`/`evo_t_max`/`evo_prior_*`/`evo_max_rate` when `evo_enabled=False` and rejecting `True -> False`), add `evo_head` readout suffixes in `mup.py`, and add `evo_head_lr_mult: float = 1.0` + `evo_head.` exclusion from Muon in `optim.py`.

- [ ] **Step 4: Run tests, lint, and type check**

Run: `.venv/bin/python -m pytest tests/model/test_evo_modules.py tests/model/test_evo_model.py tests/training/test_initialization.py tests/training/test_optim.py -v && .venv/bin/ruff check src/ tests/model/test_evo_model.py && env -u CONDA_PREFIX .venv/bin/ty check --python .venv src/`
Expected: PASS, 0 lint/type issues.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/model/transformer.py src/oplm/model/modeling_oplm.py src/oplm/training/initialization.py src/oplm/training/mup.py src/oplm/training/optim.py tests/model/test_evo_model.py
git commit -m "feat(evo): wire dual-mode FiLM, CTMC head, init_from warm-start, and optimizer routing"
```

---

### Task 3: CIGAR Bridge Sampler, Time-Scaled CTMC Bregman Loss & Packed Layer 2 Dataloader

**Files:**
- Create: `src/oplm/evo/__init__.py`
- Create: `src/oplm/evo/bridge.py`
- Create: `src/oplm/evo/loss.py`
- Create: `src/oplm/evo/data.py`
- Test: `tests/evo/test_bridge_and_loss.py`

**Interfaces:**
- Consumes: Task 1–2 (`EvoRateOutputs`, `OplmTokenizerFast`), Project 1 Layer 2 `PAIR_SCHEMA` Parquet files (`seq_a`, `seq_b`, `cigar`, `distance_t`, `source`, etc.), `InterleavedDataset` (`src/oplm/data/sequence/dataset.py`).
- Produces:
  - `src/oplm/evo/bridge.py`:
    - `flip_cigar(cigar: str) -> str`
    - `BridgeSample` dataclass (`seq_u: str`, `t_rem: float`, `distance_t: float`, `sub_budget: float`, `has_sub_budget: bool`, `indel_budget: float`, `has_indel_budget: bool`, `locked_mask: list[int]`, `slot_locked: list[int]`, `sub_edits: list[tuple[int, int]]`, `del_indices: list[int]`, `ins_edits: list[tuple[int, int, int]]`) — positions are 1-based residue indices (matching `<bos>` at 0, residues `1..L_u`, `<eos>` at `L_u + 1`), insertion slots `0..L_u`, AA indices `0..19` in canonical `AA_ORDER`.
    - `sample_evo_bridge(seq_a: str, seq_b: str, cigar: str, distance_t: float, *, rng: np.random.Generator, max_seq_len: int = 2046, t_min: float = 0.005, eps_u: float = 0.02, p_flip: float = 0.5, p_drop_budget: float = 0.50, p_indel_only_budget: float = 0.15, p_lock: float = 0.50) -> BridgeSample` (enforces `len(seq_u) <= max_seq_len` via resampling/guard; enforces locked-motif invariant `slot_locked[i] = locked[i] & locked[i + 1]` unlocking `i + 1` on any conflict).
  - `src/oplm/evo/loss.py`:
    - `EvoLossBreakdown` dataclass (`loss: Tensor`, `metrics: dict[str, float]` with `loss_sub`, `loss_del`, `loss_ins`, `loss_short`, `loss_medium`, `loss_deep`, `ins_del_ratio`, `rate_calibration_ratio`, `bregman_shifted`).
    - `compute_evo_bregman_loss(rates: EvoRateOutputs, batch: Mapping[str, Tensor]) -> EvoLossBreakdown` (exact time-scaled CTMC Bregman loss in `fp32`, strictly masking `<bos>` out of sub/del, `<eos>` and pads out of sub/del/ins, locked residues out of sub/del, and `slot_locked` out of ins).
  - `src/oplm/evo/data.py`:
    - `EvoPairDataset(IterableDataset)` supporting `set_epoch`, rank/worker striping, deterministic resume state (`state_dict`/`load_state_dict`), and mixing multiple Layer 2 bin/source dirs via `InterleavedDataset`.
    - `collate_evo_batch(samples: Sequence[BridgeSample], tokenizer: OplmTokenizerFast, *, max_len: int = 2048, pack: bool = True) -> dict[str, Any]` (greedy bin-packing into `(B, T)` with `input_ids`, `attention_mask`, `segment_ids`, `cu_seqlens`, `res_mask`, `slot_mask`, `locked_mask`, `slot_locked`, per-token `evo_time`, `sub_budget`, `has_sub_budget`, `indel_budget`, `has_indel_budget`, sparse edit target tensors, `valid_tokens`, `num_sequences`, `mode="evo"`).
    - `build_evo_dataloader(cfg: oplm.config.OplmConfig) -> DataLoader[dict[str, Any]]`.

- [ ] **Step 1: Write failing tests in `tests/evo/test_bridge_and_loss.py`**

```python
def test_bridge_locked_motif_invariant_and_length_overshoot_guard() -> None:
    rng = np.random.default_rng(0)
    # Pair with simultaneous 30 deletions and 30 insertions near max_seq_len=80
    seq_a = "A" * 30 + "C" * 50
    seq_b = "C" * 50 + "D" * 30
    cigar = "30D50=30I"
    for _ in range(100):
        s = sample_evo_bridge(seq_a, seq_b, cigar, 0.5, rng=rng, max_seq_len=80, p_lock=1.0)
        assert len(s.seq_u) <= 80
        # Locked residues never have remaining sub or del; locked interior slots never have remaining ins
        locked_res = {i for i, v in enumerate(s.locked_mask) if v}
        assert locked_res.isdisjoint({pos for pos, _ in s.sub_edits})
        assert locked_res.isdisjoint(set(s.del_indices))
        for slot, count, _ in s.ins_edits:
            assert s.slot_locked[slot] == 0 and count >= 1

def test_bregman_loss_recovers_constant_rates_and_stays_finite_at_t_min() -> None:
    # Synthetic constant-rate Poisson/CTMC dataset (true sub=0.4, del=0.08, ins=0.08)
    # Optimize scalar logits against compute_evo_bregman_loss -> recovered rates within 10%
    # Also verify exact finiteness and bounded grad norm at t_rem == 0.005 and on 0-edit samples
    ...
    assert abs(recovered_sub - 0.4) / 0.4 < 0.10
    assert abs(recovered_del - 0.08) / 0.08 < 0.10
    assert abs(recovered_ins - 0.08) / 0.08 < 0.10
    assert 0.90 <= breakdown.metrics["rate_calibration_ratio"] <= 1.10

def test_packed_collator_segment_boundaries_and_dataset_roundtrip(tmp_path: Path) -> None:
    # Write a real PAIR_SCHEMA shard, stream through EvoPairDataset + collate_evo_batch(pack=True)
    # Assert <eos> of seg 1 has res_mask==0 and slot_mask==0; <bos> of seg 2 has res_mask==0, slot_mask==1
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/evo/test_bridge_and_loss.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'oplm.evo'`)

- [ ] **Step 3: Implement `src/oplm/evo/{__init__,bridge,loss,data}.py`**

Implement clean-room CIGAR parsing, bridge sampling, exact time-scaled CTMC Bregman loss (with per-sequence `1 / L_u` normalization and `short`/`medium`/`deep` metric logging), and packed `EvoPairDataset` + `collate_evo_batch` mirroring `src/oplm/fold/data/dataset.py` and `src/oplm/data/sequence/collate.py`.

- [ ] **Step 4: Run tests, lint, and type check**

Run: `.venv/bin/python -m pytest tests/evo/test_bridge_and_loss.py -v && .venv/bin/ruff check src/oplm/evo/ tests/evo/ && env -u CONDA_PREFIX .venv/bin/ty check --python .venv src/`
Expected: PASS, 0 lint/type issues.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/evo/__init__.py src/oplm/evo/bridge.py src/oplm/evo/loss.py src/oplm/evo/data.py tests/evo/test_bridge_and_loss.py
git commit -m "feat(evo): add CIGAR bridge sampler, time-scaled Bregman loss, and packed pair dataloader"
```

---

### Task 4: `EvoRunConfig`, `EvoTask`, and `Trainer` Integration (Pure Evo, MLM Anchor, & Joint 1D+2D Distillation)

**Files:**
- Modify: `src/oplm/config.py`
- Create: `src/oplm/evo/training.py`
- Modify: `src/oplm/training/trainer.py`
- Test: `tests/evo/test_evo_task_trainer.py`

**Interfaces:**
- Consumes: Tasks 1–3 (`OplmForMaskedLM`, `load_initial_model`, `build_evo_dataloader`, `compute_evo_bregman_loss`), `DistillMLMTask` / `AuxContactManager` (`src/oplm/training/task.py`, `src/oplm/training/contact_distill.py`).
- Produces:
  - In `src/oplm/config.py`: `EvoRunConfig` dataclass (`anchor_mode: str = "none"` in `{"none", "mlm", "distill"}`, `anchor_fraction: float = 0.0`, `anchor_loss_weight: float = 1.0`, `evo_head_lr_mult: float = 2.0`, `distill_aux_init_from: str | None = None`, `p_flip: float = 0.5`, `p_drop_budget: float = 0.50`, `p_indel_only_budget: float = 0.15`, `p_lock: float = 0.50`, `t_min: float = 0.005`, `eps_u: float = 0.02`), root `oplm.config.OplmConfig.evo: EvoRunConfig | None = None`, `DataConfig.anchor_train: list[dict[str, Any]] | None = None`, and `validate_evo_compat(cfg: oplm.config.OplmConfig) -> None` (called in both `load_config` and `Trainer.__init__`; rejects `evo` + `fold`, requires `model.evo_enabled=True`, requires `data.anchor_train` when `anchor_fraction > 0`, requires `cfg.distill` when `anchor_mode == "distill"`).
  - In `src/oplm/evo/training.py`: `EvoTask(evo_cfg: EvoRunConfig, distill_cfg: DistillConfig | None = None)` implementing `TrainTask` plus `prepare_aux`, `sync_aux_schedule`, `step_aux`, `aux_state_dict`, `load_aux_state_dict`:
    - Keeps DDP `find_unused_parameters=False` safe at both `grad_accum == 1` (pairs one Evo forward + one `t=None` anchor forward inside the same `step()` call on scheduled anchor steps) and `grad_accum >= 2` (schedules anchor micro-batch inside an optimizer step that also runs Evo micro-batches).
    - Tracks `self._aux_ran_in_window: bool` so `step_aux()` is a clean no-op on Evo-only optimizer steps and only steps/advances `AuxContactManager` when distillation ran.
    - Supports optional `evo.distill_aux_init_from` to load `distill_aux.pt` weights (fresh optimizer) when testing `A3` contact-head transfer.
  - In `src/oplm/training/trainer.py`: dispatches `elif cfg.evo is not None:` ABOVE `elif cfg.distill is not None:` to `EvoTask(cfg.evo, distill_cfg=cfg.distill)` (so `B3` with both `evo:` and `distill:` picks `EvoTask`), passes `evo_head_lr_mult=cfg.evo.evo_head_lr_mult` to `build_optimizers`, and calls `validate_evo_compat(cfg)`.

- [ ] **Step 1: Write failing tests in `tests/evo/test_evo_task_trainer.py`**

```python
def test_evo_task_pure_and_mlm_anchor_grad_accum_1_and_2(tmp_path: Path) -> None:
    # Save tiny base checkpoint -> run 4 Trainer steps with train.init_from:
    # (1) anchor_mode="none"
    # (2) anchor_mode="mlm", anchor_fraction=0.5, grad_accum=1 -> verify EVERY evo_* param has non-None grad on anchor steps!
    # (3) anchor_mode="mlm", anchor_fraction=0.5, grad_accum=2 -> verify checkpoint save & resume cleanly!
    ...

def test_evo_task_distill_anchor_gates_aux_contact_manager(tmp_path: Path) -> None:
    # anchor_mode="distill", anchor_fraction=0.25, distill.contact_weight=0.25
    # Verify AuxContactManager.step() executes ONLY on windows with a distill batch (not on Evo-only windows)
    ...

def test_validate_evo_compat_rejects_misconfigurations() -> None:
    # evo + fold, evo without model.evo_enabled, anchor_fraction > 0 without anchor_train, anchor_mode="distill" without cfg.distill
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/evo/test_evo_task_trainer.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'oplm.evo.training'`)

- [ ] **Step 3: Implement `EvoRunConfig`, `EvoTask`, and `Trainer` dispatch**

Add `EvoRunConfig`, `DataConfig.anchor_train`, `OplmConfig.evo`, and `validate_evo_compat` in `src/oplm/config.py`. Implement `src/oplm/evo/training.py` with DDP-safe paired anchor stepping and gated `AuxContactManager` hooks. Wire `EvoTask` and `evo_head_lr_mult` into `src/oplm/training/trainer.py`.

- [ ] **Step 4: Run tests, lint, and type check**

Run: `.venv/bin/python -m pytest tests/evo/ tests/training/test_config.py -v && .venv/bin/ruff check src/ tests/evo/ && env -u CONDA_PREFIX .venv/bin/ty check --python .venv src/`
Expected: PASS, 0 lint/type issues.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/config.py src/oplm/evo/training.py src/oplm/training/trainer.py tests/evo/test_evo_task_trainer.py
git commit -m "feat(evo): add EvoRunConfig, EvoTask with DDP-safe anchoring, and Trainer wiring"
```

---

### Task 5: Continuous-Time Adaptive $\tau$-Leaping Sampler & Bidirectional CTMC Zero-Shot VEP

**Files:**
- Create: `src/oplm/evo/sampler.py`
- Create: `src/oplm/evo/vep.py`
- Test: `tests/evo/test_sampler_and_vep.py`

**Interfaces:**
- Consumes: Tasks 1–2 (`OplmForMaskedLM`, `EvoRateOutputs`, `OplmTokenizerFast`).
- Produces:
  - `src/oplm/evo/sampler.py`:
    - `EvolveConfig` dataclass (`target_t: float`, `dt_max: float = 0.05`, `max_total_steps: int = 512`, `sub_budget: float | None = None`, `indel_budget: float | None = None`, `lock_flanking_indels: bool = False`, `temperature: float = 1.0`, `max_len: int = 2046`, `min_len: int = 10`, `seed: int | None = None`).
    - `EvolveResult` dataclass (`sequence: str`, `n_sub: int`, `n_ins: int`, `n_del: int`, `n_steps: int`, `locked_positions: tuple[int, ...]`).
    - `evolve_sequence(model: OplmForMaskedLM, tokenizer: OplmTokenizerFast, sequence: str, cfg: EvolveConfig, *, locked_positions: Sequence[int] = (), device: torch.device | None = None) -> EvolveResult`
    - `evolve_batch(model: OplmForMaskedLM, tokenizer: OplmTokenizerFast, sequences: Sequence[str], cfg: EvolveConfig, *, locked_positions_list: Sequence[Sequence[int]] | None = None, device: torch.device | None = None) -> list[EvolveResult]`
    - Adaptive step size: $\Delta t = \min\bigl(\Delta t_{\max},\; t_{\text{rem}},\; \frac{0.25}{\max_i \lambda_{\text{ins}, i} + 10^{-6}}\bigr)$ with floor `target_t / max_total_steps`; dynamic index tracking of `locked_mask` across left-to-right edits; hard `indel_budget == 0` zeroing.
  - `src/oplm/evo/vep.py`:
    - `extract_variant_edits(wildtype: str, mutant: str) -> tuple[list[tuple[int, str, str]], list[tuple[int, str]], list[tuple[int, str]]]` (pure-Python NW/diff edit extractor producing exact `(pos_wt, wt_aa, mut_aa)` subs, `(pos_wt, deleted_seq)` deletions, and `(slot_wt, inserted_seq)` insertions, including slot `0` N-term and slot `L` C-term!).
    - `score_variants_ctmc(wildtype: str, mutants: Sequence[str], model: OplmForMaskedLM, tokenizer: OplmTokenizerFast, device: torch.device, *, t_vep: float = 0.05, batch_size: int = 32) -> np.ndarray` returning `(len(mutants),)` float64 bidirectional detailed-balance CTMC LLR $\log \lambda(\text{wt}\to\text{mut}; t_{\text{vep}}) - \log \lambda(\text{mut}\to\text{wt}; t_{\text{vep}})$.

- [ ] **Step 1: Write failing tests in `tests/evo/test_sampler_and_vep.py`**

```python
def test_evolve_sequence_preserves_locked_residues_across_indels_and_respects_indel_zero() -> None:
    # Stub/tiny evo model emitting strong del/ins/sub rates everywhere ->
    # 1) Verify 0.0% mutation/deletion at locked_positions even when insertions & deletions occur upstream/downstream!
    # 2) Verify indel_budget=0.0 produces n_ins == 0, n_del == 0, len(out) == len(wt)
    # 3) Verify adaptive sub-stepping allows >15-aa insertion at T=0.4 when lambda_ins is high
    ...

def test_score_variants_ctmc_antisymmetry_and_terminal_compound_indels() -> None:
    cfg = OplmConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=33, evo_enabled=True)
    model = OplmForMaskedLM(cfg).eval()
    tok = get_tokenizer()
    wt = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"
    variants = [
        wt[:10] + "W" + wt[11:],           # point sub
        wt[:15] + wt[18:],                 # 3-aa internal deletion
        "GG" + wt,                         # N-terminal insertion (slot 0)
        wt + "PPP",                        # C-terminal insertion (slot L)
        wt[:5] + "A" + wt[6:20] + "SS" + wt[22:],  # compound sub + ins + del
    ]
    fwd = score_variants_ctmc(wt, variants, model, tok, torch.device("cpu"), t_vep=0.05)
    assert np.all(np.isfinite(fwd))
    for v, s_fwd in zip(variants, fwd, strict=True):
        s_rev = score_variants_ctmc(v, [wt], model, tok, torch.device("cpu"), t_vep=0.05)[0]
        assert s_fwd == pytest.approx(-s_rev, abs=1e-4)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/evo/test_sampler_and_vep.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'oplm.evo.sampler'`)

- [ ] **Step 3: Implement `src/oplm/evo/sampler.py` and `src/oplm/evo/vep.py`**

Implement adaptive $\tau$-leaping with dynamic lock coordinate tracking, hard Mode 1a constraints, and exact bidirectional detailed-balance CTMC VEP (caching the single `wt` forward pass across all variants in an assay and batching `mut` forward passes cleanly!).

- [ ] **Step 4: Run tests, lint, and type check**

Run: `.venv/bin/python -m pytest tests/evo/test_sampler_and_vep.py -v && .venv/bin/ruff check src/oplm/evo/ tests/evo/ && env -u CONDA_PREFIX .venv/bin/ty check --python .venv src/`
Expected: PASS, 0 lint/type issues.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/evo/sampler.py src/oplm/evo/vep.py tests/evo/test_sampler_and_vep.py
git commit -m "feat(evo): add adaptive tau-leaping sampler and bidirectional CTMC VEP scorer"
```

---

### Task 6: Tier-1 In-Training Eval Tasks (`evo_bridge`, `proteingym_indels`, and CTMC `proteingym`)

**Files:**
- Modify: `src/oplm/data/variant/loader.py`
- Create: `src/oplm/eval/tasks/evo_bridge.py`
- Create: `src/oplm/eval/tasks/proteingym_indels.py`
- Modify: `src/oplm/eval/tasks/proteingym.py`
- Modify: `src/oplm/eval/tasks/variant_scoring.py`
- Modify: `src/oplm/eval/tasks/__init__.py`
- Test: `tests/eval/test_evo_eval_tasks.py`

**Interfaces:**
- Consumes: Tasks 2–5 (`compute_evo_bregman_loss`, `collate_evo_batch`, `sample_evo_bridge`, `evolve_batch`, `score_variants_ctmc`), `register_eval_task`, `spearman_corr`, `roc_auc_score`, `top_k_precision`, `gather_objects`.
- Produces:
  - In `src/oplm/data/variant/loader.py`: `IndelVariantAssay` (`name`, `wildtype`, `mutated_sequences`, `labels`, `bin_labels`) and `load_indel_variant_assays(path: Path, *, max_assays: int | None = None, clinical: bool = False) -> list[IndelVariantAssay]` (reads ProteinGym DMS indel CSVs with `mutated_sequence`, `DMS_score`, optional `DMS_score_bin`, plus optional reference wild-type FASTA/column or longest/consensus WT detection; and clinical indel CSVs with `DMS_bin_score` `PATHOGENIC`/`BENIGN`).
  - `EvoBridgeEvalTask` (`@register_eval_task("evo_bridge")`): evaluates held-out Layer 2 Parquet dirs on fixed deterministic seed, reporting `loss`, `loss_short`, `loss_medium`, `loss_deep`, `loss_sub`, `loss_del`, `loss_ins`, `ins_del_ratio`, `rate_calibration_ratio`, `mode1a_budget_mae`, `ck_consistency_jsd`, `ck_rate_error`.
  - `ProteinGymIndelEvalTask` (`@register_eval_task("proteingym_indels")`): scores ProteinGym 66 DMS indel assays (or clinical indels via `clinical: true` in `extra`) via `score_variants_ctmc`, reporting `spearman`, `auroc`, `top_k_precision`.
  - `ProteinGymEvalTask` (`scoring` extended with `"ctmc"` alongside `"masked_marginals"` and `"wt_marginals"`).

- [ ] **Step 1: Write failing tests in `tests/eval/test_evo_eval_tasks.py`**

```python
def test_evo_bridge_eval_task_reports_all_metrics_and_ck(tmp_path: Path) -> None:
    # Write tiny held-out Layer 2 short/medium/deep Parquet shards -> run EvoBridgeEvalTask.evaluate
    ...
    for key in ("loss", "loss_short", "loss_medium", "loss_deep", "loss_sub", "loss_del", "loss_ins",
                "ins_del_ratio", "rate_calibration_ratio", "mode1a_budget_mae", "ck_consistency_jsd", "ck_rate_error"):
        assert key in results and math.isfinite(results[key])

def test_proteingym_indels_eval_task_dms_and_clinical(tmp_path: Path) -> None:
    # Write synthetic DMS indel CSV (mutated_sequence, DMS_score, DMS_score_bin, wildtype) + clinical indel CSV
    # Verify ProteinGymIndelEvalTask registers under "proteingym_indels" and returns finite spearman/auroc/top_k_precision
    ...

def test_proteingym_ctmc_scoring_option(tmp_path: Path) -> None:
    # Verify existing ProteinGymEvalTask accepts extra={"scoring": "ctmc"} and scores substitutions cleanly
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/eval/test_evo_eval_tasks.py -v`
Expected: FAIL (`ModuleNotFoundError` / `ValueError: Unknown eval type 'evo_bridge'`)

- [ ] **Step 3: Implement indel loader and Tier-1 eval tasks**

Add `IndelVariantAssay` & `load_indel_variant_assays` to `src/oplm/data/variant/loader.py`, implement `evo_bridge.py` and `proteingym_indels.py`, add `"ctmc"` scoring option to `variant_scoring.py` / `proteingym.py`, and import both new task modules in `src/oplm/eval/tasks/__init__.py`.

- [ ] **Step 4: Run tests, lint, and type check**

Run: `.venv/bin/python -m pytest tests/eval/test_evo_eval_tasks.py tests/eval/test_proteingym.py -v && .venv/bin/ruff check src/ tests/eval/ && env -u CONDA_PREFIX .venv/bin/ty check --python .venv src/`
Expected: PASS, 0 lint/type issues.

- [ ] **Step 5: Commit**

```bash
git add src/oplm/data/variant/loader.py src/oplm/eval/tasks/evo_bridge.py src/oplm/eval/tasks/proteingym_indels.py src/oplm/eval/tasks/proteingym.py src/oplm/eval/tasks/variant_scoring.py src/oplm/eval/tasks/__init__.py tests/eval/test_evo_eval_tasks.py
git commit -m "feat(evo): add evo_bridge and proteingym_indels Tier-1 eval tasks"
```

---

### Task 7: Tier-2 Offline Benchmark Suite (`tools/evo_eval/`)

**Files:**
- Create: `tools/evo_eval/__init__.py`
- Create: `tools/evo_eval/trees.py`
- Create: `tools/evo_eval/engineering.py`
- Create: `tools/evo_eval/cluster_eval.py`
- Test: `tests/evo_eval/test_tier2_eval.py`

**Interfaces:**
- Consumes: Task 5 (`evolve_sequence`, `evolve_batch`, `EvolveConfig`), Zenodo `23315010` (`sim.tar.zst` trees/roots + `aux.tar.zst` `annotations/pfam_domains_seq1.json` + `figure_data.tar.zst`), `flyloft` toolshed containers (`esmfold2-fast@1.0.0`, `boltz-2@1.0.2`, `esm-if1@1.0.0`).
- Produces:
  - `tools/evo_eval/trees.py`: `TreeNode`, `parse_newick(text: str) -> TreeNode`, `simulate_tree_leaves(root_seq, tree, evolve_fn) -> dict[str, str]`, `compute_site_conservation_jsd(real_msa, sim_msa) -> float`, `compute_indel_length_histogram(root_seq, leaves) -> dict[str, int]`, `evaluate_peint_trees(...) -> dict[str, Any]` (with explicit `novel_pfam_ood` 80-family slice breakdown and `long_proteins` `L > 1022` breakdown).
  - `tools/evo_eval/engineering.py`: `EngineeringTarget` (`target_id`, `sequence`, `locked_positions`, `category`), `run_engineering_pareto(model, tokenizer, targets, *, divergences=(0.05, 0.10, 0.20, 0.35, 0.50), samples_per_target=16, ...) -> dict[str, Any]` (sweeps Mode 1b, Mode 1a `indel_budget=0`, and Mode 1a `locked_mask`, measuring lock violation rate, budget MAE, mean pairwise diversity, and writing FASTA inputs for folding/ESM-IF1 scoring + Pareto summary JSON).
  - `tools/evo_eval/cluster_eval.py`: `build_tier2_eval_cmds(checkpoint_path: Path, out_dir: Path, *, cluster: str = "coreweave-barcelona") -> dict[str, list[str]]` (dry-run `flyloft job submit` command builders for tree simulation, engineering Pareto generation, `esmfold2-fast@1.0.0` / `boltz-2@1.0.2` foldability, `esm-if1@1.0.0` self-consistency, and summary aggregation against Zenodo `figure_data` baselines).

- [ ] **Step 1: Write failing tests in `tests/evo_eval/test_tier2_eval.py`**

```python
def test_newick_tree_simulation_and_conservation_jsd() -> None:
    tree = parse_newick("((A:0.1,B:0.2):0.3,C:0.4);")
    leaves = simulate_tree_leaves("ACDEFGHIKLMNPQRSTVWY" * 3, tree, lambda seq, t: seq)
    assert set(leaves.keys()) == {"A", "B", "C"}
    assert compute_site_conservation_jsd(["ACDE", "ACDE"], ["ACDE", "ACDE"]) == pytest.approx(0.0, abs=1e-6)

def test_engineering_pareto_zero_lock_violations_and_sub_only() -> None:
    # Run tiny evo model over 2 synthetic targets across Mode 1b, Mode 1a sub-only, Mode 1a locked_mask
    ...
    assert report["modes"]["mode1a_locked"]["lock_violation_rate"] == 0.0
    assert report["modes"]["mode1a_sub_only"]["total_indels"] == 0

def test_build_tier2_eval_cmds_uses_flyloft_and_toolshed_images() -> None:
    cmds = build_tier2_eval_cmds(Path("/mnt/data/ckpt"), Path("/mnt/data/eval_out"))
    assert "esmfold2-fast@1.0.0" in cmds["fold_esmfold"]
    assert "esm-if1@1.0.0" in cmds["score_esmif"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/evo_eval/test_tier2_eval.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'tools.evo_eval'`)

- [ ] **Step 3: Implement `tools/evo_eval/{__init__,trees,engineering,cluster_eval}.py`**

Implement clean-room Newick parser, tree simulation driver, conservation JSD & indel-length metrics, engineering Pareto benchmark, and shell-quoted `flyloft job submit` command builders (passing `bash -n` syntax checks).

- [ ] **Step 4: Run tests, lint, and type check**

Run: `.venv/bin/python -m pytest tests/evo_eval/ -v && .venv/bin/ruff check tools/evo_eval/ tests/evo_eval/ && env -u CONDA_PREFIX .venv/bin/ty check --python .venv tools/evo_eval/ tests/evo_eval/`
Expected: PASS, 0 lint/type issues.

- [ ] **Step 5: Commit**

```bash
git add tools/evo_eval/ tests/evo_eval/test_tier2_eval.py
git commit -m "feat(evo-eval): add Tier-2 PEINT tree, novel-Pfam OOD, engineering Pareto, and flyloft runners"
```

---

### Task 8: Stage 1–2 170M `alava` Configs & Documentation (`docs/evo.md`, `docs/README.md`, `docs/config.md`)

**Files:**
- Create: `configs/evo/170m_stage1_base.yaml`
- Create: `configs/evo/170m_b1_pure_evo.yaml`
- Create: `configs/evo/170m_b2_mlm_anchor.yaml`
- Create: `configs/evo/170m_b3_distill_anchor.yaml`
- Create: `configs/evo/170m_c2_wsd_power.yaml`
- Create: `configs/evo/170m_c3_batch_ramp.yaml`
- Create: `configs/evo/170m_gate2_mix.yaml`
- Create: `docs/evo.md`
- Modify: `docs/README.md`
- Modify: `docs/config.md`
- Test: `tests/evo/test_evo_configs.py`

**Interfaces:**
- Consumes: Tasks 1–6 (`load_config`, `validate_evo_compat`, `validate_token_batching`, `EvoRunConfig`, `OplmConfig.evo_*`), `tests/test_docs.py` invariants.
- Produces: Ready-to-run `alava` 170M YAML configs (`norm_strategy: pre`, `max_position_embeddings: 2049`, `lr: 0.002`, `evo_head_lr_mult: 2.0`, `ema_decay: 0.999`, `30B–50B` tokens, `/mnt/data/briney/oplm-data/uniref-distillation/` on `B3`) and production `docs/evo.md` (following `AGENTS.md` rule 4: Recipe, Commands, What to check, How to change it, Why and what was ruled out).

- [ ] **Step 1: Write failing test in `tests/evo/test_evo_configs.py`**

```python
@pytest.mark.parametrize("cfg_path", sorted(Path("configs/evo").glob("*.yaml")))
def test_evo_configs_load_and_validate(cfg_path: Path) -> None:
    cfg = load_config(["--config", str(cfg_path)])
    assert cfg.model.evo_enabled is True
    assert cfg.model.norm_strategy == "pre"
    assert cfg.model.max_position_embeddings == 2049
    assert cfg.evo is not None
    validate_evo_compat(cfg)
    validate_token_batching(cfg)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/evo/test_evo_configs.py -v`
Expected: FAIL (0 configs matched / empty parametrize)

- [ ] **Step 3: Author `configs/evo/*.yaml`, `docs/evo.md`, and update `docs/README.md` & `docs/config.md`**

Create the 7 modular `alava` 170M YAML configs covering Stage 1 (`A1–A3` via `train.init_from` override on `170m_b2_mlm_anchor.yaml`, `B1–B3`, `C1–C3`) and Stage 2 Gate 2 (`170m_gate2_mix.yaml`). Author `docs/evo.md` pointing to the configs instead of duplicating numbers (`AGENTS.md` Rule 3), and add the `evo:` field table to `docs/config.md` and map link in `docs/README.md`.

- [ ] **Step 4: Run full verification suite**

Run: `.venv/bin/python -m pytest tests/model/test_evo_modules.py tests/model/test_evo_model.py tests/evo/ tests/eval/test_evo_eval_tasks.py tests/evo_eval/ tests/test_docs.py -v && .venv/bin/ruff check src/ tools/evo_eval/ tests/evo/ tests/evo_eval/ tests/model/test_evo_modules.py tests/model/test_evo_model.py tests/eval/test_evo_eval_tasks.py && .venv/bin/ruff format --check src/ tools/evo_eval/ && env -u CONDA_PREFIX .venv/bin/ty check --python .venv src/ tools/evo_eval/`
Expected: All PASS, 0 lint/type/docs failures.

- [ ] **Step 5: Commit**

```bash
git add configs/evo/ docs/evo.md docs/README.md docs/config.md tests/evo/test_evo_configs.py
git commit -m "feat(evo): add alava 170M Stage 1/2 annealing configs and docs/evo.md"
```
