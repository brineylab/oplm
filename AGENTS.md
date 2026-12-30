# Agent Instructions for oplm

Open protein language model.

This file is the single source of truth for agent and contributor instructions
in this repository. Make all future updates here, not in `CLAUDE.md` (which
simply points back to this file).

## Build & Test Commands

```bash
pip install -e ".[dev,train]"                  # install (editable, with dev + train test deps)
.venv/bin/python -m pytest -m "not slow" -q    # fast suite
ruff check src/                                # lint
ruff format src/                               # format
ty check src/                                  # type check (Astral's ty; [tool.ty] in pyproject.toml)
```

Run tests through `python -m pytest`, not bare `pytest`. The full suite, coverage and the E2E and
cluster drills are in [docs/testing.md](docs/testing.md).

> **Type checking uses `ty`, not mypy.** `ty` is pre-1.0/beta but handles this
> HuggingFace/torch-heavy codebase far better than mypy (which drowned in
> untyped-`transformers` stub noise). Framework-boundary diagnostics are
> suppressed inline with documented `# ty: ignore[<rule>]` comments. `ty check
> src/` must be clean.

## Architecture

- **src layout**: all package code lives under `src/oplm/`.
- **Build system**: hatchling (`pyproject.toml` only, no `setup.py`).
- **Testing**: pytest with tests in `tests/`.

## Project Structure

```
src/oplm/                      # main package (src layout)
├── cli.py, config.py, inference.py, train.py  # entrypoints, run config dataclasses, inference loader
├── configs/                   # packaged YAML defaults (model/, model/presets/, train/, data/, fold/)
├── model/                     # transformer model package (see docs/architecture.md)
│   ├── outputs.py             # LogitsConfig / LogitsOutput dataclasses (ESM-C-style API)
│   ├── norm.py                # LayerNorm / RMSNorm (fp32 internals) + make_norm factory
│   ├── masking.py             # pad-mask helpers, conv-input zeroing
│   ├── rope.py                # RoPE / partial RoPE applied to Q and K
│   ├── embedding.py           # token embedding + mean / CLS pooling
│   ├── ffn.py                 # SwiGLU / GEGLU / squared-ReLU feed-forward + make_ffn factory
│   ├── conv.py, canon_kernel.py  # Canon depthwise 1D convs + CUDA Triton canon_conv / canon_conv_qkv
│   ├── attention.py           # attention (SDPA, Flex, varlen, manual softmax); hosts Canon-B convs
│   ├── looping.py, loop_modules.py  # shared-layer execution schedules & Step-2 loop extensions
│   ├── evo_modules.py         # EvoConditioner, EvoBlockModulator FiLM, EvoCTMCHead (OPLM.evo)
│   ├── transformer.py         # OplmBlock + OplmStack
│   ├── configuration_oplm.py  # OplmConfig (PretrainedConfig)
│   ├── tokenization_oplm.py   # OplmTokenizerFast (33-token ESM-C-compatible)
│   └── modeling_oplm.py       # all public Oplm* model classes
├── data/                      # sequence/structure/variant/downstream loaders, TokenBatcher, `oplm data` (docs/data.md)
├── training/                  # Trainer, distributed Muon/AdamW, μP, DCP/HSDP, EMA, distillation, GC/straggler (docs/training.md)
├── eval/                      # eval registry, scheduling, metrics & tasks (`oplm eval`; docs/evaluation.md)
├── evo/                       # OPLM.evo CTMC bridge, loss, EvoTask, sampler, VEP (docs/evo.md)
├── fold/                      # all-atom OPLMFold: TriMul/TriAttn/MoE/constraints, STRUCTURE_SCHEMA v2, FoldTask, `fold_monomer`/`fold_complex`, `oplm fold` (docs/fold.md)
├── slurm/                     # Slurm job generation/submission + recovery drills (`slurm/recovery/`; docs/slurm.md)
└── sweep/                     # μP learning-rate sweep phases & coord-check (`oplm sweep`; docs/mup-lr.md)
configs/                       # checked-in run recipes (scaling.yaml, recovery_400M.yaml, fold/, evo/)
tools/                         # cluster data-prep & Tier-2 eval tooling (`tools/evo_data/`, `tools/evo_eval/`, `tools/fold_data/`)
docs/                          # concise live docs + paper methods records (`docs/methods/`)
tests/                         # pytest tests, mirrors src/ and tools/
```

There is no unpackaged top-level `scripts/` directory anymore. Its former `mup_sweep.py`,
`mup_run.py`, and `mup_coord_check.py` modules now live in `src/oplm/sweep/` as `phases.py`,
`run.py`, and `coord_check.py`, reached through the installed `oplm sweep <phase>` /
`oplm sweep coord-check` commands instead of an unpackaged module invocation.

## Code Style

- Python 3.11+, modern typing syntax (`X | Y`, `Self`, etc.).
- `from __future__ import annotations` in every file.
- Type hints on all function signatures.
- Google-style docstrings on public APIs.
- Ruff for linting and formatting (configured in `pyproject.toml`).
- Line length: 100 characters.
- No wildcard imports, no bare `except:`.

## Testing

- Mirror source layout: `src/oplm/foo.py` -> `tests/test_foo.py`.
- Use `pytest.fixture` for setup, `@pytest.mark.parametrize` for input variation.
- Mark slow tests with `@pytest.mark.slow`.
- Prefer real data over synthetic data in tests.
- End-to-end training-run tests (the slow, multi-step `Trainer` suite) and the cluster
  recovery drills are described in [docs/testing.md](docs/testing.md).

## Releases and versions

Git tags are the version source: `hatch-vcs` builds a clean checkout tagged `vX.Y.Z` as package
version `X.Y.Z`. To release, publish a GitHub release with a new `vX.Y.Z` tag on the desired
commit; the publishing workflow builds it and uploads it to PyPI. There is no version constant to
update in `pyproject.toml` or Python source, and docs never hardcode a version.

`oplm.__version__` reads the installed distribution metadata. Untagged commits get a development
version; after changing commits or tags, reinstall an editable checkout to refresh it. Build from a
Git checkout with tags available, or from a published sdist. GitHub's auto-generated source
archives are not sdists.

## Documentation

[docs/README.md](docs/README.md) is the map of the docs, grouped by what the reader wants to do.
The README is for people using the models; the docs under `docs/` hold the detail.

1. **One fact, one home.** Other docs link to that home and don't restate it.
2. **Docs describe `main` today.** Superseded material is deleted, not archived.
3. **Docs point to configs instead of copying numbers.** Name the YAML file and field; state the
   formula for derived numbers.
4. **Method docs use one section order:** Recipe, Commands, What to check, How to change it, Why
   and what was ruled out.

- Update the home doc in the same PR as the behavior change.
- Superseded material is deleted and, where evidence is needed, cited at a pinned commit
  (`https://github.com/brineylab/oplm/blob/<sha>/<path>`). There is no archive folder.
- Cite other docs by heading name ("training.md, *Checkpointing and resume*"), never by section
  number. Mark missing content with `> **Pending:** <what is missing> (waiting on #<issue>).`
- `docs/methods/` holds the justification and results for every production choice, for the
  paper's methods section. When a run decides something, or a PR changes a production value, add
  or update the evidence record and the topic-page row in the same PR. Its rules and record
  template are in [docs/methods/README.md](docs/methods/README.md), not rule 4 above.
- `tests/test_docs.py` guards links, retired doc names, documented `oplm` commands, config fields
  and Pending markers.

## What Not To Do

- Don't add `# type: ignore` without a specific error code.
- Don't use `os.path` — use `pathlib.Path`.
- Don't put logic in `__init__.py`.
- Don't commit notebooks with output cells.

<!-- codebox:board:start -->
## Board

Deferred work for this repo lives on its GitHub Projects board (Triage, Planned, In Progress, Done). Use the `board` command (`board --help`) to keep it current:

1. **Work starts on a card:** move it to In Progress immediately: `board move N in-progress`.
2. **A PR is opened:** items it completes get `Closes #N` in the PR body (GitHub moves them to Done on merge). Items it only partly advances get `Refs #N`, are moved to In Progress, and get a short comment on what changed and what's left: `board move N in-progress --comment - <<'EOF'` (text, then `EOF`).
3. **Non-PR work** (cluster runs, investigations, dataset publishes): when a card's "Done when:" is met, close it with a comment linking the evidence (W&B run, HF tag, commit): `board move N done --comment - <<'EOF'` (text, then `EOF`).

Make these moves without asking, and report them in one line, e.g. `Board: #12 → Done (PR #49), #15 → In Progress`.

New ideas go in Triage (the `codebox-defer` skill does this). Check `board search TERMS` first; on an open match, `board comment N --body - <<'EOF'` instead of filing a duplicate. A card must stand on its own weeks later:

```
board add --title 'Short, specific title' --body - <<'EOF'
**Why:** what prompted it and what problem it solves.
**Context:** relevant files, commits, PRs, runs (W&B/HF links), constraints already known.
**Done when:** one concrete, checkable line.
EOF
```

`--body -` and `--comment -` read the text from stdin; otherwise the text is the flag's value.

Quote titles with single quotes and send bodies/comments through a quoted heredoc so backticks and $ aren't expanded.
<!-- codebox:board:end -->
