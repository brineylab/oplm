"""``oplm fold`` CLI subcommands: predict, eval, and compare.

Kept lightweight at import time (no torch import at module level) so ``oplm --help`` stays fast.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.console import Console

if TYPE_CHECKING:
    import torch

    from oplm.fold.modeling_fold import OplmForFolding

app = typer.Typer(
    name="fold",
    help="Structure prediction and evaluation.",
    no_args_is_help=True,
)
console = Console()

_WEIGHT_DIRS = {"ema": "hf_ema", "raw": "hf"}


def _load_folder(model: Path, lm: str | None, device: str) -> tuple[OplmForFolding, torch.device]:
    """Load a fold head onto ``device`` ("auto" picks CUDA when present) with its frozen LM."""
    import torch

    from oplm.fold.modeling_fold import OplmForFolding
    from oplm.fold.predict import prefer_expandable_segments

    prefer_expandable_segments()  # before the first CUDA allocation

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    folder = OplmForFolding.from_pretrained(model, lm_name_or_path=lm).to(dev).eval()
    if not folder.config.use_lm:
        return folder, dev
    if folder.lm is None:
        raise typer.BadParameter(
            "no language model: pass --lm or save the checkpoint with lm_name_or_path"
        )
    folder.lm.to(dev)
    if dev.type == "cuda":
        folder.lm.to(torch.bfloat16)  # the frozen LM runs in bf16 on CUDA
    return folder, dev


def _resolve_model_dir(model: Path, weights: str) -> Path:
    """An HF directory as given, or a checkpoint directory's ``hf_ema/`` / ``hf/``."""
    if (model / "config.json").is_file():
        return model
    if weights not in _WEIGHT_DIRS:
        raise typer.BadParameter(f"--weights must be ema or raw, got {weights!r}")
    path = model / _WEIGHT_DIRS[weights]
    if not (path / "config.json").is_file():
        raise typer.BadParameter(f"{model} has no {_WEIGHT_DIRS[weights]}/ model directory")
    return path


def _parse_data_spec(spec: str) -> tuple[str, Path]:
    """Parse ``[name=]path`` into ``(target_set_name, Path)``."""
    if "=" in spec:
        name, raw = spec.split("=", 1)
        if not name or not raw:
            raise typer.BadParameter(f"expected [name=]path, got {spec!r}")
        return name, Path(raw)
    path = Path(spec)
    return path.stem, path


@app.command("predict")
def predict(
    model: Annotated[Path, typer.Option("--model", help="Fold checkpoint directory")],
    out: Annotated[Path, typer.Option("--out", help="Output .cif path")],
    chains: Annotated[
        list[str] | None,
        typer.Argument(help="Chains as SEQ, ID:SEQ or ID:SEQ*N (homo-oligomer copies)"),
    ] = None,
    input_path: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="JSON/YAML all-atom complex recipe."),
    ] = None,
    ccd: Annotated[
        Path | None,
        typer.Option(
            "--ccd",
            help="Local PDB CCD .cif/.cif.gz file or directory for non-standard components.",
        ),
    ] = None,
    lm: Annotated[
        str | None,
        typer.Option("--lm", help="Frozen LM path or Hub id (overrides the checkpoint's)"),
    ] = None,
    samples: Annotated[
        int,
        typer.Option(
            help=(
                "Diffusion samples; ranked by 0.8*ipTM + 0.2*pTM - 100*has_clash "
                "(complex) or pTM - 100*has_clash (monomer)"
            )
        ),
    ] = 1,
    loops: Annotated[
        int | None, typer.Option(help="Recurrence iterations (default: config)")
    ] = None,
    steps: Annotated[
        int | None, typer.Option(help="Sampler steps before the sigma cap (default: config)")
    ] = None,
    seed: Annotated[
        int | None, typer.Option(help="Seed for the initial pair state and the sampler")
    ] = None,
    device: Annotated[str, typer.Option(help="cuda, cpu or auto")] = "auto",
) -> None:
    """Predict a protein or all-atom complex structure and write it as mmCIF."""
    from oplm.fold.predict import fold, fold_complex, parse_chain_arg, write_mmcif

    has_chains = bool(chains)
    if has_chains == (input_path is not None):
        raise typer.BadParameter("provide either positional chain arguments or --input, not both")

    folder, _ = _load_folder(model, lm, device)
    if input_path is not None:
        result = fold_complex(
            folder,
            input_path,
            num_samples=samples,
            num_loops=loops,
            num_steps=steps,
            seed=seed,
            ccd_path=ccd,
        )
    else:
        assert chains is not None
        specs = [parse_chain_arg(text, chr(ord("A") + i)) for i, text in enumerate(chains)]
        result = fold(
            folder, specs, num_samples=samples, num_loops=loops, num_steps=steps, seed=seed
        )
    write_mmcif(result, out)
    console.print(
        f"wrote {out}  pTM {result.ptm:.3f}  ipTM {result.iptm:.3f}  "
        f"mean pLDDT {float(result.plddt.mean()) * 100:.1f}  sample {result.best_sample}/{samples}"
    )


@app.command("eval")
def eval_(
    model: Annotated[
        Path, typer.Option("--model", help="A checkpoint directory (see --weights) or HF dir")
    ],
    data: Annotated[
        list[str],
        typer.Option(
            "--data",
            help="Self-contained Parquet file or shard dir as PATH or NAME=PATH (repeatable)",
        ),
    ],
    out: Annotated[Path, typer.Option("--out", help="Output directory")],
    weights: Annotated[str, typer.Option(help="ema or raw, for a checkpoint directory")] = "ema",
    lm: Annotated[
        str | None,
        typer.Option("--lm", help="Frozen LM path or Hub id (overrides the checkpoint's)"),
    ] = None,
    loops: Annotated[
        int | None, typer.Option(help="Recurrence iterations (default: config)")
    ] = None,
    steps: Annotated[int | None, typer.Option(help="Sampler steps (default: config)")] = None,
    samples: Annotated[
        int,
        typer.Option(
            help=(
                "Samples per target (the top-ranked sample by clash-penalized score is scored; "
                "complex mode also records oracle metrics)."
            )
        ),
    ] = 1,
    seed: Annotated[int, typer.Option(help="Seed for every target")] = 0,
    max_length: Annotated[
        int | None, typer.Option(help="Skip longer chains (default: lm_max_chain_length)")
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", help="Skip complexes with more tokens (complex mode)"),
    ] = None,
    mode: Annotated[str, typer.Option("--mode", help="monomer or complex")] = "monomer",
    limit: Annotated[int | None, typer.Option(help="Score only the first N per set")] = None,
    device: Annotated[str, typer.Option(help="cuda, cpu or auto")] = "auto",
) -> None:
    """Score a checkpoint on held-out Parquet target sets: per-target CSV plus a JSON summary."""
    import datetime
    import math

    import torch
    from rich.table import Table

    import oplm

    if mode not in ("monomer", "complex"):
        raise typer.BadParameter(f"--mode must be monomer or complex, got {mode!r}")

    hf_dir = _resolve_model_dir(model, weights)
    folder, dev = _load_folder(hf_dir, lm, device)
    started = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    clock = time.perf_counter()

    specs = [_parse_data_spec(s) for s in data]
    seen_names: set[str] = set()
    for name, _ in specs:
        if name in seen_names:
            raise typer.BadParameter(
                f"duplicate target set name {name!r}; disambiguate with NAME=PATH"
            )
        seen_names.add(name)

    if mode == "complex":
        from oplm.fold.eval.complex_eval import (
            ComplexEvalSettings,
            load_complex_targets,
            score_complex_target,
            summarize_complex_scores,
            write_complex_scores,
        )

        c_settings = ComplexEvalSettings(
            num_samples=samples, num_loops=loops, num_steps=steps, seed=seed
        )
        c_loaded = []  # every set is validated before any folding starts
        for name, path in specs:
            try:
                c_loaded.append(
                    (
                        name,
                        path,
                        *load_complex_targets(
                            path, target_set=name, max_tokens=max_tokens, limit=limit
                        ),
                    )
                )
            except (FileNotFoundError, ValueError) as exc:
                raise typer.BadParameter(str(exc)) from exc

        c_rows = []
        c_sets: dict[str, Any] = {}
        for name, path, targets, coverage in c_loaded:
            scores = []
            for i, target in enumerate(targets, 1):
                scores.append(score_complex_target(folder, target, c_settings))
                console.print(
                    f"\\[{name} {i}/{len(targets)}] {target.key} {scores[-1].status} "
                    f"BiSy {scores[-1].bisy_rmsd:.3f} lDDT-PLI {scores[-1].lddt_pli:.3f} "
                    f"clash {scores[-1].has_clash:.0f}"
                )
            c_rows.extend(scores)
            c_sets[name] = {
                "path": str(path),
                "coverage": {
                    "listed": coverage.listed,
                    "skipped": coverage.skipped,
                    "selected": coverage.selected,
                },
                "metrics": summarize_complex_scores(scores),
            }
        out.mkdir(parents=True, exist_ok=True)
        write_complex_scores(c_rows, out / "scores.csv")
        c_summary = {
            "mode": "complex",
            "model": str(hf_dir),
            "weights": weights,
            "lm": lm or folder.config.lm_name_or_path,
            "data": {name: str(path) for name, path in specs},
            "sampling": dataclasses.asdict(c_settings),
            "resolved_sampling": {
                "num_loops": folder.config.inference_num_loops if loops is None else loops,
                "num_steps": folder.config.inference_num_steps if steps is None else steps,
            },
            "device": str(dev),
            "versions": {"oplm": oplm.__version__, "torch": torch.__version__},
            "started": started,
            "seconds": time.perf_counter() - clock,
            "target_sets": c_sets,
        }
        (out / "summary.json").write_text(json.dumps(c_summary, indent=1))
        has_dockq = any(math.isfinite(b["metrics"]["dockq"]) for b in c_sets.values())
        table = Table(show_header=True)
        for col in ("Set", "Targets", "Failed", "Clash", "BiSyRMSD", "lDDT-PLI", "LigSuccess"):
            table.add_column(col)
        if has_dockq:
            table.add_column("DockQ")
        for name, block in c_sets.items():
            m = block["metrics"]
            cells = [
                name,
                str(int(m["targets"])),
                str(int(m["failed"])),
                f"{m['clash_rate']:.3f}",
                f"{m['bisy_rmsd']:.3f}",
                f"{m['lddt_pli']:.3f}",
                f"{m['ligand_success']:.3f}",
            ]
            if has_dockq:
                cells.append(f"{m['dockq']:.3f}")
            table.add_row(*cells)
        console.print(table)
        console.print(f"wrote {out / 'scores.csv'} and {out / 'summary.json'}")
        return

    from oplm.fold.eval.monomer import SamplingSettings, score_target, summarize, write_scores
    from oplm.fold.eval.targets import load_targets

    settings = SamplingSettings(num_loops=loops, num_steps=steps, num_samples=samples, seed=seed)
    cap = folder.config.lm_max_chain_length if max_length is None else max_length
    loaded = []  # every set is validated before any folding starts
    for name, path in specs:
        try:
            loaded.append(
                (name, path, *load_targets(path, target_set=name, max_length=cap, limit=limit))
            )
        except (FileNotFoundError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc

    rows = []
    sets: dict[str, Any] = {}
    for name, path, targets, coverage in loaded:
        scores = []
        for i, target in enumerate(targets, 1):
            scores.append(score_target(folder, target, settings))
            console.print(
                f"\\[{name} {i}/{len(targets)}] {target.key} {scores[-1].status} "
                f"TM {scores[-1].tm_score:.3f}"
            )
        rows.extend(scores)
        sets[name] = {
            "path": str(path),
            "coverage": {
                "listed": coverage.listed,
                "skipped": coverage.skipped,
                "selected": coverage.selected,
            },
            "metrics": summarize(scores),
        }
    out.mkdir(parents=True, exist_ok=True)
    write_scores(out / "targets.csv", rows)
    summary = {
        "model": str(hf_dir),
        "weights": weights,
        "lm": lm or folder.config.lm_name_or_path,
        "data": {name: str(path) for name, path in specs},
        "sampling": dataclasses.asdict(settings),
        "resolved_sampling": {
            "num_loops": folder.config.inference_num_loops if loops is None else loops,
            "num_steps": folder.config.inference_num_steps if steps is None else steps,
        },
        "device": str(dev),
        "versions": {"oplm": oplm.__version__, "torch": torch.__version__},
        "started": started,
        "seconds": time.perf_counter() - clock,
        "target_sets": sets,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for name, block in sets.items():
        m = block["metrics"]
        console.print(
            f"{name}: {int(m['targets'])} scored, {int(m['failed'])} failed, "
            f"{len(block['coverage']['skipped'])} skipped  TM {m['tm_score']:.3f}  "
            f"lDDT {m['lddt']:.3f}  pLDDT {m['plddt']:.3f}"
        )
    console.print(f"wrote {out / 'targets.csv'} and {out / 'summary.json'}")


@app.command("compare")
def compare(
    a: Annotated[Path, typer.Argument(help="Baseline eval directory or targets.csv")],
    b: Annotated[Path, typer.Argument(help="Candidate eval directory or targets.csv")],
    metric: Annotated[str, typer.Option(help="tm_score, lddt_ca, lddt, plddt or ptm")] = "tm_score",
    target_set: Annotated[
        str | None, typer.Option("--target-set", help="Only this set (default: all, pooled)")
    ] = None,
    samples: Annotated[int, typer.Option(help="Bootstrap resamples")] = 10_000,
    seed: Annotated[int, typer.Option(help="Bootstrap seed")] = 0,
) -> None:
    """Paired B − A over targets scored in both, with a bootstrap 95 % CI, as JSON."""
    from oplm.fold.eval.monomer import compare_scores, read_scores

    def table(path: Path) -> list[Any]:
        rows = read_scores(path / "targets.csv" if path.is_dir() else path)
        return [r for r in rows if target_set is None or r.target_set == target_set]

    try:
        result = compare_scores(table(a), table(b), metric=metric, samples=samples, seed=seed)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, indent=1))
