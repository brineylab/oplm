"""μP coordinate-check CLI — the correctness gate for the μP implementation.

A thin ``typer`` front end over :func:`oplm.training.mup.coord_check`. For a sweep of hidden
widths (or layer counts in ``--scaling depth`` mode), it builds an OPLM model per point,
runs a few optimizer steps on one fixed batch using the config's ``train.*`` optimizer
settings, and records total activation RMS (``||h_t||``), activation delta RMS
(``||h_t - h_0||``), and per-module own-parameter update RMS (``||ΔW x_0||``) across
``nn.Linear``, ``nn.Embedding``, ``CanonConv``, ``OplmBlock``, and ``final_norm`` (including
its pre-norm residual input ``oplm.backbone.residual_final``).

Run::

    oplm sweep coord-check --config configs/mup-production.yaml \
        --widths 384,768,1536 --depth 24
    oplm sweep coord-check --config configs/mup-production.yaml \
        --no-mup --widths 384,768,1536 --depth 24   # control
    oplm sweep coord-check --config configs/mup-production.yaml \
        --scaling preset_ray --widths 512,768,1024,1280
    oplm sweep coord-check --config configs/mup-production.yaml \
        --scaling depth --widths 768 --depths 16,24,40,80 --depth-lr-exponent 0.5

Outputs, into ``--out`` (a directory): a tidy CSV of
``(width, depth, module, step, rms, delta_rms, update_rms)`` and a two-row log-log plot of
``delta_rms`` and ``update_rms`` across the swept axis.

Requires the ``train`` extra (``pip install -e '.[train]'``) for pandas and matplotlib.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, cast

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from oplm.sweep.common import (
    HEAD_DIM,
    PRESET_ASPECT_RATIO,
    Optimizer,
    Scaling,
    num_layers_for,
    parse_depths,
    parse_widths,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd
    import torch

    from oplm.config import TrainConfig
    from oplm.model import OplmConfig
    from oplm.training.mup import CoordCheckSummary

console = Console()

# Two-sided bound for the printed table and oracle: ratios must lie in [1/flag, flag].
_GROWTH_FLAG = 2.0

# A few real protein sequences used when no `--data` parquet is given. The
# coord-check measures activation scaling, so biological identity is irrelevant
# — only that they are valid canonical-amino-acid strings of varied length.
_DEFAULT_SEQUENCES = [
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE",
    "GSHMKIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGG",
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWK",
    "NLYIQWLKDGGPSSGRPPPS",
    "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP",
    "MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGSEFMKTAYIAKQRQISFVKSHFSRQ",
    "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTT",
]


def _build_cfg_fn(
    *,
    config: Path,
    depth: int,
    mup: bool,
    scaling: Scaling,
    base_width: int,
    output_mult: float | None,
    fixed_width: int | None = None,
) -> Callable[[int], OplmConfig]:
    """Make a production-configured model builder for the requested scaling.

    ``head_dim`` is held at 64 (only the head count grows). ``"width"`` keeps depth at
    ``depth``; ``"preset_ray"`` co-scales depth with width at the preset aspect ratio;
    ``"depth"`` holds width at ``fixed_width`` and sweeps ``num_hidden_layers``. When
    ``output_mult`` is ``None``, the config's own ``model.mup_output_mult`` is preserved.
    """
    from oplm.config import load_config

    def build(axis_val: int) -> OplmConfig:
        if scaling is Scaling.depth:
            assert fixed_width is not None
            width = fixed_width
            layers = axis_val
        else:
            width = axis_val
            layers = num_layers_for(width, depth, scaling)
        argv = [
            "--config",
            str(config),
            f"model.hidden_size={width}",
            f"model.num_hidden_layers={layers}",
            f"model.num_attention_heads={width // HEAD_DIM}",
            f"model.head_dim={HEAD_DIM}",
            f"model.mup_enable={str(mup).lower()}",
            f"model.mup_base_width={base_width}",
        ]
        if output_mult is not None:
            argv.append(f"model.mup_output_mult={output_mult}")
        return load_config(argv).model

    return build


def _resolve_train_cfg(
    *,
    config: Path,
    optimizer: Optimizer | None,
    lr: float | None,
    depth_lr_exponent: float | None,
) -> TrainConfig:
    """Load ``train.*`` from ``config`` and apply any explicit CLI overrides."""
    from oplm.config import load_config

    base = load_config(["--config", str(config)]).train
    return replace(
        base,
        optimizer=optimizer.value if optimizer is not None else base.optimizer,
        lr=lr if lr is not None else base.lr,
        mup_depth_lr_exponent=(
            depth_lr_exponent if depth_lr_exponent is not None else base.mup_depth_lr_exponent
        ),
    )


def _load_sequences(data: Path | None, n_seqs: int) -> list[str]:
    """Load up to ``n_seqs`` sequences from ``--data``, else the built-ins.

    ``data`` may be a single ``.parquet`` file **or a directory of shards** — the
    same inputs ``data.train`` accepts.
    """
    if data is None:
        return _DEFAULT_SEQUENCES[:n_seqs]
    import pyarrow.parquet as pq

    from oplm.data import ShardedProteinDataset

    sequences: list[str] = []
    for shard in ShardedProteinDataset._discover_shards(data):
        for rows in pq.ParquetFile(shard).iter_batches(batch_size=n_seqs, columns=["sequence"]):
            sequences.extend(rows.column("sequence").to_pylist())
            if len(sequences) >= n_seqs:
                return sequences[:n_seqs]
    return sequences[:n_seqs]


def _build_batch(sequences: list[str], *, max_length: int, seed: int) -> dict[str, torch.Tensor]:
    """Collate sequences into one fixed ``{input_ids, attention_mask, labels}`` batch."""
    from oplm.data import MLMCollator, get_tokenizer

    collator = MLMCollator(get_tokenizer(), max_length=max_length, deterministic=True, seed=seed)
    return cast("dict[str, torch.Tensor]", collator(sequences))


def _module_type(name: str) -> str:
    """Collapse per-layer module names (``layers.3.…`` -> ``layers.*.…``) into one curve."""
    return re.sub(r"layers\.\d+", "layers.*", name)


def _plot(df: pd.DataFrame, out_png: Path, *, scaling: Scaling, mup: bool) -> None:
    """Write a 2-row log-log plot of ``delta_rms`` and ``update_rms`` across steps ``t >= 1``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axis = "depth" if scaling is Scaling.depth else "width"
    xlabel = "depth (num_hidden_layers)" if axis == "depth" else "width (hidden_size)"

    plot_df = df[df["step"] >= 1].copy()
    plot_df["module_type"] = plot_df["module"].map(_module_type)
    agg = plot_df.groupby(["module_type", "step", axis], as_index=False)[
        ["delta_rms", "update_rms"]
    ].mean()
    steps = sorted(agg["step"].unique())
    module_types = sorted(agg["module_type"].unique())
    cmap = plt.get_cmap("tab20")
    colors = {m: cmap(i % 20) for i, m in enumerate(module_types)}

    fig, axes = plt.subplots(
        2, len(steps), figsize=(4.0 * len(steps), 7.2), sharex=True, squeeze=False
    )
    metrics = [
        ("delta_rms", "activation delta ||h_t - h_0||"),
        ("update_rms", "own update ||ΔW x_0||"),
    ]
    for row_idx, (col, ylabel) in enumerate(metrics):
        for col_idx, step in enumerate(steps):
            ax = axes[row_idx][col_idx]
            step_df = agg[agg["step"] == step]
            for module_type in module_types:
                line = step_df[step_df["module_type"] == module_type].dropna(subset=[col])
                line = line[line[col] > 0].sort_values(axis)
                if not line.empty:
                    ax.plot(line[axis], line[col], marker="o", color=colors[module_type])
            ax.set(xscale="log", yscale="log")
            if row_idx == 0:
                ax.set_title(f"t={step}")
            else:
                ax.set_xlabel(xlabel)
            ax.grid(True, which="both", alpha=0.3)
        axes[row_idx][0].set_ylabel(ylabel)

    handles = [plt.Line2D([], [], color=colors[m], marker="o", label=m) for m in module_types]
    fig.legend(handles=handles, loc="center right", fontsize="x-small", frameon=False)
    tag = "μP on" if mup else "μP OFF (control)"
    fig.suptitle(f"Coord check — {scaling.value} scaling — {tag}")
    fig.tight_layout(rect=(0, 0, 0.80, 1))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _format_ratio(ratio: float | None, *, checked: bool, flag: float) -> str:
    if ratio is None:
        return "[dim]—[/dim]"
    lo_b, hi_b = 1.0 / flag, flag
    bad = checked and (ratio <= 0.0 or not (lo_b <= ratio <= hi_b))
    color = "red" if bad else ("green" if checked else "dim")
    return f"[{color}]{ratio:.2f}×[/]"


def _print_growth_table(summary: CoordCheckSummary, *, mup: bool) -> None:
    """Render the per-module scaling table with the two-sided oracle verdict."""
    table = Table(
        title=(
            f"Activation delta & own-update scaling, "
            f"{summary.axis} {summary.lo} → {summary.hi} (final step)"
        ),
        border_style="dim",
    )
    table.add_column("module", style="bold")
    table.add_column(f"Δ@{summary.lo}", justify="right")
    table.add_column(f"Δ@{summary.hi}", justify="right")
    table.add_column("Δ ratio", justify="right")
    table.add_column("ΔW·x0 ratio", justify="right")
    table.add_column("RMS ratio", justify="right")
    for row in summary.rows:
        upd_checked = row.checked and summary.scaling == "width"
        table.add_row(
            row.module,
            f"{row.delta_lo:.3g}",
            f"{row.delta_hi:.3g}",
            _format_ratio(row.delta_ratio, checked=row.checked, flag=summary.growth_flag),
            _format_ratio(row.update_ratio, checked=upd_checked, flag=summary.growth_flag),
            f"[dim]{row.rms_ratio:.2f}×[/dim]",
            style="red" if row.flagged else None,
        )
    console.print(table)

    if mup and not summary.passed:
        console.print(
            f"[red]⚠ μP oracle FAIL[/red]: {len(summary.failures)} violation(s) — "
            f"{summary.failures[0]}"
        )
    elif mup:
        console.print(
            f"[green]✓ μP oracle holds[/green]: all checked modules stayed within "
            f"[{1.0 / summary.growth_flag:.2f}×, {summary.growth_flag:.2f}×]."
        )
    else:
        status = "fans out as expected" if not summary.passed else "did NOT fan out (unexpected)"
        console.print(f"[yellow]control (μP off)[/yellow]: {status}.")


def main(
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
    widths: Annotated[
        str,
        typer.Option(
            "--widths",
            help="Comma-separated hidden sizes (multiples of 64; one width for --scaling depth).",
        ),
    ] = "128,256,512,1024",
    depth: Annotated[
        int, typer.Option("--depth", help="Layers (width mode only; preset_ray co-scales).")
    ] = 4,
    depths: Annotated[
        str | None,
        typer.Option(
            "--depths",
            help="Comma-separated layer counts (required when --scaling depth).",
        ),
    ] = None,
    steps: Annotated[int, typer.Option("--steps", help="Optimizer steps per point.")] = 3,
    optimizer: Annotated[
        Optimizer | None,
        typer.Option("--optimizer", help="Override config train.optimizer ('muon' or 'adamw')."),
    ] = None,
    data: Annotated[
        Path | None,
        typer.Option("--data", help="Parquet with a 'sequence' column; built-ins if omitted."),
    ] = None,
    mup: Annotated[
        bool, typer.Option("--mup/--no-mup", help="Enable μP (the gate) or run the control.")
    ] = True,
    scaling: Annotated[
        Scaling,
        typer.Option("--scaling", help="'width' (μP gate), 'depth', or 'preset_ray'."),
    ] = Scaling.width,
    out: Annotated[Path, typer.Option("--out", help="Output directory for the CSV + plot.")] = Path(
        "mup_coord_check"
    ),
    base_width: Annotated[
        int, typer.Option("--base-width", help="μP base width (m=1 reference).")
    ] = 768,
    output_mult: Annotated[
        float | None,
        typer.Option(
            "--output-mult",
            help="Override config model.mup_output_mult (inherits from --config if omitted).",
        ),
    ] = None,
    depth_lr_exponent: Annotated[
        float | None,
        typer.Option(
            "--depth-lr-exponent",
            help="Override config train.mup_depth_lr_exponent.",
        ),
    ] = None,
    n_seqs: Annotated[int, typer.Option("--n-seqs", help="Sequences in the fixed batch.")] = 8,
    max_length: Annotated[int, typer.Option("--max-length", help="Max tokenized length.")] = 128,
    lr: Annotated[
        float | None,
        typer.Option(
            "--lr",
            help="Override config train.lr (inherits from --config if omitted).",
        ),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Seed (init + deterministic masking).")] = 0,
    device: Annotated[
        str | None, typer.Option("--device", help="torch device; auto-detects CUDA if omitted.")
    ] = None,
) -> None:
    """Run a μP coordinate check and write a CSV + per-module delta/update plot."""
    import torch

    from oplm.training.mup import coord_check, summarize_coord_check

    width_list = parse_widths(widths)
    depth_list: list[int] | None = None
    fixed_width: int | None = None
    if scaling is Scaling.depth:
        if len(width_list) != 1:
            raise typer.BadParameter(
                f"--scaling depth requires a single width in --widths, got {width_list}"
            )
        if depths is None:
            raise typer.BadParameter(
                "--scaling depth requires --depths (e.g. --depths 16,24,40,80)"
            )
        depth_list = parse_depths(depths)
        fixed_width = width_list[0]

    train_cfg = _resolve_train_cfg(
        config=config,
        optimizer=optimizer,
        lr=lr,
        depth_lr_exponent=depth_lr_exponent,
    )
    run_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    sweep_desc = (
        f"depths={depth_list} (width={fixed_width})" if depth_list else f"widths={width_list}"
    )
    console.print(
        f"[bold]Coord check[/bold] · {sweep_desc} · scaling={scaling.value} · "
        f"optimizer={train_cfg.optimizer} · lr={train_cfg.lr:g} · "
        f"depth_exp={train_cfg.mup_depth_lr_exponent:g} · steps={steps} · "
        f"μP={'on' if mup else 'OFF (control)'} · device={run_device}"
    )
    if scaling is Scaling.preset_ray:
        console.print(
            f"[dim]preset_ray: depth co-scales with width at {PRESET_ASPECT_RATIO}:1 "
            f"(--depth ignored).[/dim]"
        )

    sequences = _load_sequences(data, n_seqs)
    batch = _build_batch(sequences, max_length=max_length, seed=seed)
    build_cfg_fn = _build_cfg_fn(
        config=config,
        depth=depth,
        mup=mup,
        scaling=scaling,
        base_width=base_width,
        output_mult=output_mult,
        fixed_width=fixed_width,
    )

    with console.status("running coord check…"):
        df = coord_check(
            build_cfg_fn,
            width_list,
            batch,
            steps=steps,
            seed=seed,
            scaling=scaling.value,
            device=run_device,
            train_cfg=train_cfg,
            depths=depth_list,
        )

    out.mkdir(parents=True, exist_ok=True)
    stem = f"coord_check_{scaling.value}_{train_cfg.optimizer}_{'mup' if mup else 'nomup'}"
    if scaling is Scaling.depth:
        stem = f"{stem}_e{train_cfg.mup_depth_lr_exponent:g}"
    csv_path, png_path = out / f"{stem}.csv", out / f"{stem}.png"
    df.to_csv(csv_path, index=False)
    _plot(df, png_path, scaling=scaling, mup=mup)
    console.print(f"[green]wrote[/green] {csv_path}  ({len(df)} rows)")
    console.print(f"[green]wrote[/green] {png_path}")

    n_points = len(depth_list) if depth_list is not None else len(width_list)
    if n_points >= 2:
        summary = summarize_coord_check(df, growth_flag=_GROWTH_FLAG)
        _print_growth_table(summary, mup=mup)
    else:
        console.print("[dim]single sweep point — no cross-scale ratio summary.[/dim]")

    console.print(
        Panel(
            f"Oracle (two-sided, [{1.0 / _GROWTH_FLAG:.2f}×, {_GROWTH_FLAG:.2f}×] at t=steps): "
            "with μP on, activation deltas ||h_t - h_0|| (and own-parameter updates ||ΔW x_0|| "
            "in width mode) must be non-zero and stay bounded — catching explosion, vanishing "
            "updates, and frozen runs. In depth / preset_ray mode, end-to-end residual and "
            "head deltas are gated while per-block updates track (L_ref / L)^e.",
            title="μP coord-check oracle",
            border_style="dim",
        )
    )
