"""Tier-2 cluster orchestration (`flyloft`) and summary aggregation."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "aggregate_tier2_results",
    "build_tier2_eval_cmds",
]

_ESMFOLD_IMAGE = "esmfold2-fast@1.0.0"
_BOLTZ2_IMAGE = "boltz-2@1.0.2"
_ESMIF_IMAGE = "esm-if1@1.0.0"
_DATASCIENCE_IMAGE = "datascience@1.2.0"

_DEFAULT_ZENODO_DIR = Path("/mnt/data/briney/oplm-data/zenodo-23315010")
_DEFAULT_TARGETS_JSON = Path("/mnt/data/briney/oplm-data/evo-eval/engineering_targets.json")

_STAGING_GUARD = "\n".join(
    (
        "set -euo pipefail",
        'if [ ! -d "tools/evo_eval" ]; then',
        '  echo "ERROR: tools/evo_eval not staged in $(pwd)" >&2',
        "  exit 1",
        "fi",
    )
)


def _flyloft_submit_cmd(
    *,
    cluster: str,
    job_name: str,
    script: str,
    image: str | None = None,
    gpus: int = 1,
) -> list[str]:
    cmd = ["flyloft", "job", "submit", "--cluster", cluster, "--name", job_name]
    if image is not None:
        cmd.extend(["--image", image])
    if gpus > 0:
        cmd.extend(["--gpus", str(gpus)])
    cmd.extend(["--", "bash", "-lc", script])
    return cmd


def _wrap_script(*lines: str, require_repo: bool = True) -> str:
    prefix = _STAGING_GUARD if require_repo else "set -euo pipefail"
    return "\n".join((prefix, *lines)) + "\n"


def build_tier2_eval_cmds(
    checkpoint_path: Path,
    out_dir: Path,
    *,
    cluster: str = "coreweave-barcelona",
    zenodo_dir: Path | None = None,
    targets_json: Path | None = None,
    use_boltz2: bool = False,
    train_image: str | None = None,
    compute_coevolution: bool = False,
    structures_dir: Path | None = None,
    phylogeny_branches_path: Path | None = None,
    phylogeny_trees_path: Path | None = None,
) -> dict[str, list[str]]:
    """Build dry-run ``flyloft job submit`` commands for Tier-2 offline evaluation.

    Args:
        checkpoint_path: Path to the annealed ``OPLM.evo`` HF checkpoint.
        out_dir: Shared cluster output directory for FASTAs, structures, and metrics.
        cluster: Target Slurm cluster name (default ``"coreweave-barcelona"``).
        zenodo_dir: Directory containing extracted Zenodo ``23315010`` inputs
            (``sim`` trees/roots, ``aux/annotations/pfam_domains_seq1.json``,
            and ``figure_data`` baselines).
        targets_json: Path to JSON defining engineering Pareto targets and locks.
        use_boltz2: If ``True``, configure downstream ``score_esmif`` and
            ``aggregate_summary`` steps to consume ``fold_boltz2`` outputs
            instead of ``fold_esmfold``.
        train_image: Optional container image forwarded to ``simulate_trees``,
            ``engineering_pareto``, and optional ``phylogeny_*`` stages.
        compute_coevolution: If ``True``, pass ``--compute-coevolution`` to
            ``simulate_trees`` so MI+APC and mfDCA+APC metrics are recorded.
        structures_dir: Optional directory of contact-truth structures forwarded
            to ``simulate_trees`` via ``--structures-dir``.
        phylogeny_branches_path: Optional path to ancestral branch transitions
            enabling the ``phylogeny_branches`` stage.
        phylogeny_trees_path: Optional path to tree-recovery families enabling
            the ``phylogeny_trees`` stage.

    Returns:
        Mapping of stage name (default: ``simulate_trees``,
        ``engineering_pareto``, ``fold_esmfold``, ``fold_boltz2``,
        ``score_esmif``, ``aggregate_summary``; plus optional
        ``phylogeny_branches`` and ``phylogeny_trees``) to
        ``flyloft job submit`` argument lists.
    """
    resolved_zenodo = zenodo_dir if zenodo_dir is not None else _DEFAULT_ZENODO_DIR
    resolved_targets = targets_json if targets_json is not None else _DEFAULT_TARGETS_JSON

    q_ckpt = shlex.quote(str(checkpoint_path))
    q_out = shlex.quote(str(out_dir))
    q_trees_out = shlex.quote(str(out_dir / "trees"))
    q_eng_out = shlex.quote(str(out_dir / "engineering"))
    q_families = shlex.quote(str(resolved_zenodo / "peint_families.json"))
    q_novel_pfam = shlex.quote(str(resolved_zenodo / "aux/annotations/pfam_domains_seq1.json"))
    q_train_families = shlex.quote(str(resolved_zenodo / "aux/splits/14k5_fam.json"))
    q_targets = shlex.quote(str(resolved_targets))
    q_zenodo = shlex.quote(str(resolved_zenodo))

    trees_fastas = out_dir / "trees" / "fastas"
    eng_fastas = out_dir / "engineering" / "fastas"
    q_trees_fastas = shlex.quote(str(trees_fastas))
    q_eng_fastas = shlex.quote(str(eng_fastas))

    esmfold_dir = out_dir / "fold_esmfold"
    boltz2_dir = out_dir / "fold_boltz2"
    q_esmfold_dir = shlex.quote(str(esmfold_dir))
    q_boltz2_dir = shlex.quote(str(boltz2_dir))

    fold_backend = "boltz2" if use_boltz2 else "esmfold"
    active_fold_dir = boltz2_dir if use_boltz2 else esmfold_dir
    q_active_fold_dir = shlex.quote(str(active_fold_dir))
    q_fold_backend = shlex.quote(fold_backend)
    q_esmif_out = shlex.quote(str(out_dir / "esmif_metrics.json"))

    simulate_trees_cmd = (
        'PYTHONPATH="src:.:${PYTHONPATH:-}" python -m tools.evo_eval.trees '
        f"--checkpoint {q_ckpt} "
        f"--families-json {q_families} "
        f"--novel-pfam-json {q_novel_pfam} "
        f"--train-families-json {q_train_families} "
        f"--out-dir {q_trees_out}"
    )
    if compute_coevolution:
        simulate_trees_cmd += " --compute-coevolution"
    if structures_dir is not None:
        simulate_trees_cmd += f" --structures-dir {shlex.quote(str(structures_dir))}"

    simulate_trees_script = _wrap_script(
        f"mkdir -p {q_trees_out}",
        simulate_trees_cmd,
    )

    engineering_pareto_script = _wrap_script(
        f"mkdir -p {q_eng_out}",
        'PYTHONPATH="src:.:${PYTHONPATH:-}" python -m tools.evo_eval.engineering '
        f"--checkpoint {q_ckpt} "
        f"--targets-json {q_targets} "
        f"--out-dir {q_eng_out}",
    )

    q_esmfold_metrics = shlex.quote(str(esmfold_dir / "fold_metrics.json"))
    q_boltz2_metrics = shlex.quote(str(boltz2_dir / "fold_metrics.json"))

    fold_esmfold_script = _wrap_script(
        f"mkdir -p {q_esmfold_dir}",
        f"esmfold2-fast --fasta-dir {q_trees_fastas} --fasta-dir {q_eng_fastas} "
        f"--out-dir {q_esmfold_dir} --metrics-json {q_esmfold_metrics}",
        require_repo=False,
    )

    fold_boltz2_script = _wrap_script(
        f"mkdir -p {q_boltz2_dir}",
        f"boltz-2 --fasta-dir {q_trees_fastas} --fasta-dir {q_eng_fastas} "
        f"--out-dir {q_boltz2_dir} --metrics-json {q_boltz2_metrics}",
        require_repo=False,
    )

    score_esmif_script = _wrap_script(
        f"mkdir -p {q_out}",
        f"esm-if1 --pdb-dir {q_active_fold_dir} --out-json {q_esmif_out}",
        require_repo=False,
    )

    aggregate_summary_script = _wrap_script(
        f"mkdir -p {q_out}",
        'PYTHONPATH="src:.:${PYTHONPATH:-}" python -m tools.evo_eval.cluster_eval aggregate '
        f"--out-dir {q_out} "
        f"--zenodo-dir {q_zenodo} "
        f"--fold-backend {q_fold_backend}",
    )

    cmds: dict[str, list[str]] = {
        "simulate_trees": _flyloft_submit_cmd(
            cluster=cluster,
            job_name="oplm-evo-simulate-trees",
            script=simulate_trees_script,
            image=train_image,
            gpus=1,
        ),
        "engineering_pareto": _flyloft_submit_cmd(
            cluster=cluster,
            job_name="oplm-evo-engineering-pareto",
            script=engineering_pareto_script,
            image=train_image,
            gpus=1,
        ),
    }

    q_phylo_out = shlex.quote(str(out_dir / "phylogeny"))
    if phylogeny_branches_path is not None:
        q_phylo_branches = shlex.quote(str(phylogeny_branches_path))
        phylogeny_branches_script = _wrap_script(
            f"mkdir -p {q_phylo_out}",
            'PYTHONPATH="src:.:${PYTHONPATH:-}" python -m tools.evo_eval.phylogeny branches '
            f"--checkpoint {q_ckpt} "
            f"--transitions-path {q_phylo_branches} "
            f"--out-dir {q_phylo_out}",
        )
        cmds["phylogeny_branches"] = _flyloft_submit_cmd(
            cluster=cluster,
            job_name="oplm-evo-phylogeny-branches",
            script=phylogeny_branches_script,
            image=train_image,
            gpus=1,
        )

    if phylogeny_trees_path is not None:
        q_phylo_trees = shlex.quote(str(phylogeny_trees_path))
        phylogeny_trees_script = _wrap_script(
            f"mkdir -p {q_phylo_out}",
            'PYTHONPATH="src:.:${PYTHONPATH:-}" python -m tools.evo_eval.phylogeny trees '
            f"--checkpoint {q_ckpt} "
            f"--trees-path {q_phylo_trees} "
            f"--out-dir {q_phylo_out}",
        )
        cmds["phylogeny_trees"] = _flyloft_submit_cmd(
            cluster=cluster,
            job_name="oplm-evo-phylogeny-trees",
            script=phylogeny_trees_script,
            image=train_image,
            gpus=1,
        )

    cmds.update(
        {
            "fold_esmfold": _flyloft_submit_cmd(
                cluster=cluster,
                job_name="oplm-evo-fold-esmfold",
                script=fold_esmfold_script,
                image=_ESMFOLD_IMAGE,
                gpus=1,
            ),
            "fold_boltz2": _flyloft_submit_cmd(
                cluster=cluster,
                job_name="oplm-evo-fold-boltz2",
                script=fold_boltz2_script,
                image=_BOLTZ2_IMAGE,
                gpus=1,
            ),
            "score_esmif": _flyloft_submit_cmd(
                cluster=cluster,
                job_name="oplm-evo-score-esmif",
                script=score_esmif_script,
                image=_ESMIF_IMAGE,
                gpus=1,
            ),
            "aggregate_summary": _flyloft_submit_cmd(
                cluster=cluster,
                job_name="oplm-evo-aggregate-summary",
                script=aggregate_summary_script,
                image=_DATASCIENCE_IMAGE,
                gpus=0,
            ),
        }
    )
    return cmds


def _read_optional_json(candidates: Sequence[Path]) -> dict[str, Any] | None:
    for path in candidates:
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return payload
    return None


def _load_zenodo_baselines(zenodo_dir: Path | None) -> dict[str, Any]:
    if zenodo_dir is None:
        return {}
    figure_dir = zenodo_dir / "figure_data"
    search_root = figure_dir if figure_dir.is_dir() else zenodo_dir
    baselines: dict[str, Any] = {}
    if not search_root.is_dir():
        return baselines
    for json_path in sorted(search_root.glob("*.json")):
        baselines[json_path.stem] = json.loads(json_path.read_text(encoding="utf-8"))
    return baselines


def aggregate_tier2_results(
    out_dir: Path,
    *,
    zenodo_dir: Path | None = None,
    fold_backend: str = "esmfold",
) -> dict[str, Any]:
    """Merge Tier-2 simulation, engineering, folding, ESM-IF1, and phylogeny metrics.

    Args:
        out_dir: Root Tier-2 output directory containing stage JSON artifacts.
        zenodo_dir: Optional Zenodo ``23315010`` directory with ``figure_data``
            baseline tables.
        fold_backend: Active folding backend (``"esmfold"`` or ``"boltz2"``).

    Returns:
        Aggregated Tier-2 summary dictionary, also written to
        ``out_dir / "tier2_summary.json"``. Optional ``phylogeny`` outputs from
        ``phylogeny/branches_summary.json`` and ``phylogeny/trees_summary.json``
        are merged under ``summary["phylogeny"]`` (or ``None`` when absent).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_subdir = "fold_boltz2" if fold_backend == "boltz2" else "fold_esmfold"

    trees_summary = _read_optional_json(
        (out_dir / "trees" / "trees_summary.json", out_dir / "trees_summary.json")
    )
    pareto_summary = _read_optional_json(
        (out_dir / "engineering" / "pareto_summary.json", out_dir / "pareto_summary.json")
    )
    fold_metrics = _read_optional_json(
        (out_dir / fold_subdir / "fold_metrics.json", out_dir / "fold_metrics.json")
    )
    esmif_metrics = _read_optional_json((out_dir / "esmif_metrics.json",))
    phylogeny_branches = _read_optional_json((out_dir / "phylogeny" / "branches_summary.json",))
    phylogeny_trees = _read_optional_json((out_dir / "phylogeny" / "trees_summary.json",))
    phylogeny_summary: dict[str, Any] | None = (
        {"branches": phylogeny_branches, "trees": phylogeny_trees}
        if (phylogeny_branches is not None or phylogeny_trees is not None)
        else None
    )
    baselines = _load_zenodo_baselines(zenodo_dir)

    summary: dict[str, Any] = {
        "fold_backend": fold_backend,
        "trees": trees_summary,
        "engineering": pareto_summary,
        "foldability": fold_metrics,
        "esmif": esmif_metrics,
        "phylogeny": phylogeny_summary,
        "baselines": baselines,
    }
    summary_path = out_dir / "tier2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.evo_eval.cluster_eval",
        description="Plan or aggregate Tier-2 OPLM.evo cluster evaluations.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    plan_parser = subparsers.add_parser(
        "plan",
        help="Emit dry-run flyloft Tier-2 commands and staged execution order.",
    )
    plan_parser.add_argument("--checkpoint", type=Path, required=True)
    plan_parser.add_argument("--out-dir", type=Path, required=True)
    plan_parser.add_argument("--cluster", type=str, default="coreweave-barcelona")
    plan_parser.add_argument("--zenodo-dir", type=Path, default=None)
    plan_parser.add_argument("--targets-json", type=Path, default=None)
    plan_parser.add_argument("--use-boltz2", action="store_true")
    plan_parser.add_argument(
        "--train-image",
        type=str,
        default=None,
        help=(
            "Optional container image for simulate_trees, engineering_pareto, and phylogeny stages."
        ),
    )
    plan_parser.add_argument(
        "--compute-coevolution",
        action="store_true",
        help="Pass --compute-coevolution to simulate_trees.",
    )
    plan_parser.add_argument(
        "--structures-dir",
        type=Path,
        default=None,
        help="Optional contact-truth structure directory forwarded to simulate_trees.",
    )
    plan_parser.add_argument(
        "--phylogeny-branches-path",
        type=Path,
        default=None,
        help="Optional branch transitions path enabling the phylogeny_branches stage.",
    )
    plan_parser.add_argument(
        "--phylogeny-trees-path",
        type=Path,
        default=None,
        help="Optional tree-recovery families path enabling the phylogeny_trees stage.",
    )

    agg_parser = subparsers.add_parser("aggregate", help="Merge Tier-2 metrics into summary JSON.")
    agg_parser.add_argument("--out-dir", type=Path, required=True)
    agg_parser.add_argument("--zenodo-dir", type=Path, default=None)
    agg_parser.add_argument(
        "--fold-backend",
        choices=("esmfold", "boltz2"),
        default="esmfold",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for dry-run planning or aggregating Tier-2 evals."""
    args = _build_arg_parser().parse_args(argv)
    if args.subcommand == "aggregate":
        summary = aggregate_tier2_results(
            args.out_dir,
            zenodo_dir=args.zenodo_dir,
            fold_backend=args.fold_backend,
        )
        print(json.dumps(summary, indent=2))
        return 0

    cmds = build_tier2_eval_cmds(
        args.checkpoint,
        args.out_dir,
        cluster=args.cluster,
        zenodo_dir=args.zenodo_dir,
        targets_json=args.targets_json,
        use_boltz2=args.use_boltz2,
        train_image=args.train_image,
        compute_coevolution=args.compute_coevolution,
        structures_dir=args.structures_dir,
        phylogeny_branches_path=args.phylogeny_branches_path,
        phylogeny_trees_path=args.phylogeny_trees_path,
    )
    tier1_stages = ["simulate_trees", "engineering_pareto"]
    if args.phylogeny_branches_path is not None:
        tier1_stages.append("phylogeny_branches")
    if args.phylogeny_trees_path is not None:
        tier1_stages.append("phylogeny_trees")
    fold_stage = "fold_boltz2" if args.use_boltz2 else "fold_esmfold"
    plan_output = {
        "execution_order": [
            tier1_stages,
            [fold_stage],
            ["score_esmif"],
            ["aggregate_summary"],
        ],
        "commands": cmds,
    }
    print(json.dumps(plan_output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
