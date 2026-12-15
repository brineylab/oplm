"""Tier-2 controllable protein engineering Pareto and spatial-locking benchmark."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from oplm.data.tokenizer import get_tokenizer
from oplm.evo.sampler import EvolveConfig, EvolveResult, evolve_batch
from oplm.model import OplmForMaskedLM, OplmTokenizerFast

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "EngineeringTarget",
    "run_engineering_pareto",
]

_MODE_ORDER: tuple[str, ...] = (
    "mode1b_autonomous",
    "mode1a_sub_only",
    "mode1a_locked",
)


@dataclass(frozen=True)
class EngineeringTarget:
    """Wild-type protein target and optional per-residue lock specification.

    Attributes:
        target_id: Unique identifier for the target protein.
        sequence: Wild-type amino-acid sequence.
        locked_positions: 0-based residue indices frozen under ``mode1a_locked``.
        category: Optional domain/campaign category (e.g., ``"enzyme"``, ``"antibody"``).
    """

    target_id: str
    sequence: str
    locked_positions: tuple[int, ...] = ()
    category: str = "general"

    def __post_init__(self) -> None:
        if not self.target_id:
            raise ValueError("EngineeringTarget.target_id must not be empty.")
        if not self.sequence:
            raise ValueError(f"Target {self.target_id!r} must have a non-empty sequence.")
        seq_len = len(self.sequence)
        for pos in self.locked_positions:
            if pos < 0 or pos >= seq_len:
                raise ValueError(
                    f"Locked position {pos} out of bounds [0, {seq_len}) for {self.target_id!r}."
                )


def _pairwise_fractional_difference(seq_a: str, seq_b: str) -> float:
    if seq_a == seq_b:
        return 0.0
    if len(seq_a) == len(seq_b):
        diffs = sum(1 for a, b in zip(seq_a, seq_b, strict=True) if a != b)
        return diffs / len(seq_a)
    return 1.0 - SequenceMatcher(None, seq_a, seq_b).ratio()


def _mean_pairwise_diversity(sequences: Sequence[str]) -> float:
    n = len(sequences)
    if n < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += _pairwise_fractional_difference(sequences[i], sequences[j])
            pairs += 1
    return total / pairs if pairs > 0 else 0.0


def _count_lock_violations(
    wt_seq: str,
    orig_locked: tuple[int, ...],
    result: EvolveResult,
) -> tuple[int, int]:
    """Return ``(n_violations, n_checked)`` verifying exact locked-residue identity."""
    unique_orig = sorted(set(orig_locked))
    if not unique_orig:
        return 0, 0
    if len(result.locked_positions) != len(unique_orig):
        return len(unique_orig), len(unique_orig)
    violations = 0
    for orig_pos, final_pos in zip(unique_orig, result.locked_positions, strict=True):
        if (
            final_pos < 0
            or final_pos >= len(result.sequence)
            or result.sequence[final_pos] != wt_seq[orig_pos]
        ):
            violations += 1
    return violations, len(unique_orig)


def _build_mode_config(
    mode: str,
    div: float,
    *,
    temperature: float,
    min_len: int,
    max_len: int,
    seed: int,
) -> EvolveConfig:
    if mode == "mode1b_autonomous":
        return EvolveConfig(
            target_t=div,
            temperature=temperature,
            min_len=min_len,
            max_len=max_len,
            seed=seed,
        )
    if mode == "mode1a_sub_only":
        return EvolveConfig(
            target_t=div,
            sub_budget=div,
            indel_budget=0.0,
            temperature=temperature,
            min_len=min_len,
            max_len=max_len,
            seed=seed,
        )
    if mode == "mode1a_locked":
        return EvolveConfig(
            target_t=div,
            sub_budget=div,
            indel_budget=None,
            temperature=temperature,
            min_len=min_len,
            max_len=max_len,
            seed=seed,
        )
    raise ValueError(f"Unknown engineering mode {mode!r}.")


def _safe_filename(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in name)


def run_engineering_pareto(
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    targets: Sequence[EngineeringTarget],
    *,
    divergences: Sequence[float] = (0.05, 0.10, 0.20, 0.35, 0.50),
    samples_per_target: int = 16,
    out_dir: Path | None = None,
    temperature: float = 1.0,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Sweep evolutionary divergences across Mode 1b, Mode 1a sub-only, and Mode 1a locked.

    Args:
        model: Loaded ``OplmForMaskedLM`` with ``evo_enabled=True``.
        tokenizer: Matching ``OplmTokenizerFast`` instance.
        targets: Sequence of :class:`EngineeringTarget` wild-types and lock specs.
        divergences: Target fractional divergences / times to sweep.
        samples_per_target: Number of independent samples per target per cell.
        out_dir: Optional output directory where per-(mode, divergence) FASTA
            files and ``pareto_summary.json`` are written.
        temperature: Sampling temperature ``tau > 0``.
        seed: Base random seed for deterministic batch sampling.
        device: Optional torch device override.

    Returns:
        Structured report containing ``modes`` (``mode1b_autonomous``,
        ``mode1a_sub_only``, ``mode1a_locked``) with ``lock_violation_rate``,
        ``total_indels``, ``budget_mae``, ``mean_total_divergence``,
        ``mean_pairwise_diversity``, and per-divergence breakdowns.

    Raises:
        ValueError: If ``targets`` or ``divergences`` is empty, or
            ``samples_per_target < 1``.
    """
    if not targets:
        raise ValueError("targets must not be empty.")
    if not divergences:
        raise ValueError("divergences must not be empty.")
    if isinstance(samples_per_target, bool) or samples_per_target < 1:
        raise ValueError(f"samples_per_target must be >= 1; got {samples_per_target}.")

    min_target_len = min(len(t.sequence) for t in targets)
    min_len = max(1, min(10, min_target_len))
    max_len = min(2046, int(getattr(model.config, "max_position_embeddings", 2048)) - 2)

    fasta_dir: Path | None = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fasta_dir = out_dir / "fastas"
        fasta_dir.mkdir(parents=True, exist_ok=True)

    expanded_seqs: list[str] = []
    for target in targets:
        expanded_seqs.extend([target.sequence] * samples_per_target)

    expanded_locks_locked: list[tuple[int, ...]] = []
    for target in targets:
        expanded_locks_locked.extend([target.locked_positions] * samples_per_target)

    modes_report: dict[str, Any] = {}
    for mode_idx, mode in enumerate(_MODE_ORDER):
        mode_violations = 0
        mode_lock_checks = 0
        mode_total_indels = 0
        mode_abs_budget_errors: list[float] = []
        mode_total_divs: list[float] = []
        mode_diversities: list[float] = []
        by_div: dict[str, Any] = {}

        locked_list = expanded_locks_locked if mode == "mode1a_locked" else None

        for div_idx, raw_div in enumerate(divergences):
            div = float(raw_div)
            cell_seed = seed + mode_idx * 10_000 + div_idx
            cfg = _build_mode_config(
                mode,
                div,
                temperature=temperature,
                min_len=min_len,
                max_len=max_len,
                seed=cell_seed,
            )
            results = evolve_batch(
                model,
                tokenizer,
                expanded_seqs,
                cfg,
                locked_positions_list=locked_list,
                device=device,
            )

            div_violations = 0
            div_lock_checks = 0
            div_indels = 0
            div_abs_errors: list[float] = []
            div_achieved_fracs: list[float] = []
            div_total_divs: list[float] = []
            div_diversities: list[float] = []
            fasta_lines: list[str] = []

            offset = 0
            for target in targets:
                target_results = results[offset : offset + samples_per_target]
                offset += samples_per_target
                wt_len = len(target.sequence)

                target_seqs: list[str] = []
                for sample_idx, res in enumerate(target_results):
                    target_seqs.append(res.sequence)
                    div_indels += res.n_ins + res.n_del
                    total_div = (res.n_sub + res.n_ins + res.n_del) / wt_len
                    if cfg.sub_budget is not None and cfg.indel_budget is None:
                        achieved = res.n_sub / wt_len
                    else:
                        achieved = total_div
                    div_achieved_fracs.append(achieved)
                    div_total_divs.append(total_div)
                    div_abs_errors.append(abs(achieved - div))

                    if mode == "mode1a_locked":
                        v_cnt, c_cnt = _count_lock_violations(
                            target.sequence, target.locked_positions, res
                        )
                        div_violations += v_cnt
                        div_lock_checks += c_cnt

                    if fasta_dir is not None:
                        header = (
                            f">{target.target_id}|category={target.category}|mode={mode}"
                            f"|div={div:g}|sample={sample_idx}"
                            f"|n_sub={res.n_sub}|n_ins={res.n_ins}|n_del={res.n_del}"
                        )
                        fasta_lines.append(f"{header}\n{res.sequence}\n")

                div_diversities.append(_mean_pairwise_diversity(target_seqs))

            fasta_path: Path | None = None
            if fasta_dir is not None:
                div_tag = f"{div:.4f}".rstrip("0").rstrip(".")
                fasta_path = fasta_dir / f"{_safe_filename(mode)}_div{div_tag}.fasta"
                fasta_path.write_text("".join(fasta_lines), encoding="utf-8")

            mode_violations += div_violations
            mode_lock_checks += div_lock_checks
            mode_total_indels += div_indels
            mode_abs_budget_errors.extend(div_abs_errors)
            mode_total_divs.extend(div_total_divs)
            mode_diversities.extend(div_diversities)

            div_key = f"{div:g}"
            by_div[div_key] = {
                "target_divergence": div,
                "lock_violation_rate": (
                    float(div_violations / div_lock_checks) if div_lock_checks > 0 else 0.0
                ),
                "total_indels": div_indels,
                "budget_mae": (
                    float(sum(div_abs_errors) / len(div_abs_errors)) if div_abs_errors else 0.0
                ),
                "mean_achieved_edit_frac": (
                    float(sum(div_achieved_fracs) / len(div_achieved_fracs))
                    if div_achieved_fracs
                    else 0.0
                ),
                "mean_total_divergence": (
                    float(sum(div_total_divs) / len(div_total_divs)) if div_total_divs else 0.0
                ),
                "mean_pairwise_diversity": (
                    float(sum(div_diversities) / len(div_diversities)) if div_diversities else 0.0
                ),
                "fasta_path": str(fasta_path) if fasta_path is not None else None,
            }

        modes_report[mode] = {
            "lock_violation_rate": (
                float(mode_violations / mode_lock_checks) if mode_lock_checks > 0 else 0.0
            ),
            "total_indels": mode_total_indels,
            "budget_mae": (
                float(sum(mode_abs_budget_errors) / len(mode_abs_budget_errors))
                if mode_abs_budget_errors
                else 0.0
            ),
            "mean_total_divergence": (
                float(sum(mode_total_divs) / len(mode_total_divs)) if mode_total_divs else 0.0
            ),
            "mean_pairwise_diversity": (
                float(sum(mode_diversities) / len(mode_diversities)) if mode_diversities else 0.0
            ),
            "n_samples": len(targets) * samples_per_target * len(divergences),
            "by_divergence": by_div,
        }

    summary_path: Path | None = None
    report: dict[str, Any] = {
        "divergences": [float(d) for d in divergences],
        "samples_per_target": samples_per_target,
        "n_targets": len(targets),
        "modes": modes_report,
        "summary_path": None,
    }
    if out_dir is not None:
        summary_path = out_dir / "pareto_summary.json"
        report["summary_path"] = str(summary_path)
        summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def _load_targets_json(path: Path) -> list[EngineeringTarget]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["targets"] if isinstance(payload, dict) and "targets" in payload else payload
    if not isinstance(rows, list):
        raise ValueError(f"Expected list of target dicts in {path}.")
    targets: list[EngineeringTarget] = []
    for row in rows:
        targets.append(
            EngineeringTarget(
                target_id=str(row["target_id"]),
                sequence=str(row["sequence"]),
                locked_positions=tuple(int(i) for i in row.get("locked_positions", ())),
                category=str(row.get("category", "general")),
            )
        )
    return targets


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.evo_eval.engineering",
        description="Run Tier-2 controllable engineering Pareto sweep with OPLM.evo.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="HF checkpoint directory.")
    parser.add_argument(
        "--targets-json",
        type=Path,
        required=True,
        help="Path to JSON file listing engineering targets and locked positions.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument(
        "--divergences",
        type=str,
        default="0.05,0.10,0.20,0.35,0.50",
        help="Comma-separated divergence levels.",
    )
    parser.add_argument("--samples-per-target", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Tier-2 engineering Pareto evaluation."""
    args = _build_arg_parser().parse_args(argv)
    resolved_device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = OplmForMaskedLM.from_pretrained(str(args.checkpoint)).to(resolved_device).eval()
    tokenizer = get_tokenizer()
    targets = _load_targets_json(args.targets_json)
    divergences = tuple(float(tok.strip()) for tok in args.divergences.split(",") if tok.strip())

    run_engineering_pareto(
        model,
        tokenizer,
        targets,
        divergences=divergences,
        samples_per_target=args.samples_per_target,
        out_dir=args.out_dir,
        temperature=args.temperature,
        seed=args.seed,
        device=resolved_device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
