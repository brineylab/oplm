"""MuseDrift-style identity-controlled manifold sweep and external oracle parsers."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from tools.evo_eval.engineering import (
    _count_lock_violations,
    _mean_pairwise_diversity,
    _safe_filename,
)

from oplm.data.tokenizer import get_tokenizer
from oplm.evo.sampler import EvolveConfig, evolve_batch
from oplm.evo.vep import extract_variant_edits
from oplm.model import OplmForMaskedLM, OplmTokenizerFast
from oplm.model.evo_modules import EVO_AA_ORDER

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = [
    "DEFAULT_TARGET_IDENTITIES",
    "ManifoldTarget",
    "main",
    "parse_clean_ec_predictions",
    "parse_fold_stability_metrics",
    "parse_hmmer_tblout",
    "run_identity_manifold_sweep",
]

DEFAULT_TARGET_IDENTITIES: tuple[float, ...] = (0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30)

_DEFAULT_MODES: tuple[str, ...] = (
    "mode1a_sub_only",
    "mode1a_sub_and_indel",
    "mode1b_calibrated",
)
_LOCKED_MODES: frozenset[str] = frozenset({"mode1a_sub_only", "mode1a_sub_and_indel"})
_VALID_MODES: frozenset[str] = _LOCKED_MODES | {"mode1b_calibrated"}

_MIN_CALIBRATION_IDENTITY = 0.05
_DEFAULT_MODE1A_INDEL_FRACTION = 0.15
_AA_INDEX: dict[str, int] = {aa: idx for idx, aa in enumerate(EVO_AA_ORDER)}
_PFAM_ACC_RE = re.compile(r"^(PF\d+)(?:\.\d+)?$", re.IGNORECASE)

_CLEAN_ID_COLS: tuple[str, ...] = ("seq_id", "query_id", "id", "name")
_CLEAN_EC_COLS: tuple[str, ...] = ("ec_number", "predicted_ec", "ec", "prediction")
_CLEAN_DIST_COLS: tuple[str, ...] = ("distance", "dist")
_FOLD_ID_COLS: tuple[str, ...] = ("seq_id", "id", "name", "query_id")
_MISSING_TOKENS: frozenset[str] = frozenset({"", "na", "n/a", "nan", "none", "null", "-"})

# Official NCBI BLOSUM62 integer substitution matrix over canonical 20 amino acids.
_BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS: tuple[tuple[int, ...], ...] = (
    (4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0),
    (-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3),
    (-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3),
    (-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3),
    (0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1),
    (-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2),
    (-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2),
    (0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3),
    (-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3),
    (-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3),
    (-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1),
    (-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2),
    (-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1),
    (-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1),
    (-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2),
    (1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2),
    (0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0),
    (-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3),
    (-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1),
    (0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4),
)
_BLOSUM62: dict[tuple[str, str], int] = {
    (aa_i, aa_j): _BLOSUM62_ROWS[i][j]
    for i, aa_i in enumerate(_BLOSUM62_ORDER)
    for j, aa_j in enumerate(_BLOSUM62_ORDER)
}


@dataclass(frozen=True)
class ManifoldTarget:
    """Wild-type protein target for identity-controlled manifold sweeps.

    Attributes:
        target_id: Unique identifier for the target protein.
        sequence: Wild-type amino-acid sequence.
        locked_positions: 0-based residue indices frozen under ``mode1a_*`` modes.
        pfam_id: Optional expected Pfam accession or domain name for HMMER filtering.
        ec_number: Optional wild-type Enzyme Commission label (e.g. ``"2.7.11.1"``).
        pdb_path: Optional path to wild-type structure for downstream folding metrics.
        category: Optional target category tag (e.g. ``"enzyme"``, ``"antibody"``).
    """

    target_id: str
    sequence: str
    locked_positions: tuple[int, ...] = ()
    pfam_id: str | None = None
    ec_number: str | None = None
    pdb_path: str | None = None
    category: str = "general"

    def __post_init__(self) -> None:
        if not self.target_id or any(ch.isspace() for ch in self.target_id):
            raise ValueError(
                "ManifoldTarget.target_id must be non-empty and contain no whitespace; "
                f"got {self.target_id!r}."
            )
        if not self.sequence:
            raise ValueError(f"Target {self.target_id!r} must have a non-empty sequence.")
        seq_len = len(self.sequence)
        for pos in self.locked_positions:
            if pos < 0 or pos >= seq_len:
                raise ValueError(
                    f"Locked position {pos} out of bounds [0, {seq_len}) for {self.target_id!r}."
                )


def _calibrated_time(target_identity: float) -> float:
    return -math.log(max(target_identity, _MIN_CALIBRATION_IDENTITY))


def _build_manifold_config(
    mode: str,
    target_identity: float,
    *,
    temperature: float,
    min_len: int,
    max_len: int,
    seed: int,
    indel_fraction: float = _DEFAULT_MODE1A_INDEL_FRACTION,
) -> EvolveConfig:
    t_cal = _calibrated_time(target_identity)
    divergence = 1.0 - target_identity
    if mode == "mode1a_sub_only":
        return EvolveConfig(
            target_t=t_cal,
            sub_budget=divergence,
            indel_budget=0.0,
            temperature=temperature,
            min_len=min_len,
            max_len=max_len,
            seed=seed,
        )
    if mode == "mode1a_sub_and_indel":
        return EvolveConfig(
            target_t=t_cal,
            sub_budget=divergence * (1.0 - indel_fraction),
            indel_budget=divergence * indel_fraction,
            temperature=temperature,
            min_len=min_len,
            max_len=max_len,
            seed=seed,
        )
    if mode == "mode1b_calibrated":
        return EvolveConfig(
            target_t=t_cal,
            temperature=temperature,
            min_len=min_len,
            max_len=max_len,
            seed=seed,
        )
    raise ValueError(f"Unknown manifold mode {mode!r}; expected one of {sorted(_VALID_MODES)}.")


def _aa_freq_vector(sequences: Sequence[str]) -> np.ndarray:
    counts = np.zeros(len(EVO_AA_ORDER), dtype=np.float64)
    for seq in sequences:
        for ch in seq:
            idx = _AA_INDEX.get(ch)
            if idx is not None:
                counts[idx] += 1.0
    total = float(counts.sum())
    if total <= 0.0:
        raise ValueError("Cannot compute AA composition JSD: zero canonical amino acids.")
    return counts / total


def _aa_composition_jsd(wt_seqs: Sequence[str], gen_seqs: Sequence[str]) -> float:
    p = _aa_freq_vector(wt_seqs)
    q = _aa_freq_vector(gen_seqs)
    m = 0.5 * (p + q)
    mask_p = p > 0.0
    mask_q = q > 0.0
    kl_p = float(np.sum(p[mask_p] * np.log2(p[mask_p] / m[mask_p])))
    kl_q = float(np.sum(q[mask_q] * np.log2(q[mask_q] / m[mask_q])))
    return max(0.0, min(1.0, 0.5 * (kl_p + kl_q)))


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return float(sum(present) / len(present))


def _resolve_pcts(target_identities: Sequence[float]) -> list[tuple[float, int]]:
    if not target_identities:
        raise ValueError("target_identities must not be empty.")
    resolved: list[tuple[float, int]] = []
    seen_pcts: dict[int, float] = {}
    for raw_id in target_identities:
        tid = float(raw_id)
        if not math.isfinite(tid) or tid <= 0.0 or tid >= 1.0:
            raise ValueError(f"target_identity values must lie in (0, 1); got {raw_id!r}.")
        pct = round(tid * 100)
        if pct in seen_pcts:
            raise ValueError(
                f"Duplicate target_id_pct={pct} from target_identities "
                f"{seen_pcts[pct]!r} and {tid!r}."
            )
        seen_pcts[pct] = tid
        resolved.append((tid, pct))
    return resolved


def run_identity_manifold_sweep(
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    targets: Sequence[ManifoldTarget],
    *,
    target_identities: Sequence[float] = DEFAULT_TARGET_IDENTITIES,
    modes: Sequence[str] = _DEFAULT_MODES,
    samples_per_target: int = 16,
    out_dir: Path | None = None,
    temperature: float = 1.0,
    indel_fraction: float = _DEFAULT_MODE1A_INDEL_FRACTION,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Sweep 30%-95% target sequence identities across controlled and calibrated modes.

    Maps each target identity ``id`` to divergence ``d = 1 - id`` and Poisson/JC time
    ``t = -ln(max(id, 0.05))``. ``mode1a_sub_only`` sets ``(sub_budget=d, indel_budget=0.0)``
    and ``mode1a_sub_and_indel`` splits ``d`` into an explicit joint budget
    ``(sub_budget=(1 - indel_fraction) * d, indel_budget=indel_fraction * d)`` so both
    Mode 1a arms stay strictly in-distribution; both enforce ``locked_positions`` while
    ``mode1b_calibrated`` remains autonomous and unconstrained (``locks_enforced=False``).

    Args:
        model: Loaded ``OplmForMaskedLM`` with ``evo_enabled=True``.
        tokenizer: Matching ``OplmTokenizerFast`` instance.
        targets: Sequence of :class:`ManifoldTarget` wild-types and metadata.
        target_identities: Sequence of target fractional identities in ``(0, 1)``.
        modes: Subset/order of ``("mode1a_sub_only", "mode1a_sub_and_indel",
            "mode1b_calibrated")``.
        samples_per_target: Number of generated variants per target per cell.
        out_dir: Optional output directory where ``fastas/wildtypes.fasta``,
            per-cell FASTAs, ``manifold_manifest.json``, and
            ``manifold_summary.json`` are written.
        temperature: Sampling temperature ``tau > 0``.
        indel_fraction: Fraction of total divergence ``1 - target_identity`` allocated to
            ``indel_budget`` under ``mode1a_sub_and_indel`` (in ``(0, 1)``; default ``0.15``).
        seed: Base RNG seed for deterministic batch sampling.
        device: Optional torch device override.

    Returns:
        Structured report containing per-mode and per-identity intrinsic metrics,
        lock enforcement flags/rates, and exported artifact paths.
    """
    if not targets:
        raise ValueError("targets must not be empty.")
    if not modes:
        raise ValueError("modes must not be empty.")
    if isinstance(samples_per_target, bool) or samples_per_target < 1:
        raise ValueError(f"samples_per_target must be >= 1; got {samples_per_target}.")
    if (
        isinstance(indel_fraction, bool)
        or not math.isfinite(indel_fraction)
        or not (0.0 < indel_fraction < 1.0)
    ):
        raise ValueError(f"indel_fraction must be finite and in (0, 1); got {indel_fraction!r}.")
    seen_target_ids: set[str] = set()
    for target in targets:
        if target.target_id in seen_target_ids:
            raise ValueError(f"Duplicate target_id {target.target_id!r} in targets.")
        seen_target_ids.add(target.target_id)
    seen_modes: set[str] = set()
    for mode in modes:
        if mode not in _VALID_MODES:
            raise ValueError(f"Unknown manifold mode {mode!r}; expected {sorted(_VALID_MODES)}.")
        if mode in seen_modes:
            raise ValueError(f"Duplicate mode {mode!r} in modes.")
        seen_modes.add(mode)

    resolved_ids = _resolve_pcts(target_identities)
    min_target_len = min(len(t.sequence) for t in targets)
    min_len = max(1, min(10, min_target_len))
    max_len = min(2046, int(getattr(model.config, "max_position_embeddings", 2048)) - 2)

    fasta_dir: Path | None = None
    wildtypes_fasta: Path | None = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fasta_dir = out_dir / "fastas"
        fasta_dir.mkdir(parents=True, exist_ok=True)
        wildtypes_fasta = fasta_dir / "wildtypes.fasta"
        wt_lines = [f">{t.target_id}\n{t.sequence}\n" for t in targets]
        wildtypes_fasta.write_text("".join(wt_lines), encoding="utf-8")

    wt_seqs = [t.sequence for t in targets]
    expanded_seqs: list[str] = []
    expanded_locks: list[tuple[int, ...]] = []
    for target in targets:
        expanded_seqs.extend([target.sequence] * samples_per_target)
        expanded_locks.extend([target.locked_positions] * samples_per_target)

    expected_counts: dict[str, dict[str, int]] = {}
    manifest_fastas: dict[str, dict[str, str]] = {}
    modes_report: dict[str, Any] = {}

    for mode_idx, mode in enumerate(modes):
        locks_enforced = mode in _LOCKED_MODES
        locked_list = expanded_locks if locks_enforced else None

        mode_violations = 0
        mode_lock_checks = 0
        mode_total_indels = 0
        by_identity: dict[str, Any] = {}
        expected_counts[mode] = {}
        manifest_fastas[mode] = {}

        cell_maes: list[float] = []
        cell_blosums: list[float | None] = []
        cell_jsds: list[float] = []
        cell_len_means: list[float] = []
        cell_len_stds: list[float] = []
        cell_divs: list[float] = []

        for id_idx, (target_id_frac, pct) in enumerate(resolved_ids):
            cell_seed = seed + mode_idx * 100_000 + id_idx * 1_000
            cfg = _build_manifold_config(
                mode,
                target_id_frac,
                temperature=temperature,
                min_len=min_len,
                max_len=max_len,
                seed=cell_seed,
                indel_fraction=indel_fraction,
            )
            results = evolve_batch(
                model,
                tokenizer,
                expanded_seqs,
                cfg,
                locked_positions_list=locked_list,
                device=device,
            )

            achieved_ids: list[float] = []
            blosum_scores: list[float] = []
            length_ratios: list[float] = []
            target_diversities: list[float] = []
            gen_seqs_all: list[str] = []
            fasta_lines: list[str] = []

            cell_violations = 0
            cell_lock_checks = 0
            cell_indels = 0

            offset = 0
            for target in targets:
                target_results = results[offset : offset + samples_per_target]
                offset += samples_per_target
                wt_seq = target.sequence
                wt_len = len(wt_seq)

                target_seqs: list[str] = []
                for sample_idx, res in enumerate(target_results):
                    target_seqs.append(res.sequence)
                    gen_seqs_all.append(res.sequence)
                    cell_indels += res.n_ins + res.n_del
                    length_ratios.append(len(res.sequence) / wt_len)

                    subs, dels, ins = extract_variant_edits(wt_seq, res.sequence)
                    n_del_res = sum(len(seg) for _, seg in dels)
                    n_ins_res = sum(len(seg) for _, seg in ins)
                    n_match = wt_len - len(subs) - n_del_res
                    aln_len = wt_len + n_ins_res
                    achieved_id = n_match / aln_len if aln_len > 0 else 1.0
                    achieved_ids.append(achieved_id)

                    for _, wt_aa, mut_aa in subs:
                        score = _BLOSUM62.get((wt_aa, mut_aa))
                        if score is not None:
                            blosum_scores.append(float(score))

                    if locks_enforced:
                        v_cnt, c_cnt = _count_lock_violations(wt_seq, target.locked_positions, res)
                        cell_violations += v_cnt
                        cell_lock_checks += c_cnt

                    if fasta_dir is not None:
                        header = (
                            f">{target.target_id}|mode={mode}|target_id_pct={pct}"
                            f"|sample={sample_idx}"
                        )
                        fasta_lines.append(f"{header}\n{res.sequence}\n")

                target_diversities.append(_mean_pairwise_diversity(target_seqs))

            pct_key = str(pct)
            n_cell_samples = len(gen_seqs_all)
            expected_counts[mode][pct_key] = n_cell_samples

            fasta_path: Path | None = None
            if fasta_dir is not None:
                fasta_path = fasta_dir / f"{_safe_filename(mode)}_id{pct}.fasta"
                fasta_path.write_text("".join(fasta_lines), encoding="utf-8")
                manifest_fastas[mode][pct_key] = str(fasta_path)

            id_arr = np.asarray(achieved_ids, dtype=np.float64)
            len_arr = np.asarray(length_ratios, dtype=np.float64)
            identity_mae = float(np.mean(np.abs(id_arr - target_id_frac)))
            mean_blosum = float(sum(blosum_scores) / len(blosum_scores)) if blosum_scores else None
            aa_jsd = _aa_composition_jsd(wt_seqs, gen_seqs_all)
            len_mean = float(np.mean(len_arr))
            len_std = float(np.std(len_arr))
            intra_div = float(sum(target_diversities) / len(target_diversities))

            cell_lock_rate: float | None = (
                float(cell_violations / cell_lock_checks) if cell_lock_checks > 0 else 0.0
            )
            if not locks_enforced:
                cell_lock_rate = None

            by_identity[pct_key] = {
                "target_identity": target_id_frac,
                "target_id_pct": pct,
                "calibrated_time": cfg.target_t,
                "n_samples": n_cell_samples,
                "mean_achieved_identity": float(np.mean(id_arr)),
                "std_achieved_identity": float(np.std(id_arr)),
                "identity_mae": identity_mae,
                "mean_blosum62": mean_blosum,
                "aa_composition_jsd": aa_jsd,
                "length_ratio_mean": len_mean,
                "length_ratio_std": len_std,
                "intra_library_diversity": intra_div,
                "total_indels": cell_indels,
                "locks_enforced": locks_enforced,
                "lock_violation_rate": cell_lock_rate,
                "n_lock_violations": cell_violations if locks_enforced else None,
                "n_lock_checks": cell_lock_checks if locks_enforced else None,
                "fasta_path": str(fasta_path) if fasta_path is not None else None,
            }

            mode_violations += cell_violations
            mode_lock_checks += cell_lock_checks
            mode_total_indels += cell_indels
            cell_maes.append(identity_mae)
            cell_blosums.append(mean_blosum)
            cell_jsds.append(aa_jsd)
            cell_len_means.append(len_mean)
            cell_len_stds.append(len_std)
            cell_divs.append(intra_div)

        mode_lock_rate: float | None = (
            float(mode_violations / mode_lock_checks) if mode_lock_checks > 0 else 0.0
        )
        if not locks_enforced:
            mode_lock_rate = None

        modes_report[mode] = {
            "locks_enforced": locks_enforced,
            "lock_violation_rate": mode_lock_rate,
            "n_lock_violations": mode_violations if locks_enforced else None,
            "n_lock_checks": mode_lock_checks if locks_enforced else None,
            "total_indels": mode_total_indels,
            "identity_mae": float(sum(cell_maes) / len(cell_maes)),
            "mean_blosum62": _mean_or_none(cell_blosums),
            "aa_composition_jsd": float(sum(cell_jsds) / len(cell_jsds)),
            "length_ratio_mean": float(sum(cell_len_means) / len(cell_len_means)),
            "length_ratio_std": float(sum(cell_len_stds) / len(cell_len_stds)),
            "intra_library_diversity": float(sum(cell_divs) / len(cell_divs)),
            "n_samples": len(targets) * samples_per_target * len(resolved_ids),
            "by_identity": by_identity,
        }

    manifest_path: Path | None = None
    summary_path: Path | None = None
    if out_dir is not None:
        manifest_path = out_dir / "manifold_manifest.json"
        summary_path = out_dir / "manifold_summary.json"
        manifest_payload: dict[str, Any] = {
            "target_identities": [tid for tid, _ in resolved_ids],
            "target_id_pcts": [pct for _, pct in resolved_ids],
            "modes": list(modes),
            "mode1a_indel_fraction": float(indel_fraction),
            "samples_per_target": samples_per_target,
            "wildtypes_fasta": str(wildtypes_fasta),
            "fastas": manifest_fastas,
            "expected_counts": expected_counts,
            "targets": [
                {
                    "target_id": t.target_id,
                    "pfam_id": t.pfam_id,
                    "ec_number": t.ec_number,
                    "wt_seq_len": len(t.sequence),
                    "locked_positions": list(t.locked_positions),
                    "pdb_path": t.pdb_path,
                    "category": t.category,
                }
                for t in targets
            ],
            "summary_path": str(summary_path),
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    report: dict[str, Any] = {
        "target_identities": [tid for tid, _ in resolved_ids],
        "target_id_pcts": [pct for _, pct in resolved_ids],
        "mode1a_indel_fraction": float(indel_fraction),
        "samples_per_target": samples_per_target,
        "n_targets": len(targets),
        "modes": modes_report,
        "manifest_path": str(manifest_path) if manifest_path is not None else None,
        "summary_path": str(summary_path) if summary_path is not None else None,
    }
    if summary_path is not None:
        summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _parse_manifold_header(seq_id: str) -> tuple[str, str, int, int] | None:
    token = seq_id.strip().lstrip(">").split(None, 1)[0] if seq_id.strip() else ""
    if not token or "|" not in token:
        return None
    parts = token.split("|")
    meta_idx = next(
        (idx for idx, part in enumerate(parts) if part.startswith("mode=")),
        None,
    )
    if meta_idx is None or meta_idx == 0:
        return None
    target_id = "|".join(parts[:meta_idx]).strip()
    kv: dict[str, str] = {}
    for part in parts[meta_idx:]:
        if "=" not in part:
            return None
        key, val = part.split("=", 1)
        kv[key.strip()] = val.strip()
    mode = kv.get("mode", "")
    pct_str = kv.get("target_id_pct")
    sample_str = kv.get("sample")
    if not target_id or not mode or pct_str is None or sample_str is None:
        return None
    try:
        pct = int(pct_str)
        sample_idx = int(sample_str)
    except ValueError:
        return None
    return target_id, mode, pct, sample_idx


def _normalize_pfam(value: str) -> str:
    cleaned = value.strip()
    match = _PFAM_ACC_RE.match(cleaned)
    if match is not None:
        return match.group(1).upper()
    return cleaned.lower()


def _matches_expected_pfam(
    expected_pfam: str,
    target_name: str,
    target_acc: str,
) -> bool:
    exp_norm = _normalize_pfam(expected_pfam)
    if target_acc and target_acc != "-" and _normalize_pfam(target_acc) == exp_norm:
        return True
    return _normalize_pfam(target_name) == exp_norm


def _resolve_denominator_source(
    cells_sources: Sequence[str],
    fallback: str,
) -> str:
    unique = set(cells_sources)
    if not unique:
        return "manifest" if fallback == "manifest_present" else fallback
    if len(unique) == 1:
        return next(iter(unique))
    return "mixed"


def _resolve_hmmer_row_roles(
    fields: Sequence[str],
    known_targets: set[str],
) -> tuple[str, str, str, tuple[str, str, int, int] | None]:
    """Return ``(seq_id, hmm_name, hmm_acc, parsed_header)`` for hmmsearch or hmmscan rows."""
    col0, col1, col2, col3 = fields[0], fields[1], fields[2], fields[3]
    col0_hdr = _parse_manifold_header(col0)
    col2_hdr = _parse_manifold_header(col2)
    if col0_hdr is not None and col2_hdr is None:
        return col0, col2, col3, col0_hdr
    if col2_hdr is not None and col0_hdr is None:
        return col2, col0, col1, col2_hdr

    col0_is_target = col0.lstrip(">") in known_targets
    col2_is_target = col2.lstrip(">") in known_targets
    if col0_is_target and not col2_is_target:
        return col0, col2, col3, col0_hdr
    if col2_is_target and not col0_is_target:
        return col2, col0, col1, col2_hdr

    col1_is_pfam = bool(_PFAM_ACC_RE.match(col1))
    col3_is_pfam = bool(_PFAM_ACC_RE.match(col3))
    if col3_is_pfam and not col1_is_pfam:
        return col0, col2, col3, col0_hdr
    if col1_is_pfam and not col3_is_pfam:
        return col2, col0, col1, col2_hdr

    if col1 == "-" and col3 != "-":
        return col0, col2, col3, col0_hdr
    return col2, col0, col1, col2_hdr


def parse_hmmer_tblout(
    tblout_path: Path,
    *,
    expected_counts: Mapping[tuple[str, int], int] | None = None,
    target_pfams: Mapping[str, str] | None = None,
    wt_scores: Mapping[str, float] | None = None,
    evalue_threshold: float = 1e-5,
) -> dict[str, Any]:
    """Parse a HMMER3 ``--tblout`` file into per-``(mode, target_id_pct)`` retention metrics.

    Supports both ``hmmsearch --tblout`` (protein sequence in column 0, HMM name/accession
    in columns 2–3) and ``hmmscan --tblout`` (HMM name/accession in columns 0–1, protein
    sequence in column 2) via per-row column-order detection.

    When ``wt_scores`` is omitted (``None``), wild-type bitscores are auto-extracted
    from plain ``target_id`` rows in ``tblout_path``. When ``target_pfams`` specifies
    an expected Pfam accession/name for a target, only matching domain hits are kept
    (ignoring ``.version`` suffixes on ``PFxxxxx.xx`` accessions).

    Raises:
        ValueError: If a non-comment line is malformed, numeric fields are non-finite,
            or observed hits exceed ``expected_counts`` for any cell.
    """
    if not math.isfinite(evalue_threshold) or evalue_threshold < 0.0:
        raise ValueError(f"evalue_threshold must be finite and >= 0; got {evalue_threshold}.")

    known_targets: set[str] = set()
    if target_pfams is not None:
        known_targets.update(str(k) for k in target_pfams)
    if wt_scores is not None:
        known_targets.update(str(k) for k in wt_scores)

    best_wt: dict[str, tuple[float, float]] = {}
    best_variants: dict[tuple[str, int], dict[str, tuple[str, float, float]]] = {}

    for line_no, raw_line in enumerate(
        tblout_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 6:
            raise ValueError(
                f"Malformed HMMER tblout row at {tblout_path}:{line_no}: "
                f"expected >= 6 columns, got {len(fields)}."
            )
        try:
            evalue = float(fields[4])
            bitscore = float(fields[5])
        except ValueError as exc:
            raise ValueError(
                f"Non-numeric E-value or bitscore at {tblout_path}:{line_no}."
            ) from exc
        if not (math.isfinite(evalue) and math.isfinite(bitscore)):
            raise ValueError(f"Non-finite E-value or bitscore at {tblout_path}:{line_no}.")
        if evalue > evalue_threshold:
            continue

        query_name, target_name, target_acc, parsed_hdr = _resolve_hmmer_row_roles(
            fields, known_targets
        )
        if parsed_hdr is None:
            wt_id = query_name.strip().lstrip(">")
            exp_pfam = target_pfams.get(wt_id) if target_pfams is not None else None
            if exp_pfam and not _matches_expected_pfam(exp_pfam, target_name, target_acc):
                continue
            prev_wt = best_wt.get(wt_id)
            if prev_wt is None or (bitscore, -evalue) > prev_wt:
                best_wt[wt_id] = (bitscore, -evalue)
            continue

        target_id, mode, pct, _sample_idx = parsed_hdr
        exp_pfam = target_pfams.get(target_id) if target_pfams is not None else None
        if exp_pfam and not _matches_expected_pfam(exp_pfam, target_name, target_acc):
            continue

        cell_hits = best_variants.setdefault((mode, pct), {})
        prev_hit = cell_hits.get(query_name)
        if prev_hit is None or (bitscore, -evalue) > (prev_hit[1], prev_hit[2]):
            cell_hits[query_name] = (target_id, bitscore, -evalue)

    if wt_scores is None:
        resolved_wt_scores = {tid: score for tid, (score, _) in best_wt.items()}
    else:
        resolved_wt_scores = {str(k): float(v) for k, v in wt_scores.items()}

    all_cells = sorted(
        set(best_variants.keys()) | set(expected_counts.keys() if expected_counts else ())
    )
    by_mode: dict[str, dict[str, Any]] = {}
    cell_sources: list[str] = []
    hit_rates: list[float] = []
    ratio_hits_cells: list[float | None] = []
    ratio_all_cells: list[float | None] = []

    for mode, pct in all_cells:
        cell_hits = best_variants.get((mode, pct), {})
        n_hits = len(cell_hits)
        if expected_counts is not None and (mode, pct) in expected_counts:
            n_expected = int(expected_counts[(mode, pct)])
            if n_expected < 0:
                raise ValueError(
                    f"expected_counts[({mode!r}, {pct})] must be >= 0; got {n_expected}."
                )
            if n_hits > n_expected:
                raise ValueError(
                    f"Observed HMMER hits ({n_hits}) exceed expected_counts ({n_expected}) "
                    f"for ({mode!r}, {pct})."
                )
            denom_source = "manifest"
        else:
            n_expected = n_hits
            denom_source = "observed_hits"

        hit_ratios: list[float] = []
        for target_id, bitscore, _ in cell_hits.values():
            wt_score = resolved_wt_scores.get(target_id)
            if wt_score is not None and math.isfinite(wt_score) and wt_score > 0.0:
                hit_ratios.append(bitscore / wt_score)

        n_misses = max(0, n_expected - n_hits)
        ratio_hits = float(sum(hit_ratios) / len(hit_ratios)) if hit_ratios else None
        if hit_ratios or (n_misses > 0 and resolved_wt_scores):
            ratio_all: float | None = float(sum(hit_ratios) / (len(hit_ratios) + n_misses))
        else:
            ratio_all = None

        hit_rate = float(n_hits / n_expected) if n_expected > 0 else 0.0
        by_mode.setdefault(mode, {})[str(pct)] = {
            "n_expected": n_expected,
            "n_hits": n_hits,
            "n_wt_scored_hits": len(hit_ratios),
            "denominator_source": denom_source,
            "hmmer_hit_rate": hit_rate,
            "hmmer_bitscore_ratio_hits": ratio_hits,
            "hmmer_bitscore_ratio_all": ratio_all,
        }
        cell_sources.append(denom_source)
        hit_rates.append(hit_rate)
        ratio_hits_cells.append(ratio_hits)
        ratio_all_cells.append(ratio_all)

    fallback = "manifest_present" if expected_counts is not None else "observed_hits"
    return {
        "evalue_threshold": evalue_threshold,
        "denominator_source": _resolve_denominator_source(cell_sources, fallback),
        "n_wt_scores": len(resolved_wt_scores),
        "overall": {
            "hmmer_hit_rate": float(sum(hit_rates) / len(hit_rates)) if hit_rates else None,
            "hmmer_bitscore_ratio_hits": _mean_or_none(ratio_hits_cells),
            "hmmer_bitscore_ratio_all": _mean_or_none(ratio_all_cells),
        },
        "by_mode": by_mode,
    }


def _normalize_ec(raw: str) -> str:
    cleaned = raw.strip().split("/", 1)[0].strip()
    if cleaned.upper().startswith("EC:"):
        cleaned = cleaned[3:].strip()
    return cleaned


def _ec3(ec: str) -> str:
    parts = ec.split(".")
    return ".".join(parts[:3]) if len(parts) >= 3 else ec


def _parse_clean_token_entry(raw_tok: str) -> tuple[float | None, str] | None:
    tok = raw_tok.strip()
    if not tok:
        return None
    dist: float | None = None
    if "/" in tok:
        _, dist_str = tok.rsplit("/", 1)
        try:
            cand = float(dist_str.strip())
            if math.isfinite(cand):
                dist = cand
        except ValueError:
            dist = None
    ec_val = _normalize_ec(tok)
    if not ec_val:
        return None
    return dist, ec_val


def _finalize_clean_predictions(entries: Sequence[tuple[float | None, str]]) -> list[str]:
    if not entries:
        return []
    ordered = list(entries)
    if all(dist is not None for dist, _ in ordered):
        ordered.sort(key=lambda item: float(item[0]) if item[0] is not None else float("inf"))
    deduped: list[str] = []
    seen: set[str] = set()
    for _, ec_val in ordered:
        if ec_val not in seen:
            seen.add(ec_val)
            deduped.append(ec_val)
    return deduped


def parse_clean_ec_predictions(
    csv_path: Path,
    *,
    target_ecs: Mapping[str, str],
    expected_counts: Mapping[tuple[str, int], int] | None = None,
) -> dict[str, Any]:
    """Parse CLEAN EC predictions in headerless variable-width or headered tabular CSV format.

    Computes ``clean_ec4_top1_retention``, ``clean_ec3_top1_retention``, and
    ``clean_ec4_any_retention`` over ``expected_counts`` when provided (unpredicted
    sequences count as non-matches).
    """
    norm_target_ecs = {str(k): _normalize_ec(str(v)) for k, v in target_ecs.items()}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]

    raw_entries_by_query: dict[str, list[tuple[float | None, str]]] = {}
    if rows:
        first_norm = [cell.strip().lower() for cell in rows[0]]
        id_idx = next((first_norm.index(c) for c in _CLEAN_ID_COLS if c in first_norm), None)
        ec_idx = next((first_norm.index(c) for c in _CLEAN_EC_COLS if c in first_norm), None)
        dist_idx = next((first_norm.index(c) for c in _CLEAN_DIST_COLS if c in first_norm), None)
        is_headered = id_idx is not None and ec_idx is not None
        if is_headered:
            assert id_idx is not None and ec_idx is not None
            for row in rows[1:]:
                if max(id_idx, ec_idx) >= len(row):
                    continue
                seq_id = row[id_idx].strip()
                if not seq_id:
                    continue
                row_dist: float | None = None
                if dist_idx is not None and dist_idx < len(row):
                    row_dist = _parse_optional_float(
                        row[dist_idx], field_name="distance", source=csv_path
                    )
                raw_ec_field = row[ec_idx].strip()
                tokens = [t for seg in raw_ec_field.split(";") for t in seg.split(",")]
                bucket = raw_entries_by_query.setdefault(seq_id, [])
                for tok in tokens:
                    parsed_tok = _parse_clean_token_entry(tok)
                    if parsed_tok is None:
                        continue
                    tok_dist, ec_val = parsed_tok
                    bucket.append((tok_dist if tok_dist is not None else row_dist, ec_val))
        else:
            for row in rows:
                seq_id = row[0].strip()
                if not seq_id:
                    continue
                parsed_row: list[tuple[float | None, str]] = []
                for tok in row[1:]:
                    parsed_tok = _parse_clean_token_entry(tok)
                    if parsed_tok is not None:
                        parsed_row.append(parsed_tok)
                raw_entries_by_query[seq_id] = parsed_row

    preds_by_query = {
        seq_id: _finalize_clean_predictions(entries)
        for seq_id, entries in raw_entries_by_query.items()
    }

    cell_records: dict[tuple[str, int], list[tuple[str, list[str]]]] = {}
    n_skipped_no_target_ec = 0
    for seq_id, preds in preds_by_query.items():
        parsed_hdr = _parse_manifold_header(seq_id)
        if parsed_hdr is None:
            continue
        target_id, mode, pct, _sample_idx = parsed_hdr
        if target_id not in norm_target_ecs:
            n_skipped_no_target_ec += 1
            continue
        cell_records.setdefault((mode, pct), []).append((target_id, preds))

    all_cells = sorted(
        set(cell_records.keys()) | set(expected_counts.keys() if expected_counts else ())
    )
    by_mode: dict[str, dict[str, Any]] = {}
    cell_sources: list[str] = []
    ec4_top1_list: list[float] = []
    ec3_top1_list: list[float] = []
    ec4_any_list: list[float] = []

    for mode, pct in all_cells:
        recs = cell_records.get((mode, pct), [])
        n_observed = len(recs)
        if expected_counts is not None and (mode, pct) in expected_counts:
            n_expected = int(expected_counts[(mode, pct)])
            if n_expected < 0:
                raise ValueError(
                    f"expected_counts[({mode!r}, {pct})] must be >= 0; got {n_expected}."
                )
            if n_observed > n_expected:
                raise ValueError(
                    f"Observed CLEAN predictions ({n_observed}) exceed expected_counts "
                    f"({n_expected}) for ({mode!r}, {pct})."
                )
            denom_source = "manifest"
        else:
            n_expected = n_observed
            denom_source = "observed"

        ec4_top1 = 0
        ec3_top1 = 0
        ec4_any = 0
        for target_id, preds in recs:
            true_ec4 = norm_target_ecs[target_id]
            true_ec3 = _ec3(true_ec4)
            if preds:
                top1 = preds[0]
                if top1 == true_ec4:
                    ec4_top1 += 1
                if (
                    len(true_ec4.split(".")) >= 3
                    and len(top1.split(".")) >= 3
                    and _ec3(top1) == true_ec3
                ):
                    ec3_top1 += 1
                if true_ec4 in preds:
                    ec4_any += 1

        r_ec4_top1 = float(ec4_top1 / n_expected) if n_expected > 0 else 0.0
        r_ec3_top1 = float(ec3_top1 / n_expected) if n_expected > 0 else 0.0
        r_ec4_any = float(ec4_any / n_expected) if n_expected > 0 else 0.0

        by_mode.setdefault(mode, {})[str(pct)] = {
            "n_expected": n_expected,
            "n_observed": n_observed,
            "denominator_source": denom_source,
            "clean_ec4_top1_retention": r_ec4_top1,
            "clean_ec3_top1_retention": r_ec3_top1,
            "clean_ec4_any_retention": r_ec4_any,
        }
        cell_sources.append(denom_source)
        ec4_top1_list.append(r_ec4_top1)
        ec3_top1_list.append(r_ec3_top1)
        ec4_any_list.append(r_ec4_any)

    fallback = "manifest_present" if expected_counts is not None else "observed"
    return {
        "denominator_source": _resolve_denominator_source(cell_sources, fallback),
        "n_skipped_no_target_ec": n_skipped_no_target_ec,
        "overall": {
            "clean_ec4_top1_retention": (
                float(sum(ec4_top1_list) / len(ec4_top1_list)) if ec4_top1_list else None
            ),
            "clean_ec3_top1_retention": (
                float(sum(ec3_top1_list) / len(ec3_top1_list)) if ec3_top1_list else None
            ),
            "clean_ec4_any_retention": (
                float(sum(ec4_any_list) / len(ec4_any_list)) if ec4_any_list else None
            ),
        },
        "by_mode": by_mode,
    }


def _parse_optional_float(value: Any, *, field_name: str, source: Path) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Invalid boolean for {field_name!r} in {source}.")
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    text = str(value).strip()
    if text.lower() in _MISSING_TOKENS:
        return None
    try:
        fval = float(text)
    except ValueError as exc:
        raise ValueError(f"Non-numeric value {value!r} for {field_name!r} in {source}.") from exc
    return fval if math.isfinite(fval) else None


def _load_fold_records(path: Path) -> list[tuple[str, dict[str, float | None]]]:
    suffix = path.suffix.lower()
    records: list[tuple[str, dict[str, float | None]]] = []

    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("sequences"), list):
            for entry in payload["sequences"]:
                if not isinstance(entry, dict):
                    raise ValueError(f"Expected dict entries in 'sequences' of {path}.")
                seq_id = next(
                    (str(entry[k]).strip() for k in _FOLD_ID_COLS if k in entry and entry[k]),
                    "",
                )
                if not seq_id:
                    raise ValueError(f"Missing sequence id field in {path}: {entry!r}.")
                raw_ddg = entry.get("ddg")
                if raw_ddg is None:
                    raw_ddg = entry.get("foldx_ddg")
                records.append(
                    (
                        seq_id,
                        {
                            "plddt": _parse_optional_float(
                                entry.get("plddt"), field_name="plddt", source=path
                            ),
                            "tm_score": _parse_optional_float(
                                entry.get("tm_score"), field_name="tm_score", source=path
                            ),
                            "rmsd": _parse_optional_float(
                                entry.get("rmsd"), field_name="rmsd", source=path
                            ),
                            "ddg": _parse_optional_float(raw_ddg, field_name="ddg", source=path),
                        },
                    )
                )
            return records
        if isinstance(payload, dict):
            for seq_id, entry in payload.items():
                if not isinstance(entry, dict):
                    raise ValueError(
                        f"Expected dict value for key {seq_id!r} in fold metrics JSON {path}."
                    )
                raw_ddg = entry.get("ddg")
                if raw_ddg is None:
                    raw_ddg = entry.get("foldx_ddg")
                records.append(
                    (
                        str(seq_id).strip(),
                        {
                            "plddt": _parse_optional_float(
                                entry.get("plddt"), field_name="plddt", source=path
                            ),
                            "tm_score": _parse_optional_float(
                                entry.get("tm_score"), field_name="tm_score", source=path
                            ),
                            "rmsd": _parse_optional_float(
                                entry.get("rmsd"), field_name="rmsd", source=path
                            ),
                            "ddg": _parse_optional_float(raw_ddg, field_name="ddg", source=path),
                        },
                    )
                )
            return records
        raise ValueError(
            f"Unsupported fold metrics JSON layout in {path}; expected "
            "{'sequences': [...]} or {seq_id: {...}}."
        )

    delimiter = "\t" if suffix == ".tsv" else ","
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None:
            return []
        field_map = {name.strip().lower(): name for name in reader.fieldnames}
        id_col = next((field_map[c] for c in _FOLD_ID_COLS if c in field_map), None)
        if id_col is None:
            raise ValueError(
                f"Fold metrics table {path} must contain one of ID columns {_FOLD_ID_COLS}."
            )
        plddt_col = field_map.get("plddt")
        tm_col = field_map.get("tm_score")
        rmsd_col = field_map.get("rmsd")
        ddg_col = field_map.get("ddg", field_map.get("foldx_ddg"))
        for row in reader:
            seq_id = (row.get(id_col) or "").strip()
            if not seq_id:
                continue
            records.append(
                (
                    seq_id,
                    {
                        "plddt": (
                            _parse_optional_float(
                                row.get(plddt_col), field_name="plddt", source=path
                            )
                            if plddt_col is not None
                            else None
                        ),
                        "tm_score": (
                            _parse_optional_float(
                                row.get(tm_col), field_name="tm_score", source=path
                            )
                            if tm_col is not None
                            else None
                        ),
                        "rmsd": (
                            _parse_optional_float(row.get(rmsd_col), field_name="rmsd", source=path)
                            if rmsd_col is not None
                            else None
                        ),
                        "ddg": (
                            _parse_optional_float(row.get(ddg_col), field_name="ddg", source=path)
                            if ddg_col is not None
                            else None
                        ),
                    },
                )
            )
    return records


def parse_fold_stability_metrics(
    json_or_csv_path: Path,
    *,
    expected_counts: Mapping[tuple[str, int], int] | None = None,
    plddt_threshold: float = 70.0,
    tm_threshold: float = 0.7,
) -> dict[str, Any]:
    """Parse per-sequence folding/stability metrics from JSON or CSV/TSV.

    Groups structured manifold records into per-``(mode, target_id_pct)`` summaries:
    ``mean_plddt``, ``mean_tm_score``, ``mean_rmsd``, ``mean_ddg``, and
    ``foldability_rate`` (counting missing sequences as non-foldable when
    ``expected_counts`` is provided).
    """
    records = _load_fold_records(json_or_csv_path)
    dedup_records: dict[str, tuple[tuple[str, str, int, int], dict[str, float | None]]] = {}
    for seq_id, metrics in records:
        parsed_hdr = _parse_manifold_header(seq_id)
        if parsed_hdr is None:
            continue
        norm_id = seq_id.strip().lstrip(">").split(None, 1)[0]
        dedup_records[norm_id] = (parsed_hdr, metrics)

    cell_records: dict[tuple[str, int], list[dict[str, float | None]]] = {}
    for (_target_id, mode, pct, _sample_idx), metrics in dedup_records.values():
        cell_records.setdefault((mode, pct), []).append(metrics)

    all_cells = sorted(
        set(cell_records.keys()) | set(expected_counts.keys() if expected_counts else ())
    )
    by_mode: dict[str, dict[str, Any]] = {}
    cell_sources: list[str] = []
    plddt_means: list[float | None] = []
    tm_means: list[float | None] = []
    ddg_means: list[float | None] = []
    fold_rates: list[float | None] = []

    for mode, pct in all_cells:
        recs = cell_records.get((mode, pct), [])
        n_observed = len(recs)
        if expected_counts is not None and (mode, pct) in expected_counts:
            n_expected = int(expected_counts[(mode, pct)])
            if n_expected < 0:
                raise ValueError(
                    f"expected_counts[({mode!r}, {pct})] must be >= 0; got {n_expected}."
                )
            if n_observed > n_expected:
                raise ValueError(
                    f"Observed fold records ({n_observed}) exceed expected_counts "
                    f"({n_expected}) for ({mode!r}, {pct})."
                )
            denom_source = "manifest"
        else:
            n_expected = n_observed
            denom_source = "observed"

        plddts = [r["plddt"] for r in recs]
        tms = [r["tm_score"] for r in recs]
        rmsds = [r["rmsd"] for r in recs]
        ddgs = [r["ddg"] for r in recs]

        has_any_plddt = any(v is not None for v in plddts)
        foldable_count = sum(
            1
            for r in recs
            if r["plddt"] is not None
            and r["plddt"] >= plddt_threshold
            and (r["tm_score"] is None or r["tm_score"] >= tm_threshold)
        )
        fold_rate: float | None
        if n_expected == 0 or (n_observed > 0 and not has_any_plddt):
            fold_rate = None
        else:
            fold_rate = float(foldable_count / n_expected)

        mean_plddt = _mean_or_none(plddts)
        mean_tm = _mean_or_none(tms)
        mean_rmsd = _mean_or_none(rmsds)
        mean_ddg = _mean_or_none(ddgs)

        by_mode.setdefault(mode, {})[str(pct)] = {
            "n_expected": n_expected,
            "n_observed": n_observed,
            "denominator_source": denom_source,
            "mean_plddt": mean_plddt,
            "mean_tm_score": mean_tm,
            "mean_rmsd": mean_rmsd,
            "mean_ddg": mean_ddg,
            "foldability_rate": fold_rate,
        }
        cell_sources.append(denom_source)
        plddt_means.append(mean_plddt)
        tm_means.append(mean_tm)
        ddg_means.append(mean_ddg)
        fold_rates.append(fold_rate)

    fallback = "manifest_present" if expected_counts is not None else "observed"
    return {
        "plddt_threshold": plddt_threshold,
        "tm_threshold": tm_threshold,
        "denominator_source": _resolve_denominator_source(cell_sources, fallback),
        "overall": {
            "mean_plddt": _mean_or_none(plddt_means),
            "mean_tm_score": _mean_or_none(tm_means),
            "mean_ddg": _mean_or_none(ddg_means),
            "foldability_rate": _mean_or_none(fold_rates),
        },
        "by_mode": by_mode,
    }


def _load_targets_json(path: Path) -> list[ManifoldTarget]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["targets"] if isinstance(payload, dict) and "targets" in payload else payload
    if not isinstance(rows, list):
        raise ValueError(f"Expected list of target dicts in {path}.")
    targets: list[ManifoldTarget] = []
    for row in rows:
        pfam_raw = row.get("pfam_id")
        ec_raw = row.get("ec_number")
        pdb_raw = row.get("pdb_path")
        targets.append(
            ManifoldTarget(
                target_id=str(row["target_id"]),
                sequence=str(row["sequence"]),
                locked_positions=tuple(int(i) for i in row.get("locked_positions", ())),
                pfam_id=str(pfam_raw) if pfam_raw is not None else None,
                ec_number=str(ec_raw) if ec_raw is not None else None,
                pdb_path=str(pdb_raw) if pdb_raw is not None else None,
                category=str(row.get("category", "general")),
            )
        )
    return targets


def _load_manifest(
    manifest_path: Path,
) -> tuple[dict[tuple[str, int], int], dict[str, str], dict[str, str], dict[tuple[str, int], int]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in manifest {manifest_path}.")

    raw_expected = payload.get("expected_counts")
    if not isinstance(raw_expected, dict):
        raise ValueError(f"Manifest {manifest_path} is missing dict field 'expected_counts'.")

    expected_counts: dict[tuple[str, int], int] = {}
    for mode, pct_map in raw_expected.items():
        if not isinstance(pct_map, dict):
            raise ValueError(f"Expected nested dict expected_counts[{mode!r}] in {manifest_path}.")
        for pct_key, count in pct_map.items():
            expected_counts[(str(mode), int(pct_key))] = int(count)

    targets_raw = payload.get("targets", [])
    if not isinstance(targets_raw, list):
        raise ValueError(f"Manifest {manifest_path} field 'targets' must be a list.")

    target_pfams: dict[str, str] = {}
    target_ecs: dict[str, str] = {}
    for row in targets_raw:
        if not isinstance(row, dict) or "target_id" not in row:
            raise ValueError(f"Malformed target entry in manifest {manifest_path}: {row!r}.")
        tid = str(row["target_id"])
        if row.get("pfam_id"):
            target_pfams[tid] = str(row["pfam_id"])
        if row.get("ec_number"):
            target_ecs[tid] = str(row["ec_number"])

    samples_per_target = payload.get("samples_per_target")
    if target_ecs and len(target_ecs) < len(targets_raw):
        if isinstance(samples_per_target, int) and not isinstance(samples_per_target, bool):
            ec_expected_counts = {
                key: len(target_ecs) * samples_per_target for key in expected_counts
            }
        else:
            ec_expected_counts = {
                key: round(val * len(target_ecs) / len(targets_raw))
                for key, val in expected_counts.items()
            }
    else:
        ec_expected_counts = dict(expected_counts)

    return expected_counts, target_pfams, target_ecs, ec_expected_counts


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.evo_eval.manifold",
        description="Run MuseDrift identity-controlled manifold sweeps and parse oracle outputs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sweep_p = sub.add_parser("sweep", help="Generate identity-controlled manifold libraries.")
    sweep_p.add_argument("--checkpoint", type=Path, required=True, help="HF checkpoint directory.")
    sweep_p.add_argument("--targets-json", type=Path, required=True, help="Targets JSON manifest.")
    sweep_p.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    sweep_p.add_argument(
        "--target-identities",
        type=str,
        default=",".join(f"{x:.2f}" for x in DEFAULT_TARGET_IDENTITIES),
        help="Comma-separated target fractional identities in (0, 1).",
    )
    sweep_p.add_argument(
        "--modes",
        type=str,
        default=",".join(_DEFAULT_MODES),
        help="Comma-separated generation modes.",
    )
    sweep_p.add_argument("--samples-per-target", type=int, default=16)
    sweep_p.add_argument("--temperature", type=float, default=1.0)
    sweep_p.add_argument(
        "--indel-fraction",
        type=float,
        default=_DEFAULT_MODE1A_INDEL_FRACTION,
        help="Indel share of total divergence (1 - id) for mode1a_sub_and_indel (in (0, 1)).",
    )
    sweep_p.add_argument("--seed", type=int, default=42)
    sweep_p.add_argument("--device", type=str, default=None)

    parse_p = sub.add_parser(
        "parse-oracles",
        help="Parse HMMER, CLEAN, and folding/stability oracle outputs using a manifold manifest.",
    )
    parse_p.add_argument("--manifest", type=Path, required=True, help="manifold_manifest.json.")
    parse_p.add_argument("--out-json", type=Path, required=True, help="Output oracle JSON path.")
    parse_p.add_argument("--hmmer-tblout", type=Path, default=None)
    parse_p.add_argument("--clean-csv", type=Path, default=None)
    parse_p.add_argument("--fold-metrics", type=Path, default=None)
    parse_p.add_argument("--evalue-threshold", type=float, default=1e-5)
    parse_p.add_argument("--plddt-threshold", type=float, default=70.0)
    parse_p.add_argument("--tm-threshold", type=float, default=0.7)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for manifold sweep generation and oracle output parsing."""
    args = _build_arg_parser().parse_args(argv)
    if args.command == "sweep":
        resolved_device = (
            torch.device(args.device)
            if args.device
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        model = OplmForMaskedLM.from_pretrained(str(args.checkpoint)).to(resolved_device).eval()
        tokenizer = get_tokenizer()
        targets = _load_targets_json(args.targets_json)
        target_ids = tuple(
            float(tok.strip()) for tok in args.target_identities.split(",") if tok.strip()
        )
        modes = tuple(tok.strip() for tok in args.modes.split(",") if tok.strip())
        run_identity_manifold_sweep(
            model,
            tokenizer,
            targets,
            target_identities=target_ids,
            modes=modes,
            samples_per_target=args.samples_per_target,
            out_dir=args.out_dir,
            temperature=args.temperature,
            indel_fraction=args.indel_fraction,
            seed=args.seed,
            device=resolved_device,
        )
        return 0

    if args.command == "parse-oracles":
        expected_counts, target_pfams, target_ecs, ec_expected_counts = _load_manifest(
            args.manifest
        )
        hmmer_res: dict[str, Any] | None = None
        if args.hmmer_tblout is not None:
            hmmer_res = parse_hmmer_tblout(
                args.hmmer_tblout,
                expected_counts=expected_counts,
                target_pfams=target_pfams or None,
                evalue_threshold=args.evalue_threshold,
            )
        clean_res: dict[str, Any] | None = None
        if args.clean_csv is not None:
            if not target_ecs:
                raise ValueError(
                    "CLEAN parsing requires at least one target with 'ec_number' in manifest."
                )
            clean_res = parse_clean_ec_predictions(
                args.clean_csv,
                target_ecs=target_ecs,
                expected_counts=ec_expected_counts,
            )
        fold_res: dict[str, Any] | None = None
        if args.fold_metrics is not None:
            fold_res = parse_fold_stability_metrics(
                args.fold_metrics,
                expected_counts=expected_counts,
                plddt_threshold=args.plddt_threshold,
                tm_threshold=args.tm_threshold,
            )
        out_payload: dict[str, Any] = {
            "manifest_path": str(args.manifest),
            "hmmer": hmmer_res,
            "clean": clean_res,
            "fold_stability": fold_res,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        return 0

    raise ValueError(f"Unsupported command {args.command!r}.")


if __name__ == "__main__":
    raise SystemExit(main())
