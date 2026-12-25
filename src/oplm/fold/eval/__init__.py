"""Held-out monomer and complex evaluation for the structure head (docs/FOLD.md).

Importing this package registers the ``fold_monomer`` and ``fold_complex`` eval types.
``oplm.fold.training`` imports it, so every fold run can name them under ``data.eval``; MLM tooling
never imports fold code.
"""

from __future__ import annotations

from oplm.fold.eval import tasks  # noqa: F401  (registers fold_monomer, fold_complex)
from oplm.fold.eval.complex_eval import (
    COMPLEX_METRICS,
    ComplexEvalSettings,
    ComplexEvalTarget,
    ComplexScore,
    bisy_rmsd,
    lddt_pli,
    load_complex_targets,
    read_complex_scores,
    score_complex_target,
    score_dockq_polymer,
    summarize_complex_scores,
    write_complex_scores,
)

__all__ = [
    "COMPLEX_METRICS",
    "ComplexEvalSettings",
    "ComplexEvalTarget",
    "ComplexScore",
    "bisy_rmsd",
    "lddt_pli",
    "load_complex_targets",
    "read_complex_scores",
    "score_complex_target",
    "score_dockq_polymer",
    "summarize_complex_scores",
    "write_complex_scores",
]
