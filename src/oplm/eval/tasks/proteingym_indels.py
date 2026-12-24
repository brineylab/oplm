"""ProteinGym DMS and clinical zero-shot indel variant-effect prediction.

Scores indel assays (deletions, insertions, and compound multi-edits) using
bidirectional detailed-balance CTMC log-likelihood ratios via
:func:`oplm.evo.vep.score_variants_ctmc`, reporting Spearman correlation,
AUROC, and top-fraction precision averaged across scorable assays.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from oplm.data import get_tokenizer, load_indel_variant_assays
from oplm.eval.metrics.classification import roc_auc_score
from oplm.eval.metrics.ranking import spearman_corr, top_k_precision
from oplm.eval.registry import register_eval_task
from oplm.eval.tasks.base import EvalTask
from oplm.eval.tasks.variant_scoring import (
    gather_objects,
    resolved_max_position_embeddings,
    wildtype_fits,
)
from oplm.evo.vep import score_variants_ctmc

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    from accelerate import Accelerator

    from oplm.config import EvalDatasetEntry, OplmConfig
    from oplm.data import IndelVariantAssay
    from oplm.model import OplmForMaskedLM, OplmTokenizerFast

logger = logging.getLogger(__name__)

# Assays larger than this threshold (e.g. CAPSD_AAV2S ~226k indels) shard
# mutant sequences across ranks so one rank does not stall multi-GPU evals.
_SHARD_MUTANTS_THRESHOLD = 2048


@dataclass(frozen=True)
class ProteinGymIndelTaskConfig:
    """Typed ProteinGym indel eval knobs, parsed from ``EvalDatasetEntry.extra``.

    Attributes:
        max_assays: Optional cap on the number of assays loaded.
        clinical: When ``True``, load clinical indel CSVs (``DMS_score_bin`` or
            ``DMS_bin_score`` with ``PATHOGENIC``/``BENIGN`` or ``1``/``0``), negate
            CTMC LLR so pathogenic variants score higher, and add ``pooled_auroc``
            to the default metrics so single-class genes (e.g. gnomAD benign controls)
            contribute alongside two-class ClinVar genes.
        t_vep: Probe evolutionary time for :func:`score_variants_ctmc`.
        batch_size: Mutant sequences per forward pass.
        top_k_fraction: Top fraction for ``top_k_precision``. Default ``0.1``.
        length_normalize: When ``True`` (default), add
            ``(len(mut) - len(wt)) * ln(20)`` to each CTMC LLR before clinical
            negation to cancel the per-residue insertion alphabet-entropy offset.
    """

    max_assays: int | None = None
    clinical: bool = False
    t_vep: float = 0.05
    batch_size: int = 32
    top_k_fraction: float = 0.1
    length_normalize: bool = True

    @classmethod
    def from_extra(cls, extra: dict[str, Any]) -> ProteinGymIndelTaskConfig:
        """Build a config from an eval entry's ``extra`` block, validating values."""
        clinical = extra.get("clinical", False)
        if not isinstance(clinical, bool):
            raise ValueError(
                f"proteingym_indels 'clinical' must be a bool, got {clinical!r} "
                f"({type(clinical).__name__})"
            )
        length_normalize = extra.get("length_normalize", True)
        if not isinstance(length_normalize, bool):
            raise ValueError(
                "proteingym_indels 'length_normalize' must be a bool, got "
                f"{length_normalize!r} ({type(length_normalize).__name__})"
            )
        raw_max_assays = extra.get("max_assays")
        if raw_max_assays is not None and isinstance(raw_max_assays, bool):
            raise ValueError(f"max_assays must be an int >= 0, got {raw_max_assays!r}")
        raw_batch_size = extra.get("batch_size", 32)
        if isinstance(raw_batch_size, bool):
            raise ValueError(f"batch_size must be an int in [1, 1024], got {raw_batch_size!r}")

        cfg = cls(
            max_assays=int(raw_max_assays) if raw_max_assays is not None else None,
            clinical=clinical,
            t_vep=float(extra.get("t_vep", 0.05)),
            batch_size=int(raw_batch_size),
            top_k_fraction=float(extra.get("top_k_fraction", 0.1)),
            length_normalize=length_normalize,
        )
        if cfg.max_assays is not None and cfg.max_assays < 0:
            raise ValueError("max_assays must be >= 0 when provided")
        if not math.isfinite(cfg.t_vep) or cfg.t_vep <= 0.0:
            raise ValueError(f"t_vep must be finite and > 0, got {cfg.t_vep}")
        if not 1 <= cfg.batch_size <= 1024:
            raise ValueError(f"batch_size must be in [1, 1024], got {cfg.batch_size}")
        if not math.isfinite(cfg.top_k_fraction) or not 0.0 < cfg.top_k_fraction <= 1.0:
            raise ValueError(f"top_k_fraction must be in (0, 1], got {cfg.top_k_fraction}")
        return cfg


@register_eval_task("proteingym_indels")
class ProteinGymIndelEvalTask(EvalTask["OplmForMaskedLM"]):
    """Zero-shot DMS or clinical indel variant-effect prediction via CTMC VEP."""

    default_metrics: ClassVar[list[str]] = ["spearman", "auroc", "top_k_precision"]

    def __init__(self, entry: EvalDatasetEntry, cfg: OplmConfig) -> None:
        super().__init__(entry, cfg)
        self.tcfg = ProteinGymIndelTaskConfig.from_extra(entry.extra)
        if self.tcfg.clinical and entry.metrics is None and "pooled_auroc" not in self.metrics:
            self.metrics = [*self.metrics, "pooled_auroc"]
        self._assays: list[IndelVariantAssay] | None = None
        self._tokenizer: OplmTokenizerFast | None = None

    def evaluate(
        self,
        model: OplmForMaskedLM,
        accelerator: Accelerator,
    ) -> dict[str, float]:
        """Score indel variants via CTMC VEP and return per-metric assay averages."""
        if not getattr(model.config, "evo_enabled", False):
            raise ValueError("proteingym_indels eval task requires model.config.evo_enabled=True.")

        if self._assays is None:
            self._assays = load_indel_variant_assays(
                self.path,
                max_assays=self.tcfg.max_assays,
                clinical=self.tcfg.clinical,
            )
        if self._tokenizer is None:
            self._tokenizer = get_tokenizer()

        if not self._assays:
            logger.warning("No indel variant assays loaded from %s", self.path)
            return {m: 0.0 for m in self.metrics}

        rank = accelerator.process_index
        world_size = accelerator.num_processes
        device = accelerator.device

        if world_size > 1:
            small_assays = [
                a for a in self._assays if len(a.mutated_sequences) <= _SHARD_MUTANTS_THRESHOLD
            ]
            large_assays = [
                a for a in self._assays if len(a.mutated_sequences) > _SHARD_MUTANTS_THRESHOLD
            ]
        else:
            small_assays = self._assays
            large_assays = []

        rank_assays = small_assays[rank::world_size]
        local_entries = [
            entry
            for assay in rank_assays
            if (entry := self._score_assay(assay, model, device)) is not None
        ]
        for assay in large_assays:
            entry = self._score_large_assay_distributed(assay, model, accelerator)
            if entry is not None and rank == 0:
                local_entries.append(entry)

        all_entries = gather_objects(local_entries, accelerator)
        if not all_entries:
            logger.warning("No scorable indel assays in %s", self.path)
            return {m: 0.0 for m in self.metrics}

        all_results = [item[0] for item in all_entries]
        out: dict[str, float] = {}
        for m in self.metrics:
            if m == "pooled_auroc":
                out[m] = self._pooled_auroc(all_entries)
            else:
                out[m] = self._mean_metric(all_results, m)
        return out

    @staticmethod
    def _mean_metric(results: list[dict[str, float]], metric: str) -> float:
        """Average ``metric`` over the assays that produced it (``0.0`` if none did)."""
        values = [r[metric] for r in results if metric in r and math.isfinite(r[metric])]
        if not values:
            logger.warning("Indel metric %r had no scorable assays", metric)
            return 0.0
        return sum(values) / len(values)

    @staticmethod
    def _pooled_auroc(
        entries: list[tuple[dict[str, float], list[float] | None, list[float] | None]],
    ) -> float:
        """Compute pooled AUROC across all scorable variants with binary labels."""
        pooled_labels: list[float] = []
        pooled_scores: list[float] = []
        for _, labels, scores in entries:
            if labels is not None and scores is not None:
                pooled_labels.extend(labels)
                pooled_scores.extend(scores)
        if not pooled_labels:
            logger.warning("Indel metric 'pooled_auroc' had no scorable binary labels")
            return 0.0
        try:
            val = float(
                roc_auc_score(
                    np.asarray(pooled_labels, dtype=np.float64),
                    np.asarray(pooled_scores, dtype=np.float64),
                )
            )
        except ValueError as err:
            logger.warning("Indel metric 'pooled_auroc' undefined: %s", err)
            return 0.0
        return val if math.isfinite(val) else 0.0

    def _score_assay(
        self,
        assay: IndelVariantAssay,
        model: OplmForMaskedLM,
        device: torch.device,
    ) -> tuple[dict[str, float], list[float] | None, list[float] | None] | None:
        """Compute requested metrics for one indel assay, or ``None`` if unscorable."""
        assert self._tokenizer is not None

        max_pos = resolved_max_position_embeddings(self.cfg.model.max_position_embeddings, model)
        if not wildtype_fits(assay.wildtype, max_pos):
            logger.debug(
                "Skipping %s: wild-type length %d exceeds max context %d",
                assay.name,
                len(assay.wildtype),
                max_pos - 2,
            )
            return None

        try:
            llr = score_variants_ctmc(
                assay.wildtype,
                assay.mutated_sequences,
                model,
                self._tokenizer,
                device,
                t_vep=self.tcfg.t_vep,
                batch_size=self.tcfg.batch_size,
                length_normalize=self.tcfg.length_normalize,
            )
            if not np.all(np.isfinite(llr)):
                raise ValueError("non-finite CTMC variant scores")
        except ValueError as err:
            logger.warning("[%s] skipping: %s", assay.name, err)
            return None

        return self._payload_from_llr(assay, llr)

    def _score_large_assay_distributed(
        self,
        assay: IndelVariantAssay,
        model: OplmForMaskedLM,
        accelerator: Accelerator,
    ) -> tuple[dict[str, float], list[float] | None, list[float] | None] | None:
        """Shard a large assay's mutants across ranks and compute exact assay metrics."""
        assert self._tokenizer is not None
        max_pos = resolved_max_position_embeddings(self.cfg.model.max_position_embeddings, model)
        if not wildtype_fits(assay.wildtype, max_pos):
            logger.debug(
                "Skipping %s: wild-type length %d exceeds max context %d",
                assay.name,
                len(assay.wildtype),
                max_pos - 2,
            )
            return None

        rank = accelerator.process_index
        world_size = accelerator.num_processes
        local_mutants = assay.mutated_sequences[rank::world_size]
        local_ok = True
        local_llr: np.ndarray | None = None
        try:
            local_llr = score_variants_ctmc(
                assay.wildtype,
                local_mutants,
                model,
                self._tokenizer,
                accelerator.device,
                t_vep=self.tcfg.t_vep,
                batch_size=self.tcfg.batch_size,
                length_normalize=self.tcfg.length_normalize,
            )
            if not np.all(np.isfinite(local_llr)):
                raise ValueError("non-finite CTMC variant scores")
        except ValueError as err:
            logger.warning("[%s] skipping: %s", assay.name, err)
            local_ok = False
            local_llr = None

        gathered = gather_objects([(rank, local_ok, local_llr)], accelerator)
        if not all(ok and arr is not None for _, ok, arr in gathered):
            return None

        full_llr = np.empty(len(assay.mutated_sequences), dtype=np.float64)
        for src_rank, _, arr in gathered:
            assert arr is not None
            full_llr[src_rank::world_size] = arr
        return self._payload_from_llr(assay, full_llr)

    def _payload_from_llr(
        self, assay: IndelVariantAssay, llr: np.ndarray
    ) -> tuple[dict[str, float], list[float] | None, list[float] | None]:
        """Bundle per-assay metrics and optional pooled binary labels/scores."""
        metrics = self._metrics_from_llr(assay, llr)
        if "pooled_auroc" not in self.metrics:
            return (metrics, None, None)
        auroc_labels = (
            assay.bin_labels
            if assay.bin_labels is not None
            else (assay.labels if self.tcfg.clinical else None)
        )
        if auroc_labels is None:
            return (metrics, None, None)
        scores = -llr if self.tcfg.clinical else llr
        return (
            metrics,
            np.asarray(auroc_labels, dtype=np.float64).tolist(),
            np.asarray(scores, dtype=np.float64).tolist(),
        )

    def _metrics_from_llr(self, assay: IndelVariantAssay, llr: np.ndarray) -> dict[str, float]:
        """Compute requested Spearman / top-k / AUROC metrics from CTMC LLR scores."""
        # Higher LLR means more tolerated (higher DMS fitness, lower clinical pathogenicity).
        scores = -llr if self.tcfg.clinical else llr
        labels = np.asarray(assay.labels, dtype=np.float64)
        result: dict[str, float] = {}

        if "spearman" in self.metrics:
            self._maybe_set(result, "spearman", lambda: spearman_corr(scores, labels), assay.name)
        if "top_k_precision" in self.metrics:
            self._maybe_set(
                result,
                "top_k_precision",
                lambda: top_k_precision(labels, scores, fraction=self.tcfg.top_k_fraction),
                assay.name,
            )

        auroc_labels = (
            assay.bin_labels
            if assay.bin_labels is not None
            else (labels if self.tcfg.clinical else None)
        )
        if "auroc" in self.metrics and auroc_labels is not None:
            bin_arr = np.asarray(auroc_labels, dtype=np.float64)
            self._maybe_set(result, "auroc", lambda: roc_auc_score(bin_arr, scores), assay.name)

        return result

    @staticmethod
    def _maybe_set(
        result: dict[str, float],
        metric: str,
        compute: Callable[[], float],
        assay_name: str,
    ) -> None:
        """Store ``compute()`` under ``metric``, skipping on degenerate-input error."""
        try:
            val = float(compute())
        except ValueError as err:
            logger.debug("[%s] %s undefined: %s", assay_name, metric, err)
            return
        if math.isfinite(val):
            result[metric] = val
