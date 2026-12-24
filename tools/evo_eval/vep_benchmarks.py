"""External VEP, epistasis, and indel benchmarks (Indelome, Domainome 1.0, Tsuboyama)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq
import torch

from oplm.data.tokenizer import get_tokenizer
from oplm.data.variant.loader import Mutation, VariantAssay, parse_mutation
from oplm.eval.metrics.classification import roc_auc_score
from oplm.eval.metrics.ranking import spearman_corr, top_k_precision
from oplm.eval.tasks.variant_scoring import compute_variant_llrs
from oplm.evo.vep import extract_variant_edits, score_variants_ctmc
from oplm.model import OplmForMaskedLM

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from oplm.model import OplmTokenizerFast

__all__ = [
    "SUPPORTED_BENCHMARKS",
    "SUPPORTED_SCORERS",
    "BenchmarkAssay",
    "BenchmarkVariant",
    "compute_epistasis_metrics",
    "evaluate_vep_benchmark",
    "load_domainome_assays",
    "load_indelome_assays",
    "load_tsuboyama_megascale_assays",
    "main",
    "score_benchmark_assay",
]

SUPPORTED_BENCHMARKS: tuple[str, ...] = ("indelome", "domainome", "tsuboyama")
SUPPORTED_SCORERS: tuple[str, ...] = ("ctmc", "ctmc_len_norm", "wt_marginals", "masked_marginals")

_INDEL_TYPES: frozenset[str] = frozenset({"del", "ins", "delins"})
_SUB_TYPES: frozenset[str] = frozenset({"sub_single", "sub_multi"})
_VARIANT_TYPE_ORDER: tuple[str, ...] = ("sub_single", "sub_multi", "del", "ins", "delins")
_CTMC_SCORERS: frozenset[str] = frozenset({"ctmc", "ctmc_len_norm"})
_MLM_SCORERS: frozenset[str] = frozenset({"wt_marginals", "masked_marginals"})

_PARQUET_SUFFIXES: frozenset[str] = frozenset({".parquet", ".parq", ".pq"})
_TSV_SUFFIXES: frozenset[str] = frozenset({".tsv", ".txt"})
_CSV_SUFFIXES: frozenset[str] = frozenset({".csv"})
_TABULAR_SUFFIXES: frozenset[str] = _CSV_SUFFIXES | _TSV_SUFFIXES | _PARQUET_SUFFIXES

_MISSING_TOKENS: frozenset[str] = frozenset({"", "-", "na", "n/a", "nan", "none", "null"})
_WT_MARKERS: frozenset[str] = frozenset({"wt", "wildtype", "wild-type"})
_RELATIVE_SCORE_COLS: frozenset[str] = frozenset({"ddg", "ddg_ml", "ddg_folding", "ddg_score"})
_LOG_20 = math.log(20.0)
_MULTI_MUT_SEP = ":"

_INDELOME_ID_COLS: tuple[str, ...] = (
    "domain_id",
    "assay_id",
    "protein",
    "dom_ID",
    "DMS_id",
    "WT_name",
)
_INDELOME_WT_COLS: tuple[str, ...] = ("wt_seq", "wildtype", "wt_sequence", "target_seq")
_INDELOME_MUT_COLS: tuple[str, ...] = ("mut_seq", "aa_seq", "mutated_sequence")
_INDELOME_SCORE_COLS: tuple[str, ...] = ("fitness", "DMS_score", "score", "ddg_score")
_INDELOME_TYPE_COLS: tuple[str, ...] = ("indel_type", "mut_type", "variant_type")

_DOMAINOME_ID_COLS: tuple[str, ...] = (
    "dom_ID",
    "domain_id",
    "assay_id",
    "protein",
    "WT_name",
)
_DOMAINOME_WT_COLS: tuple[str, ...] = ("wt_seq", "wildtype", "wt_sequence", "target_seq")
_DOMAINOME_MUT_COLS: tuple[str, ...] = ("aa_seq", "mutated_sequence", "mut_seq")
_DOMAINOME_CODE_COLS: tuple[str, ...] = ("mut_code", "mutant", "mut_type")
_DOMAINOME_SCORE_COLS: tuple[str, ...] = (
    "scaled_fitness",
    "fitness",
    "DMS_score",
    "ddG",
    "ddG_folding",
)
_DOMAINOME_NEGATED_COLS: frozenset[str] = frozenset({"ddg", "ddg_folding"})

_TSUBOYAMA_ID_COLS: tuple[str, ...] = ("WT_name", "domain_id", "assay_id", "protein")
_TSUBOYAMA_WT_COLS: tuple[str, ...] = ("wt_seq", "wildtype", "wt_sequence")
_TSUBOYAMA_MUT_COLS: tuple[str, ...] = ("aa_seq", "mutated_sequence", "mut_seq")
_TSUBOYAMA_TYPE_COLS: tuple[str, ...] = ("mut_type", "mutant")
_TSUBOYAMA_SCORE_COLS: tuple[str, ...] = ("ddG_ML", "deltaG_ML")

_CATEGORY_COLS: tuple[str, ...] = ("core_surface", "category", "region")
_BIN_COLS: tuple[str, ...] = ("DMS_score_bin", "bin_label", "label")
_CODE_COLS: tuple[str, ...] = ("mut_code", "mutant")

_VARIANT_TYPE_ALIASES: dict[str, str] = {
    "del": "del",
    "deletion": "del",
    "ins": "ins",
    "insertion": "ins",
    "delins": "delins",
    "del_ins": "delins",
    "del+ins": "delins",
    "indel": "delins",
    "sub_single": "sub_single",
    "sub_multi": "sub_multi",
    "multi": "sub_multi",
    "double": "sub_multi",
    "multiple": "sub_multi",
}


@dataclass(frozen=True)
class BenchmarkVariant:
    """Normalized variant entry across external VEP, indel, and epistasis benchmarks.

    Attributes:
        mutant_id: Identifier for the variant row.
        mutated_sequence: Full amino-acid sequence of the variant.
        score: Experimental fitness/stability score (always higher = more fit/stable).
        variant_type: One of ``"sub_single"``, ``"sub_multi"``, ``"del"``,
            ``"ins"``, or ``"delins"``.
        mutation_code: Optional canonical substitution string (e.g. ``"A42T"`` or
            ``"A42T:G50S"``).
        bin_label: Optional binary label (``1.0``/``0.0``) for AUROC.
        category: Optional domain/structural stratification label (e.g. ``"core"``).
    """

    mutant_id: str
    mutated_sequence: str
    score: float
    variant_type: str
    mutation_code: str | None = None
    bin_label: float | None = None
    category: str = ""


@dataclass(frozen=True)
class BenchmarkAssay:
    """Normalized assay grouping variants against a single wild-type sequence.

    Attributes:
        assay_id: Unique assay identifier.
        benchmark: Benchmark name (``"indelome"``, ``"domainome"``, ``"tsuboyama"``).
        wildtype: One-letter wild-type amino-acid sequence.
        variants: Normalized variant entries (higher ``score`` = more fit/stable).
        wt_score: Wild-type experimental score (used for epistasis baseline).
        score_column: Source score column name selected by loader precedence.
        negated: Whether source scores were negated to satisfy higher-is-better.
        wt_score_known: Whether ``wt_score`` is a known baseline (finite WT row
            or relative ``ddG*`` scale where WT is ``0.0``). When ``False``,
            shift-sensitive ``epistasis_sign_auroc`` is suppressed as ``None``.
    """

    assay_id: str
    benchmark: str
    wildtype: str
    variants: tuple[BenchmarkVariant, ...]
    wt_score: float = 0.0
    score_column: str = ""
    negated: bool = False
    wt_score_known: bool = True


def _resolve_device(model: Any, device: torch.device | None) -> torch.device:
    if device is not None:
        return device
    first_param = next(iter(model.parameters()), None)
    return first_param.device if first_param is not None else torch.device("cpu")


def _validate_max_assays(max_assays: int | None) -> int | None:
    if max_assays is None:
        return None
    if isinstance(max_assays, bool) or max_assays < 1:
        raise ValueError(f"max_assays must be >= 1 when provided; got {max_assays!r}.")
    return int(max_assays)


def _validate_positive_batch_size(batch_size: int) -> int:
    if isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1; got {batch_size!r}.")
    return int(batch_size)


def _discover_tabular_files(path: Path) -> list[Path]:
    if not path.exists():
        raise FileNotFoundError(f"Benchmark data path not found: {path}")
    if path.is_file():
        if path.suffix.lower() not in _TABULAR_SUFFIXES:
            raise ValueError(
                f"Unsupported benchmark file format {path.suffix!r} for {path}; "
                f"expected one of {sorted(_TABULAR_SUFFIXES)}."
            )
        return [path]
    files = sorted(
        (p for p in path.iterdir() if p.is_file() and p.suffix.lower() in _TABULAR_SUFFIXES),
        key=lambda p: p.name,
    )
    if not files:
        raise ValueError(f"No CSV/TSV/Parquet files found in directory: {path}")
    return files


def _read_tabular_rows(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    suffix = path.suffix.lower()
    if suffix in _PARQUET_SUFFIXES:
        table = pq.read_table(path)
        columns = [str(col).strip() for col in table.column_names]
        raw_rows = table.to_pylist()
        rows = [{str(k).strip(): v for k, v in row.items()} for row in raw_rows]
        return columns, rows

    delimiter = "\t" if suffix in _TSV_SUFFIXES else ","
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"Tabular file {path} has no header row.")
        columns = [name.strip() for name in reader.fieldnames if name is not None]
        rows = []
        for raw_row in reader:
            cleaned = {k.strip(): v for k, v in raw_row.items() if k is not None}
            rows.append(cleaned)
    return columns, rows


def _resolve_column(
    columns: Sequence[str],
    candidates: Sequence[str],
    *,
    required: bool,
    label: str,
    source: Path,
) -> str | None:
    for col in candidates:
        if col in columns:
            return col
    if required:
        raise ValueError(
            f"[{source.name}] missing required {label} column; expected one of "
            f"{list(candidates)}, found {list(columns)}."
        )
    return None


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _clean_seq(value: Any) -> str:
    text = _clean_text(value)
    if text.lower() in _MISSING_TOKENS:
        return ""
    return "".join(text.split()).upper()


def _parse_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Expected numeric score, got bool ({value!r}).")
    if isinstance(value, (int, float, np.number)):
        val = float(value)
        return val if math.isfinite(val) else None
    text = str(value).strip()
    if text.lower() in _MISSING_TOKENS:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _parse_bin_label(value: Any) -> float | None:
    val = _parse_float_or_none(value)
    if val is None:
        return None
    if val in (0.0, 1.0):
        return val
    return None


def _format_mutation(mutation: Mutation) -> str:
    return f"{mutation.wt}{mutation.pos}{mutation.mut}"


def _parse_sub_code(code: str, wildtype: str, *, assay_id: str) -> tuple[list[Mutation], str]:
    parts = [part.strip() for part in code.split(_MULTI_MUT_SEP) if part.strip()]
    if not parts:
        raise ValueError(f"[{assay_id}] empty mutation code {code!r}.")
    mutations: list[Mutation] = []
    for part in parts:
        mut = parse_mutation(part)
        idx = mut.pos - 1
        if not 0 <= idx < len(wildtype):
            raise ValueError(
                f"[{assay_id}] mutation {code!r} position {mut.pos} out of range for "
                f"wild-type length {len(wildtype)}."
            )
        actual = wildtype[idx]
        if actual != mut.wt:
            raise ValueError(
                f"[{assay_id}] mutation {code!r} expects wild-type {mut.wt!r} at position "
                f"{mut.pos}, found {actual!r}."
            )
        mutations.append(mut)
    canonical = _MULTI_MUT_SEP.join(_format_mutation(m) for m in mutations)
    return mutations, canonical


def _try_parse_sub_code(code: str, wildtype: str) -> tuple[list[Mutation], str] | None:
    parts = [part.strip() for part in code.split(_MULTI_MUT_SEP) if part.strip()]
    if not parts:
        return None
    mutations: list[Mutation] = []
    for part in parts:
        try:
            mut = parse_mutation(part)
        except ValueError:
            return None
        idx = mut.pos - 1
        if not 0 <= idx < len(wildtype) or wildtype[idx] != mut.wt:
            return None
        mutations.append(mut)
    canonical = _MULTI_MUT_SEP.join(_format_mutation(m) for m in mutations)
    return mutations, canonical


def _apply_substitutions(wildtype: str, mutations: Sequence[Mutation]) -> str:
    chars = list(wildtype)
    for mut in mutations:
        chars[mut.pos - 1] = mut.mut
    return "".join(chars)


def _derive_sub_code_from_seqs(wildtype: str, mutant: str) -> tuple[str, str] | None:
    if len(wildtype) != len(mutant) or wildtype == mutant:
        return None
    subs, dels, ins = extract_variant_edits(wildtype, mutant)
    if dels or ins or not subs:
        return None
    code = _MULTI_MUT_SEP.join(f"{wt_aa}{pos_wt + 1}{mut_aa}" for pos_wt, wt_aa, mut_aa in subs)
    vtype = "sub_single" if len(subs) == 1 else "sub_multi"
    return vtype, code


def _classify_from_edits(wildtype: str, mutant: str) -> tuple[str | None, str | None]:
    if wildtype == mutant:
        return None, None
    subs, dels, ins = extract_variant_edits(wildtype, mutant)
    if dels and ins:
        return "delins", None
    if (dels or ins) and subs:
        return "delins", None
    if dels:
        return "del", None
    if ins:
        return "ins", None
    if not subs:
        return None, None
    code = _MULTI_MUT_SEP.join(f"{wt_aa}{pos_wt + 1}{mut_aa}" for pos_wt, wt_aa, mut_aa in subs)
    vtype = "sub_single" if len(subs) == 1 else "sub_multi"
    return vtype, code


def _classify_variant(
    wildtype: str,
    mutant: str,
    *,
    type_hint: str = "",
    raw_code: str = "",
) -> tuple[str | None, str | None]:
    hint = type_hint.strip().lower()
    if hint in _VARIANT_TYPE_ALIASES:
        vtype = _VARIANT_TYPE_ALIASES[hint]
        if vtype in _INDEL_TYPES:
            return vtype, None
        if raw_code:
            parsed = _try_parse_sub_code(raw_code, wildtype)
            if parsed is not None:
                return vtype, parsed[1]
        derived = _derive_sub_code_from_seqs(wildtype, mutant)
        return vtype, (derived[1] if derived is not None else None)

    if raw_code:
        parsed = _try_parse_sub_code(raw_code, wildtype)
        if parsed is not None:
            muts, canonical = parsed
            vtype = "sub_single" if len(muts) == 1 else "sub_multi"
            return vtype, canonical

    return _classify_from_edits(wildtype, mutant)


def _classify_tsuboyama_mut_type(
    wildtype: str,
    mutant: str,
    mut_type: str,
    *,
    assay_id: str,
) -> tuple[str | None, str | None]:
    parts = [part.strip() for part in mut_type.split(_MULTI_MUT_SEP) if part.strip()]
    if parts:
        lowered = [part.lower() for part in parts]
        is_delins = [tok.startswith("delins") for tok in lowered]
        is_ins = [tok.startswith("ins") for tok in lowered]
        is_del = [
            tok.startswith("del") and not di for tok, di in zip(lowered, is_delins, strict=True)
        ]
        if any(is_delins):
            return "delins", None
        if all(is_ins):
            return "ins", None
        if all(is_del):
            return "del", None
        if any(is_ins) or any(is_del):
            return "delins", None
        parsed = _try_parse_sub_code(mut_type, wildtype)
        if parsed is not None:
            muts, canonical = parsed
            vtype = "sub_single" if len(muts) == 1 else "sub_multi"
            return vtype, canonical
        if all(
            part[0:1].isalpha() and part[-1:].isalpha() and any(ch.isdigit() for ch in part)
            for part in parts
        ):
            # Malformed or WT-mismatched substitution code should fail loudly.
            muts, canonical = _parse_sub_code(mut_type, wildtype, assay_id=assay_id)
            vtype = "sub_single" if len(muts) == 1 else "sub_multi"
            return vtype, canonical
    return _classify_from_edits(wildtype, mutant)


def _finalize_wt_score(wt_scores: Sequence[float], *, score_column: str) -> tuple[float, bool]:
    if wt_scores:
        return float(np.mean(wt_scores)), True
    return 0.0, score_column.lower() in _RELATIVE_SCORE_COLS


def _store_wt_seq(
    wt_by_assay: dict[str, str],
    assay_id: str,
    wt_seq: str,
    *,
    source: Path,
) -> None:
    existing = wt_by_assay.get(assay_id)
    if existing is None:
        wt_by_assay[assay_id] = wt_seq
    elif existing != wt_seq:
        raise ValueError(
            f"[{source.name}] assay {assay_id!r} has conflicting wild-type sequences "
            f"(lengths {len(existing)} vs {len(wt_seq)})."
        )


def load_indelome_assays(
    path: Path,
    *,
    max_assays: int | None = None,
    invert_scores: bool = False,
) -> list[BenchmarkAssay]:
    """Load Topolska Indelome CSV/TSV/Parquet file or directory into normalized assays.

    Score column precedence is ``fitness > DMS_score > score > ddg_score`` (all
    higher-is-better in published Indelome). Set ``invert_scores=True`` only for
    redistributions where lower scores mean higher fitness.
    """
    cap = _validate_max_assays(max_assays)
    files = _discover_tabular_files(Path(path))
    assays: list[BenchmarkAssay] = []
    seen_ids: set[str] = set()

    for file_path in files:
        columns, rows = _read_tabular_rows(file_path)
        id_col = _resolve_column(
            columns, _INDELOME_ID_COLS, required=False, label="assay ID", source=file_path
        )
        wt_col = _resolve_column(
            columns, _INDELOME_WT_COLS, required=True, label="wild-type sequence", source=file_path
        )
        mut_col = _resolve_column(
            columns, _INDELOME_MUT_COLS, required=True, label="mutated sequence", source=file_path
        )
        score_col = _resolve_column(
            columns, _INDELOME_SCORE_COLS, required=True, label="score", source=file_path
        )
        type_col = _resolve_column(
            columns, _INDELOME_TYPE_COLS, required=False, label="indel type", source=file_path
        )
        code_col = _resolve_column(
            columns, _CODE_COLS, required=False, label="mutation code", source=file_path
        )
        cat_col = _resolve_column(
            columns, _CATEGORY_COLS, required=False, label="category", source=file_path
        )
        bin_col = _resolve_column(
            columns, _BIN_COLS, required=False, label="binary label", source=file_path
        )
        assert wt_col is not None and mut_col is not None and score_col is not None

        negated = bool(invert_scores)
        wt_by_assay: dict[str, str] = {}
        wt_scores: dict[str, list[float]] = defaultdict(list)
        variants_by_assay: dict[str, list[BenchmarkVariant]] = defaultdict(list)

        for row_idx, row in enumerate(rows):
            assay_id = (_clean_text(row[id_col]) if id_col is not None else "") or file_path.stem
            wt_seq = _clean_seq(row[wt_col])
            mut_seq = _clean_seq(row[mut_col])
            raw_score = _parse_float_or_none(row[score_col])
            if not wt_seq or not mut_seq or raw_score is None:
                continue

            _store_wt_seq(wt_by_assay, assay_id, wt_seq, source=file_path)
            score = -raw_score if negated else raw_score
            type_hint = _clean_text(row[type_col]) if type_col is not None else ""
            raw_code = _clean_text(row[code_col]) if code_col is not None else ""
            category = _clean_text(row[cat_col]) if cat_col is not None else ""
            bin_label = _parse_bin_label(row[bin_col]) if bin_col is not None else None

            if (
                mut_seq == wt_seq
                or type_hint.lower() in _WT_MARKERS
                or raw_code.lower() in _WT_MARKERS
            ):
                wt_scores[assay_id].append(score)
                continue

            vtype, mut_code = _classify_variant(
                wt_seq, mut_seq, type_hint=type_hint, raw_code=raw_code
            )
            if vtype is None:
                continue
            mutant_id = raw_code or type_hint or f"{assay_id}_{row_idx}"
            variants_by_assay[assay_id].append(
                BenchmarkVariant(
                    mutant_id=mutant_id,
                    mutated_sequence=mut_seq,
                    score=score,
                    variant_type=vtype,
                    mutation_code=mut_code,
                    bin_label=bin_label,
                    category=category,
                )
            )

        for assay_id in sorted(variants_by_assay):
            if assay_id in seen_ids:
                raise ValueError(f"Duplicate assay_id {assay_id!r} across input files.")
            seen_ids.add(assay_id)
            wt_score, wt_score_known = _finalize_wt_score(
                wt_scores[assay_id], score_column=score_col
            )
            assays.append(
                BenchmarkAssay(
                    assay_id=assay_id,
                    benchmark="indelome",
                    wildtype=wt_by_assay[assay_id],
                    variants=tuple(variants_by_assay[assay_id]),
                    wt_score=wt_score,
                    score_column=score_col,
                    negated=negated,
                    wt_score_known=wt_score_known,
                )
            )

    assays.sort(key=lambda a: a.assay_id)
    return assays[:cap] if cap is not None else assays


def load_domainome_assays(
    path: Path,
    *,
    max_assays: int | None = None,
    invert_scores: bool = False,
) -> list[BenchmarkAssay]:
    """Load Human Domainome 1.0 CSV/TSV/Parquet file or directory into normalized assays.

    Score column precedence is ``scaled_fitness > fitness > DMS_score > ddG > ddG_folding``.
    Published ``ddG`` / ``ddG_folding`` columns are destabilizing-positive and are
    automatically negated so ``BenchmarkVariant.score`` is always higher = more stable.
    """
    cap = _validate_max_assays(max_assays)
    files = _discover_tabular_files(Path(path))
    assays: list[BenchmarkAssay] = []
    seen_ids: set[str] = set()

    for file_path in files:
        columns, rows = _read_tabular_rows(file_path)
        id_col = _resolve_column(
            columns, _DOMAINOME_ID_COLS, required=False, label="assay ID", source=file_path
        )
        wt_col = _resolve_column(
            columns, _DOMAINOME_WT_COLS, required=True, label="wild-type sequence", source=file_path
        )
        mut_col = _resolve_column(
            columns, _DOMAINOME_MUT_COLS, required=False, label="mutated sequence", source=file_path
        )
        code_col = _resolve_column(
            columns, _DOMAINOME_CODE_COLS, required=False, label="mutation code", source=file_path
        )
        if mut_col is None and code_col is None:
            raise ValueError(
                f"[{file_path.name}] missing mutated sequence or mutation code column; "
                f"expected one of {list(_DOMAINOME_MUT_COLS)} or {list(_DOMAINOME_CODE_COLS)}, "
                f"found {columns}."
            )
        score_col = _resolve_column(
            columns, _DOMAINOME_SCORE_COLS, required=True, label="score", source=file_path
        )
        cat_col = _resolve_column(
            columns, _CATEGORY_COLS, required=False, label="category", source=file_path
        )
        bin_col = _resolve_column(
            columns, _BIN_COLS, required=False, label="binary label", source=file_path
        )
        assert wt_col is not None and score_col is not None

        base_negated = score_col.lower() in _DOMAINOME_NEGATED_COLS
        negated = base_negated ^ bool(invert_scores)
        wt_by_assay: dict[str, str] = {}
        wt_scores: dict[str, list[float]] = defaultdict(list)
        variants_by_assay: dict[str, list[BenchmarkVariant]] = defaultdict(list)

        for row_idx, row in enumerate(rows):
            assay_id = (_clean_text(row[id_col]) if id_col is not None else "") or file_path.stem
            wt_seq = _clean_seq(row[wt_col])
            raw_score = _parse_float_or_none(row[score_col])
            if not wt_seq or raw_score is None:
                continue

            _store_wt_seq(wt_by_assay, assay_id, wt_seq, source=file_path)
            score = -raw_score if negated else raw_score
            mut_seq = _clean_seq(row[mut_col]) if mut_col is not None else ""
            raw_code = _clean_text(row[code_col]) if code_col is not None else ""
            category = _clean_text(row[cat_col]) if cat_col is not None else ""
            bin_label = _parse_bin_label(row[bin_col]) if bin_col is not None else None

            if raw_code.lower() in _WT_MARKERS or (mut_seq and mut_seq == wt_seq):
                wt_scores[assay_id].append(score)
                continue

            if not mut_seq:
                if not raw_code or raw_code.lower() in _MISSING_TOKENS:
                    continue
                muts, canonical = _parse_sub_code(raw_code, wt_seq, assay_id=assay_id)
                mut_seq = _apply_substitutions(wt_seq, muts)
                vtype = "sub_single" if len(muts) == 1 else "sub_multi"
                mut_code: str | None = canonical
            else:
                vtype_opt, mut_code = _classify_variant(wt_seq, mut_seq, raw_code=raw_code)
                if vtype_opt is None:
                    continue
                vtype = vtype_opt

            mutant_id = mut_code or raw_code or f"{assay_id}_{row_idx}"
            variants_by_assay[assay_id].append(
                BenchmarkVariant(
                    mutant_id=mutant_id,
                    mutated_sequence=mut_seq,
                    score=score,
                    variant_type=vtype,
                    mutation_code=mut_code,
                    bin_label=bin_label,
                    category=category,
                )
            )

        for assay_id in sorted(variants_by_assay):
            if assay_id in seen_ids:
                raise ValueError(f"Duplicate assay_id {assay_id!r} across input files.")
            seen_ids.add(assay_id)
            wt_score, wt_score_known = _finalize_wt_score(
                wt_scores[assay_id], score_column=score_col
            )
            assays.append(
                BenchmarkAssay(
                    assay_id=assay_id,
                    benchmark="domainome",
                    wildtype=wt_by_assay[assay_id],
                    variants=tuple(variants_by_assay[assay_id]),
                    wt_score=wt_score,
                    score_column=score_col,
                    negated=negated,
                    wt_score_known=wt_score_known,
                )
            )

    assays.sort(key=lambda a: a.assay_id)
    return assays[:cap] if cap is not None else assays


def load_tsuboyama_megascale_assays(
    path: Path,
    *,
    max_assays: int | None = None,
    invert_scores: bool = False,
) -> list[BenchmarkAssay]:
    """Load Tsuboyama Mega-scale ``Dataset2_Dataset3`` into normalized assays.

    Score column precedence is ``ddG_ML > deltaG_ML`` (both higher = more stable
    in the official dataset). Infers ``wildtype`` from ``mut_type == "wt"`` rows
    when ``wt_seq`` is absent, skips ``"-"`` / non-finite placeholder rows, and
    averages replicate protease measurements sharing identical ``(mut_type, aa_seq)``.
    """
    cap = _validate_max_assays(max_assays)
    files = _discover_tabular_files(Path(path))
    assays: list[BenchmarkAssay] = []
    seen_ids: set[str] = set()

    for file_path in files:
        columns, rows = _read_tabular_rows(file_path)
        id_col = _resolve_column(
            columns, _TSUBOYAMA_ID_COLS, required=False, label="assay ID", source=file_path
        )
        wt_col = _resolve_column(
            columns,
            _TSUBOYAMA_WT_COLS,
            required=False,
            label="wild-type sequence",
            source=file_path,
        )
        mut_col = _resolve_column(
            columns, _TSUBOYAMA_MUT_COLS, required=True, label="aa_seq", source=file_path
        )
        type_col = _resolve_column(
            columns, _TSUBOYAMA_TYPE_COLS, required=True, label="mut_type", source=file_path
        )
        score_col = _resolve_column(
            columns, _TSUBOYAMA_SCORE_COLS, required=True, label="score", source=file_path
        )
        cat_col = _resolve_column(
            columns, _CATEGORY_COLS, required=False, label="category", source=file_path
        )
        bin_col = _resolve_column(
            columns, _BIN_COLS, required=False, label="binary label", source=file_path
        )
        assert mut_col is not None and type_col is not None and score_col is not None

        negated = bool(invert_scores)
        wt_by_assay: dict[str, str] = {}
        grouped_scores: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        grouped_bins: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        grouped_cats: dict[str, dict[tuple[str, str], str]] = defaultdict(dict)
        wt_scores: dict[str, list[float]] = defaultdict(list)

        for row in rows:
            assay_id = (_clean_text(row[id_col]) if id_col is not None else "") or file_path.stem
            if wt_col is not None:
                explicit_wt = _clean_seq(row[wt_col])
                if explicit_wt:
                    _store_wt_seq(wt_by_assay, assay_id, explicit_wt, source=file_path)

            mut_seq = _clean_seq(row[mut_col])
            raw_type = _clean_text(row[type_col])
            if not mut_seq or not raw_type or raw_type.lower() in _MISSING_TOKENS:
                continue

            raw_score = _parse_float_or_none(row[score_col])
            if raw_type.lower() == "wt":
                _store_wt_seq(wt_by_assay, assay_id, mut_seq, source=file_path)
                if raw_score is not None:
                    score = -raw_score if negated else raw_score
                    wt_scores[assay_id].append(score)
                continue

            if raw_score is None:
                continue

            score = -raw_score if negated else raw_score

            key = (raw_type, mut_seq)
            grouped_scores[assay_id][key].append(score)
            if bin_col is not None:
                bin_label = _parse_bin_label(row[bin_col])
                if bin_label is not None:
                    grouped_bins[assay_id][key].append(bin_label)
            if cat_col is not None and key not in grouped_cats[assay_id]:
                cat_val = _clean_text(row[cat_col])
                if cat_val:
                    grouped_cats[assay_id][key] = cat_val

        for assay_id in sorted(grouped_scores):
            if assay_id not in wt_by_assay:
                raise ValueError(
                    f"[{file_path.name}] assay {assay_id!r} has no wild-type sequence "
                    "(missing both wt_seq column and mut_type == 'wt' row)."
                )
            if assay_id in seen_ids:
                raise ValueError(f"Duplicate assay_id {assay_id!r} across input files.")
            seen_ids.add(assay_id)

            wt_seq = wt_by_assay[assay_id]
            variants: list[BenchmarkVariant] = []
            for (mut_type, mut_seq), rep_scores in grouped_scores[assay_id].items():
                avg_score = float(np.mean(rep_scores))
                rep_bins = grouped_bins[assay_id].get((mut_type, mut_seq))
                bin_label: float | None = None
                if rep_bins:
                    mean_bin = float(np.mean(rep_bins))
                    if mean_bin in (0.0, 1.0):
                        bin_label = mean_bin
                category = grouped_cats[assay_id].get((mut_type, mut_seq), "")

                vtype, mut_code = _classify_tsuboyama_mut_type(
                    wt_seq, mut_seq, mut_type, assay_id=assay_id
                )
                if vtype is None:
                    continue
                variants.append(
                    BenchmarkVariant(
                        mutant_id=mut_type,
                        mutated_sequence=mut_seq,
                        score=avg_score,
                        variant_type=vtype,
                        mutation_code=mut_code,
                        bin_label=bin_label,
                        category=category,
                    )
                )

            wt_score, wt_score_known = _finalize_wt_score(
                wt_scores[assay_id], score_column=score_col
            )
            assays.append(
                BenchmarkAssay(
                    assay_id=assay_id,
                    benchmark="tsuboyama",
                    wildtype=wt_seq,
                    variants=tuple(variants),
                    wt_score=wt_score,
                    score_column=score_col,
                    negated=negated,
                    wt_score_known=wt_score_known,
                )
            )

    assays.sort(key=lambda a: a.assay_id)
    return assays[:cap] if cap is not None else assays


def score_benchmark_assay(
    assay: BenchmarkAssay,
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    device: torch.device,
    *,
    scorer: str = "ctmc",
    t_vep: float = 0.05,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Score all eligible variants in an assay under ``scorer``.

    Supported scorers:
    - ``"ctmc"``: bidirectional detailed-balance CTMC LLR.
    - ``"ctmc_len_norm"``: ``ctmc`` plus ``(len(mut) - len(wt)) * ln(20)``,
      removing the sequence-space cardinality offset across lengths.
    - ``"wt_marginals"`` / ``"masked_marginals"``: additive MLM LLRs on
      substitution rows (indel rows are marked invalid).

    Returns:
        ``(scores, valid_mask)`` arrays of length ``len(assay.variants)`` where
        ``scores`` is ``float64`` (``np.nan`` for unscorable rows) and
        ``valid_mask`` is ``bool``.
    """
    if scorer not in SUPPORTED_SCORERS:
        raise ValueError(f"Unknown scorer {scorer!r}; expected one of {SUPPORTED_SCORERS}.")
    if not math.isfinite(t_vep) or t_vep <= 0.0:
        raise ValueError(f"t_vep must be finite and > 0; got {t_vep!r}.")
    resolved_batch = _validate_positive_batch_size(batch_size)
    if scorer in _CTMC_SCORERS and not getattr(model.config, "evo_enabled", False):
        raise ValueError(f"scorer={scorer!r} requires evo_enabled=True on model.config.")

    n_variants = len(assay.variants)
    scores = np.full(n_variants, np.nan, dtype=np.float64)
    valid_mask = np.zeros(n_variants, dtype=bool)
    if n_variants == 0:
        return scores, valid_mask

    max_seq_len = int(getattr(model.config, "max_position_embeddings", 2048)) - 2
    wt_len = len(assay.wildtype)
    if wt_len < 1 or wt_len > max_seq_len:
        return scores, valid_mask

    if scorer in _CTMC_SCORERS:
        eligible_indices: list[int] = []
        eligible_seqs: list[str] = []
        for idx, var in enumerate(assay.variants):
            if 1 <= len(var.mutated_sequence) <= max_seq_len:
                eligible_indices.append(idx)
                eligible_seqs.append(var.mutated_sequence)
        if not eligible_indices:
            return scores, valid_mask

        raw_llrs = score_variants_ctmc(
            assay.wildtype,
            eligible_seqs,
            model,
            tokenizer,
            device,
            t_vep=t_vep,
            batch_size=resolved_batch,
        )
        for out_idx, seq, llr in zip(eligible_indices, eligible_seqs, raw_llrs, strict=True):
            val = float(llr)
            if scorer == "ctmc_len_norm":
                val += (len(seq) - wt_len) * _LOG_20
            if math.isfinite(val):
                scores[out_idx] = val
                valid_mask[out_idx] = True
        return scores, valid_mask

    # MLM scorers: score substitution variants only, leaving indels invalid/NaN.
    sub_indices: list[int] = []
    sub_codes: list[str] = []
    sub_labels: list[float] = []
    for idx, var in enumerate(assay.variants):
        if var.variant_type not in _SUB_TYPES:
            continue
        if len(var.mutated_sequence) != wt_len:
            continue
        code = var.mutation_code
        if code is None:
            derived = _derive_sub_code_from_seqs(assay.wildtype, var.mutated_sequence)
            if derived is None:
                continue
            code = derived[1]
        sub_indices.append(idx)
        sub_codes.append(code)
        sub_labels.append(var.score)

    if not sub_indices:
        return scores, valid_mask

    variant_assay = VariantAssay(
        name=assay.assay_id,
        wildtype=assay.wildtype,
        mutations=sub_codes,
        labels=sub_labels,
    )
    mlm_llrs = compute_variant_llrs(
        variant_assay,
        model,
        tokenizer,
        device,
        scoring=scorer,
        mask_batch_size=resolved_batch,
        t_vep=t_vep,
    )
    for out_idx, llr in zip(sub_indices, mlm_llrs, strict=True):
        val = float(llr)
        if math.isfinite(val):
            scores[out_idx] = val
            valid_mask[out_idx] = True
    return scores, valid_mask


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 2 or b.size < 2:
        return None
    try:
        val = float(spearman_corr(a, b))
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 2 or b.size < 2:
        return None
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = math.sqrt(float((a_c * a_c).sum()) * float((b_c * b_c).sum()))
    if denom == 0.0:
        return None
    val = float((a_c * b_c).sum() / denom)
    return val if math.isfinite(val) else None


def _safe_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if labels.size < 2:
        return None
    try:
        val = float(roc_auc_score(labels, scores))
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return None
    return float(np.mean(finite))


def compute_epistasis_metrics(
    assay: BenchmarkAssay,
    scores: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, float | None] | None:
    """Compute double-mutant epistasis metrics when matching single mutants exist.

    Uses:
    - ``E_obs(A, B) = y(A, B) - (y(A) + y(B) - y_wt)``
    - ``E_pred(A, B) = s(A, B) - (s(A) + s(B))``

    Returns ``None`` if the assay has no scorable double mutant whose two
    constituent single mutants are also present and scorable. Undefined
    correlations (e.g. strictly additive ``wt_marginals`` where ``E_pred == 0``)
    are returned as ``None`` rather than ``NaN``.
    """
    scores_arr = np.asarray(scores, dtype=np.float64)
    mask_arr = np.asarray(valid_mask, dtype=bool)
    n_variants = len(assay.variants)
    if scores_arr.shape != (n_variants,) or mask_arr.shape != (n_variants,):
        raise ValueError(
            f"scores/valid_mask must have shape ({n_variants},); got "
            f"{scores_arr.shape} and {mask_arr.shape}."
        )
    if not math.isfinite(assay.wt_score):
        return None

    singles: dict[tuple[str, int, str], tuple[float, float]] = {}
    for idx, var in enumerate(assay.variants):
        if var.variant_type != "sub_single" or not var.mutation_code:
            continue
        if not mask_arr[idx] or not math.isfinite(scores_arr[idx]) or not math.isfinite(var.score):
            continue
        parsed = _try_parse_sub_code(var.mutation_code, assay.wildtype)
        if parsed is None or len(parsed[0]) != 1:
            continue
        m = parsed[0][0]
        singles[(m.wt, m.pos, m.mut)] = (float(var.score), float(scores_arr[idx]))

    if not singles:
        return None

    e_obs_list: list[float] = []
    e_pred_list: list[float] = []
    for idx, var in enumerate(assay.variants):
        if var.variant_type != "sub_multi" or not var.mutation_code:
            continue
        if not mask_arr[idx] or not math.isfinite(scores_arr[idx]) or not math.isfinite(var.score):
            continue
        parsed = _try_parse_sub_code(var.mutation_code, assay.wildtype)
        if parsed is None or len(parsed[0]) != 2:
            continue
        m1, m2 = parsed[0]
        k1 = (m1.wt, m1.pos, m1.mut)
        k2 = (m2.wt, m2.pos, m2.mut)
        if k1 == k2 or k1 not in singles or k2 not in singles:
            continue
        y_a, s_a = singles[k1]
        y_b, s_b = singles[k2]
        e_obs_list.append(float(var.score) - (y_a + y_b - float(assay.wt_score)))
        e_pred_list.append(float(scores_arr[idx]) - (s_a + s_b))

    if not e_obs_list:
        return None

    e_obs = np.asarray(e_obs_list, dtype=np.float64)
    e_pred = np.asarray(e_pred_list, dtype=np.float64)

    sign_auroc: float | None = None
    if assay.wt_score_known:
        nonzero = e_obs != 0.0
        if int(nonzero.sum()) >= 2:
            sign_labels = (e_obs[nonzero] > 0.0).astype(np.float64)
            sign_auroc = _safe_auroc(sign_labels, e_pred[nonzero])

    return {
        "n_epistasis_pairs": len(e_obs_list),
        "epistasis_spearman": _safe_spearman(e_obs, e_pred),
        "epistasis_pearson": _safe_pearson(e_obs, e_pred),
        "epistasis_sign_auroc": sign_auroc,
    }


def _compute_slice_metrics(
    variants: Sequence[BenchmarkVariant],
    scores: np.ndarray,
    indices: Sequence[int],
    *,
    top_k_fraction: float,
) -> dict[str, float | int | None]:
    y_true = np.asarray([variants[i].score for i in indices], dtype=np.float64)
    y_pred = np.asarray([scores[i] for i in indices], dtype=np.float64)

    bin_y: list[float] = []
    bin_s: list[float] = []
    for i in indices:
        bl = variants[i].bin_label
        if bl is not None and bl in (0.0, 1.0):
            bin_y.append(bl)
            bin_s.append(float(scores[i]))

    auroc = (
        _safe_auroc(np.asarray(bin_y, dtype=np.float64), np.asarray(bin_s, dtype=np.float64))
        if bin_y
        else None
    )
    tkp = float(top_k_precision(y_true, y_pred, fraction=top_k_fraction)) if y_true.size else None

    return {
        "n_variants": len(indices),
        "spearman": _safe_spearman(y_true, y_pred),
        "pearson": _safe_pearson(y_true, y_pred),
        "top_k_precision": tkp,
        "auroc": auroc,
    }


def _aggregate_slice_metrics(
    per_assay_slices: Sequence[Mapping[str, float | int | None]],
) -> dict[str, float | int | None]:
    return {
        "n_assays": len(per_assay_slices),
        "n_variants": sum(int(item["n_variants"] or 0) for item in per_assay_slices),
        "spearman": _mean_or_none([_opt_float(item["spearman"]) for item in per_assay_slices]),
        "pearson": _mean_or_none([_opt_float(item["pearson"]) for item in per_assay_slices]),
        "top_k_precision": _mean_or_none(
            [_opt_float(item["top_k_precision"]) for item in per_assay_slices]
        ),
        "auroc": _mean_or_none([_opt_float(item["auroc"]) for item in per_assay_slices]),
    }


def _opt_float(value: float | int | None) -> float | None:
    return float(value) if value is not None else None


def _apply_ctmc_len_norm(
    base_scores: np.ndarray,
    base_valid: np.ndarray,
    assay: BenchmarkAssay,
) -> tuple[np.ndarray, np.ndarray]:
    scores = base_scores.copy()
    valid_mask = base_valid.copy()
    wt_len = len(assay.wildtype)
    for idx, var in enumerate(assay.variants):
        if not valid_mask[idx]:
            continue
        val = float(scores[idx]) + (len(var.mutated_sequence) - wt_len) * _LOG_20
        if math.isfinite(val):
            scores[idx] = val
        else:
            scores[idx] = np.nan
            valid_mask[idx] = False
    return scores, valid_mask


def evaluate_vep_benchmark(
    assays: Sequence[BenchmarkAssay],
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    *,
    scorers: Sequence[str] = ("ctmc", "ctmc_len_norm", "wt_marginals"),
    t_vep: float = 0.05,
    batch_size: int = 32,
    top_k_fraction: float = 0.1,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate one or more scorers across normalized VEP/indel/epistasis assays."""
    if not scorers:
        raise ValueError("scorers must be non-empty.")
    for scorer in scorers:
        if scorer not in SUPPORTED_SCORERS:
            raise ValueError(f"Unknown scorer {scorer!r}; expected one of {SUPPORTED_SCORERS}.")
    if not 0.0 < top_k_fraction <= 1.0:
        raise ValueError(f"top_k_fraction must be in (0, 1]; got {top_k_fraction!r}.")
    if not math.isfinite(t_vep) or t_vep <= 0.0:
        raise ValueError(f"t_vep must be finite and > 0; got {t_vep!r}.")
    resolved_batch = _validate_positive_batch_size(batch_size)
    resolved_device = _resolve_device(model, device)
    max_seq_len = int(getattr(model.config, "max_position_embeddings", 2048)) - 2

    benchmarks = sorted({a.benchmark for a in assays})
    score_cols = sorted({a.score_column for a in assays if a.score_column})
    neg_flags = {bool(a.negated) for a in assays}

    raw_ctmc_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    cache_raw_ctmc = "ctmc" in scorers and "ctmc_len_norm" in scorers

    scorer_reports: dict[str, Any] = {}
    for scorer in scorers:
        overall_slices: list[dict[str, float | int | None]] = []
        by_vtype_slices: dict[str, list[dict[str, float | int | None]]] = defaultdict(list)
        by_cat_slices: dict[str, list[dict[str, float | int | None]]] = defaultdict(list)
        epi_items: list[dict[str, float | None]] = []
        per_assay: list[dict[str, Any]] = []

        n_variants_total = 0
        n_variants_scored = 0
        n_unscorable_indels = 0
        n_skipped_too_long = 0

        for assay_idx, assay in enumerate(assays):
            if scorer in _CTMC_SCORERS and assay_idx in raw_ctmc_cache:
                base_scores, base_valid = raw_ctmc_cache[assay_idx]
                if scorer == "ctmc_len_norm":
                    scores, valid_mask = _apply_ctmc_len_norm(base_scores, base_valid, assay)
                else:
                    scores, valid_mask = base_scores.copy(), base_valid.copy()
            elif scorer == "ctmc_len_norm" and cache_raw_ctmc:
                base_scores, base_valid = score_benchmark_assay(
                    assay,
                    model,
                    tokenizer,
                    resolved_device,
                    scorer="ctmc",
                    t_vep=t_vep,
                    batch_size=resolved_batch,
                )
                raw_ctmc_cache[assay_idx] = (base_scores, base_valid)
                scores, valid_mask = _apply_ctmc_len_norm(base_scores, base_valid, assay)
            else:
                scores, valid_mask = score_benchmark_assay(
                    assay,
                    model,
                    tokenizer,
                    resolved_device,
                    scorer=scorer,
                    t_vep=t_vep,
                    batch_size=resolved_batch,
                )
                if scorer == "ctmc" and cache_raw_ctmc:
                    raw_ctmc_cache[assay_idx] = (scores, valid_mask)
            wt_too_long = len(assay.wildtype) > max_seq_len
            n_variants_total += len(assay.variants)
            valid_indices: list[int] = []
            vtype_indices: dict[str, list[int]] = defaultdict(list)
            cat_indices: dict[str, list[int]] = defaultdict(list)

            for idx, var in enumerate(assay.variants):
                if valid_mask[idx]:
                    valid_indices.append(idx)
                    vtype_indices[var.variant_type].append(idx)
                    if var.variant_type in _INDEL_TYPES:
                        vtype_indices["all_indels"].append(idx)
                    if var.category:
                        cat_indices[var.category].append(idx)
                elif scorer in _MLM_SCORERS and var.variant_type in _INDEL_TYPES:
                    n_unscorable_indels += 1
                elif wt_too_long or len(var.mutated_sequence) > max_seq_len:
                    n_skipped_too_long += 1

            n_variants_scored += len(valid_indices)
            assay_overall: dict[str, float | int | None] | None = None
            if valid_indices:
                assay_overall = _compute_slice_metrics(
                    assay.variants, scores, valid_indices, top_k_fraction=top_k_fraction
                )
                overall_slices.append(assay_overall)

            for vtype_key in (*_VARIANT_TYPE_ORDER, "all_indels"):
                idxs = vtype_indices.get(vtype_key)
                if idxs:
                    by_vtype_slices[vtype_key].append(
                        _compute_slice_metrics(
                            assay.variants, scores, idxs, top_k_fraction=top_k_fraction
                        )
                    )

            for cat_key in sorted(cat_indices):
                by_cat_slices[cat_key].append(
                    _compute_slice_metrics(
                        assay.variants, scores, cat_indices[cat_key], top_k_fraction=top_k_fraction
                    )
                )

            epi = compute_epistasis_metrics(assay, scores, valid_mask)
            if epi is not None:
                epi_items.append(epi)

            per_assay.append(
                {
                    "assay_id": assay.assay_id,
                    "benchmark": assay.benchmark,
                    "score_column": assay.score_column,
                    "negated": assay.negated,
                    "n_variants": len(assay.variants),
                    "n_scored": len(valid_indices),
                    "metrics": assay_overall,
                    "epistasis": epi,
                }
            )

        epistasis_summary: dict[str, float | int | None] | None = None
        if epi_items:
            epistasis_summary = {
                "n_assays": len(epi_items),
                "n_epistasis_pairs": sum(int(item["n_epistasis_pairs"] or 0) for item in epi_items),
                "epistasis_spearman": _mean_or_none(
                    [item["epistasis_spearman"] for item in epi_items]
                ),
                "epistasis_pearson": _mean_or_none(
                    [item["epistasis_pearson"] for item in epi_items]
                ),
                "epistasis_sign_auroc": _mean_or_none(
                    [item["epistasis_sign_auroc"] for item in epi_items]
                ),
            }

        scorer_reports[scorer] = {
            "n_assays_scored": len(overall_slices),
            "n_variants_total": n_variants_total,
            "n_variants_scored": n_variants_scored,
            "n_unscorable_indels": n_unscorable_indels,
            "n_skipped_too_long": n_skipped_too_long,
            "overall": _aggregate_slice_metrics(overall_slices),
            "by_variant_type": {
                vtype_key: _aggregate_slice_metrics(by_vtype_slices[vtype_key])
                for vtype_key in (*_VARIANT_TYPE_ORDER, "all_indels")
                if vtype_key in by_vtype_slices
            },
            "by_category": {
                cat_key: _aggregate_slice_metrics(by_cat_slices[cat_key])
                for cat_key in sorted(by_cat_slices)
            },
            "epistasis": epistasis_summary,
            "per_assay": per_assay,
        }

    return {
        "benchmark": benchmarks[0] if len(benchmarks) == 1 else ("mixed" if benchmarks else None),
        "n_assays": len(assays),
        "score_column": score_cols[0] if len(score_cols) == 1 else None,
        "score_columns": score_cols,
        "negated": next(iter(neg_flags)) if len(neg_flags) == 1 else None,
        "t_vep": float(t_vep),
        "top_k_fraction": float(top_k_fraction),
        "scorers": scorer_reports,
    }


def _load_benchmark(
    benchmark: str,
    data_path: Path,
    *,
    max_assays: int | None,
    invert_scores: bool,
) -> list[BenchmarkAssay]:
    if benchmark == "indelome":
        return load_indelome_assays(data_path, max_assays=max_assays, invert_scores=invert_scores)
    if benchmark == "domainome":
        return load_domainome_assays(data_path, max_assays=max_assays, invert_scores=invert_scores)
    if benchmark == "tsuboyama":
        return load_tsuboyama_megascale_assays(
            data_path, max_assays=max_assays, invert_scores=invert_scores
        )
    raise ValueError(f"Unknown benchmark {benchmark!r}; expected one of {SUPPORTED_BENCHMARKS}.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.evo_eval.vep_benchmarks",
        description="Evaluate OPLM.evo on Indelome, Domainome 1.0, or Tsuboyama Mega-scale.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to HF checkpoint.")
    parser.add_argument(
        "--benchmark",
        choices=SUPPORTED_BENCHMARKS,
        required=True,
        help="External benchmark dataset schema.",
    )
    parser.add_argument(
        "--data-path", type=Path, required=True, help="CSV/TSV/Parquet file or dir."
    )
    parser.add_argument(
        "--scorers",
        type=str,
        default="ctmc,ctmc_len_norm,wt_marginals",
        help="Comma-separated scorer names.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument(
        "--invert-scores",
        action="store_true",
        help="Flip score signs (override default published sign convention).",
    )
    parser.add_argument("--max-assays", type=int, default=None, help="Optional cap on assays.")
    parser.add_argument("--t-vep", type=float, default=0.05, help="CTMC probe time.")
    parser.add_argument("--batch-size", type=int, default=32, help="Scoring batch size.")
    parser.add_argument(
        "--top-k-fraction",
        type=float,
        default=0.1,
        help="Top fraction for precision/recall metric.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device (defaults to cuda when available, else cpu).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point writing ``<out_dir>/vep_summary.json``."""
    args = _build_parser().parse_args(argv)
    scorers = tuple(s.strip() for s in args.scorers.split(",") if s.strip())
    if not scorers:
        raise ValueError("--scorers must name at least one scorer.")

    device = (
        torch.device(args.device)
        if args.device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    assays = _load_benchmark(
        args.benchmark,
        args.data_path,
        max_assays=args.max_assays,
        invert_scores=bool(args.invert_scores),
    )

    model = OplmForMaskedLM.from_pretrained(args.checkpoint).to(device).eval()
    tokenizer = get_tokenizer()

    report = evaluate_vep_benchmark(
        assays,
        model,
        tokenizer,
        scorers=scorers,
        t_vep=args.t_vep,
        batch_size=args.batch_size,
        top_k_fraction=args.top_k_fraction,
        device=device,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "vep_summary.json"
    summary_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
