"""Variant-effect loading.

Loads zero-shot variant-effect assays (e.g. ProteinGym) into
:class:`VariantAssay`, parsing and validating mutations against the wild-type
sequence. Scoring itself lives in the eval harness; this module only loads and
validates (docs/data.md, Other modalities).

The variant modality is **eval-only** and uses no MLM masking: scoring is
position-specific (masked-marginal) and is the eval harness's job. This module's
contract ends at producing validated :class:`VariantAssay` objects.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pyarrow.csv as pa_csv

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from pyarrow import Table

logger = logging.getLogger(__name__)

__all__ = [
    "IndelVariantAssay",
    "Mutation",
    "VariantAssay",
    "load_clinical_variant_assays",
    "load_indel_variant_assays",
    "load_variant_assays",
    "parse_mutation",
]

# Required/optional CSV columns (ProteinGym substitution-benchmark convention).
_MUTANT_COLUMN = "mutant"
_SCORE_COLUMN = "DMS_score"
_WILDTYPE_COLUMN = "wildtype"

# DMS-substitution benchmark optional columns. ``DMS_score_bin`` is the binarized
# fitness label (0/1) used for AUROC; ``mutated_sequence`` carries the full
# variant sequence and lets us reconstruct the wild-type when none is supplied.
_SCORE_BIN_COLUMN = "DMS_score_bin"
_MUTATED_SEQUENCE_COLUMN = "mutated_sequence"
_MUTATED_SEQUENCE_COLUMNS = (_MUTATED_SEQUENCE_COLUMN, "protein_sequence_mutated")

# Clinical-substitution benchmark columns: the label lives in a (misleadingly
# named) ``DMS_bin_score`` column as the categorical clinical significance, and
# the wild-type is the constant ``protein_sequence`` column. Clinical-indel
# CSVs in official ProteinGym use ``DMS_score_bin`` (and 3 ClinVar files use
# ``protein_sequence_mutated``).
_BIN_SCORE_COLUMN = "DMS_bin_score"
_CLINICAL_INDEL_SCORE_COLUMNS = (_BIN_SCORE_COLUMN, _SCORE_BIN_COLUMN)
_PROTEIN_SEQUENCE_COLUMN = "protein_sequence"
_CLINICAL_LABEL_MAP = {"PATHOGENIC": 1.0, "BENIGN": 0.0}
_CLINICAL_INDEL_LABEL_MAP = {
    "PATHOGENIC": 1.0,
    "1": 1.0,
    "1.0": 1.0,
    "BENIGN": 0.0,
    "0": 0.0,
    "0.0": 0.0,
}

_INDEL_DMS_WT_COLUMNS = (
    "wildtype",
    "target_seq",
    "wt_sequence",
    "wt_seq",
    "protein_sequence",
)
_INDEL_CLINICAL_WT_COLUMNS = (
    "protein_sequence",
    "wildtype",
    "target_seq",
    "wt_sequence",
    "wt_seq",
)
_REFERENCE_CSV_NAMES = frozenset(
    {
        "clinical_indels.csv",
        "clinical_substitutions.csv",
        "dms_indels.csv",
        "dms_substitutions.csv",
        "reference.csv",
        "references.csv",
        "wildtypes.csv",
        "metadata.csv",
    }
)
_REFERENCE_ID_COLUMNS = (
    "DMS_id",
    "DMS_filename",
    "assay_id",
    "assay_name",
    "assay",
    "name",
    "protein_id",
    "id",
)
_REFERENCE_WT_COLUMNS = (
    "target_seq",
    "wildtype",
    "wt_sequence",
    "wt_seq",
    "protein_sequence",
    "sequence",
)
_FASTA_SUFFIXES = (".fasta", ".fa", ".fna")
_WT_MUTANT_MARKERS = frozenset({"WT", "WILDTYPE", "WILD-TYPE"})

# Multi-mutant strings join single substitutions with a colon, e.g. "A42T:G50S".
_MULTI_MUTANT_SEP = ":"

# A single substitution token: <wt-aa><1-based-pos><mut-aa>, e.g. "A42T".
_MUTATION_RE = re.compile(r"([A-Za-z])([0-9]+)([A-Za-z])")


class Mutation(NamedTuple):
    """A single parsed point substitution (1-based position).

    Attributes:
        wt: Wild-type amino acid (one-letter, upper-cased).
        pos: 1-based residue position in the wild-type sequence.
        mut: Mutant amino acid (one-letter, upper-cased).
    """

    wt: str
    pos: int
    mut: str


@dataclass
class VariantAssay:
    """A single zero-shot variant-effect assay (one CSV file).

    Attributes:
        name: Assay id (the CSV filename stem).
        wildtype: One-letter wild-type sequence the mutations are defined against.
        mutations: Raw ``mutant`` strings, one per CSV row (``:``-joined for
            multi-mutants). Kept verbatim; the eval harness parses them at
            scoring time, but every one is validated against ``wildtype`` here.
        labels: The per-row score, aligned to ``mutations`` (``DMS_score`` for DMS
            assays; ``1.0``/``0.0`` for clinical Pathogenic/Benign).
        bin_labels: Optional binarized fitness label per row (``DMS_score_bin``,
            ``1.0``/``0.0``), aligned to ``mutations``. ``None`` when the source
            CSV has no such column (e.g. clinical assays).
    """

    name: str
    wildtype: str
    mutations: list[str]
    labels: list[float]
    bin_labels: list[float] | None = None


@dataclass
class IndelVariantAssay:
    """A single zero-shot indel variant-effect assay (one CSV file).

    Attributes:
        name: Assay id (the CSV filename stem).
        wildtype: One-letter wild-type sequence the variants are defined against.
        mutated_sequences: Full variant amino-acid sequences, one per CSV row.
        labels: Per-row target scores (``DMS_score`` for DMS assays;
            ``1.0``/``0.0`` for clinical Pathogenic/Benign).
        bin_labels: Optional binarized fitness labels (``DMS_score_bin``,
            ``1.0``/``0.0``), or ``None`` when absent.
    """

    name: str
    wildtype: str
    mutated_sequences: list[str]
    labels: np.ndarray
    bin_labels: np.ndarray | None = None


def parse_mutation(token: str) -> Mutation:
    """Parse a single substitution token like ``"A42T"`` into a :class:`Mutation`.

    Args:
        token: One substitution in ``<wt><pos><mut>`` form (1-based position),
            e.g. ``"A42T"``. Surrounding whitespace is ignored; amino-acid codes
            are upper-cased.

    Returns:
        The parsed :class:`Mutation` (``wt``, ``pos``, ``mut``).

    Raises:
        ValueError: If ``token`` is not a well-formed single substitution.
    """
    match = _MUTATION_RE.fullmatch(token.strip())
    if match is None:
        raise ValueError(
            f"malformed mutation token {token!r}; expected '<wt><pos><mut>' like 'A42T'"
        )
    wt, pos_str, mut = match.groups()
    pos = int(pos_str)
    if pos < 1:
        raise ValueError(f"mutation position must be 1-based and >= 1, got {pos} in {token!r}")
    return Mutation(wt=wt.upper(), pos=pos, mut=mut.upper())


def _split_mutant(mutant: str) -> list[str]:
    """Split a (possibly multi-) mutant string on ``:`` into single tokens."""
    return mutant.split(_MULTI_MUTANT_SEP)


def _validate_mutation(wildtype: str, mutation: Mutation, *, assay: str, token: str) -> None:
    """Validate one parsed substitution against the wild-type sequence.

    Args:
        wildtype: One-letter wild-type sequence.
        mutation: The parsed substitution to check.
        assay: Assay name (for error messages).
        token: The raw ``mutant`` string the substitution came from (for errors).

    Raises:
        ValueError: If the position is out of range, or the wild-type amino acid
            at ``mutation.pos`` disagrees with ``mutation.wt``.
    """
    idx = mutation.pos - 1  # 1-based -> 0-based index into wildtype
    if not 0 <= idx < len(wildtype):
        raise ValueError(
            f"[{assay}] mutation {token!r} position {mutation.pos} is out of range for a "
            f"wild-type of length {len(wildtype)}"
        )
    actual = wildtype[idx]
    if actual != mutation.wt:
        raise ValueError(
            f"[{assay}] mutation {token!r} expects wild-type {mutation.wt!r} at position "
            f"{mutation.pos}, but the sequence has {actual!r}"
        )


def _reconstruct_wildtype(name: str, columns: list[str], table: Table) -> str | None:
    """Reconstruct the wild-type from a ``mutated_sequence`` column, if possible.

    Real ProteinGym DMS CSVs carry no standalone wild-type, but each row's
    ``mutated_sequence`` is the wild-type with one (or more) substitutions
    applied. Reverting the first single-substitution row's mutant residue
    recovers the wild-type.

    Args:
        name: Assay name (unused except for symmetry; reserved for diagnostics).
        columns: The CSV's column names.
        table: The parsed pyarrow table.

    Returns:
        The reconstructed one-letter wild-type (upper-cased), or ``None`` if the
        CSV lacks a ``mutated_sequence`` column or any usable single-substitution
        row.
    """
    if _MUTATED_SEQUENCE_COLUMN not in columns or _MUTANT_COLUMN not in columns:
        return None

    mutants = table.column(_MUTANT_COLUMN).to_pylist()
    sequences = table.column(_MUTATED_SEQUENCE_COLUMN).to_pylist()
    for token, sequence in zip(mutants, sequences, strict=True):
        token = str(token)
        if _MULTI_MUTANT_SEP in token:
            continue
        mutation = parse_mutation(token)
        chars = list(str(sequence))
        idx = mutation.pos - 1
        if not 0 <= idx < len(chars):
            continue
        chars[idx] = mutation.wt
        return "".join(chars).upper()
    return None


def _resolve_wildtype(
    name: str,
    columns: list[str],
    table: Table,
    override: str | None,
    *,
    wildtype_column: str = _WILDTYPE_COLUMN,
) -> str:
    """Resolve the wild-type sequence for one assay.

    Resolution order (the documented accepted sources, docs/data.md, Other modalities):

    1. An explicit ``override`` (e.g. plumbed from
       ``EvalDatasetEntry.extra["wildtype"]`` / a sidecar) takes precedence.
    2. Otherwise a wild-type column in the CSV (``wildtype`` for DMS assays,
       ``protein_sequence`` for clinical assays), which must hold a single
       constant sequence repeated across rows.
    3. Otherwise, reconstruct it from a ``mutated_sequence`` column by reverting a
       single-substitution row (real ProteinGym DMS CSVs carry no standalone WT).

    Args:
        name: Assay name (for error messages).
        columns: The CSV's column names.
        table: The parsed pyarrow table (read for the wild-type column).
        override: Caller-supplied wild-type sequence, or ``None``.
        wildtype_column: Name of the constant per-file wild-type column to read
            when ``override`` is ``None``.

    Returns:
        The resolved one-letter wild-type sequence (upper-cased).

    Raises:
        ValueError: If no source supplies a wild-type, or the wild-type column
            is present but not constant across rows.
    """
    if override is not None:
        return override.strip().upper()

    if wildtype_column in columns:
        values = {str(v).strip() for v in table.column(wildtype_column).to_pylist()}
        if len(values) != 1:
            raise ValueError(
                f"[{name}] {wildtype_column!r} column must hold a single constant sequence, "
                f"found {len(values)} distinct values"
            )
        return values.pop().upper()

    reconstructed = _reconstruct_wildtype(name, columns, table)
    if reconstructed is not None:
        return reconstructed

    raise ValueError(
        f"[{name}] no wild-type sequence available: pass it via the `wildtypes` mapping "
        f"(e.g. EvalDatasetEntry.extra['wildtype']), add a {wildtype_column!r} column, or "
        f"include a {_MUTATED_SEQUENCE_COLUMN!r} column to reconstruct it from"
    )


def _parse_clinical_label(value: object) -> float:
    """Map a clinical-significance string to a float (Pathogenic→1.0, Benign→0.0).

    Args:
        value: A ``DMS_bin_score`` cell value (e.g. ``"Pathogenic"``); compared
            case-insensitively after stripping surrounding whitespace.

    Returns:
        ``1.0`` for Pathogenic (the positive class), ``0.0`` for Benign.

    Raises:
        ValueError: If ``value`` is not a recognized clinical-significance label.
    """
    key = str(value).strip().upper()
    if key not in _CLINICAL_LABEL_MAP:
        raise ValueError(
            f"unknown clinical label {value!r}; expected one of "
            f"{sorted(_CLINICAL_LABEL_MAP)} (case-insensitive)"
        )
    return _CLINICAL_LABEL_MAP[key]


def _load_single_assay(
    path: Path,
    wildtype_override: str | None,
    *,
    score_column: str = _SCORE_COLUMN,
    wildtype_column: str = _WILDTYPE_COLUMN,
    label_parser: Callable[[Any], float] = float,
    bin_column: str | None = None,
) -> VariantAssay:
    """Parse and validate one assay CSV into a :class:`VariantAssay`.

    Args:
        path: Path to the assay CSV.
        wildtype_override: Wild-type sequence supplied by the caller, or ``None``
            to resolve from ``wildtype_column``.
        score_column: Name of the column holding the per-row label.
        wildtype_column: Name of the constant wild-type column to resolve the
            wild-type from when ``wildtype_override`` is ``None``.
        label_parser: Callable mapping a raw label cell to ``float`` (defaults to
            ``float`` for continuous DMS scores; clinical assays pass a
            categorical parser).
        bin_column: Optional column holding a binarized fitness label; populated
            into :attr:`VariantAssay.bin_labels` when present. Missing column ->
            ``bin_labels`` stays ``None``.

    Returns:
        The parsed, WT-validated assay.

    Raises:
        ValueError: If required columns are missing, no wild-type is resolvable,
            a label fails to parse, or any mutation fails validation against the
            wild-type.
    """
    name = path.stem
    table = pa_csv.read_csv(str(path))
    columns = table.column_names

    missing = [c for c in (_MUTANT_COLUMN, score_column) if c not in columns]
    if missing:
        raise ValueError(f"[{name}] CSV missing required column(s) {missing}; found {columns}")

    mutations = [str(m) for m in table.column(_MUTANT_COLUMN).to_pylist()]
    labels = [label_parser(s) for s in table.column(score_column).to_pylist()]
    wildtype = _resolve_wildtype(
        name, columns, table, wildtype_override, wildtype_column=wildtype_column
    )

    bin_labels: list[float] | None = None
    if bin_column is not None and bin_column in columns:
        bin_labels = [float(v) for v in table.column(bin_column).to_pylist()]

    # Validate every (possibly multi-) mutant against the wild-type up front so
    # the eval harness can trust the loaded assay. Scoring is done downstream.
    for token in mutations:
        for mutation in (parse_mutation(part) for part in _split_mutant(token)):
            _validate_mutation(wildtype, mutation, assay=name, token=token)

    return VariantAssay(
        name=name,
        wildtype=wildtype,
        mutations=mutations,
        labels=labels,
        bin_labels=bin_labels,
    )


def _discover_variant_files(directory: Path) -> list[Path]:
    """Return ``*.csv`` files in ``directory``, sorted by filename for determinism."""
    files: Iterable[Path] = (p for p in directory.iterdir() if p.suffix.lower() == ".csv")
    return sorted(files, key=lambda p: p.name)


def load_variant_assays(
    directory: str | Path,
    *,
    wildtypes: Mapping[str, str] | None = None,
    max_assays: int | None = None,
) -> list[VariantAssay]:
    """Load every variant-effect assay CSV in a directory.

    One :class:`VariantAssay` is produced per CSV. Each CSV must have a
    ``mutant`` column (a single substitution like ``"A42T"`` or ``:``-joined
    multi-mutants) and a ``DMS_score`` column (float). The wild-type sequence is
    resolved per assay from, in order of precedence:

    1. The ``wildtypes`` mapping keyed by assay name (the CSV filename stem) —
       the route for ``EvalDatasetEntry.extra["wildtype"]`` or a sidecar.
    2. A ``wildtype`` column in the CSV (a single constant sequence per file).
    3. Reconstruction from a ``mutated_sequence`` column (the real ProteinGym DMS
       layout) by reverting a single-substitution row.

    A binarized fitness label is read into :attr:`VariantAssay.bin_labels` when a
    ``DMS_score_bin`` column is present (used by the DMS eval task's AUROC).

    Every mutation is parsed and validated against the wild-type at load time;
    a position out of range or a wild-type-residue mismatch raises ``ValueError``.

    Args:
        directory: Directory of assay CSV files.
        wildtypes: Optional mapping ``{assay_name: wildtype_sequence}`` (assay
            name = CSV filename stem). Takes precedence over the other WT sources.
        max_assays: Optional cap on the number of assays returned (applied after
            sorting by filename). ``None`` loads all.

    Returns:
        A list of validated :class:`VariantAssay`, ordered by filename.

    Raises:
        FileNotFoundError: If ``directory`` is not an existing directory.
        ValueError: If any assay is missing required columns, lacks a resolvable
            wild-type, or contains a mutation inconsistent with its wild-type.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"variant directory not found: {directory}")

    files = _discover_variant_files(directory)
    if max_assays is not None:
        files = files[:max_assays]

    overrides = wildtypes or {}
    assays = [
        _load_single_assay(p, overrides.get(p.stem), bin_column=_SCORE_BIN_COLUMN) for p in files
    ]
    logger.info("loaded %d variant assays from %s", len(assays), directory)
    return assays


def load_clinical_variant_assays(
    directory: str | Path,
    *,
    wildtypes: Mapping[str, str] | None = None,
    max_assays: int | None = None,
) -> list[VariantAssay]:
    """Load every clinical-substitution assay CSV in a directory.

    The clinical-substitution benchmark stores one protein per CSV. Each CSV must
    have a ``mutant`` column (a single substitution like ``"R46W"`` or ``:``-joined
    multi-mutants), a ``DMS_bin_score`` column holding the categorical clinical
    significance (``"Pathogenic"`` → ``1.0``, ``"Benign"`` → ``0.0``), and a
    ``protein_sequence`` column holding the wild-type. Unlike the DMS substitution
    format, the wild-type is taken directly from ``protein_sequence`` (a single
    constant sequence per file) — no reconstruction from ``mutated_sequence``.

    The wild-type is resolved per assay from, in order of precedence:

    1. The ``wildtypes`` mapping keyed by assay name (the CSV filename stem).
    2. The constant ``protein_sequence`` column.

    Every mutation is parsed and validated against the wild-type at load time;
    a position out of range or a wild-type-residue mismatch raises ``ValueError``.

    Args:
        directory: Directory of clinical assay CSV files.
        wildtypes: Optional mapping ``{assay_name: wildtype_sequence}`` (assay
            name = CSV filename stem). Takes precedence over ``protein_sequence``.
        max_assays: Optional cap on the number of assays returned (applied after
            sorting by filename). ``None`` loads all.

    Returns:
        A list of validated :class:`VariantAssay`, ordered by filename, whose
        ``labels`` are ``1.0`` (Pathogenic) / ``0.0`` (Benign).

    Raises:
        FileNotFoundError: If ``directory`` is not an existing directory.
        ValueError: If any assay is missing required columns, lacks a resolvable
            wild-type, contains an unrecognized clinical label, or contains a
            mutation inconsistent with its wild-type.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"variant directory not found: {directory}")

    files = _discover_variant_files(directory)
    if max_assays is not None:
        files = files[:max_assays]

    overrides = wildtypes or {}
    assays = [
        _load_single_assay(
            p,
            overrides.get(p.stem),
            score_column=_BIN_SCORE_COLUMN,
            wildtype_column=_PROTEIN_SEQUENCE_COLUMN,
            label_parser=_parse_clinical_label,
        )
        for p in files
    ]
    logger.info("loaded %d clinical variant assays from %s", len(assays), directory)
    return assays


def _parse_clinical_indel_label(value: object) -> float:
    """Map clinical indel significance (``PATHOGENIC``/``BENIGN`` or ``1``/``0``) to float."""
    if isinstance(value, bool):
        raise ValueError(f"unknown clinical label {value!r}; expected PATHOGENIC/BENIGN or 1/0")
    key = str(value).strip().upper()
    if key not in _CLINICAL_INDEL_LABEL_MAP:
        raise ValueError(f"unknown clinical label {value!r}; expected PATHOGENIC/BENIGN or 1/0")
    return _CLINICAL_INDEL_LABEL_MAP[key]


def _parse_fasta(path: Path) -> list[tuple[str, str]]:
    """Parse ``(header, sequence)`` records from a FASTA file."""
    entries: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                seq = "".join(chunks).upper()
                if seq:
                    entries.append((header, seq))
            header = line[1:].strip()
            chunks = []
        else:
            chunks.append(line)
    if header is not None:
        seq = "".join(chunks).upper()
        if seq:
            entries.append((header, seq))
    return entries


def _collect_fasta_wildtypes(
    search_dir: Path,
    *,
    excluded_stems: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Collect ``{sequence_id: sequence}`` from shared FASTA files in ``search_dir``."""
    mapping: dict[str, str] = {}
    if not search_dir.is_dir():
        return mapping
    fasta_files = sorted(
        (
            p
            for p in search_dir.iterdir()
            if p.is_file() and p.suffix.lower() in _FASTA_SUFFIXES and p.stem not in excluded_stems
        ),
        key=lambda p: p.name,
    )
    for fasta_path in fasta_files:
        for header, seq in _parse_fasta(fasta_path):
            if not header:
                continue
            token = header.split()[0]
            for key in (header, token, Path(token).stem):
                if key and key not in mapping:
                    mapping[key] = seq
    return mapping


def _resolve_companion_fasta_wt(
    assay_name: str, search_dir: Path, shared: Mapping[str, str]
) -> str | None:
    """Resolve an assay's wild-type from a per-assay or shared FASTA in ``search_dir``."""
    if search_dir.is_dir():
        for suffix in _FASTA_SUFFIXES:
            candidate = search_dir / f"{assay_name}{suffix}"
            if candidate.is_file():
                entries = _parse_fasta(candidate)
                if len(entries) == 1:
                    return entries[0][1]
                for header, seq in entries:
                    token = header.split()[0] if header else ""
                    if assay_name in (header, token, Path(token).stem):
                        return seq
    return shared.get(assay_name)


def _is_reference_csv(
    csv_path: Path, columns: Sequence[str], *, score_columns: Sequence[str]
) -> bool:
    """Return True when ``csv_path`` is a companion WT reference table rather than an assay."""
    col_set = set(columns)
    if any(col in col_set for col in _MUTATED_SEQUENCE_COLUMNS):
        return False
    if csv_path.name.lower() in _REFERENCE_CSV_NAMES:
        return True
    has_id = any(col in col_set for col in _REFERENCE_ID_COLUMNS)
    has_wt = any(col in col_set for col in _REFERENCE_WT_COLUMNS)
    return has_id and has_wt and not any(col in col_set for col in score_columns)


def _read_reference_csv(csv_path: Path) -> dict[str, str]:
    """Extract ``{assay_id: wildtype_sequence}`` entries from a reference CSV."""
    table = pa_csv.read_csv(str(csv_path))
    columns = table.column_names
    id_cols = [col for col in _REFERENCE_ID_COLUMNS if col in columns]
    wt_col = next((col for col in _REFERENCE_WT_COLUMNS if col in columns), None)
    if not id_cols or wt_col is None:
        return {}
    mapping: dict[str, str] = {}
    wt_values = table.column(wt_col).to_pylist()
    id_lists = [table.column(col).to_pylist() for col in id_cols]
    for row_idx, raw_wt in enumerate(wt_values):
        if raw_wt is None:
            continue
        seq = str(raw_wt).strip().upper()
        if not seq:
            continue
        for id_list in id_lists:
            raw_id = id_list[row_idx]
            if raw_id is None:
                continue
            key = str(raw_id).strip()
            if not key:
                continue
            mapping.setdefault(key, seq)
            stem = Path(key).stem
            if stem:
                mapping.setdefault(stem, seq)
    return mapping


def _infer_consensus_wildtype(
    mutated_sequences: Sequence[str],
    columns: Sequence[str],
    table: Table,
) -> str:
    """Infer a fallback wild-type sequence from ``mutated_sequences``."""
    if _MUTANT_COLUMN in columns:
        mutants = table.column(_MUTANT_COLUMN).to_pylist()
        for raw_mut, seq in zip(mutants, mutated_sequences, strict=True):
            if raw_mut is not None and str(raw_mut).strip().upper() in _WT_MUTANT_MARKERS:
                return seq

    length_counts = Counter(len(seq) for seq in mutated_sequences)
    best_len = max(length_counts, key=lambda length: (length_counts[length], length))
    subset = [seq for seq in mutated_sequences if len(seq) == best_len]
    return "".join(
        Counter(seq[pos] for seq in subset).most_common(1)[0][0] for pos in range(best_len)
    )


def _resolve_indel_wildtype(
    name: str,
    columns: Sequence[str],
    table: Table,
    mutated_sequences: Sequence[str],
    *,
    wildtype_override: str | None,
    wt_column_candidates: Sequence[str],
    ref_wildtypes: Mapping[str, str],
    search_dir: Path,
    fasta_wildtypes: Mapping[str, str],
) -> str:
    """Resolve an indel assay's wild-type sequence using documented precedence."""
    if wildtype_override is not None:
        wt = wildtype_override.strip().upper()
        if not wt:
            raise ValueError(f"[{name}] explicit wild-type override must not be empty")
        return wt

    for wt_col in wt_column_candidates:
        if wt_col not in columns:
            continue
        raw_vals = table.column(wt_col).to_pylist()
        values = {str(v).strip().upper() for v in raw_vals if v is not None and str(v).strip()}
        if len(values) != 1:
            raise ValueError(
                f"[{name}] {wt_col!r} column must hold a single constant sequence, "
                f"found {len(values)} distinct values"
            )
        return values.pop()

    if name in ref_wildtypes:
        return ref_wildtypes[name]

    fasta_wt = _resolve_companion_fasta_wt(name, search_dir, fasta_wildtypes)
    if fasta_wt is not None:
        return fasta_wt

    logger.warning(
        "[%s] no explicit wild-type source found; inferring fallback consensus wild-type",
        name,
    )
    return _infer_consensus_wildtype(mutated_sequences, columns, table)


def _load_single_indel_assay(
    path: Path,
    *,
    clinical: bool,
    wildtype_override: str | None,
    ref_wildtypes: Mapping[str, str],
    fasta_wildtypes: Mapping[str, str],
) -> IndelVariantAssay:
    """Parse one DMS or clinical indel CSV into an :class:`IndelVariantAssay`."""
    name = path.stem
    table = pa_csv.read_csv(str(path))
    columns = table.column_names
    mut_seq_col = next((c for c in _MUTATED_SEQUENCE_COLUMNS if c in columns), None)
    score_candidates = _CLINICAL_INDEL_SCORE_COLUMNS if clinical else (_SCORE_COLUMN,)
    score_column = next((c for c in score_candidates if c in columns), None)

    missing: list[str] = []
    if mut_seq_col is None:
        missing.append(_MUTATED_SEQUENCE_COLUMN)
    if score_column is None:
        missing.append(
            score_candidates[0] if len(score_candidates) == 1 else " or ".join(score_candidates)
        )
    if missing:
        raise ValueError(f"[{name}] CSV missing required column(s) {missing}; found {columns}")
    assert mut_seq_col is not None and score_column is not None
    if table.num_rows == 0:
        raise ValueError(f"[{name}] indel assay CSV has no rows")

    raw_seqs = table.column(mut_seq_col).to_pylist()
    mutated_sequences: list[str] = []
    for row_idx, raw_seq in enumerate(raw_seqs):
        if raw_seq is None:
            raise ValueError(f"[{name}] null mutated_sequence at row {row_idx}")
        seq = str(raw_seq).strip().upper()
        if not seq:
            raise ValueError(f"[{name}] empty mutated_sequence at row {row_idx}")
        mutated_sequences.append(seq)

    raw_scores = table.column(score_column).to_pylist()
    if clinical:
        labels = np.asarray([_parse_clinical_indel_label(v) for v in raw_scores], dtype=np.float64)
    else:
        parsed_scores: list[float] = []
        for row_idx, val in enumerate(raw_scores):
            if val is None or isinstance(val, bool):
                raise ValueError(f"[{name}] invalid {score_column} {val!r} at row {row_idx}")
            parsed_scores.append(float(val))
        labels = np.asarray(parsed_scores, dtype=np.float64)

    bin_labels: np.ndarray | None = None
    if not clinical and _SCORE_BIN_COLUMN in columns:
        raw_bins = table.column(_SCORE_BIN_COLUMN).to_pylist()
        if not all(v is None or str(v).strip() == "" for v in raw_bins):
            if any(v is None or str(v).strip() == "" for v in raw_bins):
                logger.warning(
                    "[%s] ignoring incomplete %s column containing null entries",
                    name,
                    _SCORE_BIN_COLUMN,
                )
            else:
                bin_labels = np.asarray([float(v) for v in raw_bins], dtype=np.float64)

    wt_cols = _INDEL_CLINICAL_WT_COLUMNS if clinical else _INDEL_DMS_WT_COLUMNS
    wildtype = _resolve_indel_wildtype(
        name,
        columns,
        table,
        mutated_sequences,
        wildtype_override=wildtype_override,
        wt_column_candidates=wt_cols,
        ref_wildtypes=ref_wildtypes,
        search_dir=path.parent,
        fasta_wildtypes=fasta_wildtypes,
    )
    return IndelVariantAssay(
        name=name,
        wildtype=wildtype,
        mutated_sequences=mutated_sequences,
        labels=labels,
        bin_labels=bin_labels,
    )


def load_indel_variant_assays(
    path: str | Path,
    *,
    wildtypes: Mapping[str, str] | None = None,
    max_assays: int | None = None,
    clinical: bool = False,
) -> list[IndelVariantAssay]:
    """Load ProteinGym DMS or clinical indel assay CSVs from a file or directory.

    Supports both single CSV files and directories of CSVs, automatically skipping
    companion reference CSVs (e.g. ``DMS_indels.csv`` / ``clinical_indels.csv`` /
    ``reference.csv``) while using their ``DMS_id`` -> ``target_seq`` entries for
    wild-type lookup. Accepts ``mutated_sequence`` or ``protein_sequence_mutated``
    for variant sequences and, when ``clinical=True``, either ``DMS_bin_score`` or
    ``DMS_score_bin`` for pathogenicity labels.

    Wild-type resolution order per assay:
        1. Explicit ``wildtypes`` mapping entry keyed by assay filename stem.
        2. Constant in-CSV wild-type column (``wildtype``/``target_seq``/``wt_sequence``/
           ``wt_seq``/``protein_sequence``).
        3. Companion reference CSV (e.g. ``DMS_indels.csv``, ``clinical_indels.csv``,
           or ``reference.csv`` in the same directory or sibling/parent ``reference_files/``).
        4. Companion per-assay ``<assay_name>.fasta`` or shared FASTA in the directory.
        5. Deterministic consensus/longest-length fallback inferred from
           the mutated sequences when no explicit wild-type source exists.
    """
    if max_assays is not None and max_assays < 0:
        raise ValueError(f"max_assays must be >= 0 when provided, got {max_assays}")

    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"indel variant path not found: {resolved}")

    score_columns = _CLINICAL_INDEL_SCORE_COLUMNS if clinical else (_SCORE_COLUMN,)
    ref_wildtypes: dict[str, str] = {}

    if resolved.is_file():
        search_dir = resolved.parent
        for sibling in _discover_variant_files(search_dir):
            if sibling == resolved:
                continue
            cols = pa_csv.open_csv(str(sibling)).schema.names
            if _is_reference_csv(sibling, cols, score_columns=score_columns):
                ref_wildtypes.update(_read_reference_csv(sibling))
        assay_files = [resolved]
    elif resolved.is_dir():
        search_dir = resolved
        assay_files = []
        for csv_path in _discover_variant_files(resolved):
            cols = pa_csv.open_csv(str(csv_path)).schema.names
            if _is_reference_csv(csv_path, cols, score_columns=score_columns):
                ref_wildtypes.update(_read_reference_csv(csv_path))
                continue
            assay_files.append(csv_path)
    else:
        raise FileNotFoundError(f"expected a CSV file or directory of CSVs, got {resolved}")

    # Also check ProteinGym's standard sibling/parent ``reference_files/`` directory
    # (e.g. ``ProteinGym/DMS/indels`` -> ``ProteinGym/reference_files/DMS_indels.csv``
    # or ``ProteinGym/clinical/indels`` -> ``ProteinGym/reference_files/clinical_indels.csv``).
    for candidate_dir in (
        search_dir.parent / "reference_files",
        search_dir.parent.parent / "reference_files",
    ):
        if not candidate_dir.is_dir():
            continue
        for ref_csv in _discover_variant_files(candidate_dir):
            cols = pa_csv.open_csv(str(ref_csv)).schema.names
            if _is_reference_csv(ref_csv, cols, score_columns=score_columns):
                for key, seq in _read_reference_csv(ref_csv).items():
                    ref_wildtypes.setdefault(key, seq)

    if max_assays is not None:
        assay_files = assay_files[:max_assays]
    if not assay_files:
        return []

    assay_stems = frozenset(p.stem for p in assay_files)
    fasta_wildtypes = _collect_fasta_wildtypes(search_dir, excluded_stems=assay_stems)
    overrides = wildtypes or {}
    assays = [
        _load_single_indel_assay(
            csv_path,
            clinical=clinical,
            wildtype_override=overrides.get(csv_path.stem),
            ref_wildtypes=ref_wildtypes,
            fasta_wildtypes=fasta_wildtypes,
        )
        for csv_path in assay_files
    ]
    logger.info("loaded %d indel variant assays from %s", len(assays), resolved)
    return assays
