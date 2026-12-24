"""In-training Layer 2 evolutionary bridge evaluation task (Tier 1).

Evaluates held-out Layer 2 Parquet shards (single file, directory, or nested
``{short,medium,deep}/shard-*.parquet`` tree) on a fixed deterministic seed and
reports Bregman loss breakdowns (including Mode 1a vs. Mode 1b), overall/per-op/
per-bin rate calibration, AA distribution entropies, Mode 1a budget MAE,
Chapman-Kolmogorov (0.6 vs 2 x 0.3) rollout consistency, lightweight autonomous
and controllable rollout probes, and optional mini-tree conservation/site-rate
diagnostics when ``trees_dir`` is configured.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import logging
import math
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pyarrow.parquet as pq
import torch

from oplm.data import get_tokenizer
from oplm.data.sequence.collate import tokenize_and_pad
from oplm.eval.metrics.ranking import spearman_corr
from oplm.eval.registry import register_eval_task
from oplm.eval.tasks.base import EvalTask
from oplm.eval.tasks.variant_scoring import gather_objects, resolved_max_position_embeddings
from oplm.evo.bridge import BridgeSample, sample_evo_bridge
from oplm.evo.data import collate_evo_batch
from oplm.evo.sampler import EvolveConfig, evolve_batch, evolve_sequence
from oplm.model.evo_modules import EVO_AA_ORDER, EvoRateOutputs

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from accelerate import Accelerator

    from oplm.config import EvalDatasetEntry, OplmConfig
    from oplm.model import OplmForMaskedLM, OplmTokenizerFast

logger = logging.getLogger(__name__)

_PARQUET_SUFFIXES = frozenset({".parquet", ".parq", ".pq"})
_REQUIRED_PAIR_COLUMNS = ("seq_a", "seq_b", "cigar", "distance_t")
_MIN_T_REM = 1e-6
_MIN_RATE = 1e-12
_SHORT_MAX_T = 0.20
_MEDIUM_MAX_T = 0.70

_EVO_AA_INDEX: dict[str, int] = {aa: idx for idx, aa in enumerate(EVO_AA_ORDER)}
_CONSERVATION_ALPHABET: tuple[str, ...] = (*EVO_AA_ORDER, "-")
_CONSERVATION_INDEX: dict[str, int] = {ch: idx for idx, ch in enumerate(_CONSERVATION_ALPHABET)}
_NEWICK_LABEL_STOP = frozenset("(),:;'\"")
_NEWICK_LENGTH_STOP = frozenset("(),:; \t\r\n")
_ALIGNMENT_SUFFIXES: tuple[str, ...] = (".a3m", ".a3m.gz", ".fasta", ".fa")

_ROLLOUT_T03_METRICS = frozenset(
    {
        "rollout_len_ratio_t03",
        "rollout_seq_id_t03",
        "rollout_blosum62_t03",
        "rollout_aa_jsd_t03",
    }
)
_ROLLOUT_T06_METRICS = frozenset({"rollout_len_ratio_t06", "rollout_seq_id_t06"})
_ROLLOUT_MODE1A_METRICS = frozenset({"rollout_mode1a_id_mae", "rollout_lock_preserved"})
_ROLLOUT_METRICS = _ROLLOUT_T03_METRICS | _ROLLOUT_T06_METRICS | _ROLLOUT_MODE1A_METRICS

_TREE_METRICS: tuple[str, ...] = ("mini_tree_jsd", "mini_tree_site_rate_spearman")
_TREE_METRIC_SET = frozenset(_TREE_METRICS)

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
class EvoBridgeTaskConfig:
    """Typed ``evo_bridge`` eval knobs parsed from ``EvalDatasetEntry.extra``."""

    seed: int = 42
    max_pairs: int | None = None
    batch_size: int = 32
    ck_num_sequences: int = 256
    ck_dt_max: float = 0.05
    rollout_num_sequences: int = 64
    trees_dir: str | None = None
    tree_max_families: int = 16
    tree_max_leaves: int = 32

    @classmethod
    def from_extra(cls, extra: dict[str, Any]) -> EvoBridgeTaskConfig:
        """Build and validate ``EvoBridgeTaskConfig`` from ``extra``."""
        int_keys = (
            "seed",
            "max_pairs",
            "batch_size",
            "ck_num_sequences",
            "rollout_num_sequences",
            "tree_max_families",
            "tree_max_leaves",
        )
        for key in int_keys:
            if key in extra and extra[key] is not None and isinstance(extra[key], bool):
                raise ValueError(f"evo_bridge {key!r} must be an integer, got bool")
        if "ck_dt_max" in extra and isinstance(extra["ck_dt_max"], bool):
            raise ValueError("evo_bridge 'ck_dt_max' must be a float, got bool")

        raw_trees_dir = extra.get("trees_dir")
        trees_dir: str | None
        if raw_trees_dir is None:
            trees_dir = None
        else:
            if not isinstance(raw_trees_dir, str) or not raw_trees_dir.strip():
                raise ValueError(
                    f"evo_bridge 'trees_dir' must be a non-empty path string or null, "
                    f"got {raw_trees_dir!r}"
                )
            trees_dir = raw_trees_dir.strip()

        raw_max_pairs = extra.get("max_pairs")
        cfg = cls(
            seed=int(extra.get("seed", 42)),
            max_pairs=int(raw_max_pairs) if raw_max_pairs is not None else None,
            batch_size=int(extra.get("batch_size", 32)),
            ck_num_sequences=int(extra.get("ck_num_sequences", 256)),
            ck_dt_max=float(extra.get("ck_dt_max", 0.05)),
            rollout_num_sequences=int(extra.get("rollout_num_sequences", 64)),
            trees_dir=trees_dir,
            tree_max_families=int(extra.get("tree_max_families", 16)),
            tree_max_leaves=int(extra.get("tree_max_leaves", 32)),
        )
        if cfg.seed < 0:
            raise ValueError(f"evo_bridge 'seed' must be >= 0, got {cfg.seed}")
        if cfg.max_pairs is not None and cfg.max_pairs < 0:
            raise ValueError(f"evo_bridge 'max_pairs' must be >= 0, got {cfg.max_pairs}")
        if not 1 <= cfg.batch_size <= 1024:
            raise ValueError(f"evo_bridge 'batch_size' must be in [1, 1024], got {cfg.batch_size}")
        if cfg.ck_num_sequences < 0:
            raise ValueError(
                f"evo_bridge 'ck_num_sequences' must be >= 0, got {cfg.ck_num_sequences}"
            )
        if not math.isfinite(cfg.ck_dt_max) or cfg.ck_dt_max <= 0.0:
            raise ValueError(f"evo_bridge 'ck_dt_max' must be finite and > 0, got {cfg.ck_dt_max}")
        if cfg.rollout_num_sequences < 0:
            raise ValueError(
                f"evo_bridge 'rollout_num_sequences' must be >= 0, got {cfg.rollout_num_sequences}"
            )
        if cfg.tree_max_families < 1:
            raise ValueError(
                f"evo_bridge 'tree_max_families' must be >= 1, got {cfg.tree_max_families}"
            )
        if cfg.tree_max_leaves < 2:
            raise ValueError(
                f"evo_bridge 'tree_max_leaves' must be >= 2, got {cfg.tree_max_leaves}"
            )
        return cfg


@dataclass(frozen=True)
class _TreeNode:
    """Internal phylogenetic tree node parsed from Newick."""

    name: str
    branch_length: float
    children: tuple[_TreeNode, ...] = ()


@dataclass(frozen=True)
class _TreeFamily:
    """Loaded held-out family entry for mini-tree simulation and site-rate probes."""

    family_id: str
    root_seq: str
    newick: str
    real_msa: tuple[str, ...]


class _NewickParser:
    """Minimal self-contained recursive-descent Newick parser."""

    def __init__(self, text: str) -> None:
        self._s = text
        self._n = len(text)
        self._pos = 0

    def _skip_ws(self) -> None:
        while self._pos < self._n and self._s[self._pos].isspace():
            self._pos += 1

    def _parse_quoted_label(self) -> str:
        quote = self._s[self._pos]
        self._pos += 1
        chars: list[str] = []
        while self._pos < self._n:
            ch = self._s[self._pos]
            if ch == quote:
                if self._pos + 1 < self._n and self._s[self._pos + 1] == quote:
                    chars.append(quote)
                    self._pos += 2
                    continue
                self._pos += 1
                return "".join(chars)
            chars.append(ch)
            self._pos += 1
        raise ValueError("Unterminated quoted label in Newick string.")

    def _parse_label(self, *, allow_empty: bool) -> str:
        self._skip_ws()
        if self._pos >= self._n:
            if allow_empty:
                return ""
            raise ValueError("Expected leaf label before end of Newick string.")
        ch = self._s[self._pos]
        if ch in ("'", '"'):
            label = self._parse_quoted_label()
            if not label and not allow_empty:
                raise ValueError("Leaf label must not be empty.")
            return label
        start = self._pos
        while self._pos < self._n and self._s[self._pos] not in _NEWICK_LABEL_STOP:
            self._pos += 1
        label = self._s[start : self._pos].strip()
        if not label and not allow_empty:
            raise ValueError(f"Expected non-empty leaf label at position {start}.")
        return label

    def _parse_branch_length(self) -> float:
        self._skip_ws()
        if self._pos >= self._n or self._s[self._pos] != ":":
            return 0.0
        self._pos += 1
        self._skip_ws()
        start = self._pos
        while self._pos < self._n and self._s[self._pos] not in _NEWICK_LENGTH_STOP:
            self._pos += 1
        token = self._s[start : self._pos]
        if not token:
            raise ValueError(f"Missing branch length after ':' at position {start}.")
        try:
            value = float(token)
        except ValueError as exc:
            raise ValueError(f"Invalid branch length {token!r} at position {start}.") from exc
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"Branch length must be finite and >= 0; got {value!r}.")
        return value

    def _parse_subtree(self) -> _TreeNode:
        self._skip_ws()
        if self._pos >= self._n:
            raise ValueError("Unexpected end of Newick string while parsing subtree.")
        if self._s[self._pos] == "(":
            self._pos += 1
            children: list[_TreeNode] = [self._parse_subtree()]
            while True:
                self._skip_ws()
                if self._pos < self._n and self._s[self._pos] == ",":
                    self._pos += 1
                    children.append(self._parse_subtree())
                else:
                    break
            self._skip_ws()
            if self._pos >= self._n or self._s[self._pos] != ")":
                raise ValueError(f"Expected ')' at position {self._pos}.")
            self._pos += 1
            name = self._parse_label(allow_empty=True)
            branch_length = self._parse_branch_length()
            return _TreeNode(name=name, branch_length=branch_length, children=tuple(children))
        name = self._parse_label(allow_empty=False)
        branch_length = self._parse_branch_length()
        return _TreeNode(name=name, branch_length=branch_length, children=())

    def parse(self) -> _TreeNode:
        self._skip_ws()
        if self._pos >= self._n:
            raise ValueError("Newick string must not be empty.")
        root = self._parse_subtree()
        self._skip_ws()
        if self._pos >= self._n or self._s[self._pos] != ";":
            raise ValueError("Newick string must terminate with ';'.")
        self._pos += 1
        self._skip_ws()
        if self._pos != self._n:
            raise ValueError(f"Unexpected trailing characters at position {self._pos}.")
        return root


def _parse_newick(text: str) -> _TreeNode:
    return _NewickParser(text).parse()


def _collect_leaf_names(node: _TreeNode) -> list[str]:
    if not node.children:
        return [node.name]
    out: list[str] = []
    for child in node.children:
        out.extend(_collect_leaf_names(child))
    return out


def _prune_tree(node: _TreeNode, keep: set[str]) -> _TreeNode | None:
    """Prune ``node`` to ``keep`` leaves while preserving exact root-to-leaf branch lengths."""
    if not node.children:
        return node if node.name in keep else None
    kept: list[_TreeNode] = []
    for child in node.children:
        pruned = _prune_tree(child, keep)
        if pruned is not None:
            kept.append(pruned)
    if not kept:
        return None
    if len(kept) == 1:
        only = kept[0]
        return _TreeNode(
            name=only.name,
            branch_length=node.branch_length + only.branch_length,
            children=only.children,
        )
    return _TreeNode(name=node.name, branch_length=node.branch_length, children=tuple(kept))


def _simulate_tree_leaves(
    root_seq: str,
    tree: _TreeNode,
    evolve_fn: Callable[[str, float], str],
) -> list[str]:
    """Simulate leaf sequences top-down along ``tree`` starting at ``root_seq``."""
    leaves: list[str] = []

    def _walk(node: _TreeNode, current_seq: str) -> None:
        if not node.children:
            leaves.append(current_seq)
            return
        for child in node.children:
            child_seq = (
                evolve_fn(current_seq, child.branch_length)
                if child.branch_length > 0.0
                else current_seq
            )
            _walk(child, child_seq)

    start_seq = evolve_fn(root_seq, tree.branch_length) if tree.branch_length > 0.0 else root_seq
    _walk(tree, start_seq)
    return leaves


def _read_alignment_sequences(path: Path) -> list[str]:
    """Read aligned sequences from ``.a3m``/``.a3m.gz``/``.fa``/``.fasta``."""
    is_a3m = path.name.lower().endswith((".a3m", ".a3m.gz"))
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            text = handle.read()
    else:
        text = path.read_text(encoding="utf-8")

    seqs: list[str] = []
    chunks: list[str] = []
    in_record = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if in_record and chunks:
                seqs.append("".join(chunks))
            chunks = []
            in_record = True
        elif in_record:
            if is_a3m:
                chunks.append("".join(ch for ch in line if not ch.islower()))
            else:
                chunks.append(line.upper())
    if in_record and chunks:
        seqs.append("".join(chunks))
    return [seq.replace(".", "-").upper() for seq in seqs if seq]


def _load_tree_families(
    trees_path: Path,
    *,
    max_families: int,
    seed: int,
    max_seq_len: int,
) -> list[_TreeFamily]:
    """Discover held-out PEINT tree+MSA families from a directory or JSON/JSONL manifest."""
    if not trees_path.exists():
        raise FileNotFoundError(f"evo_bridge trees_dir not found: {trees_path}")

    families: list[_TreeFamily] = []
    json_path: Path | None = None
    if trees_path.is_file() and trees_path.suffix.lower() in {".json", ".jsonl"}:
        json_path = trees_path
    elif trees_path.is_dir():
        nwk_files = sorted(trees_path.rglob("*.nwk"))
        if nwk_files:
            for nwk_path in nwk_files:
                family_id = nwk_path.stem
                aln_path: Path | None = None
                for suffix in _ALIGNMENT_SUFFIXES:
                    candidate = nwk_path.parent / f"{family_id}{suffix}"
                    if candidate.is_file():
                        aln_path = candidate
                        break
                if aln_path is None:
                    continue
                msa = _read_alignment_sequences(aln_path)
                if len(msa) < 2:
                    continue
                root_seq = msa[0].replace("-", "").replace(".", "").upper()
                if not (1 <= len(root_seq) <= max_seq_len):
                    continue
                newick_text = nwk_path.read_text(encoding="utf-8").strip()
                if not newick_text:
                    continue
                families.append(
                    _TreeFamily(
                        family_id=family_id,
                        root_seq=root_seq,
                        newick=newick_text,
                        real_msa=tuple(msa),
                    )
                )
        else:
            candidate_json = trees_path / "peint_families.json"
            if candidate_json.is_file():
                json_path = candidate_json
            else:
                json_files = sorted(
                    p
                    for p in trees_path.iterdir()
                    if p.is_file() and p.suffix.lower() in {".json", ".jsonl"}
                )
                if len(json_files) == 1:
                    json_path = json_files[0]

    if json_path is not None:
        text = json_path.read_text(encoding="utf-8")
        if json_path.suffix.lower() == ".jsonl":
            raw_items: Any = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            payload = json.loads(text)
            raw_items = (
                payload["families"]
                if isinstance(payload, dict) and "families" in payload
                else payload
            )
        if not isinstance(raw_items, list):
            raise ValueError(f"Unsupported families manifest format in {json_path}.")
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            real_msa = item.get("real_msa")
            if not real_msa or len(real_msa) < 2:
                continue
            root_seq = str(item["root_seq"]).replace("-", "").replace(".", "").upper()
            if not (1 <= len(root_seq) <= max_seq_len):
                continue
            families.append(
                _TreeFamily(
                    family_id=str(item["family_id"]),
                    root_seq=root_seq,
                    newick=str(item["newick"]).strip(),
                    real_msa=tuple(str(row).replace(".", "-").upper() for row in real_msa),
                )
            )

    families.sort(key=lambda fam: fam.family_id)
    if len(families) > max_families:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 29]))
        chosen = sorted(rng.choice(len(families), size=max_families, replace=False).tolist())
        families = [families[idx] for idx in chosen]
    return families


def _align_leaves_to_root_fast(root_seq: str, leaves: Sequence[str]) -> list[str]:
    """Project leaf sequences onto ``root_seq`` match columns using ``SequenceMatcher``."""
    root_len = len(root_seq)
    aligned: list[str] = []
    for leaf in leaves:
        if leaf == root_seq:
            aligned.append(root_seq)
            continue
        cols = ["-"] * root_len
        matcher = SequenceMatcher(None, root_seq, leaf, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    cols[i1 + k] = root_seq[i1 + k]
            elif tag == "replace":
                span = min(i2 - i1, j2 - j1)
                for k in range(span):
                    cols[i1 + k] = leaf[j1 + k]
        aligned.append("".join(cols))
    return aligned


def _project_real_msa_to_root(root_seq: str, real_msa: Sequence[str]) -> list[str]:
    """Project ``real_msa`` onto ``root_seq``'s ungapped match columns."""
    root_len = len(root_seq)
    if all(len(row) == root_len for row in real_msa):
        return [str(row) for row in real_msa]

    root_upper = root_seq.upper()
    keep_cols: list[int] | None = None
    for row in real_msa:
        if row.replace("-", "").replace(".", "").upper() == root_upper:
            keep_cols = [idx for idx, ch in enumerate(row) if ch not in ("-", ".")]
            break

    if keep_cols is None:
        first_cols = [idx for idx, ch in enumerate(real_msa[0]) if ch not in ("-", ".")]
        if len(first_cols) == root_len:
            keep_cols = first_cols

    if keep_cols is not None:
        return [
            "".join("-" if idx >= len(row) else row[idx] for idx in keep_cols) for row in real_msa
        ]

    return _align_leaves_to_root_fast(
        root_seq, [row.replace("-", "").replace(".", "") for row in real_msa]
    )


def _msa_column_counts(msa: Sequence[str], width: int) -> np.ndarray:
    counts = np.zeros((width, len(_CONSERVATION_ALPHABET)), dtype=np.float64)
    for seq in msa:
        upper = seq.upper()
        for col_idx in range(width):
            ch = upper[col_idx] if col_idx < len(upper) else "-"
            if ch == ".":
                ch = "-"
            sym_idx = _CONSERVATION_INDEX.get(ch)
            if sym_idx is not None:
                counts[col_idx, sym_idx] += 1.0
    return counts


def _compute_site_conservation_jsd(real_msa: Sequence[str], sim_msa: Sequence[str]) -> float:
    """Mean per-column Jensen-Shannon divergence (base 2, in ``[0, 1]``) over 20 AAs + gap."""
    if not real_msa or not sim_msa:
        return 0.0
    width = max(max(len(s) for s in real_msa), max(len(s) for s in sim_msa))
    if width == 0:
        return 0.0
    p_counts = _msa_column_counts(real_msa, width)
    q_counts = _msa_column_counts(sim_msa, width)
    p_totals = p_counts.sum(axis=1)
    q_totals = q_counts.sum(axis=1)
    valid = (p_totals > 0.0) & (q_totals > 0.0)
    if not np.any(valid):
        return 0.0
    p = p_counts[valid] / p_totals[valid, None]
    q = q_counts[valid] / q_totals[valid, None]
    m = 0.5 * (p + q)
    p_nz = p > 0.0
    q_nz = q > 0.0
    p_term = np.zeros_like(p)
    q_term = np.zeros_like(q)
    p_term[p_nz] = p[p_nz] * np.log2(p[p_nz] / m[p_nz])
    q_term[q_nz] = q[q_nz] * np.log2(q[q_nz] / m[q_nz])
    jsd = np.clip(0.5 * (p_term.sum(axis=1) + q_term.sum(axis=1)), 0.0, 1.0)
    return float(jsd.mean())


def _column_aa_entropies(aligned_msa: Sequence[str], width: int) -> np.ndarray:
    """Compute empirical per-column Shannon entropy (nats) over the 20 canonical AAs."""
    counts = np.zeros((width, len(EVO_AA_ORDER)), dtype=np.float64)
    for row in aligned_msa:
        upper = row.upper()
        for col_idx in range(min(width, len(upper))):
            aa_idx = _EVO_AA_INDEX.get(upper[col_idx])
            if aa_idx is not None:
                counts[col_idx, aa_idx] += 1.0
    totals = counts.sum(axis=1)
    entropies = np.zeros(width, dtype=np.float64)
    valid = totals > 0.0
    if np.any(valid):
        probs = counts[valid] / totals[valid, None]
        nz = probs > 0.0
        terms = np.zeros_like(probs)
        terms[nz] = -probs[nz] * np.log(probs[nz])
        entropies[valid] = terms.sum(axis=1)
    return entropies


def _sequence_identity(seq_a: str, seq_b: str) -> float:
    """Exact matched-character sequence identity ``matched / max(len_a, len_b)``."""
    denom = max(len(seq_a), len(seq_b))
    if denom == 0 or seq_a == seq_b:
        return 1.0
    matcher = SequenceMatcher(None, seq_a, seq_b, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / denom


def _accumulate_aa_counts(seq: str, counts: np.ndarray) -> None:
    for ch in seq.upper():
        idx = _EVO_AA_INDEX.get(ch)
        if idx is not None:
            counts[idx] += 1.0


def _discover_pair_shards(path: Path) -> list[Path]:
    """Discover Parquet shards recursively (supports nested short/medium/deep trees)."""
    if path.is_file():
        if path.suffix.lower() not in _PARQUET_SUFFIXES:
            raise FileNotFoundError(f"expected a parquet file or directory of shards, got {path}")
        return [path]
    if path.is_dir():
        shards = sorted(
            p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in _PARQUET_SUFFIXES
        )
        if not shards:
            raise FileNotFoundError(f"no parquet shards found under directory {path}")
        return shards
    raise FileNotFoundError(f"evo_bridge path not found: {path}")


def _load_pair_rows(
    path: Path,
    *,
    max_pairs: int | None,
    seed: int,
) -> list[tuple[str, str, str, float]]:
    """Deterministically load Layer 2 pairs (seq_a, seq_b, cigar, distance_t)."""
    if max_pairs == 0:
        return []
    shards = _discover_pair_shards(path)
    shard_counts: list[int] = []
    for shard in shards:
        pf = pq.ParquetFile(shard)
        schema_names = set(pf.schema_arrow.names)
        missing = [c for c in _REQUIRED_PAIR_COLUMNS if c not in schema_names]
        if missing:
            raise ValueError(f"evo_bridge shard {shard} missing required columns {missing}")
        shard_counts.append(pf.metadata.num_rows)

    total_rows = sum(shard_counts)
    if total_rows == 0:
        return []

    selected: set[int] | None = None
    if max_pairs is not None and total_rows > max_pairs:
        rng = np.random.default_rng(seed)
        selected = set(rng.choice(total_rows, size=max_pairs, replace=False).tolist())

    rows: list[tuple[str, str, str, float]] = []
    global_offset = 0
    columns = list(_REQUIRED_PAIR_COLUMNS)
    for shard, n_rows in zip(shards, shard_counts, strict=True):
        if selected is not None:
            local_needed = {
                idx - global_offset
                for idx in range(global_offset, global_offset + n_rows)
                if idx in selected
            }
            if not local_needed:
                global_offset += n_rows
                continue
        else:
            local_needed = None

        pf = pq.ParquetFile(shard)
        rg_offset = 0
        for rg_idx in range(pf.metadata.num_row_groups):
            rg_rows = pf.metadata.row_group(rg_idx).num_rows
            if rg_rows == 0:
                continue
            if local_needed is not None and not any(
                (rg_offset + i) in local_needed for i in range(rg_rows)
            ):
                rg_offset += rg_rows
                continue
            table = pf.read_row_group(rg_idx, columns=columns)
            seq_a_list = table.column("seq_a").to_pylist()
            seq_b_list = table.column("seq_b").to_pylist()
            cigar_list = table.column("cigar").to_pylist()
            dist_list = table.column("distance_t").to_pylist()
            for i in range(rg_rows):
                if local_needed is not None and (rg_offset + i) not in local_needed:
                    continue
                seq_a = seq_a_list[i]
                seq_b = seq_b_list[i]
                cigar = cigar_list[i]
                dist_t = dist_list[i]
                if seq_a is None or seq_b is None or cigar is None:
                    raise ValueError(
                        f"{shard} row {rg_offset + i}: null value in required pair column"
                    )
                if dist_t is None:
                    continue
                dist_val = float(dist_t)
                if not math.isfinite(dist_val) or dist_val < 0.0:
                    continue
                rows.append((str(seq_a), str(seq_b), str(cigar), dist_val))
            rg_offset += rg_rows
        global_offset += n_rows
    return rows


def _extract_evo_rates(output: Any) -> EvoRateOutputs:
    evo_rates = (
        output["evo_rates"] if isinstance(output, dict) else getattr(output, "evo_rates", None)
    )
    if evo_rates is None:
        raise RuntimeError("OplmForMaskedLM returned evo_rates=None when return_evo_rates=True.")
    return evo_rates


def _flat_indices(indices: torch.Tensor | None, width: int, device: torch.device) -> torch.Tensor:
    if indices is None or indices.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    idx = indices.to(device=device, dtype=torch.long)
    if idx.ndim == 2 and idx.shape[1] == 2:
        return idx[:, 0] * width + idx[:, 1]
    return idx.reshape(-1)


def _compute_batch_stats(
    rates: EvoRateOutputs,
    batch: dict[str, Any],
    samples: Sequence[BridgeSample],
) -> dict[str, float | int]:
    """Compute exact per-sequence sums and scalar counts for one eval batch."""
    sub_rate = rates.sub_rate.float()
    sub_log_probs = rates.sub_log_probs.float()
    del_rate = rates.del_rate.float()
    ins_rate = rates.ins_rate.float()
    ins_log_probs = rates.ins_log_probs.float()

    _, width = sub_rate.shape
    device = sub_rate.device

    res_mask = batch["res_mask"].to(device=device, dtype=torch.bool)
    slot_mask = batch["slot_mask"].to(device=device, dtype=torch.bool)
    locked_mask = batch["locked_mask"].to(device=device, dtype=torch.bool)
    slot_locked = batch["slot_locked"].to(device=device, dtype=torch.bool)
    evo_time = batch["evo_time"].to(device=device, dtype=torch.float32)

    unlocked_res = res_mask & ~locked_mask
    unlocked_slot = slot_mask & ~slot_locked

    seq_idx = batch["seq_idx"].to(device=device, dtype=torch.long)
    seq_lengths = batch["seq_lengths"].to(device=device, dtype=torch.float32).clamp(min=1.0)
    num_seqs = int(seq_lengths.numel())
    seq_distance_t = batch["seq_distance_t"].to(device=device, dtype=torch.float32).reshape(-1)

    flat_seq_idx = seq_idx.reshape(-1)
    flat_t = evo_time.reshape(-1).clamp(min=_MIN_T_REM)
    flat_sub_rate = sub_rate.reshape(-1).clamp(min=_MIN_RATE)
    flat_del_rate = del_rate.reshape(-1).clamp(min=_MIN_RATE)
    flat_ins_rate = ins_rate.reshape(-1).clamp(min=_MIN_RATE)

    res_pos = unlocked_res.reshape(-1) & (flat_seq_idx >= 0)
    slot_pos = unlocked_slot.reshape(-1) & (flat_seq_idx >= 0)

    res_seqs = flat_seq_idx[res_pos]
    t_res = flat_t[res_pos]
    int_sub_seq = sub_rate.new_zeros((num_seqs,)).index_add(
        0, res_seqs, t_res * flat_sub_rate[res_pos]
    )
    int_del_seq = del_rate.new_zeros((num_seqs,)).index_add(
        0, res_seqs, t_res * flat_del_rate[res_pos]
    )

    slot_seqs = flat_seq_idx[slot_pos]
    t_slot = flat_t[slot_pos]
    int_ins_seq = ins_rate.new_zeros((num_seqs,)).index_add(
        0, slot_seqs, t_slot * flat_ins_rate[slot_pos]
    )

    sub_idx = _flat_indices(batch.get("sub_indices"), width, device)
    del_idx = _flat_indices(batch.get("del_indices"), width, device)
    ins_idx = _flat_indices(batch.get("ins_indices"), width, device)

    if sub_idx.numel() > 0:
        sub_seqs = flat_seq_idx[sub_idx]
        sub_targets = batch["sub_targets"].to(device=device, dtype=torch.long).reshape(-1)
        q_sub_lp = sub_log_probs.reshape(-1, sub_log_probs.shape[-1])[sub_idx, sub_targets]
        term_sub = -(torch.log(flat_t[sub_idx] * flat_sub_rate[sub_idx]) + q_sub_lp)
        pos_sub_seq = sub_rate.new_zeros((num_seqs,)).index_add(0, sub_seqs, term_sub)
        obs_sub_seq = sub_rate.new_zeros((num_seqs,)).index_add(
            0, sub_seqs, torch.ones_like(term_sub)
        )
    else:
        pos_sub_seq = sub_rate.new_zeros((num_seqs,))
        obs_sub_seq = sub_rate.new_zeros((num_seqs,))

    if del_idx.numel() > 0:
        del_seqs = flat_seq_idx[del_idx]
        term_del = -torch.log(flat_t[del_idx] * flat_del_rate[del_idx])
        pos_del_seq = del_rate.new_zeros((num_seqs,)).index_add(0, del_seqs, term_del)
        obs_del_seq = del_rate.new_zeros((num_seqs,)).index_add(
            0, del_seqs, torch.ones_like(term_del)
        )
    else:
        pos_del_seq = del_rate.new_zeros((num_seqs,))
        obs_del_seq = del_rate.new_zeros((num_seqs,))

    obs_ins_count = 0
    if ins_idx.numel() > 0:
        ins_seqs = flat_seq_idx[ins_idx]
        ins_counts = batch["ins_counts"].to(device=device, dtype=torch.float32).reshape(-1)
        ins_targets = batch["ins_targets"].to(device=device, dtype=torch.long).reshape(-1)
        q_ins_lp = ins_log_probs.reshape(-1, ins_log_probs.shape[-1])[ins_idx, ins_targets]
        term_ins = -(ins_counts * torch.log(flat_t[ins_idx] * flat_ins_rate[ins_idx]) + q_ins_lp)
        pos_ins_seq = ins_rate.new_zeros((num_seqs,)).index_add(0, ins_seqs, term_ins)
        obs_ins_seq = ins_rate.new_zeros((num_seqs,)).index_add(0, ins_seqs, ins_counts)
        obs_ins_count = int(ins_counts.sum().item())
    else:
        pos_ins_seq = ins_rate.new_zeros((num_seqs,))
        obs_ins_seq = ins_rate.new_zeros((num_seqs,))

    inv_len = 1.0 / seq_lengths
    loss_sub_seq = (int_sub_seq + pos_sub_seq) * inv_len
    loss_del_seq = (int_del_seq + pos_del_seq) * inv_len
    loss_ins_seq = (int_ins_seq + pos_ins_seq) * inv_len
    loss_seq = loss_sub_seq + loss_del_seq + loss_ins_seq

    short_mask = seq_distance_t <= _SHORT_MAX_T
    medium_mask = (seq_distance_t > _SHORT_MAX_T) & (seq_distance_t <= _MEDIUM_MAX_T)
    deep_mask = seq_distance_t > _MEDIUM_MAX_T

    pred_events_seq = int_sub_seq + int_del_seq + int_ins_seq
    obs_events_seq = obs_sub_seq + obs_del_seq + obs_ins_seq

    mode1a_mask = torch.tensor(
        [s.has_sub_budget or s.has_indel_budget for s in samples],
        device=device,
        dtype=torch.bool,
    )
    mode1b_mask = ~mode1a_mask

    flat_sub_lp = sub_log_probs.reshape(-1, sub_log_probs.shape[-1])
    sub_lp_finite = torch.isfinite(flat_sub_lp)
    sub_lp_safe = torch.where(sub_lp_finite, flat_sub_lp, 0.0)
    sub_ent_pos = torch.where(sub_lp_finite, sub_lp_safe.exp() * (-sub_lp_safe), 0.0).sum(dim=-1)

    flat_ins_lp = ins_log_probs.reshape(-1, ins_log_probs.shape[-1])
    ins_lp_finite = torch.isfinite(flat_ins_lp)
    ins_lp_safe = torch.where(ins_lp_finite, flat_ins_lp, 0.0)
    ins_ent_pos = torch.where(ins_lp_finite, ins_lp_safe.exp() * (-ins_lp_safe), 0.0).sum(dim=-1)

    pred_sub_budgets = (int_sub_seq * inv_len).detach().cpu().tolist()
    pred_indel_budgets = ((int_del_seq + int_ins_seq) * inv_len).detach().cpu().tolist()
    mode1a_err_sum = 0.0
    mode1a_count = 0
    for idx, sample in enumerate(samples):
        if sample.has_sub_budget and sample.has_indel_budget:
            mode1a_err_sum += abs(float(pred_sub_budgets[idx]) - sample.sub_budget)
            mode1a_err_sum += abs(float(pred_indel_budgets[idx]) - sample.indel_budget)
            mode1a_count += 1

    has_res = bool(res_pos.any())
    has_slot = bool(slot_pos.any())
    has_short = bool(short_mask.any())
    has_medium = bool(medium_mask.any())
    has_deep = bool(deep_mask.any())
    has_m1a = bool(mode1a_mask.any())
    has_m1b = bool(mode1b_mask.any())

    return {
        "loss_sum": float(loss_seq.sum().item()),
        "loss_sub_sum": float(loss_sub_seq.sum().item()),
        "loss_del_sum": float(loss_del_seq.sum().item()),
        "loss_ins_sum": float(loss_ins_seq.sum().item()),
        "seq_count": num_seqs,
        "mode1a_loss_sum": float(loss_seq[mode1a_mask].sum().item()) if has_m1a else 0.0,
        "mode1a_loss_count": int(mode1a_mask.sum().item()),
        "mode1b_loss_sum": float(loss_seq[mode1b_mask].sum().item()) if has_m1b else 0.0,
        "mode1b_loss_count": int(mode1b_mask.sum().item()),
        "short_sum": float(loss_seq[short_mask].sum().item()) if has_short else 0.0,
        "short_count": int(short_mask.sum().item()),
        "medium_sum": float(loss_seq[medium_mask].sum().item()) if has_medium else 0.0,
        "medium_count": int(medium_mask.sum().item()),
        "deep_sum": float(loss_seq[deep_mask].sum().item()) if has_deep else 0.0,
        "deep_count": int(deep_mask.sum().item()),
        "short_pred_events": float(pred_events_seq[short_mask].sum().item()) if has_short else 0.0,
        "short_obs_events": float(obs_events_seq[short_mask].sum().item()) if has_short else 0.0,
        "medium_pred_events": (
            float(pred_events_seq[medium_mask].sum().item()) if has_medium else 0.0
        ),
        "medium_obs_events": float(obs_events_seq[medium_mask].sum().item()) if has_medium else 0.0,
        "deep_pred_events": float(pred_events_seq[deep_mask].sum().item()) if has_deep else 0.0,
        "deep_obs_events": float(obs_events_seq[deep_mask].sum().item()) if has_deep else 0.0,
        "total_del_rate": float(flat_del_rate[res_pos].sum().item()) if has_res else 0.0,
        "total_ins_rate": float(flat_ins_rate[slot_pos].sum().item()) if has_slot else 0.0,
        "pred_sub": float(int_sub_seq.sum().item()),
        "obs_sub": float(sub_idx.numel()),
        "pred_del": float(int_del_seq.sum().item()),
        "obs_del": float(del_idx.numel()),
        "pred_ins": float(int_ins_seq.sum().item()),
        "obs_ins": float(obs_ins_count),
        "pred_events": float(pred_events_seq.sum().item()),
        "obs_events": float(sub_idx.numel() + del_idx.numel() + obs_ins_count),
        "sub_ent_sum": float(sub_ent_pos[res_pos].sum().item()) if has_res else 0.0,
        "res_pos_count": int(res_pos.sum().item()),
        "ins_ent_sum": float(ins_ent_pos[slot_pos].sum().item()) if has_slot else 0.0,
        "slot_pos_count": int(slot_pos.sum().item()),
        "mode1a_err_sum": mode1a_err_sum,
        "mode1a_count": mode1a_count,
    }


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (nats) between non-negative vectors ``p`` and ``q``."""
    p_sum = float(p.sum())
    q_sum = float(q.sum())
    p_norm = (p / p_sum) if p_sum > 0.0 else np.full_like(p, 1.0 / len(p))
    q_norm = (q / q_sum) if q_sum > 0.0 else np.full_like(q, 1.0 / len(q))
    mid = 0.5 * (p_norm + q_norm)
    div = 0.0
    for arr in (p_norm, q_norm):
        mask = arr > 0.0
        div += 0.5 * float(np.sum(arr[mask] * np.log(arr[mask] / mid[mask])))
    return max(0.0, div)


def _forward_mode1b_rates(
    sequences: Sequence[str],
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    device: torch.device,
    *,
    t_val: float,
    max_pos: int,
) -> EvoRateOutputs:
    """Run one batched Mode 1b forward pass at ``evo_time == t_val``."""
    tok_batch = tokenize_and_pad(sequences, tokenizer, max_length=max_pos)
    input_ids = tok_batch["input_ids"].to(device=device, dtype=torch.long)
    attention_mask = tok_batch["attention_mask"].to(device=device, dtype=torch.long)
    evo_time = attention_mask.to(dtype=torch.float32) * float(t_val)
    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else contextlib.nullcontext()
    )
    with torch.no_grad(), autocast_ctx:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            evo_time=evo_time,
            sub_budget=None,
            has_sub_budget=None,
            indel_budget=None,
            has_indel_budget=None,
            locked_mask=None,
            return_evo_rates=True,
        )
    return _extract_evo_rates(outputs)


def _interior_lock_span(seq_len: int) -> tuple[int, ...]:
    """Deterministic interior locked residue span centered at ``seq_len // 2``."""
    if seq_len < 10:
        return ()
    lock_len = max(1, seq_len // 10)
    start = (seq_len - lock_len) // 2
    return tuple(range(start, start + lock_len))


@register_eval_task("evo_bridge")
class EvoBridgeEvalTask(EvalTask["OplmForMaskedLM"]):
    """Held-out Layer 2 bridge, calibration, budget, rollout, CK, and mini-tree evaluation."""

    default_metrics: ClassVar[list[str]] = [
        "loss",
        "loss_short",
        "loss_medium",
        "loss_deep",
        "loss_sub",
        "loss_del",
        "loss_ins",
        "loss_mode1a",
        "loss_mode1b",
        "ins_del_ratio",
        "rate_calibration_ratio",
        "rate_cal_sub",
        "rate_cal_del",
        "rate_cal_ins",
        "rate_cal_short",
        "rate_cal_medium",
        "rate_cal_deep",
        "sub_aa_entropy",
        "ins_aa_entropy",
        "mode1a_budget_mae",
        "ck_consistency_jsd",
        "ck_rate_error",
        "rollout_len_ratio_t03",
        "rollout_len_ratio_t06",
        "rollout_seq_id_t03",
        "rollout_seq_id_t06",
        "rollout_blosum62_t03",
        "rollout_aa_jsd_t03",
        "rollout_mode1a_id_mae",
        "rollout_lock_preserved",
    ]

    def __init__(self, entry: EvalDatasetEntry, cfg: OplmConfig) -> None:
        super().__init__(entry, cfg)
        self.tcfg = EvoBridgeTaskConfig.from_extra(entry.extra)
        if self.tcfg.rollout_num_sequences == 0 and not entry.metrics:
            self.metrics = [m for m in self.metrics if m not in _ROLLOUT_METRICS]
        if self.tcfg.trees_dir is not None:
            if not entry.metrics:
                self.metrics = [*self.metrics, *_TREE_METRICS]
        elif any(m in _TREE_METRIC_SET for m in (entry.metrics or ())):
            requested = sorted(_TREE_METRIC_SET & set(entry.metrics or ()))
            raise ValueError(
                f"{entry.name}: mini-tree metrics requested ({requested}) "
                "but no trees_dir configured"
            )
        self._pairs: list[tuple[str, str, str, float]] | None = None
        self._tokenizer: OplmTokenizerFast | None = None
        self._tree_families: list[_TreeFamily] | None = None

    def _run_bridge_batches(
        self,
        indexed_pairs: Sequence[tuple[int, tuple[str, str, str, float]]],
        model: OplmForMaskedLM,
        tokenizer: OplmTokenizerFast,
        device: torch.device,
        *,
        max_pos: int,
        t_min: float,
        seed_tag: int,
        p_drop_budget: float = 0.50,
        p_indel_only_budget: float = 0.15,
        p_sub_only_budget: float = 0.10,
        p_lock: float = 0.50,
    ) -> dict[str, float | int]:
        max_seq_len = max_pos - 2
        totals: dict[str, float | int] = {
            "loss_sum": 0.0,
            "loss_sub_sum": 0.0,
            "loss_del_sum": 0.0,
            "loss_ins_sum": 0.0,
            "seq_count": 0,
            "mode1a_loss_sum": 0.0,
            "mode1a_loss_count": 0,
            "mode1b_loss_sum": 0.0,
            "mode1b_loss_count": 0,
            "short_sum": 0.0,
            "short_count": 0,
            "medium_sum": 0.0,
            "medium_count": 0,
            "deep_sum": 0.0,
            "deep_count": 0,
            "short_pred_events": 0.0,
            "short_obs_events": 0.0,
            "medium_pred_events": 0.0,
            "medium_obs_events": 0.0,
            "deep_pred_events": 0.0,
            "deep_obs_events": 0.0,
            "total_del_rate": 0.0,
            "total_ins_rate": 0.0,
            "pred_sub": 0.0,
            "obs_sub": 0.0,
            "pred_del": 0.0,
            "obs_del": 0.0,
            "pred_ins": 0.0,
            "obs_ins": 0.0,
            "pred_events": 0.0,
            "obs_events": 0.0,
            "sub_ent_sum": 0.0,
            "res_pos_count": 0,
            "ins_ent_sum": 0.0,
            "slot_pos_count": 0,
            "mode1a_err_sum": 0.0,
            "mode1a_count": 0,
        }

        samples: list[BridgeSample] = []
        for pair_idx, (seq_a, seq_b, cigar, distance_t) in indexed_pairs:
            if not seq_a or not seq_b or (len(seq_a) > max_seq_len and len(seq_b) > max_seq_len):
                continue
            pair_rng = np.random.default_rng(
                np.random.SeedSequence([self.tcfg.seed, seed_tag, pair_idx])
            )
            samples.append(
                sample_evo_bridge(
                    seq_a,
                    seq_b,
                    cigar,
                    distance_t,
                    rng=pair_rng,
                    max_seq_len=max_seq_len,
                    t_min=t_min,
                    p_drop_budget=p_drop_budget,
                    p_indel_only_budget=p_indel_only_budget,
                    p_sub_only_budget=p_sub_only_budget,
                    p_lock=p_lock,
                )
            )

        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else contextlib.nullcontext()
        )
        for start in range(0, len(samples), self.tcfg.batch_size):
            chunk = samples[start : start + self.tcfg.batch_size]
            batch = collate_evo_batch(chunk, tokenizer, max_len=max_pos, pack=False)
            with torch.no_grad():
                with autocast_ctx:
                    outputs = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                        evo_time=batch["evo_time"].to(device),
                        sub_budget=batch["sub_budget"].to(device),
                        has_sub_budget=batch["has_sub_budget"].to(device),
                        indel_budget=batch["indel_budget"].to(device),
                        has_indel_budget=batch["has_indel_budget"].to(device),
                        locked_mask=batch["locked_mask"].to(device),
                        return_evo_rates=True,
                    )
                rates = _extract_evo_rates(outputs)
                stats = _compute_batch_stats(rates, batch, chunk)
            for key, val in stats.items():
                totals[key] = totals[key] + val
        return totals

    def _run_ck_rollout(
        self,
        ck_seqs: Sequence[str],
        model: OplmForMaskedLM,
        tokenizer: OplmTokenizerFast,
        device: torch.device,
        *,
        max_pos: int,
        rank: int,
    ) -> dict[str, Any]:
        max_seq_len = max_pos - 2
        n_aa = len(EVO_AA_ORDER)
        sum_r_direct = 0.0
        sum_r_rollout = 0.0
        mass_direct = np.zeros(n_aa, dtype=np.float64)
        mass_rollout = np.zeros(n_aa, dtype=np.float64)
        ck_count = 0

        for chunk_idx, start in enumerate(range(0, len(ck_seqs), self.tcfg.batch_size)):
            chunk = ck_seqs[start : start + self.tcfg.batch_size]
            rates_06 = _forward_mode1b_rates(
                chunk, model, tokenizer, device, t_val=0.6, max_pos=max_pos
            )
            for row_idx, seq_0 in enumerate(chunk):
                l_0 = len(seq_0)
                sub_r = rates_06.sub_rate[row_idx, 1 : l_0 + 1].float()
                del_r = rates_06.del_rate[row_idx, 1 : l_0 + 1].float()
                ins_r = rates_06.ins_rate[row_idx, 0 : l_0 + 1].float()
                sub_p = rates_06.sub_log_probs[row_idx, 1 : l_0 + 1].float().exp()
                total_r = float((sub_r.sum() + del_r.sum() + ins_r.sum()).item())
                sum_r_direct += 0.6 * total_r / l_0
                mass_direct += (0.6 * (sub_r.unsqueeze(-1) * sub_p).sum(dim=0)).cpu().numpy()

            evo_cfg = EvolveConfig(
                target_t=0.3,
                dt_max=self.tcfg.ck_dt_max,
                max_len=max_seq_len,
                min_len=1,
                seed=self.tcfg.seed + rank * 100_000 + chunk_idx,
            )
            evolved = evolve_batch(model, tokenizer, chunk, evo_cfg, device=device)
            mid_seqs = [res.sequence for res in evolved]
            rates_03 = _forward_mode1b_rates(
                mid_seqs, model, tokenizer, device, t_val=0.3, max_pos=max_pos
            )
            for row_idx, (seq_0, res) in enumerate(zip(chunk, evolved, strict=True)):
                l_0 = len(seq_0)
                l_1 = len(res.sequence)
                step1_edits = float(res.n_sub + res.n_ins + res.n_del)
                if res.sub_aa_counts:
                    if len(res.sub_aa_counts) != n_aa:
                        raise ValueError(
                            f"Expected length-{n_aa} EvolveResult.sub_aa_counts; "
                            f"got {len(res.sub_aa_counts)}."
                        )
                    mass_rollout += np.asarray(res.sub_aa_counts, dtype=np.float64)

                sub_r2 = rates_03.sub_rate[row_idx, 1 : l_1 + 1].float()
                del_r2 = rates_03.del_rate[row_idx, 1 : l_1 + 1].float()
                ins_r2 = rates_03.ins_rate[row_idx, 0 : l_1 + 1].float()
                sub_p2 = rates_03.sub_log_probs[row_idx, 1 : l_1 + 1].float().exp()
                step2_edits = 0.3 * float((sub_r2.sum() + del_r2.sum() + ins_r2.sum()).item())
                sum_r_rollout += (step1_edits + step2_edits) / l_0
                mass_rollout += (0.3 * (sub_r2.unsqueeze(-1) * sub_p2).sum(dim=0)).cpu().numpy()

            ck_count += len(chunk)

        return {
            "sum_r_direct": sum_r_direct,
            "sum_r_rollout": sum_r_rollout,
            "mass_direct": mass_direct.tolist(),
            "mass_rollout": mass_rollout.tolist(),
            "ck_count": ck_count,
        }

    def _run_rollout_probe(
        self,
        rollout_seqs: Sequence[str],
        model: OplmForMaskedLM,
        tokenizer: OplmTokenizerFast,
        device: torch.device,
        *,
        max_pos: int,
        rank: int,
        want_t03: bool,
        want_t06: bool,
        want_mode1a: bool,
    ) -> dict[str, Any]:
        """Run lightweight Mode 1b (t=0.3, t=0.6) and controllable Mode 1a rollout probes."""
        max_seq_len = max_pos - 2
        n_aa = len(EVO_AA_ORDER)
        len_ratio_t03_sum = 0.0
        seq_id_t03_sum = 0.0
        blosum_sum = 0.0
        blosum_count = 0
        wt_aa_counts = np.zeros(n_aa, dtype=np.float64)
        gen_aa_counts_t03 = np.zeros(n_aa, dtype=np.float64)
        t03_count = 0

        len_ratio_t06_sum = 0.0
        seq_id_t06_sum = 0.0
        t06_count = 0

        mode1a_id_mae_sum = 0.0
        mode1a_count = 0
        lock_preserved = 0
        lock_checked = 0

        for chunk_idx, start in enumerate(range(0, len(rollout_seqs), self.tcfg.batch_size)):
            chunk = rollout_seqs[start : start + self.tcfg.batch_size]
            if want_t03:
                cfg_03 = EvolveConfig(
                    target_t=0.3,
                    dt_max=self.tcfg.ck_dt_max,
                    max_len=max_seq_len,
                    min_len=1,
                    seed=self.tcfg.seed + 10_000 + rank * 100_000 + chunk_idx,
                )
                res_03 = evolve_batch(model, tokenizer, chunk, cfg_03, device=device)
                for wt, res in zip(chunk, res_03, strict=True):
                    gen = res.sequence
                    len_ratio_t03_sum += len(gen) / len(wt)
                    matcher = SequenceMatcher(None, wt, gen, autojunk=False)
                    denom = max(len(wt), len(gen))
                    matched = sum(block.size for block in matcher.get_matching_blocks())
                    seq_id_t03_sum += (matched / denom) if denom > 0 else 1.0
                    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                        if tag == "replace":
                            span = min(i2 - i1, j2 - j1)
                            for offset in range(span):
                                aa_wt = wt[i1 + offset]
                                aa_gen = gen[j1 + offset]
                                if aa_wt != aa_gen:
                                    score = _BLOSUM62.get((aa_wt, aa_gen))
                                    if score is not None:
                                        blosum_sum += score
                                        blosum_count += 1
                    _accumulate_aa_counts(wt, wt_aa_counts)
                    _accumulate_aa_counts(gen, gen_aa_counts_t03)
                    t03_count += 1

            if want_t06:
                cfg_06 = EvolveConfig(
                    target_t=0.6,
                    dt_max=self.tcfg.ck_dt_max,
                    max_len=max_seq_len,
                    min_len=1,
                    seed=self.tcfg.seed + 20_000 + rank * 100_000 + chunk_idx,
                )
                res_06 = evolve_batch(model, tokenizer, chunk, cfg_06, device=device)
                for wt, res in zip(chunk, res_06, strict=True):
                    gen = res.sequence
                    len_ratio_t06_sum += len(gen) / len(wt)
                    seq_id_t06_sum += _sequence_identity(wt, gen)
                    t06_count += 1

            if want_mode1a:
                locked_list = [_interior_lock_span(len(wt)) for wt in chunk]
                cfg_m1a = EvolveConfig(
                    target_t=0.5,
                    dt_max=self.tcfg.ck_dt_max,
                    sub_budget=0.15,
                    indel_budget=0.0,
                    max_len=max_seq_len,
                    min_len=1,
                    seed=self.tcfg.seed + 30_000 + rank * 100_000 + chunk_idx,
                )
                res_m1a = evolve_batch(
                    model,
                    tokenizer,
                    chunk,
                    cfg_m1a,
                    locked_positions_list=locked_list,
                    device=device,
                )
                for wt, orig_locked, res in zip(chunk, locked_list, res_m1a, strict=True):
                    gen = res.sequence
                    if len(gen) == len(wt):
                        actual_div = sum(1 for a, b in zip(wt, gen, strict=True) if a != b) / len(
                            wt
                        )
                    else:
                        actual_div = 1.0 - _sequence_identity(wt, gen)
                    mode1a_id_mae_sum += abs(actual_div - 0.15)
                    mode1a_count += 1

                    if orig_locked:
                        unique_orig = sorted(set(orig_locked))
                        lock_checked += len(unique_orig)
                        if len(res.locked_positions) == len(unique_orig):
                            for orig_pos, final_pos in zip(
                                unique_orig, res.locked_positions, strict=True
                            ):
                                if 0 <= final_pos < len(gen) and gen[final_pos] == wt[orig_pos]:
                                    lock_preserved += 1

        return {
            "len_ratio_t03_sum": len_ratio_t03_sum,
            "seq_id_t03_sum": seq_id_t03_sum,
            "blosum_sum": blosum_sum,
            "blosum_count": blosum_count,
            "wt_aa_counts": wt_aa_counts.tolist(),
            "gen_aa_counts_t03": gen_aa_counts_t03.tolist(),
            "t03_count": t03_count,
            "len_ratio_t06_sum": len_ratio_t06_sum,
            "seq_id_t06_sum": seq_id_t06_sum,
            "t06_count": t06_count,
            "mode1a_id_mae_sum": mode1a_id_mae_sum,
            "mode1a_count": mode1a_count,
            "lock_preserved": lock_preserved,
            "lock_checked": lock_checked,
        }

    def _run_mini_trees(
        self,
        indexed_families: Sequence[tuple[int, _TreeFamily]],
        model: OplmForMaskedLM,
        tokenizer: OplmTokenizerFast,
        device: torch.device,
        *,
        max_pos: int,
        want_jsd: bool,
        want_site_rate: bool,
    ) -> dict[str, list[float]]:
        """Run opt-in mini-tree simulation and per-site rate vs. MSA entropy probes."""
        max_seq_len = max_pos - 2
        jsd_vals: list[float] = []
        spearman_vals: list[float] = []
        if not indexed_families:
            return {"jsd_vals": jsd_vals, "spearman_vals": spearman_vals}

        aligned_reals = [
            _project_real_msa_to_root(fam.root_seq, fam.real_msa) for _, fam in indexed_families
        ]

        if want_jsd:
            for (fam_idx, fam), aligned_real in zip(indexed_families, aligned_reals, strict=True):
                tree = _parse_newick(fam.newick)
                leaf_names = _collect_leaf_names(tree)
                if len(leaf_names) > self.tcfg.tree_max_leaves:
                    prune_rng = np.random.default_rng(
                        np.random.SeedSequence([self.tcfg.seed, 31, fam_idx])
                    )
                    keep_idx = prune_rng.choice(
                        len(leaf_names), size=self.tcfg.tree_max_leaves, replace=False
                    ).tolist()
                    keep_set = {leaf_names[i] for i in keep_idx}
                    pruned = _prune_tree(tree, keep_set)
                    if pruned is None:
                        continue
                    tree = pruned

                branch_counter = 0

                def _evolve_branch(
                    seq: str,
                    branch_len: float,
                    *,
                    _fam_idx: int = fam_idx,
                ) -> str:
                    nonlocal branch_counter
                    branch_seed = self.tcfg.seed + 40_000 + _fam_idx * 10_000 + branch_counter
                    branch_counter += 1
                    evo_cfg = EvolveConfig(
                        target_t=float(branch_len),
                        dt_max=self.tcfg.ck_dt_max,
                        max_len=max_seq_len,
                        min_len=1,
                        seed=branch_seed,
                    )
                    return evolve_sequence(model, tokenizer, seq, evo_cfg, device=device).sequence

                sim_leaves = _simulate_tree_leaves(fam.root_seq, tree, _evolve_branch)
                if not sim_leaves:
                    continue
                aligned_sim = _align_leaves_to_root_fast(fam.root_seq, sim_leaves)
                jsd_vals.append(_compute_site_conservation_jsd(aligned_real, aligned_sim))

        if want_site_rate:
            for start in range(0, len(indexed_families), self.tcfg.batch_size):
                chunk_fams = indexed_families[start : start + self.tcfg.batch_size]
                chunk_reals = aligned_reals[start : start + self.tcfg.batch_size]
                root_seqs = [fam.root_seq for _, fam in chunk_fams]
                rates_03 = _forward_mode1b_rates(
                    root_seqs, model, tokenizer, device, t_val=0.3, max_pos=max_pos
                )
                for row_idx, ((_, fam), aligned_real) in enumerate(
                    zip(chunk_fams, chunk_reals, strict=True)
                ):
                    seq_len = len(fam.root_seq)
                    pred_sub_rate = (
                        rates_03.sub_rate[row_idx, 1 : seq_len + 1]
                        .float()
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    col_entropies = _column_aa_entropies(aligned_real, seq_len)
                    try:
                        rho = spearman_corr(pred_sub_rate, col_entropies)
                    except ValueError:
                        continue
                    if math.isfinite(rho):
                        spearman_vals.append(float(rho))

        return {"jsd_vals": jsd_vals, "spearman_vals": spearman_vals}

    def evaluate(
        self,
        model: OplmForMaskedLM,
        accelerator: Accelerator,
    ) -> dict[str, float]:
        """Evaluate held-out Layer 2 pairs and return exact global metrics."""
        if not getattr(model.config, "evo_enabled", False):
            raise ValueError("evo_bridge eval task requires model.config.evo_enabled=True.")

        if self._pairs is None:
            self._pairs = _load_pair_rows(
                Path(self.path),
                max_pairs=self.tcfg.max_pairs,
                seed=self.tcfg.seed,
            )
        if self._tokenizer is None:
            self._tokenizer = get_tokenizer()

        if not self._pairs:
            logger.warning("No Layer 2 pairs loaded from %s", self.path)
            return {m: 0.0 for m in self.metrics}

        max_pos = resolved_max_position_embeddings(self.cfg.model.max_position_embeddings, model)
        max_seq_len = max_pos - 2
        t_min = float(getattr(model.config, "evo_t_min", 0.005))

        rank = accelerator.process_index
        world_size = accelerator.num_processes
        device = accelerator.device

        indexed_pairs = [(idx, pair) for idx, pair in enumerate(self._pairs)]
        rank_pairs = indexed_pairs[rank::world_size]

        local_stats = self._run_bridge_batches(
            rank_pairs,
            model,
            self._tokenizer,
            device,
            max_pos=max_pos,
            t_min=t_min,
            seed_tag=0,
        )
        gathered_stats = gather_objects([local_stats], accelerator)
        global_stats: dict[str, float] = {k: 0.0 for k in local_stats}
        for rank_dict in gathered_stats:
            for key, val in rank_dict.items():
                global_stats[key] += float(val)

        if "mode1a_budget_mae" in self.metrics and global_stats["mode1a_count"] == 0.0:
            local_m1a = self._run_bridge_batches(
                rank_pairs,
                model,
                self._tokenizer,
                device,
                max_pos=max_pos,
                t_min=t_min,
                seed_tag=1,
                p_drop_budget=0.0,
                p_indel_only_budget=0.0,
                p_sub_only_budget=0.0,
                p_lock=0.0,
            )
            gathered_m1a = gather_objects([local_m1a], accelerator)
            global_stats["mode1a_err_sum"] = sum(float(d["mode1a_err_sum"]) for d in gathered_m1a)
            global_stats["mode1a_count"] = sum(float(d["mode1a_count"]) for d in gathered_m1a)

        seq_count = global_stats["seq_count"]
        short_count = global_stats["short_count"]
        medium_count = global_stats["medium_count"]
        deep_count = global_stats["deep_count"]
        mode1a_count = global_stats["mode1a_count"]
        mode1a_loss_count = global_stats["mode1a_loss_count"]
        mode1b_loss_count = global_stats["mode1b_loss_count"]

        results: dict[str, float] = {
            "loss": global_stats["loss_sum"] / seq_count if seq_count > 0.0 else 0.0,
            "loss_short": global_stats["short_sum"] / short_count if short_count > 0.0 else 0.0,
            "loss_medium": global_stats["medium_sum"] / medium_count if medium_count > 0.0 else 0.0,
            "loss_deep": global_stats["deep_sum"] / deep_count if deep_count > 0.0 else 0.0,
            "loss_sub": global_stats["loss_sub_sum"] / seq_count if seq_count > 0.0 else 0.0,
            "loss_del": global_stats["loss_del_sum"] / seq_count if seq_count > 0.0 else 0.0,
            "loss_ins": global_stats["loss_ins_sum"] / seq_count if seq_count > 0.0 else 0.0,
            "loss_mode1a": (
                global_stats["mode1a_loss_sum"] / mode1a_loss_count
                if mode1a_loss_count > 0.0
                else 0.0
            ),
            "loss_mode1b": (
                global_stats["mode1b_loss_sum"] / mode1b_loss_count
                if mode1b_loss_count > 0.0
                else 0.0
            ),
            "ins_del_ratio": (
                global_stats["total_ins_rate"] / global_stats["total_del_rate"]
                if global_stats["total_del_rate"] > 0.0
                else 0.0
            ),
            "rate_calibration_ratio": (
                global_stats["pred_events"] / global_stats["obs_events"]
                if global_stats["obs_events"] > 0.0
                else 0.0
            ),
            "rate_cal_sub": (
                global_stats["pred_sub"] / global_stats["obs_sub"]
                if global_stats["obs_sub"] > 0.0
                else 0.0
            ),
            "rate_cal_del": (
                global_stats["pred_del"] / global_stats["obs_del"]
                if global_stats["obs_del"] > 0.0
                else 0.0
            ),
            "rate_cal_ins": (
                global_stats["pred_ins"] / global_stats["obs_ins"]
                if global_stats["obs_ins"] > 0.0
                else 0.0
            ),
            "rate_cal_short": (
                global_stats["short_pred_events"] / global_stats["short_obs_events"]
                if global_stats["short_obs_events"] > 0.0
                else 0.0
            ),
            "rate_cal_medium": (
                global_stats["medium_pred_events"] / global_stats["medium_obs_events"]
                if global_stats["medium_obs_events"] > 0.0
                else 0.0
            ),
            "rate_cal_deep": (
                global_stats["deep_pred_events"] / global_stats["deep_obs_events"]
                if global_stats["deep_obs_events"] > 0.0
                else 0.0
            ),
            "sub_aa_entropy": (
                global_stats["sub_ent_sum"] / global_stats["res_pos_count"]
                if global_stats["res_pos_count"] > 0.0
                else 0.0
            ),
            "ins_aa_entropy": (
                global_stats["ins_ent_sum"] / global_stats["slot_pos_count"]
                if global_stats["slot_pos_count"] > 0.0
                else 0.0
            ),
            "mode1a_budget_mae": (
                global_stats["mode1a_err_sum"] / (2.0 * mode1a_count) if mode1a_count > 0.0 else 0.0
            ),
        }

        want_ck = "ck_consistency_jsd" in self.metrics or "ck_rate_error" in self.metrics
        want_t03 = any(m in self.metrics for m in _ROLLOUT_T03_METRICS)
        want_t06 = any(m in self.metrics for m in _ROLLOUT_T06_METRICS)
        want_m1a_rollout = any(m in self.metrics for m in _ROLLOUT_MODE1A_METRICS)
        want_rollout = (
            want_t03 or want_t06 or want_m1a_rollout
        ) and self.tcfg.rollout_num_sequences > 0

        unique_seqs: list[str] = []
        if want_ck or want_rollout:
            unique_seqs = list(
                dict.fromkeys(
                    seq_a for seq_a, _, _, _ in self._pairs if 1 <= len(seq_a) <= max_seq_len
                )
            )

        if want_ck:
            if self.tcfg.ck_num_sequences == 0 or not unique_seqs:
                results["ck_consistency_jsd"] = 0.0
                results["ck_rate_error"] = 0.0
            else:
                ck_seqs = unique_seqs
                if len(ck_seqs) > self.tcfg.ck_num_sequences:
                    ck_rng = np.random.default_rng(self.tcfg.seed)
                    chosen = sorted(
                        ck_rng.choice(
                            len(ck_seqs), size=self.tcfg.ck_num_sequences, replace=False
                        ).tolist()
                    )
                    ck_seqs = [ck_seqs[i] for i in chosen]

                rank_ck = ck_seqs[rank::world_size]
                local_ck = self._run_ck_rollout(
                    rank_ck,
                    model,
                    self._tokenizer,
                    device,
                    max_pos=max_pos,
                    rank=rank,
                )
                gathered_ck = gather_objects([local_ck], accelerator)
                total_ck = sum(int(d["ck_count"]) for d in gathered_ck)
                if total_ck == 0:
                    results["ck_consistency_jsd"] = 0.0
                    results["ck_rate_error"] = 0.0
                else:
                    tot_direct = sum(float(d["sum_r_direct"]) for d in gathered_ck)
                    tot_rollout = sum(float(d["sum_r_rollout"]) for d in gathered_ck)
                    tot_mass_d = np.sum(
                        [np.asarray(d["mass_direct"], dtype=np.float64) for d in gathered_ck],
                        axis=0,
                    )
                    tot_mass_r = np.sum(
                        [np.asarray(d["mass_rollout"], dtype=np.float64) for d in gathered_ck],
                        axis=0,
                    )
                    results["ck_rate_error"] = abs(tot_direct - tot_rollout) / total_ck
                    results["ck_consistency_jsd"] = _jsd(tot_mass_d, tot_mass_r)

        if want_rollout and unique_seqs:
            rollout_seqs = unique_seqs
            if len(rollout_seqs) > self.tcfg.rollout_num_sequences:
                roll_rng = np.random.default_rng(np.random.SeedSequence([self.tcfg.seed, 17]))
                chosen = sorted(
                    roll_rng.choice(
                        len(rollout_seqs), size=self.tcfg.rollout_num_sequences, replace=False
                    ).tolist()
                )
                rollout_seqs = [rollout_seqs[i] for i in chosen]

            rank_rollout = rollout_seqs[rank::world_size]
            local_roll = self._run_rollout_probe(
                rank_rollout,
                model,
                self._tokenizer,
                device,
                max_pos=max_pos,
                rank=rank,
                want_t03=want_t03,
                want_t06=want_t06,
                want_mode1a=want_m1a_rollout,
            )
            gathered_roll = gather_objects([local_roll], accelerator)

            if want_t03:
                tot_t03 = sum(int(d["t03_count"]) for d in gathered_roll)
                tot_blosum_cnt = sum(int(d["blosum_count"]) for d in gathered_roll)
                tot_wt_aa = np.sum(
                    [np.asarray(d["wt_aa_counts"], dtype=np.float64) for d in gathered_roll],
                    axis=0,
                )
                tot_gen_aa = np.sum(
                    [np.asarray(d["gen_aa_counts_t03"], dtype=np.float64) for d in gathered_roll],
                    axis=0,
                )
                results["rollout_len_ratio_t03"] = (
                    sum(float(d["len_ratio_t03_sum"]) for d in gathered_roll) / tot_t03
                    if tot_t03 > 0
                    else 0.0
                )
                results["rollout_seq_id_t03"] = (
                    sum(float(d["seq_id_t03_sum"]) for d in gathered_roll) / tot_t03
                    if tot_t03 > 0
                    else 0.0
                )
                results["rollout_blosum62_t03"] = (
                    sum(float(d["blosum_sum"]) for d in gathered_roll) / tot_blosum_cnt
                    if tot_blosum_cnt > 0
                    else 0.0
                )
                results["rollout_aa_jsd_t03"] = _jsd(tot_wt_aa, tot_gen_aa) if tot_t03 > 0 else 0.0

            if want_t06:
                tot_t06 = sum(int(d["t06_count"]) for d in gathered_roll)
                results["rollout_len_ratio_t06"] = (
                    sum(float(d["len_ratio_t06_sum"]) for d in gathered_roll) / tot_t06
                    if tot_t06 > 0
                    else 0.0
                )
                results["rollout_seq_id_t06"] = (
                    sum(float(d["seq_id_t06_sum"]) for d in gathered_roll) / tot_t06
                    if tot_t06 > 0
                    else 0.0
                )

            if want_m1a_rollout:
                tot_m1a = sum(int(d["mode1a_count"]) for d in gathered_roll)
                tot_lock_checked = sum(int(d["lock_checked"]) for d in gathered_roll)
                tot_lock_preserved = sum(int(d["lock_preserved"]) for d in gathered_roll)
                results["rollout_mode1a_id_mae"] = (
                    sum(float(d["mode1a_id_mae_sum"]) for d in gathered_roll) / tot_m1a
                    if tot_m1a > 0
                    else 0.0
                )
                results["rollout_lock_preserved"] = (
                    tot_lock_preserved / tot_lock_checked if tot_lock_checked > 0 else 1.0
                )

        want_tree_jsd = "mini_tree_jsd" in self.metrics
        want_tree_site = "mini_tree_site_rate_spearman" in self.metrics
        if (want_tree_jsd or want_tree_site) and self.tcfg.trees_dir is not None:
            if self._tree_families is None:
                self._tree_families = _load_tree_families(
                    Path(self.tcfg.trees_dir),
                    max_families=self.tcfg.tree_max_families,
                    seed=self.tcfg.seed,
                    max_seq_len=max_seq_len,
                )
            indexed_fams = list(enumerate(self._tree_families))
            rank_fams = indexed_fams[rank::world_size]
            local_tree = self._run_mini_trees(
                rank_fams,
                model,
                self._tokenizer,
                device,
                max_pos=max_pos,
                want_jsd=want_tree_jsd,
                want_site_rate=want_tree_site,
            )
            gathered_tree = gather_objects([local_tree], accelerator)
            all_jsd = [v for d in gathered_tree for v in d["jsd_vals"]]
            all_spearman = [v for d in gathered_tree for v in d["spearman_vals"]]
            if want_tree_jsd:
                results["mini_tree_jsd"] = sum(all_jsd) / len(all_jsd) if all_jsd else 0.0
            if want_tree_site:
                results["mini_tree_site_rate_spearman"] = (
                    sum(all_spearman) / len(all_spearman) if all_spearman else 0.0
                )

        return {k: v for k, v in results.items() if k in self.metrics}
