"""Tier-2 phylogenetic tree simulation and conservation/indel evaluation."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from oplm.data.tokenizer import get_tokenizer
from oplm.evo.sampler import EvolveConfig, evolve_sequence
from oplm.evo.vep import extract_variant_edits
from oplm.model import OplmForMaskedLM
from oplm.model.evo_modules import EVO_AA_ORDER

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from collections.abc import Set as AbstractSet

    from oplm.model import OplmTokenizerFast

__all__ = [
    "INDEL_HISTOGRAM_KEYS",
    "TreeNode",
    "compute_indel_length_histogram",
    "compute_site_conservation_jsd",
    "evaluate_peint_trees",
    "make_model_evolve_fn",
    "parse_newick",
    "simulate_tree_leaves",
]

_CONSERVATION_ALPHABET = (*EVO_AA_ORDER, "-")
_CONSERVATION_INDEX = {ch: idx for idx, ch in enumerate(_CONSERVATION_ALPHABET)}
_NEWICK_LABEL_STOP = frozenset("(),:;'\"")
_NEWICK_LENGTH_STOP = frozenset("(),:; \t\r\n")

INDEL_HISTOGRAM_KEYS: tuple[str, ...] = (
    "ins_1",
    "ins_2_5",
    "ins_6_20",
    "ins_gt20",
    "del_1",
    "del_2_5",
    "del_6_20",
    "del_gt20",
    "total_ins",
    "total_del",
)


@dataclass(frozen=True)
class TreeNode:
    """Node in a phylogenetic tree parsed from Newick format.

    Attributes:
        name: Node or leaf label (empty string for unlabeled internal nodes).
        branch_length: Non-negative evolutionary distance from parent to this node.
        children: Child nodes (`()` for leaf nodes).
    """

    name: str
    branch_length: float
    children: tuple[TreeNode, ...] = ()


class _NewickParser:
    """Clean-room recursive-descent parser for Newick tree strings."""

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
        self._skip_ws()
        if self._pos < self._n and self._s[self._pos] == ":":
            raise ValueError(f"Unexpected duplicate ':' at position {self._pos}.")
        return value

    def _parse_subtree(self) -> TreeNode:
        self._skip_ws()
        if self._pos >= self._n:
            raise ValueError("Unexpected end of Newick string while parsing subtree.")

        if self._s[self._pos] == "(":
            self._pos += 1
            children: list[TreeNode] = [self._parse_subtree()]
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
            return TreeNode(name=name, branch_length=branch_length, children=tuple(children))

        name = self._parse_label(allow_empty=False)
        branch_length = self._parse_branch_length()
        return TreeNode(name=name, branch_length=branch_length, children=())

    def parse(self) -> TreeNode:
        """Parse the full Newick tree and verify terminating semicolon."""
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


def parse_newick(text: str) -> TreeNode:
    """Parse a Newick-formatted phylogenetic tree string into a :class:`TreeNode`.

    Args:
        text: Newick tree string ending with ``;``.

    Returns:
        Root :class:`TreeNode` of the parsed tree.

    Raises:
        ValueError: If ``text`` is empty or contains malformed Newick syntax.
    """
    if not isinstance(text, str):
        raise ValueError(f"Newick input must be a string; got {type(text).__name__}.")
    return _NewickParser(text).parse()


def simulate_tree_leaves(
    root_seq: str,
    tree: TreeNode,
    evolve_fn: Callable[[str, float], str],
) -> dict[str, str]:
    """Simulate sequences top-down along a phylogenetic tree from ``root_seq``.

    Args:
        root_seq: Ancestral root amino-acid sequence (must be non-empty).
        tree: Root :class:`TreeNode` of the guide tree.
        evolve_fn: Callable ``(parent_seq, branch_length) -> child_seq`` invoked
            on every branch with ``branch_length > 0.0``. Branches with
            ``branch_length == 0.0`` keep ``parent_seq`` unchanged.

    Returns:
        Mapping of leaf node name to simulated leaf sequence.

    Raises:
        ValueError: If ``root_seq`` is empty, a leaf name is empty, or duplicate
            leaf names are encountered.
    """
    if not root_seq:
        raise ValueError("root_seq must not be empty.")

    leaves: dict[str, str] = {}

    def _walk(node: TreeNode, current_seq: str) -> None:
        if not node.children:
            if not node.name:
                raise ValueError("Leaf node must have a non-empty name.")
            if node.name in leaves:
                raise ValueError(f"Duplicate leaf name {node.name!r} in tree.")
            leaves[node.name] = current_seq
            return
        for child in node.children:
            child_seq = (
                evolve_fn(current_seq, child.branch_length)
                if child.branch_length > 0.0
                else current_seq
            )
            _walk(child, child_seq)

    start_seq = (
        evolve_fn(root_seq, tree.branch_length)
        if (not tree.children and tree.branch_length > 0.0)
        else root_seq
    )
    _walk(tree, start_seq)
    return leaves


def _msa_column_counts(msa: Sequence[str], width: int) -> np.ndarray:
    """Tabulate per-column canonical 20-AA + gap counts for ``msa`` padded to ``width``."""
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


def compute_site_conservation_jsd(real_msa: Sequence[str], sim_msa: Sequence[str]) -> float:
    """Compute mean column-wise Jensen-Shannon divergence (base 2) between two MSAs.

    Frequencies are computed per column over the 20 canonical amino acids plus the
    gap state (``-`` / ``.``). Sequences shorter than the maximum length across
    both MSAs are right-padded with gaps so unequal lengths are handled cleanly.

    Args:
        real_msa: Reference multiple sequence alignment (non-empty).
        sim_msa: Simulated multiple sequence alignment (non-empty).

    Returns:
        Mean per-column Jensen-Shannon divergence in ``[0.0, 1.0]``.

    Raises:
        ValueError: If either ``real_msa`` or ``sim_msa`` is empty.
    """
    if not real_msa or not sim_msa:
        raise ValueError("real_msa and sim_msa must both be non-empty.")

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
    jsd = 0.5 * (p_term.sum(axis=1) + q_term.sum(axis=1))
    jsd = np.clip(jsd, 0.0, 1.0)
    return float(jsd.mean())


def _empty_indel_histogram() -> dict[str, int]:
    return {key: 0 for key in INDEL_HISTOGRAM_KEYS}


def _length_bin_suffix(length: int) -> str:
    if length <= 1:
        return "1"
    if length <= 5:
        return "2_5"
    if length <= 20:
        return "6_20"
    return "gt20"


def compute_indel_length_histogram(
    root_seq: str,
    leaves: Mapping[str, str] | Sequence[str],
) -> dict[str, int]:
    """Count insertion and deletion length bins from ``root_seq`` to ``leaves``.

    Args:
        root_seq: Ancestral root sequence (non-empty).
        leaves: Mapping of leaf names to sequences or sequence of leaf strings.

    Returns:
        Dictionary with integer counts for ``ins_1``, ``ins_2_5``, ``ins_6_20``,
        ``ins_gt20``, ``del_1``, ``del_2_5``, ``del_6_20``, ``del_gt20``,
        ``total_ins``, and ``total_del``.

    Raises:
        ValueError: If ``root_seq`` is empty.
    """
    if not root_seq:
        raise ValueError("root_seq must not be empty.")

    hist = _empty_indel_histogram()
    leaf_seqs = (
        [str(seq) for seq in leaves.values()] if isinstance(leaves, Mapping) else list(leaves)
    )
    for leaf_seq in leaf_seqs:
        _, dels, ins = extract_variant_edits(root_seq, leaf_seq)
        for _, del_seq in dels:
            hist[f"del_{_length_bin_suffix(len(del_seq))}"] += 1
            hist["total_del"] += 1
        for _, ins_seq in ins:
            hist[f"ins_{_length_bin_suffix(len(ins_seq))}"] += 1
            hist["total_ins"] += 1
    return hist


def _align_leaves_to_root(root_seq: str, leaves: Sequence[str]) -> list[str]:
    """Project simulated leaves onto ``root_seq``'s exact ungapped residue columns."""
    aligned: list[str] = []
    for leaf in leaves:
        cols = list(root_seq)
        subs, dels, _ = extract_variant_edits(root_seq, leaf)
        for pos_wt, _, mut_aa in subs:
            cols[pos_wt] = mut_aa
        for pos_wt, deleted_seq in dels:
            for offset in range(len(deleted_seq)):
                cols[pos_wt + offset] = "-"
        aligned.append("".join(cols))
    return aligned


def _project_real_msa_to_root(root_seq: str, real_msa: Sequence[str]) -> list[str]:
    """Project ``real_msa`` onto ``root_seq``'s ungapped columns when gapped."""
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

    return _align_leaves_to_root(
        root_seq, [row.replace("-", "").replace(".", "") for row in real_msa]
    )


def _summarize_family_slice(
    records: Sequence[dict[str, Any]],
    *,
    include_coevolution: bool = False,
) -> dict[str, Any]:
    hist = _empty_indel_histogram()
    total_leaves = 0
    jsd_vals: list[float] = []
    for rec in records:
        total_leaves += int(rec["n_leaves"])
        if rec["conservation_jsd"] is not None:
            jsd_vals.append(float(rec["conservation_jsd"]))
        fam_hist = rec["indel_histogram"]
        for key in INDEL_HISTOGRAM_KEYS:
            hist[key] += int(fam_hist[key])

    summary: dict[str, Any] = {
        "n_families": len(records),
        "n_leaves": total_leaves,
        "mean_conservation_jsd": (float(sum(jsd_vals) / len(jsd_vals)) if jsd_vals else None),
        "indel_histogram": hist,
    }
    if include_coevolution:
        from tools.evo_eval.coevolution import summarize_coevolution_records

        coev_records = [rec["coevolution"] for rec in records if "coevolution" in rec]
        summary["coevolution"] = summarize_coevolution_records(coev_records)
    return summary


def _safe_filename(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in name)


def evaluate_peint_trees(
    families: Sequence[Mapping[str, Any]],
    evolve_fn: Callable[[str, float], str],
    *,
    novel_pfam_ids: AbstractSet[str] = frozenset(),
    long_threshold: int = 1022,
    fasta_out_dir: Path | None = None,
    compute_coevolution: bool = False,
    structures_dir: Path | None = None,
    dca_max_len: int = 512,
    min_seq_sep: int = 24,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run tree-guided simulation and conservation/indel evaluation across families.

    Args:
        families: Sequence of family dicts, each containing ``family_id``,
            ``root_seq``, ``newick``, and optional ``real_msa``.
        evolve_fn: Callable ``(parent_seq, branch_length) -> child_seq``.
        novel_pfam_ids: Set of ``family_id`` strings belonging to the held-out
            novel-Pfam out-of-distribution split.
        long_threshold: Root length threshold defining the ``long_proteins``
            slice (``len(root_seq) > long_threshold``).
        fasta_out_dir: Optional directory where simulated per-family FASTA files
            are written for downstream folding/ESM-IF1 evaluation.
        compute_coevolution: When ``True``, compute MI+APC and mfDCA+APC
            coevolution metrics (and contact recovery when ``structures_dir``
            provides matching truth files). Default ``False`` preserves the
            existing output schema.
        structures_dir: Optional directory of PDB/mmCIF/``.npy``/``.npz``
            contact truth files matched by family ID.
        dca_max_len: Maximum alignment width for mfDCA inversion.
        min_seq_sep: Minimum sequence separation for contact recovery scoring.
        device: Optional torch device override for mfDCA.

    Returns:
        Structured report with ``overall``, ``novel_pfam_ood``,
        ``long_proteins``, and per-family ``families`` entries.
    """
    if fasta_out_dir is not None:
        fasta_out_dir.mkdir(parents=True, exist_ok=True)

    contact_index: dict[str, Path] = {}
    preloaded_structs: dict[str, Any] = {}
    if compute_coevolution:
        from tools.evo_eval.coevolution import (
            _index_contact_dir,
            _load_contact_for_family,
            _preload_structures_map,
            evaluate_msa_coevolution,
        )

        contact_index = _index_contact_dir(structures_dir)
        preloaded_structs = _preload_structures_map(structures_dir)

    records: list[dict[str, Any]] = []
    for fam in families:
        family_id = str(fam["family_id"])
        root_seq = str(fam["root_seq"])
        newick_str = str(fam["newick"])
        real_msa = fam.get("real_msa")

        tree = parse_newick(newick_str)
        leaves = simulate_tree_leaves(root_seq, tree, evolve_fn)
        indel_hist = compute_indel_length_histogram(root_seq, leaves)
        aligned_real: list[str] | None = None
        aligned_sim: list[str] | None = None
        if real_msa:
            aligned_real = _project_real_msa_to_root(root_seq, real_msa)
            aligned_sim = _align_leaves_to_root(root_seq, list(leaves.values()))
            jsd = compute_site_conservation_jsd(aligned_real, aligned_sim)
        else:
            jsd = None

        fasta_path: Path | None = None
        if fasta_out_dir is not None:
            fasta_path = fasta_out_dir / f"{_safe_filename(family_id)}.fasta"
            lines = [f">{leaf_id}\n{leaves[leaf_id]}\n" for leaf_id in sorted(leaves)]
            fasta_path.write_text("".join(lines), encoding="utf-8")

        rec: dict[str, Any] = {
            "family_id": family_id,
            "root_length": len(root_seq),
            "n_leaves": len(leaves),
            "is_novel_pfam": family_id in novel_pfam_ids,
            "is_long": len(root_seq) > long_threshold,
            "conservation_jsd": jsd,
            "indel_histogram": indel_hist,
            "fasta_path": str(fasta_path) if fasta_path is not None else None,
        }
        if compute_coevolution:
            if aligned_sim is None:
                aligned_sim = _align_leaves_to_root(root_seq, list(leaves.values()))
            cmap, valid, mismatch_err = _load_contact_for_family(
                family_id,
                contact_index,
                preloaded_structs,
                expected_seq=root_seq,
                contact_threshold=8.0,
                use_cbeta=True,
            )
            coev = evaluate_msa_coevolution(
                aligned_sim,
                real_msa=aligned_real,
                contact_map=cmap,
                valid_mask=valid,
                min_seq_sep=min_seq_sep,
                dca_max_len=dca_max_len,
                device=device,
            )
            if mismatch_err is not None:
                coev["contact_truth_mismatch"] = True
                coev["contact_truth_error"] = mismatch_err
            rec["coevolution"] = coev
        records.append(rec)

    novel_records = [rec for rec in records if rec["is_novel_pfam"]]
    long_records = [rec for rec in records if rec["is_long"]]

    return {
        "overall": _summarize_family_slice(records, include_coevolution=compute_coevolution),
        "novel_pfam_ood": _summarize_family_slice(
            novel_records, include_coevolution=compute_coevolution
        ),
        "long_proteins": _summarize_family_slice(
            long_records, include_coevolution=compute_coevolution
        ),
        "families": records,
    }


def make_model_evolve_fn(
    model: OplmForMaskedLM,
    tokenizer: OplmTokenizerFast,
    *,
    dt_max: float = 0.05,
    temperature: float = 1.0,
    min_len: int = 10,
    max_len: int = 2046,
    seed: int = 42,
    device: torch.device | None = None,
) -> Callable[[str, float], str]:
    """Create a deterministic Mode 1b ``evolve_fn(seq, branch_len)`` wrapper.

    Args:
        model: Loaded ``OplmForMaskedLM`` with ``evo_enabled=True``.
        tokenizer: Matching ``OplmTokenizerFast`` instance.
        dt_max: Maximum adaptive tau-leaping step size.
        temperature: Sampling temperature ``tau > 0``.
        min_len: Minimum evolved sequence length floor.
        max_len: Maximum evolved sequence length ceiling.
        seed: Base random seed incremented deterministically per branch call.
        device: Optional torch device override.

    Returns:
        Branch evolution callable compatible with :func:`simulate_tree_leaves`.
    """
    call_counter = 0

    def _evolve(seq: str, branch_len: float) -> str:
        nonlocal call_counter
        branch_seed = seed + call_counter
        call_counter += 1
        cfg = EvolveConfig(
            target_t=float(branch_len),
            dt_max=dt_max,
            temperature=temperature,
            min_len=max(1, min(min_len, len(seq))),
            max_len=max_len,
            seed=branch_seed,
        )
        return evolve_sequence(model, tokenizer, seq, cfg, device=device).sequence

    return _evolve


def _load_families_json(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        raw_items: Any = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        raw_items = (
            payload["families"] if isinstance(payload, dict) and "families" in payload else payload
        )
    if not isinstance(raw_items, list) or not all(isinstance(item, dict) for item in raw_items):
        raise ValueError(f"Unsupported families manifest format in {path}.")
    return [dict(item) for item in raw_items]


def _extract_domain_set(value: Any, *, source: Path, family_id: str) -> set[str]:
    if isinstance(value, str):
        stripped = value.strip()
        return {stripped} if stripped else set()
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return {item.strip() for item in value if item.strip()}
    raise ValueError(
        f"Unsupported Pfam annotation value for {family_id!r} in {source}: "
        f"expected bool, str, or list[str]."
    )


def _load_train_family_ids(path: Path) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Training families file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_items: Any = (
        payload["families"] if isinstance(payload, dict) and "families" in payload else payload
    )
    if not isinstance(raw_items, list):
        raise ValueError(f"Expected list or {{'families': [...]}} in {path}.")
    train_ids: set[str] = set()
    for item in raw_items:
        if isinstance(item, dict) and "family_id" in item:
            train_ids.add(str(item["family_id"]))
        else:
            train_ids.add(str(item))
    return train_ids


def _load_novel_pfam_ids(
    path: Path | None,
    *,
    train_families_json: Path | None = None,
) -> set[str]:
    if path is None or not path.exists():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return {str(item) for item in payload}
    if isinstance(payload, dict):
        for key in ("novel_pfam_ids", "ood_families", "families"):
            if key in payload:
                items = payload[key]
                if not isinstance(items, list):
                    raise ValueError(f"Expected list for {key!r} in {path}.")
                return {str(item) for item in items}
        if not payload:
            return set()
        if all(isinstance(val, bool) for val in payload.values()):
            return {str(key) for key, val in payload.items() if val}

        domain_map = {
            str(key): _extract_domain_set(val, source=path, family_id=str(key))
            for key, val in payload.items()
        }
        if train_families_json is None:
            raise ValueError(
                f"{path} maps families to Pfam domains; --train-families-json is required "
                "to identify out-of-distribution novel-Pfam families."
            )
        train_ids = _load_train_family_ids(train_families_json)
        train_domains: set[str] = set()
        for train_id in train_ids:
            train_domains.update(domain_map.get(train_id, ()))
        return {
            fam_id
            for fam_id, doms in domain_map.items()
            if fam_id not in train_ids and doms and doms.isdisjoint(train_domains)
        }
    raise ValueError(f"Unsupported novel-Pfam annotation format in {path}.")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.evo_eval.trees",
        description="Simulate PEINT / long-protein phylogenetic trees with OPLM.evo.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="HF checkpoint directory.")
    parser.add_argument(
        "--families-json",
        type=Path,
        required=True,
        help="Path to JSON or JSONL file of family {family_id, root_seq, newick, real_msa?}.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument(
        "--novel-pfam-json",
        type=Path,
        default=None,
        help="Optional JSON listing novel-Pfam OOD IDs or family-to-Pfam domain annotations.",
    )
    parser.add_argument(
        "--train-families-json",
        type=Path,
        default=None,
        help=(
            "Optional training-family split JSON (e.g. aux/splits/14k5_fam.json) used to "
            "derive novel-Pfam OOD families when --novel-pfam-json is a domain map."
        ),
    )
    parser.add_argument("--long-threshold", type=int, default=1022)
    parser.add_argument("--dt-max", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-families", type=int, default=None)
    parser.add_argument(
        "--compute-coevolution",
        action="store_true",
        help="Compute MI+APC and mfDCA+APC coevolution metrics on simulated MSAs.",
    )
    parser.add_argument(
        "--structures-dir",
        type=Path,
        default=None,
        help="Optional directory of PDB/mmCIF/.npy/.npz contact truth files.",
    )
    parser.add_argument("--dca-max-len", type=int, default=512)
    parser.add_argument("--min-seq-sep", type=int, default=24)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Tier-2 phylogenetic tree simulation."""
    args = _build_arg_parser().parse_args(argv)
    resolved_device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = OplmForMaskedLM.from_pretrained(str(args.checkpoint)).to(resolved_device).eval()
    tokenizer = get_tokenizer()
    families = _load_families_json(args.families_json)
    if args.max_families is not None:
        families = families[: args.max_families]
    novel_ids = _load_novel_pfam_ids(
        args.novel_pfam_json,
        train_families_json=args.train_families_json,
    )

    max_len = min(2046, int(getattr(model.config, "max_position_embeddings", 2048)) - 2)
    evolve_fn = make_model_evolve_fn(
        model,
        tokenizer,
        dt_max=args.dt_max,
        temperature=args.temperature,
        max_len=max_len,
        seed=args.seed,
        device=resolved_device,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = evaluate_peint_trees(
        families,
        evolve_fn,
        novel_pfam_ids=novel_ids,
        long_threshold=args.long_threshold,
        fasta_out_dir=args.out_dir / "fastas",
        compute_coevolution=args.compute_coevolution,
        structures_dir=args.structures_dir,
        dca_max_len=args.dca_max_len,
        min_seq_sep=args.min_seq_sep,
        device=resolved_device,
    )
    summary_path = args.out_dir / "trees_summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
