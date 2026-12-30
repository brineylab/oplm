"""SAbDab summary TSV loader and canonical VH CDR-H3 extractor."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

_MISSING_VALUES: frozenset[str] = frozenset({"", "NA", "NONE", "?", "."})
_CDRH3_RE = re.compile(r"C([A-Z]{2,32})W[GA][A-Z]G")
_CDRH3_SEARCH_START = 75
_CDRH3_ANCHOR_END = 140


@dataclass(frozen=True, slots=True)
class SabdabRecord:
    """One antibody/nanobody entry parsed from ``sabdab_summary_all.tsv``."""

    pdb_id: str
    h_chain: str | None
    l_chain: str | None
    antigen_chains: tuple[str, ...]
    antigen_type: str | None


def _clean_field(raw: str | None) -> str | None:
    if raw is None:
        return None
    val = raw.strip()
    if val.upper() in _MISSING_VALUES:
        return None
    return val


def load_sabdab_index(tsv_path: Path) -> dict[str, list[SabdabRecord]]:
    """Load a tab-delimited ``sabdab_summary_all.tsv`` file keyed by lowercase PDB ID.

    Reads ``pdb``, ``Hchain``, ``Lchain``, ``antigen_chain``, and ``antigen_type`` columns,
    ignoring ``NA``/empty chain identifiers and splitting multi-chain antigens on ``|``.
    """
    index: dict[str, list[SabdabRecord]] = {}
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            raw_pdb = _clean_field(row.get("pdb"))
            if raw_pdb is None:
                continue
            pdb_id = raw_pdb.lower()
            h_chain = _clean_field(row.get("Hchain"))
            l_chain = _clean_field(row.get("Lchain"))
            raw_ag = _clean_field(row.get("antigen_chain"))
            ag_chains: list[str] = []
            seen_ag: set[str] = set()
            if raw_ag is not None:
                for part in raw_ag.split("|"):
                    cleaned = _clean_field(part)
                    if cleaned is not None and cleaned not in seen_ag:
                        seen_ag.add(cleaned)
                        ag_chains.append(cleaned)
            antigen_type = _clean_field(row.get("antigen_type"))
            index.setdefault(pdb_id, []).append(
                SabdabRecord(
                    pdb_id=pdb_id,
                    h_chain=h_chain,
                    l_chain=l_chain,
                    antigen_chains=tuple(ag_chains),
                    antigen_type=antigen_type,
                )
            )
    return index


def extract_cdrh3_from_vh(vh_seq: str) -> str | None:
    """Extract the inner CDR-H3 sequence between conserved framework-3 ``C`` and ``W[GA].G``.

    Anchors the conserved cysteine in 0-based residues ``75..140`` of ``vh_seq`` and requires
    between 2 and 32 CDR-H3 residues matching ``C[A-Z]{2,32}W[GA][A-Z]G``.
    """
    seq = "".join(vh_seq.upper().split())
    if len(seq) < _CDRH3_SEARCH_START + 7:
        return None
    match = _CDRH3_RE.search(seq, _CDRH3_SEARCH_START)
    if match is None or match.start() > _CDRH3_ANCHOR_END:
        return None
    return match.group(1)
