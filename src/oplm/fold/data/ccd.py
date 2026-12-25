"""Reference conformer templates; re-exports vocabulary symbols from ``vocab.py``.

Reference conformers come from ``reference_conformers.json`` next to this file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import torch

from oplm.fold.data.vocab import (
    ATOM_NAME_CHARS,
    ATOM_NAME_VOCAB,
    LM_UNKNOWN_ID,
    MAX_ATOMIC_NUMBER,
    NUM_RES_TYPES,
    PROTEIN_1TO3,
    PROTEIN_3TO1,
    PROTEIN_RES_TYPES,
    RES_TYPE_TO_CODE,
    SYMMETRIC_SWAP_PAIRS,
    UNK_RES_TYPE,
    encode_atom_name,
)

__all__ = [
    "ATOM_NAME_CHARS",
    "ATOM_NAME_VOCAB",
    "LM_UNKNOWN_ID",
    "MAX_ATOMIC_NUMBER",
    "NUM_RES_TYPES",
    "PROTEIN_1TO3",
    "PROTEIN_3TO1",
    "PROTEIN_RES_TYPES",
    "RES_TYPE_TO_CODE",
    "SYMMETRIC_SWAP_PAIRS",
    "UNK_RES_TYPE",
    "ReferenceConformers",
    "ResidueTemplate",
    "encode_atom_name",
]


_PURINE_CODES = frozenset({"A", "G", "DA", "DG"})
_PYRIMIDINE_CODES = frozenset({"C", "U", "DC", "DT"})


@dataclass(frozen=True)
class ResidueTemplate:
    """Heavy atoms of one residue type in model order, with reference geometry."""

    name: str
    atoms: tuple[str, ...]
    elements: tuple[int, ...]
    charges: tuple[int, ...]
    positions: torch.Tensor  # (n_atoms, 3) float32, the reference conformer

    @property
    def num_atoms(self) -> int:
        """Number of heavy atoms in this residue template."""
        return len(self.atoms)

    @property
    def center_atom(self) -> int:
        """Index of ``CA`` for protein or ``C1'`` for nucleic-acid templates."""
        if "CA" in self.atoms:
            return self.atoms.index("CA")
        if "C1'" in self.atoms:
            return self.atoms.index("C1'")
        raise ValueError(
            f"residue template {self.name!r} lacks a center atom (expected 'CA' or \"C1'\")"
        )

    @property
    def representative_atom(self) -> int:
        """Index of the distogram/confidence representative atom.

        Uses ``CB`` when present, else ``CA`` for protein templates, ``C4`` for purines
        (``A``, ``G``, ``DA``, ``DG``), ``C2`` for pyrimidines (``C``, ``U``, ``DC``, ``DT``),
        and ``center_atom`` (``C1'``) otherwise.
        """
        if "CB" in self.atoms:
            return self.atoms.index("CB")
        if "CA" in self.atoms:
            return self.atoms.index("CA")
        if self.name in _PURINE_CODES and "C4" in self.atoms:
            return self.atoms.index("C4")
        if self.name in _PYRIMIDINE_CODES and "C2" in self.atoms:
            return self.atoms.index("C2")
        return self.center_atom

    @property
    def frame_atoms(self) -> tuple[int, int, int]:
        """Indices of ``(N, CA, C)`` for protein or ``(C1', C3', C4')`` for nucleic acids."""
        if all(name in self.atoms for name in ("N", "CA", "C")):
            return (self.atoms.index("N"), self.atoms.index("CA"), self.atoms.index("C"))
        if all(name in self.atoms for name in ("C1'", "C3'", "C4'")):
            return (self.atoms.index("C1'"), self.atoms.index("C3'"), self.atoms.index("C4'"))
        raise ValueError(
            f"residue template {self.name!r} lacks complete frame atoms "
            "(expected ('N', 'CA', 'C') or (\"C1'\", \"C3'\", \"C4'\"))"
        )


class ReferenceConformers:
    """Residue templates keyed by three-letter code."""

    def __init__(self, residues: dict[str, ResidueTemplate], source: str) -> None:
        self._residues = residues
        self.source = source

    @classmethod
    def load(cls, path: Path | None = None) -> ReferenceConformers:
        """Load the packaged table, or a JSON file with the same schema."""
        if path is None:
            text = (
                resources.files("oplm.fold.data").joinpath("reference_conformers.json").read_text()
            )
        else:
            text = Path(path).read_text()
        raw = json.loads(text)
        residues = {}
        for code, entry in raw["residues"].items():
            raw_pos = torch.tensor(entry["positions"], dtype=torch.float32)
            residues[code] = ResidueTemplate(
                name=code,
                atoms=tuple(entry["atoms"]),
                elements=tuple(entry["elements"]),
                charges=tuple(entry["charges"]),
                positions=raw_pos - raw_pos.mean(dim=0),
            )
        return cls(residues, raw["source"])

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(self._residues)

    def __getitem__(self, code: str) -> ResidueTemplate:
        return self._residues[code]
