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
        """Index of CA in this residue template."""
        return self.atoms.index("CA")

    @property
    def representative_atom(self) -> int:
        """Index of CB, or CA when the residue has no CB (distogram/confidence representative)."""
        return self.atoms.index("CB") if "CB" in self.atoms else self.center_atom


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
