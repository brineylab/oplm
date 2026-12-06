"""Residue vocabulary, atom-name encoding and reference conformers for featurization.

Values match ESMFold2's residue vocabulary (ids 2..21 are the twenty standard amino acids by
alphabetical three-letter code, 22 is UNK), heavy-atom order per residue, formal charges, and
left-aligned four-character atom-name encoding. Reference conformers come from
``reference_conformers.json`` next to this file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import torch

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

NUM_RES_TYPES = 33
UNK_RES_TYPE = 22
LM_UNKNOWN_ID = 24
MAX_ATOMIC_NUMBER = 128
ATOM_NAME_CHARS = 4
ATOM_NAME_VOCAB = 64

_THREE_LETTER = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
)
PROTEIN_RES_TYPES: dict[str, int] = {code: 2 + i for i, code in enumerate(_THREE_LETTER)}
PROTEIN_RES_TYPES["UNK"] = UNK_RES_TYPE
PROTEIN_1TO3: dict[str, str] = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
    "X": "UNK",
}


def encode_atom_name(name: str) -> tuple[int, int, int, int]:
    """Left-aligned four-character encoding, ``ord(c) - 32`` per character (space is 0)."""
    padded = name.ljust(ATOM_NAME_CHARS)[:ATOM_NAME_CHARS]
    codes = tuple(ord(c) - 32 for c in padded)
    if any(not 0 <= c < ATOM_NAME_VOCAB for c in codes):
        raise ValueError(f"atom name {name!r} has characters outside the 64-symbol vocabulary")
    return codes  # ty: ignore[invalid-return-type]  # tuple length fixed by ATOM_NAME_CHARS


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


PROTEIN_3TO1: dict[str, str] = {code: letter for letter, code in PROTEIN_1TO3.items()}
RES_TYPE_TO_CODE: dict[int, str] = {res_type: code for code, res_type in PROTEIN_RES_TYPES.items()}
# Planar C2-symmetric side-chain heavy-atom swap pairs in ResidueTemplate.atoms slot order.
# Coupled pairs (PHE/TYR) flip together as one 180-degree ring rotation.
SYMMETRIC_SWAP_PAIRS: dict[str, tuple[tuple[int, int], ...]] = {
    "ARG": ((9, 10),),  # NH1 <-> NH2
    "ASP": ((6, 7),),  # OD1 <-> OD2
    "GLU": ((7, 8),),  # OE1 <-> OE2
    "PHE": ((6, 7), (8, 9)),  # CD1 <-> CD2 and CE1 <-> CE2
    "TYR": ((6, 7), (8, 9)),  # CD1 <-> CD2 and CE1 <-> CE2
}
