"""Canonical 33-class all-atom token vocabulary, molecule types, and atom-name encoding.

Token IDs match the AF3/Boltz/ESMFold2 convention:
- ``0``: ``<pad>``, ``1``: ``<gap>`` (reserved)
- ``2..21``: 20 standard amino acids in alphabetical three-letter order (``ALA``..``VAL``)
- ``22``: ``UNK`` (unknown protein, atom-tokenized ligand/glycan/non-standard residue)
- ``23..26``: RNA nucleotides (``A``, ``G``, ``C``, ``U``), ``27``: ``UNK_RNA``
- ``28..31``: DNA nucleotides (``DA``, ``DG``, ``DC``, ``DT``), ``32``: ``UNK_DNA``
"""

from __future__ import annotations

from enum import IntEnum

__all__ = [
    "ATOM_NAME_CHARS",
    "ATOM_NAME_VOCAB",
    "DNA_RES_TYPES",
    "LM_UNKNOWN_ID",
    "MAX_ATOMIC_NUMBER",
    "NUM_RES_TYPES",
    "PROTEIN_1TO3",
    "PROTEIN_3TO1",
    "PROTEIN_RES_TYPES",
    "RES_TYPE_TO_CODE",
    "RNA_RES_TYPES",
    "SYMMETRIC_SWAP_PAIRS",
    "UNK_DNA_RES_TYPE",
    "UNK_RES_TYPE",
    "UNK_RNA_RES_TYPE",
    "MolType",
    "encode_atom_name",
]


class MolType(IntEnum):
    """Per-chain and per-token molecule type stored in ``STRUCTURE_SCHEMA`` v2."""

    PROTEIN = 0
    DNA = 1
    RNA = 2
    LIGAND = 3


NUM_RES_TYPES = 33
UNK_RES_TYPE = 22
UNK_RNA_RES_TYPE = 27
UNK_DNA_RES_TYPE = 32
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

RNA_RES_TYPES: dict[str, int] = {
    "A": 23,
    "G": 24,
    "C": 25,
    "U": 26,
    "UNK_RNA": UNK_RNA_RES_TYPE,
}

DNA_RES_TYPES: dict[str, int] = {
    "DA": 28,
    "DG": 29,
    "DC": 30,
    "DT": 31,
    "UNK_DNA": UNK_DNA_RES_TYPE,
}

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
PROTEIN_3TO1: dict[str, str] = {code: letter for letter, code in PROTEIN_1TO3.items()}

RES_TYPE_TO_CODE: dict[int, str] = {
    **{res_type: code for code, res_type in PROTEIN_RES_TYPES.items()},
    **{res_type: code for code, res_type in RNA_RES_TYPES.items()},
    **{res_type: code for code, res_type in DNA_RES_TYPES.items()},
}

# Planar C2-symmetric side-chain heavy-atom swap pairs in ResidueTemplate.atoms slot order.
# Coupled pairs (PHE/TYR) flip together as one 180-degree ring rotation.
SYMMETRIC_SWAP_PAIRS: dict[str, tuple[tuple[int, int], ...]] = {
    "ARG": ((9, 10),),  # NH1 <-> NH2
    "ASP": ((6, 7),),  # OD1 <-> OD2
    "GLU": ((7, 8),),  # OE1 <-> OE2
    "PHE": ((6, 7), (8, 9)),  # CD1 <-> CD2 and CE1 <-> CE2
    "TYR": ((6, 7), (8, 9)),  # CD1 <-> CD2 and CE1 <-> CE2
}


def encode_atom_name(name: str) -> tuple[int, int, int, int]:
    """Left-aligned four-character encoding, ``ord(c) - 32`` per character (space is 0)."""
    padded = name.ljust(ATOM_NAME_CHARS)[:ATOM_NAME_CHARS]
    codes = tuple(ord(c) - 32 for c in padded)
    if any(not 0 <= c < ATOM_NAME_VOCAB for c in codes):
        raise ValueError(f"atom name {name!r} has characters outside the 64-symbol vocabulary")
    return codes  # ty: ignore[invalid-return-type]  # tuple length fixed by ATOM_NAME_CHARS
