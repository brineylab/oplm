"""Shared Parquet schemas, constants, and CIGAR/A3M/hash primitives for OPLM.evo data."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import pyarrow as pa

STANDARD_AAS: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")

MIN_SEQ_LEN: int = 50
MAX_SEQ_LEN: int = 2046
MIN_DISTANCE_T: float = 0.01
MAX_DISTANCE_T: float = 2.5
SHORT_T_MAX: float = 0.20
MEDIUM_T_MAX: float = 0.70
MIN_RECIPROCAL_COV: float = 0.80
MAX_INDEL_LEN: int = 50
MAX_INDEL_FRAC: float = 0.25

BIT_TRROSETTA: int = 1
BIT_STRUCTURE: int = 2
BIT_UNIREF_EVAL: int = 4
BIT_EVO_VALTEST: int = 8

DIVERGENCE_BINS: tuple[str, str, str] = ("short", "medium", "deep")

MANIFEST_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("sequence_id", pa.string(), nullable=False),
        pa.field("sequence", pa.string(), nullable=False),
        pa.field("holdout_flags", pa.uint16(), nullable=False),
    ]
)

MSA_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("sequence_id", pa.string(), nullable=False),
        pa.field("sequence", pa.string(), nullable=False),
        pa.field("msa_a3m", pa.large_string(), nullable=False),
        pa.field("msa_depth", pa.int32(), nullable=False),
        pa.field("neff", pa.float32(), nullable=False),
        pa.field("neff_sqrt_l", pa.float32(), nullable=False),
        pa.field("n_insert_seqs", pa.int32(), nullable=False),
        pa.field("n_uniref30_hits", pa.int32(), nullable=False),
        pa.field("n_envdb_hits", pa.int32(), nullable=False),
        pa.field("c30_cluster_id", pa.string(), nullable=False),
        pa.field("holdout_flags", pa.uint16(), nullable=False),
    ]
)

MSA_TMP_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("row_idx", pa.int32(), nullable=False),
        *MSA_SCHEMA,
    ]
)

PAIR_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("pair_id", pa.string(), nullable=False),
        pa.field("seq_a", pa.string(), nullable=False),
        pa.field("seq_b", pa.string(), nullable=False),
        pa.field("cigar", pa.string(), nullable=False),
        pa.field("distance_t", pa.float32(), nullable=False),
        pa.field("seq_identity", pa.float32(), nullable=False),
        pa.field("n_sub", pa.int32(), nullable=False),
        pa.field("n_ins", pa.int32(), nullable=False),
        pa.field("n_del", pa.int32(), nullable=False),
        pa.field("max_indel_len", pa.int32(), nullable=False),
        pa.field("family_id", pa.string(), nullable=False),
        pa.field("c30_cluster_id", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("db_source", pa.string(), nullable=False),
    ]
)

_CIGAR_RUN_RE = re.compile(r"(\d+)([=XID])")
_UNALIGN_TRANS = str.maketrans("", "", "-.*")


@dataclass(frozen=True, slots=True)
class CigarStats:
    """Summary statistics computed by validating and applying an alignment CIGAR."""

    n_match: int
    n_sub: int
    n_ins: int
    n_del: int
    max_indel_len: int
    cov_a: float
    cov_b: float
    seq_identity: float


def _parse_cigar(cigar: str) -> list[tuple[int, str]]:
    """Parse an extended CIGAR string (``=``, ``X``, ``I``, ``D``) into positive runs."""
    if not cigar:
        raise ValueError("CIGAR string must not be empty")
    runs: list[tuple[int, str]] = []
    pos = 0
    for match in _CIGAR_RUN_RE.finditer(cigar):
        if match.start() != pos:
            raise ValueError(f"Malformed CIGAR at index {pos}: {cigar!r}")
        count = int(match.group(1))
        if count <= 0:
            raise ValueError(f"CIGAR run length must be positive, got {count} in {cigar!r}")
        runs.append((count, match.group(2)))
        pos = match.end()
    if pos != len(cigar):
        raise ValueError(f"Malformed CIGAR at index {pos}: {cigar!r}")
    return runs


def flip_cigar(cigar: str) -> str:
    """Return the CIGAR string corresponding to swapping ``seq_a`` and ``seq_b``."""
    runs = _parse_cigar(cigar)
    flipped_parts: list[str] = []
    for count, op in runs:
        if op == "I":
            flipped_op = "D"
        elif op == "D":
            flipped_op = "I"
        else:
            flipped_op = op
        flipped_parts.append(f"{count}{flipped_op}")
    return "".join(flipped_parts)


def canonicalize_pair(seq_a: str, seq_b: str, cigar: str) -> tuple[str, str, str, str]:
    """Order a sequence pair lexicographically and compute its deterministic ``pair_id``.

    Args:
        seq_a: Query/first protein sequence.
        seq_b: Target/second protein sequence.
        cigar: Extended CIGAR string aligning ``seq_a`` to ``seq_b``.

    Returns:
        Tuple ``(canon_a, canon_b, canon_cigar, pair_id)`` where ``canon_a <= canon_b``
        and ``pair_id`` is a 16-character lowercase hex BLAKE2b digest.
    """
    if seq_b < seq_a:
        canon_a, canon_b = seq_b, seq_a
        canon_cigar = flip_cigar(cigar)
    else:
        _parse_cigar(cigar)
        canon_a, canon_b = seq_a, seq_b
        canon_cigar = cigar
    pair_id = hashlib.blake2b(f"{canon_a}\t{canon_b}".encode(), digest_size=8).hexdigest()
    return canon_a, canon_b, canon_cigar, pair_id


def apply_cigar(seq_a: str, cigar: str, seq_b: str) -> CigarStats:
    """Validate an extended CIGAR against ``seq_a`` and ``seq_b`` and compute stats.

    Raises:
        ValueError: If the CIGAR is empty/malformed, lengths do not match, ``=``
            covers mismatched residues, or ``X`` covers identical residues.
    """
    runs = _parse_cigar(cigar)
    len_a = len(seq_a)
    len_b = len(seq_b)
    ia = 0
    ib = 0
    n_match = 0
    n_sub = 0
    n_ins = 0
    n_del = 0
    max_indel_len = 0

    for count, op in runs:
        if op == "=":
            if ia + count > len_a or ib + count > len_b:
                raise ValueError(f"CIGAR op {count}= exceeds sequence bounds")
            if seq_a[ia : ia + count] != seq_b[ib : ib + count]:
                raise ValueError(f"CIGAR op {count}= covers mismatched residues")
            ia += count
            ib += count
            n_match += count
        elif op == "X":
            if ia + count > len_a or ib + count > len_b:
                raise ValueError(f"CIGAR op {count}X exceeds sequence bounds")
            for k in range(count):
                if seq_a[ia + k] == seq_b[ib + k]:
                    raise ValueError(f"CIGAR op {count}X covers identical residues")
            ia += count
            ib += count
            n_sub += count
        elif op == "I":
            if ib + count > len_b:
                raise ValueError(f"CIGAR op {count}I exceeds seq_b bounds")
            ib += count
            n_ins += count
            if count > max_indel_len:
                max_indel_len = count
        elif op == "D":
            if ia + count > len_a:
                raise ValueError(f"CIGAR op {count}D exceeds seq_a bounds")
            ia += count
            n_del += count
            if count > max_indel_len:
                max_indel_len = count

    if ia != len_a or ib != len_b:
        raise ValueError(f"CIGAR consumed ({ia}, {ib}) residues, expected ({len_a}, {len_b})")

    first_aligned = next((idx for idx, (_, op) in enumerate(runs) if op in ("=", "X")), None)
    if first_aligned is None:
        cov_a = 0.0
        cov_b = 0.0
    else:
        last_aligned = (
            len(runs)
            - 1
            - next(idx for idx, (_, op) in enumerate(reversed(runs)) if op in ("=", "X"))
        )
        lead_d = sum(count for count, op in runs[:first_aligned] if op == "D")
        lead_i = sum(count for count, op in runs[:first_aligned] if op == "I")
        trail_d = sum(count for count, op in runs[last_aligned + 1 :] if op == "D")
        trail_i = sum(count for count, op in runs[last_aligned + 1 :] if op == "I")
        cov_a = (len_a - lead_d - trail_d) / len_a if len_a > 0 else 0.0
        cov_b = (len_b - lead_i - trail_i) / len_b if len_b > 0 else 0.0

    total = n_match + n_sub + n_ins + n_del
    seq_identity = n_match / total if total > 0 else 0.0

    return CigarStats(
        n_match=n_match,
        n_sub=n_sub,
        n_ins=n_ins,
        n_del=n_del,
        max_indel_len=max_indel_len,
        cov_a=cov_a,
        cov_b=cov_b,
        seq_identity=seq_identity,
    )


def divergence_bin(distance_t: float) -> str:
    """Map an evolutionary distance ``distance_t`` into ``('short', 'medium', 'deep')``."""
    if not (MIN_DISTANCE_T <= distance_t <= MAX_DISTANCE_T):
        raise ValueError(f"distance_t={distance_t!r} outside [{MIN_DISTANCE_T}, {MAX_DISTANCE_T}]")
    if distance_t <= SHORT_T_MAX:
        return "short"
    if distance_t <= MEDIUM_T_MAX:
        return "medium"
    return "deep"


def shard_bucket(key: str, num_shards: int, seed: int = 42) -> tuple[int, bytes]:
    """Deterministically hash ``key`` into ``[0, num_shards)`` and return ``(bucket, digest)``."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    digest = hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest()
    bucket = int.from_bytes(digest, "big") % num_shards
    return bucket, digest


def parse_a3m_text(text: str) -> list[tuple[str, str]]:
    """Parse A3M text into ``[(seq_id, a3m_seq), ...]``, stripping ``\\x00`` bytes."""
    cleaned = text.replace("\x00", "")
    records: list[tuple[str, str]] = []
    current_id: str | None = None
    seq_parts: list[str] = []

    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith(">"):
            if current_id is not None:
                records.append((current_id, "".join(seq_parts)))
            header_body = stripped[1:].strip()
            current_id = header_body.split(None, 1)[0] if header_body else ""
            seq_parts = []
        else:
            if current_id is None:
                raise ValueError("A3M sequence line encountered before header")
            seq_parts.append("".join(raw_line.split()))

    if current_id is not None:
        records.append((current_id, "".join(seq_parts)))

    return records


def unalign_a3m_seq(a3m_seq: str) -> str:
    """Strip gaps, stop markers, and whitespace from an A3M sequence and uppercase it."""
    return "".join(a3m_seq.split()).translate(_UNALIGN_TRANS).upper()


def is_valid_protein(
    seq: str,
    *,
    min_len: int = MIN_SEQ_LEN,
    max_len: int = MAX_SEQ_LEN,
) -> bool:
    """Return True iff ``seq`` has length in ``[min_len, max_len]`` and standard AAs only."""
    return min_len <= len(seq) <= max_len and STANDARD_AAS.issuperset(seq)
