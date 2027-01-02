"""MMseqs2 clustering and homology search with short-sequence Python fallbacks."""

from __future__ import annotations

import math
import shutil
from collections import defaultdict
from typing import TYPE_CHECKING

from oplm.data.build.mmseqs import run_mmseqs_cmd

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

_MAX_NA_PYTHON_FALLBACK_LEN = 30
_QUERY_COV_THRESHOLD = 0.5
_CLUSTER_COV_THRESHOLD = 0.8
_MAX_SEED_LEN = 8


def _clean_seq(seq: str) -> str:
    return "".join(seq.upper().split())


def _norm_for_cmp(seq: str, dbtype: int) -> str:
    return seq.replace("U", "T") if dbtype == 2 else seq


def _ambig_char(dbtype: int) -> str:
    return "N" if dbtype == 2 else "X"


def _write_fasta(path: Path, records: Sequence[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for seq_id, seq in records:
            fh.write(f">{seq_id}\n{seq}\n")


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _group_by_sequence(seqs: Mapping[str, str], dbtype: int) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for seq_id in sorted(seqs):
        cleaned = _norm_for_cmp(_clean_seq(seqs[seq_id]), dbtype)
        grouped[cleaned].append(seq_id)
    return grouped


def cluster_sequences(
    seqs: Mapping[str, str],
    workdir: Path,
    *,
    min_seq_id: float,
    dbtype: int,
    min_len_mmseqs: int = 10,
    mmseqs: str = "mmseqs",
    threads: int = 8,
) -> dict[str, str]:
    """Cluster sequences with MMseqs2 ``easy-cluster``, grouping short sequences exactly.

    Args:
        seqs: Mapping from sequence identifier to raw amino-acid or nucleotide sequence.
        workdir: Scratch directory for FASTA inputs and MMseqs2 temporary outputs.
        min_seq_id: Minimum fractional sequence identity in ``(0, 1]``.
        dbtype: MMseqs2 database type (``1`` for protein, ``2`` for nucleotide).
        min_len_mmseqs: Minimum sequence length sent to MMseqs2; shorter sequences cluster by
            exact normalized sequence identity.
        mmseqs: Path or name of the ``mmseqs`` executable.
        threads: Number of MMseqs2 worker threads.

    Returns:
        Mapping from every input ``seq_id`` to a deterministic representative ``seq_id``.
    """
    if not seqs:
        return {}
    if not (0.0 < min_seq_id <= 1.0):
        raise ValueError(f"min_seq_id must be in (0, 1]; got {min_seq_id}")
    if dbtype not in (1, 2):
        raise ValueError(f"dbtype must be 1 (protein) or 2 (nucleotide); got {dbtype}")
    if min_len_mmseqs < 1:
        raise ValueError(f"min_len_mmseqs must be >= 1; got {min_len_mmseqs}")

    _reset_dir(workdir)
    grouped = _group_by_sequence(seqs, dbtype)
    result: dict[str, str] = {}

    long_groups: list[tuple[str, list[str]]] = []
    for seq, ids in grouped.items():
        canon_id = ids[0]
        if len(seq) < min_len_mmseqs:
            for seq_id in ids:
                result[seq_id] = canon_id
        else:
            long_groups.append((seq, ids))

    if not long_groups:
        return result

    if len(long_groups) == 1:
        _, ids = long_groups[0]
        rep = ids[0]
        for seq_id in ids:
            result[seq_id] = rep
        return result

    internal_to_ids: dict[str, list[str]] = {}
    fasta_records: list[tuple[str, str]] = []
    for idx, (seq, ids) in enumerate(sorted(long_groups, key=lambda item: item[1][0])):
        internal = f"s{idx}"
        internal_to_ids[internal] = ids
        fasta_records.append((internal, seq))

    fasta_path = workdir / "input.fasta"
    prefix = workdir / "clusters"
    tmp_dir = workdir / "tmp"
    _write_fasta(fasta_path, fasta_records)

    run_mmseqs_cmd(
        mmseqs,
        [
            "easy-cluster",
            str(fasta_path),
            str(prefix),
            str(tmp_dir),
            "--min-seq-id",
            f"{min_seq_id}",
            "-c",
            f"{_CLUSTER_COV_THRESHOLD}",
            "--cov-mode",
            "0",
            "-s",
            "7.5",
            "--dbtype",
            str(dbtype),
            "--threads",
            str(threads),
        ],
    )

    cluster_tsv = prefix.parent / f"{prefix.name}_cluster.tsv"
    members_by_rep: dict[str, list[str]] = defaultdict(list)
    seen_internals: set[str] = set()
    if cluster_tsv.is_file():
        with cluster_tsv.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                rep_int, mem_int = parts[0], parts[1]
                if mem_int not in internal_to_ids:
                    continue
                members_by_rep[rep_int].extend(internal_to_ids[mem_int])
                seen_internals.add(mem_int)

    for all_member_ids in members_by_rep.values():
        if not all_member_ids:
            continue
        canon_rep = min(all_member_ids)
        for seq_id in all_member_ids:
            result[seq_id] = canon_rep

    for internal, ids in internal_to_ids.items():
        if internal not in seen_internals:
            canon_rep = ids[0]
            for seq_id in ids:
                result[seq_id] = canon_rep

    return result


def _ungapped_matches(q: str, t: str, t_start: int, ambig: str) -> int:
    matches = 0
    for idx, ch in enumerate(q):
        if ch != ambig and ch == t[t_start + idx]:
            matches += 1
    return matches


def _semi_global_within_edits(q: str, t_slice: str, max_edits: int, ambig: str) -> bool:
    """Return True if all of ``q`` aligns to a substring of ``t_slice`` with ``<= max_edits``."""
    lq = len(q)
    lt = len(t_slice)
    if lq == 0 or lt == 0:
        return False
    prev = [0] * (lt + 1)
    for i in range(1, lq + 1):
        qc = q[i - 1]
        curr = [i] + [0] * lt
        row_min = i
        for j in range(1, lt + 1):
            sub_cost = 0 if (qc != ambig and qc == t_slice[j - 1]) else 1
            val = prev[j - 1] + sub_cost
            del_cost = prev[j] + 1
            if del_cost < val:
                val = del_cost
            ins_cost = curr[j - 1] + 1
            if ins_cost < val:
                val = ins_cost
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_edits:
            return False
        prev = curr
    return min(prev) <= max_edits


def _short_query_matches_target(
    q: str,
    t: str,
    *,
    min_seq_id: float,
    ambig: str,
    seed_positions: Sequence[tuple[int, int]] = (),
) -> bool:
    """Check whether short query ``q`` matches target ``t`` at ``>= min_seq_id`` over ``len(q)``."""
    lq = len(q)
    lt = len(t)
    if lq == 0 or lt == 0:
        return False
    min_matches = math.ceil((min_seq_id - 1e-9) * lq)
    max_edits = lq - min_matches
    if lt < min_matches:
        return False
    if ambig not in q and q in t:
        return True

    if seed_positions and lt >= lq:
        checked_starts: set[int] = set()
        for q_off, t_pos in seed_positions:
            t_start = t_pos - q_off
            if 0 <= t_start <= lt - lq and t_start not in checked_starts:
                checked_starts.add(t_start)
                if _ungapped_matches(q, t, t_start, ambig) >= min_matches:
                    return True
        if max_edits > 0:
            checked_windows: set[tuple[int, int]] = set()
            for q_off, t_pos in seed_positions:
                win_start = max(0, t_pos - q_off - max_edits)
                win_end = min(lt, t_pos - q_off + lq + max_edits)
                key = (win_start, win_end)
                if key not in checked_windows:
                    checked_windows.add(key)
                    if _semi_global_within_edits(q, t[win_start:win_end], max_edits, ambig):
                        return True
        return False

    if lt >= lq:
        for t_start in range(lt - lq + 1):
            if _ungapped_matches(q, t, t_start, ambig) >= min_matches:
                return True
    else:
        for q_start in range(lq - lt + 1):
            matches = 0
            for idx, ch in enumerate(t):
                if ch != ambig and ch == q[q_start + idx]:
                    matches += 1
            if matches >= min_matches:
                return True

    if max_edits > 0:
        return _semi_global_within_edits(q, t, max_edits, ambig)
    return False


def _pigeonhole_chunks(q: str, max_edits: int) -> list[tuple[int, str]]:
    """Split ``q`` into ``max_edits + 1`` disjoint contiguous chunks for exact seeding."""
    lq = len(q)
    n_chunks = max_edits + 1
    if n_chunks <= 0 or n_chunks > lq:
        return []
    base = lq // n_chunks
    if base == 0:
        return []
    rem = lq % n_chunks
    chunks: list[tuple[int, str]] = []
    pos = 0
    for i in range(n_chunks):
        clen = min(_MAX_SEED_LEN, base + (1 if i < rem else 0))
        chunks.append((pos, q[pos : pos + clen]))
        pos += base + (1 if i < rem else 0)
    return chunks


def _build_kmer_index(targets: Sequence[str], k: int) -> dict[str, list[tuple[int, int]]]:
    index: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for t_idx, seq in enumerate(targets):
        limit = len(seq) - k + 1
        if limit <= 0:
            continue
        for pos in range(limit):
            index[seq[pos : pos + k]].append((t_idx, pos))
    return index


def _search_short_queries_python(
    short_queries: Sequence[str],
    all_targets: Sequence[str],
    *,
    min_seq_id: float,
    dbtype: int,
) -> list[tuple[str, str]]:
    """Find homologous ``(query_seq, target_seq)`` pairs for short queries without MMseqs2."""
    if not short_queries or not all_targets:
        return []
    ambig = _ambig_char(dbtype)
    norm_targets = [_norm_for_cmp(t, dbtype) for t in all_targets]
    kmer_indices: dict[int, dict[str, list[tuple[int, int]]]] = {}
    matches: list[tuple[str, str]] = []

    for q_raw in short_queries:
        q = _norm_for_cmp(q_raw, dbtype)
        lq = len(q)
        if lq == 0:
            continue
        min_matches = math.ceil((min_seq_id - 1e-9) * lq)
        if lq - q.count(ambig) < min_matches:
            continue
        max_edits = lq - min_matches
        chunks = _pigeonhole_chunks(q, max_edits)
        # Only use pigeonhole k-mer seeding when chunks are long enough to prune effectively.
        if chunks and min(len(sub) for _, sub in chunks) >= 2 and len(norm_targets) >= 16:
            cand_positions: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for q_off, chunk in chunks:
                if ambig in chunk:
                    continue
                k = len(chunk)
                idx = kmer_indices.get(k)
                if idx is None:
                    idx = _build_kmer_index(norm_targets, k)
                    kmer_indices[k] = idx
                for t_idx, t_pos in idx.get(chunk, ()):
                    cand_positions[t_idx].append((q_off, t_pos))
            for t_idx, positions in cand_positions.items():
                if _short_query_matches_target(
                    q,
                    norm_targets[t_idx],
                    min_seq_id=min_seq_id,
                    ambig=ambig,
                    seed_positions=positions,
                ):
                    matches.append((q_raw, all_targets[t_idx]))
        else:
            for t_raw, t_norm in zip(all_targets, norm_targets, strict=True):
                if _short_query_matches_target(q, t_norm, min_seq_id=min_seq_id, ambig=ambig):
                    matches.append((q_raw, t_raw))

    return matches


def _search_short_targets_python(
    long_queries: Sequence[str],
    short_targets: Sequence[str],
    *,
    min_seq_id: float,
    dbtype: int,
) -> list[tuple[str, str]]:
    """Catch hits where a short target covers at least 50% of a longer query."""
    if not long_queries or not short_targets:
        return []
    ambig = _ambig_char(dbtype)
    valid_targets: list[tuple[str, str, int, int, int]] = []
    for t_raw in short_targets:
        t_norm = _norm_for_cmp(t_raw, dbtype)
        lt = len(t_norm)
        if lt == 0:
            continue
        min_matches = math.ceil((min_seq_id - 1e-9) * lt)
        if lt - t_norm.count(ambig) < min_matches:
            continue
        valid_targets.append((t_raw, t_norm, lt, min_matches, lt - min_matches))
    if not valid_targets:
        return []
    max_lt = max(item[2] for item in valid_targets)
    matches: list[tuple[str, str]] = []
    for q_raw in long_queries:
        q = _norm_for_cmp(q_raw, dbtype)
        lq = len(q)
        min_len_for_cov = math.ceil(lq * _QUERY_COV_THRESHOLD - 1e-9)
        if min_len_for_cov > max_lt:
            continue
        for t_raw, t_norm, lt, min_matches, max_edits in valid_targets:
            if lt < min_len_for_cov:
                continue
            if ambig not in t_norm and t_norm in q:
                matches.append((q_raw, t_raw))
                continue
            matched = False
            for q_start in range(lq - lt + 1):
                if _ungapped_matches(t_norm, q, q_start, ambig) >= min_matches:
                    matched = True
                    break
            if not matched and max_edits > 0:
                matched = _semi_global_within_edits(t_norm, q, max_edits, ambig)
            if matched:
                matches.append((q_raw, t_raw))
    return matches


def find_homologous_hits(
    query_seqs: Mapping[str, str],
    target_seqs: Mapping[str, str],
    workdir: Path,
    *,
    min_seq_id: float,
    dbtype: int,
    min_len_mmseqs: int,
    mmseqs: str = "mmseqs",
    threads: int = 8,
) -> dict[str, set[str]]:
    """Search ``query_seqs`` against ``target_seqs`` using MMseqs2 plus short-sequence fallbacks.

    Runs ``mmseqs easy-search --min-seq-id <id> -c 0.5 --cov-mode 2 -s 7.5 --max-seqs 10000`` on
    sequences with ``len >= min_len_mmseqs``, and additionally runs direct Python exact-substring,
    ungapped-sliding, and semi-global alignment matching for short queries (``< min_len_mmseqs``
    for proteins, ``<= 30`` nt for nucleic acids) against all targets as well as short targets
    against compatible longer queries.

    Returns:
        Mapping from each query ID with at least one hit to its set of matching target IDs.
    """
    if not query_seqs or not target_seqs:
        return {}
    if not (0.0 < min_seq_id <= 1.0):
        raise ValueError(f"min_seq_id must be in (0, 1]; got {min_seq_id}")
    if dbtype not in (1, 2):
        raise ValueError(f"dbtype must be 1 (protein) or 2 (nucleotide); got {dbtype}")
    if min_len_mmseqs < 1:
        raise ValueError(f"min_len_mmseqs must be >= 1; got {min_len_mmseqs}")

    _reset_dir(workdir)
    q_grouped = _group_by_sequence(query_seqs, dbtype)
    t_grouped = _group_by_sequence(target_seqs, dbtype)

    short_q_cutoff = (
        max(min_len_mmseqs - 1, _MAX_NA_PYTHON_FALLBACK_LEN) if dbtype == 2 else min_len_mmseqs - 1
    )

    all_t_seqs = sorted(t_grouped)
    long_q_seqs = sorted(seq for seq in q_grouped if len(seq) >= min_len_mmseqs)
    short_q_seqs = sorted(seq for seq in q_grouped if 0 < len(seq) <= short_q_cutoff)
    long_t_seqs = sorted(seq for seq in all_t_seqs if len(seq) >= min_len_mmseqs)
    short_t_seqs = sorted(seq for seq in all_t_seqs if 0 < len(seq) < min_len_mmseqs)

    hits: dict[str, set[str]] = {}

    def record_pair(q_seq: str, t_seq: str) -> None:
        t_ids = t_grouped[t_seq]
        for q_id in q_grouped[q_seq]:
            hits.setdefault(q_id, set()).update(t_ids)

    if long_q_seqs and long_t_seqs:
        q_int_to_seq = {f"q{i}": seq for i, seq in enumerate(long_q_seqs)}
        t_int_to_seq = {f"t{i}": seq for i, seq in enumerate(long_t_seqs)}
        q_fa = workdir / "query.fasta"
        t_fa = workdir / "target.fasta"
        out_tsv = workdir / "hits.tsv"
        tmp_dir = workdir / "tmp"
        _write_fasta(q_fa, list(q_int_to_seq.items()))
        _write_fasta(t_fa, list(t_int_to_seq.items()))

        search_args = [
            "easy-search",
            str(q_fa),
            str(t_fa),
            str(out_tsv),
            str(tmp_dir),
            "--min-seq-id",
            f"{min_seq_id}",
            "-c",
            f"{_QUERY_COV_THRESHOLD}",
            "--cov-mode",
            "2",
            "-s",
            "7.5",
            "--max-seqs",
            "10000",
            "--dbtype",
            str(dbtype),
            "--threads",
            str(threads),
            "--format-output",
            "query,target,fident,qcov",
        ]
        if dbtype == 2:
            search_args.extend(["--search-type", "3"])
        run_mmseqs_cmd(mmseqs, search_args)

        if out_tsv.is_file():
            with out_tsv.open("r", encoding="utf-8") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) < 2:
                        continue
                    q_seq = q_int_to_seq.get(parts[0])
                    t_seq = t_int_to_seq.get(parts[1])
                    if q_seq is None or t_seq is None:
                        continue
                    if len(parts) >= 3 and float(parts[2]) < min_seq_id - 1e-9:
                        continue
                    if len(parts) >= 4 and float(parts[3]) < _QUERY_COV_THRESHOLD - 1e-9:
                        continue
                    record_pair(q_seq, t_seq)

    if short_q_seqs:
        for q_seq, t_seq in _search_short_queries_python(
            short_q_seqs, all_t_seqs, min_seq_id=min_seq_id, dbtype=dbtype
        ):
            record_pair(q_seq, t_seq)

    if long_q_seqs and short_t_seqs:
        for q_seq, t_seq in _search_short_targets_python(
            long_q_seqs, short_t_seqs, min_seq_id=min_seq_id, dbtype=dbtype
        ):
            record_pair(q_seq, t_seq)

    return hits
