"""Stage 4 clustering, strict anti-leakage screening, eval splits, and AF3 weights."""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import random
import tempfile
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
from tools.fold_data.ccd_index import load_ccd_index, tanimoto_from_bytes
from tools.fold_data.clustering import cluster_sequences, find_homologous_hits
from tools.fold_data.sabdab import extract_cdrh3_from_vh
from tools.fold_data.schemas import (
    AF3_CRYSTALLIZATION_AIDS,
    ASSEMBLY_META_SCHEMA,
    ASSIGNMENT_SCHEMA,
    CCDEntry,
)
from tools.fold_data.weights import compute_af3_sampling_weights

from oplm.fold.data.vocab import MolType

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_MIN_CONTACTS = 5
_MIN_LEN_PROTEIN_SEARCH = 15
_MIN_LEN_NA_SEARCH = 20
_MIN_LEN_CLUSTER = 10
_MONOMER_MIN_LEN = 50
_MONOMER_MAX_LEN = 1024
_MONOMER_MIN_BB_FRAC = 0.70
_VALID_MAX_TOKENS = 1024
_TEST_MAX_TOKENS = 2048
_SMALL_COHORT_THRESHOLD = 300
_SMALL_COHORT_VALID_FRAC = 0.4
_NA_MIN_LEN = 6
_LIGAND_MIN_HEAVY = 6
_LIGAND_MAX_HEAVY = 100
_PROT_PROT_MIN_CHAINS = 2
_PROT_PROT_MAX_CHAINS = 8
_TANIMOTO_CUTOFF = 0.85
_CDRH3_ID_CUTOFF = 0.85
_VH_ID_CUTOFF = 0.85
_PROT_ID_CUTOFF = 0.40
_ANTIGEN_ID_CUTOFF = 0.70
_NA_ID_CUTOFF = 0.80

_PROT_LIGAND_SCREEN_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("eval_id", pa.string(), nullable=False),
        pa.field("chain_id", pa.string(), nullable=False),
        pa.field("protein_seq", pa.string(), nullable=False),
        pa.field("ligand_ccd", pa.string(), nullable=False),
        pa.field("fp_bytes", pa.binary(), nullable=False),
    ]
)


@dataclass(frozen=True, slots=True)
class _EvalCandidate:
    meta: dict[str, Any]
    cohort_base: str
    dedup_key: tuple[str, ...]
    eval_tokens: int
    sort_key: tuple[float, float, str]
    scored_ligand_chains: tuple[str, ...] = ()
    ab_ag_keep_chains: tuple[str, ...] = ()
    ab_ag_protein_antigens: tuple[str, ...] = ()
    ab_ag_na_antigens: tuple[str, ...] = ()
    ab_ag_cdrh3: str = ""
    ab_ag_vh_fallback: str = ""
    strict_unseen_both_chains: bool = False
    unseen_antigen_40: bool = False
    ppi_unseen_chains: tuple[str, ...] = ()
    ppi_pairs: tuple[tuple[str, str], ...] = ()
    pl_pairs: tuple[tuple[str, str, str, str], ...] = ()


def _clean_seq(seq: str) -> str:
    return "".join(seq.upper().split())


def _is_na(mol_type: int) -> bool:
    return mol_type in (int(MolType.DNA), int(MolType.RNA))


def _chain_map(meta: Mapping[str, Any]) -> dict[str, tuple[int, str, str, bool, float, int]]:
    out: dict[str, tuple[int, str, str, bool, float, int]] = {}
    for cid, mt, seq, ek, modres, bb, lr in zip(
        meta["chain_ids"],
        meta["chain_mol_types"],
        meta["chain_sequences"],
        meta["chain_entity_keys"],
        meta["chain_has_modres"],
        meta["chain_backbone_resolved_frac"],
        meta["chain_long_range_contacts"],
        strict=True,
    ):
        out[str(cid)] = (int(mt), _clean_seq(str(seq)), str(ek), bool(modres), float(bb), int(lr))
    return out


def _ligand_map(meta: Mapping[str, Any]) -> dict[str, tuple[str, int, bool]]:
    out: dict[str, tuple[str, int, bool]] = {}
    for cid, ccd, heavy, is_sacc in zip(
        meta["ligand_chain_ids"],
        meta["ligand_ccds"],
        meta["ligand_heavy_atoms"],
        meta["ligand_is_saccharide"],
        strict=True,
    ):
        out[str(cid)] = (str(ccd).upper(), int(heavy), bool(is_sacc))
    return out


def _is_qualifying_drug_ligand(ccd: str, heavy_atoms: int, is_saccharide: bool) -> bool:
    return (
        _LIGAND_MIN_HEAVY <= heavy_atoms <= _LIGAND_MAX_HEAVY
        and not is_saccharide
        and ccd.upper() not in AF3_CRYSTALLIZATION_AIDS
    )


def _contact_map(meta: Mapping[str, Any]) -> dict[tuple[str, str], int]:
    contacts: dict[tuple[str, str], int] = {}
    for a, b, n in zip(
        meta["contacting_pairs_a"],
        meta["contacting_pairs_b"],
        meta["contacting_pairs_n"],
        strict=True,
    ):
        sa, sb = str(a), str(b)
        key = (sa, sb) if sa < sb else (sb, sa)
        cnt = int(n)
        if cnt > contacts.get(key, 0):
            contacts[key] = cnt
    return contacts


def _pair_contacts(contacts: Mapping[tuple[str, str], int], a: str, b: str) -> int:
    if a == b:
        return 0
    key = (a, b) if a < b else (b, a)
    return contacts.get(key, 0)


def _resolution_sort_key(meta: Mapping[str, Any]) -> tuple[float, float, str]:
    res = meta["resolution"]
    res_val = float("inf") if res is None else float(res)
    res_fracs = meta["chain_resolved_frac"]
    mean_frac = (sum(float(x) for x in res_fracs) / len(res_fracs)) if res_fracs else 0.0
    return (res_val, -mean_frac, str(meta["id"]))


def _matched_length_identity(seq_a: str, seq_b: str) -> float:
    if not seq_a or len(seq_a) != len(seq_b):
        return 0.0
    matches = sum(1 for a, b in zip(seq_a, seq_b, strict=True) if a == b and a != "X")
    return matches / len(seq_a)


def _uf_find(parent: dict[str, str], x: str) -> str:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _cluster_cdrh3_85(seqs: Sequence[str]) -> dict[str, str]:
    """Deterministically cluster CDR-H3 strings by >= 85% matched-length identity."""
    by_len: dict[int, list[str]] = defaultdict(list)
    for raw in sorted(set(_clean_seq(s) for s in seqs if s)):
        by_len[len(raw)].append(raw)

    result: dict[str, str] = {}
    for group in by_len.values():
        parent = {s: s for s in group}
        for i in range(len(group)):
            sa = group[i]
            for j in range(i + 1, len(group)):
                sb = group[j]
                if _matched_length_identity(sa, sb) >= _CDRH3_ID_CUTOFF - 1e-9:
                    ra, rb = _uf_find(parent, sa), _uf_find(parent, sb)
                    if ra != rb:
                        if ra < rb:
                            parent[rb] = ra
                        else:
                            parent[ra] = rb
        for s in group:
            result[s] = _uf_find(parent, s)
    return result


def _ligands_similar(
    ccd_a: str,
    ccd_b: str,
    ccd_index: Mapping[str, CCDEntry] | None,
    *,
    fp_a: bytes | None = None,
    fp_b: bytes | None = None,
    threshold: float = _TANIMOTO_CUTOFF,
) -> bool:
    ua = ccd_a.upper()
    ub = ccd_b.upper()
    if ua == ub:
        return True
    if fp_a is None and ccd_index is not None and ua in ccd_index:
        fp_a = ccd_index[ua].fp_bytes
    if fp_b is None and ccd_index is not None and ub in ccd_index:
        fp_b = ccd_index[ub].fp_bytes
    if fp_a and fp_b and len(fp_a) == len(fp_b):
        return tanimoto_from_bytes(fp_a, fp_b) >= threshold - 1e-9
    return False


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_table_atomic(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        pq.write_table(table, tmp_path, compression="zstd")
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_fasta_atomic(path: Path, records: Sequence[tuple[str, str]]) -> None:
    lines = [f">{header}\n{seq}\n" for header, seq in records]
    _write_text_atomic(path, "".join(lines))


def _read_fasta(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    records: dict[str, str] = {}
    header: str | None = None
    chunks: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records[header] = "".join(chunks)
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.upper())
    if header is not None:
        records[header] = "".join(chunks)
    return records


def _dedup_reps(candidates: Sequence[_EvalCandidate]) -> list[_EvalCandidate]:
    best_by_key: dict[tuple[str, ...], _EvalCandidate] = {}
    for cand in candidates:
        prev = best_by_key.get(cand.dedup_key)
        if prev is None or cand.sort_key < prev.sort_key:
            best_by_key[cand.dedup_key] = cand
    return sorted(best_by_key.values(), key=lambda c: c.meta["id"])


def _cohort_rng(seed: int, cohort_base: str) -> random.Random:
    digest = hashlib.blake2b(f"{seed}:{cohort_base}".encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _split_valid_test(
    reps: Sequence[_EvalCandidate],
    *,
    cohort_base: str,
    valid_cap: int,
    seed: int,
) -> tuple[list[_EvalCandidate], list[_EvalCandidate]]:
    if not reps:
        return [], []
    rng = _cohort_rng(seed, cohort_base)
    eligible_valid = [r for r in reps if r.eval_tokens <= _VALID_MAX_TOKENS]
    rng.shuffle(eligible_valid)

    n = len(reps)
    if n > _SMALL_COHORT_THRESHOLD:
        n_valid = min(valid_cap, len(eligible_valid))
    elif len(eligible_valid) >= 2:
        n_valid = min(int(math.floor(_SMALL_COHORT_VALID_FRAC * len(eligible_valid))), n - 1)
    else:
        n_valid = 0

    valid_ids = {r.meta["id"] for r in eligible_valid[:n_valid]}
    valid_list = sorted((r for r in reps if r.meta["id"] in valid_ids), key=lambda r: r.meta["id"])
    test_list = sorted(
        (r for r in reps if r.meta["id"] not in valid_ids), key=lambda r: r.meta["id"]
    )
    return valid_list, test_list


def _kept_tokens(
    meta: Mapping[str, Any],
    keep_chains: Sequence[str],
    chains: Mapping[str, tuple[int, str, str, bool, float, int]],
    ligands: Mapping[str, tuple[str, int, bool]],
) -> int:
    total = 0
    for cid in keep_chains:
        if cid in ligands:
            total += ligands[cid][1]
        elif cid in chains:
            total += len(chains[cid][1])
    return total if total > 0 else int(meta["num_tokens"])


def _load_metas(meta_paths: Sequence[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in meta_paths:
        table = pq.read_table(path)
        for row in table.to_pylist():
            aid = str(row["id"])
            if aid in seen_ids:
                raise ValueError(f"Duplicate assembly id in metadata shards: {aid}")
            seen_ids.add(aid)
            rows.append(row)
    return rows


def _candidate_cdrh3s(
    meta: Mapping[str, Any],
    chains: Mapping[str, tuple[int, str, str, bool, float, int]],
) -> list[str]:
    cdrh3s = [_clean_seq(str(s)) for s in meta["cdrh3_seqs"] if str(s).strip()]
    if cdrh3s:
        return cdrh3s
    extracted: list[str] = []
    for mt, seq, _, _, _, _ in chains.values():
        if mt == int(MolType.PROTEIN) and seq:
            hit = extract_cdrh3_from_vh(seq)
            if hit:
                extracted.append(hit)
    return extracted


def _invert_hits(hits: Mapping[str, set[str]]) -> dict[str, set[str]]:
    inverted: dict[str, set[str]] = defaultdict(set)
    for query_id, target_ids in hits.items():
        for target_id in target_ids:
            inverted[target_id].add(query_id)
    return inverted


def _read_extra_monomer_eval_seqs(extra_path: Path, idx: int) -> dict[str, str]:
    if not extra_path.is_dir():
        raise FileNotFoundError(f"Extra monomer eval directory not found: {extra_path}")
    shards = sorted(extra_path.glob("*.parquet"))
    if not shards:
        raise ValueError(f"Extra monomer eval directory contains no *.parquet shards: {extra_path}")
    records: dict[str, str] = {}
    for shard in shards:
        pf = pq.ParquetFile(shard)
        missing = [col for col in ("id", "protein_sequences") if col not in pf.schema_arrow.names]
        if missing:
            raise ValueError(f"{shard}: missing required monomer eval columns: {missing}")
        table = pf.read(columns=["id", "protein_sequences"])
        ids = table.column("id").to_pylist()
        seqs_col = table.column("protein_sequences").to_pylist()
        for row_id, seqs in zip(ids, seqs_col, strict=True):
            for c_idx, raw_seq in enumerate(seqs or ()):
                seq = _clean_seq(str(raw_seq or ""))
                if seq:
                    records[f"extra{idx}:{row_id}:{c_idx}"] = seq
    return records


def screen_against_eval_db(
    meta_paths: Sequence[Path],
    eval_screen_db_dir: Path,
    workdir: Path,
    *,
    extra_monomer_eval_dirs: Sequence[Path] = (),
    ccd_index_path: Path | None = None,
    mmseqs: str = "mmseqs",
    threads: int = 8,
) -> set[str]:
    """Return assembly IDs from ``meta_paths`` that leak against cohort-scoped ``eval_screen_db``.

    Applies cohort-specific screening so unrelated antibody frameworks on unseen antigens are not
    falsely excluded, and protein–ligand entries are excluded only when both protein identity
    ``>= 40%`` and ligand fingerprint Tanimoto ``>= 0.85`` (or identical CCD code) hold. Also
    screens proteins at ``>= 40%`` against ``eval_screen_db_dir / "casp15_16_40.fasta"`` (when
    present) and any ``STRUCTURE_SCHEMA`` v2 shards in ``extra_monomer_eval_dirs``.
    """
    if not meta_paths:
        return set()
    metas = _load_metas(meta_paths)
    if not metas:
        return set()

    workdir.mkdir(parents=True, exist_ok=True)
    ccd_index = load_ccd_index(ccd_index_path) if ccd_index_path is not None else None

    cand_prot_seqs: dict[str, str] = {}
    cand_na_seqs: dict[str, str] = {}
    key_to_aid: dict[str, str] = {}
    key_to_cid: dict[str, str] = {}
    contacts_by_aid: dict[str, dict[tuple[str, str], int]] = {}
    ligands_by_aid: dict[str, dict[str, tuple[str, int, bool]]] = {}
    cdrh3_by_aid: dict[str, list[str]] = {}

    for meta in metas:
        aid = str(meta["id"])
        chains = _chain_map(meta)
        contacts_by_aid[aid] = _contact_map(meta)
        ligands_by_aid[aid] = _ligand_map(meta)
        for cid, (mt, seq, _, _, _, _) in chains.items():
            if not seq:
                continue
            key = f"{aid}\x1f{cid}"
            key_to_aid[key] = aid
            key_to_cid[key] = cid
            if mt == int(MolType.PROTEIN):
                cand_prot_seqs[key] = seq
            elif _is_na(mt):
                cand_na_seqs[key] = seq
        cdrh3_by_aid[aid] = _candidate_cdrh3s(meta, chains)

    excluded: set[str] = set()

    def _active_prot_seqs() -> dict[str, str]:
        return {k: v for k, v in cand_prot_seqs.items() if key_to_aid[k] not in excluded}

    # 1. Monomer >= 40% (eval target as query so predicate matches forward screening)
    mono_targets = _read_fasta(eval_screen_db_dir / "monomer_40.fasta")
    casp_targets = _read_fasta(eval_screen_db_dir / "casp15_16_40.fasta")
    for header, seq in casp_targets.items():
        clean = _clean_seq(seq)
        if clean:
            mono_targets[f"casp:{header}"] = clean
    for idx, extra_dir in enumerate(extra_monomer_eval_dirs):
        mono_targets.update(_read_extra_monomer_eval_seqs(extra_dir, idx))
    if mono_targets and cand_prot_seqs:
        hits = _invert_hits(
            find_homologous_hits(
                mono_targets,
                cand_prot_seqs,
                workdir / "monomer_40",
                min_seq_id=_PROT_ID_CUTOFF,
                dbtype=1,
                min_len_mmseqs=_MIN_LEN_PROTEIN_SEARCH,
                mmseqs=mmseqs,
                threads=threads,
            )
        )
        for cand_key in hits:
            excluded.add(key_to_aid[cand_key])

    # 2. NA >= 80%
    na_targets = _read_fasta(eval_screen_db_dir / "na_80.fasta")
    if na_targets and cand_na_seqs:
        hits = _invert_hits(
            find_homologous_hits(
                na_targets,
                cand_na_seqs,
                workdir / "na_80",
                min_seq_id=_NA_ID_CUTOFF,
                dbtype=2,
                min_len_mmseqs=_MIN_LEN_NA_SEARCH,
                mmseqs=mmseqs,
                threads=threads,
            )
        )
        for cand_key in hits:
            excluded.add(key_to_aid[cand_key])

    # 3. Ab-Ag antigen >= 70%
    ag_targets = _read_fasta(eval_screen_db_dir / "abag_antigens_70.fasta")
    if ag_targets:
        active_prot = _active_prot_seqs()
        if active_prot:
            hits = _invert_hits(
                find_homologous_hits(
                    ag_targets,
                    active_prot,
                    workdir / "abag_ag_70",
                    min_seq_id=_ANTIGEN_ID_CUTOFF,
                    dbtype=1,
                    min_len_mmseqs=_MIN_LEN_PROTEIN_SEARCH,
                    mmseqs=mmseqs,
                    threads=threads,
                )
            )
            for cand_key in hits:
                excluded.add(key_to_aid[cand_key])

    # 4. Ab-Ag CDR-H3 / VH fallback >= 85%
    cdrh3_path = eval_screen_db_dir / "abag_cdrh3_85.tsv"
    if cdrh3_path.is_file():
        cdrh3_by_len: dict[int, list[str]] = defaultdict(list)
        vh_targets: dict[str, str] = {}
        with cdrh3_path.open("r", encoding="utf-8") as fh:
            for idx, raw in enumerate(fh):
                line = raw.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 3 or parts[0] == "eval_id":
                    continue
                kind = parts[1].lower()
                seq = _clean_seq(parts[2])
                if not seq:
                    continue
                if kind == "cdrh3":
                    cdrh3_by_len[len(seq)].append(seq)
                elif kind == "vh":
                    vh_targets[f"{parts[0]}:vh:{idx}"] = seq

        if cdrh3_by_len:
            for aid, seqs in cdrh3_by_aid.items():
                if aid in excluded:
                    continue
                for seq in seqs:
                    for tgt in cdrh3_by_len.get(len(seq), ()):
                        if _matched_length_identity(seq, tgt) >= _CDRH3_ID_CUTOFF - 1e-9:
                            excluded.add(aid)
                            break
                    if aid in excluded:
                        break

        if vh_targets:
            active_prot = _active_prot_seqs()
            if active_prot:
                hits = _invert_hits(
                    find_homologous_hits(
                        vh_targets,
                        active_prot,
                        workdir / "abag_vh_85",
                        min_seq_id=_VH_ID_CUTOFF,
                        dbtype=1,
                        min_len_mmseqs=_MIN_LEN_PROTEIN_SEARCH,
                        mmseqs=mmseqs,
                        threads=threads,
                    )
                )
                for cand_key in hits:
                    excluded.add(key_to_aid[cand_key])

    # 5. Prot-Prot unseen chains & interfaces (>= 40%)
    ppi_path = eval_screen_db_dir / "prot_prot_interfaces.json"
    if ppi_path.is_file() and cand_prot_seqs:
        ppi_db = json.loads(ppi_path.read_text(encoding="utf-8"))
        ppi_chains: dict[str, str] = ppi_db.get("chains", {})
        unseen_chain_ids = set(ppi_db.get("unseen_chain_ids", []))
        eval_ifaces: set[tuple[str, str]] = {
            (pair[0], pair[1]) if pair[0] < pair[1] else (pair[1], pair[0])
            for pair in ppi_db.get("interfaces", [])
            if len(pair) == 2
        }
        if ppi_chains:
            unseen_ppi_chains = {k: v for k, v in ppi_chains.items() if k in unseen_chain_ids}
            if unseen_ppi_chains:
                active_prot = _active_prot_seqs()
                if active_prot:
                    hits = _invert_hits(
                        find_homologous_hits(
                            unseen_ppi_chains,
                            active_prot,
                            workdir / "prot_prot_unseen_40",
                            min_seq_id=_PROT_ID_CUTOFF,
                            dbtype=1,
                            min_len_mmseqs=_MIN_LEN_PROTEIN_SEARCH,
                            mmseqs=mmseqs,
                            threads=threads,
                        )
                    )
                    for cand_key in hits:
                        excluded.add(key_to_aid[cand_key])

            seen_eval_ifaces = {
                (ta, tb)
                for ta, tb in eval_ifaces
                if ta not in unseen_chain_ids and tb not in unseen_chain_ids
            }
            seen_iface_ids = {t for pair in seen_eval_ifaces for t in pair}
            seen_ppi_chains = {k: v for k, v in ppi_chains.items() if k in seen_iface_ids}
            if seen_ppi_chains:
                prot_keys_by_aid: dict[str, list[tuple[str, str]]] = defaultdict(list)
                for cand_key in cand_prot_seqs:
                    aid = key_to_aid[cand_key]
                    if aid not in excluded:
                        prot_keys_by_aid[aid].append((cand_key, key_to_cid[cand_key]))
                iface_cand_prot: dict[str, str] = {}
                for aid, key_cids in prot_keys_by_aid.items():
                    if len(key_cids) < 2:
                        continue
                    contacts = contacts_by_aid[aid]
                    for cand_key, cid in key_cids:
                        if any(
                            other_cid != cid
                            and _pair_contacts(contacts, cid, other_cid) >= _MIN_CONTACTS
                            for _, other_cid in key_cids
                        ):
                            iface_cand_prot[cand_key] = cand_prot_seqs[cand_key]

                if iface_cand_prot:
                    hits = _invert_hits(
                        find_homologous_hits(
                            seen_ppi_chains,
                            iface_cand_prot,
                            workdir / "prot_prot_iface_40",
                            min_seq_id=_PROT_ID_CUTOFF,
                            dbtype=1,
                            min_len_mmseqs=_MIN_LEN_PROTEIN_SEARCH,
                            mmseqs=mmseqs,
                            threads=threads,
                        )
                    )
                    chain_hits_by_aid: dict[str, dict[str, set[str]]] = defaultdict(dict)
                    for cand_key, t_set in hits.items():
                        chain_hits_by_aid[key_to_aid[cand_key]][key_to_cid[cand_key]] = t_set

                    for aid, cid_hits in chain_hits_by_aid.items():
                        if aid in excluded:
                            continue
                        contacts = contacts_by_aid[aid]
                        matched_cids = sorted(cid_hits)
                        found = False
                        for i in range(len(matched_cids)):
                            ca = matched_cids[i]
                            for j in range(i + 1, len(matched_cids)):
                                cb = matched_cids[j]
                                if _pair_contacts(contacts, ca, cb) < _MIN_CONTACTS:
                                    continue
                                for ta in cid_hits[ca]:
                                    for tb in cid_hits[cb]:
                                        key = (ta, tb) if ta < tb else (tb, ta)
                                        if key in seen_eval_ifaces:
                                            excluded.add(aid)
                                            found = True
                                            break
                                    if found:
                                        break
                                if found:
                                    break
                            if found:
                                break

    # 6. Prot-Ligand: protein >= 40% AND ligand Tanimoto >= 0.85 (or same CCD)
    pl_path = eval_screen_db_dir / "prot_ligand_pairs.parquet"
    if pl_path.is_file() and cand_prot_seqs:
        contacting_lig_ccds_by_key: dict[str, list[str]] = {}
        for cand_key in cand_prot_seqs:
            aid = key_to_aid[cand_key]
            if aid in excluded:
                continue
            ligs = ligands_by_aid[aid]
            if not ligs:
                continue
            cid = key_to_cid[cand_key]
            contacts = contacts_by_aid[aid]
            contacting_lig_ccds = [
                ccd
                for lig_cid, (ccd, _, is_sacc) in ligs.items()
                if not is_sacc
                and ccd not in AF3_CRYSTALLIZATION_AIDS
                and _pair_contacts(contacts, cid, lig_cid) >= _MIN_CONTACTS
            ]
            if contacting_lig_ccds:
                contacting_lig_ccds_by_key[cand_key] = contacting_lig_ccds

        if contacting_lig_ccds_by_key:
            pl_rows = pq.read_table(pl_path).to_pylist()
            if pl_rows:
                pl_targets: dict[str, str] = {}
                pl_ligands_by_tid: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
                seq_to_tid: dict[str, str] = {}
                for row in pl_rows:
                    seq = _clean_seq(str(row["protein_seq"]))
                    if not seq:
                        continue
                    tid = seq_to_tid.get(seq)
                    if tid is None:
                        tid = f"pl{len(seq_to_tid)}"
                        seq_to_tid[seq] = tid
                        pl_targets[tid] = seq
                    pl_ligands_by_tid[tid].append(
                        (str(row["ligand_ccd"]).upper(), bytes(row["fp_bytes"]))
                    )

                if pl_targets:
                    hits = _invert_hits(
                        find_homologous_hits(
                            pl_targets,
                            {k: cand_prot_seqs[k] for k in contacting_lig_ccds_by_key},
                            workdir / "prot_ligand_40",
                            min_seq_id=_PROT_ID_CUTOFF,
                            dbtype=1,
                            min_len_mmseqs=_MIN_LEN_PROTEIN_SEARCH,
                            mmseqs=mmseqs,
                            threads=threads,
                        )
                    )
                    for cand_key, t_set in hits.items():
                        aid = key_to_aid[cand_key]
                        if aid in excluded:
                            continue
                        contacting_lig_ccds = contacting_lig_ccds_by_key[cand_key]
                        leaked = False
                        for tid in t_set:
                            for eval_ccd, eval_fp in pl_ligands_by_tid[tid]:
                                for cand_ccd in contacting_lig_ccds:
                                    if _ligands_similar(
                                        cand_ccd,
                                        eval_ccd,
                                        ccd_index,
                                        fp_b=eval_fp if eval_fp else None,
                                    ):
                                        excluded.add(aid)
                                        leaked = True
                                        break
                                if leaked:
                                    break
                            if leaked:
                                break

    return excluded


def run_cluster_and_split(
    parsed_dir: Path,
    ccd_index_path: Path,
    split_dir: Path,
    *,
    cutoff_date: str = "2021-09-30",
    eval_end_date: str | None = None,
    eval_max_resolution_xray: float = 3.5,
    eval_max_resolution_em: float = 4.0,
    valid_cap: int = 200,
    seed: int = 42,
    mmseqs: str = "mmseqs",
    threads: int = 8,
    force: bool = False,
) -> dict[str, Any]:
    """Run Stage 4 clustering, strict anti-leakage screening, eval splitting, and AF3 weighting.

    Reads ``sorted(parsed_dir.glob("meta-*.parquet"))`` and ``ccd_index_path``, writes
    ``assignments.parquet``, cohort-scoped ``eval_screen_db/``, ``split_summary.json``, and
    ``_SUCCESS`` into ``split_dir``. Raises ``RuntimeError`` if the defensive reverse screen of
    ``train`` against ``eval_screen_db/`` detects any leakage.
    """
    if valid_cap < 0:
        raise ValueError(f"valid_cap must be >= 0; got {valid_cap}")
    if not math.isfinite(eval_max_resolution_xray) or eval_max_resolution_xray <= 0.0:
        raise ValueError(
            f"eval_max_resolution_xray must be finite and > 0; got {eval_max_resolution_xray}"
        )
    if not math.isfinite(eval_max_resolution_em) or eval_max_resolution_em <= 0.0:
        raise ValueError(
            f"eval_max_resolution_em must be finite and > 0; got {eval_max_resolution_em}"
        )

    split_dir.mkdir(parents=True, exist_ok=True)
    summary_path = split_dir / "split_summary.json"
    success_path = split_dir / "_SUCCESS"
    if success_path.exists() and not force:
        if summary_path.is_file():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            return {**existing, "resumed_skip": True}
        return {"resumed_skip": True}

    if force:
        success_path.unlink(missing_ok=True)

    meta_paths = sorted(parsed_dir.glob("meta-*.parquet"))
    if not meta_paths:
        raise FileNotFoundError(f"No meta-*.parquet shards found under {parsed_dir}")

    ccd_index = load_ccd_index(ccd_index_path)
    all_metas = _load_metas(meta_paths)

    train_metas: list[dict[str, Any]] = []
    eval_metas: list[dict[str, Any]] = []
    skipped_no_date = 0
    skipped_after_eval_end = 0
    skipped_eval_resolution = 0
    for meta in all_metas:
        rdate = meta["release_date"]
        if not rdate:
            skipped_no_date += 1
            continue
        rdate_str = str(rdate)
        if rdate_str <= cutoff_date:
            train_metas.append(meta)
        elif eval_end_date is not None and rdate_str > eval_end_date:
            skipped_after_eval_end += 1
        else:
            res = meta["resolution"]
            method = str(meta["method"] or "").upper()
            max_res = (
                eval_max_resolution_em
                if "ELECTRON MICROSCOPY" in method
                else eval_max_resolution_xray
            )
            if res is None or not math.isfinite(float(res)) or float(res) > max_res:
                skipped_eval_resolution += 1
                continue
            eval_metas.append(meta)

    with tempfile.TemporaryDirectory(prefix=".tmp_split_", dir=split_dir) as tmp_root_str:
        tmp_root = Path(tmp_root_str)

        # Gather unique train and eval sequences.
        train_prot_seqs: dict[str, str] = {}
        train_na_seqs: dict[str, str] = {}
        train_prot_entities: dict[str, str] = {}
        train_na_entities: dict[str, str] = {}
        train_ligand_entities: set[str] = set()
        train_sabdab_cdrh3s: set[str] = set()
        train_sabdab_vh_seqs: dict[str, str] = {}
        train_sabdab_vh_seqs_no_h3: dict[str, str] = {}
        train_prot_to_ligands: dict[str, set[str]] = defaultdict(set)

        for meta in train_metas:
            chains = _chain_map(meta)
            ligs = _ligand_map(meta)
            contacts = _contact_map(meta)
            for cid, (mt, seq, ek, _, _, _) in chains.items():
                if mt == int(MolType.PROTEIN):
                    if seq:
                        train_prot_seqs[seq] = seq
                    train_prot_entities[ek] = seq
                    for lig_cid, (ccd, _, is_sacc) in ligs.items():
                        if (
                            not is_sacc
                            and ccd not in AF3_CRYSTALLIZATION_AIDS
                            and _pair_contacts(contacts, cid, lig_cid) >= _MIN_CONTACTS
                        ):
                            train_prot_to_ligands[seq].add(ccd)
                elif _is_na(mt):
                    if seq:
                        train_na_seqs[seq] = seq
                    train_na_entities[ek] = seq
                elif mt == int(MolType.LIGAND):
                    train_ligand_entities.add(ek)
            if meta["is_sabdab_entry"]:
                for h_asym, cdrh3 in zip(meta["sabdab_h_asyms"], meta["cdrh3_seqs"], strict=True):
                    clean_h3 = _clean_seq(str(cdrh3))
                    if clean_h3:
                        train_sabdab_cdrh3s.add(clean_h3)
                    h_info = chains.get(str(h_asym))
                    if h_info is not None and h_info[1]:
                        train_sabdab_vh_seqs[h_info[1]] = h_info[1]
                        if not clean_h3:
                            train_sabdab_vh_seqs_no_h3[h_info[1]] = h_info[1]

        train_sabdab_cdrh3_by_len: dict[int, list[str]] = defaultdict(list)
        for h3 in sorted(train_sabdab_cdrh3s):
            train_sabdab_cdrh3_by_len[len(h3)].append(h3)

        eval_prot_seqs: dict[str, str] = {}
        eval_na_seqs: dict[str, str] = {}
        eval_cdrh3_seqs: list[str] = []
        eval_ag_prot_seqs: dict[str, str] = {}
        eval_vh_fallback_seqs: dict[str, str] = {}
        eval_vh_with_h3_seqs: dict[str, str] = {}

        for meta in eval_metas:
            chains = _chain_map(meta)
            for mt, seq, _, _, _, _ in chains.values():
                if mt == int(MolType.PROTEIN) and seq:
                    eval_prot_seqs[seq] = seq
                elif _is_na(mt) and seq:
                    eval_na_seqs[seq] = seq
            if meta["is_sabdab_entry"]:
                for h_asym, ag_csv, cdrh3 in zip(
                    meta["sabdab_h_asyms"],
                    meta["sabdab_ag_asyms_csv"],
                    meta["cdrh3_seqs"],
                    strict=True,
                ):
                    clean_h3 = _clean_seq(str(cdrh3))
                    h_info = chains.get(str(h_asym))
                    if clean_h3:
                        eval_cdrh3_seqs.append(clean_h3)
                        if h_info is not None and h_info[1]:
                            eval_vh_with_h3_seqs[h_info[1]] = h_info[1]
                    elif h_info is not None and h_info[1]:
                        eval_vh_fallback_seqs[h_info[1]] = h_info[1]
                    for ag_id in (p.strip() for p in str(ag_csv).split(",") if p.strip()):
                        ag_info = chains.get(ag_id)
                        if (
                            ag_info is not None
                            and ag_info[0] == int(MolType.PROTEIN)
                            and ag_info[1]
                        ):
                            eval_ag_prot_seqs[ag_info[1]] = ag_info[1]

        # Cluster train and eval separately so no transitive leakage crosses the cutoff.
        train_prot_clu40 = cluster_sequences(
            train_prot_seqs,
            tmp_root / "clu_train_prot",
            min_seq_id=_PROT_ID_CUTOFF,
            dbtype=1,
            min_len_mmseqs=_MIN_LEN_CLUSTER,
            mmseqs=mmseqs,
            threads=threads,
        )
        train_na_clu80 = cluster_sequences(
            train_na_seqs,
            tmp_root / "clu_train_na",
            min_seq_id=_NA_ID_CUTOFF,
            dbtype=2,
            min_len_mmseqs=_MIN_LEN_CLUSTER,
            mmseqs=mmseqs,
            threads=threads,
        )
        eval_prot_clu40 = cluster_sequences(
            eval_prot_seqs,
            tmp_root / "clu_eval_prot",
            min_seq_id=_PROT_ID_CUTOFF,
            dbtype=1,
            min_len_mmseqs=_MIN_LEN_CLUSTER,
            mmseqs=mmseqs,
            threads=threads,
        )
        eval_na_clu80 = cluster_sequences(
            eval_na_seqs,
            tmp_root / "clu_eval_na",
            min_seq_id=_NA_ID_CUTOFF,
            dbtype=2,
            min_len_mmseqs=_MIN_LEN_CLUSTER,
            mmseqs=mmseqs,
            threads=threads,
        )
        eval_cdrh3_clu85 = _cluster_cdrh3_85(eval_cdrh3_seqs)

        # Build train entity_clusters map for AF3 sampling weights.
        entity_clusters: dict[tuple[int, str], str] = {}
        for ek, seq in train_prot_entities.items():
            clu = train_prot_clu40.get(seq, ek)
            entity_clusters[(int(MolType.PROTEIN), ek)] = f"p:{clu}"
        for ek, seq in train_na_entities.items():
            clu = train_na_clu80.get(seq, ek)
            entity_clusters[(int(MolType.DNA), ek)] = f"n:{clu}"
            entity_clusters[(int(MolType.RNA), ek)] = f"n:{clu}"
        for ek in train_ligand_entities:
            entity_clusters[(int(MolType.LIGAND), ek)] = f"l:{ek}"

        train_weights = compute_af3_sampling_weights(train_metas, entity_clusters)

        # Build train interface cluster sets.
        train_prot_ifaces: set[tuple[str, str]] = set()
        train_prot_na_ifaces: set[tuple[str, str]] = set()
        for meta in train_metas:
            chains = _chain_map(meta)
            contacts = _contact_map(meta)
            for (a, b), cnt in contacts.items():
                if cnt < _MIN_CONTACTS or a not in chains or b not in chains:
                    continue
                mt_a, seq_a, _, _, _, _ = chains[a]
                mt_b, seq_b, _, _, _, _ = chains[b]
                if mt_a == int(MolType.PROTEIN) and mt_b == int(MolType.PROTEIN):
                    ca = train_prot_clu40.get(seq_a, seq_a)
                    cb = train_prot_clu40.get(seq_b, seq_b)
                    train_prot_ifaces.add((ca, cb) if ca <= cb else (cb, ca))
                elif mt_a == int(MolType.PROTEIN) and _is_na(mt_b):
                    train_prot_na_ifaces.add(
                        (train_prot_clu40.get(seq_a, seq_a), train_na_clu80.get(seq_b, seq_b))
                    )
                elif _is_na(mt_a) and mt_b == int(MolType.PROTEIN):
                    train_prot_na_ifaces.add(
                        (train_prot_clu40.get(seq_b, seq_b), train_na_clu80.get(seq_a, seq_a))
                    )

        # Screen eval sequences against train.
        prot_hits_40 = find_homologous_hits(
            eval_prot_seqs,
            train_prot_seqs,
            tmp_root / "search_prot_40",
            min_seq_id=_PROT_ID_CUTOFF,
            dbtype=1,
            min_len_mmseqs=_MIN_LEN_PROTEIN_SEARCH,
            mmseqs=mmseqs,
            threads=threads,
        )
        ag_hits_70 = find_homologous_hits(
            eval_ag_prot_seqs,
            train_prot_seqs,
            tmp_root / "search_ag_70",
            min_seq_id=_ANTIGEN_ID_CUTOFF,
            dbtype=1,
            min_len_mmseqs=_MIN_LEN_PROTEIN_SEARCH,
            mmseqs=mmseqs,
            threads=threads,
        )
        vh_hits_85 = find_homologous_hits(
            eval_vh_fallback_seqs,
            train_sabdab_vh_seqs,
            tmp_root / "search_vh_85",
            min_seq_id=_VH_ID_CUTOFF,
            dbtype=1,
            min_len_mmseqs=_MIN_LEN_PROTEIN_SEARCH,
            mmseqs=mmseqs,
            threads=threads,
        )
        vh_no_h3_hits_85 = find_homologous_hits(
            eval_vh_with_h3_seqs,
            train_sabdab_vh_seqs_no_h3,
            tmp_root / "search_vh_no_h3_85",
            min_seq_id=_VH_ID_CUTOFF,
            dbtype=1,
            min_len_mmseqs=_MIN_LEN_PROTEIN_SEARCH,
            mmseqs=mmseqs,
            threads=threads,
        )
        na_hits_80 = find_homologous_hits(
            eval_na_seqs,
            train_na_seqs,
            tmp_root / "search_na_80",
            min_seq_id=_NA_ID_CUTOFF,
            dbtype=2,
            min_len_mmseqs=_MIN_LEN_NA_SEARCH,
            mmseqs=mmseqs,
            threads=threads,
        )

        # Classify post-cutoff assemblies with strict priority:
        # monomer -> ab_ag -> na -> prot_ligand -> prot_prot.
        cohort_cands: dict[str, list[_EvalCandidate]] = {
            "monomer": [],
            "ab_ag": [],
            "na": [],
            "prot_ligand": [],
            "prot_prot": [],
        }
        assigned_eval_ids: set[str] = set()

        def _cdrh3_leaks_train(cdrh3: str) -> bool:
            for tgt in train_sabdab_cdrh3_by_len.get(len(cdrh3), ()):
                if _matched_length_identity(cdrh3, tgt) >= _CDRH3_ID_CUTOFF - 1e-9:
                    return True
            return False

        for meta in eval_metas:
            aid = str(meta["id"])
            chains = _chain_map(meta)
            ligs = _ligand_map(meta)
            contacts = _contact_map(meta)
            num_tokens = int(meta["num_tokens"])
            sort_key = _resolution_sort_key(meta)

            prot_cids = [cid for cid, info in chains.items() if info[0] == int(MolType.PROTEIN)]
            na_cids = [cid for cid, info in chains.items() if _is_na(info[0])]
            qual_drug_ligs = [
                (cid, ccd)
                for cid, (ccd, heavy, is_sacc) in ligs.items()
                if _is_qualifying_drug_ligand(ccd, heavy, is_sacc)
            ]

            # 1. monomer
            if len(chains) == 1 and len(prot_cids) == 1:
                cid = prot_cids[0]
                _, seq, _, has_modres, bb_frac, lr_contacts = chains[cid]
                if (
                    not has_modres
                    and "X" not in seq
                    and _MONOMER_MIN_LEN <= len(seq) <= _MONOMER_MAX_LEN
                    and bb_frac >= _MONOMER_MIN_BB_FRAC
                    and lr_contacts >= len(seq) / 5.0
                    and seq not in prot_hits_40
                ):
                    clu = eval_prot_clu40.get(seq, seq)
                    cohort_cands["monomer"].append(
                        _EvalCandidate(
                            meta=meta,
                            cohort_base="monomer",
                            dedup_key=(clu,),
                            eval_tokens=len(seq),
                            sort_key=sort_key,
                        )
                    )
                    assigned_eval_ids.add(aid)
                continue

            # 2. ab_ag (SAbDab entries never fall through into prot_prot)
            if meta["is_sabdab_entry"] and aid not in assigned_eval_ids:
                best_choice: tuple[tuple[int, str, str, str], _EvalCandidate] | None = None
                for h_raw, l_raw, ag_csv, cdrh3_raw in zip(
                    meta["sabdab_h_asyms"],
                    meta["sabdab_l_asyms"],
                    meta["sabdab_ag_asyms_csv"],
                    meta["cdrh3_seqs"],
                    strict=True,
                ):
                    h_cid = str(h_raw)
                    l_cid = str(l_raw) if l_raw else ""
                    if h_cid not in chains or (l_cid and l_cid not in chains):
                        continue
                    ag_list = [p.strip() for p in str(ag_csv).split(",") if p.strip() in chains]
                    if not ag_list:
                        continue
                    strong_ags: list[str] = []
                    kept_ags: list[str] = []
                    total_cnt = 0
                    for ag_cid in ag_list:
                        if ag_cid in (h_cid, l_cid):
                            continue
                        cnt = _pair_contacts(contacts, h_cid, ag_cid) + (
                            _pair_contacts(contacts, l_cid, ag_cid) if l_cid else 0
                        )
                        if cnt >= 1:
                            kept_ags.append(ag_cid)
                            total_cnt += cnt
                        if cnt >= _MIN_CONTACTS:
                            strong_ags.append(ag_cid)
                    if not strong_ags:
                        continue

                    # Screen all kept antigen chains and CDR-H3 (or full VH fallback).
                    prot_ags = [
                        ag_cid for ag_cid in kept_ags if chains[ag_cid][0] == int(MolType.PROTEIN)
                    ]
                    na_ags = [ag_cid for ag_cid in kept_ags if _is_na(chains[ag_cid][0])]
                    if not prot_ags:
                        continue
                    if any(chains[ag_cid][1] in ag_hits_70 for ag_cid in prot_ags):
                        continue
                    if any(chains[ag_cid][1] in na_hits_80 for ag_cid in na_ags):
                        continue

                    cdrh3 = _clean_seq(str(cdrh3_raw))
                    vh_seq = chains[h_cid][1]
                    vh_fallback = ""
                    if cdrh3:
                        if _cdrh3_leaks_train(cdrh3) or vh_seq in vh_no_h3_hits_85:
                            continue
                        ab_dedup = f"h3:{eval_cdrh3_clu85.get(cdrh3, cdrh3)}"
                    else:
                        if vh_seq in vh_hits_85:
                            continue
                        vh_fallback = vh_seq
                        ab_dedup = f"vh:{eval_prot_clu40.get(vh_seq, vh_seq)}"

                    core_kept = {h_cid, *kept_ags}
                    if l_cid:
                        core_kept.add(l_cid)
                    keep_set = set(core_kept)
                    queue = deque(core_kept)
                    while queue:
                        curr = queue.popleft()
                        for lig_cid in ligs:
                            if (
                                lig_cid not in keep_set
                                and _pair_contacts(contacts, curr, lig_cid) >= 1
                            ):
                                keep_set.add(lig_cid)
                                queue.append(lig_cid)
                    keep_sorted = tuple(sorted(keep_set))
                    kept_tok = _kept_tokens(meta, keep_sorted, chains, ligs)
                    if kept_tok > _TEST_MAX_TOKENS:
                        continue

                    ag_clu_key = ",".join(
                        sorted(
                            eval_prot_clu40.get(chains[ag][1], chains[ag][1])
                            if chains[ag][0] == int(MolType.PROTEIN)
                            else eval_na_clu80.get(chains[ag][1], chains[ag][1])
                            for ag in kept_ags
                            if chains[ag][1]
                        )
                    )
                    unseen_ag_40 = bool(prot_ags) and all(
                        chains[ag][1] not in prot_hits_40 for ag in prot_ags
                    )
                    cand = _EvalCandidate(
                        meta=meta,
                        cohort_base="ab_ag",
                        dedup_key=(ag_clu_key, ab_dedup),
                        eval_tokens=kept_tok,
                        sort_key=sort_key,
                        ab_ag_keep_chains=keep_sorted,
                        ab_ag_protein_antigens=tuple(sorted(prot_ags)),
                        ab_ag_na_antigens=tuple(sorted(na_ags)),
                        ab_ag_cdrh3=cdrh3,
                        ab_ag_vh_fallback=vh_fallback,
                        unseen_antigen_40=unseen_ag_40,
                    )
                    rank = (-total_cnt, h_cid, l_cid, ",".join(sorted(kept_ags)))
                    if best_choice is None or rank < best_choice[0]:
                        best_choice = (rank, cand)
                if best_choice is not None:
                    cohort_cands["ab_ag"].append(best_choice[1])
                    assigned_eval_ids.add(aid)
                continue

            # 3. na
            if na_cids and aid not in assigned_eval_ids:
                long_na = [cid for cid in na_cids if len(chains[cid][1]) >= _NA_MIN_LEN]
                if long_na and num_tokens <= _TEST_MAX_TOKENS:
                    if any(chains[cid][1] in na_hits_80 for cid in na_cids if chains[cid][1]):
                        continue
                    iface_hit_train = False
                    best_na_iface: tuple[tuple[int, str, str], tuple[str, ...]] | None = None
                    for pcid in prot_cids:
                        pseq = chains[pcid][1]
                        t_p_clus = {train_prot_clu40.get(t, t) for t in prot_hits_40.get(pseq, ())}
                        for ncid in na_cids:
                            cnt = _pair_contacts(contacts, pcid, ncid)
                            if cnt < _MIN_CONTACTS:
                                continue
                            nseq = chains[ncid][1]
                            t_n_clus = {train_na_clu80.get(t, t) for t in na_hits_80.get(nseq, ())}
                            if any(
                                (tp, tn) in train_prot_na_ifaces
                                for tp in t_p_clus
                                for tn in t_n_clus
                            ):
                                iface_hit_train = True
                                break
                            p_clu = eval_prot_clu40.get(pseq, pseq)
                            n_clu = eval_na_clu80.get(nseq, nseq)
                            rank = (-cnt, p_clu, n_clu)
                            if best_na_iface is None or rank < best_na_iface[0]:
                                best_na_iface = (rank, (p_clu, n_clu))
                        if iface_hit_train:
                            break
                    if not iface_hit_train:
                        if best_na_iface is not None:
                            dedup_key = best_na_iface[1]
                        else:
                            dedup_key = tuple(
                                sorted(
                                    eval_na_clu80.get(chains[c][1], chains[c][1]) for c in long_na
                                )
                            )
                        cohort_cands["na"].append(
                            _EvalCandidate(
                                meta=meta,
                                cohort_base="na",
                                dedup_key=dedup_key,
                                eval_tokens=num_tokens,
                                sort_key=sort_key,
                            )
                        )
                        assigned_eval_ids.add(aid)
                continue

            # 4. prot_ligand
            if prot_cids and qual_drug_ligs and aid not in assigned_eval_ids:
                if num_tokens > _TEST_MAX_TOKENS:
                    continue
                scored_ligs: list[str] = []
                pl_pairs: list[tuple[str, str, str, str]] = []
                best_pl: tuple[tuple[int, str, str], tuple[str, str]] | None = None
                any_leaked = False
                for lig_cid, lig_ccd in sorted(qual_drug_ligs):
                    pocket_prots = [
                        (pcid, _pair_contacts(contacts, pcid, lig_cid))
                        for pcid in prot_cids
                        if _pair_contacts(contacts, pcid, lig_cid) >= _MIN_CONTACTS
                    ]
                    if not pocket_prots:
                        continue
                    lig_leaked = False
                    for pcid, _cnt in pocket_prots:
                        pseq = chains[pcid][1]
                        for t_seq in prot_hits_40.get(pseq, ()):
                            for t_ccd in train_prot_to_ligands.get(t_seq, ()):
                                if _ligands_similar(lig_ccd, t_ccd, ccd_index):
                                    lig_leaked = True
                                    break
                            if lig_leaked:
                                break
                        if lig_leaked:
                            break
                    if lig_leaked:
                        any_leaked = True
                        break
                    scored_ligs.append(lig_cid)
                    for pcid, cnt in pocket_prots:
                        pseq = chains[pcid][1]
                        p_clu = eval_prot_clu40.get(pseq, pseq)
                        pl_pairs.append((aid, pcid, pseq, lig_ccd))
                        rank = (-cnt, p_clu, lig_ccd)
                        if best_pl is None or rank < best_pl[0]:
                            best_pl = (rank, (p_clu, lig_ccd))
                if not any_leaked and scored_ligs and best_pl is not None:
                    cohort_cands["prot_ligand"].append(
                        _EvalCandidate(
                            meta=meta,
                            cohort_base="prot_ligand",
                            dedup_key=best_pl[1],
                            eval_tokens=num_tokens,
                            sort_key=sort_key,
                            scored_ligand_chains=tuple(sorted(scored_ligs)),
                            pl_pairs=tuple(pl_pairs),
                        )
                    )
                    assigned_eval_ids.add(aid)
                continue

            # 5. prot_prot (no SAbDab, no NA, no qualifying drug ligands; glycans/ions allowed)
            if (
                _PROT_PROT_MIN_CHAINS <= len(prot_cids) <= _PROT_PROT_MAX_CHAINS
                and not meta["is_sabdab_entry"]
                and not na_cids
                and not qual_drug_ligs
                and num_tokens <= _TEST_MAX_TOKENS
                and aid not in assigned_eval_ids
            ):
                ppi_pairs: list[tuple[str, str]] = []
                ppi_chains_set: set[str] = set()
                iface_seen_in_train = False
                best_ppi: tuple[tuple[int, str, str], tuple[str, str]] | None = None
                for i in range(len(prot_cids)):
                    ca = prot_cids[i]
                    sa = chains[ca][1]
                    t_clus_a = {train_prot_clu40.get(t, t) for t in prot_hits_40.get(sa, ())}
                    for j in range(i + 1, len(prot_cids)):
                        cb = prot_cids[j]
                        cnt = _pair_contacts(contacts, ca, cb)
                        if cnt < _MIN_CONTACTS:
                            continue
                        sb = chains[cb][1]
                        t_clus_b = {train_prot_clu40.get(t, t) for t in prot_hits_40.get(sb, ())}
                        if any(
                            ((ta, tb) if ta <= tb else (tb, ta)) in train_prot_ifaces
                            for ta in t_clus_a
                            for tb in t_clus_b
                        ):
                            iface_seen_in_train = True
                            break
                        ppi_pairs.append((ca, cb) if ca < cb else (cb, ca))
                        ppi_chains_set.add(ca)
                        ppi_chains_set.add(cb)
                        ea = eval_prot_clu40.get(sa, sa)
                        eb = eval_prot_clu40.get(sb, sb)
                        e_pair = (ea, eb) if ea <= eb else (eb, ea)
                        rank = (-cnt, e_pair[0], e_pair[1])
                        if best_ppi is None or rank < best_ppi[0]:
                            best_ppi = (rank, e_pair)
                    if iface_seen_in_train:
                        break
                if iface_seen_in_train or not ppi_pairs or best_ppi is None:
                    continue
                unseen_cids = sorted(
                    cid for cid in ppi_chains_set if chains[cid][1] not in prot_hits_40
                )
                if not unseen_cids:
                    continue
                strict_both = len(unseen_cids) == len(ppi_chains_set)
                cohort_cands["prot_prot"].append(
                    _EvalCandidate(
                        meta=meta,
                        cohort_base="prot_prot",
                        dedup_key=best_ppi[1],
                        eval_tokens=num_tokens,
                        sort_key=sort_key,
                        strict_unseen_both_chains=strict_both,
                        ppi_unseen_chains=tuple(unseen_cids),
                        ppi_pairs=tuple(ppi_pairs),
                    )
                )
                assigned_eval_ids.add(aid)

        # Deduplicate each cohort to 1 rep per cluster/interface cluster and split valid/test.
        assignment_rows: list[dict[str, Any]] = []
        for meta in train_metas:
            aid = str(meta["id"])
            assignment_rows.append(
                {
                    "id": aid,
                    "pdb_id": str(meta["pdb_id"]),
                    "split": "train",
                    "cohort": "train",
                    "sampling_weight": float(train_weights[aid]),
                    "scored_ligand_chains": [],
                    "ab_ag_keep_chains": [],
                    "strict_unseen_both_chains": False,
                    "unseen_antigen_40": False,
                }
            )

        selected_by_cohort: dict[str, list[_EvalCandidate]] = {}
        cohort_counts: dict[str, int] = {"train": len(train_metas)}
        for cohort_base in ("monomer", "prot_prot", "ab_ag", "na", "prot_ligand"):
            reps = _dedup_reps(cohort_cands[cohort_base])
            valid_list, test_list = _split_valid_test(
                reps, cohort_base=cohort_base, valid_cap=valid_cap, seed=seed
            )
            selected_by_cohort[cohort_base] = [*valid_list, *test_list]
            cohort_counts[f"valid_{cohort_base}"] = len(valid_list)
            cohort_counts[f"test_{cohort_base}"] = len(test_list)
            for split_name, items in (("valid", valid_list), ("test", test_list)):
                cohort_label = f"{split_name}_{cohort_base}"
                for item in items:
                    assignment_rows.append(
                        {
                            "id": str(item.meta["id"]),
                            "pdb_id": str(item.meta["pdb_id"]),
                            "split": split_name,
                            "cohort": cohort_label,
                            "sampling_weight": 1.0,
                            "scored_ligand_chains": list(item.scored_ligand_chains),
                            "ab_ag_keep_chains": list(item.ab_ag_keep_chains),
                            "strict_unseen_both_chains": item.strict_unseen_both_chains,
                            "unseen_antigen_40": item.unseen_antigen_40,
                        }
                    )

        assignment_rows.sort(key=lambda r: r["id"])

        # Build cohort-scoped eval_screen_db/.
        screen_dir = split_dir / "eval_screen_db"
        screen_dir.mkdir(parents=True, exist_ok=True)

        monomer_records: list[tuple[str, str]] = []
        for item in selected_by_cohort["monomer"]:
            aid = str(item.meta["id"])
            chains = _chain_map(item.meta)
            for cid, (mt, seq, _, _, _, _) in sorted(chains.items()):
                if mt == int(MolType.PROTEIN) and seq:
                    monomer_records.append((f"{aid}:{cid}", seq))

        na_records: list[tuple[str, str]] = []
        for item in selected_by_cohort["na"]:
            aid = str(item.meta["id"])
            chains = _chain_map(item.meta)
            for cid, (mt, seq, _, _, _, _) in sorted(chains.items()):
                if _is_na(mt) and seq:
                    na_records.append((f"{aid}:{cid}", seq))

        abag_ag_records: list[tuple[str, str]] = []
        abag_h3_lines = ["eval_id\tkind\tsequence\n"]
        for item in selected_by_cohort["ab_ag"]:
            aid = str(item.meta["id"])
            chains = _chain_map(item.meta)
            for ag_cid in item.ab_ag_protein_antigens:
                seq = chains[ag_cid][1]
                if seq:
                    abag_ag_records.append((f"{aid}:{ag_cid}", seq))
            for ag_cid in item.ab_ag_na_antigens:
                seq = chains[ag_cid][1]
                if seq:
                    na_records.append((f"{aid}:{ag_cid}", seq))
            if item.ab_ag_cdrh3:
                abag_h3_lines.append(f"{aid}\tcdrh3\t{item.ab_ag_cdrh3}\n")
            elif item.ab_ag_vh_fallback:
                abag_h3_lines.append(f"{aid}\tvh\t{item.ab_ag_vh_fallback}\n")

        ppi_chains_out: dict[str, str] = {}
        ppi_unseen_out: list[str] = []
        ppi_ifaces_out: list[list[str]] = []
        for item in selected_by_cohort["prot_prot"]:
            aid = str(item.meta["id"])
            chains = _chain_map(item.meta)
            for cid, (mt, seq, _, _, _, _) in sorted(chains.items()):
                if mt == int(MolType.PROTEIN) and seq:
                    ppi_chains_out[f"{aid}:{cid}"] = seq
            for cid in item.ppi_unseen_chains:
                ppi_unseen_out.append(f"{aid}:{cid}")
            for ca, cb in item.ppi_pairs:
                ppi_ifaces_out.append([f"{aid}:{ca}", f"{aid}:{cb}"])

        pl_screen_rows: list[dict[str, Any]] = []
        for item in selected_by_cohort["prot_ligand"]:
            for eval_id, chain_id, protein_seq, ligand_ccd in item.pl_pairs:
                entry = ccd_index.get(ligand_ccd.upper())
                fp_bytes = entry.fp_bytes if entry is not None else b""
                pl_screen_rows.append(
                    {
                        "eval_id": eval_id,
                        "chain_id": chain_id,
                        "protein_seq": protein_seq,
                        "ligand_ccd": ligand_ccd.upper(),
                        "fp_bytes": fp_bytes,
                    }
                )

        _write_fasta_atomic(screen_dir / "monomer_40.fasta", monomer_records)
        _write_fasta_atomic(screen_dir / "na_80.fasta", na_records)
        _write_fasta_atomic(screen_dir / "abag_antigens_70.fasta", abag_ag_records)
        _write_text_atomic(screen_dir / "abag_cdrh3_85.tsv", "".join(abag_h3_lines))
        _write_text_atomic(
            screen_dir / "prot_prot_interfaces.json",
            json.dumps(
                {
                    "chains": ppi_chains_out,
                    "unseen_chain_ids": sorted(ppi_unseen_out),
                    "interfaces": ppi_ifaces_out,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )
        pl_table = pa.Table.from_pylist(pl_screen_rows, schema=_PROT_LIGAND_SCREEN_SCHEMA)
        _write_table_atomic(pl_table, screen_dir / "prot_ligand_pairs.parquet")

        # Defensive reverse screen: train must have zero leakage against eval_screen_db/.
        if train_metas:
            train_meta_tmp = tmp_root / "train_meta.parquet"
            pq.write_table(
                pa.Table.from_pylist(train_metas, schema=ASSEMBLY_META_SCHEMA), train_meta_tmp
            )
            leaked = screen_against_eval_db(
                [train_meta_tmp],
                screen_dir,
                tmp_root / "reverse_screen",
                ccd_index_path=ccd_index_path,
                mmseqs=mmseqs,
                threads=threads,
            )
            if leaked:
                sample = sorted(leaked)[:10]
                raise RuntimeError(
                    f"Reverse anti-leakage screen failed: {len(leaked)} train assemblies leaked "
                    f"against eval_screen_db ({sample})"
                )

        assignments_table = pa.Table.from_pylist(assignment_rows, schema=ASSIGNMENT_SCHEMA)
        _write_table_atomic(assignments_table, split_dir / "assignments.parquet")

    completed_utc = datetime.datetime.now(datetime.UTC).isoformat()
    summary: dict[str, Any] = {
        "completed_utc": completed_utc,
        "cutoff_date": cutoff_date,
        "eval_end_date": eval_end_date,
        "valid_cap": valid_cap,
        "seed": seed,
        "total_input_assemblies": len(all_metas),
        "skipped_no_date": skipped_no_date,
        "skipped_after_eval_end": skipped_after_eval_end,
        "skipped_eval_resolution": skipped_eval_resolution,
        "cohort_counts": cohort_counts,
        "reverse_screen_leaked": 0,
    }
    _write_text_atomic(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_text_atomic(success_path, completed_utc + "\n")
    return summary
