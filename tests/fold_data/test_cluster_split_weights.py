"""Tests for Stage 4 MMseqs2 clustering, AF3 sampling weights, and anti-leakage splits."""

from __future__ import annotations

import hashlib
import json
import stat
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tools.fold_data import clustering, splits
from tools.fold_data.clustering import cluster_sequences, find_homologous_hits
from tools.fold_data.schemas import (
    ASSEMBLY_META_SCHEMA,
    ASSIGNMENT_SCHEMA,
    CCD_INDEX_SCHEMA,
    CCDEntry,
)
from tools.fold_data.splits import (
    _PROT_LIGAND_SCREEN_SCHEMA,
    run_cluster_and_split,
    screen_against_eval_db,
)
from tools.fold_data.weights import compute_af3_sampling_weights

from oplm.fold.data.vocab import MolType

_FAKE_MMSEQS_SCRIPT = """#!__PYTHON__
import sys
from pathlib import Path

def read_fasta(path):
    records = []
    header = None
    chunks = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.upper())
    if header is not None:
        records.append((header, "".join(chunks)))
    return records

def best_local_identity_and_qcov(q, t, dbtype, min_seq_id=0.4):
    if dbtype == 2:
        q = q.replace("U", "T")
        t = t.replace("U", "T")
    lq, lt = len(q), len(t)
    if lq == 0 or lt == 0:
        return 0.0, 0.0
    if q in t:
        return 1.0, 1.0
    if t in q:
        return 1.0, lt / lq
    # Sliding overlap covering at least 50% of query length.
    min_ov = max(1, (lq + 1) // 2)
    best_id = 0.0
    best_qcov = 0.0
    if min_ov >= 24:
        k = 6 if min_seq_id >= 0.8 else 4
        t_pos = {}
        for pos in range(lt - k + 1):
            t_pos.setdefault(t[pos : pos + k], []).append(pos)
        offsets = set()
        for qpos in range(0, lq - k + 1, k):
            for pos in t_pos.get(q[qpos : qpos + k], ()):
                offsets.add(pos - qpos)
        cand_offsets = (
            off for off in offsets if -(lq - min_ov) <= off <= lt - min_ov
        )
    else:
        cand_offsets = range(-(lq - min_ov), lt - min_ov + 1)
    for offset in cand_offsets:
        q_start = max(0, -offset)
        t_start = max(0, offset)
        ov = min(lq - q_start, lt - t_start)
        if ov < min_ov:
            continue
        matches = 0
        for i in range(ov):
            a = q[q_start + i]
            b = t[t_start + i]
            if a == b and a not in ("X", "N"):
                matches += 1
        ident = matches / ov
        qcov = ov / lq
        if ident > best_id or (ident == best_id and qcov > best_qcov):
            best_id = ident
            best_qcov = qcov
    return best_id, best_qcov

def get_flag(args, name, default=None):
    if name in args:
        idx = args.index(name)
        return args[idx + 1]
    return default

def main():
    args = sys.argv[1:]
    cmd = args[0]
    if cmd == "version":
        print("fake-mmseqs 1.0")
        return
    if cmd == "easy-cluster":
        fasta = Path(args[1])
        prefix = Path(args[2])
        min_seq_id = float(get_flag(args, "--min-seq-id", "0.4"))
        cov = float(get_flag(args, "-c", "0.8"))
        cov_mode = int(get_flag(args, "--cov-mode", "0"))
        dbtype = int(get_flag(args, "--dbtype", "1"))
        recs = read_fasta(fasta)
        parent = {sid: sid for sid, _ in recs}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def norm_seq(s):
            return s.replace("U", "T") if dbtype == 2 else s
        k_idx = 6 if min_seq_id >= 0.8 else 4
        kmer_to_recs = {}
        for idx, (_, seq) in enumerate(recs):
            ns = norm_seq(seq)
            if len(ns) >= k_idx:
                for p in range(0, len(ns) - k_idx + 1, k_idx):
                    kmer_to_recs.setdefault(ns[p : p + k_idx], set()).add(idx)
        for i in range(len(recs)):
            id_a, seq_a = recs[i]
            la = len(seq_a)
            if la == 0:
                continue
            ns_a = norm_seq(seq_a)
            if la >= 24:
                cands = set()
                for p in range(0, la - k_idx + 1, 1):
                    for j in kmer_to_recs.get(ns_a[p : p + k_idx], ()):
                        if j > i:
                            cands.add(j)
                cand_iter = sorted(cands)
            else:
                cand_iter = range(i + 1, len(recs))
            for j in cand_iter:
                id_b, seq_b = recs[j]
                lb = len(seq_b)
                if lb == 0:
                    continue
                if cov_mode == 0 and min(la, lb) / max(la, lb) < cov - 1e-9:
                    continue
                ident_ab, qcov_ab = best_local_identity_and_qcov(seq_a, seq_b, dbtype, min_seq_id)
                ident_ba, qcov_ba = best_local_identity_and_qcov(seq_b, seq_a, dbtype, min_seq_id)
                if cov_mode == 0:
                    cov_ok = qcov_ab >= cov - 1e-9 and qcov_ba >= cov - 1e-9
                elif cov_mode == 2:
                    cov_ok = qcov_ab >= cov - 1e-9 or qcov_ba >= cov - 1e-9
                else:
                    cov_ok = qcov_ab >= cov - 1e-9
                if cov_ok and max(ident_ab, ident_ba) >= min_seq_id - 1e-9:
                    ra, rb = find(id_a), find(id_b)
                    if ra != rb:
                        if ra < rb:
                            parent[rb] = ra
                        else:
                            parent[ra] = rb
        out = prefix.parent / (prefix.name + "_cluster.tsv")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for sid, _ in recs:
                fh.write(f"{find(sid)}\\t{sid}\\n")
        return
    if cmd == "easy-search":
        q_fa = Path(args[1])
        t_fa = Path(args[2])
        out = Path(args[3])
        min_seq_id = float(get_flag(args, "--min-seq-id", "0.4"))
        cov = float(get_flag(args, "-c", "0.5"))
        cov_mode = int(get_flag(args, "--cov-mode", "2"))
        dbtype = int(get_flag(args, "--dbtype", "1"))
        search_type = get_flag(args, "--search-type")
        if dbtype == 2 and search_type != "3":
            sys.stderr.write(f"expected --search-type 3 for dbtype 2, got {search_type}\\n")
            sys.exit(2)
        if dbtype != 2 and search_type is not None:
            sys.stderr.write(f"unexpected --search-type {search_type} for dbtype {dbtype}\\n")
            sys.exit(2)
        min_kmer_len = 20 if dbtype == 2 else 15
        queries = read_fasta(q_fa)
        targets = read_fasta(t_fa)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for qid, qseq in queries:
                if len(qseq) < min_kmer_len:
                    continue
                for tid, tseq in targets:
                    if len(tseq) < min_kmer_len:
                        continue
                    ident, qcov = best_local_identity_and_qcov(qseq, tseq, dbtype, min_seq_id)
                    if cov_mode == 2:
                        cov_ok = qcov >= cov - 1e-9
                    elif cov_mode == 0:
                        tcov = (qcov * len(qseq)) / len(tseq) if len(tseq) else 0.0
                        cov_ok = qcov >= cov - 1e-9 and tcov >= cov - 1e-9
                    else:
                        cov_ok = qcov >= cov - 1e-9
                    if cov_ok and ident >= min_seq_id - 1e-9:
                        fh.write(f"{qid}\\t{tid}\\t{ident:.6f}\\t{qcov:.6f}\\n")
        return
    sys.stderr.write(f"unsupported fake mmseqs subcommand: {cmd}\\n")
    sys.exit(2)

if __name__ == "__main__":
    main()
"""


@pytest.fixture()
def fake_mmseqs(tmp_path: Path) -> str:
    """Create an executable fake mmseqs binary supporting easy-cluster and easy-search."""
    script = tmp_path / "fake_mmseqs"
    script.write_text(_FAKE_MMSEQS_SCRIPT.replace("__PYTHON__", sys.executable), encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def _make_seq(seed_idx: int, length: int, alphabet: str = "ACDEFGHIKLMNPQRSTVWY") -> str:
    """Generate a deterministic low-similarity sequence with minimal accidental k-mer sharing."""
    n_alpha = len(alphabet)
    out: list[str] = []
    block = 0
    while len(out) < length:
        digest = hashlib.blake2b(f"{seed_idx}:{block}".encode(), digest_size=64).digest()
        out.extend(alphabet[b % n_alpha] for b in digest)
        block += 1
    return "".join(out[:length])


def _make_vh_with_cdrh3(seed_idx: int, cdrh3: str) -> str:
    """Construct a canonical VH sequence whose CDR-H3 is extracted as ``cdrh3``."""
    prefix = _make_seq(seed_idx, 95)
    # Replace any accidental motif near the end and place conserved C...W[GA].G anchor.
    prefix = prefix.replace("C", "A")
    suffix = _make_seq(seed_idx + 500, 12).replace("W", "A")
    return f"{prefix}C{cdrh3}WGQG{suffix}"


def _fp_from_bits(on_bits: list[int]) -> bytes:
    buf = bytearray(256)
    for bit in on_bits:
        buf[bit >> 3] |= 1 << (bit & 7)
    return bytes(buf)


def _write_ccd_index(path: Path, entries: list[tuple[str, bool, list[int]]]) -> None:
    rows = [
        CCDEntry(
            code=code,
            chem_type="D-SACCHARIDE" if is_sacc else "NON-POLYMER",
            is_saccharide=is_sacc,
            parent_comp_id=None,
            smiles=None,
            valid=True,
            atom_names=("C1",),
            atom_elements=(6,),
            atom_charges=(0,),
            leaving_flags=(False,),
            bonds_src=(),
            bonds_dst=(),
            bonds_order=(),
            ref_pos=(0.0, 0.0, 0.0),
            fp_bytes=_fp_from_bits(on_bits),
            sym_perms=None,
            sym_n_perms=1,
        ).to_arrow_dict()
        for code, is_sacc, on_bits in entries
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=CCD_INDEX_SCHEMA), path)


def _make_meta(
    assembly_id: str,
    *,
    release_date: str,
    resolution: float | None = 2.0,
    method: str = "X-RAY DIFFRACTION",
    chains: list[dict[str, Any]],
    contacts: list[tuple[str, str, int]] = (),
    is_sabdab: bool = False,
    sabdab_pairs: list[tuple[str, str, str, str]] = (),
) -> dict[str, Any]:
    """Build one ``ASSEMBLY_META_SCHEMA`` row dict."""
    chain_ids = [c["id"] for c in chains]
    chain_author_ids = [c.get("author_id", c["id"]) for c in chains]
    chain_mol_types = [int(c["mol_type"]) for c in chains]
    chain_sequences = [c.get("seq", "") for c in chains]
    chain_entity_keys = []
    for c in chains:
        mt = int(c["mol_type"])
        if mt == int(MolType.LIGAND):
            chain_entity_keys.append(c.get("entity_key", f"ligand:{c['ccd']}"))
        else:
            chain_entity_keys.append(c.get("entity_key", f"{mt}:{c['seq']}:"))
    chain_has_modres = [bool(c.get("has_modres", False)) for c in chains]
    chain_resolved_frac = [float(c.get("resolved_frac", 0.95)) for c in chains]
    chain_bb_frac = [float(c.get("bb_frac", 0.95)) for c in chains]
    chain_lr_contacts = [
        int(
            c.get(
                "lr_contacts",
                len(c["seq"]) if int(c["mol_type"]) == int(MolType.PROTEIN) else 0,
            )
        )
        for c in chains
    ]

    lig_ids: list[str] = []
    lig_ccds: list[str] = []
    lig_heavy: list[int] = []
    lig_sacc: list[bool] = []
    num_tokens = 0
    num_atoms = 0
    for c in chains:
        if int(c["mol_type"]) == int(MolType.LIGAND):
            heavy = int(c.get("heavy_atoms", 20))
            lig_ids.append(c["id"])
            lig_ccds.append(c["ccd"])
            lig_heavy.append(heavy)
            lig_sacc.append(bool(c.get("is_saccharide", False)))
            num_tokens += heavy
            num_atoms += heavy
        else:
            length = len(c["seq"])
            num_tokens += length
            num_atoms += length * 8

    norm_contacts = sorted(
        ((min(a, b), max(a, b), int(n)) for a, b, n in contacts),
        key=lambda x: (x[0], x[1]),
    )
    return {
        "id": assembly_id,
        "pdb_id": assembly_id.split("_")[0].lower(),
        "part_file": "part-00000-00000.parquet",
        "part_row": 0,
        "release_date": release_date,
        "resolution": resolution,
        "method": method,
        "num_chains": len(chains),
        "num_tokens": num_tokens,
        "num_atoms": num_atoms,
        "chain_ids": chain_ids,
        "chain_author_ids": chain_author_ids,
        "chain_mol_types": chain_mol_types,
        "chain_sequences": chain_sequences,
        "chain_entity_keys": chain_entity_keys,
        "chain_has_modres": chain_has_modres,
        "chain_resolved_frac": chain_resolved_frac,
        "chain_backbone_resolved_frac": chain_bb_frac,
        "chain_long_range_contacts": chain_lr_contacts,
        "ligand_chain_ids": lig_ids,
        "ligand_ccds": lig_ccds,
        "ligand_heavy_atoms": lig_heavy,
        "ligand_is_saccharide": lig_sacc,
        "contacting_pairs_a": [a for a, _, _ in norm_contacts],
        "contacting_pairs_b": [b for _, b, _ in norm_contacts],
        "contacting_pairs_n": [n for _, _, n in norm_contacts],
        "is_sabdab_entry": is_sabdab,
        "sabdab_h_asyms": [p[0] for p in sabdab_pairs],
        "sabdab_l_asyms": [p[1] for p in sabdab_pairs],
        "sabdab_ag_asyms_csv": [p[2] for p in sabdab_pairs],
        "cdrh3_seqs": [p[3] for p in sabdab_pairs],
    }


def _write_meta_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=ASSEMBLY_META_SCHEMA), path)


def test_short_oligo_short_peptide_and_single_domain_leakage_caught(
    tmp_path: Path, fake_mmseqs: str
) -> None:
    # 1. 8-nt RNA oligo 100% identical to an 18-nt train RNA (fake mmseqs skips < 20 nt).
    na_hits = find_homologous_hits(
        {"q_oligo": "AUGCAUGC", "q_clean_oligo": "GCGCGCGC"},
        {"t_rna18": "GGGGGAUGCAUGCCCCCC"},
        tmp_path / "na",
        min_seq_id=0.80,
        dbtype=2,
        min_len_mmseqs=20,
        mmseqs=fake_mmseqs,
    )
    assert na_hits.get("q_oligo") == {"t_rna18"}
    assert "q_clean_oligo" not in na_hits

    # 2. 10-aa peptide antigen 90% identical (9/10) to a train protein (fake mmseqs skips < 15 aa).
    pep_hits_40 = find_homologous_hits(
        {"q_pep": "ACDEFGHIKL", "q_clean_pep": "WWWWWWWWWW"},
        {"t_prot": f"{_make_seq(1, 30)}ACDEFGHIKM{_make_seq(2, 30)}"},
        tmp_path / "pep40",
        min_seq_id=0.40,
        dbtype=1,
        min_len_mmseqs=15,
        mmseqs=fake_mmseqs,
    )
    pep_hits_70 = find_homologous_hits(
        {"q_pep": "ACDEFGHIKL", "q_clean_pep": "WWWWWWWWWW"},
        {"t_prot": f"{_make_seq(1, 30)}ACDEFGHIKM{_make_seq(2, 30)}"},
        tmp_path / "pep70",
        min_seq_id=0.70,
        dbtype=1,
        min_len_mmseqs=15,
        mmseqs=fake_mmseqs,
    )
    assert pep_hits_40.get("q_pep") == {"t_prot"}
    assert pep_hits_70.get("q_pep") == {"t_prot"}
    assert "q_clean_pep" not in pep_hits_40

    # 3. 120-aa post-cutoff domain identical to a slice inside a 500-aa multi-domain train protein.
    domain = _make_seq(42, 120)
    multi_domain = f"{_make_seq(43, 190)}{domain}{_make_seq(44, 190)}"
    assert len(multi_domain) == 500
    dom_hits = find_homologous_hits(
        {"q_dom": domain, "q_unrelated": _make_seq(45, 120)},
        {"t_multi": multi_domain},
        tmp_path / "dom",
        min_seq_id=0.40,
        dbtype=1,
        min_len_mmseqs=15,
        mmseqs=fake_mmseqs,
    )
    assert dom_hits.get("q_dom") == {"t_multi"}
    assert "q_unrelated" not in dom_hits

    # 4. 25-nt RNA oligo (between 20 and 30 nt) 100% identical to a 60-nt RNA still caught by
    # Python fallback even if mmseqs were to miss it.
    oligo25 = _make_seq(77, 25, alphabet="ACGU")
    na25_hits = find_homologous_hits(
        {"q25": oligo25},
        {
            "t60": (
                f"{_make_seq(78, 15, alphabet='ACGU')}{oligo25}{_make_seq(79, 20, alphabet='ACGU')}"
            )
        },
        tmp_path / "na25",
        min_seq_id=0.80,
        dbtype=2,
        min_len_mmseqs=20,
        mmseqs=fake_mmseqs,
    )
    assert na25_hits.get("q25") == {"t60"}


def test_cluster_sequences_handles_short_and_long_and_duplicates(
    tmp_path: Path, fake_mmseqs: str
) -> None:
    base_long = _make_seq(10, 60)
    hom_long = base_long[:54] + "AAAAAA"  # 90% identical
    other_long = _make_seq(11, 60)
    clusters = cluster_sequences(
        {
            "short_a": "ACDEFG",
            "short_b": "ACDEFG",
            "short_c": "WWWWWW",
            "long_a": base_long,
            "long_dup": base_long,
            "long_hom": hom_long,
            "long_other": other_long,
        },
        tmp_path / "clu",
        min_seq_id=0.40,
        dbtype=1,
        min_len_mmseqs=10,
        mmseqs=fake_mmseqs,
    )
    assert set(clusters) == {
        "short_a",
        "short_b",
        "short_c",
        "long_a",
        "long_dup",
        "long_hom",
        "long_other",
    }
    assert clusters["short_a"] == clusters["short_b"]
    assert clusters["short_a"] != clusters["short_c"]
    assert clusters["long_a"] == clusters["long_dup"] == clusters["long_hom"]
    assert clusters["long_a"] != clusters["long_other"]


def test_af3_sampling_weights_unique_entities_and_p99_clipping() -> None:
    train_metas: list[dict[str, Any]] = []
    entity_clusters: dict[tuple[int, str], str] = {}

    # 100 identical-cluster monomers -> w_raw = 0.5 / 100 = 0.005
    for i in range(100):
        ek = f"0:COMMON_{i}"
        entity_clusters[(int(MolType.PROTEIN), ek)] = "clu_common"
        train_metas.append(
            _make_meta(
                f"c{i:03d}_1",
                release_date="2020-01-01",
                chains=[
                    {"id": "A", "mol_type": MolType.PROTEIN, "seq": "A" * 60, "entity_key": ek}
                ],
            )
        )

    # 1 singleton monomer -> w_raw = 0.5
    entity_clusters[(int(MolType.PROTEIN), "0:SINGLE")] = "clu_single"
    train_metas.append(
        _make_meta(
            "single_1",
            release_date="2020-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": "C" * 60, "entity_key": "0:SINGLE"}
            ],
        )
    )

    # 1 homodimer and 1 homododecamer (12 copies + 18 physical copies of the same interface)
    entity_clusters[(int(MolType.PROTEIN), "0:HOMO")] = "clu_homo"
    train_metas.append(
        _make_meta(
            "homo2_1",
            release_date="2020-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": "D" * 60, "entity_key": "0:HOMO"},
                {"id": "B", "mol_type": MolType.PROTEIN, "seq": "D" * 60, "entity_key": "0:HOMO"},
            ],
            contacts=[("A", "B", 12)],
        )
    )
    dodeca_chains = [
        {"id": f"C{i}", "mol_type": MolType.PROTEIN, "seq": "D" * 60, "entity_key": "0:HOMO"}
        for i in range(12)
    ]
    dodeca_contacts = [(f"C{i}", f"C{(i + 1) % 12}", 10) for i in range(12)] + [
        (f"C{i}", f"C{i + 6}", 8) for i in range(6)
    ]
    assert len(dodeca_contacts) == 18
    train_metas.append(
        _make_meta(
            "homo12_1",
            release_date="2020-01-01",
            chains=dodeca_chains,
            contacts=dodeca_contacts,
        )
    )

    weights = compute_af3_sampling_weights(train_metas, entity_clusters)
    assert all(0.0 < w <= 1.0 for w in weights.values())
    assert weights["c000_1"] == pytest.approx(weights["c099_1"])
    assert weights["single_1"] / weights["c000_1"] == pytest.approx(0.5 / 0.005, rel=1e-6)
    assert weights["homo12_1"] == pytest.approx(weights["homo2_1"], rel=1e-6)

    # 100 entries with 1 extreme 20-unique-interface outlier -> clipped to 1.0 via p99.
    outlier_metas: list[dict[str, Any]] = []
    outlier_clusters: dict[tuple[int, str], str] = {}
    for i in range(99):
        ek = f"0:BG_{i}"
        outlier_clusters[(int(MolType.PROTEIN), ek)] = "clu_bg"
        outlier_metas.append(
            _make_meta(
                f"bg{i:03d}_1",
                release_date="2020-01-01",
                chains=[
                    {"id": "A", "mol_type": MolType.PROTEIN, "seq": "E" * 60, "entity_key": ek}
                ],
            )
        )
    mega_chains = []
    for k in range(21):
        ek = f"0:UNIQ_{k}"
        outlier_clusters[(int(MolType.PROTEIN), ek)] = f"clu_uniq_{k}"
        mega_chains.append(
            {"id": f"U{k}", "mol_type": MolType.PROTEIN, "seq": "F" * 60, "entity_key": ek}
        )
    mega_contacts = [(f"U{k}", f"U{k + 1}", 10) for k in range(20)]
    outlier_metas.append(
        _make_meta(
            "mega_1",
            release_date="2020-01-01",
            chains=mega_chains,
            contacts=mega_contacts,
        )
    )
    out_w = compute_af3_sampling_weights(outlier_metas, outlier_clusters, clip_quantile=0.99)
    assert all(0.0 < w <= 1.0 for w in out_w.values())
    assert out_w["mega_1"] == pytest.approx(1.0)
    assert out_w["bg000_1"] < 1.0


def test_cluster_and_split_cohorts_exclusivity_and_screen_db(
    tmp_path: Path, fake_mmseqs: str
) -> None:
    parsed_dir = tmp_path / "parsed"
    split_dir = tmp_path / "split"
    ccd_path = tmp_path / "ccd_index.parquet"

    # Fingerprints: DR1 and DR2 share 19/20 bits (Tanimoto = 0.90 >= 0.85); DR3 is disjoint.
    _write_ccd_index(
        ccd_path,
        [
            ("DR1", False, list(range(20))),
            ("DR2", False, list(range(19)) + [100]),
            ("DR3", False, list(range(500, 520))),
            ("DRG", False, list(range(900, 920))),
            ("NAG", True, list(range(1200, 1210))),
            ("SO4", False, [1500, 1501]),
        ],
    )

    # Train sequences (pre-2021-09-30)
    s_train_mono = _make_seq(1, 80)
    s_train_ppi_a = _make_seq(2, 80)
    s_train_ppi_b = _make_seq(3, 80)
    s_train_rna = _make_seq(4, 30, alphabet="ACGU")
    s_train_vh = _make_vh_with_cdrh3(5, "CARDYWGP")
    s_train_vl = _make_seq(6, 100)
    s_train_ag = _make_seq(7, 90)
    s_train_pl = _make_seq(8, 100)

    # Post-cutoff sequences
    s_eval_mono = _make_seq(101, 80)
    s_eval_mono_mod = _make_seq(102, 80)
    s_eval_mono_hom = s_train_mono[:70] + _make_seq(103, 10)  # >= 40% to train
    s_eval_ppi_a = _make_seq(104, 80)
    s_eval_ppi_b = _make_seq(105, 80)
    s_eval_ab_vh = _make_vh_with_cdrh3(106, "CARQQFFY")
    s_eval_ab_vl = s_train_vl  # same framework VL is fine when CDR-H3 & Ag are novel
    s_eval_ab_ag = _make_seq(107, 90)
    s_eval_ab_vh_leaked = _make_vh_with_cdrh3(108, "CARDYWGP")  # 100% CDR-H3 match to train
    s_eval_ab_ag2 = _make_seq(109, 90)
    s_eval_na_prot = _make_seq(110, 80)
    s_eval_na_rna = _make_seq(111, 28, alphabet="ACGU")
    s_eval_pl_clean = _make_seq(112, 100)
    s_eval_pl_sacc = _make_seq(113, 100)
    s_eval_pl_hom = s_train_pl[:90] + _make_seq(114, 10)  # >= 40% to s_train_pl

    rows = [
        # --- Train ---
        _make_meta(
            "tmon_1",
            release_date="2020-05-01",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": s_train_mono}],
        ),
        _make_meta(
            "tppi_1",
            release_date="2020-06-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_train_ppi_a},
                {"id": "B", "mol_type": MolType.PROTEIN, "seq": s_train_ppi_b},
            ],
            contacts=[("A", "B", 15)],
        ),
        _make_meta(
            "tna_1",
            release_date="2020-07-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(9, 80)},
                {"id": "R", "mol_type": MolType.RNA, "seq": s_train_rna},
            ],
            contacts=[("A", "R", 10)],
        ),
        _make_meta(
            "tab_1",
            release_date="2020-08-01",
            chains=[
                {"id": "H", "mol_type": MolType.PROTEIN, "seq": s_train_vh},
                {"id": "L", "mol_type": MolType.PROTEIN, "seq": s_train_vl},
                {"id": "G", "mol_type": MolType.PROTEIN, "seq": s_train_ag},
            ],
            contacts=[("H", "L", 20), ("H", "G", 14), ("L", "G", 6)],
            is_sabdab=True,
            sabdab_pairs=[("H", "L", "G", "CARDYWGP")],
        ),
        _make_meta(
            "tpl_1",
            release_date="2020-09-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_train_pl},
                {"id": "X", "mol_type": MolType.LIGAND, "ccd": "DR1", "heavy_atoms": 20},
            ],
            contacts=[("A", "X", 12)],
        ),
        # --- Eval candidates (post-2021-09-30) ---
        _make_meta(
            "emon_1",
            release_date="2022-01-10",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": s_eval_mono}],
        ),
        _make_meta(
            "emod_1",
            release_date="2022-01-11",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_eval_mono_mod, "has_modres": True}
            ],
        ),
        _make_meta(
            "ehom_1",
            release_date="2022-01-12",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": s_eval_mono_hom}],
        ),
        # Clean glycosylated PPI -> accepted into prot_prot with scored_ligand_chains=[]
        _make_meta(
            "eppi_1",
            release_date="2022-02-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_eval_ppi_a},
                {"id": "B", "mol_type": MolType.PROTEIN, "seq": s_eval_ppi_b},
                {
                    "id": "S",
                    "mol_type": MolType.LIGAND,
                    "ccd": "NAG",
                    "heavy_atoms": 14,
                    "is_saccharide": True,
                },
            ],
            contacts=[("A", "B", 18), ("A", "S", 7)],
        ),
        # Clean SAbDab quaternary Ab-Ag -> accepted into ab_ag, excluded from prot_prot.
        # Extra uncontacted chain Z and ligand Q should be dropped from ab_ag_keep_chains.
        _make_meta(
            "eab_1",
            release_date="2022-03-01",
            chains=[
                {"id": "H", "mol_type": MolType.PROTEIN, "seq": s_eval_ab_vh},
                {"id": "L", "mol_type": MolType.PROTEIN, "seq": s_eval_ab_vl},
                {"id": "G", "mol_type": MolType.PROTEIN, "seq": s_eval_ab_ag},
                {
                    "id": "N",
                    "mol_type": MolType.LIGAND,
                    "ccd": "NAG",
                    "heavy_atoms": 14,
                    "is_saccharide": True,
                },
                {"id": "Z", "mol_type": MolType.PROTEIN, "seq": _make_seq(120, 70)},
                {"id": "Q", "mol_type": MolType.LIGAND, "ccd": "SO4", "heavy_atoms": 5},
            ],
            contacts=[("H", "L", 22), ("H", "G", 12), ("G", "N", 4), ("Z", "Q", 3)],
            is_sabdab=True,
            sabdab_pairs=[("H", "L", "G", "CARQQFFY")],
        ),
        # SAbDab entry with >= 85% CDR-H3 match to train -> rejected from ab_ag AND prot_prot
        _make_meta(
            "eabl_1",
            release_date="2022-03-02",
            chains=[
                {"id": "H", "mol_type": MolType.PROTEIN, "seq": s_eval_ab_vh_leaked},
                {"id": "L", "mol_type": MolType.PROTEIN, "seq": _make_seq(121, 100)},
                {"id": "G", "mol_type": MolType.PROTEIN, "seq": s_eval_ab_ag2},
            ],
            contacts=[("H", "L", 20), ("H", "G", 12)],
            is_sabdab=True,
            sabdab_pairs=[("H", "L", "G", "CARDYWGP")],
        ),
        # Clean Prot-RNA -> accepted into na with scored_ligand_chains=[]
        _make_meta(
            "ena_1",
            release_date="2022-04-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_eval_na_prot},
                {"id": "R", "mol_type": MolType.RNA, "seq": s_eval_na_rna},
            ],
            contacts=[("A", "R", 11)],
        ),
        # Clean drug ligand -> accepted into prot_ligand with scored_ligand_chains=["D"]
        _make_meta(
            "epl_1",
            release_date="2022-05-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_eval_pl_clean},
                {"id": "D", "mol_type": MolType.LIGAND, "ccd": "DRG", "heavy_atoms": 20},
            ],
            contacts=[("A", "D", 14)],
        ),
        # Saccharide NAG only -> rejected from prot_ligand
        _make_meta(
            "epls_1",
            release_date="2022-05-02",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_eval_pl_sacc},
                {
                    "id": "S",
                    "mol_type": MolType.LIGAND,
                    "ccd": "NAG",
                    "heavy_atoms": 14,
                    "is_saccharide": True,
                },
            ],
            contacts=[("A", "S", 12)],
        ),
        # High-Tanimoto (0.90 >= 0.85) ligand DR2 on homologous protein -> rejected from prot_ligand
        _make_meta(
            "eplh_1",
            release_date="2022-05-03",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_eval_pl_hom},
                {"id": "D", "mol_type": MolType.LIGAND, "ccd": "DR2", "heavy_atoms": 20},
            ],
            contacts=[("A", "D", 14)],
        ),
    ]
    _write_meta_parquet(parsed_dir / "meta-00000.parquet", rows)

    summary = run_cluster_and_split(
        parsed_dir,
        ccd_path,
        split_dir,
        cutoff_date="2021-09-30",
        mmseqs=fake_mmseqs,
        threads=2,
    )
    assert summary["reverse_screen_leaked"] == 0
    assert (split_dir / "_SUCCESS").is_file()
    assert (split_dir / "split_summary.json").is_file()

    # Second run with force=False skips cleanly.
    skipped = run_cluster_and_split(
        parsed_dir,
        ccd_path,
        split_dir,
        cutoff_date="2021-09-30",
        mmseqs=fake_mmseqs,
        force=False,
    )
    assert skipped.get("resumed_skip") is True

    table = pq.read_table(split_dir / "assignments.parquet")
    assert table.schema.equals(ASSIGNMENT_SCHEMA)
    by_id = {r["id"]: r for r in table.to_pylist()}

    # Train rows assigned with valid weights in (0, 1]
    for tid in ("tmon_1", "tppi_1", "tna_1", "tab_1", "tpl_1"):
        assert by_id[tid]["split"] == "train"
        assert by_id[tid]["cohort"] == "train"
        assert 0.0 < by_id[tid]["sampling_weight"] <= 1.0
        assert by_id[tid]["scored_ligand_chains"] == []
        assert by_id[tid]["ab_ag_keep_chains"] == []

    # Rejected eval candidates absent
    for rej in ("emod_1", "ehom_1", "eabl_1", "epls_1", "eplh_1"):
        assert rej not in by_id

    # Accepted eval rows in expected unique cohorts (1 rep each -> test_<cohort>)
    expected_cohorts = {
        "emon_1": "monomer",
        "eppi_1": "prot_prot",
        "eab_1": "ab_ag",
        "ena_1": "na",
        "epl_1": "prot_ligand",
    }
    for eid, base_cohort in expected_cohorts.items():
        row = by_id[eid]
        assert row["split"] in {"valid", "test"}
        assert row["cohort"] == f"{row['split']}_{base_cohort}"
        assert row["sampling_weight"] == pytest.approx(1.0)

    assert by_id["eppi_1"]["scored_ligand_chains"] == []
    assert by_id["eppi_1"]["strict_unseen_both_chains"] is True
    assert by_id["eab_1"]["scored_ligand_chains"] == []
    assert by_id["eab_1"]["ab_ag_keep_chains"] == ["G", "H", "L", "N"]
    assert by_id["eab_1"]["unseen_antigen_40"] is True
    assert by_id["ena_1"]["scored_ligand_chains"] == []
    assert by_id["epl_1"]["scored_ligand_chains"] == ["D"]

    # Check exact cohort-scoped eval_screen_db files.
    screen_dir = split_dir / "eval_screen_db"
    expected_files = {
        "monomer_40.fasta",
        "na_80.fasta",
        "abag_antigens_70.fasta",
        "abag_cdrh3_85.tsv",
        "prot_prot_interfaces.json",
        "prot_ligand_pairs.parquet",
    }
    assert {p.name for p in screen_dir.iterdir()} == expected_files

    ppi_db = json.loads((screen_dir / "prot_prot_interfaces.json").read_text(encoding="utf-8"))
    assert ppi_db["interfaces"]

    # Test screen_against_eval_db catches leaks while passing unrelated Ab fw & distinct drug.
    cand_rows = [
        _make_meta(
            "leak_mono",
            release_date="2023-01-01",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": s_eval_mono}],
        ),
        _make_meta(
            "leak_na",
            release_date="2023-01-01",
            chains=[{"id": "R", "mol_type": MolType.RNA, "seq": s_eval_na_rna}],
        ),
        _make_meta(
            "leak_ag",
            release_date="2023-01-01",
            chains=[{"id": "G", "mol_type": MolType.PROTEIN, "seq": s_eval_ab_ag}],
        ),
        _make_meta(
            "leak_cdrh3",
            release_date="2023-01-01",
            chains=[
                {
                    "id": "H",
                    "mol_type": MolType.PROTEIN,
                    "seq": _make_vh_with_cdrh3(201, "CARQQFFY"),
                },
                {"id": "G", "mol_type": MolType.PROTEIN, "seq": _make_seq(202, 80)},
            ],
            contacts=[("H", "G", 10)],
            is_sabdab=True,
            sabdab_pairs=[("H", "", "G", "CARQQFFY")],
        ),
        _make_meta(
            "leak_ppi",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_eval_ppi_a},
                {"id": "B", "mol_type": MolType.PROTEIN, "seq": s_eval_ppi_b},
            ],
            contacts=[("A", "B", 10)],
        ),
        _make_meta(
            "leak_pl",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_eval_pl_clean},
                {"id": "D", "mol_type": MolType.LIGAND, "ccd": "DRG", "heavy_atoms": 20},
            ],
            contacts=[("A", "D", 10)],
        ),
        # Clean antibody sharing exact VH framework of eab_1 but distinct CDR-H3 & unseen antigen.
        _make_meta(
            "clean_ab_fw",
            release_date="2023-01-01",
            chains=[
                {
                    "id": "H",
                    "mol_type": MolType.PROTEIN,
                    "seq": s_eval_ab_vh.replace("CARQQFFY", "CMMLLIIV"),
                },
                {"id": "L", "mol_type": MolType.PROTEIN, "seq": s_eval_ab_vl},
                {"id": "G", "mol_type": MolType.PROTEIN, "seq": _make_seq(203, 90)},
            ],
            contacts=[("H", "L", 20), ("H", "G", 10)],
            is_sabdab=True,
            sabdab_pairs=[("H", "L", "G", "CMMLLIIV")],
        ),
        # Clean homologous protein to epl_1 bound to chemically distinct drug DR3 (Tanimoto 0.0).
        _make_meta(
            "clean_pl_diff_drug",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_eval_pl_clean},
                {"id": "D", "mol_type": MolType.LIGAND, "ccd": "DR3", "heavy_atoms": 20},
            ],
            contacts=[("A", "D", 10)],
        ),
    ]
    cand_path = tmp_path / "distill_meta.parquet"
    _write_meta_parquet(cand_path, cand_rows)

    excluded = screen_against_eval_db(
        [cand_path],
        screen_dir,
        tmp_path / "screen_work",
        ccd_index_path=ccd_path,
        mmseqs=fake_mmseqs,
    )
    assert excluded == {"leak_mono", "leak_na", "leak_ag", "leak_cdrh3", "leak_ppi", "leak_pl"}


def test_valid_test_split_cap_and_small_cohort_ratios(tmp_path: Path, fake_mmseqs: str) -> None:
    ccd_path = tmp_path / "ccd_index.parquet"
    _write_ccd_index(ccd_path, [("SO4", False, [1, 2])])

    # Small cohort: N = 20 clean monomers (all <= 1024 tokens) -> 8 valid (40%), 12 test (60%).
    small_parsed = tmp_path / "small_parsed"
    small_rows = [
        _make_meta(
            "tr_1",
            release_date="2020-01-01",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(0, 60)}],
        )
    ] + [
        _make_meta(
            f"m{i:03d}_1",
            release_date="2022-01-01",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(1000 + i, 60)}],
        )
        for i in range(20)
    ]
    _write_meta_parquet(small_parsed / "meta-00000.parquet", small_rows)

    run_cluster_and_split(
        small_parsed,
        ccd_path,
        tmp_path / "small_split",
        cutoff_date="2021-09-30",
        mmseqs=fake_mmseqs,
    )
    small_tbl = pq.read_table(tmp_path / "small_split" / "assignments.parquet").to_pylist()
    valid_ids = {r["id"] for r in small_tbl if r["cohort"] == "valid_monomer"}
    test_ids = {r["id"] for r in small_tbl if r["cohort"] == "test_monomer"}
    assert len(valid_ids) == 8
    assert len(test_ids) == 12
    assert valid_ids.isdisjoint(test_ids)

    # Large cohort: N = 310 clean NA entries (250 with <= 1024 tokens, 60 with 1200 tokens)
    # -> valid capped at valid_cap=200 (all <= 1024 tokens), test gets remainder 110.
    big_parsed = tmp_path / "big_parsed"
    big_rows = [
        _make_meta(
            "trna_1",
            release_date="2020-01-01",
            chains=[
                {
                    "id": "R",
                    "mol_type": MolType.RNA,
                    "seq": _make_seq(50, 25, alphabet="ACGU"),
                }
            ],
        )
    ]
    big_rows.extend(
        _make_meta(
            f"n{i:03d}_1",
            release_date="2022-01-01",
            chains=[
                {
                    "id": "R",
                    "mol_type": MolType.RNA,
                    "seq": _make_seq(2000 + i, 120, alphabet="ACGU"),
                }
            ],
        )
        for i in range(250)
    )
    big_rows.extend(
        _make_meta(
            f"nl{i:03d}_1",
            release_date="2022-01-01",
            chains=[
                {
                    "id": "R",
                    "mol_type": MolType.RNA,
                    "seq": _make_seq(3000 + i, 1200, alphabet="ACGU"),
                }
            ],
        )
        for i in range(60)
    )
    big_rows.append(
        _make_meta(
            "nafter_1",
            release_date="2024-06-01",
            chains=[
                {
                    "id": "R",
                    "mol_type": MolType.RNA,
                    "seq": _make_seq(4000, 120, alphabet="ACGU"),
                }
            ],
        )
    )
    _write_meta_parquet(big_parsed / "meta-00000.parquet", big_rows)

    big_summary = run_cluster_and_split(
        big_parsed,
        ccd_path,
        tmp_path / "big_split",
        cutoff_date="2021-09-30",
        eval_end_date="2023-12-31",
        valid_cap=200,
        mmseqs=fake_mmseqs,
    )
    assert big_summary["skipped_after_eval_end"] == 1
    big_tbl = pq.read_table(tmp_path / "big_split" / "assignments.parquet").to_pylist()
    big_valid = {r["id"] for r in big_tbl if r["cohort"] == "valid_na"}
    big_test = {r["id"] for r in big_tbl if r["cohort"] == "test_na"}
    assert "nafter_1" not in big_valid | big_test
    assert len(big_valid) == 200
    assert len(big_test) == 110
    assert big_valid.isdisjoint(big_test)
    assert all(not eid.startswith("nl") for eid in big_valid)


def test_prot_ligand_only_dataset_multi_protein_and_multi_ligand_ranking(
    tmp_path: Path, fake_mmseqs: str
) -> None:
    ccd_path = tmp_path / "ccd_index.parquet"
    _write_ccd_index(
        ccd_path,
        [
            ("DR1", False, list(range(20))),
            ("DR2", False, list(range(400, 420))),
            ("DR3", False, list(range(800, 820))),
        ],
    )
    parsed_dir = tmp_path / "pl_only_parsed"
    p_a = _make_seq(501, 80)
    p_b = _make_seq(502, 80)
    p_a_hom = p_a[:72] + _make_seq(503, 8)
    rows = [
        _make_meta(
            "tpl_train",
            release_date="2020-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(500, 80)},
                {"id": "X", "mol_type": MolType.LIGAND, "ccd": "DR1", "heavy_atoms": 20},
            ],
            contacts=[("A", "X", 10)],
        ),
        _make_meta(
            "epl_multi_hi",
            release_date="2022-01-01",
            resolution=1.5,
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": p_a},
                {"id": "B", "mol_type": MolType.PROTEIN, "seq": p_b},
                {"id": "D1", "mol_type": MolType.LIGAND, "ccd": "DR2", "heavy_atoms": 20},
                {"id": "D2", "mol_type": MolType.LIGAND, "ccd": "DR3", "heavy_atoms": 20},
            ],
            contacts=[("A", "D1", 18), ("B", "D1", 7), ("B", "D2", 12)],
        ),
        # Shares winning (p_a cluster, DR2) dedup key with worse resolution -> deduplicated out.
        _make_meta(
            "epl_multi_lo",
            release_date="2022-01-02",
            resolution=3.0,
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": p_a_hom},
                {"id": "D1", "mol_type": MolType.LIGAND, "ccd": "DR2", "heavy_atoms": 20},
            ],
            contacts=[("A", "D1", 15)],
        ),
    ]
    _write_meta_parquet(parsed_dir / "meta-00000.parquet", rows)

    summary = run_cluster_and_split(
        parsed_dir, ccd_path, tmp_path / "pl_only_split", mmseqs=fake_mmseqs
    )
    assert summary["reverse_screen_leaked"] == 0
    by_id = {
        r["id"]: r
        for r in pq.read_table(tmp_path / "pl_only_split" / "assignments.parquet").to_pylist()
    }
    assert "epl_multi_hi" in by_id
    assert "epl_multi_lo" not in by_id
    assert by_id["epl_multi_hi"]["cohort"] == "test_prot_ligand"
    assert by_id["epl_multi_hi"]["scored_ligand_chains"] == ["D1", "D2"]


def test_masked_ambiguous_sequences_do_not_match(tmp_path: Path, fake_mmseqs: str) -> None:
    # Short query poly-X / poly-N and short target poly-X / poly-N must never hit substring paths.
    assert not find_homologous_hits(
        {"qx": "X" * 10},
        {"tx": "X" * 20},
        tmp_path / "poly_x_q",
        min_seq_id=0.40,
        dbtype=1,
        min_len_mmseqs=15,
        mmseqs=fake_mmseqs,
    )
    assert not find_homologous_hits(
        {"qx": "X" * 20},
        {"tx": "X" * 10},
        tmp_path / "poly_x_t",
        min_seq_id=0.40,
        dbtype=1,
        min_len_mmseqs=15,
        mmseqs=fake_mmseqs,
    )
    assert not find_homologous_hits(
        {"qn": "N" * 10},
        {"tn": "N" * 20},
        tmp_path / "poly_n_q",
        min_seq_id=0.80,
        dbtype=2,
        min_len_mmseqs=20,
        mmseqs=fake_mmseqs,
    )
    assert not find_homologous_hits(
        {"qn": "N" * 35},
        {"tn": "N" * 18},
        tmp_path / "poly_n_t",
        min_seq_id=0.80,
        dbtype=2,
        min_len_mmseqs=20,
        mmseqs=fake_mmseqs,
    )

    # Coverage rounding in _search_short_targets_python: 15 * 0.5 = 7.5 -> ceil is 8 (not 7).
    pep7 = "ACDEFGH"
    pep8 = "ACDEFGHI"
    q15 = f"{pep8}KLMNPQR"
    assert not find_homologous_hits(
        {"q15": q15},
        {"t7": pep7},
        tmp_path / "cov_7",
        min_seq_id=0.40,
        dbtype=1,
        min_len_mmseqs=15,
        mmseqs=fake_mmseqs,
    )
    hits_8 = find_homologous_hits(
        {"q15": q15},
        {"t8": pep8},
        tmp_path / "cov_8",
        min_seq_id=0.40,
        dbtype=1,
        min_len_mmseqs=15,
        mmseqs=fake_mmseqs,
    )
    assert hits_8.get("q15") == {"t8"}

    # 1-indel short target inside a 16-aa query (len 10 >= ceil(8), 1 deletion -> 1 edit <= 2).
    indel_hits = find_homologous_hits(
        {"q16": "WWWWACDEFGHIKLWW"},
        {"t10_del": "ACDEFGHIKM"},
        tmp_path / "short_t_indel",
        min_seq_id=0.80,
        dbtype=1,
        min_len_mmseqs=15,
        mmseqs=fake_mmseqs,
    )
    assert indel_hits.get("q16") == {"t10_del"}


def test_short_sequence_ambiguity_and_coverage_short_circuits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aas = "ACDEFGHIKLMNPQRSTVWY"
    prot_targets = [f"{'X' * 12}FG{aas[i]}MM" for i in range(20)]
    nuc_targets = [f"{'N' * 12}NNNA{'ACGT'[i // 4]}{'ACGT'[i % 4]}A" for i in range(16)] + [
        f"{'N' * 12}UUUA{'ACGT'[i]}G" for i in range(4)
    ]

    orig_short_match = clustering._short_query_matches_target
    short_match_calls: list[tuple[str, str]] = []

    def spy_short_match(
        q: str,
        t: str,
        *,
        min_seq_id: float,
        ambig: str,
        seed_positions: Any = (),
    ) -> bool:
        short_match_calls.append((q, t))
        return orig_short_match(
            q,
            t,
            min_seq_id=min_seq_id,
            ambig=ambig,
            seed_positions=seed_positions,
        )

    orig_build_kmer = clustering._build_kmer_index
    built_ks: list[int] = []

    def spy_build_kmer(targets: Any, k: int) -> dict[str, list[tuple[int, int]]]:
        built_ks.append(k)
        return orig_build_kmer(targets, k)

    orig_ungapped = clustering._ungapped_matches
    ungapped_calls: list[tuple[str, str]] = []

    def spy_ungapped(q: str, t: str, t_start: int, ambig: str) -> int:
        ungapped_calls.append((q, t))
        return orig_ungapped(q, t, t_start, ambig)

    monkeypatch.setattr(clustering, "_short_query_matches_target", spy_short_match)
    monkeypatch.setattr(clustering, "_build_kmer_index", spy_build_kmer)
    monkeypatch.setattr(clustering, "_ungapped_matches", spy_ungapped)

    # 1. Impossible queries (non_ambig < min_matches) never invoke _short_query_matches_target.
    assert (
        clustering._search_short_queries_python(
            ["XXXXXX", "XXAXX"], prot_targets, min_seq_id=0.40, dbtype=1
        )
        == []
    )
    assert (
        clustering._search_short_queries_python(
            ["XXXXXX", "XXAXX"], prot_targets[:4], min_seq_id=0.40, dbtype=1
        )
        == []
    )
    assert (
        clustering._search_short_queries_python(
            ["AXBXCXDXFG"], prot_targets, min_seq_id=0.70, dbtype=1
        )
        == []
    )
    assert (
        clustering._search_short_queries_python(
            ["NNNNNNNA"], nuc_targets, min_seq_id=0.80, dbtype=2
        )
        == []
    )
    assert short_match_calls == []
    assert built_ks == []

    # 2. Boundary queries (non_ambig == min_matches) match identically across <16 and >=16
    # targets for both ungapped (10-aa substring) and semi-global (8-aa gapped substring), and
    # kmer_indices is never built/queried for chunks containing 'X'.
    ungapped_target = "MMAYBYCYDEFGMM"
    gapped_target = "MMACBCDEFGMM"
    decoy_x_chunk_target = "MMMMMAXBXCXMMMM"
    fillers = [f"WWWW{aas[i]}WWWW" for i in range(18)]

    small_70 = [ungapped_target, gapped_target, decoy_x_chunk_target, *fillers[:2]]
    large_70 = [ungapped_target, gapped_target, decoy_x_chunk_target, *fillers]
    expected_70 = {("AXBXCXDEFG", ungapped_target), ("AXBXCXDEFG", gapped_target)}

    short_match_calls.clear()
    built_ks.clear()
    hits_small_70 = clustering._search_short_queries_python(
        ["AXBXCXDEFG"], small_70, min_seq_id=0.70, dbtype=1
    )
    assert set(hits_small_70) == expected_70
    assert built_ks == []

    short_match_calls.clear()
    built_ks.clear()
    hits_large_70 = clustering._search_short_queries_python(
        ["AXBXCXDEFG"], large_70, min_seq_id=0.70, dbtype=1
    )
    assert set(hits_large_70) == expected_70
    assert built_ks == [2]
    assert all(t != decoy_x_chunk_target for _, t in short_match_calls)

    small_40 = ["MMACDFMM", *fillers[:2]]
    large_40 = ["MMACDFMM", *fillers]
    assert clustering._search_short_queries_python(
        ["XXACDX"], small_40, min_seq_id=0.40, dbtype=1
    ) == [("XXACDX", "MMACDFMM")]
    assert clustering._search_short_queries_python(
        ["XXACDX"], large_40, min_seq_id=0.40, dbtype=1
    ) == [("XXACDX", "MMACDFMM")]

    # 3. _search_short_targets_python skips X-heavy short targets and over-long queries
    # (ceil(len(q) * 0.5 - 1e-9) > max_valid_lt) without calling _ungapped_matches, while still
    # matching the boundary 8-aa short target "ACDEFXXX" inside 15-aa "WWWWACDEFGGWWWW".
    ungapped_calls.clear()
    assert (
        clustering._search_short_targets_python(
            ["WWWWXXXXXXWWWWW", "WWWWXXAXXWWWWWW"],
            ["XXXXXX", "XXAXX"],
            min_seq_id=0.40,
            dbtype=1,
        )
        == []
    )
    assert ungapped_calls == []

    assert (
        clustering._search_short_targets_python(
            ["W" * 17],
            ["XXXXXX", "XXAXX", "ACDEFXXX"],
            min_seq_id=0.40,
            dbtype=1,
        )
        == []
    )
    assert ungapped_calls == []

    target_hits = clustering._search_short_targets_python(
        ["WWWWACDEFGGWWWW", "W" * 17],
        ["XXXXXX", "XXAXX", "ACDEFXXX"],
        min_seq_id=0.40,
        dbtype=1,
    )
    assert target_hits == [("WWWWACDEFGGWWWW", "ACDEFXXX")]
    assert ungapped_calls
    assert all(q == "ACDEFXXX" and t == "WWWWACDEFGGWWWW" for q, t in ungapped_calls)


def test_symmetric_reverse_screen_and_short_eval_targets_caught(
    tmp_path: Path, fake_mmseqs: str
) -> None:
    ccd_path = tmp_path / "ccd_index.parquet"
    _write_ccd_index(ccd_path, [("SO4", False, [1, 2])])

    # Short/sub-50% train segments embedded inside longer eval chains must pass reverse screen.
    p6 = "ACDEFG"
    r6 = "AUGCAU"
    d120 = _make_seq(600, 120)
    eval_mono60 = f"{_make_seq(601, 25)}{p6}{_make_seq(602, 29)}"
    eval_mono300 = f"{_make_seq(603, 90)}{d120}{_make_seq(604, 90)}"
    eval_rna40 = f"{_make_seq(605, 17, alphabet='ACGU')}{r6}{_make_seq(606, 17, alphabet='ACGU')}"

    # Short eval targets embedded in long distillation candidates must be caught.
    eval_pep_ag10 = "MNPQRSTVWY"
    eval_oligo8 = "GCUAUGCG"
    eval_mono_dom60 = _make_seq(610, 60)

    parsed_dir = tmp_path / "sym_parsed"
    split_dir = tmp_path / "sym_split"
    rows = [
        _make_meta(
            "tr_p6",
            release_date="2020-01-01",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": p6}],
        ),
        _make_meta(
            "tr_r6",
            release_date="2020-01-02",
            chains=[{"id": "R", "mol_type": MolType.RNA, "seq": r6}],
        ),
        _make_meta(
            "tr_d120",
            release_date="2020-01-03",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": d120}],
        ),
        _make_meta(
            "ev_mono60",
            release_date="2022-01-01",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": eval_mono60}],
        ),
        _make_meta(
            "ev_mono300",
            release_date="2022-01-02",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": eval_mono300}],
        ),
        _make_meta(
            "ev_mono_dom",
            release_date="2022-01-03",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": eval_mono_dom60}],
        ),
        _make_meta(
            "ev_rna40",
            release_date="2022-01-04",
            chains=[{"id": "R", "mol_type": MolType.RNA, "seq": eval_rna40}],
        ),
        _make_meta(
            "ev_oligo8",
            release_date="2022-01-05",
            chains=[{"id": "R", "mol_type": MolType.RNA, "seq": eval_oligo8}],
        ),
        _make_meta(
            "ev_ab_pep10",
            release_date="2022-01-06",
            chains=[
                {
                    "id": "H",
                    "mol_type": MolType.PROTEIN,
                    "seq": _make_vh_with_cdrh3(620, "CARDAAYY"),
                },
                {"id": "G", "mol_type": MolType.PROTEIN, "seq": eval_pep_ag10},
            ],
            contacts=[("H", "G", 8)],
            is_sabdab=True,
            sabdab_pairs=[("H", "", "G", "CARDAAYY")],
        ),
    ]
    _write_meta_parquet(parsed_dir / "meta-00000.parquet", rows)

    summary = run_cluster_and_split(parsed_dir, ccd_path, split_dir, mmseqs=fake_mmseqs)
    assert summary["reverse_screen_leaked"] == 0

    cand_path = tmp_path / "long_distill.parquet"
    cand_rows = [
        _make_meta(
            "distill_ag10",
            release_date="2023-01-01",
            chains=[
                {
                    "id": "A",
                    "mol_type": MolType.PROTEIN,
                    "seq": f"{_make_seq(630, 245)}{eval_pep_ag10}{_make_seq(631, 245)}",
                }
            ],
        ),
        _make_meta(
            "distill_oligo8",
            release_date="2023-01-01",
            chains=[
                {
                    "id": "R",
                    "mol_type": MolType.RNA,
                    "seq": (
                        f"{_make_seq(632, 246, alphabet='ACGU')}{eval_oligo8}"
                        f"{_make_seq(633, 246, alphabet='ACGU')}"
                    ),
                }
            ],
        ),
        _make_meta(
            "distill_dom60",
            release_date="2023-01-01",
            chains=[
                {
                    "id": "A",
                    "mol_type": MolType.PROTEIN,
                    "seq": f"{_make_seq(634, 220)}{eval_mono_dom60}{_make_seq(635, 220)}",
                }
            ],
        ),
        _make_meta(
            "distill_clean",
            release_date="2023-01-01",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(636, 120)}],
        ),
    ]
    _write_meta_parquet(cand_path, cand_rows)

    excluded = screen_against_eval_db(
        [cand_path],
        split_dir / "eval_screen_db",
        tmp_path / "sym_screen",
        ccd_index_path=ccd_path,
        mmseqs=fake_mmseqs,
    )
    assert excluded == {"distill_ag10", "distill_oligo8", "distill_dom60"}


def test_abag_forward_vh_fallback_and_transitive_glycan_keep_chains(
    tmp_path: Path, fake_mmseqs: str
) -> None:
    ccd_path = tmp_path / "ccd_index.parquet"
    _write_ccd_index(ccd_path, [("NAG", True, [1, 2]), ("SO4", False, [3, 4])])

    train_vh_no_h3 = _make_seq(700, 120)
    # >= 85% identity to train_vh_no_h3 while carrying a canonical parsed CDR-H3 motif.
    eval_vh_leaked = f"{train_vh_no_h3[:95]}CARZZQQFWGQG{train_vh_no_h3[107:]}"
    parsed_dir = tmp_path / "abag_fix_parsed"
    split_dir = tmp_path / "abag_fix_split"
    rows = [
        _make_meta(
            "tab_no_h3",
            release_date="2020-01-01",
            chains=[
                {"id": "H", "mol_type": MolType.PROTEIN, "seq": train_vh_no_h3},
                {"id": "G", "mol_type": MolType.PROTEIN, "seq": _make_seq(701, 90)},
            ],
            contacts=[("H", "G", 10)],
            is_sabdab=True,
            sabdab_pairs=[("H", "", "G", "")],
        ),
        _make_meta(
            "eab_leaked_vh",
            release_date="2022-01-01",
            chains=[
                {"id": "H", "mol_type": MolType.PROTEIN, "seq": eval_vh_leaked},
                {"id": "G", "mol_type": MolType.PROTEIN, "seq": _make_seq(702, 90)},
            ],
            contacts=[("H", "G", 10)],
            is_sabdab=True,
            sabdab_pairs=[("H", "", "G", "CARZZQQF")],
        ),
        _make_meta(
            "eab_glycan_tree",
            release_date="2022-01-02",
            chains=[
                {
                    "id": "H",
                    "mol_type": MolType.PROTEIN,
                    "seq": _make_vh_with_cdrh3(703, "CARDMMYY"),
                },
                {"id": "L", "mol_type": MolType.PROTEIN, "seq": _make_seq(704, 100)},
                {"id": "G", "mol_type": MolType.PROTEIN, "seq": _make_seq(705, 90)},
                {
                    "id": "N1",
                    "mol_type": MolType.LIGAND,
                    "ccd": "NAG",
                    "heavy_atoms": 14,
                    "is_saccharide": True,
                },
                {
                    "id": "N2",
                    "mol_type": MolType.LIGAND,
                    "ccd": "NAG",
                    "heavy_atoms": 14,
                    "is_saccharide": True,
                },
                {"id": "Z", "mol_type": MolType.PROTEIN, "seq": _make_seq(706, 70)},
                {"id": "Q", "mol_type": MolType.LIGAND, "ccd": "SO4", "heavy_atoms": 5},
            ],
            contacts=[
                ("H", "L", 20),
                ("H", "G", 12),
                ("G", "N1", 4),
                ("N1", "N2", 3),
                ("Z", "Q", 2),
            ],
            is_sabdab=True,
            sabdab_pairs=[("H", "L", "G", "CARDMMYY")],
        ),
    ]
    _write_meta_parquet(parsed_dir / "meta-00000.parquet", rows)

    summary = run_cluster_and_split(parsed_dir, ccd_path, split_dir, mmseqs=fake_mmseqs)
    assert summary["reverse_screen_leaked"] == 0
    by_id = {r["id"]: r for r in pq.read_table(split_dir / "assignments.parquet").to_pylist()}
    assert "eab_leaked_vh" not in by_id
    assert by_id["eab_glycan_tree"]["ab_ag_keep_chains"] == ["G", "H", "L", "N1", "N2"]


def test_eval_resolution_filter_and_carb_only_sabdab_rejection(
    tmp_path: Path, fake_mmseqs: str
) -> None:
    ccd_path = tmp_path / "ccd_index.parquet"
    _write_ccd_index(ccd_path, [("NAG", True, [1, 2])])

    parsed_dir = tmp_path / "res_parsed"
    split_dir = tmp_path / "res_split"
    rows = [
        _make_meta(
            "tx_train",
            release_date="2020-01-01",
            resolution=4.2,
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(800, 80)}],
        ),
        # 3.8 A X-ray post-cutoff -> excluded (> 3.5 A)
        _make_meta(
            "ex_xray_38",
            release_date="2022-01-01",
            resolution=3.8,
            method="X-RAY DIFFRACTION",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(801, 80)}],
        ),
        # 3.8 A cryo-EM post-cutoff -> accepted (<= 4.0 A)
        _make_meta(
            "ex_em_38",
            release_date="2022-01-02",
            resolution=3.8,
            method="ELECTRON MICROSCOPY",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(802, 80)}],
        ),
        # 4.2 A cryo-EM post-cutoff -> excluded (> 4.0 A)
        _make_meta(
            "ex_em_42",
            release_date="2022-01-03",
            resolution=4.2,
            method="ELECTRON MICROSCOPY",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(803, 80)}],
        ),
        # Missing resolution post-cutoff -> excluded
        _make_meta(
            "ex_null_res",
            release_date="2022-01-04",
            resolution=None,
            method="ELECTRON MICROSCOPY",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(804, 80)}],
        ),
        # Carbohydrate-only SAbDab antigen (NAG ligand) -> rejected from ab_ag & prot_prot
        _make_meta(
            "eab_carb_only",
            release_date="2022-01-05",
            resolution=2.0,
            chains=[
                {
                    "id": "H",
                    "mol_type": MolType.PROTEIN,
                    "seq": _make_vh_with_cdrh3(805, "CARGGFFY"),
                },
                {"id": "L", "mol_type": MolType.PROTEIN, "seq": _make_seq(806, 100)},
                {
                    "id": "N",
                    "mol_type": MolType.LIGAND,
                    "ccd": "NAG",
                    "heavy_atoms": 14,
                    "is_saccharide": True,
                },
            ],
            contacts=[("H", "L", 20), ("H", "N", 10)],
            is_sabdab=True,
            sabdab_pairs=[("H", "L", "N", "CARGGFFY")],
        ),
    ]
    _write_meta_parquet(parsed_dir / "meta-00000.parquet", rows)

    summary = run_cluster_and_split(parsed_dir, ccd_path, split_dir, mmseqs=fake_mmseqs)
    assert summary["skipped_eval_resolution"] == 3
    by_id = {r["id"]: r for r in pq.read_table(split_dir / "assignments.parquet").to_pylist()}
    assert "tx_train" in by_id
    assert "ex_em_38" in by_id
    assert "ex_xray_38" not in by_id
    assert "ex_em_42" not in by_id
    assert "ex_null_res" not in by_id
    assert "eab_carb_only" not in by_id


def test_na_u_to_t_normalization_and_search_type_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Short (< 10 nt) RNA and DNA oligos normalize U -> T and cluster together.
    short_clusters = cluster_sequences(
        {"rna_8": "AUGCAUGC", "dna_8": "ATGCATGC", "other": "GGGGGGGG"},
        tmp_path / "clu_short_na",
        min_seq_id=0.8,
        dbtype=2,
        min_len_mmseqs=10,
    )
    assert short_clusters["rna_8"] == short_clusters["dna_8"]
    assert short_clusters["other"] != short_clusters["rna_8"]

    # Capture mmseqs invocations and FASTA contents for both easy-cluster and easy-search.
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(mmseqs: str, args: list[str]) -> None:
        cmd = args[0]
        fastas: dict[str, str] = {}
        if cmd == "easy-cluster":
            fa = Path(args[1])
            fastas["input"] = fa.read_text(encoding="utf-8")
            prefix = Path(args[2])
            out = prefix.parent / f"{prefix.name}_cluster.tsv"
            ids = [
                line[1:].strip() for line in fastas["input"].splitlines() if line.startswith(">")
            ]
            out.write_text("".join(f"{ids[0]}\t{sid}\n" for sid in ids), encoding="utf-8")
        elif cmd == "easy-search":
            q_fa = Path(args[1])
            t_fa = Path(args[2])
            fastas["query"] = q_fa.read_text(encoding="utf-8")
            fastas["target"] = t_fa.read_text(encoding="utf-8")
            Path(args[3]).write_text("q0\tt0\t1.0\t1.0\n", encoding="utf-8")
        calls.append((list(args), fastas))

    monkeypatch.setattr("tools.fold_data.clustering.run_mmseqs_cmd", fake_run)

    rna_a = "AUGCAUGCAUGCAUGCAUGCAUGC"
    rna_b = "GGUUAAUUGGCCUUAAUUGGCCUU"
    cluster_sequences(
        {"a": rna_a, "b": rna_b},
        tmp_path / "clu_long_rna",
        min_seq_id=0.8,
        dbtype=2,
        min_len_mmseqs=10,
    )
    assert "U" not in calls[-1][1]["input"]
    assert "T" in calls[-1][1]["input"]

    find_homologous_hits(
        {"q": rna_a},
        {"t": rna_b},
        tmp_path / "search_long_rna",
        min_seq_id=0.8,
        dbtype=2,
        min_len_mmseqs=20,
    )
    na_args, na_fastas = calls[-1]
    assert "U" not in na_fastas["query"] and "T" in na_fastas["query"]
    assert "U" not in na_fastas["target"] and "T" in na_fastas["target"]
    st_idx = na_args.index("--search-type")
    assert na_args[st_idx + 1] == "3"

    find_homologous_hits(
        {"q": "M" * 20},
        {"t": "M" * 20},
        tmp_path / "search_prot",
        min_seq_id=0.4,
        dbtype=1,
        min_len_mmseqs=15,
    )
    assert "--search-type" not in calls[-1][0]


def test_screen_against_eval_db_short_circuits_and_exact_parity(
    tmp_path: Path, fake_mmseqs: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ccd_path = tmp_path / "ccd_index.parquet"
    fp_dr1 = _fp_from_bits(list(range(20)))
    _write_ccd_index(
        ccd_path,
        [
            ("DR1", False, list(range(20))),
            ("DR2", False, list(range(19)) + [100]),
            ("DR3", False, list(range(500, 520))),
            ("NAG", True, list(range(1200, 1210))),
            ("SO4", False, [1500, 1501]),
        ],
    )

    s_mono_eval = _make_seq(901, 60)
    s_ag_eval = _make_seq(902, 60)
    s_vh_eval = _make_seq(903, 90)
    s_d1_a = _make_seq(904, 60)
    s_d1_b = _make_seq(905, 60)
    s_t1_x = _make_seq(906, 60)
    s_t1_y = _make_seq(907, 60)
    s_t1_z = _make_seq(908, 60)
    s_pl_eval = _make_seq(909, 80)

    db_dir = tmp_path / "eval_screen_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    (db_dir / "monomer_40.fasta").write_text(f">mono1:A\n{s_mono_eval}\n", encoding="utf-8")
    (db_dir / "abag_antigens_70.fasta").write_text(f">abag1:G\n{s_ag_eval}\n", encoding="utf-8")
    (db_dir / "abag_cdrh3_85.tsv").write_text(
        f"eval_id\tkind\tsequence\nabag1\tvh\t{s_vh_eval}\n", encoding="utf-8"
    )
    (db_dir / "prot_prot_interfaces.json").write_text(
        json.dumps(
            {
                "chains": {
                    "d1:A": s_d1_a,
                    "d1:B": s_d1_b,
                    "t1:X": s_t1_x,
                    "t1:Y": s_t1_y,
                    "t1:Z": s_t1_z,
                },
                "unseen_chain_ids": ["d1:A", "t1:X"],
                "interfaces": [["d1:A", "d1:B"], ["t1:X", "t1:Y"], ["t1:Y", "t1:Z"]],
            }
        ),
        encoding="utf-8",
    )
    pl_table = pa.Table.from_pylist(
        [
            {
                "eval_id": "pl1",
                "chain_id": "A",
                "protein_seq": s_pl_eval,
                "ligand_ccd": "DR1",
                "fp_bytes": fp_dr1,
            }
        ],
        schema=_PROT_LIGAND_SCREEN_SCHEMA,
    )
    pq.write_table(pl_table, db_dir / "prot_ligand_pairs.parquet")

    calls: list[tuple[str, set[str], set[str]]] = []
    orig_find = splits.find_homologous_hits

    def spy_find(
        query_seqs: Any,
        target_seqs: Any,
        workdir: Path,
        **kwargs: Any,
    ) -> dict[str, set[str]]:
        calls.append((workdir.name, set(query_seqs), set(target_seqs)))
        return orig_find(query_seqs, target_seqs, workdir, **kwargs)

    monkeypatch.setattr(splits, "find_homologous_hits", spy_find)

    # Case A: monomers + saccharide/SO4/<5-contact ligands + non-contacting dimer + disconnected
    # trimer chain + dimer with only "d1:B".
    cand_a_path = tmp_path / "cand_a.parquet"
    cand_a_rows = [
        _make_meta(
            "a_mono",
            release_date="2023-01-01",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(920, 60)}],
        ),
        _make_meta(
            "a_mono_excl",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_mono_eval},
                {"id": "L", "mol_type": MolType.LIGAND, "ccd": "DR2", "heavy_atoms": 20},
            ],
            contacts=[("A", "L", 12)],
        ),
        _make_meta(
            "a_nag",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(921, 60)},
                {
                    "id": "S",
                    "mol_type": MolType.LIGAND,
                    "ccd": "NAG",
                    "heavy_atoms": 14,
                    "is_saccharide": True,
                },
            ],
            contacts=[("A", "S", 12)],
        ),
        _make_meta(
            "a_so4",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(922, 60)},
                {"id": "Q", "mol_type": MolType.LIGAND, "ccd": "SO4", "heavy_atoms": 5},
            ],
            contacts=[("A", "Q", 12)],
        ),
        _make_meta(
            "a_low_lig",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(923, 60)},
                {"id": "L", "mol_type": MolType.LIGAND, "ccd": "DR2", "heavy_atoms": 20},
            ],
            contacts=[("A", "L", 4)],
        ),
        _make_meta(
            "a_noncontact_dimer",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(924, 60)},
                {"id": "B", "mol_type": MolType.PROTEIN, "seq": _make_seq(925, 60)},
            ],
            contacts=[("A", "B", 4)],
        ),
        _make_meta(
            "a_trimer_disc",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": _make_seq(926, 60)},
                {"id": "B", "mol_type": MolType.PROTEIN, "seq": _make_seq(927, 60)},
                {"id": "C", "mol_type": MolType.PROTEIN, "seq": _make_seq(928, 60)},
            ],
            contacts=[("A", "B", 10), ("A", "C", 2)],
        ),
        _make_meta(
            "a_d1b_dimer",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_d1_b},
                {"id": "B", "mol_type": MolType.PROTEIN, "seq": _make_seq(929, 60)},
            ],
            contacts=[("A", "B", 10)],
        ),
    ]
    _write_meta_parquet(cand_a_path, cand_a_rows)

    excluded_a = screen_against_eval_db(
        [cand_a_path],
        db_dir,
        tmp_path / "screen_a",
        ccd_index_path=ccd_path,
        mmseqs=fake_mmseqs,
    )
    assert excluded_a == {"a_mono_excl"}

    calls_a = {name: (q, t) for name, q, t in calls}
    assert "prot_ligand_40" not in calls_a
    assert "prot_prot_iface_40" in calls_a
    iface_q, iface_t = calls_a["prot_prot_iface_40"]
    assert iface_q == {"t1:Y", "t1:Z"}
    assert "d1:B" not in iface_q
    assert iface_t == {
        "a_trimer_disc\x1fA",
        "a_trimer_disc\x1fB",
        "a_d1b_dimer\x1fA",
        "a_d1b_dimer\x1fB",
    }
    for stage_name in ("abag_ag_70", "abag_vh_85", "prot_prot_unseen_40"):
        assert stage_name in calls_a
        assert "a_mono_excl\x1fA" not in calls_a[stage_name][1]

    # Case B: full mixed batch parity checks.
    calls.clear()
    cand_b_path = tmp_path / "cand_b.parquet"
    cand_b_rows = [
        _make_meta(
            "b_mono_d1a",
            release_date="2023-01-01",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": s_d1_a}],
        ),
        _make_meta(
            "b_mono_d1b",
            release_date="2023-01-01",
            chains=[{"id": "A", "mol_type": MolType.PROTEIN, "seq": s_d1_b}],
        ),
        _make_meta(
            "b_dimer_ty_tz_contact",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_t1_y},
                {"id": "B", "mol_type": MolType.PROTEIN, "seq": s_t1_z},
            ],
            contacts=[("A", "B", 10)],
        ),
        _make_meta(
            "b_dimer_ty_tz_nocontact",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_t1_y},
                {"id": "B", "mol_type": MolType.PROTEIN, "seq": s_t1_z},
            ],
            contacts=[("A", "B", 4)],
        ),
        _make_meta(
            "b_pl_dr2",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_pl_eval},
                {"id": "L", "mol_type": MolType.LIGAND, "ccd": "DR2", "heavy_atoms": 20},
            ],
            contacts=[("A", "L", 10)],
        ),
        _make_meta(
            "b_pl_dr3",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_pl_eval},
                {"id": "L", "mol_type": MolType.LIGAND, "ccd": "DR3", "heavy_atoms": 20},
            ],
            contacts=[("A", "L", 10)],
        ),
        _make_meta(
            "b_pl_dr2_low",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_pl_eval},
                {"id": "L", "mol_type": MolType.LIGAND, "ccd": "DR2", "heavy_atoms": 20},
            ],
            contacts=[("A", "L", 4)],
        ),
        _make_meta(
            "b_pl_so4",
            release_date="2023-01-01",
            chains=[
                {"id": "A", "mol_type": MolType.PROTEIN, "seq": s_pl_eval},
                {"id": "Q", "mol_type": MolType.LIGAND, "ccd": "SO4", "heavy_atoms": 5},
            ],
            contacts=[("A", "Q", 12)],
        ),
    ]
    _write_meta_parquet(cand_b_path, cand_b_rows)

    excluded_b = screen_against_eval_db(
        [cand_b_path],
        db_dir,
        tmp_path / "screen_b",
        ccd_index_path=ccd_path,
        mmseqs=fake_mmseqs,
    )
    assert excluded_b == {"b_mono_d1a", "b_dimer_ty_tz_contact", "b_pl_dr2"}
    calls_b = {name: (q, t) for name, q, t in calls}
    assert calls_b["prot_ligand_40"][1] == {"b_pl_dr2\x1fA", "b_pl_dr3\x1fA"}
