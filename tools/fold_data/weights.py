"""AF3-style unique-entity and unique-interface inverse-cluster sampling weights."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from oplm.fold.data.vocab import MolType

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def _alpha_for_mol_type(
    mol_type: int,
    *,
    alpha_protein: float,
    alpha_na: float,
    alpha_ligand: float,
) -> float:
    if mol_type == int(MolType.PROTEIN):
        return alpha_protein
    if mol_type in (int(MolType.DNA), int(MolType.RNA)):
        return alpha_na
    return alpha_ligand


def compute_af3_sampling_weights(
    train_metas: Sequence[Mapping[str, Any]],
    entity_clusters: Mapping[tuple[int, str], str],
    *,
    alpha_protein: float = 0.5,
    alpha_na: float = 3.0,
    alpha_ligand: float = 1.0,
    alpha_interface: float = 2.0,
    clip_quantile: float = 0.99,
) -> dict[str, float]:
    """Compute AF3 inverse-cluster sampling weights over unique entities and interfaces.

    Each assembly contributes at most once to the cluster frequency of any entity cluster or
    unordered contacting interface cluster it contains, preventing homomeric stoichiometry from
    inflating weights. Raw weights are clipped at ``clip_quantile`` and divided by that quantile
    so every returned weight lies in ``(0, 1]``.
    """
    if not (0.0 < clip_quantile <= 1.0):
        raise ValueError(f"clip_quantile must be in (0, 1]; got {clip_quantile}")
    if not train_metas:
        return {}

    entity_freq: Counter[tuple[int, str]] = Counter()
    iface_freq: Counter[tuple[tuple[int, str], tuple[int, str]]] = Counter()
    per_assembly: list[
        tuple[str, set[tuple[int, str]], set[tuple[tuple[int, str], tuple[int, str]]]]
    ] = []

    for meta in train_metas:
        aid = str(meta["id"])
        chain_ids = meta["chain_ids"]
        chain_mol_types = meta["chain_mol_types"]
        chain_entity_keys = meta["chain_entity_keys"]

        chain_cluster: dict[str, tuple[int, str]] = {}
        uniq_entities: set[tuple[int, str]] = set()
        for cid, mt_raw, ek_raw in zip(chain_ids, chain_mol_types, chain_entity_keys, strict=True):
            mt = int(mt_raw)
            ek = str(ek_raw)
            clu_id = entity_clusters.get((mt, ek), ek)
            token = (mt, clu_id)
            chain_cluster[str(cid)] = token
            uniq_entities.add(token)

        uniq_ifaces: set[tuple[tuple[int, str], tuple[int, str]]] = set()
        for a, b, n in zip(
            meta["contacting_pairs_a"],
            meta["contacting_pairs_b"],
            meta["contacting_pairs_n"],
            strict=True,
        ):
            if int(n) <= 0:
                continue
            ca = chain_cluster.get(str(a))
            cb = chain_cluster.get(str(b))
            if ca is None or cb is None:
                continue
            pair = (ca, cb) if ca <= cb else (cb, ca)
            uniq_ifaces.add(pair)

        for ec in uniq_entities:
            entity_freq[ec] += 1
        for ic in uniq_ifaces:
            iface_freq[ic] += 1
        per_assembly.append((aid, uniq_entities, uniq_ifaces))

    raw_weights: dict[str, float] = {}
    for aid, uniq_entities, uniq_ifaces in per_assembly:
        w = 0.0
        for ec in uniq_entities:
            alpha = _alpha_for_mol_type(
                ec[0],
                alpha_protein=alpha_protein,
                alpha_na=alpha_na,
                alpha_ligand=alpha_ligand,
            )
            w += alpha / entity_freq[ec]
        for ic in uniq_ifaces:
            w += alpha_interface / iface_freq[ic]
        raw_weights[aid] = w

    vals = np.asarray(list(raw_weights.values()), dtype=np.float64)
    p_clip = float(np.quantile(vals, clip_quantile)) if vals.size >= 2 else float(vals[0])
    if p_clip <= 0.0:
        max_val = float(vals.max())
        if max_val <= 0.0:
            return {aid: 1.0 for aid in raw_weights}
        p_clip = max_val

    return {aid: float(min(w, p_clip) / p_clip) for aid, w in raw_weights.items()}
