"""Offline simulated-MSA coevolution (MI+APC, mfDCA+APC) and contact recovery evaluation."""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import math
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from oplm.data.structure.loader import load_structures
from oplm.eval.metrics.contact import (
    apply_apc,
    compute_contact_map,
    contact_positions_valid,
)
from oplm.eval.metrics.ranking import spearman_corr
from oplm.model.evo_modules import EVO_AA_ORDER

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from oplm.data.structure.loader import StructureData

__all__ = [
    "COEVOLUTION_METRIC_KEYS",
    "compute_mfdca_apc",
    "compute_mi_apc",
    "compute_sequence_weights",
    "evaluate_msa_coevolution",
    "load_contact_truth",
    "main",
    "score_contact_recovery",
    "summarize_coevolution_records",
]

_NUM_AA = 20
_GAP_IDX = 20
_NUM_STATES = 21
_AA_TO_IDX: dict[str, int] = {aa: idx for idx, aa in enumerate(EVO_AA_ORDER)}
_SUBSAMPLE_SEED = 0
_MSA_SUFFIXES = (".a3m.gz", ".fasta.gz", ".fa.gz", ".a3m", ".fasta", ".fa")
_STRUCTURE_SUFFIXES = (".pdb", ".cif", ".ent", ".mmcif")
_CONTACT_SUFFIXES = (*_STRUCTURE_SUFFIXES, ".npz", ".npy")

COEVOLUTION_METRIC_KEYS: tuple[str, ...] = (
    "neff_sim",
    "neff_real",
    "mi_vs_real_spearman",
    "dca_vs_real_spearman",
    "mi_vs_real_top_L_overlap",
    "dca_vs_real_top_L_overlap",
    "mi_p_at_L",
    "mi_p_at_L_2",
    "mi_p_at_L_5",
    "dca_p_at_L",
    "dca_p_at_L_2",
    "dca_p_at_L_5",
    "real_dca_p_at_L",
    "real_dca_p_at_L_2",
    "real_dca_p_at_L_5",
    "dca_contact_recovery_ratio",
)


def _encode_msa(msa: Sequence[str], *, max_seqs: int = 2048) -> np.ndarray:
    """Encode aligned equal-length sequences to ``(N, L)`` int8 over 21 states.

    Canonical amino acids in ``EVO_AA_ORDER`` map to ``0..19``; gaps (``-``, ``.``)
    and any unknown symbols map to ``20``. When ``len(msa) > max_seqs``, rows are
    deterministically subsampled while always retaining row ``0``.
    """
    if not msa:
        raise ValueError("MSA must be non-empty.")
    if max_seqs < 1:
        raise ValueError(f"max_seqs must be >= 1; got {max_seqs}.")

    width = len(msa[0])
    for idx, seq in enumerate(msa):
        if len(seq) != width:
            raise ValueError(
                "MSA sequences must have equal length; "
                f"row 0 has {width}, row {idx} has {len(seq)}."
            )

    if len(msa) > max_seqs:
        if max_seqs == 1:
            selected = [msa[0]]
        else:
            rng = np.random.default_rng(_SUBSAMPLE_SEED)
            chosen = rng.choice(len(msa) - 1, size=max_seqs - 1, replace=False) + 1
            chosen.sort()
            selected = [msa[0], *(msa[int(i)] for i in chosen)]
    else:
        selected = list(msa)

    lut = np.full(256, _GAP_IDX, dtype=np.int8)
    for aa, idx in _AA_TO_IDX.items():
        lut[ord(aa)] = idx
        lut[ord(aa.lower())] = idx

    encoded = np.empty((len(selected), width), dtype=np.int8)
    for row_idx, seq in enumerate(selected):
        encoded[row_idx] = lut[np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)]
    return encoded


def _one_hot_flat(msa_int: np.ndarray, *, num_states: int = _NUM_STATES) -> np.ndarray:
    """Return ``(N, L * num_states)`` float64 one-hot encoding (states >= num_states ignored)."""
    n_seqs, width = msa_int.shape
    out = np.zeros((n_seqs, width * num_states), dtype=np.float64)
    col_offsets = (np.arange(width, dtype=np.int64) * num_states)[None, :]
    valid = (msa_int >= 0) & (msa_int < num_states)
    rows = np.broadcast_to(np.arange(n_seqs, dtype=np.int64)[:, None], (n_seqs, width))
    out[rows[valid], col_offsets.repeat(n_seqs, axis=0)[valid] + msa_int[valid]] = 1.0
    return out


def compute_sequence_weights(
    msa_int: np.ndarray, *, theta: float = 0.8
) -> tuple[np.ndarray, float]:
    """Compute sequence-identity cluster weights and effective sequence depth ``M_eff``.

    Each sequence receives weight ``w_s = 1 / sum_{s'} 1[id(s, s') >= theta]``, where
    ``id(s, s')`` is the fraction of matching columns over all ``L`` positions.

    Args:
        msa_int: Integer-encoded MSA array of shape ``(N, L)``.
        theta: Fractional sequence-identity clustering threshold in ``(0, 1]``.

    Returns:
        Tuple ``(weights, meff)`` with ``weights`` of shape ``(N,)`` and scalar ``meff``.

    Raises:
        ValueError: If ``msa_int`` is not 2-D, is empty, or ``theta`` is outside ``(0, 1]``.
    """
    if msa_int.ndim != 2 or msa_int.shape[0] == 0:
        raise ValueError(f"msa_int must be a non-empty 2-D array; got shape {msa_int.shape}.")
    if not 0.0 < theta <= 1.0:
        raise ValueError(f"theta must be in (0, 1]; got {theta}.")

    n_seqs, width = msa_int.shape
    if width == 0:
        weights = np.ones(n_seqs, dtype=np.float64)
        return weights, float(n_seqs)

    # Compare in bounded row chunks to avoid O(N^2 * L) allocations.
    chunk_size = max(1, 16_000_000 // max(1, n_seqs * width))
    threshold = theta * width
    neighbors = np.empty(n_seqs, dtype=np.float64)
    for start in range(0, n_seqs, chunk_size):
        stop = min(start + chunk_size, n_seqs)
        matches = (msa_int[start:stop, None, :] == msa_int[None, :, :]).sum(axis=-1)
        neighbors[start:stop] = (matches >= threshold).sum(axis=-1)

    weights = 1.0 / np.maximum(neighbors, 1.0)
    return weights, float(weights.sum())


def compute_mi_apc(
    msa: Sequence[str],
    *,
    theta: float = 0.8,
    pseudocount: float = 1.0,
    max_seqs: int = 2048,
) -> tuple[np.ndarray, float]:
    """Compute weighted Mutual Information with Average Product Correction (MI+APC).

    Frequencies are estimated over 21 states (20 canonical amino acids plus gap/other)
    with a uniform Laplace pseudocount ``alpha = pseudocount``.

    Args:
        msa: Non-empty sequence of aligned equal-length strings.
        theta: Sequence-identity threshold for cluster reweighting.
        pseudocount: Non-negative uniform Laplace pseudocount.
        max_seqs: Deterministic row cap (retaining row ``0``).

    Returns:
        Tuple ``(score_matrix, meff)`` where ``score_matrix`` has shape ``(L, L)``.
    """
    if pseudocount < 0.0:
        raise ValueError(f"pseudocount must be >= 0; got {pseudocount}.")

    msa_int = _encode_msa(msa, max_seqs=max_seqs)
    width = msa_int.shape[1]
    weights, meff = compute_sequence_weights(msa_int, theta=theta)
    if width == 0:
        return np.zeros((0, 0), dtype=np.float64), meff

    x = _one_hot_flat(msa_int, num_states=_NUM_STATES)
    xw = x * weights[:, None]

    denom = meff + pseudocount
    single_counts = xw.sum(axis=0).reshape(width, _NUM_STATES)
    fi = (single_counts + pseudocount / _NUM_STATES) / denom

    mi = np.zeros((width, width), dtype=np.float64)
    # Chunk along residue axis i so peak memory stays O(chunk * L * 21^2) instead of O((21L)^2).
    chunk_i = max(1, min(width, 64))
    q_sq = float(_NUM_STATES * _NUM_STATES)
    pseudo_pair = pseudocount / q_sq

    for i_start in range(0, width, chunk_i):
        i_stop = min(i_start + chunk_i, width)
        c_len = i_stop - i_start
        xw_chunk = xw[:, i_start * _NUM_STATES : i_stop * _NUM_STATES]
        pair_counts = (xw_chunk.T @ x).reshape(c_len, _NUM_STATES, width, _NUM_STATES)
        fij = (pair_counts + pseudo_pair) / denom
        fi_fj = fi[i_start:i_stop, :, None, None] * fi[None, None, :, :]

        valid = (fij > 0.0) & (fi_fj > 0.0)
        term = np.zeros_like(fij)
        term[valid] = fij[valid] * np.log(fij[valid] / fi_fj[valid])
        mi[i_start:i_stop, :] = term.sum(axis=(1, 3))

    np.fill_diagonal(mi, 0.0)
    mi_apc = apply_apc(torch.from_numpy(mi))
    mi_apc = 0.5 * (mi_apc + mi_apc.T)
    return mi_apc.numpy().astype(np.float64, copy=False), meff


def compute_mfdca_apc(
    msa: Sequence[str],
    *,
    theta: float = 0.8,
    pseudocount_ratio: float = 0.5,
    max_seqs: int = 2048,
    ridge: float = 1e-4,
    device: torch.device | None = None,
) -> tuple[np.ndarray, float]:
    """Compute mean-field Direct Coupling Analysis with Ising gauge and APC (mfDCA+APC).

    Follows Morcos et al. (2011): pseudocount-mixed empirical frequencies, inversion
    of the ``(20L, 20L)`` connected covariance matrix ``C + ridge * I``, zero-sum
    (Ising) gauge over ``21 x 21`` blocks (gap row/col zeroed), Frobenius norm over
    the ``20 x 20`` amino-acid sub-block, diagonal zeroing, APC, and symmetrization.

    Args:
        msa: Non-empty sequence of aligned equal-length strings.
        theta: Sequence-identity threshold for cluster reweighting.
        pseudocount_ratio: Mixing coefficient ``lambda`` in ``[0, 1]``.
        max_seqs: Deterministic row cap (retaining row ``0``).
        ridge: Non-negative diagonal ridge added to ``C`` before inversion.
        device: Optional torch device override (defaults to CUDA when available).

    Returns:
        Tuple ``(score_matrix, meff)`` where ``score_matrix`` has shape ``(L, L)``.
    """
    if not 0.0 <= pseudocount_ratio <= 1.0:
        raise ValueError(f"pseudocount_ratio must be in [0, 1]; got {pseudocount_ratio}.")
    if ridge < 0.0:
        raise ValueError(f"ridge must be >= 0; got {ridge}.")

    msa_int = _encode_msa(msa, max_seqs=max_seqs)
    width = msa_int.shape[1]
    weights, meff = compute_sequence_weights(msa_int, theta=theta)
    if width == 0:
        return np.zeros((0, 0), dtype=np.float64), meff

    resolved_device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    dtype = torch.float64 if (resolved_device.type == "cpu" and width <= 256) else torch.float32

    x = _one_hot_flat(msa_int, num_states=_NUM_AA)
    xw = x * weights[:, None]
    fi = xw.sum(axis=0).reshape(width, _NUM_AA) / meff
    fij = (xw.T @ x).reshape(width, _NUM_AA, width, _NUM_AA) / meff

    lam = pseudocount_ratio
    fi_tilde = (1.0 - lam) * fi + lam / _NUM_STATES
    fij_tilde = (1.0 - lam) * fij + lam / (_NUM_STATES * _NUM_STATES)

    fi_t = torch.as_tensor(fi_tilde, dtype=dtype, device=resolved_device)
    fij_t = torch.as_tensor(fij_tilde, dtype=dtype, device=resolved_device)

    cov_4d = fij_t - fi_t[:, :, None, None] * fi_t[None, None, :, :]
    # Replace diagonal (i, i) blocks with f_tilde_i(a) * delta_ab - f_tilde_i(a) * f_tilde_i(b).
    idx_l = torch.arange(width, device=resolved_device)
    cov_4d[idx_l, :, idx_l, :] = torch.diag_embed(fi_t) - fi_t[:, :, None] * fi_t[:, None, :]

    dim = width * _NUM_AA
    cov = cov_4d.reshape(dim, dim)
    if ridge > 0.0:
        cov = cov + ridge * torch.eye(dim, dtype=dtype, device=resolved_device)

    couplings = -torch.linalg.inv(cov)
    couplings_4d = couplings.reshape(width, _NUM_AA, width, _NUM_AA).permute(0, 2, 1, 3)

    # Embed into 21x21 (gap state row/col = 0) and apply zero-sum (Ising) gauge.
    j_full = torch.zeros(
        (width, width, _NUM_STATES, _NUM_STATES), dtype=dtype, device=resolved_device
    )
    j_full[:, :, :_NUM_AA, :_NUM_AA] = couplings_4d
    row_mean = j_full.mean(dim=-1, keepdim=True)
    col_mean = j_full.mean(dim=-2, keepdim=True)
    global_mean = j_full.mean(dim=(-2, -1), keepdim=True)
    j_gauge = j_full - row_mean - col_mean + global_mean

    scores = torch.linalg.matrix_norm(j_gauge[:, :, :_NUM_AA, :_NUM_AA], ord="fro")
    scores.fill_diagonal_(0.0)
    scores = apply_apc(scores)
    scores = 0.5 * (scores + scores.T)
    return scores.cpu().numpy().astype(np.float64, copy=False), meff


def score_contact_recovery(
    score_matrix: np.ndarray,
    *,
    contact_map: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    ref_matrix: np.ndarray | None = None,
    min_seq_sep: int = 24,
) -> dict[str, float]:
    """Score a predicted ``(L, L)`` contact matrix against truth contacts and/or a reference map.

    Restricts evaluation to upper-triangular pairs ``(i, j)`` with ``j - i >= min_seq_sep``
    where both ``valid_mask[i]`` and ``valid_mask[j]`` are ``True``. Top-``k`` precision uses
    ``k = min(max(1, L_valid // d), n_pairs)`` for ``d in (1, 2, 5)``, matching
    ``oplm.eval.tasks.structure``.

    Args:
        score_matrix: Square ``(L, L)`` predicted coupling/contact score matrix.
        contact_map: Optional binary ``(L, L)`` ground-truth contact map.
        valid_mask: Optional boolean ``(L,)`` mask of valid/modeled residues.
        ref_matrix: Optional square ``(L, L)`` reference score matrix (e.g. real MSA).
        min_seq_sep: Minimum sequence separation ``j - i``.

    Returns:
        Dictionary containing requested contact-recovery and reference-agreement metrics.
        ``coupling_spearman`` is omitted when undefined (fewer than 2 pairs or constant input).
    """
    scores = np.asarray(score_matrix, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError(f"score_matrix must be square 2-D; got shape {scores.shape}.")
    if min_seq_sep < 1:
        raise ValueError(f"min_seq_sep must be >= 1; got {min_seq_sep}.")

    length = scores.shape[0]
    if valid_mask is None:
        valid = np.ones(length, dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != (length,):
            raise ValueError(f"valid_mask must have shape ({length},); got {valid.shape}.")

    l_valid = int(valid.sum())
    i_idx, j_idx = np.triu_indices(length, k=min_seq_sep)
    keep = valid[i_idx] & valid[j_idx]
    i_idx = i_idx[keep]
    j_idx = j_idx[keep]

    pair_scores = scores[i_idx, j_idx]
    results: dict[str, float] = {}

    if contact_map is not None:
        cmap = np.asarray(contact_map, dtype=np.float64)
        if cmap.shape != (length, length):
            raise ValueError(f"contact_map must have shape ({length}, {length}); got {cmap.shape}.")
        pair_labels = cmap[i_idx, j_idx]
        finite = np.isfinite(pair_scores) & np.isfinite(pair_labels)
        sc = pair_scores[finite]
        lb = pair_labels[finite]
        n_pairs = sc.size
        order = np.argsort(-sc, kind="stable") if n_pairs > 0 else np.empty(0, dtype=np.int64)
        for key, divisor in (("p_at_L", 1), ("p_at_L_2", 2), ("p_at_L_5", 5)):
            if n_pairs == 0 or l_valid == 0:
                results[key] = 0.0
            else:
                k = min(max(1, l_valid // divisor), n_pairs)
                results[key] = float(lb[order[:k]].mean())

    if ref_matrix is not None:
        ref = np.asarray(ref_matrix, dtype=np.float64)
        if ref.shape != (length, length):
            raise ValueError(f"ref_matrix must have shape ({length}, {length}); got {ref.shape}.")
        pair_ref = ref[i_idx, j_idx]
        finite = np.isfinite(pair_scores) & np.isfinite(pair_ref)
        sc = pair_scores[finite]
        rf = pair_ref[finite]
        n_pairs = sc.size
        if n_pairs >= 2:
            with contextlib.suppress(ValueError):
                results["coupling_spearman"] = float(spearman_corr(sc, rf))
        if n_pairs == 0 or l_valid == 0:
            results["top_L_overlap"] = 0.0
        else:
            k = min(max(1, l_valid), n_pairs)
            top_pred = set(np.argsort(-sc, kind="stable")[:k].tolist())
            top_ref = set(np.argsort(-rf, kind="stable")[:k].tolist())
            results["top_L_overlap"] = float(len(top_pred & top_ref) / k)

    return results


def _array_to_contact_truth(
    arr: np.ndarray,
    *,
    is_distance: bool,
    contact_threshold: float,
    source: Path,
) -> tuple[np.ndarray, np.ndarray]:
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Contact truth in {source} must be square 2-D; got shape {arr.shape}.")
    data = np.asarray(arr, dtype=np.float64)
    length = data.shape[0]
    if length == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=bool)

    if length == 1:
        valid = np.isfinite(data[:, 0])
    else:
        off_diag = ~np.eye(length, dtype=bool)
        valid = (np.isfinite(data) & off_diag).any(axis=1)

    if is_distance:
        cmap = np.where(np.isfinite(data) & (data < contact_threshold), 1.0, 0.0).astype(np.float32)
    else:
        cmap = np.where(np.isfinite(data) & (data > 0.0), 1.0, 0.0).astype(np.float32)
    return cmap, valid.astype(bool)


def _structure_to_contact_truth(
    struct: StructureData,
    *,
    expected_seq: str | None = None,
    contact_threshold: float = 8.0,
    use_cbeta: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if expected_seq is not None and len(struct.sequence) != len(expected_seq):
        raise ValueError(
            f"Structure {struct.name!r} length {len(struct.sequence)} does not match "
            f"expected sequence length {len(expected_seq)}."
        )
    valid = contact_positions_valid(struct.coords, use_cbeta=use_cbeta)
    cmap = compute_contact_map(struct.coords, threshold=contact_threshold, use_cbeta=use_cbeta)
    return cmap.cpu().numpy().astype(np.float32), valid.cpu().numpy().astype(bool)


def load_contact_truth(
    path: Path,
    *,
    expected_seq: str | None = None,
    contact_threshold: float = 8.0,
    use_cbeta: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a binary contact map and validity mask from PDB/mmCIF, ``.npy``, or ``.npz``.

    Args:
        path: Path to a structure file (``.pdb``, ``.cif``, ``.ent``, ``.mmcif``) or
            NumPy array file (``.npy``, ``.npz``).
        expected_seq: Optional sequence whose length must match the loaded contact truth.
        contact_threshold: Distance cutoff in Angstroms for structures and ``dist_map`` arrays.
        use_cbeta: Use virtual C-beta distances for structures (C-alpha when ``False``).

    Returns:
        Tuple ``(contact_map, valid_mask)`` with shapes ``(L, L)`` float32 and ``(L,)`` bool.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file format is unsupported, malformed, or disagrees in length
            with ``expected_seq``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Contact truth file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in _STRUCTURE_SUFFIXES:
        with tempfile.TemporaryDirectory() as tmp_dir:
            link = Path(tmp_dir) / path.name
            link.symlink_to(path.resolve())
            loaded = load_structures(tmp_dir, max_structures=1)
        if not loaded:
            raise ValueError(f"Failed to parse structure file: {path}")
        return _structure_to_contact_truth(
            loaded[0],
            expected_seq=expected_seq,
            contact_threshold=contact_threshold,
            use_cbeta=use_cbeta,
        )

    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        cmap, valid = _array_to_contact_truth(
            arr, is_distance=False, contact_threshold=contact_threshold, source=path
        )
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as payload:
            if "contact_map" in payload:
                arr, is_dist = payload["contact_map"], False
            elif "contacts" in payload:
                arr, is_dist = payload["contacts"], False
            elif "dist_map" in payload:
                arr, is_dist = payload["dist_map"], True
            elif len(payload.files) == 1:
                only_key = payload.files[0]
                arr = payload[only_key]
                is_dist = "dist" in only_key.lower()
            else:
                raise ValueError(
                    f"Unsupported .npz keys in {path}: {payload.files}. "
                    "Expected 'contact_map', 'contacts', or 'dist_map'."
                )
        cmap, valid = _array_to_contact_truth(
            arr, is_distance=is_dist, contact_threshold=contact_threshold, source=path
        )
    else:
        raise ValueError(f"Unsupported contact truth file format: {path}")

    if expected_seq is not None and cmap.shape[0] != len(expected_seq):
        raise ValueError(
            f"Contact map {path.name!r} length {cmap.shape[0]} does not match "
            f"expected sequence length {len(expected_seq)}."
        )
    return cmap, valid


def evaluate_msa_coevolution(
    sim_msa: Sequence[str],
    *,
    real_msa: Sequence[str] | None = None,
    contact_map: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    min_seq_sep: int = 24,
    dca_max_len: int = 512,
    theta: float = 0.8,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate MI+APC and mfDCA+APC coevolution and contact recovery on a simulated MSA.

    Always computes ``O(L^2)`` MI+APC. Computes mfDCA+APC only when ``L <= dca_max_len``;
    for longer alignments sets ``dca_skipped_long=True`` and leaves DCA metrics as ``None``.

    Args:
        sim_msa: Aligned equal-length simulated MSA sequences.
        real_msa: Optional aligned equal-length real MSA of the same column width.
        contact_map: Optional binary ``(L, L)`` ground-truth contact map.
        valid_mask: Optional boolean ``(L,)`` residue validity mask.
        min_seq_sep: Minimum sequence separation for scored pairs.
        dca_max_len: Maximum alignment width for running mfDCA matrix inversion.
        theta: Sequence-identity clustering threshold.
        device: Optional torch device override for mfDCA.

    Returns:
        Dictionary of coevolution and contact-recovery metrics.
    """
    if not sim_msa:
        raise ValueError("sim_msa must be non-empty.")
    width = len(sim_msa[0])
    if real_msa is not None:
        if not real_msa:
            raise ValueError("real_msa must be non-empty when provided.")
        if len(real_msa[0]) != width:
            raise ValueError(
                f"real_msa width {len(real_msa[0])} does not match sim_msa width {width}."
            )

    dca_skipped_long = width > dca_max_len
    mi_sim, neff_sim = compute_mi_apc(sim_msa, theta=theta)

    mi_real: np.ndarray | None = None
    neff_real: float | None = None
    if real_msa is not None:
        mi_real, neff_real = compute_mi_apc(real_msa, theta=theta)

    mi_rec = score_contact_recovery(
        mi_sim,
        contact_map=contact_map,
        valid_mask=valid_mask,
        ref_matrix=mi_real,
        min_seq_sep=min_seq_sep,
    )

    result: dict[str, Any] = {
        "alignment_length": width,
        "dca_skipped_long": dca_skipped_long,
        "neff_sim": neff_sim,
        "neff_real": neff_real,
        "mi_vs_real_spearman": mi_rec.get("coupling_spearman"),
        "dca_vs_real_spearman": None,
        "mi_vs_real_top_L_overlap": mi_rec.get("top_L_overlap"),
        "dca_vs_real_top_L_overlap": None,
        "mi_p_at_L": mi_rec.get("p_at_L"),
        "mi_p_at_L_2": mi_rec.get("p_at_L_2"),
        "mi_p_at_L_5": mi_rec.get("p_at_L_5"),
        "dca_p_at_L": None,
        "dca_p_at_L_2": None,
        "dca_p_at_L_5": None,
        "real_dca_p_at_L": None,
        "real_dca_p_at_L_2": None,
        "real_dca_p_at_L_5": None,
        "dca_contact_recovery_ratio": None,
    }

    if not dca_skipped_long:
        dca_sim, _ = compute_mfdca_apc(sim_msa, theta=theta, device=device)
        dca_real: np.ndarray | None = None
        if real_msa is not None:
            dca_real, _ = compute_mfdca_apc(real_msa, theta=theta, device=device)

        dca_rec = score_contact_recovery(
            dca_sim,
            contact_map=contact_map,
            valid_mask=valid_mask,
            ref_matrix=dca_real,
            min_seq_sep=min_seq_sep,
        )
        result["dca_vs_real_spearman"] = dca_rec.get("coupling_spearman")
        result["dca_vs_real_top_L_overlap"] = dca_rec.get("top_L_overlap")
        result["dca_p_at_L"] = dca_rec.get("p_at_L")
        result["dca_p_at_L_2"] = dca_rec.get("p_at_L_2")
        result["dca_p_at_L_5"] = dca_rec.get("p_at_L_5")

        if dca_real is not None and contact_map is not None:
            real_rec = score_contact_recovery(
                dca_real,
                contact_map=contact_map,
                valid_mask=valid_mask,
                min_seq_sep=min_seq_sep,
            )
            result["real_dca_p_at_L"] = real_rec.get("p_at_L")
            result["real_dca_p_at_L_2"] = real_rec.get("p_at_L_2")
            result["real_dca_p_at_L_5"] = real_rec.get("p_at_L_5")
            real_p = real_rec.get("p_at_L", 0.0)
            sim_p = dca_rec.get("p_at_L", 0.0)
            if real_p > 0.0:
                result["dca_contact_recovery_ratio"] = float(sim_p / real_p)

    return result


def summarize_coevolution_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-family coevolution dicts, excluding ``None`` and non-finite entries."""
    summary: dict[str, Any] = {
        "n_families": len(records),
        "n_dca_skipped_long": sum(1 for rec in records if rec.get("dca_skipped_long")),
        "n_contact_truth_mismatch": sum(1 for rec in records if rec.get("contact_truth_mismatch")),
    }
    for key in COEVOLUTION_METRIC_KEYS:
        vals = [
            float(rec[key])
            for rec in records
            if rec.get(key) is not None and math.isfinite(float(rec[key]))
        ]
        summary[f"mean_{key}"] = float(sum(vals) / len(vals)) if vals else None
    return summary


def _read_msa_file(path: Path) -> list[str]:
    """Read sequences from a FASTA/A3M file (optionally gzip-compressed)."""
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    is_a3m = path.name.lower().endswith((".a3m", ".a3m.gz"))
    seqs: list[str] = []
    chunks: list[str] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if chunks:
                    seqs.append("".join(chunks))
                    chunks = []
            else:
                if is_a3m:
                    line = "".join(ch for ch in line if not ch.islower())
                chunks.append(line)
    if chunks:
        seqs.append("".join(chunks))
    return seqs


def _strip_msa_stem(path: Path) -> str:
    lower = path.name.lower()
    for suffix in _MSA_SUFFIXES:
        if lower.endswith(suffix):
            return path.name[: -len(suffix)]
    return path.stem


def _index_msa_dir(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"MSA directory not found: {directory}")
    indexed: dict[str, Path] = {}
    for path in sorted(directory.iterdir(), key=lambda p: p.name):
        if not path.is_file():
            continue
        if path.name.lower().endswith(_MSA_SUFFIXES):
            indexed.setdefault(_strip_msa_stem(path), path)
    return indexed


def _index_contact_dir(directory: Path | None) -> dict[str, Path]:
    if directory is None:
        return {}
    if not directory.is_dir():
        raise FileNotFoundError(f"Structures/contact directory not found: {directory}")
    indexed: dict[str, Path] = {}
    for path in sorted(directory.iterdir(), key=lambda p: p.name):
        if path.is_file() and path.suffix.lower() in _CONTACT_SUFFIXES:
            indexed.setdefault(path.stem, path)
    return indexed


def _load_contact_for_family(
    family_id: str,
    contact_index: Mapping[str, Path],
    preloaded_structs: Mapping[str, StructureData],
    *,
    expected_seq: str | None,
    contact_threshold: float,
    use_cbeta: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in family_id)
    for key in (family_id, safe_id):
        if key in preloaded_structs:
            try:
                cmap, valid = _structure_to_contact_truth(
                    preloaded_structs[key],
                    expected_seq=expected_seq,
                    contact_threshold=contact_threshold,
                    use_cbeta=use_cbeta,
                )
                return cmap, valid, None
            except ValueError as exc:
                return None, None, str(exc)
        if key in contact_index:
            try:
                cmap, valid = load_contact_truth(
                    contact_index[key],
                    expected_seq=expected_seq,
                    contact_threshold=contact_threshold,
                    use_cbeta=use_cbeta,
                )
                return cmap, valid, None
            except ValueError as exc:
                return None, None, str(exc)
    return None, None, None


def _preload_structures_map(directory: Path | None) -> dict[str, StructureData]:
    if directory is None or not directory.is_dir():
        return {}
    has_struct_files = any(
        p.is_file() and p.suffix.lower() in _STRUCTURE_SUFFIXES for p in directory.iterdir()
    )
    if not has_struct_files:
        return {}
    return {struct.name: struct for struct in load_structures(directory)}


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.evo_eval.coevolution",
        description="Evaluate MI+APC and mfDCA+APC coevolution and contact recovery on MSAs.",
    )
    parser.add_argument("--sim-dir", type=Path, required=True, help="Directory of simulated MSAs.")
    parser.add_argument(
        "--real-dir", type=Path, default=None, help="Optional directory of real MSAs."
    )
    parser.add_argument(
        "--structures-dir",
        type=Path,
        default=None,
        help="Optional directory of PDB/mmCIF/.npy/.npz contact truth files.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--min-seq-sep", type=int, default=24)
    parser.add_argument("--dca-max-len", type=int, default=512)
    parser.add_argument("--theta", type=float, default=0.8)
    parser.add_argument("--contact-threshold", type=float, default=8.0)
    parser.add_argument(
        "--use-ca", action="store_true", help="Use C-alpha distances instead of virtual C-beta."
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-families", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone simulated-MSA coevolution scoring."""
    args = _build_arg_parser().parse_args(argv)
    resolved_device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_cbeta = not args.use_ca

    sim_index = _index_msa_dir(args.sim_dir)
    real_index = _index_msa_dir(args.real_dir) if args.real_dir is not None else {}
    contact_index = _index_contact_dir(args.structures_dir)
    preloaded_structs = _preload_structures_map(args.structures_dir)

    family_ids = sorted(sim_index)
    if args.max_families is not None:
        family_ids = family_ids[: args.max_families]

    family_records: list[dict[str, Any]] = []
    skipped_unaligned_sim = 0
    skipped_real_mismatch = 0

    for fam_id in family_ids:
        sim_msa = _read_msa_file(sim_index[fam_id])
        if not sim_msa or any(len(seq) != len(sim_msa[0]) for seq in sim_msa):
            skipped_unaligned_sim += 1
            continue

        real_msa: list[str] | None = None
        if fam_id in real_index:
            candidate_real = _read_msa_file(real_index[fam_id])
            if (
                not candidate_real
                or any(len(seq) != len(candidate_real[0]) for seq in candidate_real)
                or len(candidate_real[0]) != len(sim_msa[0])
            ):
                skipped_real_mismatch += 1
            else:
                real_msa = candidate_real

        expected_seq = sim_msa[0].replace("-", "").replace(".", "")
        if len(expected_seq) != len(sim_msa[0]):
            expected_seq = "A" * len(sim_msa[0])

        cmap, valid, mismatch_err = _load_contact_for_family(
            fam_id,
            contact_index,
            preloaded_structs,
            expected_seq=expected_seq,
            contact_threshold=args.contact_threshold,
            use_cbeta=use_cbeta,
        )
        metrics = evaluate_msa_coevolution(
            sim_msa,
            real_msa=real_msa,
            contact_map=cmap,
            valid_mask=valid,
            min_seq_sep=args.min_seq_sep,
            dca_max_len=args.dca_max_len,
            theta=args.theta,
            device=resolved_device,
        )
        metrics["family_id"] = fam_id
        if mismatch_err is not None:
            metrics["contact_truth_mismatch"] = True
            metrics["contact_truth_error"] = mismatch_err
        family_records.append(metrics)

    overall = summarize_coevolution_records(family_records)
    overall["n_skipped_unaligned_sim"] = skipped_unaligned_sim
    overall["n_skipped_real_mismatch"] = skipped_real_mismatch

    report = {"overall": overall, "families": family_records}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "coevolution_summary.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
