"""All-atom complex evaluation: streaming v2 loader, BiSyRMSD, lDDT-PLI, lazy DockQ, scoring.

Evaluates pre-tokenized ``STRUCTURE_SCHEMA`` v2 complexes directly via :func:`featurize_complex`
so zero ``rdkit`` or external CCD files are required. ``DockQ`` and ``gemmi`` are lazy-imported
only when scoring polymer interfaces with ``DockQ`` available.
"""

from __future__ import annotations

import csv
import importlib.util
import itertools
import logging
import math
import sys
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq
import torch

from oplm.data.sequence.dataset import ShardedProteinDataset
from oplm.fold.attention import cuda_atom_pad_multiple
from oplm.fold.clash import compute_has_clash, element_symbol
from oplm.fold.data.complex import _REQUIRED_ROW_KEYS, MolecularComplex, table_row_to_complex
from oplm.fold.data.featurize import featurize_complex
from oplm.fold.data.vocab import (
    RES_TYPE_TO_CODE,
    UNK_DNA_RES_TYPE,
    UNK_RES_TYPE,
    UNK_RNA_RES_TYPE,
    MolType,
)
from oplm.fold.diffusion import weighted_rigid_align
from oplm.fold.eval.targets import TargetCoverage
from oplm.fold.losses import _parse_csr_sym_groups
from oplm.fold.modeling_fold import FoldOutput
from oplm.fold.permutation import align_chain_permutations, build_homomer_reference
from oplm.fold.trunk import fp32_autocast_off

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from oplm.fold.modeling_fold import OplmForFolding

__all__ = [
    "COMPLEX_METRICS",
    "ComplexEvalSettings",
    "ComplexEvalTarget",
    "ComplexScore",
    "bisy_rmsd",
    "lddt_pli",
    "load_complex_targets",
    "read_complex_scores",
    "score_complex_target",
    "score_dockq_polymer",
    "summarize_complex_scores",
    "write_complex_scores",
]

logger = logging.getLogger(__name__)

COMPLEX_METRICS = (
    "ptm",
    "iptm",
    "plddt",
    "complex_iplddt",
    "clash_rate",
    "bisy_rmsd",
    "lddt_pli",
    "ligand_success",
    "dockq",
    "dockq_success",
    "dockq_clash_free_success",
    "oracle_bisy_rmsd",
    "oracle_lddt_pli",
    "oracle_ligand_success",
    "oracle_dockq",
    "oracle_dockq_success",
    "oracle_dockq_clash_free_success",
)

_LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
_POCKET_CUTOFF = 10.0
_MAX_SYM_PERMS = 256
_CASTS = {"str": str, "int": int, "float": float}


@dataclass(frozen=True)
class ComplexEvalTarget:
    """One pre-tokenized complex target with standalone writable NumPy arrays."""

    target_set: str
    entry_id: str
    complex: MolecularComplex
    scored_ligand_chains: tuple[str, ...] | None = None

    @property
    def key(self) -> str:
        """``entry_id``, identifying the target within its set."""
        return self.entry_id


@dataclass(frozen=True)
class ComplexEvalSettings:
    """Sampling and scoring options for :func:`score_complex_target`."""

    num_samples: int = 1
    num_loops: int | None = None
    num_steps: int | None = None
    seed: int = 0
    pad_to_multiple: int | None = None
    compute_dockq: bool = True


@dataclass
class ComplexScore:
    """One row of a complex score table; metrics are NaN unless ``status == "ok"``.

    For multi-ligand complexes, ``bisy_rmsd`` and ``lddt_pli`` average across valid ligands and
    ``ligand_success`` is the fraction of valid ligands meeting
    ``bisy_rmsd < 2.0 and lddt_pli > 0.8 and not has_clash`` (strictly ``0.0`` or ``1.0`` for
    single-ligand complexes, and ``nan`` when no scorable ligand interface exists).
    """

    target_set: str
    entry_id: str
    status: str  # "ok" or "failed"
    error: str = ""
    seconds: float = 0.0
    num_chains: int = 0
    num_tokens: int = 0
    num_samples: int = 0
    ptm: float = math.nan
    iptm: float = math.nan
    plddt: float = math.nan
    complex_iplddt: float = math.nan
    ranking_score: float = math.nan
    has_clash: float = math.nan
    bisy_rmsd: float = math.nan
    lddt_pli: float = math.nan
    ligand_success: float = math.nan
    dockq: float = math.nan
    dockq_success: float = math.nan
    dockq_clash_free_success: float = math.nan
    oracle_bisy_rmsd: float = math.nan
    oracle_lddt_pli: float = math.nan
    oracle_ligand_success: float = math.nan
    oracle_dockq: float = math.nan
    oracle_dockq_success: float = math.nan
    oracle_dockq_clash_free_success: float = math.nan

    @property
    def key(self) -> str:
        """``entry_id``, unique within a target set."""
        return self.entry_id


def _copy_complex(c: MolecularComplex) -> MolecularComplex:
    """Copy every NumPy buffer so no Arrow memory pool remains pinned."""

    def cp(arr: np.ndarray) -> np.ndarray:
        return np.array(arr, copy=True)

    return MolecularComplex(
        id=c.id,
        is_distillation=c.is_distillation,
        token_res_type=cp(c.token_res_type),
        token_mol_type=cp(c.token_mol_type),
        token_asym_id=cp(c.token_asym_id),
        token_entity_id=cp(c.token_entity_id),
        token_sym_id=cp(c.token_sym_id),
        token_residue_index=cp(c.token_residue_index),
        token_center_atom=cp(c.token_center_atom),
        token_rep_atom=cp(c.token_rep_atom),
        token_atom_start=cp(c.token_atom_start),
        token_atom_count=cp(c.token_atom_count),
        token_frame_atoms=cp(c.token_frame_atoms),
        token_frame_valid=cp(c.token_frame_valid),
        token_lm_pos=cp(c.token_lm_pos),
        atom_coords=cp(c.atom_coords),
        atom_resolved=cp(c.atom_resolved),
        atom_plddt=cp(c.atom_plddt),
        atom_element=cp(c.atom_element),
        atom_charge=cp(c.atom_charge),
        atom_name_chars=cp(c.atom_name_chars),
        atom_ref_pos=cp(c.atom_ref_pos),
        atom_ref_space_uid=cp(c.atom_ref_space_uid),
        token_bonds_src=cp(c.token_bonds_src),
        token_bonds_dst=cp(c.token_bonds_dst),
        atom_bonds_src=cp(c.atom_bonds_src),
        atom_bonds_dst=cp(c.atom_bonds_dst),
        chains=list(c.chains),
        sym_atom_groups=None if c.sym_atom_groups is None else cp(c.sym_atom_groups),
        sym_group_offsets=None if c.sym_group_offsets is None else cp(c.sym_group_offsets),
    )


def load_complex_targets(
    path: str | Path,
    *,
    target_set: str | None = None,
    max_tokens: int | None = None,
    limit: int | None = None,
) -> tuple[list[ComplexEvalTarget], TargetCoverage]:
    """Stream complex targets from a ``STRUCTURE_SCHEMA`` v2 Parquet file or shard directory.

    Validates shard schemas via Parquet footers only and reads row groups in two passes without
    ever calling ``pq.read_table()``: Pass 1 inspects only ``["id", "token_res_type"]`` to filter
    and select deterministically; Pass 2 reads only row groups containing selected rows and copies
    NumPy buffers so Arrow memory is released immediately.

    Raises:
        FileNotFoundError: ``path`` does not exist or contains no Parquet shards.
        ValueError: ``max_tokens`` or ``limit`` is non-positive, required columns are missing, or
            metadata columns contain nulls.
    """
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    src = Path(path)
    shards = ShardedProteinDataset._discover_shards(src)
    name = src.stem if target_set is None else target_set

    # (entry_id, n_tokens, shard_idx, rg_idx, row_idx)
    candidates: list[tuple[str, int, int, int, int]] = []
    for shard_idx, shard in enumerate(shards):
        pf = pq.ParquetFile(shard)
        missing = [key for key in _REQUIRED_ROW_KEYS if key not in pf.schema_arrow.names]
        if missing:
            raise ValueError(f"missing required STRUCTURE_SCHEMA columns: {', '.join(missing)}")
        for rg_idx in range(pf.num_row_groups):
            rg_meta = pf.read_row_group(rg_idx, columns=["id", "token_res_type"])
            ids = rg_meta.column("id").to_pylist()
            tok_col = rg_meta.column("token_res_type")
            for row_idx in range(rg_meta.num_rows):
                raw_id = ids[row_idx]
                tok_scalar = tok_col[row_idx]
                if raw_id is None or not tok_scalar.is_valid:
                    raise ValueError(
                        f"null required metadata value in {shard} row group {rg_idx} row {row_idx}"
                    )
                n_tokens = len(tok_scalar.values)
                candidates.append((str(raw_id), n_tokens, shard_idx, rg_idx, row_idx))
            del rg_meta
    candidates.sort(key=lambda item: (item[0], item[2], item[3], item[4]))

    coverage = TargetCoverage(target_set=name, listed=len(candidates))
    eligible: list[tuple[str, int, int, int, int]] = []
    for item in candidates:
        entry_id, n_tokens = item[0], item[1]
        if max_tokens is not None and n_tokens > max_tokens:
            coverage.skipped[entry_id] = f"tokens {n_tokens} > max_tokens {max_tokens}"
        else:
            eligible.append(item)
    if limit is not None:
        eligible = eligible[:limit]

    by_rg: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for out_idx, item in enumerate(eligible):
        by_rg.setdefault((item[2], item[3]), []).append((out_idx, item[4]))

    loaded: list[ComplexEvalTarget | None] = [None] * len(eligible)
    prev_shard: int | None = None
    pf_sel: pq.ParquetFile | None = None
    has_scored_col = False
    for shard_idx, rg_idx in sorted(by_rg):
        if shard_idx != prev_shard:
            pf_sel = pq.ParquetFile(shards[shard_idx])
            has_scored_col = "scored_ligand_chains" in pf_sel.schema_arrow.names
            prev_shard = shard_idx
        assert pf_sel is not None
        rg_table = pf_sel.read_row_group(rg_idx)
        scored_col = rg_table.column("scored_ligand_chains") if has_scored_col else None
        for out_idx, row_idx in by_rg[(shard_idx, rg_idx)]:
            comp = _copy_complex(table_row_to_complex(rg_table, row_idx))
            scored_chains: tuple[str, ...] | None = None
            if scored_col is not None:
                raw = scored_col[row_idx].as_py()
                scored_chains = None if raw is None else tuple(str(x) for x in raw)
            loaded[out_idx] = ComplexEvalTarget(
                target_set=name,
                entry_id=comp.id,
                complex=comp,
                scored_ligand_chains=scored_chains,
            )
        del rg_table

    targets = [t for t in loaded if t is not None]
    coverage.selected = len(targets)
    return targets, coverage


def _resolve_sym_perms(
    sym_perms: Sequence[Tensor] | None, num_lig_atoms: int, device: torch.device
) -> list[Tensor]:
    """Validate local ``(M,)`` permutation tensors mapping slot ``0..M-1 -> 0..M-1``."""
    if not sym_perms:
        return [torch.arange(num_lig_atoms, device=device, dtype=torch.long)]
    resolved: list[Tensor] = []
    for perm in sym_perms:
        p = perm.to(device=device, dtype=torch.long)
        if p.ndim != 1 or p.numel() != num_lig_atoms:
            raise ValueError(
                f"sym_perms entries must have shape ({num_lig_atoms},), got {tuple(p.shape)}"
            )
        if bool(((p < 0) | (p >= num_lig_atoms)).any()):
            raise ValueError(f"sym_perms entries must lie in [0, {num_lig_atoms})")
        resolved.append(p)
    return resolved


def bisy_rmsd(
    pred_coords: Tensor,
    ref_coords: Tensor,
    ref_resolved: Tensor,
    pocket_mask: Tensor,
    ligand_atoms: Tensor,
    *,
    sym_perms: Sequence[Tensor] | None = None,
) -> float:
    """Binding-site-aligned symmetry-corrected ligand heavy-atom RMSD (Å).

    Superposes ``pred_coords`` onto ``ref_coords`` via Kabsch alignment on
    ``pocket_mask & ref_resolved``, then computes the minimum heavy-atom RMSD over resolved
    ligand atoms across all local automorphisms in ``sym_perms``. Each tensor in ``sym_perms``
    must have shape ``(M,)`` mapping local slot ``k in [0, M)`` of ``ligand_atoms`` to local slot
    ``perm[k] in [0, M)`` (comparing ``pred_aligned[ligand_atoms[perm]][lig_ok]`` against
    ``ref_coords[ligand_atoms][lig_ok]``).

    Returns ``nan`` when fewer than 3 pocket atoms or 0 resolved ligand atoms are available.
    """
    if pred_coords.shape != ref_coords.shape or pred_coords.ndim != 2 or pred_coords.shape[1] != 3:
        raise ValueError(
            f"pred_coords and ref_coords must both be (A, 3); "
            f"got {tuple(pred_coords.shape)} and {tuple(ref_coords.shape)}"
        )
    with fp32_autocast_off(pred_coords.device), torch.no_grad():
        device = pred_coords.device
        pred_f = pred_coords.float()
        ref_f = ref_coords.to(device=device, dtype=torch.float32)
        res_b = ref_resolved.to(device=device, dtype=torch.bool)
        pocket = pocket_mask.to(device=device, dtype=torch.bool) & res_b
        lig_idx = ligand_atoms.to(device=device, dtype=torch.long)
        if lig_idx.numel() == 0 or int(pocket.sum().item()) < 3:
            return math.nan
        lig_ok = res_b[lig_idx]
        if not bool(lig_ok.any()):
            return math.nan
        perms = _resolve_sym_perms(sym_perms, int(lig_idx.numel()), device)
        perm_t = torch.stack(perms, dim=0)  # (P, M)
        lig_ok_atoms = lig_idx[lig_ok]
        scored_pred_lig = lig_idx[perm_t[:, lig_ok].reshape(-1).unique()]
        if not (
            bool(torch.isfinite(pred_f[pocket]).all())
            and bool(torch.isfinite(ref_f[pocket]).all())
            and bool(torch.isfinite(pred_f[scored_pred_lig]).all())
            and bool(torch.isfinite(ref_f[lig_ok_atoms]).all())
        ):
            raise ValueError("pred_coords and ref_coords must be finite on scored atoms")
        pred_keep = pocket.clone()
        pred_keep[scored_pred_lig] = True
        safe_pred = torch.where(pred_keep[:, None], pred_f, 0.0)
        safe_ref = torch.where(pocket[:, None], ref_f, 0.0)
        pred_aligned = weighted_rigid_align(
            safe_pred.unsqueeze(0), safe_ref.unsqueeze(0), pocket.float().unsqueeze(0)
        )[0]
        pred_lig = pred_aligned[lig_idx]
        ref_lig_ok = ref_f[lig_ok_atoms]
        diff = pred_lig[perm_t[:, lig_ok]] - ref_lig_ok.unsqueeze(0)
        rmsds = torch.sqrt((diff * diff).sum(dim=-1).mean(dim=-1))
        return float(rmsds.min().item())


def lddt_pli(
    pred_coords: Tensor,
    ref_coords: Tensor,
    ref_resolved: Tensor,
    polymer_mask: Tensor,
    ligand_atoms: Tensor,
    *,
    cutoff: float = 6.0,
    sym_perms: Sequence[Tensor] | None = None,
) -> float:
    """Protein/nucleic-acid to ligand interface lDDT over reference heavy-atom pairs ``< cutoff``.

    Scores thresholds ``(0.5, 1.0, 2.0, 4.0)`` Å across resolved polymer–ligand pairs and
    maximizes over local ``(M,)`` slot automorphisms in ``sym_perms`` (same convention as
    :func:`bisy_rmsd`). Returns ``nan`` when no reference interface pair qualifies.
    """
    if not math.isfinite(cutoff) or cutoff <= 0.0:
        raise ValueError(f"cutoff must be finite and > 0, got {cutoff!r}")
    if pred_coords.shape != ref_coords.shape or pred_coords.ndim != 2 or pred_coords.shape[1] != 3:
        raise ValueError(
            f"pred_coords and ref_coords must both be (A, 3); "
            f"got {tuple(pred_coords.shape)} and {tuple(ref_coords.shape)}"
        )
    with fp32_autocast_off(pred_coords.device), torch.no_grad():
        device = pred_coords.device
        pred_f = pred_coords.float()
        ref_f = ref_coords.to(device=device, dtype=torch.float32)
        res_b = ref_resolved.to(device=device, dtype=torch.bool)
        poly_idx = (polymer_mask.to(device=device, dtype=torch.bool) & res_b).nonzero(
            as_tuple=True
        )[0]
        lig_idx = ligand_atoms.to(device=device, dtype=torch.long)
        if poly_idx.numel() == 0 or lig_idx.numel() == 0:
            return math.nan
        lig_ok_pos = res_b[lig_idx].nonzero(as_tuple=True)[0]
        if lig_ok_pos.numel() == 0:
            return math.nan
        perms = _resolve_sym_perms(sym_perms, int(lig_idx.numel()), device)
        lig_ok_atoms = lig_idx[lig_ok_pos]
        scored_pred_lig = lig_idx[torch.cat([perm[lig_ok_pos] for perm in perms]).unique()]
        if not (
            bool(torch.isfinite(pred_f[poly_idx]).all())
            and bool(torch.isfinite(ref_f[poly_idx]).all())
            and bool(torch.isfinite(pred_f[scored_pred_lig]).all())
            and bool(torch.isfinite(ref_f[lig_ok_atoms]).all())
        ):
            raise ValueError("pred_coords and ref_coords must be finite on scored atoms")
        mode = "donot_use_mm_for_euclid_dist"
        d_ref = torch.cdist(ref_f[poly_idx], ref_f[lig_ok_atoms], compute_mode=mode)
        pi, lj = (d_ref < float(cutoff)).nonzero(as_tuple=True)
        if pi.numel() == 0:
            return math.nan
        d_ref_pairs = d_ref[pi, lj]
        pred_poly_pairs = pred_f[poly_idx[pi]]
        pred_lig_all = pred_f[lig_idx]
        ref_lig_slots = lig_ok_pos[lj]
        best = -1.0
        for perm in perms:
            d_pred = torch.linalg.vector_norm(
                pred_poly_pairs - pred_lig_all[perm[ref_lig_slots]], dim=-1
            )
            err = (d_pred - d_ref_pairs).abs()
            score = sum((err < t).float().mean() for t in _LDDT_THRESHOLDS) / len(_LDDT_THRESHOLDS)
            best = max(best, float(score))
        return best


def _ligand_sym_perms(complex: MolecularComplex, lig_atoms: Tensor) -> list[Tensor]:
    """Convert CSR global-index ``sym_atom_groups`` into local ``(M,)`` perms for ``lig_atoms``."""
    groups_arr = complex.sym_atom_groups
    offsets_arr = complex.sym_group_offsets
    m = int(lig_atoms.numel())
    if groups_arr is None or offsets_arr is None or offsets_arr.size == 0 or m == 0:
        return []
    parsed = _parse_csr_sym_groups(
        torch.from_numpy(groups_arr),
        torch.from_numpy(offsets_arr),
        complex.num_atoms,
        torch.device("cpu"),
    )
    g2l = torch.full((complex.num_atoms,), -1, dtype=torch.long)
    g2l[lig_atoms] = torch.arange(m, dtype=torch.long)

    relevant: list[tuple[Tensor, Tensor]] = []
    for perms in parsed:
        if perms.shape[0] <= 1:
            continue
        base_map = g2l[perms[0]]
        cols = (base_map >= 0).nonzero(as_tuple=True)[0]
        if cols.numel() == 0:
            continue
        mapped = g2l[perms[:, cols]]
        if bool((mapped < 0).any()):
            continue
        relevant.append((base_map[cols], mapped))
    if not relevant:
        return []

    identity = torch.arange(m, dtype=torch.long)
    combined: list[Tensor] = [identity]
    for base_local, mapped_local in relevant:
        n_p = int(mapped_local.shape[0])
        if len(combined) * n_p <= _MAX_SYM_PERMS:
            next_combined: list[Tensor] = []
            for cur in combined:
                for p in range(n_p):
                    cand = cur.clone()
                    cand[base_local] = mapped_local[p]
                    next_combined.append(cand)
            combined = next_combined
        else:
            for p in range(1, n_p):
                cand = identity.clone()
                cand[base_local] = mapped_local[p]
                combined.append(cand)
    return combined


def _has_dockq() -> bool:
    if "DockQ.DockQ" in sys.modules:
        return sys.modules["DockQ.DockQ"] is not None
    if "DockQ" in sys.modules and sys.modules["DockQ"] is None:
        return False
    try:
        return importlib.util.find_spec("DockQ.DockQ") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _mmcif_residue_code(mol_t: int, res_type: int) -> str:
    if mol_t == MolType.LIGAND:
        return "LIG"
    if res_type == UNK_RNA_RES_TYPE or (mol_t == MolType.RNA and res_type == UNK_RES_TYPE):
        return "N"
    if res_type == UNK_DNA_RES_TYPE or (mol_t == MolType.DNA and res_type == UNK_RES_TYPE):
        return "DN"
    code = RES_TYPE_TO_CODE.get(res_type, "UNK")
    if code == "UNK_RNA":
        return "N"
    if code == "UNK_DNA":
        return "DN"
    return code


def _load_dockq_structure(cif_path: Path, load_pdb_fn: Any) -> Any:
    if cif_path.suffix.lower() in {".cif", ".mmcif"} and getattr(
        load_pdb_fn, "__module__", ""
    ).startswith("DockQ"):
        try:
            from DockQ.parsers import (  # ty: ignore[unresolved-import]  # optional fold-eval extra
                MMCIFParser,
            )
        except ImportError:
            pass
        else:
            with cif_path.open("rt", encoding="utf-8") as fh:
                structure = MMCIFParser(QUIET=True).get_structure(
                    "-",
                    fh,
                    chains=[],
                    parse_hetatms=False,
                    auth_chains=True,
                    model_number=0,
                )
            structure.id = str(cif_path)
            return structure
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        return load_pdb_fn(str(cif_path))


def score_dockq_polymer(
    pred_cif: Path,
    ref_cif: Path,
    *,
    chain_map: dict[str, str] | None = None,
    no_align: bool = False,
) -> float | None:
    """Compute mean polymer interface DockQ via lazy-imported ``DockQ.DockQ``.

    Returns ``None`` if ``DockQ`` is not installed, fewer than two polymer chains are shared
    between ``pred_cif`` and ``ref_cif``, no native polymer interface exists, or ``DockQ`` fails
    on a degenerate structure.
    """
    try:
        from DockQ.DockQ import (  # ty: ignore[unresolved-import]  # optional fold-eval extra
            load_PDB,
            run_on_all_native_interfaces,
        )
    except ImportError:
        return None

    pred_path = Path(pred_cif)
    ref_path = Path(ref_cif)
    if not pred_path.is_file():
        raise FileNotFoundError(pred_path)
    if not ref_path.is_file():
        raise FileNotFoundError(ref_path)

    try:
        model = _load_dockq_structure(pred_path, load_PDB)
        native = _load_dockq_structure(ref_path, load_PDB)
        native_chains = [c.id for c in native]
        model_chain_set = {c.id for c in model}
        if chain_map is None:
            resolved_chain_map = {cid: cid for cid in native_chains if cid in model_chain_set}
        else:
            native_set = set(native_chains)
            resolved_chain_map = {
                nc: mc for nc, mc in chain_map.items() if nc in native_set and mc in model_chain_set
            }
        if len(resolved_chain_map) < 2:
            return None

        pairs = list(itertools.combinations(resolved_chain_map.keys(), 2))
        extra_kwargs: dict[str, Any] = {"no_align": True} if no_align else {}
        if len({"".join(p) for p in pairs}) == len(pairs):
            results, total_dockq = run_on_all_native_interfaces(
                model, native, chain_map=resolved_chain_map, **extra_kwargs
            )
            if not results:
                return None
            return float(total_dockq) / len(results)

        scores: list[float] = []
        for c1, c2 in pairs:
            pair_map = {c1: resolved_chain_map[c1], c2: resolved_chain_map[c2]}
            pair_res, _ = run_on_all_native_interfaces(
                model, native, chain_map=pair_map, **extra_kwargs
            )
            scores.extend(float(v["DockQ"]) for v in pair_res.values())
        if not scores:
            return None
        return float(sum(scores)) / len(scores)
    except Exception as exc:
        logger.warning(
            "DockQ scoring failed for (%s, %s): %s: %s",
            pred_path,
            ref_path,
            type(exc).__name__,
            exc,
        )
        return None


def _write_complex_mmcif(
    complex: MolecularComplex,
    coords: Tensor,
    path: Path,
    *,
    name: str = "complex",
    resolved: np.ndarray | None = None,
    polymer_only: bool = False,
) -> Path:
    """Write ``complex`` coordinates to mmCIF using ``gemmi`` and full periodic-table symbols."""
    import gemmi

    structure = gemmi.Structure()
    structure.name = name
    atom_names = complex.atom_names()
    atom_to_token = np.repeat(
        np.arange(complex.num_tokens, dtype=np.int64),
        complex.token_atom_count.astype(np.int64),
    )
    coords_cpu = coords.detach().cpu().float()
    chains = {ch.chain_id: gemmi.Chain(ch.chain_id) for ch in complex.chains}
    chain_mol_by_id = {ch.chain_id: int(ch.mol_type) for ch in complex.chains}
    chain_res_names: dict[str, list[str]] = {ch.chain_id: [] for ch in complex.chains}
    residues: dict[tuple[int, int], gemmi.Residue] = {}
    for i in range(complex.num_atoms):
        if resolved is not None and not bool(resolved[i]):
            continue
        tok_i = int(atom_to_token[i])
        mol_t = int(complex.token_mol_type[tok_i])
        if polymer_only and mol_t == MolType.LIGAND:
            continue
        chain_i = int(complex.token_asym_id[tok_i])
        res_i = int(complex.token_residue_index[tok_i])
        key = (chain_i, res_i)
        if key not in residues:
            chain_id = complex.chains[chain_i].chain_id
            res = gemmi.Residue()
            res.name = _mmcif_residue_code(mol_t, int(complex.token_res_type[tok_i]))
            res.seqid = gemmi.SeqId(res_i + 1, " ")
            res.het_flag = "H" if mol_t == MolType.LIGAND else "A"
            res.subchain = chain_id
            res.entity_type = (
                gemmi.EntityType.NonPolymer if mol_t == MolType.LIGAND else gemmi.EntityType.Polymer
            )
            residues[key] = res
            chain_res_names[chain_id].append(res.name)
        atom = gemmi.Atom()
        atom.name = atom_names[i]
        atom.element = gemmi.Element(element_symbol(int(complex.atom_element[i])))
        atom.pos = gemmi.Position(*coords_cpu[i].tolist())
        atom.occ = 1.0
        atom.b_iso = 0.0
        residues[key].add_atom(atom)

    for (chain_i, _), res in residues.items():
        chains[complex.chains[chain_i].chain_id].add_residue(res)
    model = gemmi.Model(1)
    for chain in chains.values():
        if len(chain) > 0:
            model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    polymer_types = {
        int(MolType.PROTEIN): gemmi.PolymerType.PeptideL,
        int(MolType.DNA): gemmi.PolymerType.Dna,
        int(MolType.RNA): gemmi.PolymerType.Rna,
    }
    for ent in structure.entities:
        if ent.entity_type == gemmi.EntityType.Polymer and ent.subchains:
            first_sub = ent.subchains[0]
            mol_t = chain_mol_by_id.get(first_sub)
            if mol_t in polymer_types:
                ent.polymer_type = polymer_types[mol_t]
            ent.full_sequence = list(chain_res_names[first_sub])
    structure.deduplicate_entities()
    for ent_idx, ent in enumerate(structure.entities, 1):
        ent.name = str(ent_idx)
    structure.assign_label_seq_id()
    path = Path(path)
    structure.make_mmcif_document().write_file(str(path))
    return path


def _pocket_mask_for_ligand(
    ref_coords: Tensor, ref_resolved: Tensor, polymer_heavy: Tensor, lig_atoms: Tensor
) -> Tensor:
    pocket = torch.zeros(ref_coords.shape[0], dtype=torch.bool)
    poly_idx = (polymer_heavy & ref_resolved).nonzero(as_tuple=True)[0]
    lig_res_idx = lig_atoms[ref_resolved[lig_atoms]]
    if poly_idx.numel() == 0 or lig_res_idx.numel() == 0:
        return pocket
    d = torch.cdist(
        ref_coords[poly_idx],
        ref_coords[lig_res_idx],
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    pocket[poly_idx[d.min(dim=1).values < _POCKET_CUTOFF]] = True
    return pocket


def _nanmean(vals: Sequence[float]) -> float:
    finite = [v for v in vals if math.isfinite(v)]
    return float(np.mean(finite)) if finite else math.nan


def _nanmin(vals: Sequence[float]) -> float:
    finite = [v for v in vals if math.isfinite(v)]
    return float(min(finite)) if finite else math.nan


def _nanmax(vals: Sequence[float]) -> float:
    finite = [v for v in vals if math.isfinite(v)]
    return float(max(finite)) if finite else math.nan


def score_complex_target(
    model: OplmForFolding, target: ComplexEvalTarget, settings: ComplexEvalSettings
) -> ComplexScore:
    """Fold a pre-tokenized complex via :func:`featurize_complex` and score Top-1 + Oracle metrics.

    Any exception is caught and returned as a ``status="failed"`` row so distributed gathers and
    offline evaluation loops keep progressing.
    """
    comp = target.complex
    row = ComplexScore(
        target_set=target.target_set,
        entry_id=target.entry_id,
        status="ok",
        num_chains=len(comp.chains),
        num_tokens=comp.num_tokens,
        num_samples=settings.num_samples,
    )
    start = time.perf_counter()
    try:
        if model.training:
            raise ValueError("score_complex_target() requires an eval-mode model")
        if settings.num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {settings.num_samples}")
        device = model.device
        pad_mult = settings.pad_to_multiple
        if pad_mult is None and device.type == "cuda":
            pad_mult = 128
        pad_to = None if pad_mult is None else -(-comp.num_tokens // pad_mult) * pad_mult
        atom_mult = cuda_atom_pad_multiple(int(model.config.atom_pad_multiple), device)
        example = featurize_complex(
            comp,
            pad_tokens_to=pad_to,
            atom_pad_multiple=atom_mult,
        )
        f = example.features
        gen = torch.Generator(device=device).manual_seed(settings.seed)
        with torch.inference_mode():
            output = model(
                f,
                num_samples=settings.num_samples,
                num_loops=settings.num_loops,
                num_steps=settings.num_steps,
                generator=gen,
                return_pair_logits=False,
            )
        assert isinstance(output, FoldOutput), "eval never passes targets"
        real = f.atom_mask[0].cpu()
        tok = f.token_mask[0].cpu()
        coords_padded = output.coords.detach().cpu().float()
        coords_all = coords_padded[:, real, :]

        # Re-check steric clashes with BOTH atom_bonds and token_bonds so covalent links pass.
        has_clash_all = compute_has_clash(
            coords_padded,
            f.asym_id,
            f.atom_to_token,
            f.atom_mask,
            f.ref_element,
            token_bonds_src=f.token_bonds_src,
            token_bonds_dst=f.token_bonds_dst,
            token_bonds_mask=f.token_bonds_mask,
            atom_bonds_src=example.targets.atom_bonds_src,
            atom_bonds_dst=example.targets.atom_bonds_dst,
            atom_bonds_mask=example.targets.atom_bonds_mask,
        )

        conf = output.confidence
        if conf is None:
            ranking_all = -100.0 * has_clash_all.float()
            best = int(torch.argmax(ranking_all).item())
            row.ptm = math.nan
            row.iptm = math.nan
            row.plddt = math.nan
            row.complex_iplddt = math.nan
        else:
            ptm_all = conf.ptm.detach().cpu().float()
            iptm_all = conf.iptm.detach().cpu().float()
            plddt_all = conf.plddt.detach().cpu().float()[:, tok].mean(dim=-1)
            iplddt_all = conf.complex_iplddt.detach().cpu().float()
            base = 0.8 * iptm_all + 0.2 * ptm_all if len(comp.chains) > 1 else ptm_all
            ranking_all = base - 100.0 * has_clash_all.float()
            best = int(torch.argmax(ranking_all).item())
            row.ptm = float(ptm_all[best])
            row.iptm = float(iptm_all[best])
            row.plddt = float(plddt_all[best])
            row.complex_iplddt = float(iplddt_all[best])
        row.ranking_score = float(ranking_all[best])
        row.has_clash = float(has_clash_all[best].item())

        ref_coords = torch.from_numpy(comp.atom_coords).float()
        ref_resolved = torch.from_numpy(comp.atom_resolved).bool()
        atom_elem = torch.from_numpy(comp.atom_element).long()
        atom_asym = f.asym_id[0, f.atom_to_token[0]][real].long()
        atom_mol = f.mol_type[0, f.atom_to_token[0]][real].long()
        polymer_heavy = (atom_mol != int(MolType.LIGAND)) & (atom_elem > 1)

        hom_ref = build_homomer_reference(comp, comp)
        if hom_ref is not None:
            is_repeated = torch.zeros(comp.num_atoms, dtype=torch.bool)
            for ch_ref in hom_ref.chains:
                is_repeated[ch_ref.crop_atom_indices] = True
            unique_non_polymer = (atom_mol == int(MolType.LIGAND)) & ~is_repeated
            align_res = ref_resolved.clone()
            align_res[unique_non_polymer] = False
            aligned_ref_coords, aligned_ref_res, _ = align_chain_permutations(
                coords_all,
                ref_coords.unsqueeze(0),
                align_res.unsqueeze(0),
                torch.ones((1, comp.num_atoms), dtype=torch.float32),
                [hom_ref],
            )
            aligned_ref_res = aligned_ref_res.clone()
            aligned_ref_res[:, unique_non_polymer] = ref_resolved[unique_non_polymer]
        else:
            aligned_ref_coords = ref_coords.unsqueeze(0).expand(coords_all.shape[0], -1, -1)
            aligned_ref_res = ref_resolved.unsqueeze(0).expand(coords_all.shape[0], -1)

        ligand_specs: list[tuple[Tensor, list[Tensor]]] = []
        for c_idx, ch in enumerate(comp.chains):
            if ch.mol_type != MolType.LIGAND:
                continue
            if (
                target.scored_ligand_chains is not None
                and ch.chain_id not in target.scored_ligand_chains
            ):
                continue
            lig_atoms = ((atom_asym == c_idx) & (atom_elem > 1)).nonzero(as_tuple=True)[0]
            if lig_atoms.numel() < 2:
                continue
            sym_perms = _ligand_sym_perms(comp, lig_atoms)
            ligand_specs.append((lig_atoms, sym_perms))

        n_poly_chains = sum(1 for ch in comp.chains if ch.mol_type != MolType.LIGAND)
        run_dockq = settings.compute_dockq and n_poly_chains >= 2 and _has_dockq()

        bisy_samples: list[float] = []
        lddt_samples: list[float] = []
        lig_ok_samples: list[float] = []
        dq_samples: list[float] = []
        dq_ok_samples: list[float] = []
        dq_cf_samples: list[float] = []

        use_dockq_no_align = (
            comp.num_tokens > 0
            and int(comp.token_residue_index.min()) >= 0
            and int(comp.token_residue_index.max()) < 55_000
        )
        dockq_warned = False

        with tempfile.TemporaryDirectory() as tmp_dir:
            ref_cif = Path(tmp_dir) / "ref.cif"
            if run_dockq and hom_ref is None:
                try:
                    _write_complex_mmcif(
                        comp,
                        ref_coords,
                        ref_cif,
                        name=f"{comp.id}_ref",
                        resolved=comp.atom_resolved,
                        polymer_only=True,
                    )
                except Exception as exc:
                    logger.warning(
                        "DockQ reference export failed on %s/%s (%s: %s); degrading dockq to nan",
                        target.target_set,
                        target.entry_id,
                        type(exc).__name__,
                        exc,
                    )
                    dockq_warned = True
                    run_dockq = False
            for s in range(coords_all.shape[0]):
                pred_s = coords_all[s]
                ref_coords_s = aligned_ref_coords[s]
                ref_resolved_s = aligned_ref_res[s]
                clash_s = bool(has_clash_all[s].item())
                b_vals: list[float] = []
                l_vals: list[float] = []
                ok_vals: list[float] = []
                for lig_atoms, sym_perms in ligand_specs:
                    pocket_s = _pocket_mask_for_ligand(
                        ref_coords_s, ref_resolved_s, polymer_heavy, lig_atoms
                    )
                    b = bisy_rmsd(
                        pred_s,
                        ref_coords_s,
                        ref_resolved_s,
                        pocket_s,
                        lig_atoms,
                        sym_perms=sym_perms,
                    )
                    l_score = lddt_pli(
                        pred_s,
                        ref_coords_s,
                        ref_resolved_s,
                        polymer_heavy,
                        lig_atoms,
                        sym_perms=sym_perms,
                    )
                    if math.isfinite(b):
                        b_vals.append(b)
                    if math.isfinite(l_score):
                        l_vals.append(l_score)
                    if math.isfinite(b) and math.isfinite(l_score):
                        ok_vals.append(1.0 if (b < 2.0 and l_score > 0.8 and not clash_s) else 0.0)
                bisy_samples.append(_nanmean(b_vals))
                lddt_samples.append(_nanmean(l_vals))
                lig_ok_samples.append(_nanmean(ok_vals))

                if run_dockq:
                    dq: float | None = None
                    try:
                        if hom_ref is not None:
                            sample_ref_cif = Path(tmp_dir) / f"ref_{s}.cif"
                            _write_complex_mmcif(
                                comp,
                                ref_coords_s,
                                sample_ref_cif,
                                name=f"{comp.id}_ref_{s}",
                                resolved=ref_resolved_s.numpy(),
                                polymer_only=True,
                            )
                        else:
                            sample_ref_cif = ref_cif
                        pred_cif = Path(tmp_dir) / f"pred_{s}.cif"
                        _write_complex_mmcif(
                            comp, pred_s, pred_cif, name=f"{comp.id}_pred_{s}", polymer_only=True
                        )
                        dq = score_dockq_polymer(
                            pred_cif, sample_ref_cif, no_align=use_dockq_no_align
                        )
                    except Exception as exc:
                        if not dockq_warned:
                            logger.warning(
                                "DockQ failed on %s/%s (%s: %s); degrading dockq to nan",
                                target.target_set,
                                target.entry_id,
                                type(exc).__name__,
                                exc,
                            )
                            dockq_warned = True
                        dq = None
                    s_dq = math.nan if dq is None else float(dq)
                    dq_samples.append(s_dq)
                    if math.isnan(s_dq):
                        dq_ok_samples.append(math.nan)
                        dq_cf_samples.append(math.nan)
                    else:
                        dq_ok_samples.append(1.0 if s_dq >= 0.23 else 0.0)
                        dq_cf_samples.append(1.0 if (s_dq >= 0.23 and not clash_s) else 0.0)
                else:
                    dq_samples.append(math.nan)
                    dq_ok_samples.append(math.nan)
                    dq_cf_samples.append(math.nan)

        row.bisy_rmsd = bisy_samples[best]
        row.lddt_pli = lddt_samples[best]
        row.ligand_success = lig_ok_samples[best]
        row.dockq = dq_samples[best]
        row.dockq_success = dq_ok_samples[best]
        row.dockq_clash_free_success = dq_cf_samples[best]
        row.oracle_bisy_rmsd = _nanmin(bisy_samples)
        row.oracle_lddt_pli = _nanmax(lddt_samples)
        row.oracle_ligand_success = _nanmax(lig_ok_samples)
        row.oracle_dockq = _nanmax(dq_samples)
        row.oracle_dockq_success = _nanmax(dq_ok_samples)
        row.oracle_dockq_clash_free_success = _nanmax(dq_cf_samples)
    except Exception as exc:
        row.status = "failed"
        row.error = f"{type(exc).__name__}: {exc}"[:500]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    row.seconds = time.perf_counter() - start
    return row


def summarize_complex_scores(rows: Sequence[ComplexScore]) -> dict[str, float]:
    """Finite means of :data:`COMPLEX_METRICS` over ``ok`` rows plus ``targets`` and ``failed``."""
    ok = [r for r in rows if r.status == "ok"]
    out: dict[str, float] = {}
    for metric in COMPLEX_METRICS:
        attr = "has_clash" if metric == "clash_rate" else metric
        out[metric] = _nanmean([getattr(r, attr) for r in ok])
    out["targets"] = float(len(ok))
    out["failed"] = float(len(rows) - len(ok))
    return out


def write_complex_scores(rows: Sequence[ComplexScore], path: str | Path) -> None:
    """Write ``rows`` as CSV in :class:`ComplexScore` field order."""
    with Path(path).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[f.name for f in fields(ComplexScore)])
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def read_complex_scores(path: str | Path) -> list[ComplexScore]:
    """Read a CSV table written by :func:`write_complex_scores`."""
    types = {f.name: str(f.type) for f in fields(ComplexScore)}
    with Path(path).open(newline="") as fh:
        result: list[ComplexScore] = []
        for raw in csv.DictReader(fh):
            kwargs: Any = {k: _CASTS[types[k]](v) for k, v in raw.items()}
            result.append(ComplexScore(**kwargs))
        return result
