"""Sequence(s) -> ranked structure -> mmCIF (spec §10 M1 "predict/mmCIF").

Ranking uses a clash-penalized confidence composite: ``0.8 * ipTM + 0.2 * pTM - 100 * has_clash``
for multi-chain complexes, and ``pTM - 100 * has_clash`` for monomers. mmCIF is written with
gemmi; B-factors carry pLDDT × 100 (upstream's PDB writer leaves it on the 0–1 scale).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from oplm.fold.attention import cuda_atom_pad_multiple
from oplm.fold.clash import element_symbol
from oplm.fold.data.ccd import PROTEIN_RES_TYPES
from oplm.fold.data.featurize import ChainSpec, featurize
from oplm.fold.data.inference_featurize import (
    ComplexSpec,
    featurize_inference_complex,
    load_complex_spec,
)
from oplm.fold.data.vocab import MolType
from oplm.fold.modeling_fold import FoldOutput

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from oplm.fold.confidence import ConfidenceOutput
    from oplm.fold.data.featurize import FoldFeatures
    from oplm.fold.modeling_fold import OplmForFolding

__all__ = [
    "FoldResult",
    "fold",
    "fold_complex",
    "parse_chain_arg",
    "prefer_expandable_segments",
    "rank_samples",
    "write_mmcif",
]

_RES_NAMES = {v: k for k, v in PROTEIN_RES_TYPES.items()}


@dataclass
class FoldResult:
    """The best-ranked sample, unpadded, plus the raw model output."""

    chain_ids: list[str]
    sequences: list[str]
    coords: Tensor  # (A_real, 3) Å
    atom_names: list[str]
    atom_elements: list[int]
    atom_chain_index: Tensor  # (A_real,) index into chain_ids
    atom_residue_index: Tensor  # (A_real,) 0-based within the chain
    residue_names: list[str]  # per token
    plddt_per_atom: Tensor  # (A_real,) in [0, 1]
    plddt: Tensor  # (L,) per token
    pae: Tensor  # (L, L) Å
    ptm: float
    iptm: float
    best_sample: int
    features: FoldFeatures
    output: FoldOutput
    has_clash: bool = False
    complex_iplddt: float = 0.0
    ranking_score: float = 0.0
    atom_residue_names: list[str] = field(default_factory=list)
    atom_is_hetatm: list[bool] = field(default_factory=list)
    chain_mol_types: list[int] = field(default_factory=list)
    explicit_bonds: list[tuple[int, int]] = field(default_factory=list)


def prefer_expandable_segments() -> None:
    """Default the CUDA caching allocator to expandable segments
    (docs/fold.md, *Inference memory and maximum length*).

    Prediction allocates L²-sized pair tensors of several sizes, which fragments fixed-size
    segments. Call before the first CUDA allocation; an explicit ``PYTORCH_CUDA_ALLOC_CONF`` wins.
    """
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def parse_chain_arg(text: str, default_id: str) -> ChainSpec:
    """``"SEQ"``, ``"ID:SEQ"`` or ``"ID:SEQ*N"`` -> :class:`ChainSpec`.

    Raises:
        ValueError: The sequence is empty or the copy count is below 1.
    """
    chain_id, _, rest = text.rpartition(":")
    seq, _, copies = rest.partition("*")
    n = int(copies) if copies else 1
    if n < 1:
        raise ValueError(f"copies must be >= 1 in {text!r}")
    if not seq:
        raise ValueError(f"empty sequence in {text!r}")
    return ChainSpec(seq.upper(), chain_id or default_id, copies=n)


def _ranking_scores(conf: ConfidenceOutput, num_chains: int) -> Tensor:
    base = 0.8 * conf.iptm + 0.2 * conf.ptm if num_chains > 1 else conf.ptm
    return (base - 100.0 * conf.has_clash.float()).detach().cpu()


def rank_samples(output: FoldOutput, num_chains: int) -> Tensor:
    """Sample indices from best to worst: clash-penalized ipTM/pTM composite or pTM."""
    if output.confidence is None:
        return torch.arange(output.coords.shape[0], dtype=torch.long)
    return torch.argsort(_ranking_scores(output.confidence, num_chains), descending=True)


def _pad_tokens(f: FoldFeatures, pad_to: int) -> FoldFeatures:
    extra = pad_to - f.num_tokens
    if extra <= 0:
        return f

    def pad(t: Tensor, value: int | bool = 0) -> Tensor:
        return F.pad(t, (0, extra), value=value)

    return replace(
        f,
        token_index=pad(f.token_index),
        residue_index=pad(f.residue_index),
        asym_id=pad(f.asym_id),
        entity_id=pad(f.entity_id),
        sym_id=pad(f.sym_id),
        res_type=pad(f.res_type),
        mol_type=pad(f.mol_type),
        token_mask=pad(f.token_mask, False),
        center_atom_idx=pad(f.center_atom_idx),
        distogram_atom_idx=pad(f.distogram_atom_idx),
        lm_rows=pad(f.lm_rows),
        lm_positions=pad(f.lm_positions),
    )


def _run_and_rank(
    model: OplmForFolding,
    f: FoldFeatures,
    *,
    lm_hidden_states: Tensor | None,
    num_samples: int,
    num_loops: int | None,
    num_steps: int | None,
    seed: int | None,
) -> tuple[FoldOutput, int, Tensor, Tensor, Tensor, Tensor, float, float, bool, float, float]:
    device = model.device
    generator = None if seed is None else torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        output = model(
            f,
            lm_hidden_states=lm_hidden_states,
            num_loops=num_loops,
            num_samples=num_samples,
            num_steps=num_steps,
            generator=generator,
            return_pair_logits=False,
        )
    assert isinstance(output, FoldOutput), "fold() never passes targets"
    real = f.atom_mask[0].cpu()
    tok = f.token_mask[0].cpu()
    conf = output.confidence
    if conf is None:
        best = 0
        n_real = int(real.sum())
        n_tok = int(tok.sum())
        plddt_per_atom = torch.zeros(n_real, dtype=torch.float32)
        plddt = torch.zeros(n_tok, dtype=torch.float32)
        pae = torch.zeros((n_tok, n_tok), dtype=torch.float32)
        ptm = 0.0
        iptm = 0.0
        has_clash = False
        complex_iplddt = 0.0
        ranking_score = 0.0
    else:
        scores = _ranking_scores(conf, len(f.chain_ids))
        best = int(torch.argsort(scores, descending=True)[0])
        plddt_per_atom = conf.plddt_per_atom[best].detach().cpu()[real]
        plddt = conf.plddt[best].detach().cpu()[tok]
        pae = conf.pae[best].detach().cpu()[tok][:, tok]
        ptm = float(conf.ptm[best])
        iptm = float(conf.iptm[best])
        has_clash = bool(conf.has_clash[best].item())
        complex_iplddt = float(conf.complex_iplddt[best])
        ranking_score = float(scores[best])
    coords = output.coords[best].detach().cpu()[real]
    return (
        output,
        best,
        coords,
        plddt_per_atom,
        plddt,
        pae,
        ptm,
        iptm,
        has_clash,
        complex_iplddt,
        ranking_score,
    )


def fold(
    model: OplmForFolding,
    chains: Sequence[ChainSpec],
    *,
    lm_hidden_states: Tensor | None = None,
    num_samples: int = 1,
    num_loops: int | None = None,
    num_steps: int | None = None,
    seed: int | None = None,
    pad_to_multiple: int | None = None,
) -> FoldResult:
    """Featurize, run the model, rank the samples and unpad the best one.

    ``pad_to_multiple`` defaults to 128 on CUDA (FlexAttention shape buckets;
    docs/fold.md, *Attention primitives*)
    and to no padding on CPU. ``seed`` makes the initial pair state and the sampler
    deterministic for a given device.

    Raises:
        ValueError: ``model`` is in train mode (``pair_dropout`` would break determinism), or
            two chains share an id.
    """
    if model.training:
        raise ValueError("fold() requires an eval-mode model; call model.eval() first")
    device = model.device
    if pad_to_multiple is None and device.type == "cuda":
        pad_to_multiple = 128
    n_tokens = sum(len(c.sequence) * c.copies for c in chains)
    pad_to = None if pad_to_multiple is None else -(-n_tokens // pad_to_multiple) * pad_to_multiple
    atom_mult = cuda_atom_pad_multiple(int(model.config.atom_pad_multiple), device)
    f = featurize(chains, pad_tokens_to=pad_to, atom_pad_multiple=atom_mult)
    (
        output,
        best,
        coords,
        plddt_per_atom,
        plddt,
        pae,
        ptm,
        iptm,
        has_clash,
        complex_iplddt,
        ranking_score,
    ) = _run_and_rank(
        model,
        f,
        lm_hidden_states=lm_hidden_states,
        num_samples=num_samples,
        num_loops=num_loops,
        num_steps=num_steps,
        seed=seed,
    )
    real = f.atom_mask[0].cpu()
    tok = f.token_mask[0].cpu()
    atom_to_token = f.atom_to_token[0].cpu()[real]
    name_chars = f.ref_atom_name_chars[0].cpu()[real].tolist()
    residue_names = [_RES_NAMES[int(r)] for r in f.res_type[0].cpu()[tok].tolist()]
    return FoldResult(
        chain_ids=list(f.chain_ids),
        sequences=[c.sequence for c in chains for _ in range(c.copies)],
        coords=coords,
        atom_names=["".join(chr(int(c) + 32) for c in row).strip() for row in name_chars],
        atom_elements=f.ref_element[0].cpu()[real].tolist(),
        atom_chain_index=f.asym_id[0].cpu()[atom_to_token],
        atom_residue_index=f.residue_index[0].cpu()[atom_to_token],
        residue_names=residue_names,
        plddt_per_atom=plddt_per_atom,
        plddt=plddt,
        pae=pae,
        ptm=ptm,
        iptm=iptm,
        best_sample=best,
        features=f,
        output=output,
        has_clash=has_clash,
        complex_iplddt=complex_iplddt,
        ranking_score=ranking_score,
        atom_residue_names=[residue_names[int(t)] for t in atom_to_token.tolist()],
        atom_is_hetatm=[False] * int(real.sum()),
        chain_mol_types=[int(MolType.PROTEIN)] * len(f.chain_ids),
        explicit_bonds=[],
    )


def fold_complex(
    model: OplmForFolding,
    spec_or_path: ComplexSpec | str | Path,
    *,
    lm_hidden_states: Tensor | None = None,
    num_samples: int = 1,
    num_loops: int | None = None,
    num_steps: int | None = None,
    seed: int | None = None,
    pad_to_multiple: int | None = None,
    ccd_path: str | Path | None = None,
) -> FoldResult:
    """Featurize an all-atom complex recipe, run the model, rank samples, and unpad the best.

    Raises:
        ValueError: ``model`` is in train mode, the recipe is invalid, or a CCD code lacks data.
        ImportError: A SMILES ligand or coordinate-less CCD entry requires ``rdkit``.
    """
    if model.training:
        raise ValueError("fold_complex() requires an eval-mode model; call model.eval() first")
    device = model.device
    if pad_to_multiple is None and device.type == "cuda":
        pad_to_multiple = 128
    spec = (
        load_complex_spec(spec_or_path) if isinstance(spec_or_path, (str, Path)) else spec_or_path
    )
    atom_mult = cuda_atom_pad_multiple(int(model.config.atom_pad_multiple), device)
    ic = featurize_inference_complex(spec, ccd_path=ccd_path, atom_pad_multiple=atom_mult)
    if ic.features.interactions is not None and not model.config.interaction_constraints_enabled:
        raise ValueError(
            "recipe specifies interaction constraints ('sites'/'contacts'), but "
            "model.config.interaction_constraints_enabled is False"
        )
    f = ic.features
    if pad_to_multiple is not None:
        pad_to = -(-f.num_tokens // pad_to_multiple) * pad_to_multiple
        f = _pad_tokens(f, pad_to)
    (
        output,
        best,
        coords,
        plddt_per_atom,
        plddt,
        pae,
        ptm,
        iptm,
        has_clash,
        complex_iplddt,
        ranking_score,
    ) = _run_and_rank(
        model,
        f,
        lm_hidden_states=lm_hidden_states,
        num_samples=num_samples,
        num_loops=num_loops,
        num_steps=num_steps,
        seed=seed,
    )
    tok = f.token_mask[0].cpu()
    center_idx = f.center_atom_idx[0].cpu()[tok].tolist()
    residue_names = [ic.atom_residue_names[int(idx)] for idx in center_idx]
    return FoldResult(
        chain_ids=list(ic.chain_ids),
        sequences=list(ic.sequences),
        coords=coords,
        atom_names=list(ic.atom_names),
        atom_elements=list(ic.atom_elements),
        atom_chain_index=ic.atom_chain_index,
        atom_residue_index=ic.atom_residue_index,
        residue_names=residue_names,
        plddt_per_atom=plddt_per_atom,
        plddt=plddt,
        pae=pae,
        ptm=ptm,
        iptm=iptm,
        best_sample=best,
        features=f,
        output=output,
        has_clash=has_clash,
        complex_iplddt=complex_iplddt,
        ranking_score=ranking_score,
        atom_residue_names=list(ic.atom_residue_names),
        atom_is_hetatm=list(ic.atom_is_hetatm),
        chain_mol_types=list(ic.chain_mol_types),
        explicit_bonds=list(ic.explicit_bonds),
    )


def write_mmcif(result: FoldResult, path: Path, *, name: str = "pred") -> Path:
    """Write the best sample as mmCIF (one model; B-factor = pLDDT × 100; covalent links)."""
    import gemmi

    structure = gemmi.Structure()
    structure.name = name
    chains = {chain_id: gemmi.Chain(chain_id) for chain_id in result.chain_ids}
    chain_mol_by_id = (
        dict(zip(result.chain_ids, result.chain_mol_types, strict=True))
        if result.chain_mol_types and len(result.chain_mol_types) == len(result.chain_ids)
        else {}
    )
    chain_res_names: dict[str, list[str]] = {chain_id: [] for chain_id in result.chain_ids}
    residues: dict[tuple[int, int], gemmi.Residue] = {}
    has_atom_res_names = bool(result.atom_residue_names)
    has_hetatm = bool(result.atom_is_hetatm)
    for i in range(result.coords.shape[0]):
        key = (int(result.atom_chain_index[i]), int(result.atom_residue_index[i]))
        if key not in residues:
            chain_idx, res_idx = key
            chain_id = result.chain_ids[chain_idx]
            mol_t = chain_mol_by_id.get(chain_id)
            res = gemmi.Residue()
            res.name = (
                result.atom_residue_names[i]
                if has_atom_res_names
                else result.residue_names[len(residues)]
            )
            res.seqid = gemmi.SeqId(res_idx + 1, " ")
            is_het = (has_hetatm and result.atom_is_hetatm[i]) or (mol_t == int(MolType.LIGAND))
            res.het_flag = "H" if is_het else "A"
            res.subchain = chain_id
            if mol_t is not None:
                res.entity_type = (
                    gemmi.EntityType.NonPolymer
                    if mol_t == int(MolType.LIGAND)
                    else gemmi.EntityType.Polymer
                )
            residues[key] = res
            chain_res_names[chain_id].append(res.name)
        atom = gemmi.Atom()
        atom.name = result.atom_names[i]
        atom.element = gemmi.Element(element_symbol(result.atom_elements[i]))
        atom.pos = gemmi.Position(*result.coords[i].tolist())
        atom.occ = 1.0
        atom.b_iso = float(result.plddt_per_atom[i]) * 100.0
        residues[key].add_atom(atom)
    for (chain_idx, _), res in residues.items():
        chains[result.chain_ids[chain_idx]].add_residue(res)
    model = gemmi.Model(1)
    for chain in chains.values():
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
    for bond_idx, (a_idx, b_idx) in enumerate(result.explicit_bonds, 1):
        conn = gemmi.Connection()
        conn.name = f"covale{bond_idx}"
        conn.type = gemmi.ConnectionType.Covale
        res_a = int(result.atom_residue_index[a_idx])
        res_b = int(result.atom_residue_index[b_idx])
        chain_a = result.chain_ids[int(result.atom_chain_index[a_idx])]
        chain_b = result.chain_ids[int(result.atom_chain_index[b_idx])]
        res_name_a = (
            result.atom_residue_names[a_idx]
            if has_atom_res_names
            else residues[(int(result.atom_chain_index[a_idx]), res_a)].name
        )
        res_name_b = (
            result.atom_residue_names[b_idx]
            if has_atom_res_names
            else residues[(int(result.atom_chain_index[b_idx]), res_b)].name
        )
        conn.partner1 = gemmi.AtomAddress(
            chain_a, gemmi.SeqId(res_a + 1, " "), res_name_a, result.atom_names[a_idx]
        )
        conn.partner2 = gemmi.AtomAddress(
            chain_b, gemmi.SeqId(res_b + 1, " "), res_name_b, result.atom_names[b_idx]
        )
        structure.connections.append(conn)
    path = Path(path)
    structure.make_mmcif_document().write_file(str(path))
    return path
