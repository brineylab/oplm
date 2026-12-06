"""OPLMFold training memory sweep: peak allocated GiB across crop lengths on one GPU.

Runs a full checkpointed training step (forward, backward, AdamW step) with randomly initialized
head weights and synthetic protein crops (globular 3-D coordinates with valid N/CA/C frames and
realistic < 15 A neighbor density) plus random bf16 frozen-LM hidden states. Each crop starts from
a reset dynamo cache and runs twice: the first compiles FlexAttention and initializes AdamW state;
the second resets peak CUDA memory stats and is recorded. A width stops at its first OOM.

    python docs/fold/training_memory_sweep.py --out train_sweep.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from oplm.fold.configuration_fold import FoldConfig
from oplm.fold.data.ccd import PROTEIN_RES_TYPES, ReferenceConformers
from oplm.fold.data.collate import FoldBatch, collate_examples
from oplm.fold.data.complex import ChainInfo, from_chains_and_atoms
from oplm.fold.data.featurize import featurize_complex
from oplm.fold.modeling_fold import FoldTrainOutput, OplmForFolding, TrainSettings
from oplm.fold.predict import prefer_expandable_segments

GIB = 2**30
AMINO = "ACDEFGHIKLMNPQRSTVWY"
_ONE_TO_THREE = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}


def synthetic_protein_batch(
    batch_size: int,
    crop_size: int,
    *,
    atoms_per_token_budget: int,
    conformers: ReferenceConformers,
    seed: int = 0,
) -> FoldBatch:
    """Build a globular synthetic protein ``FoldBatch`` with valid frames and realistic packing."""
    rng = np.random.default_rng(seed)
    examples = []
    radius = 2.2 * (crop_size ** (1.0 / 3.0))
    for b in range(batch_size):
        seq = "".join(AMINO[int(i)] for i in rng.integers(0, len(AMINO), size=crop_size))
        coords_list: list[np.ndarray] = []
        # Fibonacci-sphere radial layering gives realistic protein packing (~100-250 atoms < 15 A).
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for i, aa in enumerate(seq):
            tmpl = conformers[PROTEIN_RES_TYPES[_ONE_TO_THREE[aa]]]
            frac = (i + 0.5) / crop_size
            r = radius * (frac ** (1.0 / 3.0))
            y = 1.0 - 2.0 * ((i * 0.61803398875) % 1.0)
            rad_xz = math.sqrt(max(1.0 - y * y, 0.0))
            theta = golden * i
            center = np.array(
                [r * rad_xz * math.cos(theta), r * y, r * rad_xz * math.sin(theta)],
                dtype=np.float32,
            )
            coords_list.append(tmpl.positions.astype(np.float32) + center[None, :])
        atom_coords = np.concatenate(coords_list, axis=0)
        atom_resolved = np.ones(atom_coords.shape[0], dtype=np.bool_)
        complex_obj = from_chains_and_atoms(
            id=f"synth_{crop_size}_{b}",
            chains=[ChainInfo(chain_id="A", entity_id=0, sym_id=0, sequence=seq)],
            atom_coords=atom_coords,
            atom_resolved=atom_resolved,
            conformers=conformers,
        )
        examples.append(featurize_complex(complex_obj, conformers=conformers))
    return collate_examples(
        examples,
        crop_size=crop_size,
        atoms_per_token_budget=atoms_per_token_budget,
    )


def run_case(
    model: OplmForFolding,
    optimizer: torch.optim.Optimizer,
    *,
    crop: int,
    batch_size: int,
    settings: TrainSettings,
    loops: int,
    atoms_per_token_budget: int,
    conformers: ReferenceConformers,
) -> dict[str, Any]:
    """One crop-length training case: warmup step (compile + AdamW state), then measured step."""
    cfg = model.config
    rec: dict[str, Any] = {
        "width": cfg.pair_width,
        "crop": crop,
        "batch_size": batch_size,
        "loops": loops,
        "grad_loops": cfg.recurrence_grad_loops,
        "diffusion_samples": settings.diffusion_samples,
        "diffusion_microbatch": settings.diffusion_microbatch,
        "atoms_per_token_budget": atoms_per_token_budget,
        "pair_unit_gib": batch_size * crop * crop * cfg.pair_width * 2 / GIB,
    }
    torch._dynamo.reset()
    try:
        batch = synthetic_protein_batch(
            batch_size,
            crop,
            atoms_per_token_budget=atoms_per_token_budget,
            conformers=conformers,
        ).to("cuda")
        lm_shape = (batch_size, crop, cfg.lm_num_hidden_states, cfg.lm_hidden_size)
        mask = batch.features.token_mask.to(torch.bfloat16)[..., None, None]
        lm_states = torch.randn(lm_shape, device="cuda", dtype=torch.bfloat16) * mask
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            if step == 1:
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            out = model(
                batch.features,
                targets=batch.targets,
                train=settings,
                lm_hidden_states=lm_states,
                num_loops=loops,
                generator=torch.Generator(device="cuda").manual_seed(step),
            )
            assert isinstance(out, FoldTrainOutput)
            out.loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            loss_val = float(out.loss.detach())
            del out
        rec.update(
            status="ok",
            seconds=elapsed,
            loss=loss_val,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / GIB,
        )
    except torch.cuda.OutOfMemoryError as exc:
        optimizer.zero_grad(set_to_none=True)
        rec.update(status="oom", error=str(exc)[:200])
    torch.cuda.empty_cache()
    return rec


def environment() -> dict[str, Any]:
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        rev = None
    try:
        from importlib.metadata import version

        cueq = version("cuequivariance-torch")
    except Exception:  # noqa: BLE001  # optional dependency
        cueq = None
    return {
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0),
        "total_gib": torch.cuda.get_device_properties(0).total_memory / GIB,
        "torch": torch.__version__,
        "cuequivariance_torch": cueq,
        "git": rev,
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--out", required=True)
    p.add_argument("--widths", default="256")
    p.add_argument("--crops", default="384,512,768,1024,1280,1536,1792,2048")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--diffusion-samples", type=int, default=8)
    p.add_argument("--diffusion-microbatch", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=2)
    p.add_argument("--loops", type=int, default=3)
    p.add_argument("--grad-loops", type=int, default=2)
    p.add_argument("--trunk-blocks", type=int, default=24)
    p.add_argument("--atoms-per-token-budget", type=int, default=14)
    p.add_argument("--no-checkpoint", action="store_true")
    args = p.parse_args()

    prefer_expandable_segments()
    conformers = ReferenceConformers.load()
    settings = TrainSettings(
        diffusion_samples=args.diffusion_samples,
        diffusion_microbatch=args.diffusion_microbatch,
        confidence_rollout_steps=args.rollout_steps,
    )
    out_path = Path(args.out)
    report: dict[str, Any] = {
        "env": environment(),
        "checkpointing": not args.no_checkpoint,
        "params_gib": {},
        "cases": [],
    }

    def emit(rec: dict[str, Any]) -> None:
        report["cases"].append(rec)
        keys = ("width", "crop", "batch_size", "status", "peak_allocated_gib", "seconds")
        print(json.dumps({k: rec[k] for k in keys if k in rec}), flush=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for width in map(int, args.widths.split(",")):
        cfg = FoldConfig(
            pair_width=width,
            trunk_blocks=args.trunk_blocks,
            recurrence_grad_loops=args.grad_loops,
            lm_hidden_size=1152,  # ESM-C 600M: 36 blocks -> 37 hidden states
            lm_num_hidden_states=37,
        )
        model = OplmForFolding(cfg).to("cuda").train()
        if not args.no_checkpoint:
            model.gradient_checkpointing_enable()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        torch.cuda.synchronize()
        report["params_gib"][width] = torch.cuda.memory_allocated() / GIB
        for crop in map(int, args.crops.split(",")):
            rec = run_case(
                model,
                optimizer,
                crop=crop,
                batch_size=args.batch_size,
                settings=settings,
                loops=args.loops,
                atoms_per_token_budget=args.atoms_per_token_budget,
                conformers=conformers,
            )
            emit(rec)
            if rec["status"] != "ok":
                break
        del model, optimizer
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
