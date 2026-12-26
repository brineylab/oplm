"""Two-rank fold training worker: trains from a resolved YAML and records the example stream."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path


def main(config_path: str, result_dir: str) -> None:
    import torch

    from oplm.config import load_config
    from oplm.fold.training import FoldTask
    from oplm.training.trainer import Trainer
    from tests.training.conftest import FullRecordingCallback

    cfg = load_config(["--config", config_path])
    callback = FullRecordingCallback()

    class _Recording(FoldTask):
        ids: list[list[str]] = []
        # Per micro-step in-model draws; the callback's train_logs only fire on the main process.
        loops: list[float] = []
        edr_passes: list[int | None] = []
        sigma_mean: list[float] = []
        bond_losses: list[float] = []

        def step(self, model, batch):
            seen_edr: list[int | None] = []
            orig_forward = model.forward

            def _capture_forward(*args, **kwargs):
                seen_edr.append(kwargs.get("edr_passes"))
                return orig_forward(*args, **kwargs)

            model.forward = _capture_forward
            try:
                result = super().step(model, batch)
            finally:
                model.forward = orig_forward
            self.ids.append(list(batch.ids))
            self.loops.append(result.metrics["loops"])
            self.edr_passes.append(seen_edr[-1] if seen_edr else None)
            self.sigma_mean.append(result.metrics["sigma_mean"])
            if "bond" in result.metrics:
                self.bond_losses.append(result.metrics["bond"])
            return result

    task = _Recording()
    trainer = Trainer(cfg, task=task, callbacks=[callback])
    rank = trainer.accelerator.process_index
    seed = torch.initial_seed()  # FoldTask.build_model reseeds as train.seed + rank
    resumed_from = trainer.global_step
    trainer.train()
    losses = [m["train/loss"] for _, m in callback.train_logs]
    payload = {
        "rank": rank,
        "world_size": trainer.accelerator.num_processes,
        "resumed_from_step": resumed_from,
        "global_step": trainer.global_step,
        "ids": task.ids,
        "all_losses_finite": all(math.isfinite(x) for x in losses),
        "initial_seed": seed,
        "loops": task.loops,
        "edr_passes": task.edr_passes,
        "sigma_mean": task.sigma_mean,
        "bond_losses": task.bond_losses,
        "ema_n_averaged": None if trainer._ema is None else int(trainer._ema.n_averaged),
        "is_ddp": type(trainer.model).__name__ == "DistributedDataParallel",
    }
    # Trainer.train() already ran accelerator.end_training(), so no barrier/teardown here.
    from oplm.fold.moe import GeometricMoE

    unwrapped = trainer._unwrapped_model
    has_moe = any(isinstance(m, GeometricMoE) for m in unwrapped.modules())
    if has_moe:
        state_payload = {
            "params": {k: v.detach().cpu() for k, v in unwrapped.named_parameters()},
            "biases": {
                k: v.detach().cpu()
                for k, v in unwrapped.named_buffers()
                if k.endswith(("bias_global", "bias_group"))
            },
            "ema_params": (
                None
                if trainer._ema is None
                else {k: v.detach().cpu() for k, v in trainer._ema.module.named_parameters()}
            ),
            "ema_biases": (
                None
                if trainer._ema is None
                else {
                    k: v.detach().cpu()
                    for k, v in trainer._ema.module.named_buffers()
                    if k.endswith(("bias_global", "bias_group"))
                }
            ),
        }
        torch.save(state_payload, Path(result_dir, f"rank{rank}_state.pt"))
    Path(result_dir, f"rank{rank}.json").write_text(json.dumps(payload))


if __name__ == "__main__":
    try:
        main(sys.argv[1], sys.argv[2])
    except (ValueError, RuntimeError) as exc:
        Path(sys.argv[2], f"rank{os.environ.get('RANK', '0')}.error").write_text(str(exc))
        raise
