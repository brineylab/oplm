"""Two gloo ranks on CPU: DDP-wrapped fold head, checkpoint at step 2, exact resume to step 4."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from oplm.config import serialize_config
from oplm.fold.data.complex import ChainInfo, MolecularComplex, complex_to_row, rows_to_table
from oplm.fold.data.vocab import RNA_RES_TYPES, UNK_RES_TYPE, MolType, encode_atom_name
from tests.fold.helpers import tiny_fold_run_cfg, tiny_lm
from tests.training.test_e2e_hsdp import _child_env

pytestmark = pytest.mark.slow


def _launch(cfg: Any, result: Path) -> list[dict[str, Any]]:
    result.mkdir(parents=True)
    config = result / "run.yaml"
    config.write_text(serialize_config(cfg))
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=2",
        "--rdzv_backend=c10d",
        "--rdzv_endpoint=localhost:0",
        str(Path(__file__).with_name("_train_worker.py")),
        str(config),
        str(result),
    ]
    completed = subprocess.run(
        command, env=_child_env(), capture_output=True, text=True, timeout=600
    )
    (result / "stdout.log").write_text(completed.stdout)
    (result / "stderr.log").write_text(completed.stderr)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return [json.loads((result / f"rank{rank}.json").read_text()) for rank in (0, 1)]


def test_two_rank_training_checkpoints_and_resumes_the_example_stream(
    tmp_path: Path, fixture_dataset: Path
) -> None:
    lm_dir = tmp_path / "lm"
    tiny_lm().save_pretrained(lm_dir)
    full = _launch(
        tiny_fold_run_cfg(
            tmp_path / "full", fixture_dataset, lm_dir, max_steps=4, batch_size=1, ema_decay=0.5
        ),
        tmp_path / "full-result",
    )
    first = _launch(
        tiny_fold_run_cfg(
            tmp_path / "split",
            fixture_dataset,
            lm_dir,
            max_steps=2,
            batch_size=1,
            save_every=2,
            ema_decay=0.5,
        ),
        tmp_path / "first-result",
    )
    ckpt = tmp_path / "split" / "checkpoint-2"
    assert (ckpt / "ema.pt").is_file()
    second = _launch(
        tiny_fold_run_cfg(
            tmp_path / "split",
            fixture_dataset,
            lm_dir,
            max_steps=4,
            batch_size=1,
            save_every=2,
            ema_decay=0.5,
            resume_from=str(ckpt),
        ),
        tmp_path / "second-result",
    )
    for rank in (0, 1):
        assert full[rank]["is_ddp"] and full[rank]["world_size"] == 2
        assert full[rank]["all_losses_finite"] and second[rank]["all_losses_finite"]
        assert second[rank]["resumed_from_step"] == 2 and second[rank]["global_step"] == 4
        assert first[rank]["ids"] + second[rank]["ids"] == full[rank]["ids"]
        assert second[rank]["ema_n_averaged"] == 4
    assert full[0]["ids"] != full[1]["ids"]  # the ranks see different stripes
    # In-model draws are per rank: FoldTask.build_model seeds the global RNG with seed + rank.
    # The seeds are the direct check (the draws also diverge from data-dependent consumption,
    # e.g. the LM-input mask shape); sigma is continuous, so equal per-step values on both ranks
    # would still mean identical RNG streams.
    assert full[1]["initial_seed"] == full[0]["initial_seed"] + 1
    assert len(full[0]["sigma_mean"]) == len(full[1]["sigma_mean"]) == 4
    assert full[0]["sigma_mean"] != full[1]["sigma_mean"]
    assert len(full[0]["loops"]) == len(full[1]["loops"]) == 4
    assert full[0]["loops"] == full[1]["loops"]
    assert first[0]["loops"] + second[0]["loops"] == full[0]["loops"]


def test_two_rank_stage1_muon_edr_and_frozen_confidence(
    tmp_path: Path, fixture_dataset: Path
) -> None:
    """Two-rank DDP trains Stage-1 (no-LM, frozen confidence, EDR, head-wise Muon) cleanly."""
    cfg = tiny_fold_run_cfg(
        tmp_path / "stage1", fixture_dataset, tmp_path / "unused-lm", max_steps=2, batch_size=1
    )
    cfg.train.optimizer = "muon"
    cfg.train.muon_per_head = True
    cfg.train.muon_adjust_lr_fn = "match_rms_adamw"
    assert cfg.fold is not None and cfg.fold.model is not None
    cfg.fold.lm = None
    cfg.fold.loss_confidence = 0.0
    cfg.fold.model = {
        **cfg.fold.model,
        "edr_enabled": True,
        "edr_train_max_passes": 5,
        "confidence_enabled": True,
    }
    res = _launch(cfg, tmp_path / "stage1-result")
    for rank in (0, 1):
        assert res[rank]["is_ddp"] and res[rank]["world_size"] == 2
        assert res[rank]["all_losses_finite"]
        assert len(res[rank]["edr_passes"]) == 2
        assert all(p is not None and 1 <= p <= 5 for p in res[rank]["edr_passes"])
    assert res[0]["loops"] == res[1]["loops"]
    assert res[0]["edr_passes"] == res[1]["edr_passes"]


def _write_all_atom_multimer_shards(root: Path, prot) -> Path:
    """Write two v2 shards with protein homodimer + RNA + bonded symmetric ligand + ion."""
    root.mkdir(parents=True, exist_ok=True)
    p_tok = prot.num_tokens
    p_atom = prot.num_atoms

    def build(entry_id: str) -> MolecularComplex:
        next_uid = int(prot.atom_ref_space_uid.max()) + 1
        next_ent = int(prot.token_entity_id.max()) + 1
        tok_res_type = list(prot.token_res_type.tolist())
        tok_mol_type = list(prot.token_mol_type.tolist())
        tok_asym_id = list(prot.token_asym_id.tolist())
        tok_entity_id = list(prot.token_entity_id.tolist())
        tok_sym_id = list(prot.token_sym_id.tolist())
        tok_residue_idx = list(prot.token_residue_index.tolist())
        tok_center = list(prot.token_center_atom.tolist())
        tok_rep = list(prot.token_rep_atom.tolist())
        tok_start = list(prot.token_atom_start.tolist())
        tok_count = list(prot.token_atom_count.tolist())
        tok_frame = prot.token_frame_atoms.tolist()
        tok_frame_valid = list(prot.token_frame_valid.tolist())
        tok_lm_pos = list(prot.token_lm_pos.tolist())
        chains = list(prot.chains)
        atom_coords = prot.atom_coords.tolist()
        atom_resolved = list(prot.atom_resolved.tolist())
        atom_plddt = list(prot.atom_plddt.tolist())
        atom_element = list(prot.atom_element.tolist())
        atom_charge = list(prot.atom_charge.tolist())
        atom_names = prot.atom_name_chars.tolist()
        atom_ref_pos = prot.atom_ref_pos.tolist()
        atom_uid = list(prot.atom_ref_space_uid.tolist())
        tb_src: list[int] = list(prot.token_bonds_src.tolist())
        tb_dst: list[int] = list(prot.token_bonds_dst.tolist())
        ab_src: list[int] = list(prot.atom_bonds_src.tolist())
        ab_dst: list[int] = list(prot.atom_bonds_dst.tolist())

        # Homodimer copy B.
        shift = np.asarray([9.0, -3.0, 2.0], dtype=np.float32)
        b_asym = len(chains)
        chains.append(ChainInfo("B", int(MolType.PROTEIN), prot.chains[0].protein_sequence))
        for i in range(p_tok):
            s, cnt = int(prot.token_atom_start[i]), int(prot.token_atom_count[i])
            base = len(atom_coords)
            tok_res_type.append(int(prot.token_res_type[i]))
            tok_mol_type.append(int(prot.token_mol_type[i]))
            tok_asym_id.append(b_asym)
            tok_entity_id.append(int(prot.token_entity_id[i]))
            tok_sym_id.append(1)
            tok_residue_idx.append(int(prot.token_residue_index[i]))
            tok_center.append(base + int(prot.token_center_atom[i]) - s)
            tok_rep.append(base + int(prot.token_rep_atom[i]) - s)
            tok_start.append(base)
            tok_count.append(cnt)
            f_row = prot.token_frame_atoms[i]
            tok_frame.append([base + int(f_row[k]) - s for k in range(3)])
            tok_frame_valid.append(bool(prot.token_frame_valid[i]))
            tok_lm_pos.append(int(prot.token_lm_pos[i]))
            for j in range(cnt):
                a_src = s + j
                atom_coords.append((prot.atom_coords[a_src] + shift).tolist())
                atom_resolved.append(bool(prot.atom_resolved[a_src]))
                atom_plddt.append(float(prot.atom_plddt[a_src]))
                atom_element.append(int(prot.atom_element[a_src]))
                atom_charge.append(int(prot.atom_charge[a_src]))
                atom_names.append(prot.atom_name_chars[a_src].tolist())
                atom_ref_pos.append(prot.atom_ref_pos[a_src].tolist())
                atom_uid.append(next_uid)
            next_uid += 1

        # RNA residue (23 heavy atoms).
        rna_asym = len(chains)
        rna_ent = next_ent
        next_ent += 1
        chains.append(ChainInfo("R", int(MolType.RNA), ""))
        base = len(atom_coords)
        offsets = np.array(
            [[(j % 5) * 1.2, ((j // 5) % 5) * 1.2, (j // 25) * 1.2] for j in range(23)],
            dtype=np.float32,
        )
        offsets[1] = np.array([1.4, 0.0, 0.0], dtype=np.float32)
        offsets[2] = np.array([0.0, 1.5, 0.0], dtype=np.float32)
        centered = offsets - offsets.mean(axis=0, keepdims=True)
        tok_res_type.append(RNA_RES_TYPES["A"])
        tok_mol_type.append(int(MolType.RNA))
        tok_asym_id.append(rna_asym)
        tok_entity_id.append(rna_ent)
        tok_sym_id.append(0)
        tok_residue_idx.append(0)
        tok_center.append(base)
        tok_rep.append(base + 1)
        tok_start.append(base)
        tok_count.append(23)
        tok_frame.append([base, base + 1, base + 2])
        tok_frame_valid.append(True)
        tok_lm_pos.append(-1)
        for j in range(23):
            atom_coords.append((np.array([0.0, 4.0, 1.0], dtype=np.float32) + offsets[j]).tolist())
            atom_resolved.append(True)
            atom_plddt.append(1.0)
            atom_element.append(7 if j % 4 == 0 else (8 if j % 4 == 1 else 6))
            atom_charge.append(0)
            atom_names.append(list(encode_atom_name(f"N{j:02d}" if j % 2 == 0 else f"C{j:02d}")))
            atom_ref_pos.append(centered[j].tolist())
            atom_uid.append(next_uid)
        next_uid += 1

        # 4-atom symmetric covalently bonded ligand.
        lig_asym = len(chains)
        lig_ent = next_ent
        next_ent += 1
        chains.append(ChainInfo("L", int(MolType.LIGAND), ""))
        lig_uid = next_uid
        next_uid += 1
        lig_tok_start = len(tok_res_type)
        lig_atom_start = len(atom_coords)
        lig_xyz = np.array(
            [[2.0, 2.0, 0.0], [2.0, 4.4, 0.0], [3.4, 2.0, 0.5], [3.4, 4.4, 0.5]], dtype=np.float32
        )
        lig_ref = lig_xyz - lig_xyz.mean(axis=0, keepdims=True)
        for j, (name, elem) in enumerate((("C1", 6), ("C2", 6), ("O1", 8), ("O2", 8))):
            a_idx = len(atom_coords)
            tok_res_type.append(UNK_RES_TYPE)
            tok_mol_type.append(int(MolType.LIGAND))
            tok_asym_id.append(lig_asym)
            tok_entity_id.append(lig_ent)
            tok_sym_id.append(0)
            tok_residue_idx.append(0)
            tok_center.append(a_idx)
            tok_rep.append(a_idx)
            tok_start.append(a_idx)
            tok_count.append(1)
            tok_frame.append([lig_atom_start, lig_atom_start + 1, lig_atom_start + 2])
            tok_frame_valid.append(True)
            tok_lm_pos.append(-1)
            atom_coords.append(lig_xyz[j].tolist())
            atom_resolved.append(True)
            atom_plddt.append(1.0)
            atom_element.append(elem)
            atom_charge.append(0)
            atom_names.append(list(encode_atom_name(name)))
            atom_ref_pos.append(lig_ref[j].tolist())
            atom_uid.append(lig_uid)
        for u, v in ((0, 1), (0, 2), (1, 3)):
            tb_src.append(lig_tok_start + u)
            tb_dst.append(lig_tok_start + v)
            ab_src.append(lig_atom_start + u)
            ab_dst.append(lig_atom_start + v)
        tb_src.append(0)
        tb_dst.append(lig_tok_start)
        ab_src.append(int(prot.token_center_atom[0]))
        ab_dst.append(lig_atom_start)
        a0, a1, a2, a3 = (lig_atom_start + k for k in range(4))
        sym_groups = np.asarray([a0, a1, a2, a3, a1, a0, a3, a2], dtype=np.int32)
        sym_offsets = np.asarray([0, 4, 2], dtype=np.int32)

        # Single-atom Zn2+ ion.
        ion_asym = len(chains)
        chains.append(ChainInfo("Z", int(MolType.LIGAND), ""))
        ion_atom = len(atom_coords)
        tok_res_type.append(UNK_RES_TYPE)
        tok_mol_type.append(int(MolType.LIGAND))
        tok_asym_id.append(ion_asym)
        tok_entity_id.append(next_ent)
        tok_sym_id.append(0)
        tok_residue_idx.append(0)
        tok_center.append(ion_atom)
        tok_rep.append(ion_atom)
        tok_start.append(ion_atom)
        tok_count.append(1)
        tok_frame.append([ion_atom, ion_atom, ion_atom])
        tok_frame_valid.append(False)
        tok_lm_pos.append(-1)
        atom_coords.append([1.0, 3.0, 2.0])
        atom_resolved.append(True)
        atom_plddt.append(1.0)
        atom_element.append(30)
        atom_charge.append(2)
        atom_names.append(list(encode_atom_name("ZN")))
        atom_ref_pos.append([0.0, 0.0, 0.0])
        atom_uid.append(next_uid)

        assert p_atom > 0
        return MolecularComplex(
            id=entry_id,
            is_distillation=False,
            token_res_type=np.asarray(tok_res_type, dtype=np.int8),
            token_mol_type=np.asarray(tok_mol_type, dtype=np.int8),
            token_asym_id=np.asarray(tok_asym_id, dtype=np.int32),
            token_entity_id=np.asarray(tok_entity_id, dtype=np.int32),
            token_sym_id=np.asarray(tok_sym_id, dtype=np.int32),
            token_residue_index=np.asarray(tok_residue_idx, dtype=np.int32),
            token_center_atom=np.asarray(tok_center, dtype=np.int32),
            token_rep_atom=np.asarray(tok_rep, dtype=np.int32),
            token_atom_start=np.asarray(tok_start, dtype=np.int32),
            token_atom_count=np.asarray(tok_count, dtype=np.int32),
            token_frame_atoms=np.asarray(tok_frame, dtype=np.int32),
            token_frame_valid=np.asarray(tok_frame_valid, dtype=np.bool_),
            token_lm_pos=np.asarray(tok_lm_pos, dtype=np.int32),
            atom_coords=np.asarray(atom_coords, dtype=np.float32),
            atom_resolved=np.asarray(atom_resolved, dtype=np.bool_),
            atom_plddt=np.asarray(atom_plddt, dtype=np.float32),
            atom_element=np.asarray(atom_element, dtype=np.uint8),
            atom_charge=np.asarray(atom_charge, dtype=np.int8),
            atom_name_chars=np.asarray(atom_names, dtype=np.uint8),
            atom_ref_pos=np.asarray(atom_ref_pos, dtype=np.float32),
            atom_ref_space_uid=np.asarray(atom_uid, dtype=np.int32),
            token_bonds_src=np.asarray(tb_src, dtype=np.int32),
            token_bonds_dst=np.asarray(tb_dst, dtype=np.int32),
            atom_bonds_src=np.asarray(ab_src, dtype=np.int32),
            atom_bonds_dst=np.asarray(ab_dst, dtype=np.int32),
            chains=chains,
            sym_atom_groups=sym_groups,
            sym_group_offsets=sym_offsets,
        )

    for shard_idx in range(2):
        rows = [complex_to_row(build(f"aa_{shard_idx}_{row_idx}")) for row_idx in range(2)]
        pq.write_table(
            rows_to_table(rows), root / f"shard-0000{shard_idx}.parquet", row_group_size=1
        )
    return root


def test_two_rank_all_atom_multimer_ddp_step_with_bonds_and_homomers(
    tmp_path: Path, parsed
) -> None:
    """2-rank gloo DDP trains all-atom multimer shards with Muon, bonds, interface MSE, homomers."""
    lm_dir = tmp_path / "lm"
    tiny_lm().save_pretrained(lm_dir)
    shard_dir = _write_all_atom_multimer_shards(
        tmp_path / "aa_shards", parsed("1crn").select_tokens(np.arange(6))
    )
    cfg = tiny_fold_run_cfg(tmp_path / "aa_ddp", shard_dir, lm_dir, max_steps=2, batch_size=1)
    cfg.train.optimizer = "muon"
    cfg.train.muon_per_head = True
    cfg.train.muon_adjust_lr_fn = "match_rms_adamw"
    assert cfg.fold is not None
    cfg.fold.crop_size = 32
    cfg.fold.loss_bond = 1.0
    cfg.fold.interface_mse_weight = 0.5
    cfg.fold.loss_confidence = 1e-4
    cfg.fold.diffusion_samples = 2
    cfg.fold.diffusion_microbatch = 1
    cfg.fold.confidence_rollout_steps = 1
    res = _launch(cfg, tmp_path / "aa_ddp_result")
    for rank in (0, 1):
        assert res[rank]["is_ddp"] and res[rank]["world_size"] == 2
        assert res[rank]["all_losses_finite"]
        assert len(res[rank]["bond_losses"]) == 2
        assert all(val >= 0.0 for val in res[rank]["bond_losses"])
    assert res[0]["ids"] != res[1]["ids"]
    assert res[0]["loops"] == res[1]["loops"]


def test_two_rank_moe_muon_ema_biases_stay_identical(tmp_path: Path, fixture_dataset: Path) -> None:
    """Two-rank gloo DDP keeps MoE parameters, router biases, and EMA buffers rank-identical."""
    import torch

    lm_dir = tmp_path / "lm"
    tiny_lm().save_pretrained(lm_dir)
    cfg = tiny_fold_run_cfg(
        tmp_path / "moe_ddp",
        fixture_dataset,
        lm_dir,
        max_steps=2,
        batch_size=1,
        ema_decay=0.5,
    )
    cfg.train.optimizer = "muon"
    assert cfg.fold is not None and cfg.fold.model is not None
    cfg.fold.diffusion_samples = 2
    cfg.fold.diffusion_microbatch = 1
    cfg.fold.confidence_rollout_steps = 1
    cfg.fold.model = {
        **cfg.fold.model,
        "trunk_block_type": "pairformer",
        "pair_ffn_type": "moe",
        "single_ffn_type": "moe",
        "diffusion_ffn_type": "moe",
        "interaction_constraints_enabled": True,
        "moe_num_shared": 1,
        "moe_num_routed": 4,
        "moe_top_k": 2,
        "moe_diversity_floor": 4.0,
        "moe_bias_lr_global": 0.02,
        "moe_bias_lr_group": 0.01,
    }
    out_dir = tmp_path / "moe_ddp_result"
    res = _launch(cfg, out_dir)
    for rank in (0, 1):
        assert res[rank]["is_ddp"] and res[rank]["world_size"] == 2
        assert res[rank]["all_losses_finite"]
        assert res[rank]["ema_n_averaged"] == 2
    assert res[0]["ids"] != res[1]["ids"]
    assert res[0]["loops"] == res[1]["loops"]

    s0 = torch.load(out_dir / "rank0_state.pt", weights_only=True)
    s1 = torch.load(out_dir / "rank1_state.pt", weights_only=True)
    assert s0["biases"] and set(s0["biases"]) == set(s1["biases"])
    assert set(s0["params"]) == set(s1["params"])
    assert s0["ema_biases"] is not None and s1["ema_biases"] is not None
    assert s0["ema_params"] is not None and s1["ema_params"] is not None

    for key in s0["params"]:
        torch.testing.assert_close(s0["params"][key], s1["params"][key], msg=f"param {key}")
    for key in s0["ema_params"]:
        torch.testing.assert_close(
            s0["ema_params"][key], s1["ema_params"][key], msg=f"ema param {key}"
        )
    for key in s0["biases"]:
        assert s0["biases"][key].abs().max().item() > 0.0, f"{key} did not update"
        torch.testing.assert_close(s0["biases"][key], s1["biases"][key], msg=f"bias {key}")
        torch.testing.assert_close(
            s0["ema_biases"][key], s1["ema_biases"][key], msg=f"ema bias {key}"
        )
        assert not torch.equal(s0["biases"][key], s0["ema_biases"][key]), (
            f"{key} EMA buffer matched live buffer identically"
        )
