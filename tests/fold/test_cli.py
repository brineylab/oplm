"""`oplm fold` command group: predict, eval, compare, and proof config loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from oplm.cli import app
from oplm.config import serialize_config
from tests.cli_output import plain
from tests.fold.helpers import tiny_fold_config, tiny_fold_run_cfg, tiny_lm

runner = CliRunner()


def test_fold_help_lists_only_predict_eval_and_compare() -> None:
    result = runner.invoke(app, ["fold", "--help"])
    assert result.exit_code == 0, result.output
    out = plain(result.output)
    for kept in ("predict", "eval", "compare"):
        assert kept in out
    for removed in (
        "bench-kernels",
        "make-fixtures",
        "measure",
        "preprocess",
        "eval-sets",
        "eval-coevolution",
        "train",
    ):
        assert removed not in out


def test_predict_cli_writes_a_cif(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    from oplm.fold import OplmForFolding

    torch.manual_seed(0)
    cfg = tiny_fold_config(
        plddt_bins=10,
        pae_bins=8,
        pde_bins=8,
        confidence_dist_bins=5,
        distogram_bins=8,
        inference_num_steps=2,
        inference_num_loops=1,
        lm_hidden_size=32,
        lm_num_hidden_states=3,
    )
    OplmForFolding(cfg).save_pretrained(tmp_path / "head")
    tiny_lm().save_pretrained(tmp_path / "lm")
    out = tmp_path / "pred.cif"
    args = ["fold", "predict", "MKV", "B:GG", "--model", str(tmp_path / "head")]
    args += ["--lm", str(tmp_path / "lm"), "--out", str(out), "--seed", "0", "--device", "cpu"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert out.exists() and "pTM" in plain(result.output)


def test_predict_cli_input_recipe_and_ccd(tmp_path: Path) -> None:
    import yaml

    gemmi = pytest.importorskip("gemmi")
    from oplm.fold import OplmForFolding

    torch.manual_seed(0)
    cfg = tiny_fold_config(
        plddt_bins=10,
        pae_bins=8,
        pde_bins=8,
        confidence_dist_bins=5,
        distogram_bins=8,
        inference_num_steps=2,
        inference_num_loops=1,
        lm_hidden_size=32,
        lm_num_hidden_states=3,
    )
    OplmForFolding(cfg).save_pretrained(tmp_path / "head")
    tiny_lm().save_pretrained(tmp_path / "lm")
    ccd = tmp_path / "ccd.cif"
    ccd.write_text(
        "data_ZN\n"
        "_chem_comp.id ZN\n"
        "_chem_comp_atom.comp_id ZN\n"
        "_chem_comp_atom.atom_id ZN\n"
        "_chem_comp_atom.type_symbol ZN\n"
        "_chem_comp_atom.charge 2\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal 0.0\n"
        "_chem_comp_atom.pdbx_model_Cartn_y_ideal 0.0\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal 0.0\n"
    )
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            {
                "polymers": [{"chain_id": "A", "mol_type": "protein", "sequence": "MK"}],
                "ligands": [{"chain_id": "Z", "ccd": "ZN"}],
            }
        )
    )
    out = tmp_path / "complex.cif"
    args = [
        "fold",
        "predict",
        "--input",
        str(recipe),
        "--ccd",
        str(ccd),
        "--model",
        str(tmp_path / "head"),
        "--lm",
        str(tmp_path / "lm"),
        "--out",
        str(out),
        "--seed",
        "0",
        "--device",
        "cpu",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    st = gemmi.read_structure(str(out))
    assert {ch.name for ch in st[0]} == {"A", "Z"}
    assert st[0][1][0].name == "ZN" and st[0][1][0][0].element.name == "Zn"


def test_predict_cli_rejects_both_or_neither_chains_and_input(tmp_path: Path) -> None:
    model_dir = tmp_path / "head"
    out = tmp_path / "out.cif"
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("{}")

    neither = runner.invoke(app, ["fold", "predict", "--model", str(model_dir), "--out", str(out)])
    assert neither.exit_code != 0

    both = runner.invoke(
        app,
        [
            "fold",
            "predict",
            "MKV",
            "--input",
            str(recipe),
            "--model",
            str(model_dir),
            "--out",
            str(out),
        ],
    )
    assert both.exit_code != 0


def test_oplm_train_runs_a_tiny_cpu_fold_run_from_a_config(
    tmp_path: Path, fixture_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    lm_dir = tmp_path / "lm"
    tiny_lm().save_pretrained(lm_dir)
    cfg = tiny_fold_run_cfg(tmp_path / "run", fixture_dataset, lm_dir, max_steps=2, save_every=2)
    config = tmp_path / "run.yaml"
    config.write_text(serialize_config(cfg))
    result = runner.invoke(app, ["train", "--config", str(config), "train.max_steps=2"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "run" / "checkpoint-2" / "hf" / "config.json").is_file()


def test_proof_config_loads() -> None:
    from oplm.config import load_config
    from oplm.slurm.config import load_slurm_config

    path = Path("configs/fold/proof-w256.yaml")
    cfg = load_config(["--config", str(path)])
    assert cfg.fold is not None and cfg.fold.model["pair_width"] == 256
    assert cfg.train.optimizer == "adamw" and cfg.train.ema_decay == 0.999
    assert cfg.train.adamw_lr_mult == 1.0
    assert cfg.train.weight_decay_to_init == 0.0
    assert cfg.train.embedding_weight_decay == 0.0
    assert cfg.fold.crop_size == 384
    assert Path(cfg.train.output_dir).is_absolute()
    assert cfg.train.max_steps == 50_000 and cfg.train.save_every == 2000
    assert cfg.train.keep_every_n_steps == 10_000
    assert cfg.train.output_dir.endswith("proof-w256")
    assert cfg.train.wandb_run_name == "fold-proof-w256"
    valid = cfg.data.eval["valid"]
    assert valid["type"] == "fold_monomer" and "target_set" not in valid
    assert valid["every"] == {"steps": 2000, "at_start": True}
    slurm = load_slurm_config(path)
    nodes = slurm.nodes.resolve(phase=None, preset=None)
    assert slurm.gpus_per_node == 8 and nodes == 4
    devices = nodes * slurm.gpus_per_node
    assert devices * cfg.train.batch_size * cfg.train.gradient_accumulation_steps == 128
    assert "'" not in slurm.install
    assert "@fold-m2c-runs" not in slurm.install


def test_slurm_generate_renders_a_proof_run(tmp_path: Path) -> None:
    args = ["slurm", "generate", "--config", "configs/fold/proof-w256.yaml"]
    args += ["--name", "fold-proof-w256", "--out", str(tmp_path)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    text = (tmp_path / "fold-proof-w256.sbatch").read_text()
    assert "-m oplm.train" in text and "oplm.fold.train" not in text
    assert "train.auto_resume=true" in text
    assert "#SBATCH --nodes=4" in text and "--num_machines" in text


def _saved_head(root: Path) -> tuple[Path, Path]:
    from oplm.fold import OplmForFolding

    torch.manual_seed(0)
    cfg = tiny_fold_config(
        plddt_bins=10,
        pae_bins=8,
        pde_bins=8,
        confidence_dist_bins=5,
        distogram_bins=8,
        inference_num_steps=2,
        inference_num_loops=1,
        lm_hidden_size=32,
        lm_num_hidden_states=3,
    )
    OplmForFolding(cfg).save_pretrained(root / "checkpoint-10" / "hf_ema")
    tiny_lm().save_pretrained(root / "lm")
    return root / "checkpoint-10", root / "lm"


def test_eval_cli_writes_scores_and_summary(
    tmp_path: Path, fixture_eval_cameo: Path, fixture_eval_valid: Path
) -> None:
    ckpt, lm = _saved_head(tmp_path)
    out = tmp_path / "eval"
    args = [
        "fold",
        "eval",
        "--model",
        str(ckpt),
        "--lm",
        str(lm),
        "--data",
        f"cameo={fixture_eval_cameo}",
        "--data",
        str(fixture_eval_valid),
        "--out",
        str(out),
        "--device",
        "cpu",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "[cameo 1/1] 1crn_A ok" in plain(result.output)
    from oplm.fold.eval.monomer import read_scores

    rows = read_scores(out / "targets.csv")
    assert [(r.target_set, r.entry_id, r.chain_id, r.status) for r in rows] == [
        ("cameo", "1crn", "A", "ok"),
        ("valid", "2ds7", "A", "ok"),
    ]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["model"].endswith("hf_ema") and summary["weights"] == "ema"
    assert summary["lm"] == str(lm)
    assert summary["sampling"] == {
        "num_loops": None,
        "num_steps": None,
        "num_samples": 1,
        "seed": 0,
    }
    assert summary["resolved_sampling"] == {"num_loops": 1, "num_steps": 2}
    cameo = summary["target_sets"]["cameo"]
    assert cameo["coverage"] == {"listed": 1, "skipped": {}, "selected": 1}
    assert cameo["metrics"]["targets"] == 1.0 and 0.0 <= cameo["metrics"]["tm_score"] <= 1.0


def test_eval_cli_resolves_and_rejects_weights(tmp_path: Path, fixture_eval_cameo: Path) -> None:
    ckpt, lm = _saved_head(tmp_path)
    base = ["fold", "eval", "--lm", str(lm), "--data", str(fixture_eval_cameo)]
    base += ["--device", "cpu", "--out", str(tmp_path / "o")]
    ok = runner.invoke(app, [*base, "--model", str(ckpt / "hf_ema")])
    assert ok.exit_code == 0, ok.output
    raw = runner.invoke(app, [*base, "--model", str(ckpt), "--weights", "raw"])
    assert raw.exit_code != 0 and "hf" in plain(raw.output)
    bad = runner.invoke(app, [*base, "--model", str(ckpt), "--weights", "best"])
    assert bad.exit_code != 0


def test_eval_cli_rejects_missing_data_path_before_scoring(
    tmp_path: Path, fixture_eval_cameo: Path
) -> None:
    ckpt, lm = _saved_head(tmp_path)
    out = tmp_path / "eval"
    missing = tmp_path / "nope.parquet"
    args = [
        "fold",
        "eval",
        "--model",
        str(ckpt),
        "--lm",
        str(lm),
        "--data",
        str(fixture_eval_cameo),
        "--data",
        str(missing),
        "--out",
        str(out),
        "--device",
        "cpu",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code != 0 and "nope" in plain(result.output)
    assert not (out / "targets.csv").exists()
    assert "1crn_A" not in plain(result.output)


def test_eval_cli_rejects_duplicate_malformed_schema_and_bounds(
    tmp_path: Path, fixture_eval_cameo: Path
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    ckpt, lm = _saved_head(tmp_path)
    base = ["fold", "eval", "--model", str(ckpt), "--lm", str(lm), "--device", "cpu"]
    base += ["--out", str(tmp_path / "eval")]

    # Duplicate target set name (two paths sharing stem "cameo").
    other_dir = tmp_path / "other" / "cameo"
    other_dir.mkdir(parents=True)
    dup = runner.invoke(app, [*base, "--data", str(fixture_eval_cameo), "--data", str(other_dir)])
    assert dup.exit_code != 0 and "duplicate" in plain(dup.output)

    # Malformed NAME=PATH specs.
    for bad_spec in (f"={fixture_eval_cameo}", "cameo="):
        res = runner.invoke(app, [*base, "--data", bad_spec])
        assert res.exit_code != 0 and "name" in plain(res.output).lower()

    # Wrong-schema Parquet (e.g., an MLM sequence shard) reports BadParameter, not KeyError.
    wrong_schema = tmp_path / "mlm.parquet"
    pq.write_table(pa.table({"sequence": ["ACDEFG"]}), wrong_schema)
    schema_res = runner.invoke(app, [*base, "--data", str(wrong_schema)])
    assert schema_res.exit_code != 0 and schema_res.exception is not None
    assert not isinstance(schema_res.exception, KeyError)

    # Non-positive --limit and --max-length rejected cleanly (not ignored / negative-sliced).
    for flag, val in (("--limit", "-1"), ("--limit", "0"), ("--max-length", "0")):
        bound_res = runner.invoke(app, [*base, "--data", str(fixture_eval_cameo), flag, val])
        assert bound_res.exit_code != 0


def test_compare_cli_prints_the_paired_difference(tmp_path: Path) -> None:
    from oplm.fold.eval.monomer import TargetScore, write_scores

    def rows(tms: list[float]) -> list[TargetScore]:
        return [
            TargetScore(
                target_set="cameo",
                entry_id=f"e{i}",
                chain_id="A",
                length=50,
                resolved_residues=50,
                status="ok",
                tm_score=v,
                lddt_ca=v,
                lddt=v,
                plddt=v,
                ptm=v,
            )
            for i, v in enumerate(tms)
        ]

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    write_scores(tmp_path / "a" / "targets.csv", rows([0.4, 0.5, 0.6]))
    write_scores(tmp_path / "b" / "targets.csv", rows([0.5, 0.6, 0.7]))
    result = runner.invoke(app, ["fold", "compare", str(tmp_path / "a"), str(tmp_path / "b")])
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out["n"] == 3.0 and out["mean_diff"] == pytest.approx(0.1)


def test_eval_cli_complex_mode_and_invalid_mode(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    from oplm.fold.data.complex import complex_to_row, rows_to_table
    from oplm.fold.eval.complex_eval import read_complex_scores
    from tests.fold.eval.test_complex_eval import _make_protein_ligand_complex

    ckpt, lm = _saved_head(tmp_path)
    cplx_path = tmp_path / "complex_val.parquet"
    comp = _make_protein_ligand_complex("cplx1", protein_seq="AC")
    pq.write_table(rows_to_table([complex_to_row(comp)]), cplx_path)

    out = tmp_path / "complex_eval"
    res = runner.invoke(
        app,
        [
            "fold",
            "eval",
            "--mode",
            "complex",
            "--model",
            str(ckpt),
            "--lm",
            str(lm),
            "--data",
            f"val={cplx_path}",
            "--out",
            str(out),
            "--device",
            "cpu",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out / "scores.csv").is_file()
    assert (out / "summary.json").is_file()
    rows = read_complex_scores(out / "scores.csv")
    assert len(rows) == 1 and rows[0].entry_id == "cplx1" and rows[0].status == "ok"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["mode"] == "complex"
    assert summary["target_sets"]["val"]["metrics"]["targets"] == 1.0

    bad_mode = runner.invoke(
        app,
        [
            "fold",
            "eval",
            "--mode",
            "invalid",
            "--model",
            str(ckpt),
            "--data",
            str(cplx_path),
            "--out",
            str(tmp_path / "bad_out"),
        ],
    )
    assert bad_mode.exit_code != 0 and "mode" in plain(bad_mode.output).lower()


def test_training_memory_sweep_script_help() -> None:
    import subprocess
    import sys

    script = Path("docs/fold/training_memory_sweep.py")
    assert script.is_file(), f"missing {script}"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--out", "--crops", "--batch-size", "--diffusion-microbatch", "--widths"):
        assert flag in proc.stdout, flag


def test_training_memory_sweep_synthetic_protein_batch_builds_valid_packed_batch() -> None:
    import importlib.util

    from oplm.fold.data.ccd import ReferenceConformers
    from oplm.fold.losses import token_frames

    spec = importlib.util.spec_from_file_location(
        "training_memory_sweep", Path("docs/fold/training_memory_sweep.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    batch = mod.synthetic_protein_batch(
        batch_size=1,
        crop_size=128,
        atoms_per_token_budget=14,
        conformers=ReferenceConformers.load(),
    )
    f, t = batch.features, batch.targets
    assert f.num_tokens == 128 and f.num_atoms == 128 * 14
    assert int(f.token_mask.sum()) == 128
    # Valid non-collinear backbone frames and realistic globular < 15 Å neighbor density.
    _, _, ok = token_frames(t.coords, t.frame_atom_idx, t.resolved, f.token_mask)
    assert int(ok.sum()) == 128
    real_coords = t.coords[0, t.resolved[0]]
    d = torch.cdist(real_coords, real_coords)
    mean_neighbors = float(((d < 15.0).sum(dim=-1) - 1).float().mean())
    assert 50.0 <= mean_neighbors <= 400.0, f"unrealistic packing density: {mean_neighbors:.1f}"
