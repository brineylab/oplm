"""Typer CLI for the wwPDB ``STRUCTURE_SCHEMA`` v2 curation pipeline."""

from __future__ import annotations

import datetime
import json
import tempfile
from pathlib import Path  # noqa: TC003 (typer resolves annotations at runtime)
from typing import Annotated, Any

import typer

app = typer.Typer(
    name="fold-data",
    help="Curate wwPDB mmCIF archives into verified STRUCTURE_SCHEMA v2 Parquet shards.",
    no_args_is_help=True,
)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _run_index_ccd(
    components_cif: Path,
    out_parquet: Path,
    *,
    workers: int = 1,
    force: bool = False,
) -> dict[str, Any]:
    from tools.fold_data.ccd_index import build_ccd_index

    success_path = out_parquet.with_name(f"{out_parquet.name}._SUCCESS")
    summary_path = out_parquet.with_name(f"{out_parquet.name}.summary.json")
    if success_path.exists() and out_parquet.is_file() and not force:
        if summary_path.is_file():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            return {**existing, "resumed_skip": True}
        return {"output": str(out_parquet), "resumed_skip": True}

    if force:
        success_path.unlink(missing_ok=True)
    stats = build_ccd_index(components_cif, out_parquet, workers=workers)
    completed_utc = datetime.datetime.now(datetime.UTC).isoformat()
    summary: dict[str, Any] = {
        "completed_utc": completed_utc,
        "output": str(out_parquet),
        **stats,
    }
    _write_text_atomic(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_text_atomic(success_path, completed_utc + "\n")
    return summary


def _expand_meta_paths(meta_inputs: list[Path]) -> list[Path]:
    expanded: list[Path] = []
    for path in meta_inputs:
        if path.is_dir():
            files = sorted(path.glob("meta-*.parquet")) or sorted(path.glob("*.parquet"))
            if not files:
                raise FileNotFoundError(f"No Parquet metadata files found under {path}")
            expanded.extend(files)
        elif path.is_file():
            expanded.append(path)
        else:
            raise FileNotFoundError(f"Metadata path not found: {path}")
    return expanded


def _echo_stage_result(name: str, result: dict[str, Any]) -> None:
    if result.get("resumed_skip") or result.get("skipped") is True:
        typer.echo(f"{name}: skipped (already complete)")
    else:
        typer.echo(json.dumps({name: result}, sort_keys=True))


@app.command()
def download(
    raw_dir: Annotated[Path, typer.Argument(help="Destination directory for raw wwPDB inputs")],
    skip_mmcif: Annotated[
        bool, typer.Option("--skip-mmcif", help="Skip rsync mmCIF mirror")
    ] = False,
    include_casp: Annotated[
        bool, typer.Option("--include-casp", help="Download official CASP15/16 archives")
    ] = False,
    rsync_url: Annotated[
        str, typer.Option("--rsync-url", help="RCSB rsync URL for divided mmCIF archive")
    ] = "rsync.rcsb.org::ftp_data/structures/divided/mmCIF/",
    rsync_port: Annotated[int, typer.Option("--rsync-port", help="RCSB rsync TCP port")] = 33444,
    sabdab_tsv: Annotated[
        Path | None, typer.Option("--sabdab-tsv", help="Copy a local sabdab_summary_all.tsv")
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Re-run even if _SUCCESS exists")] = False,
) -> None:
    """Download raw components.cif.gz, SAbDab TSV, optional CASP15/16, and mmCIF mirror."""
    from tools.fold_data.download import download_raw_sources

    res = download_raw_sources(
        raw_dir,
        skip_mmcif=skip_mmcif,
        include_casp=include_casp,
        rsync_url=rsync_url,
        rsync_port=rsync_port,
        sabdab_tsv=sabdab_tsv,
        force=force,
    )
    _echo_stage_result("download", res)


@app.command("index-ccd")
def index_ccd(
    components_cif: Annotated[Path, typer.Argument(help="Path to components.cif or .cif.gz")],
    out_parquet: Annotated[Path, typer.Argument(help="Output Parquet CCD index path")],
    workers: Annotated[int, typer.Option("--workers", min=1, help="Worker processes")] = 1,
    force: Annotated[bool, typer.Option("--force", help="Re-run even if _SUCCESS exists")] = False,
) -> None:
    """Stream wwPDB components.cif[.gz] into a Parquet CCD index with symmetries."""
    res = _run_index_ccd(components_cif, out_parquet, workers=workers, force=force)
    _echo_stage_result("index-ccd", res)


@app.command("parse-wwpdb")
def parse_wwpdb(
    mmcif_dir: Annotated[Path, typer.Argument(help="Directory containing wwPDB mmCIF entries")],
    ccd_index: Annotated[Path, typer.Argument(help="Parquet CCD index from index-ccd")],
    out_dir: Annotated[Path, typer.Argument(help="Output directory for part-*.parquet & meta-*")],
    sabdab_tsv: Annotated[
        Path | None, typer.Option("--sabdab-tsv", help="Path to sabdab_summary_all.tsv")
    ] = None,
    workers: Annotated[int, typer.Option("--workers", min=1, help="Worker processes")] = 1,
    num_chunks: Annotated[int, typer.Option("--num-chunks", min=1, help="Total array chunks")] = 1,
    chunk_index: Annotated[
        int, typer.Option("--chunk-index", min=0, help="0-based chunk index")
    ] = 0,
    rows_per_part: Annotated[
        int, typer.Option("--rows-per-part", min=1, help="Assemblies per part shard")
    ] = 2048,
    max_resolution: Annotated[
        float, typer.Option("--max-resolution", help="Maximum resolution (A)")
    ] = 4.5,
    max_chains: Annotated[int, typer.Option("--max-chains", min=1, help="Max chains")] = 64,
    max_tokens: Annotated[int, typer.Option("--max-tokens", min=1, help="Max tokens")] = 5120,
    force: Annotated[bool, typer.Option("--force", help="Re-run even if _SUCCESS exists")] = False,
) -> None:
    """Parse wwPDB mmCIF biological assemblies into STRUCTURE_SCHEMA v2 parts and metadata."""
    from tools.fold_data.parse_stage import run_parse_wwpdb

    res = run_parse_wwpdb(
        mmcif_dir,
        ccd_index,
        out_dir,
        sabdab_tsv=sabdab_tsv,
        workers=workers,
        num_chunks=num_chunks,
        chunk_index=chunk_index,
        rows_per_part=rows_per_part,
        max_resolution=max_resolution,
        max_chains=max_chains,
        max_tokens=max_tokens,
        force=force,
    )
    _echo_stage_result("parse-wwpdb", res)


@app.command("cluster-and-split")
def cluster_and_split(
    parsed_dir: Annotated[Path, typer.Argument(help="Directory containing meta-*.parquet")],
    ccd_index: Annotated[Path, typer.Argument(help="Parquet CCD index from index-ccd")],
    split_dir: Annotated[Path, typer.Argument(help="Output directory for assignments & screen DB")],
    cutoff_date: Annotated[
        str, typer.Option("--cutoff-date", help="Inclusive train cutoff date (YYYY-MM-DD)")
    ] = "2021-09-30",
    eval_end_date: Annotated[
        str | None, typer.Option("--eval-end-date", help="Optional inclusive eval end date")
    ] = None,
    valid_cap: Annotated[
        int, typer.Option("--valid-cap", min=0, help="Max validation rows per large cohort")
    ] = 200,
    seed: Annotated[int, typer.Option("--seed", min=0, help="Deterministic split seed")] = 42,
    mmseqs: Annotated[str, typer.Option("--mmseqs", help="MMseqs2 executable")] = "mmseqs",
    threads: Annotated[int, typer.Option("--threads", min=1, help="MMseqs2 threads")] = 8,
    force: Annotated[bool, typer.Option("--force", help="Re-run even if _SUCCESS exists")] = False,
) -> None:
    """Cluster sequences, screen eval cohorts against train, and compute AF3 sampling weights."""
    from tools.fold_data.splits import run_cluster_and_split

    res = run_cluster_and_split(
        parsed_dir,
        ccd_index,
        split_dir,
        cutoff_date=cutoff_date,
        eval_end_date=eval_end_date,
        valid_cap=valid_cap,
        seed=seed,
        mmseqs=mmseqs,
        threads=threads,
        force=force,
    )
    _echo_stage_result("cluster-and-split", res)


@app.command("write-shards")
def write_shards(
    parsed_dir: Annotated[Path, typer.Argument(help="Directory containing part-*.parquet")],
    split_dir: Annotated[Path, typer.Argument(help="Directory containing assignments.parquet")],
    out_dir: Annotated[Path, typer.Argument(help="Output dataset directory")],
    n_buckets: Annotated[int, typer.Option("--n-buckets", min=1, help="Shuffle buckets")] = 256,
    train_row_group_size: Annotated[
        int, typer.Option("--train-row-group-size", min=1, help="Rows per train row group")
    ] = 512,
    train_rows_per_shard: Annotated[
        int, typer.Option("--train-rows-per-shard", min=1, help="Rows per train shard")
    ] = 8192,
    eval_row_group_size: Annotated[
        int, typer.Option("--eval-row-group-size", min=1, help="Rows per eval row group")
    ] = 256,
    seed: Annotated[int, typer.Option("--seed", min=0, help="Deterministic shuffle seed")] = 42,
    casp_dir: Annotated[
        Path | None, typer.Option("--casp-dir", help="Optional CASP15/16 archive directory")
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Re-run even if _SUCCESS exists")] = False,
) -> None:
    """Write out-of-core shuffled train shards, sliced ab_ag eval cohorts, and manifest."""
    from tools.fold_data.writer import write_final_shards

    res = write_final_shards(
        parsed_dir,
        split_dir,
        out_dir,
        n_buckets=n_buckets,
        train_row_group_size=train_row_group_size,
        train_rows_per_shard=train_rows_per_shard,
        eval_row_group_size=eval_row_group_size,
        seed=seed,
        casp_dir=casp_dir,
        force=force,
    )
    _echo_stage_result("write-shards", res)


@app.command()
def verify(
    out_dir: Annotated[Path, typer.Argument(help="Final dataset directory to verify")],
    max_train_rows_check: Annotated[
        int, typer.Option("--max-train-rows-check", min=0, help="Max train rows to inspect deeply")
    ] = 128,
    crop_size: Annotated[
        int, typer.Option("--crop-size", min=1, help="Crop size for live StructureDataset test")
    ] = 64,
) -> None:
    """Validate Parquet schemas, row invariants, live oplm loaders, and manifest hashes."""
    from tools.fold_data.verify import verify_dataset_dir

    res = verify_dataset_dir(
        out_dir, max_train_rows_check=max_train_rows_check, crop_size=crop_size
    )
    typer.echo(json.dumps(res, sort_keys=True))


@app.command("screen-distill")
def screen_distill(
    meta_paths: Annotated[
        list[Path], typer.Argument(help="Meta Parquet files or directories to screen")
    ],
    eval_screen_db: Annotated[Path, typer.Argument(help="Path to eval/eval_screen_db directory")],
    out_json: Annotated[Path, typer.Argument(help="Destination JSON report path")],
    workdir: Annotated[
        Path | None, typer.Option("--workdir", help="Optional scratch directory for MMseqs2")
    ] = None,
    extra_monomer_eval_dir: Annotated[
        list[Path] | None,
        typer.Option(
            "--extra-monomer-eval-dir",
            help="Optional repeatable monomer eval shard dir screened at >= 40% identity",
        ),
    ] = None,
    ccd_index: Annotated[
        Path | None, typer.Option("--ccd-index", help="Optional Parquet CCD index for fingerprints")
    ] = None,
    mmseqs: Annotated[str, typer.Option("--mmseqs", help="MMseqs2 executable")] = "mmseqs",
    threads: Annotated[int, typer.Option("--threads", min=1, help="MMseqs2 threads")] = 8,
) -> None:
    """Screen candidate distillation metadata shards against cohort-scoped eval_screen_db."""
    from tools.fold_data.splits import screen_against_eval_db

    expanded = _expand_meta_paths(meta_paths)
    extra_dirs = extra_monomer_eval_dir or []
    if workdir is not None:
        excluded = screen_against_eval_db(
            expanded,
            eval_screen_db,
            workdir,
            extra_monomer_eval_dirs=extra_dirs,
            ccd_index_path=ccd_index,
            mmseqs=mmseqs,
            threads=threads,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="fold_screen_") as tmp_dir:
            excluded = screen_against_eval_db(
                expanded,
                eval_screen_db,
                Path(tmp_dir),
                extra_monomer_eval_dirs=extra_dirs,
                ccd_index_path=ccd_index,
                mmseqs=mmseqs,
                threads=threads,
            )
    excluded_sorted = sorted(excluded)
    report = {
        "count": len(excluded_sorted),
        "excluded_ids": excluded_sorted,
        "meta_files": [str(p) for p in expanded],
        "eval_screen_db": str(eval_screen_db),
        "extra_monomer_eval_dirs": [str(p) for p in extra_dirs],
    }
    _write_text_atomic(out_json, json.dumps(report, indent=2, sort_keys=True) + "\n")
    typer.echo(json.dumps(report, sort_keys=True))


@app.command("download-openproteinset")
def download_openproteinset_cmd(
    raw_dir: Annotated[
        Path, typer.Argument(help="Destination directory for OpenProteinSet predicted structures")
    ],
    s3_uri: Annotated[
        str, typer.Option("--s3-uri", help="Public OpenProteinSet S3 URI prefix")
    ] = "s3://openfold/uniclust30/",
    aws: Annotated[str, typer.Option("--aws", help="AWS CLI executable")] = "aws",
    force: Annotated[bool, typer.Option("--force", help="Re-run even if _SUCCESS exists")] = False,
) -> None:
    """Sync only predicted PDB/mmCIF structure files from OpenProteinSet S3."""
    from tools.fold_data.distill import download_openproteinset

    res = download_openproteinset(raw_dir, s3_uri=s3_uri, aws=aws, force=force)
    _echo_stage_result("download-openproteinset", res)


@app.command("parse-distill")
def parse_distill(
    inputs: Annotated[
        list[Path],
        typer.Argument(
            help="Input structure files, directories, or .tar/.tar.gz/.tgz/.zip archives"
        ),
    ],
    parsed_dir: Annotated[
        Path, typer.Argument(help="Output directory for part-*.parquet & meta-*.parquet")
    ],
    source_name: Annotated[
        str, typer.Option("--source-name", help="Provenance dataset label")
    ] = "openproteinset",
    ccd_index: Annotated[
        Path | None,
        typer.Option("--ccd-index", help="Optional Parquet CCD index for ligands/modres"),
    ] = None,
    plddt_scale: Annotated[
        float, typer.Option("--plddt-scale", help="Explicit B-factor pLDDT scale (100.0 or 1.0)")
    ] = 100.0,
    workers: Annotated[int, typer.Option("--workers", min=1, help="Worker processes")] = 1,
    num_chunks: Annotated[int, typer.Option("--num-chunks", min=1, help="Total array chunks")] = 1,
    chunk_index: Annotated[
        int, typer.Option("--chunk-index", min=0, help="0-based chunk index")
    ] = 0,
    rows_per_part: Annotated[
        int, typer.Option("--rows-per-part", min=1, help="Structures per part shard")
    ] = 2048,
    max_chains: Annotated[int, typer.Option("--max-chains", min=1, help="Max chains")] = 64,
    max_tokens: Annotated[int, typer.Option("--max-tokens", min=1, help="Max tokens")] = 5120,
    force: Annotated[bool, typer.Option("--force", help="Re-run even if _SUCCESS exists")] = False,
) -> None:
    """Parse predicted PDB/mmCIF structures and archives into STRUCTURE_SCHEMA v2 parts."""
    from tools.fold_data.distill import run_parse_distill

    res = run_parse_distill(
        inputs,
        parsed_dir,
        source_name=source_name,
        ccd_index_path=ccd_index,
        plddt_scale=plddt_scale,
        workers=workers,
        num_chunks=num_chunks,
        chunk_index=chunk_index,
        rows_per_part=rows_per_part,
        max_chains=max_chains,
        max_tokens=max_tokens,
        force=force,
    )
    _echo_stage_result("parse-distill", res)


@app.command("build-distill")
def build_distill(
    parsed_dir: Annotated[
        Path, typer.Argument(help="Directory containing parse-distill part-* and meta-* shards")
    ],
    out_dir: Annotated[Path, typer.Argument(help="Output distillation dataset directory")],
    eval_screen_db: Annotated[
        Path | None,
        typer.Option("--eval-screen-db", help="Path to wwPDB eval/eval_screen_db directory"),
    ] = None,
    skip_eval_screen: Annotated[
        bool,
        typer.Option("--skip-eval-screen", help="Explicitly skip eval anti-leakage screening"),
    ] = False,
    extra_monomer_eval_dir: Annotated[
        list[Path] | None,
        typer.Option(
            "--extra-monomer-eval-dir",
            help="Optional repeatable monomer eval shard dir screened at >= 40% identity",
        ),
    ] = None,
    ccd_index: Annotated[
        Path | None,
        typer.Option("--ccd-index", help="Optional Parquet CCD index for ligand Tanimoto screen"),
    ] = None,
    min_tokens: Annotated[int, typer.Option("--min-tokens", min=1, help="Minimum tokens")] = 200,
    max_tokens: Annotated[int, typer.Option("--max-tokens", min=1, help="Maximum tokens")] = 1024,
    min_mean_plddt: Annotated[
        float, typer.Option("--min-mean-plddt", min=0.0, max=1.0, help="Minimum mean pLDDT")
    ] = 0.70,
    min_plddt70_frac: Annotated[
        float,
        typer.Option("--min-plddt70-frac", min=0.0, max=1.0, help="Min fraction with pLDDT >= 0.7"),
    ] = 0.50,
    min_chain_resolved_frac: Annotated[
        float,
        typer.Option(
            "--min-chain-resolved-frac", min=0.0, max=1.0, help="Min resolved fraction per chain"
        ),
    ] = 0.70,
    min_long_range_contacts: Annotated[
        int,
        typer.Option(
            "--min-long-range-contacts",
            min=0,
            help="Min max-chain long-range contacts for protein entries (0 disables)",
        ),
    ] = 10,
    min_interface_contacts: Annotated[
        int,
        typer.Option(
            "--min-interface-contacts",
            min=0,
            help="Min inter-chain contacts (requires >= 2 chains when > 0)",
        ),
    ] = 0,
    cluster_protein_seq_id: Annotated[
        float, typer.Option("--cluster-protein-seq-id", help="Protein clustering seq ID")
    ] = 0.40,
    cluster_na_seq_id: Annotated[
        float, typer.Option("--cluster-na-seq-id", help="Nucleic-acid clustering seq ID")
    ] = 0.80,
    mmseqs: Annotated[str, typer.Option("--mmseqs", help="MMseqs2 executable")] = "mmseqs",
    threads: Annotated[int, typer.Option("--threads", min=1, help="MMseqs2 threads")] = 8,
    n_buckets: Annotated[int, typer.Option("--n-buckets", min=1, help="Shuffle buckets")] = 256,
    train_row_group_size: Annotated[
        int, typer.Option("--train-row-group-size", min=1, help="Rows per train row group")
    ] = 512,
    train_rows_per_shard: Annotated[
        int, typer.Option("--train-rows-per-shard", min=1, help="Rows per train shard")
    ] = 8192,
    seed: Annotated[int, typer.Option("--seed", min=0, help="Deterministic shuffle seed")] = 42,
    force: Annotated[bool, typer.Option("--force", help="Re-run even if _SUCCESS exists")] = False,
) -> None:
    """Filter, decontaminate, cluster-weight, and write verified distillation train shards."""
    from tools.fold_data.distill import build_distill_dataset

    res = build_distill_dataset(
        parsed_dir,
        out_dir,
        eval_screen_db=eval_screen_db,
        skip_eval_screen=skip_eval_screen,
        extra_monomer_eval_dirs=extra_monomer_eval_dir or (),
        ccd_index_path=ccd_index,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        min_mean_plddt=min_mean_plddt,
        min_plddt70_frac=min_plddt70_frac,
        min_chain_resolved_frac=min_chain_resolved_frac,
        min_long_range_contacts=min_long_range_contacts,
        min_interface_contacts=min_interface_contacts,
        cluster_protein_seq_id=cluster_protein_seq_id,
        cluster_na_seq_id=cluster_na_seq_id,
        mmseqs=mmseqs,
        threads=threads,
        n_buckets=n_buckets,
        train_row_group_size=train_row_group_size,
        train_rows_per_shard=train_rows_per_shard,
        seed=seed,
        force=force,
    )
    _echo_stage_result("build-distill", res)


@app.command("curate-distill")
def curate_distill(
    inputs: Annotated[
        list[Path],
        typer.Argument(
            help="Input structure files, directories, or .tar/.tar.gz/.tgz/.zip archives"
        ),
    ],
    work_dir: Annotated[
        Path, typer.Option("--work-dir", help="Working directory for cached parsed/ shards")
    ],
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Final distillation dataset output directory")
    ],
    source_name: Annotated[
        str, typer.Option("--source-name", help="Provenance dataset label")
    ] = "openproteinset",
    ccd_index: Annotated[
        Path | None,
        typer.Option("--ccd-index", help="Optional Parquet CCD index for ligands/modres/Tanimoto"),
    ] = None,
    plddt_scale: Annotated[
        float, typer.Option("--plddt-scale", help="Explicit B-factor pLDDT scale (100.0 or 1.0)")
    ] = 100.0,
    workers: Annotated[int, typer.Option("--workers", min=1, help="Parse worker processes")] = 1,
    rows_per_part: Annotated[
        int, typer.Option("--rows-per-part", min=1, help="Structures per parsed part shard")
    ] = 2048,
    max_chains: Annotated[int, typer.Option("--max-chains", min=1, help="Max parse chains")] = 64,
    parse_max_tokens: Annotated[
        int,
        typer.Option(
            "--parse-max-tokens",
            min=1,
            help="Max tokens cap during parse-distill (kept separate from build --max-tokens)",
        ),
    ] = 5120,
    eval_screen_db: Annotated[
        Path | None,
        typer.Option("--eval-screen-db", help="Path to wwPDB eval/eval_screen_db directory"),
    ] = None,
    skip_eval_screen: Annotated[
        bool,
        typer.Option("--skip-eval-screen", help="Explicitly skip eval anti-leakage screening"),
    ] = False,
    extra_monomer_eval_dir: Annotated[
        list[Path] | None,
        typer.Option(
            "--extra-monomer-eval-dir",
            help="Optional repeatable monomer eval shard dir screened at >= 40% identity",
        ),
    ] = None,
    min_tokens: Annotated[int, typer.Option("--min-tokens", min=1, help="Minimum tokens")] = 200,
    max_tokens: Annotated[int, typer.Option("--max-tokens", min=1, help="Maximum tokens")] = 1024,
    min_mean_plddt: Annotated[
        float, typer.Option("--min-mean-plddt", min=0.0, max=1.0, help="Minimum mean pLDDT")
    ] = 0.70,
    min_plddt70_frac: Annotated[
        float,
        typer.Option("--min-plddt70-frac", min=0.0, max=1.0, help="Min fraction with pLDDT >= 0.7"),
    ] = 0.50,
    min_chain_resolved_frac: Annotated[
        float,
        typer.Option(
            "--min-chain-resolved-frac", min=0.0, max=1.0, help="Min resolved fraction per chain"
        ),
    ] = 0.70,
    min_long_range_contacts: Annotated[
        int,
        typer.Option(
            "--min-long-range-contacts",
            min=0,
            help="Min max-chain long-range contacts for protein entries (0 disables)",
        ),
    ] = 10,
    min_interface_contacts: Annotated[
        int,
        typer.Option(
            "--min-interface-contacts",
            min=0,
            help="Min inter-chain contacts (requires >= 2 chains when > 0)",
        ),
    ] = 0,
    cluster_protein_seq_id: Annotated[
        float, typer.Option("--cluster-protein-seq-id", help="Protein clustering seq ID")
    ] = 0.40,
    cluster_na_seq_id: Annotated[
        float, typer.Option("--cluster-na-seq-id", help="Nucleic-acid clustering seq ID")
    ] = 0.80,
    mmseqs: Annotated[str, typer.Option("--mmseqs", help="MMseqs2 executable")] = "mmseqs",
    threads: Annotated[int, typer.Option("--threads", min=1, help="MMseqs2 threads")] = 8,
    n_buckets: Annotated[int, typer.Option("--n-buckets", min=1, help="Shuffle buckets")] = 256,
    train_row_group_size: Annotated[
        int, typer.Option("--train-row-group-size", min=1, help="Rows per train row group")
    ] = 512,
    train_rows_per_shard: Annotated[
        int, typer.Option("--train-rows-per-shard", min=1, help="Rows per train shard")
    ] = 8192,
    seed: Annotated[int, typer.Option("--seed", min=0, help="Deterministic shuffle seed")] = 42,
    max_train_rows_check: Annotated[
        int, typer.Option("--max-train-rows-check", min=0, help="Max train rows to verify")
    ] = 128,
    crop_size: Annotated[
        int, typer.Option("--crop-size", min=1, help="Crop size for live StructureDataset test")
    ] = 64,
    force: Annotated[
        bool, typer.Option("--force", help="Re-run all stages ignoring _SUCCESS")
    ] = False,
) -> None:
    """Run parse-distill -> build-distill -> verify with cached work_dir/parsed shards."""
    from tools.fold_data.distill import curate_distill_dataset

    res = curate_distill_dataset(
        inputs,
        work_dir=work_dir,
        out_dir=out_dir,
        source_name=source_name,
        ccd_index_path=ccd_index,
        plddt_scale=plddt_scale,
        workers=workers,
        rows_per_part=rows_per_part,
        max_chains=max_chains,
        parse_max_tokens=parse_max_tokens,
        eval_screen_db=eval_screen_db,
        skip_eval_screen=skip_eval_screen,
        extra_monomer_eval_dirs=extra_monomer_eval_dir or (),
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        min_mean_plddt=min_mean_plddt,
        min_plddt70_frac=min_plddt70_frac,
        min_chain_resolved_frac=min_chain_resolved_frac,
        min_long_range_contacts=min_long_range_contacts,
        min_interface_contacts=min_interface_contacts,
        cluster_protein_seq_id=cluster_protein_seq_id,
        cluster_na_seq_id=cluster_na_seq_id,
        mmseqs=mmseqs,
        threads=threads,
        n_buckets=n_buckets,
        train_row_group_size=train_row_group_size,
        train_rows_per_shard=train_rows_per_shard,
        seed=seed,
        max_train_rows_check=max_train_rows_check,
        crop_size=crop_size,
        force=force,
    )
    _echo_stage_result("parse-distill", res["parse"])
    _echo_stage_result("build-distill", res["build"])
    typer.echo(json.dumps({"verify": res["verify"]}, sort_keys=True))


@app.command("run-all")
def run_all(
    raw_dir: Annotated[Path, typer.Argument(help="Directory for raw wwPDB/CCD/SAbDab inputs")],
    work_dir: Annotated[Path, typer.Argument(help="Working directory for intermediate stages")],
    out_dir: Annotated[Path, typer.Argument(help="Final dataset output directory")],
    skip_download: Annotated[
        bool, typer.Option("--skip-download", help="Skip Stage 1 download")
    ] = False,
    skip_mmcif: Annotated[
        bool, typer.Option("--skip-mmcif", help="Pass --skip-mmcif to download")
    ] = False,
    include_casp: Annotated[
        bool, typer.Option("--include-casp", help="Download and export CASP15/16 archives")
    ] = False,
    mmcif_dir: Annotated[
        Path | None, typer.Option("--mmcif-dir", help="Override mmCIF dir (raw_dir/mmcif)")
    ] = None,
    components_cif: Annotated[
        Path | None,
        typer.Option("--components-cif", help="Override components.cif.gz path"),
    ] = None,
    sabdab_tsv: Annotated[
        Path | None, typer.Option("--sabdab-tsv", help="Override sabdab_summary_all.tsv path")
    ] = None,
    casp_dir: Annotated[
        Path | None, typer.Option("--casp-dir", help="Override CASP15/16 archive directory")
    ] = None,
    workers: Annotated[int, typer.Option("--workers", min=1, help="Parse/CCD workers")] = 1,
    threads: Annotated[int, typer.Option("--threads", min=1, help="MMseqs2 threads")] = 8,
    mmseqs: Annotated[str, typer.Option("--mmseqs", help="MMseqs2 executable")] = "mmseqs",
    cutoff_date: Annotated[
        str, typer.Option("--cutoff-date", help="Inclusive train cutoff date (YYYY-MM-DD)")
    ] = "2021-09-30",
    eval_end_date: Annotated[
        str | None, typer.Option("--eval-end-date", help="Optional inclusive eval end date")
    ] = None,
    valid_cap: Annotated[
        int, typer.Option("--valid-cap", min=0, help="Max validation rows per large cohort")
    ] = 200,
    n_buckets: Annotated[int, typer.Option("--n-buckets", min=1, help="Shuffle buckets")] = 256,
    train_row_group_size: Annotated[
        int, typer.Option("--train-row-group-size", min=1, help="Rows per train row group")
    ] = 512,
    train_rows_per_shard: Annotated[
        int, typer.Option("--train-rows-per-shard", min=1, help="Rows per train shard")
    ] = 8192,
    eval_row_group_size: Annotated[
        int, typer.Option("--eval-row-group-size", min=1, help="Rows per eval row group")
    ] = 256,
    rows_per_part: Annotated[
        int, typer.Option("--rows-per-part", min=1, help="Assemblies per part shard")
    ] = 2048,
    max_resolution: Annotated[
        float, typer.Option("--max-resolution", help="Maximum resolution (A)")
    ] = 4.5,
    max_chains: Annotated[int, typer.Option("--max-chains", min=1, help="Max chains")] = 64,
    max_tokens: Annotated[int, typer.Option("--max-tokens", min=1, help="Max tokens")] = 5120,
    seed: Annotated[int, typer.Option("--seed", min=0, help="Deterministic seed")] = 42,
    max_train_rows_check: Annotated[
        int, typer.Option("--max-train-rows-check", min=0, help="Max train rows to verify")
    ] = 128,
    crop_size: Annotated[
        int, typer.Option("--crop-size", min=1, help="Crop size for live StructureDataset test")
    ] = 64,
    force: Annotated[bool, typer.Option("--force", help="Re-run all stages ignoring _SUCCESS")] = (
        False
    ),
) -> None:
    """Run download -> index-ccd -> parse-wwpdb -> cluster-and-split -> write-shards -> verify."""
    from tools.fold_data.download import download_raw_sources
    from tools.fold_data.parse_stage import run_parse_wwpdb
    from tools.fold_data.splits import run_cluster_and_split
    from tools.fold_data.verify import verify_dataset_dir
    from tools.fold_data.writer import write_final_shards

    if not skip_download:
        dl_res = download_raw_sources(
            raw_dir,
            skip_mmcif=skip_mmcif,
            include_casp=include_casp,
            sabdab_tsv=sabdab_tsv,
            force=force,
        )
        _echo_stage_result("download", dl_res)

    resolved_components = components_cif or (raw_dir / "components.cif.gz")
    resolved_mmcif = mmcif_dir or (raw_dir / "mmcif")
    default_sabdab = raw_dir / "sabdab_summary_all.tsv"
    resolved_sabdab = sabdab_tsv or (default_sabdab if default_sabdab.is_file() else None)
    default_casp = raw_dir / "casp"
    if casp_dir is not None:
        resolved_casp: Path | None = casp_dir
    elif include_casp or default_casp.is_dir():
        resolved_casp = default_casp
    else:
        resolved_casp = None

    ccd_parquet = work_dir / "ccd_index.parquet"
    parsed_dir = work_dir / "parsed"
    split_dir = work_dir / "splits"

    ccd_res = _run_index_ccd(resolved_components, ccd_parquet, workers=workers, force=force)
    _echo_stage_result("index-ccd", ccd_res)

    parse_res = run_parse_wwpdb(
        resolved_mmcif,
        ccd_parquet,
        parsed_dir,
        sabdab_tsv=resolved_sabdab,
        workers=workers,
        rows_per_part=rows_per_part,
        max_resolution=max_resolution,
        max_chains=max_chains,
        max_tokens=max_tokens,
        force=force,
    )
    _echo_stage_result("parse-wwpdb", parse_res)

    split_res = run_cluster_and_split(
        parsed_dir,
        ccd_parquet,
        split_dir,
        cutoff_date=cutoff_date,
        eval_end_date=eval_end_date,
        valid_cap=valid_cap,
        seed=seed,
        mmseqs=mmseqs,
        threads=threads,
        force=force,
    )
    _echo_stage_result("cluster-and-split", split_res)

    write_res = write_final_shards(
        parsed_dir,
        split_dir,
        out_dir,
        n_buckets=n_buckets,
        train_row_group_size=train_row_group_size,
        train_rows_per_shard=train_rows_per_shard,
        eval_row_group_size=eval_row_group_size,
        seed=seed,
        casp_dir=resolved_casp,
        force=force,
    )
    _echo_stage_result("write-shards", write_res)

    verify_res = verify_dataset_dir(
        out_dir, max_train_rows_check=max_train_rows_check, crop_size=crop_size
    )
    typer.echo(json.dumps({"verify": verify_res}, sort_keys=True))
