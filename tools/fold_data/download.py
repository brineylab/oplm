"""Stage 1 downloader for raw wwPDB, CCD, SAbDab, and optional CASP15/16 sources."""

from __future__ import annotations

import datetime
import json
import math
import shutil
import subprocess
import urllib.request
from typing import TYPE_CHECKING, Any

from oplm.data.build.manifest import sha256_file

if TYPE_CHECKING:
    from pathlib import Path

COMPONENTS_CIF_URL = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"
SABDAB_SUMMARY_URL = "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab/summary/all/"
CASP_URLS: dict[str, str] = {
    "casp15.targets.TS-domains.public_12.20.2022.tar.gz": (
        "https://predictioncenter.org/download_area/CASP15/targets/"
        "casp15.targets.TS-domains.public_12.20.2022.tar.gz"
    ),
    "casp15.seq.txt": (
        "https://predictioncenter.org/download_area/CASP15/sequences/casp15.seq.txt"
    ),
    "casp16.targets_monomer_trimmed2domains.tgz": (
        "https://predictioncenter.org/download_area/CASP16/targets/"
        "casp16.targets_monomer_trimmed2domains.tgz"
    ),
    "casp16.T1.seq.txt": (
        "https://predictioncenter.org/download_area/CASP16/sequences/casp16.T1.seq.txt"
    ),
}


def _download_file(url: str, dest: Path, timeout: float = 120.0) -> None:
    """Download ``url`` to ``dest`` atomically via a ``.tmp`` sibling file."""
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError(f"timeout must be finite and > 0; got {timeout}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _copy_file_atomic(src: Path, dest: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dest.resolve():
        return
    tmp = dest.with_name(f"{dest.name}.tmp")
    try:
        shutil.copyfile(src, tmp)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _file_record(path: Path, url: str | None) -> dict[str, Any]:
    return {
        "url": url,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def download_raw_sources(
    raw_dir: Path,
    *,
    skip_mmcif: bool = False,
    include_casp: bool = False,
    rsync_url: str = "rsync.rcsb.org::ftp_data/structures/divided/mmCIF/",
    rsync_port: int = 33444,
    sabdab_tsv: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Download raw wwPDB curation inputs into ``raw_dir`` and write ``download_summary.json``.

    Skips cleanly when ``raw_dir/_SUCCESS`` exists unless ``force=True``. Downloads
    ``components.cif.gz``, ``sabdab_summary_all.tsv`` (or copies a local ``sabdab_tsv``),
    optional CASP15/16 archives, and mirrors divided mmCIF entries via ``rsync``.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    success_path = raw_dir / "_SUCCESS"
    summary_path = raw_dir / "download_summary.json"
    if success_path.exists() and not force:
        if summary_path.is_file():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            return {**existing, "skipped": True}
        return {"skipped": True, "files": {}}

    if force:
        success_path.unlink(missing_ok=True)

    files: dict[str, dict[str, Any]] = {}

    components_dest = raw_dir / "components.cif.gz"
    _download_file(COMPONENTS_CIF_URL, components_dest)
    files["components.cif.gz"] = _file_record(components_dest, COMPONENTS_CIF_URL)

    sabdab_dest = raw_dir / "sabdab_summary_all.tsv"
    if sabdab_tsv is not None:
        _copy_file_atomic(sabdab_tsv, sabdab_dest)
        files["sabdab_summary_all.tsv"] = {
            **_file_record(sabdab_dest, None),
            "source_path": str(sabdab_tsv),
        }
    else:
        _download_file(SABDAB_SUMMARY_URL, sabdab_dest)
        files["sabdab_summary_all.tsv"] = _file_record(sabdab_dest, SABDAB_SUMMARY_URL)

    if include_casp:
        casp_dir = raw_dir / "casp"
        for filename, url in CASP_URLS.items():
            dest = casp_dir / filename
            _download_file(url, dest)
            files[f"casp/{filename}"] = _file_record(dest, url)

    mmcif_dir = raw_dir / "mmcif"
    if not skip_mmcif:
        mmcif_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "rsync",
                "-rlpt",
                "-v",
                "-z",
                "--delete",
                f"--port={rsync_port}",
                rsync_url,
                str(mmcif_dir),
            ],
            check=True,
        )

    completed_utc = datetime.datetime.now(datetime.UTC).isoformat()
    summary: dict[str, Any] = {
        "completed_utc": completed_utc,
        "skip_mmcif": skip_mmcif,
        "include_casp": include_casp,
        "rsync_url": None if skip_mmcif else rsync_url,
        "rsync_port": None if skip_mmcif else rsync_port,
        "mmcif_dir": None if skip_mmcif else str(mmcif_dir),
        "files": files,
    }
    _write_text_atomic(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_text_atomic(success_path, completed_utc + "\n")
    return summary
