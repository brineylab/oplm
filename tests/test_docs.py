"""Docs guard: links resolve, retired doc names are gone, documented CLI/config exist."""

from __future__ import annotations

import csv
import dataclasses
import re
from pathlib import Path

from typer.testing import CliRunner

from oplm.cli import app
from oplm.config import DataConfig, DistillConfig, EvoRunConfig, FoldRunConfig, TrainConfig
from oplm.model import OplmConfig

REPO = Path(__file__).resolve().parents[1]
RETIRED: list[str] = [
    "DATA_TOOLING.md",
    "DATA_MANIFEST.md",
    "MODEL_ARCHITECTURE.md",
    "CONFIG.md",
    "EVAL_HARNESS.md",
    "TRAIN.md",
    "SLURM.md",
    "MUP.md",
    "LR_SWEEP.md",
    "LATE_LOSS_INVESTIGATION.md",
    "docs/late-loss",
    "TESTING_E2E.md",
    "RECOVERY_TESTS.md",
    "NOTES.md",
    "yagni_assessment",
    "docs/perf/",
    "TODOS.md",
    "OVERVIEW.md",
    "docs/fold/",
    "proof-w128",
    "FOLD.md",
    "docs/superpowers",
]  # tasks append retired doc names as they delete them
TREE_DOCS = [
    p
    for p in [
        REPO / "README.md",
        REPO / "AGENTS.md",
        REPO / "docs" / "README.md",
        *sorted(p for p in (REPO / "docs").glob("*.md") if p.name == p.name.lower()),
        *sorted((REPO / "docs" / "methods").rglob("*.md")),
    ]
    if p.exists()
]
_SCAN = [
    *TREE_DOCS,
    *REPO.glob("src/**/*.py"),
    *REPO.glob("src/**/*.yaml"),
    *REPO.glob("tests/**/*.py"),
    *REPO.glob("configs/**/*.yaml"),
    REPO / "pyproject.toml",
]
_FENCE = re.compile(r"^```.*?^```", re.DOTALL | re.MULTILINE)
_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)[^)]*\)")


def _slug(heading: str) -> str:  # GitHub anchor slug
    s = re.sub(r"[^\w\- ]", "", heading.strip().lower().replace("`", ""))
    return s.replace(" ", "-")


def _anchors(md: Path) -> set[str]:
    text = _FENCE.sub("", md.read_text(encoding="utf-8"))
    return {_slug(m) for m in re.findall(r"^#+\s+(.*)$", text, re.MULTILINE)}


def test_relative_links_resolve() -> None:
    failures = []
    checked = 0
    for doc in TREE_DOCS:
        text = _FENCE.sub("", doc.read_text(encoding="utf-8"))
        for target in _LINK.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "tel:")):
                continue
            checked += 1
            path_part, _, anchor = target.partition("#")
            base = REPO if path_part.startswith("/") else doc.parent  # "/x" = repo root
            dest = (base / path_part.lstrip("/")).resolve() if path_part else doc
            if not dest.exists():
                failures.append(f"{doc.relative_to(REPO)}: {target}")
            elif anchor and dest.suffix == ".md" and anchor not in _anchors(dest):
                failures.append(f"{doc.relative_to(REPO)}: {target} (no such heading)")
    assert checked > 0, "scanner found no links"
    assert not failures, "\n".join(failures)


def test_no_references_to_retired_docs() -> None:
    hits = []
    for f in _SCAN:
        if f == Path(__file__).resolve() or not f.exists():
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if "/blob/" in line:
                continue
            hits += [f"{f.relative_to(REPO)}:{n}: {r}" for r in RETIRED if r in line]
    assert not hits, "\n".join(hits)


def test_retired_paths_do_not_exist() -> None:
    lingering = []
    for entry in RETIRED:
        if "/" in entry:
            dest = REPO / entry.rstrip("/")
            if dest.exists():
                lingering.append(str(dest.relative_to(REPO)))
        elif entry.endswith(".md"):
            for candidate in (REPO / entry, REPO / "docs" / entry):
                if candidate.exists():
                    lingering.append(str(candidate.relative_to(REPO)))
    assert not lingering, f"retired paths still exist on disk: {', '.join(lingering)}"


def test_documented_cli_commands_exist() -> None:
    runner = CliRunner()
    failures = []
    checked = 0
    for doc in TREE_DOCS:
        for block in re.findall(r"^```.*?^```", doc.read_text(encoding="utf-8"), re.M | re.S):
            for line in block.splitlines():
                m = re.match(r"(?:\$ )?oplm\s+(\S+)(?:\s+(\S+))?", line.strip())
                if not m:
                    continue
                argv = [m.group(1)]
                if (
                    argv[0] in {"sweep", "slurm", "fold", "data"}
                    and m.group(2)
                    and m.group(2)[0] != "-"
                ):
                    argv.append(m.group(2))
                checked += 1
                if runner.invoke(app, [*argv, "--help"]).exit_code != 0:
                    failures.append(f"{doc.relative_to(REPO)}: oplm {' '.join(argv)}")
    assert checked > 0, "scanner found no documented oplm commands"
    assert not failures, "\n".join(failures)


def test_documented_config_fields_exist() -> None:
    classes = {
        "train": TrainConfig,
        "data": DataConfig,
        "fold": FoldRunConfig,
        "distill": DistillConfig,
        "evo": EvoRunConfig,
    }
    fields = {k: {f.name for f in dataclasses.fields(c)} for k, c in classes.items()}
    model = OplmConfig()
    pat = re.compile(r"(?:`|\s)(model|train|data|fold|distill|evo)\.([a-z_][a-z0-9_]*)(?=[`=.\[])")
    failures = []
    checked = 0
    for doc in TREE_DOCS:
        for section, name in pat.findall(doc.read_text(encoding="utf-8")):
            if name in {"py", "yaml", "md", "json", "safetensors", "pt", "bin", "config"}:
                continue
            checked += 1
            ok = hasattr(model, name) if section == "model" else name in fields[section]
            if not ok:
                failures.append(f"{doc.relative_to(REPO)}: {section}.{name}")
    assert checked > 0, "scanner found no documented config fields"
    assert not failures, "\n".join(failures)


PENDING = "> **Pending:**"


def test_pending_markers_present() -> None:
    expect = {  # doc → issue numbers whose Pending markers must appear in it
        "docs/data.md": ["#121"],  # antibody anneal set
        "docs/training.md": ["#62"],
        "docs/mup-lr.md": ["#70"],
        "docs/inference.md": ["#62"],
        "docs/reproduce.md": ["#70", "#121"],  # production LR, horizon; loss / P@L ranges
    }
    for doc, issues in expect.items():
        # each marker is its blockquote: the Pending line plus the consecutive ">" lines after it
        text = (REPO / doc).read_text()
        markers = re.findall(rf"^{re.escape(PENDING)}.*(?:\n>.*)*", text, re.MULTILINE)
        for issue in issues:
            assert any(issue in m for m in markers), f"{doc}: no Pending marker for {issue}"


def test_pending_markers_have_the_exact_form() -> None:
    """Every Pending blockquote reads ``> **Pending:** <what> (waiting on #N).``"""
    bad = []
    for doc in TREE_DOCS:
        text = _FENCE.sub("", doc.read_text(encoding="utf-8"))
        for quote in re.findall(r"^>.*(?:\n>.*)*", text, re.MULTILINE):
            if "**Pending:**" not in quote:
                continue
            lines = quote.splitlines()
            joined = " ".join(line[1:].strip() for line in lines)
            if (
                not lines[0].startswith(f"{PENDING} ")
                or quote.count("**Pending:**") != 1
                or not re.search(r"\(waiting on #\d+\)\.$", joined)
            ):
                bad.append(f"{doc.relative_to(REPO)}: {joined}")
    assert not bad, "\n".join(bad)


def test_methods_evidence_csv_conventions() -> None:
    evidence_root = REPO / "docs" / "methods" / "evidence"
    records = sorted(p for p in evidence_root.iterdir() if p.is_dir())
    assert records, "no docs/methods/evidence/ records found"
    expected_leading = ["arm", "wandb_run", "job_id", "commit", "step"]
    failures = []
    for rec in records:
        if not (rec / "README.md").is_file():
            failures.append(f"{rec.relative_to(REPO)}: missing README.md")
        csv_path = rec / "results.csv"
        if not csv_path.is_file():
            failures.append(f"{rec.relative_to(REPO)}: missing results.csv")
        else:
            with csv_path.open(newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
            if header[: len(expected_leading)] != expected_leading:
                rel = csv_path.relative_to(REPO)
                failures.append(f"{rel}: leading columns {header[:5]} != {expected_leading}")
        for forbidden in ("configs", "raw"):
            if (rec / forbidden).exists():
                failures.append(f"{rec.relative_to(REPO)}: forbidden subdirectory {forbidden}/")
    assert not failures, "\n".join(failures)
