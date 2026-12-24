"""Tests for tools.evo_data.s3_stream."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from tools.evo_data import s3_stream
from tools.evo_data.s3_stream import (
    download_s3_file,
    is_s3_uri,
    iter_prefetched_s3_files,
    list_s3_parquet_uris,
)


def _write_fake_s5cmd(script_path: Path, body: str) -> str:
    """Create an executable Python mock ``s5cmd`` script and return its path string."""
    script_path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    script_path.chmod(0o755)
    return str(script_path)


def test_is_s3_uri() -> None:
    assert is_s3_uri("s3://bucket/prefix") is True
    assert is_s3_uri("s3://bucket/a/b/c.parquet") is True
    assert is_s3_uri("s3://b") is True
    assert is_s3_uri("/local/path") is False
    assert is_s3_uri(Path("/local/path")) is False
    assert is_s3_uri("https://example.com/file.parquet") is False
    assert is_s3_uri("") is False


def test_list_s3_parquet_uris_parsing_sorting_dedup_endpoint_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(s3_stream, "_RETRY_BACKOFF_BASE_S", 0.001)
    state_file = tmp_path / "ls_state.json"
    state_file.write_text(json.dumps({"calls": []}), encoding="utf-8")

    mock_bin = _write_fake_s5cmd(
        tmp_path / "mock_s5cmd",
        f"""
import json
import sys
from pathlib import Path

state_path = Path({str(state_file)!r})
state = json.loads(state_path.read_text(encoding="utf-8"))
state["calls"].append(sys.argv[1:])
state_path.write_text(json.dumps(state), encoding="utf-8")

args = sys.argv[1:]
if len(state["calls"]) == 1:
    sys.stderr.write("transient network timeout\\n")
    sys.exit(1)

if args[-1].endswith("/empty/*.parquet"):
    sys.exit(0)
if args[-1].endswith("/no_obj/*.parquet"):
    sys.stderr.write('ERROR "ls s3://b/no_obj/*.parquet": no object found\\n')
    sys.exit(1)
if args[-1].endswith("/always_fail/*.parquet"):
    sys.stderr.write("internal server error\\n")
    sys.exit(2)

print("                                   DIR  nested/")
print("2026/05/01 12:00:01        1234  shard-00002.parquet")
print("2026/05/01 12:00:02          42  .hidden.parquet")
print("2026/05/01 12:00:03        5678  shard-00000.parquet")
print("2026/05/01 12:00:03        5678  shard-00000.parquet")
print("2026/05/01 12:00:04        9012  shard-00001.parquet")
print("2026/05/01 12:00:05        1000  sub/.dotfile.parquet")
""",
    )

    # First call fails transiently, second succeeds; trailing slash normalized.
    uris_with_slash = list_s3_parquet_uris(
        "s3://my-bucket/layer1/",
        endpoint_url="https://s3.example.org",
        s5cmd_bin=mock_bin,
        retries=3,
    )
    assert uris_with_slash == [
        "s3://my-bucket/layer1/shard-00000.parquet",
        "s3://my-bucket/layer1/shard-00001.parquet",
        "s3://my-bucket/layer1/shard-00002.parquet",
    ]

    # Without trailing slash produces identical query and URIs.
    uris_no_slash = list_s3_parquet_uris(
        "s3://my-bucket/layer1",
        pattern="shard-*.parquet",
        s5cmd_bin=mock_bin,
        retries=2,
    )
    assert uris_no_slash == uris_with_slash

    calls = json.loads(state_file.read_text(encoding="utf-8"))["calls"]
    assert calls[0] == [
        "--endpoint-url",
        "https://s3.example.org",
        "ls",
        "s3://my-bucket/layer1/*.parquet",
    ]
    assert calls[1] == calls[0]
    assert calls[2] == ["ls", "s3://my-bucket/layer1/shard-*.parquet"]

    # Empty listing (exit 0, no objects) -> FileNotFoundError immediately
    with pytest.raises(FileNotFoundError, match="No matching S3 objects"):
        list_s3_parquet_uris("s3://my-bucket/empty", s5cmd_bin=mock_bin, retries=3)

    # s5cmd "no object found" (exit 1) -> FileNotFoundError without burning retries
    calls_before = len(json.loads(state_file.read_text(encoding="utf-8"))["calls"])
    with pytest.raises(FileNotFoundError, match="No matching S3 objects"):
        list_s3_parquet_uris("s3://my-bucket/no_obj", s5cmd_bin=mock_bin, retries=3)
    calls_after = len(json.loads(state_file.read_text(encoding="utf-8"))["calls"])
    assert calls_after - calls_before == 1

    # Persistent failure exhausts retries and raises RuntimeError
    calls_before_fail = calls_after
    with pytest.raises(RuntimeError, match="s5cmd ls failed"):
        list_s3_parquet_uris("s3://my-bucket/always_fail", s5cmd_bin=mock_bin, retries=3)
    calls_after_fail = len(json.loads(state_file.read_text(encoding="utf-8"))["calls"])
    assert calls_after_fail - calls_before_fail == 3

    # Validation errors
    with pytest.raises(ValueError, match="s3://"):
        list_s3_parquet_uris("/local/dir", s5cmd_bin=mock_bin)
    with pytest.raises(ValueError, match="retries"):
        list_s3_parquet_uris("s3://b/p", s5cmd_bin=mock_bin, retries=0)


def test_download_s3_file_atomic_retry_size_check_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(s3_stream, "_RETRY_BACKOFF_BASE_S", 0.001)
    state_file = tmp_path / "cp_state.json"
    state_file.write_text(json.dumps({"attempt": 0, "cmds": []}), encoding="utf-8")

    mock_bin = _write_fake_s5cmd(
        tmp_path / "mock_s5cmd_cp",
        f"""
import json
import sys
from pathlib import Path

state_path = Path({str(state_file)!r})
state = json.loads(state_path.read_text(encoding="utf-8"))
state["attempt"] += 1
state["cmds"].append(sys.argv[1:])
state_path.write_text(json.dumps(state), encoding="utf-8")

args = sys.argv[1:]
src = args[-2]
dst = Path(args[-1])

if src.endswith("/flaky.parquet"):
    if state["attempt"] == 1:
        dst.write_bytes(b"partial")
        sys.stderr.write("connection reset\\n")
        sys.exit(1)
    dst.write_bytes(b"0123456789")
    sys.exit(0)

if src.endswith("/empty.parquet"):
    dst.write_bytes(b"")
    sys.exit(0)

if src.endswith("/wrong_size.parquet"):
    dst.write_bytes(b"abc")
    sys.exit(0)

sys.stderr.write("fatal error\\n")
sys.exit(1)
""",
    )

    dst = tmp_path / "nested" / "flaky.parquet"
    out = download_s3_file(
        "s3://bucket/flaky.parquet",
        dst,
        endpoint_url="https://endpoint.test",
        s5cmd_bin=mock_bin,
        retries=3,
        expected_bytes=10,
    )
    assert out == dst
    assert dst.read_bytes() == b"0123456789"
    # Verify s5cmd wrote into sibling atomic temp file and left no temp files behind
    cmds = json.loads(state_file.read_text(encoding="utf-8"))["cmds"]
    assert len(cmds) == 2
    assert cmds[0][:2] == ["--endpoint-url", "https://endpoint.test"]
    assert cmds[0][2] == "cp"
    tmp_target = Path(cmds[0][-1])
    assert tmp_target.parent == dst.parent
    assert tmp_target.name.startswith(".flaky.parquet.tmp.")
    assert [p.name for p in dst.parent.iterdir()] == ["flaky.parquet"]

    # 0-byte download fails all retries and cleans up temp files
    empty_dst = tmp_path / "empty_dir" / "empty.parquet"
    with pytest.raises(RuntimeError, match="empty file"):
        download_s3_file("s3://bucket/empty.parquet", empty_dst, s5cmd_bin=mock_bin, retries=2)
    assert not empty_dst.exists()
    assert list(empty_dst.parent.iterdir()) == []

    # expected_bytes mismatch fails all retries and cleans up temp files
    wrong_dst = tmp_path / "wrong_dir" / "wrong_size.parquet"
    with pytest.raises(RuntimeError, match="size mismatch"):
        download_s3_file(
            "s3://bucket/wrong_size.parquet",
            wrong_dst,
            s5cmd_bin=mock_bin,
            retries=2,
            expected_bytes=99,
        )
    assert not wrong_dst.exists()
    assert list(wrong_dst.parent.iterdir()) == []


@pytest.mark.parametrize("prefetch", [0, 1, 2])
def test_iter_prefetched_s3_files_order_bounded_disk_and_cleanup(
    tmp_path: Path, prefetch: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    uris = [f"s3://bucket/shards/shard-{i:05d}.parquet" for i in range(6)]
    cache_dir = tmp_path / f"cache_p{prefetch}"

    peak_files = 0
    lock = threading.Lock()

    def fake_download(
        s3_uri: str,
        dst_path: Path,
        *,
        endpoint_url: str | None = None,
        s5cmd_bin: str = "s5cmd",
        retries: int = 3,
        expected_bytes: int | None = None,
    ) -> Path:
        del endpoint_url, s5cmd_bin, retries, expected_bytes
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_text(f"payload:{s3_uri}", encoding="utf-8")
        with lock:
            nonlocal peak_files
            current = len(list(dst_path.parent.iterdir()))
            peak_files = max(peak_files, current)
        return dst_path

    monkeypatch.setattr(s3_stream, "download_s3_file", fake_download)

    seen_names: list[str] = []
    prev_path: Path | None = None
    for name, local_path in iter_prefetched_s3_files(uris, cache_dir, prefetch=prefetch):
        if prev_path is not None:
            # Previously yielded shard must already have been deleted!
            assert not prev_path.exists()
        assert local_path.is_file()
        assert local_path.read_text(encoding="utf-8") == f"payload:s3://bucket/shards/{name}"
        with lock:
            current = len(list(cache_dir.iterdir()))
            peak_files = max(peak_files, current)
        seen_names.append(name)
        prev_path = local_path
        time.sleep(0.01)

    assert seen_names == [f"shard-{i:05d}.parquet" for i in range(6)]
    assert peak_files <= prefetch + 1
    assert not cache_dir.exists()


@pytest.mark.parametrize("prefetch", [0, 1, 2])
def test_iter_prefetched_s3_files_early_break_cleans_up_without_deadlock(
    tmp_path: Path, prefetch: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    uris = [f"s3://bucket/shards/shard-{i:05d}.parquet" for i in range(10)]
    cache_dir = tmp_path / f"cache_break_p{prefetch}"
    downloaded_count = 0
    prefetched_ready = threading.Event()

    def fake_download(
        s3_uri: str,
        dst_path: Path,
        *,
        endpoint_url: str | None = None,
        s5cmd_bin: str = "s5cmd",
        retries: int = 3,
        expected_bytes: int | None = None,
    ) -> Path:
        del endpoint_url, s5cmd_bin, retries, expected_bytes
        nonlocal downloaded_count
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_text(s3_uri, encoding="utf-8")
        downloaded_count += 1
        if downloaded_count >= prefetch + 1:
            prefetched_ready.set()
        return dst_path

    monkeypatch.setattr(s3_stream, "download_s3_file", fake_download)

    yielded_path: Path | None = None
    gen = iter_prefetched_s3_files(uris, cache_dir, prefetch=prefetch)
    try:
        for name, local_path in gen:
            assert name == "shard-00000.parquet"
            yielded_path = local_path
            if prefetch >= 1:
                # Wait until producer fills the prefetch buffer and blocks on capacity!
                assert prefetched_ready.wait(timeout=2.0)
                time.sleep(0.02)
            break
    finally:
        gen.close()

    assert yielded_path is not None and not yielded_path.exists()
    assert not cache_dir.exists()
    assert all(t.name != "s3-prefetch" for t in threading.enumerate())


@pytest.mark.parametrize("fail_index", [0, 2])
def test_iter_prefetched_s3_files_propagates_background_exception(
    tmp_path: Path, fail_index: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    uris = [f"s3://bucket/shards/shard-{i:05d}.parquet" for i in range(5)]
    cache_dir = tmp_path / f"cache_err_{fail_index}"

    def fake_download(
        s3_uri: str,
        dst_path: Path,
        *,
        endpoint_url: str | None = None,
        s5cmd_bin: str = "s5cmd",
        retries: int = 3,
        expected_bytes: int | None = None,
    ) -> Path:
        del endpoint_url, s5cmd_bin, retries, expected_bytes
        if s3_uri.endswith(f"shard-{fail_index:05d}.parquet"):
            raise RuntimeError(f"simulated download failure at {fail_index}")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_text(s3_uri, encoding="utf-8")
        return dst_path

    monkeypatch.setattr(s3_stream, "download_s3_file", fake_download)

    seen: list[str] = []
    with pytest.raises(RuntimeError, match=f"simulated download failure at {fail_index}"):
        for name, local_path in iter_prefetched_s3_files(uris, cache_dir, prefetch=2):
            assert local_path.is_file()
            seen.append(name)

    assert seen == [f"shard-{i:05d}.parquet" for i in range(fail_index)]
    assert not cache_dir.exists()
    assert all(t.name != "s3-prefetch" for t in threading.enumerate())


def test_iter_prefetched_s3_files_empty_and_preexisting_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unused_cache = tmp_path / "never_created"
    assert list(iter_prefetched_s3_files([], unused_cache, prefetch=1)) == []
    assert not unused_cache.exists()

    existing_cache = tmp_path / "existing_cache"
    existing_cache.mkdir()

    def fake_download(s3_uri: str, dst_path: Path, **_kwargs: Any) -> Path:
        dst_path.write_text(s3_uri, encoding="utf-8")
        return dst_path

    monkeypatch.setattr(s3_stream, "download_s3_file", fake_download)
    names = [
        name
        for name, _ in iter_prefetched_s3_files(
            ["s3://bucket/shard-00000.parquet"], existing_cache, prefetch=1
        )
    ]
    assert names == ["shard-00000.parquet"]
    assert existing_cache.is_dir()
    assert list(existing_cache.iterdir()) == []
