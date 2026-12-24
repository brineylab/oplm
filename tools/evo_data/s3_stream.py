"""S3 streaming helpers backed by ``s5cmd`` with bounded local prefetch."""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

_T = TypeVar("_T")
_RETRY_BACKOFF_BASE_S: float = 0.25


@contextlib.contextmanager
def closing_iterator(iterator: Iterator[_T]) -> Iterator[Iterator[_T]]:
    """Ensure generator-backed iterators are closed deterministically on scope exit."""
    try:
        yield iterator
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()


def is_s3_uri(value: str | Path) -> bool:
    """Return True iff ``value`` starts with the ``s3://`` URI scheme."""
    return str(value).startswith("s3://")


def _build_s5cmd_prefix(s5cmd_bin: str, endpoint_url: str | None) -> list[str]:
    cmd = [s5cmd_bin]
    if endpoint_url:
        cmd.extend(["--endpoint-url", endpoint_url])
    return cmd


def _sleep_with_stop(seconds: float, stop_event: threading.Event | None) -> bool:
    """Sleep for ``seconds``, returning True early if ``stop_event`` becomes set."""
    if stop_event is not None:
        return stop_event.wait(timeout=seconds)
    time.sleep(seconds)
    return False


def _parse_s5cmd_ls_output(stdout: str, normalized_prefix: str) -> list[str]:
    """Parse ``s5cmd ls`` lines into deduplicated full S3 URIs sorted by basename."""
    seen_uris: set[str] = set()
    for raw_line in stdout.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 3)
        if len(parts) != 4 or not parts[2].isdigit():
            continue
        raw_name = parts[3].strip()
        if not raw_name or raw_name.endswith("/"):
            continue
        if is_s3_uri(raw_name):
            uri = raw_name
            basename = raw_name.rsplit("/", 1)[-1]
        else:
            rel_key = raw_name.lstrip("/")
            basename = rel_key.rsplit("/", 1)[-1]
            uri = f"{normalized_prefix}/{rel_key}"
        if not basename or basename.startswith("."):
            continue
        seen_uris.add(uri)
    return sorted(seen_uris, key=lambda u: (u.rsplit("/", 1)[-1], u))


def list_s3_parquet_uris(
    s3_prefix: str,
    *,
    endpoint_url: str | None = None,
    pattern: str = "*.parquet",
    s5cmd_bin: str = "s5cmd",
    retries: int = 3,
) -> list[str]:
    """List Parquet object URIs under an S3 prefix using ``s5cmd ls``.

    Args:
        s3_prefix: S3 prefix URI (with or without a trailing slash).
        endpoint_url: Optional custom S3 endpoint URL passed via ``--endpoint-url``.
        pattern: Glob pattern appended beneath ``s3_prefix`` (default ``"*.parquet"``).
        s5cmd_bin: Executable name or path for ``s5cmd``.
        retries: Maximum number of attempts on transient non-zero ``s5cmd`` exits.

    Returns:
        Sorted, deduplicated list of matching ``s3://`` object URIs (excluding hidden
        ``.*`` basenames).

    Raises:
        ValueError: If ``s3_prefix`` is not a valid ``s3://`` URI, ``pattern`` is empty,
            or ``retries < 1``.
        FileNotFoundError: If no matching objects exist under ``s3_prefix`` (or ``s5cmd_bin``
            cannot be executed).
        RuntimeError: If ``s5cmd ls`` fails across all retry attempts.
    """
    if not is_s3_uri(s3_prefix):
        raise ValueError(f"Expected s3:// URI for s3_prefix, got {s3_prefix!r}")
    normalized_prefix = s3_prefix.rstrip("/")
    if not normalized_prefix.removeprefix("s3://"):
        raise ValueError(f"Invalid S3 URI (missing bucket): {s3_prefix!r}")
    clean_pattern = pattern.lstrip("/")
    if not clean_pattern:
        raise ValueError("pattern must be non-empty")
    if retries < 1:
        raise ValueError(f"retries must be >= 1, got {retries}")

    query = f"{normalized_prefix}/{clean_pattern}"
    cmd = [*_build_s5cmd_prefix(s5cmd_bin, endpoint_url), "ls", query]
    last_error = ""

    for attempt in range(1, retries + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            uris = _parse_s5cmd_ls_output(proc.stdout, normalized_prefix)
            if not uris:
                raise FileNotFoundError(f"No matching S3 objects found for {query}")
            return uris

        err_text = (proc.stderr or proc.stdout or "").strip()
        if "no object found" in err_text.lower():
            raise FileNotFoundError(f"No matching S3 objects found for {query}: {err_text}")
        last_error = f"exit {proc.returncode}: {err_text}"
        if attempt < retries:
            time.sleep(_RETRY_BACKOFF_BASE_S * (2 ** (attempt - 1)))

    raise RuntimeError(f"s5cmd ls failed for {query} after {retries} attempts ({last_error})")


def _download_s3_file_impl(
    s3_uri: str,
    dst_path: Path,
    *,
    endpoint_url: str | None = None,
    s5cmd_bin: str = "s5cmd",
    retries: int = 3,
    expected_bytes: int | None = None,
    stop_event: threading.Event | None = None,
) -> Path:
    if not is_s3_uri(s3_uri):
        raise ValueError(f"Expected s3:// URI, got {s3_uri!r}")
    if retries < 1:
        raise ValueError(f"retries must be >= 1, got {retries}")
    if expected_bytes is not None and expected_bytes < 1:
        raise ValueError(f"expected_bytes must be >= 1, got {expected_bytes}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}")
    cmd = [*_build_s5cmd_prefix(s5cmd_bin, endpoint_url), "cp", s3_uri, str(tmp_path)]
    last_error = ""

    for attempt in range(1, retries + 1):
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError(f"Download cancelled for {s3_uri}")
        tmp_path.unlink(missing_ok=True)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                err_text = (proc.stderr or proc.stdout or "").strip()
                last_error = f"exit {proc.returncode}: {err_text}"
                tmp_path.unlink(missing_ok=True)
            elif not tmp_path.is_file():
                last_error = f"s5cmd cp exited 0 but did not create {tmp_path}"
            else:
                size = tmp_path.stat().st_size
                if size <= 0:
                    last_error = f"downloaded empty file (0 bytes) for {s3_uri}"
                    tmp_path.unlink(missing_ok=True)
                elif expected_bytes is not None and size != expected_bytes:
                    last_error = (
                        f"size mismatch for {s3_uri}: got {size} bytes, expected {expected_bytes}"
                    )
                    tmp_path.unlink(missing_ok=True)
                else:
                    os.replace(tmp_path, dst_path)
                    return dst_path
        except FileNotFoundError:
            tmp_path.unlink(missing_ok=True)
            raise
        except OSError as exc:
            tmp_path.unlink(missing_ok=True)
            last_error = str(exc)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        if attempt < retries and _sleep_with_stop(
            _RETRY_BACKOFF_BASE_S * (2 ** (attempt - 1)), stop_event
        ):
            raise RuntimeError(f"Download cancelled for {s3_uri}")

    raise RuntimeError(f"Failed to download {s3_uri} after {retries} attempts ({last_error})")


def download_s3_file(
    s3_uri: str,
    dst_path: Path,
    *,
    endpoint_url: str | None = None,
    s5cmd_bin: str = "s5cmd",
    retries: int = 3,
    expected_bytes: int | None = None,
) -> Path:
    """Atomically download one S3 object to ``dst_path`` via ``s5cmd cp``.

    Writes into a sibling temporary file, validates non-zero size (and optional exact
    byte count), and atomically moves it into place with :func:`os.replace`.

    Args:
        s3_uri: Source ``s3://`` object URI.
        dst_path: Destination local file path.
        endpoint_url: Optional custom S3 endpoint URL passed via ``--endpoint-url``.
        s5cmd_bin: Executable name or path for ``s5cmd``.
        retries: Maximum download attempts before failing.
        expected_bytes: Optional exact expected file size in bytes.

    Returns:
        The destination ``dst_path`` on success.

    Raises:
        ValueError: On invalid URI, ``retries < 1``, or invalid ``expected_bytes``.
        FileNotFoundError: If ``s5cmd_bin`` cannot be found on PATH.
        RuntimeError: If all download attempts fail or fail size verification.
    """
    return _download_s3_file_impl(
        s3_uri,
        dst_path,
        endpoint_url=endpoint_url,
        s5cmd_bin=s5cmd_bin,
        retries=retries,
        expected_bytes=expected_bytes,
    )


_DEFAULT_DOWNLOAD_S3_FILE = download_s3_file


def iter_prefetched_s3_files(
    s3_uris: Sequence[str],
    cache_dir: Path,
    *,
    endpoint_url: str | None = None,
    prefetch: int = 1,
    s5cmd_bin: str = "s5cmd",
    retries: int = 3,
) -> Iterator[tuple[str, Path]]:
    """Stream S3 objects locally with bounded prefetch and immediate post-yield deletion.

    At most ``prefetch + 1`` files exist under ``cache_dir`` simultaneously (1 active file
    being processed by the caller plus up to ``prefetch`` prefetched files). Every yielded
    file is unconditionally deleted when the caller advances, breaks early, or raises.

    Args:
        s3_uris: Ordered sequence of ``s3://`` object URIs to stream.
        cache_dir: Local directory used for transient downloaded objects.
        endpoint_url: Optional custom S3 endpoint URL passed via ``--endpoint-url``.
        prefetch: Number of files to prefetch asynchronously ahead of the consumer.
            ``0`` disables background threads and downloads synchronously.
        s5cmd_bin: Executable name or path for ``s5cmd``.
        retries: Maximum download attempts per object.

    Yields:
        ``(basename, local_path)`` pairs in the exact order of ``s3_uris``.
    """
    if prefetch < 0:
        raise ValueError(f"prefetch must be >= 0, got {prefetch}")
    if retries < 1:
        raise ValueError(f"retries must be >= 1, got {retries}")
    if not s3_uris:
        return

    items: list[tuple[str, str]] = []
    seen_names: set[str] = set()
    for uri in s3_uris:
        if not is_s3_uri(uri):
            raise ValueError(f"Expected s3:// URI, got {uri!r}")
        name = uri.rstrip("/").rsplit("/", 1)[-1]
        if not name or name.startswith("."):
            raise ValueError(f"Invalid S3 object name in URI {uri!r}")
        if name in seen_names:
            raise ValueError(f"Duplicate object basename {name!r} in s3_uris")
        seen_names.add(name)
        items.append((uri, name))

    created_cache_dir = not cache_dir.exists()
    cache_dir.mkdir(parents=True, exist_ok=True)

    if prefetch == 0:
        try:
            for uri, name in items:
                local_path = cache_dir / name
                download_s3_file(
                    uri,
                    local_path,
                    endpoint_url=endpoint_url,
                    s5cmd_bin=s5cmd_bin,
                    retries=retries,
                )
                try:
                    yield name, local_path
                finally:
                    local_path.unlink(missing_ok=True)
        finally:
            if created_cache_dir:
                with contextlib.suppress(OSError):
                    cache_dir.rmdir()
        return

    cond = threading.Condition()
    stop_event = threading.Event()
    ready: deque[tuple[str, Path]] = deque()
    on_disk_count = 0
    max_on_disk = prefetch + 1
    producer_done = False
    producer_error: BaseException | None = None

    def _producer() -> None:
        nonlocal on_disk_count, producer_done, producer_error
        try:
            for uri, name in items:
                with cond:
                    while not stop_event.is_set() and on_disk_count >= max_on_disk:
                        cond.wait()
                    if stop_event.is_set():
                        return
                    on_disk_count += 1

                local_path = cache_dir / name
                try:
                    if download_s3_file is _DEFAULT_DOWNLOAD_S3_FILE:
                        _download_s3_file_impl(
                            uri,
                            local_path,
                            endpoint_url=endpoint_url,
                            s5cmd_bin=s5cmd_bin,
                            retries=retries,
                            stop_event=stop_event,
                        )
                    else:
                        download_s3_file(
                            uri,
                            local_path,
                            endpoint_url=endpoint_url,
                            s5cmd_bin=s5cmd_bin,
                            retries=retries,
                        )
                except BaseException:
                    local_path.unlink(missing_ok=True)
                    with cond:
                        on_disk_count -= 1
                        cond.notify_all()
                    if stop_event.is_set():
                        return
                    raise

                with cond:
                    if stop_event.is_set():
                        local_path.unlink(missing_ok=True)
                        on_disk_count -= 1
                        cond.notify_all()
                        return
                    ready.append((name, local_path))
                    cond.notify_all()
        except BaseException as exc:
            with cond:
                if not stop_event.is_set():
                    producer_error = exc
                cond.notify_all()
        finally:
            with cond:
                producer_done = True
                cond.notify_all()

    worker = threading.Thread(target=_producer, name="s3-prefetch", daemon=True)
    worker.start()
    try:
        while True:
            with cond:
                while not ready and producer_error is None and not producer_done:
                    cond.wait()
                if ready:
                    name, local_path = ready.popleft()
                elif producer_error is not None:
                    raise producer_error
                else:
                    break
            try:
                yield name, local_path
            finally:
                local_path.unlink(missing_ok=True)
                with cond:
                    on_disk_count -= 1
                    cond.notify_all()
    finally:
        with cond:
            stop_event.set()
            while ready:
                _, leftover_path = ready.popleft()
                leftover_path.unlink(missing_ok=True)
                on_disk_count -= 1
            cond.notify_all()
        worker.join()
        with cond:
            while ready:
                _, leftover_path = ready.popleft()
                leftover_path.unlink(missing_ok=True)
                on_disk_count -= 1
        if created_cache_dir:
            with contextlib.suppress(OSError):
                cache_dir.rmdir()
