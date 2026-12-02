"""
Content-addressed cache for the document text read_file extracts.

Entries are keyed by the file's bytes rather than its path, so the same
document read under another name, from another task, or through a line range
is parsed once. They are isolated per workspace owner (plus the workspace's
execution-scope segments) and per output variant, and live under the storage
root instead of a workspace so they never show up in user file lists or
sandbox mounts.

The scope drops a trailing per-task segment on purpose. A task that asks for
its own isolation carries ``("tasks", <task id>)`` at the end of its execution
scope, so keeping that segment would make every one of its tasks parse the
same file again. Sharing across them leaks nothing: an entry is addressed by
the sha256 of the file's bytes and holds only the text parsed out of exactly
those bytes, so a hit means the reader already had the same bytes in hand and
can only be handed text for content it already has.

A result that does not cover the whole document is stored as an incomplete
entry and kept only briefly: read_file answers from a PDF's text layer when
recognition is unavailable, and that answer is worth reusing for a moment but
should be retried rather than served for days.

The cache is an accelerator, not the source of truth: an entry is written
atomically next to its final name, so a reader sees either the previous entry
or the complete new one, never a half-written file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from ....config import (
    get_read_file_document_cache_partial_ttl_seconds,
    get_read_file_document_cache_ttl_seconds,
    get_storage_root,
)

if TYPE_CHECKING:
    from ...workspace import TaskWorkspace

logger = logging.getLogger(__name__)

# Bump when the text read_file returns for a document changes shape, so old
# entries are not served to a reader that expects the new format.
READ_FILE_CACHE_VARIANT = "read_file-v1"

_CACHE_VERSION = 1
_CACHE_DIR_NAME = "read_file_documents"
_HASH_CHUNK_BYTES = 1024 * 1024


class ExtractedText(Protocol):
    """Extraction result that reports whether it covers the whole document.

    ``extract`` may return a plain ``str`` (always a complete result) or an
    object with ``text`` and ``complete``; the latter is the shape a parser
    uses when it can return a partial document. They are read-only so a frozen
    result type satisfies the protocol.
    """

    @property
    def text(self) -> str: ...

    @property
    def complete(self) -> bool: ...


Extract = Callable[[str], str | ExtractedText]


@dataclass(frozen=True)
class _TextEntry:
    text: str
    complete: bool
    created_at: float


@dataclass(frozen=True)
class _ErrorEntry:
    error: str
    created_at: float


_Entry = _TextEntry | _ErrorEntry


@dataclass
class _LockSlot:
    lock: threading.Lock
    users: int


_locks_guard = threading.Lock()
_locks: dict[str, _LockSlot] = {}


def cache_dir_for_workspace(workspace: TaskWorkspace) -> Path:
    """Return the cache directory for one workspace's owner and scope.

    The owner id and the scope segments are hashed into a single directory
    name, so no user identifier appears in the path. Without an owner the
    resolved base directory identifies the workspace instead.
    """
    if workspace.owner_user_id is not None:
        identity = f"user:{workspace.owner_user_id}/" + "/".join(
            _shared_scope_segments(workspace.scope_segments)
        )
    else:
        identity = f"dir:{workspace.base_dir}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
    return get_storage_root() / "cache" / _CACHE_DIR_NAME / digest


def _shared_scope_segments(scope_segments: tuple[str, ...]) -> tuple[str, ...]:
    """Drop a trailing per-task segment from the scope a cache entry lives in."""
    if len(scope_segments) >= 2 and scope_segments[-2] == "tasks":
        return scope_segments[:-2]
    return scope_segments


def cached_extraction(
    workspace: TaskWorkspace,
    path: str | Path,
    variant: str,
    extract: Extract,
    *,
    clock: Callable[[], float] = time.time,
) -> str:
    """Return the text of ``path``, reusing a cached extraction if it is fresh.

    Args:
        workspace: The workspace the read runs for; it defines the cache
            scope. Distinct owners never share entries, and neither do
            distinct scope segments of one owner apart from the trailing
            per-task segment the module docstring describes.
        path: File to read. Only its content decides the cache key.
        variant: Output-format discriminator; change it when the text this
            caller produces changes.
        extract: Called with the file path on a cache miss.
        clock: Time source for entry timestamps and expiry checks.

    Returns:
        The extracted text (complete or, for a fresh partial entry, partial).

    Raises:
        ValueError: from ``extract``, re-raised from the cache while a stored
            failure is fresh. Other exceptions are not cached.
    """
    complete_ttl = get_read_file_document_cache_ttl_seconds()
    if complete_ttl <= 0:
        return _normalize(extract(str(path)))[0]

    partial_ttl = get_read_file_document_cache_partial_ttl_seconds()
    source = Path(path)
    sha256 = _content_sha256(source)
    cache_dir = cache_dir_for_workspace(workspace)
    cache_path = cache_dir / f"{sha256}-{variant}.json"

    now = clock()
    entry = _fresh_entry(
        cache_path, now=now, complete_ttl=complete_ttl, partial_ttl=partial_ttl
    )
    if entry is not None:
        return _hit(source, sha256, entry, now=now)

    with _extraction_lock(str(cache_path)):
        # Another reader may have parsed while this one waited for the lock.
        now = clock()
        entry = _fresh_entry(
            cache_path, now=now, complete_ttl=complete_ttl, partial_ttl=partial_ttl
        )
        if entry is not None:
            return _hit(source, sha256, entry, now=now)

        try:
            result = extract(str(path))
        except ValueError as exc:
            entry = _ErrorEntry(error=str(exc), created_at=clock())
            _write_entry(
                cache_dir,
                cache_path,
                entry,
                variant=variant,
                sha256=sha256,
                complete_ttl=complete_ttl,
                partial_ttl=partial_ttl,
            )
            raise

        text, complete = _normalize(result)
        entry = _TextEntry(text=text, complete=complete, created_at=clock())
        _write_entry(
            cache_dir,
            cache_path,
            entry,
            variant=variant,
            sha256=sha256,
            complete_ttl=complete_ttl,
            partial_ttl=partial_ttl,
        )
        return text


def _content_sha256(path: Path) -> str:
    """Return the hex sha256 of a file's bytes, read in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize(result: str | ExtractedText) -> tuple[str, bool]:
    if isinstance(result, str):
        return result, True
    return result.text, result.complete


def _ttl_for(entry: _Entry, *, complete_ttl: int, partial_ttl: int) -> int:
    if isinstance(entry, _TextEntry) and entry.complete:
        return complete_ttl
    return partial_ttl


def _fresh_entry(
    cache_path: Path, *, now: float, complete_ttl: int, partial_ttl: int
) -> _Entry | None:
    """Return the entry if it is still valid, deleting it when it is not."""
    entry = _load_entry(cache_path)
    if entry is None:
        return None
    if now - entry.created_at >= _ttl_for(
        entry, complete_ttl=complete_ttl, partial_ttl=partial_ttl
    ):
        cache_path.unlink(missing_ok=True)
        return None
    return entry


def _load_entry(cache_path: Path) -> _Entry | None:
    try:
        raw = cache_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    data = json.loads(raw)
    if data.get("version") != _CACHE_VERSION:
        return None
    created_at = data["created_at"]
    if data["error"] is not None:
        return _ErrorEntry(error=data["error"], created_at=created_at)
    return _TextEntry(
        text=data["text"], complete=data["complete"], created_at=created_at
    )


def _hit(source: Path, sha256: str, entry: _Entry, *, now: float) -> str:
    logger.info(
        "Document cache hit for %s (sha256 %s, complete %s, age %ds)",
        source.name,
        sha256[:12],
        isinstance(entry, _TextEntry) and entry.complete,
        int(now - entry.created_at),
    )
    if isinstance(entry, _ErrorEntry):
        raise ValueError(entry.error)
    return entry.text


def _write_entry(
    cache_dir: Path,
    cache_path: Path,
    entry: _Entry,
    *,
    variant: str,
    sha256: str,
    complete_ttl: int,
    partial_ttl: int,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    _prune_expired(
        cache_dir,
        now=entry.created_at,
        complete_ttl=complete_ttl,
        partial_ttl=partial_ttl,
    )
    text_entry = entry if isinstance(entry, _TextEntry) else None
    error_entry = entry if isinstance(entry, _ErrorEntry) else None
    payload = {
        "version": _CACHE_VERSION,
        "variant": variant,
        "sha256": sha256,
        "complete": text_entry.complete if text_entry is not None else False,
        "text": text_entry.text if text_entry is not None else None,
        "error": error_entry.error if error_entry is not None else None,
        "created_at": entry.created_at,
    }
    fd, temp_name = tempfile.mkstemp(
        dir=cache_dir, prefix=f".{cache_path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(temp_name, cache_path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _prune_expired(
    cache_dir: Path, *, now: float, complete_ttl: int, partial_ttl: int
) -> None:
    """Drop expired entries from this scope directory while writing."""
    for candidate in cache_dir.iterdir():
        if candidate.suffix != ".json":
            continue
        entry = _load_entry(candidate)
        if entry is None:
            continue
        if now - entry.created_at >= _ttl_for(
            entry, complete_ttl=complete_ttl, partial_ttl=partial_ttl
        ):
            candidate.unlink(missing_ok=True)


@contextmanager
def _extraction_lock(key: str) -> Iterator[None]:
    """Serialize extraction of one cache key inside this process.

    A thread registers before it acquires and leaves only after it releases,
    so a slot is never removed while a holder or waiter still needs it. The
    slot disappears with its last user, which bounds the table to the
    documents being extracted right now rather than everything ever read.
    """
    with _locks_guard:
        slot = _locks.get(key)
        if slot is None:
            slot = _LockSlot(lock=threading.Lock(), users=0)
            _locks[key] = slot
        slot.users += 1
    try:
        with slot.lock:
            yield
    finally:
        with _locks_guard:
            slot.users -= 1
            if slot.users == 0:
                del _locks[key]
