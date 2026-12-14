"""
Content-addressed cache for the document text read_file extracts.

Entries are keyed by the file's bytes, the format its lowercased suffix names,
and the output variant, rather than by its path, so the same document read
under another name, from another task, or through a line range is parsed once.
A ``.md`` and a ``.csv`` holding the same bytes are different inputs -- the
parser dispatches on the suffix -- and get separate entries. Entries are
isolated per workspace owner (plus the workspace's execution-scope segments)
and live under the storage root instead of a workspace so they never show up
in user file lists or sandbox mounts.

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

Entries do not live forever, and deleting the content they were parsed from
deletes them: a task deleted in full, one whose content is redacted and one
whose uploaded files are deleted all remove the whole owner-and-scope
directory their reads wrote to. The cache is not inside the workspace -- it is
shared by every task of that scope -- so it is removed by the deletion paths
themselves, from the same owner and scope they captured
(:func:`remove_cached_documents`). Deleting one uploaded file removes the
entries holding that file's content instead, from the file owner's unscoped
directory and from the scope of the task the file belongs to
(:func:`remove_cached_document`); an entry read in another scope, and one
written by a host that scopes its tasks while the file belongs to none, is
left to its lifetime and the sweep. What no deletion reaches is bounded in
time: a sweep the web application runs about once an hour removes entries
older than the longer of the two lifetimes and the abandoned temporary files a
killed write left behind (:func:`prune_expired_documents`), so document text
stays on disk at most that lifetime plus roughly one sweep interval. An
incomplete result and a stored failure are bounded by the same check, which is
why one may outlive its own, shorter lifetime on disk; the read that asks for
it still rejects it at once.

The locks below are per process, and a deployment can run several processes on
one storage root. A sweep can therefore judge an entry stale in the instant
another process replaces it with a fresh one, and remove the fresh entry too:
the consequence is one parse on the next read, which is why the sweep takes no
cross-process lock. A deletion has the same shape in the other direction: a
sibling task in the same scope may publish entries while the directory is
being removed, so a directory can reappear afterwards holding what the tasks
still reading there parse, and a file that appears in the middle of the
removal can make it fail -- its caller reports the cleanup as failed and
retries, which every deletion path that removes a whole directory allows. A
single upload's deletion is not one of those: it reports no failed removal and
has nothing to re-run, so what it leaves behind is left to the sweep.

A read still in flight when its task is deleted does not put a deleted
file's text back: a write stores nothing once the path it was given is gone
(:func:`_write_entry`), and the deletions that remove a workspace remove it
before the cache directory. The check is only whether the path the reader
asked for still exists before the write; the entry holds the parse snapshot's
text and keeps it even if the file is replaced: its own TTL decides whether a
later read still hits it, and on disk it stays like any other entry until the
sweep removes it at the longer of the two lifetimes. A path outside the
workspace that the deletion leaves in place -- an upload a knowledge base
still holds, or a file under an allowed external directory -- still exists,
and its entry is written. The instant between the check and the write stays
outside this. A deletion of the uploaded files alone leaves the workspace's
copy of each file where it was, so reading that copy later is a new read and
stores what it parses, which is what that deletion asks for.

A read copies the file to a temporary snapshot that keeps its name, then hashes
and parses that snapshot, so the text an entry holds always comes from the
exact bytes its key names -- even when the file is replaced or removed while a
long parse is running. Making that snapshot is cache work, so a snapshot that
cannot be made for any reason -- no temporary directory, a copy that fails, a
temporary filesystem that cannot be read back, a failure nothing above names
-- does not fail the read: it is logged, the cache is skipped for this read,
and the parser is handed the file itself. Removing the snapshot is cache work
for the same reason: a removal that fails for any reason is logged, and the
text or the parser's error it would have replaced is what the read returns or
raises. Neither step catches anything but ``Exception``, so an interrupt still
propagates.

The cache is an accelerator, not the source of truth, and it is never the
reason a read fails. Reading, decoding or validating an entry that fails in
any way -- bytes that are not UTF-8, text that is not JSON, JSON nested deeper
than the decoder will follow, fields that are missing or of the wrong type, a
timestamp outside the range a float holds exactly, an answer that cannot be
built out of the fields -- is a miss, and the document is parsed as if no entry
had been there. Only ``Exception`` is caught, so an interrupt keeps its own way
out. The check that runs before the key's lock reports a miss and leaves such
a file alone: another reader may be replacing it at that moment. The check
under that lock logs one line -- the entry's name and the exception's type,
never its contents -- and removes the file, best effort, before the read parses
the document and replaces it. A reader's removal of a corrupt entry happens
only under the key's lock, never in the check that runs before taking it, so
one reader cannot delete an entry another reader has just written for the same
key. Pruning follows that rule too: a write that finds an expired sibling takes
that sibling's lock without waiting -- skipping it while a reader holds it --
and looks at its age again before removing it. The deletion paths take no key's
lock: a whole scope directory goes at once (:func:`remove_cached_documents`)
and one document's entries go one by one (:func:`remove_cached_document`), as
each function says.

Writing is best effort in the same way. An entry is written atomically next to
its final name, so a reader sees either the previous entry or the complete new
one, never a half-written file, and a write that fails for any reason -- a
read-only directory, a full disk, a replace that raises, a payload that cannot
be serialized, a prune that fails -- is logged, dropped, and leaves the text
this read produced as its answer. A temporary file from a write that was
interrupted is removed when that directory is written next, or by the sweep
once it is an hour old; a name a finished write has already renamed away by
then is skipped, just as a vanished entry is.

A write prunes the scope directory by modification time rather than decoding
every sibling entry, so the text of a sibling is never read. It still
enumerates the directory and stats every entry and temporary file in it, so
the metadata work a write does grows with the number of names in the directory,
not with the amount of text they hold. The sweep uses the same check, so both
share its trade-off: an incomplete result or a failure, which is kept only
briefly, may stay on disk until the longer of the two lifetimes has passed; the
read that asks for it still rejects and deletes it at once, because that is
where its own short lifetime is checked.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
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

# Last integer a float holds exactly. A stored timestamp is compared against
# it before anything converts it to a float, so `now - created_at` cannot
# overflow on a timestamp read out of a cache entry.
_MAX_TIMESTAMP = 2**53

# Temporary files older than this were left behind by a write that was killed.
_STALE_TEMP_SECONDS = 60 * 60

# Stands in for the file being read inside a stored failure message, so an
# entry shared with another name or task does not name the file it came from.
_FILE_PLACEHOLDER = "<file>"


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


@dataclass(frozen=True)
class _StoredFailure:
    """A cached failure, already named for the read that found it.

    Building it -- which rewrites the stored message to name this read's file
    -- is part of the guarded cache read like everything else that comes out
    of an entry. Raising it is not: the caller does that after the guard, so
    the guard that turns every other failure into a miss cannot swallow a
    failure the cache is supposed to serve.
    """

    message: str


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
        return cache_dir_for_scope(workspace.owner_user_id, workspace.scope_segments)
    return _cache_dir_for_identity(f"dir:{workspace.base_dir}")


def cache_dir_for_scope(owner_user_id: int, scope_segments: Sequence[str]) -> Path:
    """Return the directory one owner's scope's entries live in.

    This is the owner half of :func:`cache_dir_for_workspace`, named the same
    way, so a caller holding only the owner and the scope -- a deletion, which
    has no workspace object left to read -- names exactly the directory the
    reads under that scope wrote to. A trailing per-task segment is dropped
    first (see the module docstring), so a caller may pass the task's own
    scope with or without it.
    """
    identity = f"user:{owner_user_id}/" + "/".join(
        _shared_scope_segments(tuple(scope_segments))
    )
    return _cache_dir_for_identity(identity)


def _cache_dir_for_identity(identity: str) -> Path:
    """The one cache directory ``identity`` names."""
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
    return get_storage_root() / "cache" / _CACHE_DIR_NAME / digest


def remove_cached_documents(owner_user_id: int, scope_segments: Sequence[str]) -> None:
    """Delete every entry cached for one owner and scope.

    This is the deletion half of :func:`cache_dir_for_scope`: the directory
    named by the owner and the scope goes as a whole, because that is the unit
    the cache is shared and deleted in. A directory that is not there is a
    success -- a task that never read a document, a deletion being retried,
    and a second deletion of the same owner and scope, which is shared by
    every task of that scope, all have nothing left to do. The directory being
    gone is decided by the removal itself, not by a check before it: between
    such a check and the removal, another deleter or the sweep can remove the
    directory, and that race has the same outcome as finding it absent.

    Another task in the same owner and scope may be reading throughout, and a
    read that misses writes its entry back, so the directory can be rebuilt
    while or after this runs; what it then holds is what those other tasks
    parse. A read still in flight from the task whose deletion removed the
    directory rebuilds it only if the path it was given still exists before
    the write: one inside a workspace the deletion removed is gone and stores
    nothing, while a path the deletion left in place -- inside a workspace it
    kept, or outside one the deletion only unbound (an upload a knowledge base
    still holds, a file under an allowed external directory) -- still exists,
    and its entry is written; the entry holds the parse snapshot's text and
    keeps it even if the file is replaced: its own TTL decides whether a later
    read still hits it, and on disk it stays like any other entry until the
    sweep removes it at the longer of the two lifetimes (see the module
    docstring). The instant between that check and the write stays outside
    this, and a files-only deletion leaves the workspace's copy where it was,
    so a later read of that copy stores its text again.

    A removal can also fail with the directory still where it was: a file
    published in the middle of it makes ``shutil.rmtree`` end on a directory
    that is not empty, and a name it had listed going away -- a writer
    renaming its temporary file onto the final name, a write's own prune
    removing a sibling, a single upload's deletion removing an entry -- makes
    it fail on that name. Both reach the caller, which reports the cleanup as
    failed and retries it, and the retry removes whatever grew back.

    Args:
        owner_user_id: The workspace owner whose entries to delete.
        scope_segments: The execution scope's ``workspace_segments``, with or
            without the trailing per-task segment.

    Raises:
        OSError: from ``shutil.rmtree`` when the directory cannot be removed --
            it is still there after a name it listed went away, or a file
            appeared inside it.
    """
    cache_dir = cache_dir_for_scope(owner_user_id, scope_segments)
    try:
        shutil.rmtree(cache_dir)
    except FileNotFoundError:
        if not cache_dir.exists():
            # Another deletion of the same owner and scope, or the sweep
            # emptying the directory, got there first. The outcome asked for
            # is the one on disk, so this is a success.
            return
        # One of the names the removal listed went away while it ran, and the
        # directory itself is still there: the removal did not finish.
        raise


def remove_cached_document(
    owner_user_id: int, scope_segments: Sequence[str], sha256: str
) -> None:
    """Delete every entry holding one document's text from one scope.

    This is the single-file half of :func:`remove_cached_documents`. An entry
    is named by the sha256 of the bytes it was parsed from, so a document's
    entries are the names in the scope directory that start with that digest,
    whatever the suffix and variant each of them is for. Because the name is
    addressed by content rather than by file, a second file in the same owner
    and scope holding the same bytes has its entry removed too, and its next
    read parses the document again.

    The directory itself stays, even when this leaves it empty, and temporary
    files a killed write left behind are not this call's to remove. Nothing
    here takes a key's lock, so a read running now can publish its entry while
    or after this runs.

    The directory is listed here rather than matched with ``Path.glob``, which
    answers a directory it cannot enumerate as an empty one and hides the
    failure from the caller: an entry that is there would then outlive the
    removal without a warning. A directory that is not there is a success.

    Args:
        owner_user_id: The owner whose scope directory to remove entries from.
        scope_segments: The execution scope's ``workspace_segments``, with or
            without the trailing per-task segment.
        sha256: Lowercase hex digest of the document's bytes -- the first field
            of every entry name that belongs to it.

    Raises:
        OSError: from listing the scope directory or removing a matching entry
            -- a directory that cannot be enumerated, a read-only directory,
            an entry that cannot be unlinked. A scope directory that is not
            there does not raise.
    """
    cache_dir = cache_dir_for_scope(owner_user_id, scope_segments)
    try:
        entries = list(cache_dir.iterdir())
    except FileNotFoundError:
        # Nothing was ever written under this owner and scope, or a sweep or
        # another deletion removed the directory first: the outcome asked for
        # is the one on disk.
        return
    prefix = f"{sha256}-"
    for entry in entries:
        if entry.name.startswith(prefix) and entry.name.endswith(".json"):
            entry.unlink(missing_ok=True)


def prune_expired_documents() -> None:
    """Delete entries and temporary files that outlived any valid lifetime.

    The sweep walks every owner-and-scope directory under the cache root and
    applies to it the check a write applies to its own directory: entries
    older than the longer of the two lifetimes are removed under their key's
    lock, after a second look at their age; temporary files a killed write
    left behind go once they are older than their own, fixed one-hour bound,
    which is not one of the lifetimes and takes no key's lock; and a directory
    the sweep leaves empty is removed with them. Without it an entry is only
    pruned when the same scope is written again, which is exactly the entry a
    deleted or an abandoned task leaves behind.

    Ages are judged against the lifetimes configured in the process that runs
    the sweep. Only the web application runs it, so entries a worker parsed
    are swept under the web process's settings, and when the two are
    configured differently the sweep's own value is the one that decides how
    long they stay.

    It is a sweep, not a deletion: nothing is read out of an entry and no
    caller hears about what it removes, and a run in one process may remove a
    fresh entry another process published for the same key in the meantime --
    see the module docstring for why that is accepted. A lifetime of zero
    needs no special case either: the age bound is then the other lifetime,
    and entries written before the cache was turned off are swept like any
    other.

    Raises:
        OSError: when the cache root itself cannot be listed -- a read-only
            mount, a directory that cannot be searched. The caller logs it and
            sweeps again on its next pass; what this run already removed stays
            removed. One scope directory the sweep cannot work in does not
            stop the others: it is logged and skipped.
    """
    cache_root = get_storage_root() / "cache" / _CACHE_DIR_NAME
    if not cache_root.is_dir():
        return
    now = time.time()
    longest_ttl = max(
        get_read_file_document_cache_ttl_seconds(),
        get_read_file_document_cache_partial_ttl_seconds(),
    )
    for cache_dir in cache_root.iterdir():
        try:
            _prune_expired(cache_dir, now=now, longest_ttl=longest_ttl)
            _remove_directory_if_empty(cache_dir)
        except FileNotFoundError:
            # A deletion path removed this directory between the listing and
            # here; the other directories are still swept.
            continue
        except OSError as exc:
            # A directory this process cannot work in -- permissions that
            # changed between deployments, a read-only mount -- must not end
            # the sweep: the listing order is stable, so every directory
            # behind it would go unswept for as long as the problem lasted.
            logger.warning(
                "Could not sweep document cache directory %s (%s)",
                cache_dir.name,
                type(exc).__name__,
            )


def _remove_directory_if_empty(cache_dir: Path) -> None:
    """Remove a scope directory the sweep left empty.

    ``rmdir`` refuses a directory something was written to after the sweep
    looked at it, which is expected: another task in the same scope may be
    reading right now, and the next sweep removes the directory once nothing
    is left in it.
    """
    try:
        cache_dir.rmdir()
    except OSError as exc:
        if exc.errno != errno.ENOTEMPTY:
            raise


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
) -> str:
    """Return the text of ``path``, reusing a cached extraction if it is fresh.

    :func:`cached_extraction_result` without whether the text is complete.
    """
    return cached_extraction_result(workspace, path, variant, extract)[0]


def cached_extraction_result(
    workspace: TaskWorkspace,
    path: str | Path,
    variant: str,
    extract: Extract,
) -> tuple[str, bool]:
    """Return the text of ``path`` and whether it is complete, reusing a fresh
    cached extraction.

    The file is copied to a temporary snapshot that keeps its name, and the
    snapshot is what gets hashed and parsed: a file replaced while the parser
    runs cannot get its text stored under the hash of the bytes that were
    read. A message from the parser that names the snapshot is rewritten to
    name ``path``. A snapshot that cannot be made skips the cache for this
    read instead of failing it, and a snapshot that cannot be removed does not
    replace the text this call returns or the error it raises.

    No failure of the cache changes what this returns or raises. Reading,
    decoding or validating an entry that fails in any way is a miss, so the
    snapshot is parsed and the entry replaced; a write that fails in any way is
    logged and dropped, leaving the text this call produced as the answer. Only
    ``Exception`` is caught, so an interrupt still propagates.

    A parse that finishes after the path it was asked for is gone stores
    nothing: the text is returned or the ``ValueError`` raised, but no entry
    is written. The check is only whether the path the reader asked for still
    exists before the write: a path outside the workspace that a deletion
    left in place -- an upload a knowledge base still holds, a file under an
    allowed external directory -- still exists, and its entry is written; the
    entry holds the parse snapshot's text and keeps it even if the file is
    replaced: its own TTL decides whether a later read still hits it, and on
    disk it stays like any other entry until the sweep removes it at the
    longer of the two lifetimes. A path inside a workspace the deletion
    removed is gone, and its text must not be put back on disk. The instant
    between the check and the write stays outside this.

    Args:
        workspace: The workspace the read runs for; it defines the cache
            scope. Distinct owners never share entries, and neither do
            distinct scope segments of one owner apart from the trailing
            per-task segment the module docstring describes.
        path: File to read. Its content, its lowercased suffix and ``variant``
            decide the cache key.
        variant: Output-format discriminator; change it when the text this
            caller produces changes.
        extract: Called with the snapshot's path on a cache miss, or with
            ``path`` when no snapshot could be prepared.

    Returns:
        The extracted text (complete or, for a fresh partial entry, partial),
        and whether it is complete, as ``extract`` or the stored entry says.

    Raises:
        ValueError: from ``extract``, re-raised from the cache while a stored
            failure is fresh. Other exceptions are not cached.
    """
    complete_ttl = get_read_file_document_cache_ttl_seconds()
    if complete_ttl <= 0:
        return _normalize(extract(str(path)))

    partial_ttl = get_read_file_document_cache_partial_ttl_seconds()
    source = Path(path)
    prepared = _prepared_snapshot(source)
    if prepared is None:
        return _normalize(extract(str(path)))

    temp_dir, snapshot, sha256 = prepared
    try:
        # Parsing dispatches on the suffix, so the same bytes in two formats
        # are two different inputs.
        input_format = source.suffix.lower().lstrip(".")
        cache_dir = cache_dir_for_workspace(workspace)
        cache_path = cache_dir / f"{sha256}-{variant}-{input_format}.json"

        now = time.time()
        hit = _fresh_entry(
            cache_path,
            source,
            sha256,
            now=now,
            complete_ttl=complete_ttl,
            partial_ttl=partial_ttl,
        )
        if hit is not None:
            return _answer(hit)

        with _extraction_lock(str(cache_path)):
            # Another reader may have parsed while this one waited for the lock.
            now = time.time()
            hit = _fresh_entry_locked(
                cache_path,
                source,
                sha256,
                now=now,
                complete_ttl=complete_ttl,
                partial_ttl=partial_ttl,
            )
            if hit is not None:
                return _answer(hit)

            try:
                result = extract(str(snapshot))
            except Exception as exc:
                # The parser names the file it was handed; the reader is given
                # the file it asked for. A stored failure carries neither name,
                # because the entry is shared with other files of those bytes.
                message = str(exc).replace(str(snapshot), str(source))
                # A PDF's failure is never stored: with the text layer as the
                # fallback, one still failing is a transient fault (a remote
                # timeout, a half-written copy), and serving it back for the
                # partial lifetime made a retry of the same bytes fail too.
                if isinstance(exc, ValueError) and source.suffix.lower() != ".pdf":
                    failure = _ErrorEntry(
                        error=_redact_paths(message, source),
                        created_at=time.time(),
                    )
                    _write_entry(
                        cache_dir,
                        cache_path,
                        failure,
                        source=source,
                        variant=variant,
                        sha256=sha256,
                        complete_ttl=complete_ttl,
                        partial_ttl=partial_ttl,
                    )
                if message != str(exc):
                    exc.args = (message,)
                raise

            text, complete = _normalize(result)
            if not text.strip():
                # An empty extraction is a miss, not a result worth reusing.
                return text, complete
            entry = _TextEntry(text=text, complete=complete, created_at=time.time())
            _write_entry(
                cache_dir,
                cache_path,
                entry,
                source=source,
                variant=variant,
                sha256=sha256,
                complete_ttl=complete_ttl,
                partial_ttl=partial_ttl,
            )
            return text, complete
    finally:
        _discard_snapshot(temp_dir)


def _prepared_snapshot(
    source: Path,
) -> tuple[tempfile.TemporaryDirectory, Path, str] | None:
    """Copy ``source`` to a temporary snapshot and hash the copy.

    The snapshot keeps the file's name (and so its suffix) and lives outside
    the source's directory, so hashing and parsing it cannot read another
    file's bytes. This is cache work: a snapshot that cannot be prepared for
    any reason -- no temporary directory, a copy that fails, a temporary
    filesystem that cannot be read back, a failure nothing above names -- is
    reported and then skipped, so the caller carries on without the cache.
    Only ``Exception`` is caught, so an interrupt still propagates.

    Returns:
        The temporary directory to remove once the parse is done, the snapshot
        and the sha256 of its bytes; None when no snapshot could be made.
    """
    temp_dir: tempfile.TemporaryDirectory | None = None
    try:
        temp_dir = tempfile.TemporaryDirectory()
        snapshot = Path(temp_dir.name) / source.name
        shutil.copyfile(source, snapshot)
        return temp_dir, snapshot, content_sha256(snapshot)
    except Exception as exc:
        logger.warning(
            "Reading %s without the document cache (%s)",
            source.name,
            type(exc).__name__,
        )
        if temp_dir is not None:
            _discard_snapshot(temp_dir)
        return None


def _discard_snapshot(temp_dir: tempfile.TemporaryDirectory) -> None:
    """Remove a parse snapshot without letting the removal replace the result.

    Removing the snapshot is cache work, like making it: the text this read
    produced is already in hand, or the parser's exception is already on its
    way out, and neither may be replaced by a directory that cannot be
    removed. Any failure to remove it is logged -- not only the OS errors a
    removal usually raises -- and the directory is left for the temporary
    filesystem's own cleanup. Only ``Exception`` is caught, so an interrupt
    still propagates.
    """
    try:
        temp_dir.cleanup()
    except Exception as exc:
        logger.warning(
            "Could not remove parse snapshot %s (%s)",
            Path(temp_dir.name).name,
            type(exc).__name__,
        )


def content_sha256(path: Path) -> str:
    """Return the lowercase hex sha256 of a file's bytes, in bounded chunks.

    This is the digest an entry is named by, so a caller that has to name a
    file's entries -- a deletion -- computes it the same way a read does.
    """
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


def _is_stale(
    entry: _Entry, *, now: float, complete_ttl: int, partial_ttl: int
) -> bool:
    """Return whether the entry has outlived its lifetime.

    An entry stamped after the clock is stale too: its age cannot be trusted.
    """
    age = now - entry.created_at
    return age < 0 or age >= _ttl_for(
        entry, complete_ttl=complete_ttl, partial_ttl=partial_ttl
    )


def _read_entry(cache_path: Path) -> _Entry | None:
    """Return the entry stored at ``cache_path``, or None for another version.

    Reading, decoding, parsing and validating all happen here, and any of them
    may raise: a name that is not on disk any more, bytes that are not UTF-8,
    text that is not JSON, JSON nested deeper than the decoder will follow,
    fields that are missing or of the wrong type, a timestamp that cannot be
    subtracted from the clock. The caller decides what a failed read means,
    because only the caller knows whether the file may still be another
    reader's in-flight write.
    """
    return _entry_from_payload(json.loads(cache_path.read_text(encoding="utf-8")))


def _fresh_entry(
    cache_path: Path,
    source: Path,
    sha256: str,
    *,
    now: float,
    complete_ttl: int,
    partial_ttl: int,
) -> tuple[str, bool] | _StoredFailure | None:
    """Return what a valid entry answers, leaving an unusable one alone.

    The check runs before the key's lock is taken, so nothing here changes the
    disk: an entry that looks stale, unreadable or malformed at this point can
    be one another reader is replacing under that lock, and removing or
    reporting it would judge a file that is not this read's to judge. That is
    also why any failure to read, decode, validate or answer from the entry is
    simply a miss here -- it is reported and removed by the check under the
    lock, where the file cannot be someone else's write.
    """
    try:
        entry = _read_entry(cache_path)
        if entry is None or _is_stale(
            entry, now=now, complete_ttl=complete_ttl, partial_ttl=partial_ttl
        ):
            return None
        return _hit(source, sha256, entry, now=now)
    except Exception:
        # A cache entry is never the reason a read fails.
        return None


def _fresh_entry_locked(
    cache_path: Path,
    source: Path,
    sha256: str,
    *,
    now: float,
    complete_ttl: int,
    partial_ttl: int,
) -> tuple[str, bool] | _StoredFailure | None:
    """Return what a valid entry answers, deleting it when it is not one.

    The caller holds the key's lock, so no other reader can be writing the
    file this removes. A stale entry is dropped without a word; one that raises
    while it is read, decoded, validated or turned into an answer is reported
    once and dropped, because it will never be readable again and leaving it
    would keep failing every later read in this scope directory. The report
    names the entry file and the exception's type, never the contents it holds.
    """
    try:
        entry = _read_entry(cache_path)
        if entry is None:
            return None
        if _is_stale(
            entry, now=now, complete_ttl=complete_ttl, partial_ttl=partial_ttl
        ):
            _discard(cache_path)
            return None
        return _hit(source, sha256, entry, now=now)
    except FileNotFoundError:
        # The name is gone: there is nothing to report and nothing to remove.
        return None
    except Exception as exc:
        logger.warning(
            "Ignoring unusable document cache entry %s (%s)",
            cache_path.name,
            type(exc).__name__,
        )
        _discard(cache_path)
        return None


def _entry_from_payload(data: object) -> _Entry | None:
    """Return the entry a stored payload describes, or None for another version.

    Raises:
        TypeError: when the payload is not a JSON object of this cache's
            shape, or a field holds a value that cannot be used. The caller
            treats it as a damaged entry.
        KeyError: when a field is missing.
    """
    if not isinstance(data, dict):
        raise TypeError("a cache entry must be a JSON object")
    if data.get("version") != _CACHE_VERSION:
        return None
    created_at = data["created_at"]
    error = data["error"]
    text = data["text"]
    complete = data["complete"]
    if not _is_timestamp(created_at):
        raise TypeError("created_at is not a timestamp")
    if error is not None:
        if not isinstance(error, str):
            raise TypeError("error is not a string")
        return _ErrorEntry(error=error, created_at=created_at)
    if not isinstance(text, str):
        raise TypeError("text is not a string")
    if not isinstance(complete, bool):
        raise TypeError("complete is not a bool")
    return _TextEntry(text=text, complete=complete, created_at=created_at)


def _is_timestamp(value: object) -> bool:
    """Return whether a stored timestamp can be subtracted from the clock.

    A JSON document may hold an integer of any size, and ``now - created_at``
    raises ``OverflowError`` once converting such an integer to a float
    overflows. The value is therefore compared, still as an integer, against
    the range a float holds exactly; anything outside it is a damaged entry.
    A bool is an integer too, and never a timestamp.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return 0 <= value < _MAX_TIMESTAMP


def _redact_paths(message: str, source: Path) -> str:
    """Replace this read's path and file name in a failure message.

    A failure entry is shared with another name or task of the same end user
    holding the same bytes, so it must not point at the file it was first
    raised for.
    """
    return message.replace(str(source), _FILE_PLACEHOLDER).replace(
        source.name, _FILE_PLACEHOLDER
    )


def _hit(
    source: Path, sha256: str, entry: _Entry, *, now: float
) -> tuple[str, bool] | _StoredFailure:
    """Return what a fresh entry answers: its text and completeness, or its
    stored failure.

    The failure is named for this read here rather than in the caller, so that
    every step that turns an entry into an answer -- including rewriting the
    message with this read's file name -- sits inside the same guard as reading
    the entry. Raising it is left to the caller.
    """
    logger.info(
        "Document cache hit for %s (sha256 %s, complete %s, age %ds)",
        source.name,
        sha256[:12],
        isinstance(entry, _TextEntry) and entry.complete,
        int(now - entry.created_at),
    )
    if isinstance(entry, _ErrorEntry):
        return _StoredFailure(entry.error.replace(_FILE_PLACEHOLDER, source.name))
    return entry.text, entry.complete


def _answer(hit: tuple[str, bool] | _StoredFailure) -> tuple[str, bool]:
    """Return a hit's text and completeness, or raise the failure the entry was
    stored with."""
    if isinstance(hit, _StoredFailure):
        raise ValueError(hit.message)
    return hit


def _write_entry(
    cache_dir: Path,
    cache_path: Path,
    entry: _Entry,
    *,
    source: Path,
    variant: str,
    sha256: str,
    complete_ttl: int,
    partial_ttl: int,
) -> None:
    """Store the entry unless its path is gone, it would expire, or the write fails.

    What the check asks is whether the path this read was given still exists
    before the write; the entry holds the parse snapshot's text and keeps it
    even if the file is replaced: its own TTL decides whether a later read
    still hits it, and on disk it stays like any other entry until the sweep
    removes it at the longer of the two lifetimes. A path that is no longer
    there was deleted while this read ran -- with the workspace it lived in,
    which the deletion removed before the cache directory, or on its own --
    so nothing is stored. A path outside the workspace that the deletion left
    in place -- an upload a knowledge base still holds, or a file under an
    allowed external directory -- still exists, and its entry is stored. The
    text or the parser's error this read produced is unaffected; only the
    entry is skipped, and only the instant between this check and the write
    is outside the guarantee. A probe that raises is part of the write and
    treated like one: logged and dropped, so a source whose permissions
    changed after the parse cannot replace the text this read produced. An
    entry that would expire immediately is not stored either. A write that
    fails for any reason -- a read-only directory, a full disk, a replace
    that raises, a payload that cannot be serialized, a prune that fails --
    is logged and dropped: the text this call produced is already in hand,
    so a cache that cannot be written costs the next read a parse, not this
    one.
    """
    if _ttl_for(entry, complete_ttl=complete_ttl, partial_ttl=partial_ttl) <= 0:
        return
    try:
        if not source.exists():
            return
        _store_entry(
            cache_dir,
            cache_path,
            entry,
            variant=variant,
            sha256=sha256,
            complete_ttl=complete_ttl,
            partial_ttl=partial_ttl,
        )
    except Exception as exc:
        logger.warning(
            "Could not write document cache entry %s (%s)",
            cache_path.name,
            type(exc).__name__,
        )


def _store_entry(
    cache_dir: Path,
    cache_path: Path,
    entry: _Entry,
    *,
    variant: str,
    sha256: str,
    complete_ttl: int,
    partial_ttl: int,
) -> None:
    """Write one entry through a temporary file and ``os.replace``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    _prune_expired(
        cache_dir,
        now=entry.created_at,
        longest_ttl=max(complete_ttl, partial_ttl),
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


def _prune_expired(cache_dir: Path, *, now: float, longest_ttl: int) -> None:
    """Delete entries whose file is older than any valid entry may live.

    The check is the file's modification time, not the ``created_at`` inside
    it, so a sibling entry is never opened: the directory is enumerated and
    every name in it is stat'ed, which grows with the number of entries rather
    than with the text they hold. The age bound is the longer of the two
    lifetimes, because the two are configured independently: pruning by the
    complete lifetime alone would delete an incomplete result or a failure that
    its own, longer lifetime still covers. An entry can therefore outlive its
    own lifetime on disk; the read that asks for it still rejects it at once.
    A candidate is removed only under its own key's lock, taken without
    waiting and followed by a second age check, so a write cannot remove an
    entry another reader has just published for the same key. Temporary files
    from a killed write are removed by their own, shorter age; a temporary file
    whose write has finished in the meantime is gone from its listed name, so
    it is skipped like a vanished entry.
    """
    for candidate in cache_dir.iterdir():
        if candidate.suffix != ".json":
            continue
        if not _older_than(candidate, now=now, longest_ttl=longest_ttl):
            continue
        with _try_extraction_lock(str(candidate)) as taken:
            if not taken:
                # Another reader holds this key's lock and is publishing it.
                continue
            if _older_than(candidate, now=now, longest_ttl=longest_ttl):
                _discard(candidate)
    _remove_abandoned_temp_files(cache_dir, now=now)


def _older_than(path: Path, *, now: float, longest_ttl: int) -> bool:
    """Return whether ``path`` has been on disk longer than any entry may live.

    A name that has gone between the listing and the check has nothing left to
    prune, so it is not older than anything.
    """
    age = _age_seconds(path, now=now)
    return age is not None and age >= longest_ttl


def _age_seconds(path: Path, *, now: float) -> float | None:
    """Return how many seconds ``path`` has been on disk, or None if it is gone.

    A name is listed and then looked at, and a neighbouring writer can finish
    between the two: it renames its temporary file onto the entry's final name,
    or removes an entry it published, and the listed name no longer exists.
    A gone name is reported rather than raised, so the caller skips it and the
    other names in the directory are still checked.
    """
    try:
        return now - path.stat().st_mtime
    except FileNotFoundError:
        return None


def _remove_abandoned_temp_files(cache_dir: Path, *, now: float) -> None:
    """Delete temporary files a write that was killed left behind.

    Like an entry, a temporary file whose write finished between the listing
    and this check has already been renamed to its final name; that name is
    skipped and the other candidates are still pruned by their own age.
    """
    for candidate in cache_dir.glob(".*.tmp"):
        age = _age_seconds(candidate, now=now)
        if age is not None and age > _STALE_TEMP_SECONDS:
            _discard(candidate)


def _discard(cache_path: Path) -> None:
    """Delete a cache file, giving up on anything the removal raises.

    Removing an entry is best effort and never the reason a read or a write
    fails, so a file that cannot be deleted -- a read-only directory, a name
    that is already gone -- is left where it is.
    """
    try:
        cache_path.unlink(missing_ok=True)
    except Exception as exc:
        logger.debug("Could not remove %s (%s)", cache_path.name, type(exc).__name__)


@contextmanager
def _lock_slot(key: str) -> Iterator[_LockSlot]:
    """Hold one key's slot for the duration of the block.

    A thread registers before it touches the lock and leaves only after it is
    done with it, so a slot is never removed while a holder or waiter still
    needs it. The slot disappears with its last user, which bounds the table to
    the documents being worked on right now rather than everything ever read.
    """
    with _locks_guard:
        slot = _locks.get(key)
        if slot is None:
            slot = _LockSlot(lock=threading.Lock(), users=0)
            _locks[key] = slot
        slot.users += 1
    try:
        yield slot
    finally:
        with _locks_guard:
            slot.users -= 1
            if slot.users == 0:
                del _locks[key]


@contextmanager
def _extraction_lock(key: str) -> Iterator[None]:
    """Serialize extraction of one cache key inside this process."""
    with _lock_slot(key) as slot, slot.lock:
        yield


@contextmanager
def _try_extraction_lock(key: str) -> Iterator[bool]:
    """Take one key's lock only when no thread is using it right now.

    Yields whether the lock was taken. A writer prunes siblings while holding
    its own key's lock, so waiting here would nest one key's lock under
    another and let two writers wait on each other; a busy key is skipped and
    a later write looks at it again.
    """
    with _lock_slot(key) as slot:
        taken = slot.lock.acquire(blocking=False)
        try:
            yield taken
        finally:
            if taken:
                slot.lock.release()
