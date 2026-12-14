"""
Tests for the parsed-document cache behind read_file.

The cache is keyed by file content, input format and output variant, scoped
per workspace owner and execution scope, and stores both complete and partial
results.
"""

import hashlib
import json
import logging
import os
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest

import xagent.core.tools.core.document_cache as document_cache
import xagent.core.tools.core.workspace_file_tool as workspace_file_tool
from xagent.core.tools.core.document_cache import (
    READ_FILE_CACHE_VARIANT,
    cache_dir_for_scope,
    cache_dir_for_workspace,
    cached_extraction,
    cached_extraction_result,
    prune_expired_documents,
    remove_cached_document,
    remove_cached_documents,
)
from xagent.core.tools.core.workspace_file_tool import (
    ExtractedDocument,
    WorkspaceFileOperations,
)
from xagent.core.workspace import MockWorkspace, TaskWorkspace

DAY_SECONDS = 24 * 60 * 60


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    root = tmp_path / "storage"
    monkeypatch.setenv("XAGENT_STORAGE_ROOT", str(root))
    monkeypatch.delenv("XAGENT_READ_FILE_DOCUMENT_CACHE_TTL_SECONDS", raising=False)
    monkeypatch.delenv(
        "XAGENT_READ_FILE_DOCUMENT_CACHE_PARTIAL_TTL_SECONDS", raising=False
    )
    return root


class FakeClock:
    """Stand-in for the module clock of ``cached_extraction``."""

    def __init__(self, now: float = 1_700_000_000.0):
        self.now = now

    def time(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    """Freeze the cache module's clock without touching the real time module."""
    fake = FakeClock()
    monkeypatch.setattr(document_cache, "time", fake)
    return fake


class CountingExtract:
    """Callable extractor that records paths and returns scripted results."""

    def __init__(self, result: object = "parsed text"):
        self.result = result
        self.calls: list[str] = []

    def __call__(self, path: str) -> object:
        self.calls.append(path)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def make_workspace(
    tmp_path,
    name: str = "task",
    *,
    owner_user_id: int | None = None,
    scope_segments: tuple[str, ...] = (),
) -> TaskWorkspace:
    workspace = TaskWorkspace(name, str(tmp_path / name), scope_segments=scope_segments)
    workspace.owner_user_id = owner_user_id
    return workspace


def write_document(workspace: TaskWorkspace, name: str, payload: bytes):
    path = workspace.input_dir / name
    path.write_bytes(payload)
    return path


def assert_snapshot_calls(calls: list[str], source, times: int = 1) -> None:
    """Assert ``extract`` ran ``times`` times on a snapshot of ``source``.

    The snapshot keeps the file's name and suffix, lives outside the file's
    own directory, and is gone by the time the read returns.
    """
    assert len(calls) == times
    for call in calls:
        snapshot = Path(call)
        assert snapshot.name == Path(source).name
        assert snapshot.parent != Path(source).parent
        assert not snapshot.exists()


def scope_digest(*, owner_user_id: int | None, scope_segments=(), base_dir=None) -> str:
    identity = (
        f"user:{owner_user_id}/" + "/".join(scope_segments)
        if owner_user_id is not None
        else f"dir:{base_dir}"
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]


def expected_scope_dir(
    cache_root, *, owner_user_id: int | None, scope_segments=(), base_dir=None
):
    return (
        cache_root
        / "cache"
        / "read_file_documents"
        / scope_digest(
            owner_user_id=owner_user_id,
            scope_segments=scope_segments,
            base_dir=base_dir,
        )
    )


def entry_name(
    payload: bytes,
    variant: str = READ_FILE_CACHE_VARIANT,
    suffix: str = ".pdf",
) -> str:
    sha256 = hashlib.sha256(payload).hexdigest()
    return f"{sha256}-{variant}-{suffix.lower().lstrip('.')}.json"


def expected_entry(
    workspace: TaskWorkspace, payload: bytes, variant: str, suffix: str = ".pdf"
):
    return cache_dir_for_workspace(workspace) / entry_name(payload, variant, suffix)


def entry_payload(
    *, complete=True, text="text", error=None, created_at=0.0, sha256="a" * 64
) -> dict:
    return {
        "version": 1,
        "variant": READ_FILE_CACHE_VARIANT,
        "sha256": sha256,
        "complete": complete,
        "text": text,
        "error": error,
        "created_at": created_at,
    }


def write_payload(path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def raising(exc: BaseException):
    """Return a callable that raises ``exc`` when it is called."""

    def fail(*args, **kwargs):
        raise exc

    return fail


class WaitingLock:
    """Per-key lock that reports when a thread has to wait for it.

    Stands in for ``threading.Lock`` in a slot the test prepares, so a reader
    blocked on an extraction lock can be told apart from one that has not
    arrived yet.
    """

    def __init__(self, waiting: threading.Event):
        self._waiting = waiting
        self._lock = threading.Lock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if not blocking:
            return self._lock.acquire(blocking=False)
        if self._lock.acquire(blocking=False):
            return True
        self._waiting.set()
        return self._lock.acquire(blocking=True, timeout=timeout)

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *exc_info: object) -> None:
        self.release()


@pytest.fixture
def snapshot_removal_failures(monkeypatch):
    """Make removing a parse snapshot raise after removing what it could."""
    original_cleanup = tempfile.TemporaryDirectory.cleanup
    attempts: list[str] = []

    def cleanup(temp_dir):
        original_cleanup(temp_dir)
        attempts.append(temp_dir.name)
        raise OSError("cannot remove the snapshot directory")

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", cleanup)
    return attempts


class TestCacheKeyAndScope:
    def test_same_content_under_another_name_hits(self, tmp_path, cache_root, clock):
        workspace = make_workspace(tmp_path)
        first = write_document(workspace, "first.pdf", b"identical bytes")
        second = write_document(workspace, "second.pdf", b"identical bytes")
        extract = CountingExtract("cached text")

        assert (
            cached_extraction(workspace, first, READ_FILE_CACHE_VARIANT, extract)
            == "cached text"
        )
        assert (
            cached_extraction(workspace, second, READ_FILE_CACHE_VARIANT, extract)
            == "cached text"
        )

        assert_snapshot_calls(extract.calls, first)
        entry_path = expected_entry(
            workspace, b"identical bytes", READ_FILE_CACHE_VARIANT
        )
        assert json.loads(entry_path.read_text(encoding="utf-8")) == {
            "version": 1,
            "variant": "read_file-v1",
            "sha256": hashlib.sha256(b"identical bytes").hexdigest(),
            "complete": True,
            "text": "cached text",
            "error": None,
            "created_at": clock.now,
        }

    def test_the_input_format_is_part_of_the_key(self, tmp_path, cache_root):
        workspace = make_workspace(tmp_path)
        markdown = write_document(workspace, "report.md", b"same bytes")
        table = write_document(workspace, "report.csv", b"same bytes")
        texts = {".md": "markdown text", ".csv": "csv text"}
        calls: list[str] = []

        def extract(path: str) -> str:
            calls.append(path)
            return texts[Path(path).suffix]

        assert (
            cached_extraction(workspace, markdown, READ_FILE_CACHE_VARIANT, extract)
            == "markdown text"
        )
        assert (
            cached_extraction(workspace, table, READ_FILE_CACHE_VARIANT, extract)
            == "csv text"
        )
        assert (
            cached_extraction(workspace, markdown, READ_FILE_CACHE_VARIANT, extract)
            == "markdown text"
        )

        assert len(calls) == 2
        assert sorted(
            item.name for item in cache_dir_for_workspace(workspace).glob("*.json")
        ) == sorted(
            [
                entry_name(b"same bytes", READ_FILE_CACHE_VARIANT, ".md"),
                entry_name(b"same bytes", READ_FILE_CACHE_VARIANT, ".csv"),
            ]
        )

    def test_the_suffix_case_does_not_split_the_key(self, tmp_path, cache_root):
        workspace = make_workspace(tmp_path)
        upper = write_document(workspace, "report.PDF", b"same bytes")
        lower = write_document(workspace, "handout.pdf", b"same bytes")
        extract = CountingExtract("parsed text")

        assert (
            cached_extraction(workspace, upper, READ_FILE_CACHE_VARIANT, extract)
            == "parsed text"
        )
        assert (
            cached_extraction(workspace, lower, READ_FILE_CACHE_VARIANT, extract)
            == "parsed text"
        )

        assert_snapshot_calls(extract.calls, upper)
        assert list(cache_dir_for_workspace(workspace).glob("*.json")) == [
            expected_entry(workspace, b"same bytes", READ_FILE_CACHE_VARIANT)
        ]

    def test_one_byte_change_misses(self, tmp_path, cache_root):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"version one")
        extract = CountingExtract("old text")

        cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
        path.write_bytes(b"version two")
        extract.result = "new text"
        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "new text"
        )

        assert_snapshot_calls(extract.calls, path, times=2)
        assert len(list(cache_dir_for_workspace(workspace).glob("*.json"))) == 2

    def test_variant_is_part_of_the_key(self, tmp_path, cache_root):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"same bytes")
        extract = CountingExtract("text")

        cached_extraction(workspace, path, "read_file-v1", extract)
        cached_extraction(workspace, path, "read_file-v2", extract)

        assert len(extract.calls) == 2
        assert sorted(
            item.name for item in cache_dir_for_workspace(workspace).glob("*.json")
        ) == [
            entry_name(b"same bytes", "read_file-v1"),
            entry_name(b"same bytes", "read_file-v2"),
        ]

    def test_different_owners_do_not_share(self, tmp_path, cache_root):
        first_workspace = make_workspace(tmp_path, "first", owner_user_id=101)
        second_workspace = make_workspace(tmp_path, "second", owner_user_id=202)
        first = write_document(first_workspace, "report.pdf", b"shared bytes")
        second = write_document(second_workspace, "report.pdf", b"shared bytes")
        extract = CountingExtract("text")

        cached_extraction(first_workspace, first, READ_FILE_CACHE_VARIANT, extract)
        cached_extraction(second_workspace, second, READ_FILE_CACHE_VARIANT, extract)

        assert len(extract.calls) == 2
        assert expected_scope_dir(cache_root, owner_user_id=101) != expected_scope_dir(
            cache_root, owner_user_id=202
        )

    def test_same_owner_with_other_scope_segments_does_not_share(
        self, tmp_path, cache_root
    ):
        first_workspace = make_workspace(
            tmp_path,
            "first",
            owner_user_id=303,
            scope_segments=("clients", "9", "end_users", "1"),
        )
        second_workspace = make_workspace(
            tmp_path,
            "second",
            owner_user_id=303,
            scope_segments=("clients", "9", "end_users", "2"),
        )
        first = write_document(first_workspace, "report.pdf", b"shared bytes")
        second = write_document(second_workspace, "report.pdf", b"shared bytes")
        extract = CountingExtract("text")

        cached_extraction(first_workspace, first, READ_FILE_CACHE_VARIANT, extract)
        cached_extraction(second_workspace, second, READ_FILE_CACHE_VARIANT, extract)

        assert len(extract.calls) == 2
        assert cache_dir_for_workspace(first_workspace) != cache_dir_for_workspace(
            second_workspace
        )

    def test_ownerless_workspaces_are_separated_by_base_dir(self, tmp_path, cache_root):
        first_workspace = make_workspace(tmp_path, "first")
        second_workspace = make_workspace(tmp_path, "second")
        first = write_document(first_workspace, "report.pdf", b"shared bytes")
        second = write_document(second_workspace, "report.pdf", b"shared bytes")
        extract = CountingExtract("text")

        cached_extraction(first_workspace, first, READ_FILE_CACHE_VARIANT, extract)
        cached_extraction(second_workspace, second, READ_FILE_CACHE_VARIANT, extract)

        assert len(extract.calls) == 2
        assert cache_dir_for_workspace(first_workspace) != cache_dir_for_workspace(
            second_workspace
        )

    def test_toby_tasks_of_one_end_user_share_a_scope(self, tmp_path, cache_root):
        end_user_scope = ("clients", "9", "end_users", "1")
        first_workspace = make_workspace(
            tmp_path,
            "first",
            owner_user_id=303,
            scope_segments=(*end_user_scope, "tasks", "11"),
        )
        second_workspace = make_workspace(
            tmp_path,
            "second",
            owner_user_id=303,
            scope_segments=(*end_user_scope, "tasks", "12"),
        )
        first = write_document(first_workspace, "report.pdf", b"shared bytes")
        second = write_document(second_workspace, "handout.pdf", b"shared bytes")
        extract = CountingExtract("text")

        cached_extraction(first_workspace, first, READ_FILE_CACHE_VARIANT, extract)
        assert (
            cached_extraction(
                second_workspace, second, READ_FILE_CACHE_VARIANT, extract
            )
            == "text"
        )

        assert len(extract.calls) == 1
        assert cache_dir_for_workspace(first_workspace) == expected_scope_dir(
            cache_root, owner_user_id=303, scope_segments=end_user_scope
        )
        assert cache_dir_for_workspace(first_workspace) == cache_dir_for_workspace(
            second_workspace
        )

    def test_toby_tasks_of_another_end_user_do_not_share(self, tmp_path, cache_root):
        first_workspace = make_workspace(
            tmp_path,
            "first",
            owner_user_id=303,
            scope_segments=("clients", "9", "end_users", "1", "tasks", "11"),
        )
        second_workspace = make_workspace(
            tmp_path,
            "second",
            owner_user_id=303,
            scope_segments=("clients", "9", "end_users", "2", "tasks", "12"),
        )
        first = write_document(first_workspace, "report.pdf", b"shared bytes")
        second = write_document(second_workspace, "report.pdf", b"shared bytes")
        extract = CountingExtract("text")

        cached_extraction(first_workspace, first, READ_FILE_CACHE_VARIANT, extract)
        cached_extraction(second_workspace, second, READ_FILE_CACHE_VARIANT, extract)

        assert len(extract.calls) == 2
        assert cache_dir_for_workspace(first_workspace) == expected_scope_dir(
            cache_root,
            owner_user_id=303,
            scope_segments=("clients", "9", "end_users", "1"),
        )
        assert cache_dir_for_workspace(second_workspace) == expected_scope_dir(
            cache_root,
            owner_user_id=303,
            scope_segments=("clients", "9", "end_users", "2"),
        )

    def test_a_tasks_segment_away_from_the_end_is_kept(self, tmp_path, cache_root):
        first_workspace = make_workspace(
            tmp_path,
            "first",
            owner_user_id=303,
            scope_segments=("tasks", "11", "clients", "9", "end_users", "1"),
        )
        second_workspace = make_workspace(
            tmp_path,
            "second",
            owner_user_id=303,
            scope_segments=("tasks", "12", "clients", "9", "end_users", "1"),
        )
        first = write_document(first_workspace, "report.pdf", b"shared bytes")
        second = write_document(second_workspace, "report.pdf", b"shared bytes")
        extract = CountingExtract("text")

        cached_extraction(first_workspace, first, READ_FILE_CACHE_VARIANT, extract)
        cached_extraction(second_workspace, second, READ_FILE_CACHE_VARIANT, extract)

        assert len(extract.calls) == 2
        assert cache_dir_for_workspace(first_workspace) == expected_scope_dir(
            cache_root,
            owner_user_id=303,
            scope_segments=("tasks", "11", "clients", "9", "end_users", "1"),
        )
        assert cache_dir_for_workspace(first_workspace) != cache_dir_for_workspace(
            second_workspace
        )

    def test_cache_path_contains_no_user_identifier(self, tmp_path, cache_root):
        workspace = make_workspace(
            tmp_path,
            owner_user_id=987654321,
            scope_segments=("clients", "424242", "end_users", "5555"),
        )

        scope_dir = cache_dir_for_workspace(workspace)

        assert scope_dir == expected_scope_dir(
            cache_root,
            owner_user_id=987654321,
            scope_segments=("clients", "424242", "end_users", "5555"),
        )
        assert "987654321" not in str(scope_dir)
        assert "424242" not in str(scope_dir)
        assert "end_users" not in str(scope_dir)
        assert len(scope_dir.name) == 32


class TestCacheExpiry:
    def test_complete_entry_is_fresh_within_seven_days(
        self, tmp_path, cache_root, clock
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract("text")

        cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
        clock.advance(7 * DAY_SECONDS - 1)
        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "text"
        )

        assert len(extract.calls) == 1
        entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        assert json.loads(entry.read_text(encoding="utf-8"))["created_at"] == (
            1_700_000_000.0
        )

    def test_expired_complete_entry_is_deleted_and_parsed_again(
        self, tmp_path, cache_root, clock
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract("old text")

        cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
        clock.advance(7 * DAY_SECONDS)
        extract.result = "new text"
        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "new text"
        )

        assert len(extract.calls) == 2
        entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        data = json.loads(entry.read_text(encoding="utf-8"))
        assert data["text"] == "new text"
        assert data["created_at"] == clock.now
        assert list(cache_dir_for_workspace(workspace).glob("*.json")) == [entry]

    def test_a_stale_entry_is_deleted_by_the_check_under_the_lock(
        self, tmp_path, cache_root
    ):
        workspace = make_workspace(tmp_path)
        entry = cache_dir_for_workspace(workspace) / (
            f"{'a' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        )
        write_payload(entry, entry_payload(created_at=100.0))

        assert (
            document_cache._fresh_entry_locked(
                entry,
                workspace.input_dir / "report.pdf",
                "a" * 64,
                now=100.0 + 7 * DAY_SECONDS,
                complete_ttl=7 * DAY_SECONDS,
                partial_ttl=600,
            )
            is None
        )
        assert not entry.exists()

    def test_the_check_before_the_lock_leaves_a_stale_entry_alone(
        self, tmp_path, cache_root
    ):
        workspace = make_workspace(tmp_path)
        entry = cache_dir_for_workspace(workspace) / (
            f"{'a' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        )
        write_payload(entry, entry_payload(created_at=100.0))

        assert (
            document_cache._fresh_entry(
                entry,
                workspace.input_dir / "report.pdf",
                "a" * 64,
                now=100.0 + 7 * DAY_SECONDS,
                complete_ttl=7 * DAY_SECONDS,
                partial_ttl=600,
            )
            is None
        )
        # Another reader may be replacing that file under the key's lock, so
        # the check that runs before taking it removes nothing.
        assert entry.exists()

    def test_partial_entry_uses_the_partial_ttl(self, tmp_path, cache_root, clock):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract(ExtractedDocument(text="first pages", complete=False))

        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "first pages"
        )
        clock.advance(599)
        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "first pages"
        )
        assert len(extract.calls) == 1

        clock.advance(1)
        extract.result = ExtractedDocument(text="all pages", complete=True)
        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "all pages"
        )
        assert len(extract.calls) == 2

    def test_complete_object_result_uses_the_complete_ttl(
        self, tmp_path, cache_root, clock
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract(ExtractedDocument(text="all pages", complete=True))

        cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
        clock.advance(600)
        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "all pages"
        )

        assert len(extract.calls) == 1

    def test_expired_entries_are_pruned_by_file_age_when_writing(
        self, tmp_path, cache_root, clock
    ):
        workspace = make_workspace(tmp_path)
        scope_dir = cache_dir_for_workspace(workspace)
        # The payload claims it is fresh; the file has been on disk a week.
        expired = scope_dir / f"{'b' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        write_payload(expired, entry_payload(created_at=clock.now))
        os.utime(expired, (clock.now - 7 * DAY_SECONDS,) * 2)
        # The payload claims it expired long ago; the file was just written.
        fresh = scope_dir / f"{'c' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        write_payload(fresh, entry_payload(created_at=clock.now - 30 * DAY_SECONDS))
        os.utime(fresh, (clock.now - 60,) * 2)
        stray = scope_dir / "leftover.tmp"
        stray.write_text("not a cache entry", encoding="utf-8")
        os.utime(stray, (clock.now - 30 * DAY_SECONDS,) * 2)
        future_version = scope_dir / f"{'d' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        write_payload(future_version, {**entry_payload(), "version": 99})
        os.utime(future_version, (clock.now,) * 2)
        path = write_document(workspace, "report.pdf", b"new bytes")

        cached_extraction(
            workspace,
            path,
            READ_FILE_CACHE_VARIANT,
            CountingExtract("new"),
        )

        assert not expired.exists()
        assert fresh.exists()
        assert stray.exists()
        assert future_version.exists()
        assert expected_entry(workspace, b"new bytes", READ_FILE_CACHE_VARIANT).exists()

    def test_pruning_does_not_read_sibling_entry_contents(
        self, tmp_path, cache_root, clock, monkeypatch
    ):
        workspace = make_workspace(tmp_path)
        scope_dir = cache_dir_for_workspace(workspace)
        expired = scope_dir / f"{'b' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        write_payload(expired, entry_payload(created_at=clock.now))
        os.utime(expired, (clock.now - 7 * DAY_SECONDS,) * 2)
        fresh = scope_dir / f"{'c' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        write_payload(fresh, entry_payload(created_at=clock.now))
        os.utime(fresh, (clock.now - 60,) * 2)
        reads: list[str] = []
        original_read_text = Path.read_text

        def counting_read_text(path, *args, **kwargs):
            reads.append(path.name)
            return original_read_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", counting_read_text)
        path = write_document(workspace, "report.pdf", b"new bytes")
        requested = expected_entry(workspace, b"new bytes", READ_FILE_CACHE_VARIANT)

        cached_extraction(
            workspace,
            path,
            READ_FILE_CACHE_VARIANT,
            CountingExtract("new"),
        )

        # The only entry opened is the one this read asked for (before and
        # after taking its lock); the siblings were pruned by their file age,
        # without decoding them.
        assert reads == [requested.name, requested.name]
        assert not expired.exists()
        assert fresh.exists()

    def test_pruning_keeps_entries_the_longer_lifetime_still_covers(
        self, tmp_path, cache_root, clock, monkeypatch
    ):
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_TTL_SECONDS", "60")
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_PARTIAL_TTL_SECONDS", "600")
        workspace = make_workspace(tmp_path)
        scope_dir = cache_dir_for_workspace(workspace)
        partial = scope_dir / f"{'b' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        write_payload(partial, entry_payload(complete=False, created_at=clock.now))
        failure = scope_dir / f"{'c' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        write_payload(
            failure,
            entry_payload(
                complete=False,
                text=None,
                error="Unable to parse document <file>.",
                created_at=clock.now,
            ),
        )
        for entry in (partial, failure):
            os.utime(entry, (clock.now - 300,) * 2)
        path = write_document(workspace, "report.pdf", b"new bytes")

        cached_extraction(
            workspace,
            path,
            READ_FILE_CACHE_VARIANT,
            CountingExtract("new"),
        )

        # Five minutes in a complete result has expired, but an incomplete
        # result and a failure are still valid, so the write keeps them.
        assert partial.exists()
        assert failure.exists()

        for entry in (partial, failure):
            os.utime(entry, (clock.now - 600,) * 2)
        other = write_document(workspace, "other.pdf", b"other bytes")
        cached_extraction(
            workspace, other, READ_FILE_CACHE_VARIANT, CountingExtract("other")
        )

        # Past the longer of the two lifetimes they go, like any other entry.
        assert not partial.exists()
        assert not failure.exists()
        assert expected_entry(workspace, b"new bytes", READ_FILE_CACHE_VARIANT).exists()

    def test_pruning_leaves_a_sibling_another_reader_is_publishing(
        self, tmp_path, cache_root, clock
    ):
        workspace = make_workspace(tmp_path)
        scope_dir = cache_dir_for_workspace(workspace)
        sibling = scope_dir / f"{'b' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        write_payload(sibling, entry_payload(text="old text", created_at=clock.now))
        os.utime(sibling, (clock.now - 7 * DAY_SECONDS,) * 2)
        path = write_document(workspace, "report.pdf", b"new bytes")
        with document_cache._extraction_lock(str(sibling)):
            # A reader holds this entry's key's lock while it publishes it.
            cached_extraction(
                workspace,
                path,
                READ_FILE_CACHE_VARIANT,
                CountingExtract("new"),
            )

        # The prune skipped the entry rather than removing the file under the
        # writer that was replacing it.
        assert sibling.exists()
        assert json.loads(sibling.read_text(encoding="utf-8"))["text"] == "old text"

    def test_a_sibling_refreshed_between_the_age_check_and_the_removal_survives(
        self, tmp_path, cache_root, clock, monkeypatch
    ):
        workspace = make_workspace(tmp_path)
        scope_dir = cache_dir_for_workspace(workspace)
        sibling = scope_dir / f"{'b' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        write_payload(sibling, entry_payload(text="stale text", created_at=clock.now))
        os.utime(sibling, (clock.now - 7 * DAY_SECONDS,) * 2)
        original_stat = Path.stat
        refreshed = False

        def stat_then_refresh(stat_path, *args, **kwargs):
            nonlocal refreshed
            result = original_stat(stat_path, *args, **kwargs)
            if stat_path == sibling and not refreshed:
                # Another reader takes this entry's key's lock and finishes
                # publishing it between the age check and the removal.
                refreshed = True
                with document_cache._extraction_lock(str(sibling)):
                    write_payload(
                        sibling,
                        entry_payload(text="fresh text", created_at=clock.now),
                    )
            return result

        monkeypatch.setattr(Path, "stat", stat_then_refresh)
        path = write_document(workspace, "report.pdf", b"new bytes")

        cached_extraction(
            workspace,
            path,
            READ_FILE_CACHE_VARIANT,
            CountingExtract("new"),
        )

        # The second age check, under the entry's own lock, sees the entry the
        # other reader wrote and leaves it alone.
        assert refreshed
        assert json.loads(sibling.read_text(encoding="utf-8"))["text"] == "fresh text"

    def test_a_sibling_removed_while_pruning_does_not_fail_the_write(
        self, tmp_path, cache_root, clock, monkeypatch
    ):
        workspace = make_workspace(tmp_path)
        scope_dir = cache_dir_for_workspace(workspace)
        sibling = scope_dir / f"{'b' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        write_payload(sibling, entry_payload(created_at=clock.now))
        os.utime(sibling, (clock.now - 7 * DAY_SECONDS,) * 2)
        original_stat = Path.stat

        def stat_after_removal(stat_path, *args, **kwargs):
            if stat_path == sibling:
                # Another writer pruned the same entry a moment ago.
                sibling.unlink()
            return original_stat(stat_path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", stat_after_removal)
        path = write_document(workspace, "report.pdf", b"new bytes")

        cached_extraction(
            workspace,
            path,
            READ_FILE_CACHE_VARIANT,
            CountingExtract("new"),
        )

        assert not sibling.exists()
        assert expected_entry(workspace, b"new bytes", READ_FILE_CACHE_VARIANT).exists()

    def test_an_expired_partial_entry_stays_until_it_is_read(
        self, tmp_path, cache_root, clock
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract(ExtractedDocument(text="first pages", complete=False))

        cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
        entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        os.utime(entry, (clock.now - 600,) * 2)
        other = write_document(workspace, "other.pdf", b"other bytes")
        cached_extraction(
            workspace, other, READ_FILE_CACHE_VARIANT, CountingExtract("other")
        )

        # A write does not decode the siblings, so the expired partial entry
        # outlives its short lifetime on disk...
        assert entry.exists()
        clock.advance(600)
        extract.result = ExtractedDocument(text="all pages", complete=True)
        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "all pages"
        )

        # ... and is rejected and replaced as soon as it is read.
        assert len(extract.calls) == 2
        assert json.loads(entry.read_text(encoding="utf-8"))["text"] == "all pages"

    def test_zero_ttl_parses_every_time_and_writes_nothing(
        self, tmp_path, cache_root, monkeypatch
    ):
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_TTL_SECONDS", "0")
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract("text")

        cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
        cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)

        assert len(extract.calls) == 2
        assert not (cache_root / "cache").exists()

    def test_stale_temporary_files_are_removed_when_writing(
        self, tmp_path, cache_root, clock
    ):
        workspace = make_workspace(tmp_path)
        scope_dir = cache_dir_for_workspace(workspace)
        abandoned = scope_dir / (
            f".{'a' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json.dead.tmp"
        )
        abandoned.parent.mkdir(parents=True, exist_ok=True)
        abandoned.write_text("whole document text", encoding="utf-8")
        os.utime(
            abandoned,
            (clock.now - document_cache._STALE_TEMP_SECONDS - 1,) * 2,
        )
        running = scope_dir / (
            f".{'b' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json.live.tmp"
        )
        running.write_text("half of the text", encoding="utf-8")
        os.utime(running, (clock.now - 60,) * 2)
        unrelated = scope_dir / "leftover.tmp"
        unrelated.write_text("not ours", encoding="utf-8")
        os.utime(
            unrelated,
            (clock.now - 2 * document_cache._STALE_TEMP_SECONDS,) * 2,
        )
        path = write_document(workspace, "report.pdf", b"bytes")

        cached_extraction(
            workspace,
            path,
            READ_FILE_CACHE_VARIANT,
            CountingExtract("text"),
        )

        assert not abandoned.exists()
        assert running.exists()
        assert unrelated.exists()

    def test_a_temp_file_gone_after_the_listing_is_skipped(
        self, tmp_path, cache_root, clock, monkeypatch
    ):
        scope_dir = cache_dir_for_workspace(make_workspace(tmp_path))
        scope_dir.mkdir(parents=True)
        renamed = scope_dir / (
            f".{'a' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json.written.tmp"
        )
        abandoned = scope_dir / (
            f".{'b' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json.dead.tmp"
        )
        abandoned.write_text("whole document text", encoding="utf-8")
        os.utime(
            abandoned,
            (clock.now - document_cache._STALE_TEMP_SECONDS - 1,) * 2,
        )
        original_glob = Path.glob

        def glob_listing_a_vanished_name(path, pattern):
            if path == scope_dir and pattern == ".*.tmp":
                # The write behind this name finished between the listing and
                # the age check, so the file is already at its entry's name.
                return iter([renamed, abandoned])
            return original_glob(path, pattern)

        monkeypatch.setattr(Path, "glob", glob_listing_a_vanished_name)

        document_cache._remove_abandoned_temp_files(scope_dir, now=clock.now)

        assert not abandoned.exists()

    @pytest.mark.parametrize(
        "result",
        [
            pytest.param(
                ExtractedDocument(text="first pages", complete=False), id="partial"
            ),
            pytest.param(ValueError("parser exploded"), id="failure"),
        ],
    )
    def test_zero_partial_ttl_stores_nothing(
        self, tmp_path, cache_root, monkeypatch, result
    ):
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_PARTIAL_TTL_SECONDS", "0")
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract(result)

        for _ in range(2):
            if isinstance(result, ValueError):
                with pytest.raises(ValueError, match="parser exploded"):
                    cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            else:
                assert (
                    cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
                    == "first pages"
                )

        assert len(extract.calls) == 2
        assert not (cache_root / "cache").exists()

    def test_zero_partial_ttl_still_caches_a_complete_result(
        self, tmp_path, cache_root, monkeypatch
    ):
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_PARTIAL_TTL_SECONDS", "0")
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract("text")

        for _ in range(2):
            assert (
                cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
                == "text"
            )

        assert len(extract.calls) == 1
        assert expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT).exists()


class TestCompleteness:
    """cached_extraction_result says whether its text covers the document."""

    @pytest.mark.parametrize("complete", [False, True])
    def test_a_miss_and_a_hit_report_what_the_extraction_said(
        self, tmp_path, cache_root, clock, complete
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract(ExtractedDocument(text="pages", complete=complete))

        miss = cached_extraction_result(
            workspace, path, READ_FILE_CACHE_VARIANT, extract
        )
        hit = cached_extraction_result(
            workspace, path, READ_FILE_CACHE_VARIANT, extract
        )

        assert miss == hit == ("pages", complete)
        assert len(extract.calls) == 1

    def test_a_plain_string_is_complete(self, tmp_path, cache_root, clock):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")

        assert cached_extraction_result(
            workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract("pages")
        ) == ("pages", True)

    def test_a_partial_result_stays_partial_with_the_cache_off(
        self, tmp_path, cache_root, monkeypatch
    ):
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_TTL_SECONDS", "0")
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract(ExtractedDocument(text="pages", complete=False))

        assert cached_extraction_result(
            workspace, path, READ_FILE_CACHE_VARIANT, extract
        ) == ("pages", False)

    def test_a_partial_result_stays_partial_without_a_snapshot(
        self, tmp_path, cache_root, clock, monkeypatch
    ):
        monkeypatch.setattr(
            document_cache.shutil, "copyfile", raising(OSError("no space left"))
        )
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract(ExtractedDocument(text="pages", complete=False))

        assert cached_extraction_result(
            workspace, path, READ_FILE_CACHE_VARIANT, extract
        ) == ("pages", False)
        assert extract.calls == [str(path)]


class TestCacheFailures:
    def test_a_pdf_failure_is_not_cached(self, tmp_path, cache_root):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract(ValueError("parser exploded"))

        for _ in range(2):
            with pytest.raises(ValueError, match="parser exploded"):
                cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)

        assert len(extract.calls) == 2
        assert not expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT).exists()

    def test_an_empty_extraction_is_not_cached(self, tmp_path, cache_root):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.docx", b"bytes")
        extract = CountingExtract("  \n")

        for _ in range(2):
            assert (
                cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
                == "  \n"
            )

        assert len(extract.calls) == 2
        assert not expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT).exists()

    def test_value_error_is_cached_and_reraised(self, tmp_path, cache_root):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.docx", b"bytes")
        extract = CountingExtract(ValueError("parser exploded"))

        for _ in range(2):
            with pytest.raises(ValueError, match="parser exploded"):
                cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)

        assert len(extract.calls) == 1
        entry = expected_entry(
            workspace, b"bytes", READ_FILE_CACHE_VARIANT, suffix=".docx"
        )
        data = json.loads(entry.read_text(encoding="utf-8"))
        assert (data["complete"], data["text"], data["error"]) == (
            False,
            None,
            "parser exploded",
        )

    def test_expired_failure_is_retried(self, tmp_path, cache_root, clock):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract(ValueError("parser exploded"))

        with pytest.raises(ValueError, match="parser exploded"):
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
        clock.advance(600)
        extract.result = "recovered"
        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "recovered"
        )

        assert len(extract.calls) == 2

    def test_other_exceptions_are_not_cached(self, tmp_path, cache_root):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract(RuntimeError("boom"))

        for _ in range(2):
            with pytest.raises(RuntimeError, match="boom"):
                cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)

        assert len(extract.calls) == 2
        assert not (cache_root / "cache").exists()

    def test_write_failure_still_returns_the_extraction(self, tmp_path, cache_root):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract("text")

        with patch.object(
            document_cache.os, "replace", side_effect=OSError("disk full")
        ):
            assert (
                cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
                == "text"
            )

        scope_dir = cache_dir_for_workspace(workspace)
        assert scope_dir.exists()
        assert list(scope_dir.iterdir()) == []

        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "text"
        )
        assert len(extract.calls) == 2
        assert list(scope_dir.iterdir()) == [
            expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        ]

    def test_a_read_only_cache_directory_still_returns_the_extraction(
        self, tmp_path, cache_root, clock
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract("text")
        scope_dir = cache_dir_for_workspace(workspace)
        expired = scope_dir / f"{'f' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        write_payload(expired, entry_payload(created_at=clock.now - 7 * DAY_SECONDS))
        os.utime(expired, (clock.now - 7 * DAY_SECONDS,) * 2)
        scope_dir.chmod(0o500)
        try:
            assert (
                cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
                == "text"
            )
        finally:
            scope_dir.chmod(0o700)

        assert len(extract.calls) == 1
        assert expired.exists()

    def test_a_cached_failure_names_the_file_that_is_being_read(
        self, tmp_path, cache_root
    ):
        end_user = ("clients", "9", "end_users", "1")
        first_workspace = make_workspace(
            tmp_path,
            "first",
            owner_user_id=303,
            scope_segments=(*end_user, "tasks", "11"),
        )
        second_workspace = make_workspace(
            tmp_path,
            "second",
            owner_user_id=303,
            scope_segments=(*end_user, "tasks", "12"),
        )
        first = write_document(first_workspace, "task-eleven.docx", b"same bytes")
        second = write_document(second_workspace, "task-twelve.docx", b"same bytes")
        message = f"Unable to parse document {first} with any available parser."
        extract = CountingExtract(ValueError(message))

        with pytest.raises(ValueError) as raised:
            cached_extraction(
                first_workspace,
                first,
                READ_FILE_CACHE_VARIANT,
                extract,
            )
        assert str(raised.value) == message

        with pytest.raises(ValueError) as cached:
            cached_extraction(
                second_workspace,
                second,
                READ_FILE_CACHE_VARIANT,
                extract,
            )

        assert str(cached.value) == (
            "Unable to parse document task-twelve.docx with any available parser."
        )
        assert str(first) not in str(cached.value)
        assert first.name not in str(cached.value)
        assert len(extract.calls) == 1
        entry = expected_entry(
            first_workspace, b"same bytes", READ_FILE_CACHE_VARIANT, suffix=".docx"
        )
        stored = json.loads(entry.read_text(encoding="utf-8"))["error"]
        assert stored == "Unable to parse document <file> with any available parser."


class TestDamagedEntries:
    """A cache file that cannot be read back is a miss, not a failed read."""

    @pytest.mark.parametrize(
        "raw_entry",
        [
            pytest.param(
                '{"version": 1, "created_at": 1.0, "text"', id="truncated-json"
            ),
            pytest.param("not a cache entry", id="not-json"),
            pytest.param("[" * 100000 + "]" * 100000, id="nested-too-deep"),
            pytest.param(b'{"version": 1, "text": "\xff\xfe"}', id="not-utf8"),
            pytest.param("null", id="null"),
            pytest.param("[]", id="list"),
            pytest.param(
                json.dumps(
                    {
                        "version": 1,
                        "variant": READ_FILE_CACHE_VARIANT,
                        "sha256": "a" * 64,
                        "complete": True,
                        "text": "stale text",
                        "error": None,
                    }
                ),
                id="missing-created-at",
            ),
            pytest.param(
                json.dumps(
                    entry_payload(
                        complete="false",
                        text="stale text",
                        created_at=time.time() - 60,
                    )
                ),
                id="complete-is-a-string",
            ),
            pytest.param(
                json.dumps(entry_payload(text=5, created_at=time.time() - 60)),
                id="text-is-a-number",
            ),
            pytest.param(
                json.dumps(
                    entry_payload(error=5, text=None, created_at=time.time() - 60)
                ),
                id="error-is-a-number",
            ),
            pytest.param(
                json.dumps(entry_payload(created_at=str(time.time()))),
                id="created-at-is-a-string",
            ),
            pytest.param(
                json.dumps(entry_payload(created_at=True)),
                id="created-at-is-a-bool",
            ),
            pytest.param(
                json.dumps(
                    entry_payload(
                        text="stale text",
                        created_at=time.time() + 365 * DAY_SECONDS,
                    )
                ),
                id="created-in-the-future",
            ),
            pytest.param(
                json.dumps(entry_payload(created_at=10**400)),
                id="timestamp-too-large",
            ),
        ],
    )
    def test_a_damaged_entry_is_reparsed_and_replaced(
        self, tmp_path, cache_root, monkeypatch, raw_entry
    ):
        ops = make_read_ops(tmp_path)
        payload = b"%PDF-1.4 bytes"
        source = ops.workspace.input_dir / "first.pdf"
        source.write_bytes(payload)
        entry = expected_entry(ops.workspace, payload, READ_FILE_CACHE_VARIANT)
        entry.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = raw_entry if isinstance(raw_entry, bytes) else raw_entry.encode()
        entry.write_bytes(raw_bytes)
        calls: list[str] = []

        def fake_extract(path: str) -> str:
            calls.append(path)
            return "reparsed text"

        patch_extract(monkeypatch, fake_extract)

        assert ops.read_file("first.pdf") == "reparsed text"
        assert_snapshot_calls(calls, source)
        rewritten = json.loads(entry.read_text(encoding="utf-8"))
        assert rewritten["text"] == "reparsed text"
        assert rewritten["created_at"] > time.time() - 60

    def test_a_damaged_entry_is_reported_once_by_name_and_type(
        self, tmp_path, cache_root, monkeypatch, caplog
    ):
        ops = make_read_ops(tmp_path)
        (ops.workspace.input_dir / "first.pdf").write_bytes(b"%PDF-1.4 bytes")
        entry = expected_entry(
            ops.workspace, b"%PDF-1.4 bytes", READ_FILE_CACHE_VARIANT
        )
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text('{"version": 1, "text": "unreadable', encoding="utf-8")
        patch_extract(monkeypatch, lambda path: "parsed text")

        with caplog.at_level(logging.WARNING):
            assert ops.read_file("first.pdf") == "parsed text"

        # The check that ran before the lock said nothing; the one under it
        # reports the entry's name and the error's type, and nothing it held.
        reported = [
            record.getMessage()
            for record in caplog.records
            if record.name == document_cache.__name__
        ]
        assert reported == [
            f"Ignoring unusable document cache entry {entry.name} (JSONDecodeError)"
        ]

    @pytest.mark.parametrize(
        ("raw_entry", "error_type"),
        [
            pytest.param(
                '{"version": 1, "text": "trunc', "JSONDecodeError", id="truncated-json"
            ),
            pytest.param(
                b'{"version": 1, "text": "\xff\xfe"}',
                "UnicodeDecodeError",
                id="not-utf8",
            ),
            pytest.param(
                "[" * 100000 + "]" * 100000, "RecursionError", id="nested-too-deep"
            ),
        ],
    )
    def test_the_damaged_entry_is_left_before_the_lock_and_removed_under_it(
        self, tmp_path, cache_root, caplog, raw_entry, error_type
    ):
        payload = b"%PDF-1.4 bytes"
        workspace = make_workspace(tmp_path)
        source = write_document(workspace, "first.pdf", payload)
        entry = expected_entry(workspace, payload, READ_FILE_CACHE_VARIANT)
        entry.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = raw_entry if isinstance(raw_entry, bytes) else raw_entry.encode()
        entry.write_bytes(raw_bytes)
        sha256 = hashlib.sha256(payload).hexdigest()
        now = time.time()

        with caplog.at_level(logging.WARNING):
            assert (
                document_cache._fresh_entry(
                    entry,
                    source,
                    sha256,
                    now=now,
                    complete_ttl=7 * DAY_SECONDS,
                    partial_ttl=600,
                )
                is None
            )

        # Another reader may be replacing that file under the key's lock, so
        # the check that runs before taking it says nothing and removes nothing.
        assert entry.read_bytes() == raw_bytes
        assert [
            rec for rec in caplog.records if rec.name == document_cache.__name__
        ] == []

        caplog.clear()

        with caplog.at_level(logging.WARNING):
            assert (
                document_cache._fresh_entry_locked(
                    entry,
                    source,
                    sha256,
                    now=now,
                    complete_ttl=7 * DAY_SECONDS,
                    partial_ttl=600,
                )
                is None
            )

        assert not entry.exists()
        assert [
            rec.getMessage()
            for rec in caplog.records
            if rec.name == document_cache.__name__
        ] == [f"Ignoring unusable document cache entry {entry.name} ({error_type})"]

    @pytest.mark.parametrize(
        "raw_entry",
        [
            pytest.param('{"version": 1, "text": "trunc', id="truncated-json"),
            pytest.param(b'{"version": 1, "text": "\xff\xfe"}', id="not-utf8"),
            pytest.param(
                json.dumps(entry_payload(created_at=10**400)),
                id="timestamp-too-large",
            ),
        ],
    )
    def test_a_damaged_sibling_entry_does_not_affect_another_document(
        self, tmp_path, cache_root, monkeypatch, raw_entry
    ):
        ops = make_read_ops(tmp_path)
        payload = b"%PDF-1.4 bytes"
        (ops.workspace.input_dir / "first.pdf").write_bytes(payload)
        scope_dir = cache_dir_for_workspace(ops.workspace)
        broken = scope_dir / f"{'e' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json"
        broken.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = raw_entry if isinstance(raw_entry, bytes) else raw_entry.encode()
        broken.write_bytes(raw_bytes)
        patch_extract(monkeypatch, lambda path: "parsed text")

        assert ops.read_file("first.pdf") == "parsed text"

        # It is not decoded by the write, so it is left for the read that asks
        # for it; it neither fails that write nor gets in its way.
        assert broken.read_bytes() == raw_bytes
        assert expected_entry(ops.workspace, payload, READ_FILE_CACHE_VARIANT).exists()

    def test_an_unreadable_entry_is_a_miss(self, tmp_path, cache_root, monkeypatch):
        ops = make_read_ops(tmp_path)
        payload = b"%PDF-1.4 bytes"
        (ops.workspace.input_dir / "first.pdf").write_bytes(payload)
        entry = expected_entry(ops.workspace, payload, READ_FILE_CACHE_VARIANT)
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text(
            json.dumps(entry_payload(text="stale text", created_at=time.time())),
            encoding="utf-8",
        )
        entry.chmod(0o000)
        patch_extract(monkeypatch, lambda path: "reparsed text")
        try:
            assert ops.read_file("first.pdf") == "reparsed text"
        finally:
            if entry.exists():
                entry.chmod(0o600)

        assert json.loads(entry.read_text(encoding="utf-8"))["text"] == "reparsed text"

    def test_an_entry_of_another_cache_version_is_a_miss(
        self, tmp_path, cache_root, monkeypatch
    ):
        ops = make_read_ops(tmp_path)
        payload = b"%PDF-1.4 bytes"
        source = ops.workspace.input_dir / "first.pdf"
        source.write_bytes(payload)
        entry = expected_entry(ops.workspace, payload, READ_FILE_CACHE_VARIANT)
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text(
            json.dumps({**entry_payload(text="future text"), "version": 99}),
            encoding="utf-8",
        )
        calls: list[str] = []

        def fake_extract(path: str) -> str:
            calls.append(path)
            return "parsed text"

        patch_extract(monkeypatch, fake_extract)

        assert ops.read_file("first.pdf") == "parsed text"
        assert_snapshot_calls(calls, source)
        rewritten = json.loads(entry.read_text(encoding="utf-8"))
        assert rewritten["version"] == 1
        assert rewritten["text"] == "parsed text"

    @pytest.mark.parametrize(
        ("value", "usable"),
        [
            pytest.param(0, True, id="zero"),
            pytest.param(0.0, True, id="zero-float"),
            pytest.param(2**53 - 1, True, id="largest-exact-int"),
            pytest.param(1_700_000_000.5, True, id="fractional"),
            pytest.param(2**53, False, id="past-exact-int"),
            pytest.param(10**400, False, id="huge-integer"),
            pytest.param(float("inf"), False, id="infinity"),
            pytest.param(float("nan"), False, id="not-a-number"),
            pytest.param(-1, False, id="negative"),
            pytest.param(True, False, id="bool"),
            pytest.param("1700000000", False, id="string"),
            pytest.param(None, False, id="none"),
        ],
    )
    def test_only_timestamps_that_can_be_subtracted_are_usable(self, value, usable):
        assert document_cache._is_timestamp(value) is usable


class TestUnforeseenFailures:
    """A failure the cache did not name is a miss going in, and dropped coming out."""

    def test_a_read_that_raises_another_error_is_a_miss(
        self, tmp_path, cache_root, monkeypatch
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        write_payload(entry, entry_payload(text="stale text", created_at=time.time()))
        monkeypatch.setattr(
            document_cache, "_entry_from_payload", raising(RuntimeError("decoder bug"))
        )
        extract = CountingExtract("parsed text")

        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "parsed text"
        )

        assert_snapshot_calls(extract.calls, path)
        assert json.loads(entry.read_text(encoding="utf-8"))["text"] == "parsed text"

    def test_a_write_that_raises_another_error_is_dropped(
        self, tmp_path, cache_root, monkeypatch
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        monkeypatch.setattr(
            document_cache.json, "dump", raising(TypeError("no encoder"))
        )
        extract = CountingExtract("text")

        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "text"
        )

        # Nothing was stored and the temporary file the write opened is gone.
        assert list(cache_dir_for_workspace(workspace).iterdir()) == []
        assert len(extract.calls) == 1

    def test_a_prune_that_raises_does_not_lose_the_read(
        self, tmp_path, cache_root, monkeypatch
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        monkeypatch.setattr(
            document_cache, "_prune_expired", raising(RuntimeError("scan bug"))
        )
        extract = CountingExtract("text")

        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "text"
        )

        assert list(cache_dir_for_workspace(workspace).iterdir()) == []
        assert len(extract.calls) == 1

    def test_an_interrupt_is_not_a_miss(self, tmp_path, cache_root, monkeypatch):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        write_payload(entry, entry_payload(text="stale text", created_at=time.time()))
        monkeypatch.setattr(
            document_cache, "_entry_from_payload", raising(KeyboardInterrupt())
        )
        extract = CountingExtract("parsed text")

        with pytest.raises(KeyboardInterrupt):
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)

        assert extract.calls == []
        assert entry.exists()


class TestSnapshot:
    """The bytes that get hashed are the bytes that get parsed."""

    def test_the_parse_reads_the_bytes_that_were_hashed(self, tmp_path, cache_root):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"version one")
        parsed: list[tuple[str, bytes]] = []

        def extract(extract_path: str) -> str:
            snapshot = Path(extract_path)
            # A -> B -> A while the parse runs: the file is replaced and then
            # swapped back, so checking the path after the parse would see the
            # bytes it started with and store whatever the parser really read.
            path.write_bytes(b"version two")
            parsed.append((snapshot.name, snapshot.read_bytes()))
            path.write_bytes(b"version one")
            return f"text of {parsed[-1][1].decode()}"

        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "text of version one"
        )

        assert parsed == [("report.pdf", b"version one")]
        entry = expected_entry(workspace, b"version one", READ_FILE_CACHE_VARIANT)
        assert json.loads(entry.read_text(encoding="utf-8"))["text"] == (
            "text of version one"
        )
        assert not expected_entry(
            workspace, b"version two", READ_FILE_CACHE_VARIANT
        ).exists()

    def test_a_snapshot_outlives_the_file_it_was_copied_from(
        self, tmp_path, cache_root
    ):
        """The parse reads the snapshot, so a source that vanishes cannot skew it.

        What the source does while the parse runs also decides whether its text
        is stored: a file that is gone by the time the parse ends was deleted,
        so nothing is written for it (``TestWriteBackAfterDeletion``). The text
        still comes back, because it came from the snapshot.
        """
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"version one")
        snapshots: list[Path] = []

        def extract(extract_path: str) -> str:
            snapshots.append(Path(extract_path))
            path.unlink()
            return "text of version one"

        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "text of version one"
        )

        assert [snapshot.name for snapshot in snapshots] == ["report.pdf"]
        assert not snapshots[0].exists()
        entry = expected_entry(workspace, b"version one", READ_FILE_CACHE_VARIANT)
        assert not entry.exists()
        # The same bytes reappearing under the same name are parsed again.
        path.write_bytes(b"version one")
        second = CountingExtract("parsed again")
        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, second)
            == "parsed again"
        )
        assert len(second.calls) == 1
        assert json.loads(entry.read_text(encoding="utf-8"))["text"] == "parsed again"

    def test_a_failure_names_the_file_that_was_read_not_the_snapshot(
        self, tmp_path, cache_root
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.docx", b"version one")
        asked: list[str] = []

        def extract(extract_path: str) -> str:
            asked.append(extract_path)
            raise ValueError(f"Unable to parse document {extract_path}.")

        with pytest.raises(ValueError) as raised:
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)

        assert str(raised.value) == f"Unable to parse document {path}."
        assert str(asked[0]) not in str(raised.value)
        entry = expected_entry(
            workspace, b"version one", READ_FILE_CACHE_VARIANT, suffix=".docx"
        )
        assert json.loads(entry.read_text(encoding="utf-8"))["error"] == (
            "Unable to parse document <file>."
        )

        with pytest.raises(ValueError) as cached:
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
        assert str(cached.value) == "Unable to parse document report.docx."
        assert len(asked) == 1

    def test_another_error_that_names_the_snapshot_names_the_file_instead(
        self, tmp_path, cache_root
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"version one")
        asked: list[str] = []

        def extract(extract_path: str) -> str:
            asked.append(extract_path)
            raise RuntimeError(f"Document parsing failed: {extract_path} is unreadable")

        with pytest.raises(RuntimeError) as raised:
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)

        assert str(raised.value) == f"Document parsing failed: {path} is unreadable"
        assert str(asked[0]) not in str(raised.value)
        assert not cache_dir_for_workspace(workspace).exists()


class TestSnapshotRemoval:
    """Removing a parse snapshot never replaces the read's result."""

    def test_a_cache_hit_is_returned_when_the_snapshot_cannot_be_removed(
        self, tmp_path, cache_root, clock, snapshot_removal_failures
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        write_payload(entry, entry_payload(text="cached text", created_at=clock.now))
        extract = CountingExtract("parsed text")

        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "cached text"
        )

        assert extract.calls == []
        assert len(snapshot_removal_failures) == 1

    def test_a_parsed_document_is_returned_when_the_snapshot_cannot_be_removed(
        self, tmp_path, cache_root, snapshot_removal_failures, caplog
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract("parsed text")

        with caplog.at_level(logging.WARNING):
            assert (
                cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
                == "parsed text"
            )

        assert len(snapshot_removal_failures) == 1
        assert "Could not remove parse snapshot" in caplog.text
        entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        assert json.loads(entry.read_text(encoding="utf-8"))["text"] == "parsed text"

    def test_the_fallback_parses_the_file_when_the_snapshot_cannot_be_removed(
        self, tmp_path, cache_root, snapshot_removal_failures, monkeypatch
    ):
        monkeypatch.setattr(
            document_cache.shutil, "copyfile", raising(OSError("no space left"))
        )
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        extract = CountingExtract("parsed text")

        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "parsed text"
        )

        # The snapshot that could not be copied is removed as best it can be,
        # and the file itself is what gets parsed.
        assert extract.calls == [str(path)]
        assert len(snapshot_removal_failures) == 1
        assert not cache_dir_for_workspace(workspace).exists()

    def test_a_parser_failure_is_raised_when_the_snapshot_cannot_be_removed(
        self, tmp_path, cache_root, snapshot_removal_failures
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        failure = ValueError("parser exploded")

        with pytest.raises(ValueError) as raised:
            cached_extraction(
                workspace, path, READ_FILE_CACHE_VARIANT, raising(failure)
            )

        assert raised.value is failure
        assert len(snapshot_removal_failures) == 1


class TestUnavailableSnapshot:
    """A readable document is read even when no snapshot can be prepared."""

    @pytest.mark.parametrize(
        ("module", "attribute"),
        [
            pytest.param("tempfile", "TemporaryDirectory", id="temporary-directory"),
            pytest.param("shutil", "copyfile", id="copy"),
            pytest.param(None, "content_sha256", id="hash"),
        ],
    )
    def test_the_read_parses_the_original_path_when_no_snapshot_can_be_made(
        self, tmp_path, cache_root, clock, monkeypatch, module, attribute
    ):
        owner = document_cache if module is None else getattr(document_cache, module)
        monkeypatch.setattr(
            owner, attribute, raising(OSError("no space left on device"))
        )
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        # A valid entry is already there: skipping the cache means neither
        # reading it nor writing to it.
        entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        write_payload(entry, entry_payload(text="cached text", created_at=clock.now))
        calls: list[str] = []

        def extract(extract_path: str) -> str:
            calls.append(extract_path)
            return "parsed text"

        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "parsed text"
        )

        assert calls == [str(path)]
        assert json.loads(entry.read_text(encoding="utf-8"))["text"] == "cached text"
        assert list(cache_dir_for_workspace(workspace).glob("*.json")) == [entry]

    def test_a_parser_failure_is_raised_unchanged_when_no_snapshot_could_be_made(
        self, tmp_path, cache_root, monkeypatch
    ):
        monkeypatch.setattr(
            document_cache.shutil, "copyfile", raising(OSError("no space left"))
        )
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        calls: list[str] = []
        failure = ValueError("parser exploded")

        def extract(extract_path: str) -> str:
            calls.append(extract_path)
            raise failure

        with pytest.raises(ValueError) as raised:
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)

        # The parser's own failure is the read's failure: it is not swallowed
        # by the fallback and not stored.
        assert raised.value is failure
        assert calls == [str(path)]
        assert not cache_dir_for_workspace(workspace).exists()


class TestCacheConcurrency:
    def test_two_threads_extract_once(self, tmp_path, cache_root):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        entered = threading.Event()
        waiting = threading.Event()
        release = threading.Event()
        calls: list[str] = []
        results: dict[str, object] = {}

        def extract(extract_path: str) -> str:
            calls.append(extract_path)
            entered.set()
            assert release.wait(timeout=5)
            return "parsed once"

        def worker(name: str) -> None:
            try:
                results[name] = cached_extraction(
                    workspace,
                    path,
                    READ_FILE_CACHE_VARIANT,
                    extract,
                )
            except BaseException as exc:  # surfaced by the assertions below
                results[name] = exc

        # The key's lock reports the moment a thread has to wait for it, so
        # the first reader is released only once the second one is there.
        with document_cache._locks_guard:
            document_cache._locks[str(entry)] = document_cache._LockSlot(
                lock=WaitingLock(waiting), users=0
            )
        first = threading.Thread(target=worker, args=("first",))
        first.start()
        assert entered.wait(timeout=5)

        second = threading.Thread(target=worker, args=("second",))
        second.start()
        assert waiting.wait(timeout=5)
        assert len(calls) == 1

        release.set()
        first.join(timeout=5)
        second.join(timeout=5)

        assert not first.is_alive()
        assert not second.is_alive()
        assert results == {"first": "parsed once", "second": "parsed once"}
        assert_snapshot_calls(calls, path)
        assert document_cache._locks == {}

    def test_a_stale_entry_is_not_removed_while_another_reader_refreshes_it(
        self, tmp_path, cache_root, clock, monkeypatch
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")
        entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        write_payload(
            entry,
            entry_payload(text="stale text", created_at=clock.now - 7 * DAY_SECONDS),
        )
        read_text = Path.read_text
        replaced = False

        def read_then_replace(read_path, *args, **kwargs):
            nonlocal replaced
            text = read_text(read_path, *args, **kwargs)
            if read_path == entry and not replaced:
                # Another reader takes the key's lock and finishes the same
                # document between this reader's check and its next step.
                replaced = True
                write_payload(
                    entry, entry_payload(text="fresh text", created_at=clock.now)
                )
            return text

        monkeypatch.setattr(Path, "read_text", read_then_replace)
        extract = CountingExtract("parsed text")

        assert (
            cached_extraction(workspace, path, READ_FILE_CACHE_VARIANT, extract)
            == "fresh text"
        )

        # The refreshed entry survived the check that ran before the lock and
        # the re-read under the lock found it.
        assert extract.calls == []
        assert json.loads(read_text(entry, encoding="utf-8"))["text"] == "fresh text"

    def test_lock_table_is_empty_after_use(self, tmp_path, cache_root):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"bytes")

        cached_extraction(
            workspace,
            path,
            READ_FILE_CACHE_VARIANT,
            CountingExtract("text"),
        )

        assert document_cache._locks == {}


def held_read(workspace, path, make_extract):
    """Start one read and hold it inside its extractor until released.

    ``make_extract`` is given the two events and returns the extractor: it
    signals the first when the parse is running and waits on the second before
    it finishes, so the test can delete what the read needs while the parse is
    still in flight. Returns the read's outcome (``{"text": ...}`` or
    ``{"error": ...}``), the release event and the thread, which the test
    releases and joins before looking at the outcome.
    """
    entered = threading.Event()
    release = threading.Event()
    outcome: dict[str, object] = {}

    def read() -> None:
        try:
            outcome["text"] = cached_extraction(
                workspace,
                path,
                READ_FILE_CACHE_VARIANT,
                make_extract(entered, release),
            )
        except BaseException as exc:  # surfaced by the assertions below
            outcome["error"] = exc

    thread = threading.Thread(target=read)
    thread.start()
    assert entered.wait(timeout=5)
    return outcome, release, thread


class TestWriteBackAfterDeletion:
    """A parse that outlives its file's workspace stores nothing.

    A deletion cannot stop a parse another thread is already running, so the
    read that owns it can finish after the workspace and the cache directory
    are gone. Its text is still what it returns, and a ``ValueError`` is still
    what it raises; only the entry is dropped, because every deletion path
    removes the workspace before the cache directory and a source file that is
    no longer there means the text belongs to content already deleted.
    """

    def _workspace_with_a_sibling_entry(self, tmp_path):
        workspace = make_workspace(
            tmp_path, owner_user_id=7, scope_segments=("team-9", "tasks", "12")
        )
        sibling = write_document(workspace, "sibling.pdf", b"sibling bytes")
        cached_extraction(
            workspace, sibling, READ_FILE_CACHE_VARIANT, CountingExtract("sibling")
        )
        path = write_document(workspace, "report.pdf", b"report bytes")
        return workspace, path

    def test_a_parse_finishing_after_deletion_returns_its_text_and_stores_nothing(
        self, tmp_path, cache_root
    ):
        workspace, path = self._workspace_with_a_sibling_entry(tmp_path)

        def make_extract(entered, release):
            def extract(_snapshot: str) -> str:
                entered.set()
                assert release.wait(timeout=5)
                return "text of the deleted task's document"

            return extract

        outcome, release, thread = held_read(workspace, path, make_extract)

        # The deletion order: the workspace goes, then the cache directory the
        # reads of this owner and scope share.
        shutil.rmtree(workspace.workspace_dir)
        remove_cached_documents(7, ("team-9", "tasks", "12"))
        assert not cache_dir_for_workspace(workspace).exists()
        release.set()
        thread.join(timeout=5)

        assert not thread.is_alive()
        assert outcome == {"text": "text of the deleted task's document"}
        # The finished parse did not recreate the directory.
        assert not cache_dir_for_workspace(workspace).exists()

    def test_a_failing_parse_finishing_after_deletion_raises_and_stores_nothing(
        self, tmp_path, cache_root
    ):
        workspace, path = self._workspace_with_a_sibling_entry(tmp_path)

        def make_extract(entered, release):
            def extract(_snapshot: str) -> str:
                entered.set()
                assert release.wait(timeout=5)
                raise ValueError("this document could not be parsed")

            return extract

        outcome, release, thread = held_read(workspace, path, make_extract)

        shutil.rmtree(workspace.workspace_dir)
        remove_cached_documents(7, ("team-9", "tasks", "12"))
        release.set()
        thread.join(timeout=5)

        assert not thread.is_alive()
        assert isinstance(outcome.get("error"), ValueError)
        assert str(outcome["error"]) == "this document could not be parsed"
        # The stored failure the ValueError would have produced is not written.
        assert not cache_dir_for_workspace(workspace).exists()

    def test_a_parse_finishing_with_its_file_still_there_stores_its_text(
        self, tmp_path, cache_root
    ):
        workspace, path = self._workspace_with_a_sibling_entry(tmp_path)

        def make_extract(entered, release):
            def extract(_snapshot: str) -> str:
                entered.set()
                assert release.wait(timeout=5)
                return "kept text"

            return extract

        outcome, release, thread = held_read(workspace, path, make_extract)

        release.set()
        thread.join(timeout=5)

        assert not thread.is_alive()
        assert outcome == {"text": "kept text"}
        entry = expected_entry(workspace, b"report bytes", READ_FILE_CACHE_VARIANT)
        assert json.loads(entry.read_text(encoding="utf-8"))["text"] == "kept text"


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root ignores mode bits",
)
class TestUnreadableSourceAfterParse:
    """A source the write cannot probe skips the write, not the read.

    ``Path.exists`` answers ``False`` for a file that is gone, but re-raises
    ``PermissionError`` when a parent directory cannot be traversed: Python
    3.12 ignores only ENOENT, ENOTDIR, EBADF and ELOOP. A permission change
    or a volume going away between the parse and the write used to reach the
    caller of a read that had already produced its text, and could replace
    the parser's own ``ValueError``. Probing the source is cache work, like
    the write it guards, so it is logged and dropped the same way.
    """

    def _mode_of(self, directory: Path) -> int:
        return stat.S_IMODE(directory.stat().st_mode)

    def test_a_source_that_cannot_be_probed_returns_its_text_and_stores_nothing(
        self, tmp_path, cache_root, caplog
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.pdf", b"report bytes")
        source_dir = path.parent
        mode = self._mode_of(source_dir)

        def make_extract(entered, release):
            def extract(_snapshot: str) -> str:
                entered.set()
                assert release.wait(timeout=5)
                source_dir.chmod(0o000)
                return "text parsed before the directory went away"

            return extract

        try:
            with caplog.at_level(logging.WARNING, logger=document_cache.__name__):
                outcome, release, thread = held_read(workspace, path, make_extract)
                release.set()
                thread.join(timeout=5)
        finally:
            source_dir.chmod(mode)

        assert not thread.is_alive()
        assert outcome == {"text": "text parsed before the directory went away"}
        # The probe failed before the directory was created: no entry, not
        # even an empty cache directory.
        assert not cache_dir_for_workspace(workspace).exists()
        warnings = [
            record
            for record in caplog.records
            if "Could not write document cache entry" in record.getMessage()
        ]
        assert len(warnings) == 1
        assert "PermissionError" in warnings[0].getMessage()

    def test_a_source_that_cannot_be_probed_raises_the_parser_error_unchanged(
        self, tmp_path, cache_root, caplog
    ):
        workspace = make_workspace(tmp_path)
        path = write_document(workspace, "report.docx", b"report bytes")
        source_dir = path.parent
        mode = self._mode_of(source_dir)

        def make_extract(entered, release):
            def extract(_snapshot: str) -> str:
                entered.set()
                assert release.wait(timeout=5)
                source_dir.chmod(0o000)
                raise ValueError("this document could not be parsed")

            return extract

        try:
            with caplog.at_level(logging.WARNING, logger=document_cache.__name__):
                outcome, release, thread = held_read(workspace, path, make_extract)
                release.set()
                thread.join(timeout=5)
        finally:
            source_dir.chmod(mode)

        assert not thread.is_alive()
        assert isinstance(outcome.get("error"), ValueError)
        assert str(outcome["error"]) == "this document could not be parsed"
        # The stored failure the ValueError would have produced is not written.
        assert not cache_dir_for_workspace(workspace).exists()
        warnings = [
            record
            for record in caplog.records
            if "Could not write document cache entry" in record.getMessage()
        ]
        assert len(warnings) == 1
        assert "PermissionError" in warnings[0].getMessage()


def make_read_ops(tmp_path) -> WorkspaceFileOperations:
    workspace = TaskWorkspace("task", str(tmp_path))
    workspace.owner_user_id = 77
    return WorkspaceFileOperations(workspace)


def patch_extract(monkeypatch, fake_extract) -> None:
    monkeypatch.setattr(workspace_file_tool, "extract_document", fake_extract)


@dataclass(frozen=True)
class CacheFault:
    """One cache failure a read has to survive, and how to put it in place.

    ``arrange`` is called with the test's ``monkeypatch`` and the path of the
    entry the read will ask for, so a fault can be an unusable entry already
    on disk or one step of the cache made to raise. ``replaces_entry`` marks
    the faults that leave an entry behind for the read to replace.
    """

    arrange: Callable[[pytest.MonkeyPatch, Path], None]
    replaces_entry: bool = False


def an_unusable_entry(raw: str | bytes) -> CacheFault:
    """A bad entry already stored at the key the next read looks for."""

    def arrange(monkeypatch: pytest.MonkeyPatch, entry: Path) -> None:
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_bytes(raw if isinstance(raw, bytes) else raw.encode("utf-8"))

    return CacheFault(arrange, replaces_entry=True)


def a_step_that_raises(owner: object, attribute: str, exc: Exception) -> CacheFault:
    """One step of the cache made to raise ``exc``."""

    def arrange(monkeypatch: pytest.MonkeyPatch, _entry: Path) -> None:
        monkeypatch.setattr(owner, attribute, raising(exc))

    return CacheFault(arrange)


def a_removal_that_raises(exc: Exception) -> CacheFault:
    """A snapshot removal that raises ``exc`` after removing what it could."""

    def arrange(monkeypatch: pytest.MonkeyPatch, _entry: Path) -> None:
        original = tempfile.TemporaryDirectory.cleanup

        def cleanup(temp_dir: tempfile.TemporaryDirectory) -> None:
            original(temp_dir)
            raise exc

        monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", cleanup)

    return CacheFault(arrange)


class TestReadFileIntegration:
    def test_repeated_reads_parse_once(self, tmp_path, cache_root, monkeypatch):
        ops = make_read_ops(tmp_path)
        source = ops.workspace.input_dir / "first.pdf"
        source.write_bytes(b"%PDF-1.4 bytes")
        calls: list[str] = []

        def fake_extract(path: str) -> str:
            calls.append(path)
            return "page one\npage two\npage three"

        patch_extract(monkeypatch, fake_extract)

        assert ops.read_file("first.pdf") == "page one\npage two\npage three"
        assert ops.read_file("first.pdf") == "page one\npage two\npage three"
        assert_snapshot_calls(calls, source)

    def test_line_range_read_hits_the_full_cache(
        self, tmp_path, cache_root, monkeypatch
    ):
        ops = make_read_ops(tmp_path)
        (ops.workspace.input_dir / "first.pdf").write_bytes(b"%PDF-1.4 bytes")
        calls: list[str] = []

        def fake_extract(path: str) -> str:
            calls.append(path)
            return "page one\npage two\npage three"

        patch_extract(monkeypatch, fake_extract)

        assert ops.read_file("first.pdf") == "page one\npage two\npage three"
        assert ops.read_file("first.pdf", start_line=2, end_line=2) == "page two\n"
        assert len(calls) == 1

    def test_content_change_is_reparsed(self, tmp_path, cache_root, monkeypatch):
        ops = make_read_ops(tmp_path)
        source = ops.workspace.input_dir / "first.pdf"
        source.write_bytes(b"%PDF-1.4 bytes")
        calls: list[str] = []
        texts = ["old text", "new text"]

        def fake_extract(path: str) -> str:
            calls.append(path)
            return texts[len(calls) - 1]

        patch_extract(monkeypatch, fake_extract)

        assert ops.read_file("first.pdf") == "old text"
        source.write_bytes(b"%PDF-1.4 changed")
        assert ops.read_file("first.pdf") == "new text"
        assert len(calls) == 2

    def test_cache_disabled_reads_like_before(self, tmp_path, cache_root, monkeypatch):
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_TTL_SECONDS", "0")
        ops = make_read_ops(tmp_path)
        (ops.workspace.input_dir / "first.pdf").write_bytes(b"%PDF-1.4 bytes")
        calls: list[str] = []

        def fake_extract(path: str) -> str:
            calls.append(path)
            return "text"

        patch_extract(monkeypatch, fake_extract)

        assert ops.read_file("first.pdf") == "text"
        assert ops.read_file("first.pdf") == "text"
        assert len(calls) == 2
        assert not (cache_root / "cache").exists()

    def test_plain_text_file_is_not_cached(self, tmp_path, cache_root, monkeypatch):
        ops = make_read_ops(tmp_path)
        (ops.workspace.input_dir / "notes.txt").write_text(
            "plain text", encoding="utf-8"
        )

        patch_extract(
            monkeypatch, lambda path: pytest.fail("plain text must not be parsed")
        )
        assert ops.read_file("notes.txt") == "plain text"
        assert ops.read_file("notes.txt") == "plain text"
        assert not (cache_root / "cache").exists()

    def test_incomplete_text_is_cached_briefly(self, tmp_path, cache_root, monkeypatch):
        ops = make_read_ops(tmp_path)
        source = ops.workspace.input_dir / "first.pdf"
        source.write_bytes(b"%PDF-1.4 text layer")
        calls: list[str] = []

        def fake_extract(path: str) -> ExtractedDocument:
            calls.append(path)
            return ExtractedDocument(text="text layer only", complete=False)

        patch_extract(monkeypatch, fake_extract)

        assert ops.read_file("first.pdf") == "text layer only"
        assert ops.read_file("first.pdf") == "text layer only"
        assert_snapshot_calls(calls, source)

        entry = expected_entry(
            ops.workspace, b"%PDF-1.4 text layer", READ_FILE_CACHE_VARIANT
        )
        payload = json.loads(entry.read_text(encoding="utf-8"))
        assert payload["complete"] is False
        assert payload["text"] == "text layer only"
        # Ten minutes on, the reader asks for recognition again.
        payload["created_at"] = time.time() - 600
        entry.write_text(json.dumps(payload), encoding="utf-8")

        assert ops.read_file("first.pdf") == "text layer only"
        assert len(calls) == 2

    def test_complete_text_outlives_the_partial_window(
        self, tmp_path, cache_root, monkeypatch
    ):
        ops = make_read_ops(tmp_path)
        source = ops.workspace.input_dir / "first.pdf"
        source.write_bytes(b"%PDF-1.4 bytes")
        calls: list[str] = []

        def fake_extract(path: str) -> ExtractedDocument:
            calls.append(path)
            return ExtractedDocument(text="recognised text", complete=True)

        patch_extract(monkeypatch, fake_extract)

        assert ops.read_file("first.pdf") == "recognised text"
        entry = expected_entry(
            ops.workspace, b"%PDF-1.4 bytes", READ_FILE_CACHE_VARIANT
        )
        payload = json.loads(entry.read_text(encoding="utf-8"))
        assert payload["complete"] is True
        payload["created_at"] = time.time() - 600
        entry.write_text(json.dumps(payload), encoding="utf-8")

        assert ops.read_file("first.pdf") == "recognised text"
        assert len(calls) == 1

    def test_mock_workspace_cannot_reach_the_cache(self, cache_root):
        ops = WorkspaceFileOperations(MockWorkspace())

        with pytest.raises(AttributeError, match="resolve_file_operation_path"):
            ops.read_file("report.pdf")

        assert not (cache_root / "cache").exists()

    def test_read_file_returns_the_text_when_the_cache_cannot_be_written(
        self, tmp_path, cache_root, monkeypatch
    ):
        ops = make_read_ops(tmp_path)
        source = ops.workspace.input_dir / "first.pdf"
        source.write_bytes(b"%PDF-1.4 bytes")
        calls: list[str] = []

        def fake_extract(path: str) -> str:
            calls.append(path)
            return "page one\npage two"

        patch_extract(monkeypatch, fake_extract)

        with patch.object(
            document_cache.os, "replace", side_effect=OSError("disk full")
        ):
            assert ops.read_file("first.pdf") == "page one\npage two"

        assert_snapshot_calls(calls, source)
        assert ops.read_file("first.pdf") == "page one\npage two"
        assert len(calls) == 2

    def test_a_write_survives_a_neighbour_temp_file_renamed_after_the_listing(
        self, tmp_path, cache_root, monkeypatch
    ):
        ops = make_read_ops(tmp_path)
        payload = b"%PDF-1.4 bytes"
        source = ops.workspace.input_dir / "first.pdf"
        source.write_bytes(payload)
        scope_dir = cache_dir_for_workspace(ops.workspace)
        neighbour = scope_dir / (
            f".{'a' * 64}-{READ_FILE_CACHE_VARIANT}-pdf.json.written.tmp"
        )
        neighbour.parent.mkdir(parents=True, exist_ok=True)
        neighbour.write_text("half of the neighbour's text", encoding="utf-8")
        original_stat = Path.stat

        def stat_after_the_rename(stat_path, *args, **kwargs):
            if stat_path == neighbour:
                # The neighbour's write finished between this write's listing
                # of the directory and its age check: its name is gone.
                neighbour.unlink()
            return original_stat(stat_path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", stat_after_the_rename)
        calls: list[str] = []

        def fake_extract(path: str) -> str:
            calls.append(path)
            return "page one\npage two"

        patch_extract(monkeypatch, fake_extract)
        entry = expected_entry(ops.workspace, payload, READ_FILE_CACHE_VARIANT)

        assert ops.read_file("first.pdf") == "page one\npage two"
        stored = json.loads(entry.read_text(encoding="utf-8"))
        assert stored["text"] == "page one\npage two"
        assert stored["complete"] is True
        assert ops.read_file("first.pdf") == "page one\npage two"
        assert_snapshot_calls(calls, source)

    @pytest.mark.parametrize(
        "fault",
        [
            pytest.param(
                an_unusable_entry('{"version": 1, "created_at": 1.0, "text"'),
                id="damaged-truncated-json",
            ),
            pytest.param(
                an_unusable_entry(b'{"version": 1, "text": "\xff\xfe"}'),
                id="damaged-not-utf8",
            ),
            pytest.param(
                an_unusable_entry("[" * 100000 + "]" * 100000),
                id="damaged-nested-too-deep",
            ),
            pytest.param(
                an_unusable_entry(
                    json.dumps(
                        {
                            "version": 1,
                            "variant": READ_FILE_CACHE_VARIANT,
                            "sha256": "a" * 64,
                            "complete": True,
                            "text": "stale text",
                            "error": None,
                        }
                    )
                ),
                id="damaged-missing-created-at",
            ),
            pytest.param(
                an_unusable_entry(json.dumps(entry_payload(created_at=10**400))),
                id="damaged-timestamp-too-large",
            ),
            pytest.param(
                a_step_that_raises(
                    document_cache.shutil, "copyfile", OSError("no space left")
                ),
                id="snapshot-copy-oserror",
            ),
            pytest.param(
                a_step_that_raises(
                    document_cache.shutil,
                    "copyfile",
                    RuntimeError("copy backend failed"),
                ),
                id="snapshot-copy-runtimeerror",
            ),
            pytest.param(
                a_removal_that_raises(OSError("cannot remove the snapshot")),
                id="snapshot-removal-oserror",
            ),
            pytest.param(
                a_removal_that_raises(RuntimeError("cannot remove the snapshot")),
                id="snapshot-removal-runtimeerror",
            ),
            pytest.param(
                a_step_that_raises(document_cache.os, "replace", OSError("disk full")),
                id="write-replace-oserror",
            ),
            pytest.param(
                a_step_that_raises(
                    document_cache.json, "dump", TypeError("no encoder")
                ),
                id="write-dump-typeerror",
            ),
        ],
    )
    def test_a_read_survives_a_failing_cache_step(
        self, tmp_path, cache_root, monkeypatch, fault
    ):
        ops = make_read_ops(tmp_path)
        payload = b"%PDF-1.4 bytes"
        source = ops.workspace.input_dir / "first.pdf"
        source.write_bytes(payload)
        entry = expected_entry(ops.workspace, payload, READ_FILE_CACHE_VARIANT)
        fault.arrange(monkeypatch, entry)
        calls: list[str] = []

        def fake_extract(path: str) -> str:
            calls.append(path)
            return "text whatever the cache did"

        patch_extract(monkeypatch, fake_extract)

        assert ops.read_file("first.pdf") == "text whatever the cache did"
        assert len(calls) == 1
        if fault.replaces_entry:
            stored = json.loads(entry.read_text(encoding="utf-8"))
            assert stored["version"] == 1
            assert stored["error"] is None
            assert stored["complete"] is True
            assert stored["text"] == "text whatever the cache did"
            assert stored["created_at"] > time.time() - 60

    @pytest.mark.parametrize(
        ("error_type", "cached"),
        [
            pytest.param(ValueError, True, id="value-error-cached"),
            pytest.param(RuntimeError, False, id="runtime-error-retried"),
        ],
    )
    def test_a_parser_failure_reaches_the_caller_unchanged(
        self, tmp_path, cache_root, monkeypatch, error_type, cached
    ):
        ops = make_read_ops(tmp_path)
        source = ops.workspace.input_dir / "first.docx"
        source.write_bytes(b"%PDF-1.4 bytes")
        calls: list[str] = []

        def fake_extract(path: str) -> str:
            calls.append(path)
            raise error_type(f"cannot parse {path}")

        patch_extract(monkeypatch, fake_extract)

        with pytest.raises(error_type) as raised:
            ops.read_file("first.docx")

        # The parser named the snapshot it was handed; the caller is told
        # about the file it asked for.
        assert str(raised.value) == f"cannot parse {source}"
        assert calls[0] != str(source)
        assert calls[0] not in str(raised.value)

        with pytest.raises(error_type) as again:
            ops.read_file("first.docx")

        if cached:
            assert str(again.value) == "cannot parse first.docx"
            assert len(calls) == 1
        else:
            assert str(again.value) == f"cannot parse {source}"
            assert len(calls) == 2


def age_on_disk(path: Path, *, now: float, seconds: float) -> None:
    """Stamp ``path`` as if it had been written ``seconds`` before ``now``."""
    stamp = now - seconds
    os.utime(path, (stamp, stamp))


class TestScopeDirectory:
    """The directory a deletion names is the directory a read wrote."""

    def test_a_trailing_task_segment_names_the_directory_reads_wrote(
        self, tmp_path, cache_root
    ):
        workspace = make_workspace(
            tmp_path,
            owner_user_id=7,
            scope_segments=("team-9", "tasks", "12"),
        )
        path = write_document(workspace, "report.pdf", b"bytes")
        cached_extraction(
            workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract("text")
        )

        written = cache_dir_for_workspace(workspace)
        assert written == cache_dir_for_scope(7, ("team-9",))
        assert written == cache_dir_for_scope(7, ("team-9", "tasks", "12"))
        assert written == expected_scope_dir(
            cache_root, owner_user_id=7, scope_segments=("team-9",)
        )
        assert written.is_dir()

        remove_cached_documents(7, ("team-9", "tasks", "12"))

        assert not written.exists()

    def test_removing_a_scope_leaves_other_scopes_and_owners_alone(
        self, tmp_path, cache_root
    ):
        mine = make_workspace(
            tmp_path, name="mine", owner_user_id=7, scope_segments=("team-9",)
        )
        other_scope = make_workspace(
            tmp_path, name="other-scope", owner_user_id=7, scope_segments=("team-8",)
        )
        other_owner = make_workspace(
            tmp_path, name="other-owner", owner_user_id=8, scope_segments=("team-9",)
        )
        for workspace in (mine, other_scope, other_owner):
            path = write_document(workspace, "report.pdf", b"bytes")
            cached_extraction(
                workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract("text")
            )
        removed = cache_dir_for_workspace(mine)
        untouched = [
            cache_dir_for_workspace(other_scope),
            cache_dir_for_workspace(other_owner),
        ]
        assert removed.is_dir() and all(directory.is_dir() for directory in untouched)

        remove_cached_documents(7, ("team-9",))

        assert not removed.exists()
        assert [
            sorted(entry.name for entry in directory.iterdir())
            for directory in untouched
        ] == [
            [entry_name(b"bytes")],
            [entry_name(b"bytes")],
        ]

    def test_removing_a_scope_that_was_never_written_is_a_success(self, cache_root):
        remove_cached_documents(7, ("team-9",))

        assert not expected_scope_dir(
            cache_root, owner_user_id=7, scope_segments=("team-9",)
        ).exists()

    def test_a_directory_the_other_deletion_removed_first_is_a_success(
        self, tmp_path, cache_root, monkeypatch
    ):
        """Two deletions of one owner and scope can name the same directory.

        Scope directories are shared by every task of an owner and scope, so
        two deletions -- two tasks of that scope at once, a retry meeting the
        attempt before it -- both name one directory. Whichever runs second
        finds it gone and has nothing left to do: no writer and no new entry
        are involved, so reporting a cleanup failure would be wrong.
        """
        workspace = make_workspace(
            tmp_path, owner_user_id=7, scope_segments=("team-9",)
        )
        path = write_document(workspace, "report.pdf", b"bytes")
        cached_extraction(
            workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract("text")
        )
        cache_dir = cache_dir_for_workspace(workspace)
        assert cache_dir.is_dir()
        real_rmtree = shutil.rmtree

        def removed_by_the_other_deletion(directory, *args, **kwargs):
            # Stands in for the deletion that wins the race between this call
            # naming the directory and removing it: the directory really goes,
            # and this call meets the gap it left.
            real_rmtree(directory, *args, **kwargs)
            raise FileNotFoundError(2, "No such file or directory", str(directory))

        monkeypatch.setattr(
            document_cache.shutil, "rmtree", removed_by_the_other_deletion
        )

        remove_cached_documents(7, ("team-9",))

        assert not cache_dir.exists()

    def test_a_listed_name_going_away_while_the_directory_stays_raises(
        self, tmp_path, cache_root, monkeypatch
    ):
        """A removal that lost one name did not finish, and says so.

        A writer renames its temporary file onto the entry's final name, and a
        write's prune removes a sibling: either takes a name away after the
        removal listed it. The directory is still there, holding what the
        removal did not reach, so the cleanup failed and its caller has to
        report it and retry.
        """
        workspace = make_workspace(
            tmp_path, owner_user_id=7, scope_segments=("team-9",)
        )
        for name, payload in (("pair", b"one"), ("pair2", b"two")):
            path = write_document(workspace, f"{name}.pdf", payload)
            cached_extraction(
                workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract(name)
            )
        cache_dir = cache_dir_for_workspace(workspace)
        gone, kept = sorted(cache_dir.iterdir())

        def lose_one_listed_name(directory, *args, **kwargs):
            gone.unlink()
            raise FileNotFoundError(2, "No such file or directory", str(gone))

        monkeypatch.setattr(document_cache.shutil, "rmtree", lose_one_listed_name)

        with pytest.raises(FileNotFoundError):
            remove_cached_documents(7, ("team-9",))

        assert cache_dir.is_dir()
        assert kept.is_file()

    def test_a_failed_removal_reaches_the_caller(
        self, tmp_path, cache_root, monkeypatch
    ):
        workspace = make_workspace(
            tmp_path, owner_user_id=7, scope_segments=("team-9",)
        )
        path = write_document(workspace, "report.pdf", b"bytes")
        cached_extraction(
            workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract("text")
        )

        def refuse(*args, **kwargs):
            raise PermissionError("cache volume is read-only")

        monkeypatch.setattr(document_cache.shutil, "rmtree", refuse)

        with pytest.raises(PermissionError, match="read-only"):
            remove_cached_documents(7, ("team-9",))
        assert cache_dir_for_workspace(workspace).is_dir()


class TestSingleDocumentRemoval:
    """Removing the entries of one deleted upload, and nothing else."""

    def test_every_entry_of_the_document_goes_and_another_document_stays(
        self, tmp_path, cache_root
    ):
        """One digest, two formats: both entries name the same content.

        The format is part of the key, so a document read as a ``.pdf`` and as
        a ``.csv`` has two entries under one digest. Both are the deleted
        file's text, and another document's entry is not.
        """
        workspace = make_workspace(
            tmp_path, owner_user_id=7, scope_segments=("team-9",)
        )
        payload = b"same bytes"
        for name in ("report.pdf", "report.csv"):
            path = write_document(workspace, name, payload)
            cached_extraction(
                workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract("text")
            )
        other = write_document(workspace, "other.pdf", b"another document")
        cached_extraction(
            workspace, other, READ_FILE_CACHE_VARIANT, CountingExtract("other")
        )
        removed = [
            expected_entry(workspace, payload, READ_FILE_CACHE_VARIANT, suffix)
            for suffix in (".pdf", ".csv")
        ]
        kept = expected_entry(workspace, b"another document", READ_FILE_CACHE_VARIANT)
        assert all(entry.is_file() for entry in removed)
        assert kept.is_file()

        # The task's own scope names the same directory as the shared one.
        remove_cached_document(
            7, ("team-9", "tasks", "12"), hashlib.sha256(payload).hexdigest()
        )

        assert not any(entry.exists() for entry in removed)
        assert kept.is_file()
        assert cache_dir_for_workspace(workspace).is_dir()

    def test_another_scope_and_another_owner_keep_their_entry(
        self, tmp_path, cache_root
    ):
        payload = b"shared bytes"
        mine = make_workspace(
            tmp_path, name="mine", owner_user_id=7, scope_segments=("team-9",)
        )
        other_scope = make_workspace(
            tmp_path, name="other-scope", owner_user_id=7, scope_segments=("team-8",)
        )
        other_owner = make_workspace(
            tmp_path, name="other-owner", owner_user_id=8, scope_segments=("team-9",)
        )
        for workspace in (mine, other_scope, other_owner):
            path = write_document(workspace, "report.pdf", payload)
            cached_extraction(
                workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract("text")
            )
        removed = expected_entry(mine, payload, READ_FILE_CACHE_VARIANT)
        untouched = [
            expected_entry(other_scope, payload, READ_FILE_CACHE_VARIANT),
            expected_entry(other_owner, payload, READ_FILE_CACHE_VARIANT),
        ]
        assert removed.is_file()
        assert all(entry.is_file() for entry in untouched)

        remove_cached_document(7, ("team-9",), hashlib.sha256(payload).hexdigest())

        assert not removed.exists()
        assert all(entry.is_file() for entry in untouched)

    def test_a_scope_directory_that_was_never_written_is_a_success(self, cache_root):
        remove_cached_document(7, ("team-9",), hashlib.sha256(b"never").hexdigest())

        assert not expected_scope_dir(
            cache_root, owner_user_id=7, scope_segments=("team-9",)
        ).exists()

    def test_the_empty_directory_and_the_temporary_files_stay(
        self, tmp_path, cache_root
    ):
        """Only entries go; the directory and the temporary files stay.

        An empty directory is the sweep's to remove, and a dot-prefixed
        temporary file a write left behind is removed by that sweep by its own
        age. A name that starts with the digest but is not a ``.json`` entry is
        not this removal's to take either, so a removal that leaves all of them
        alone must not raise and must not take them.
        """
        workspace = make_workspace(
            tmp_path, owner_user_id=7, scope_segments=("team-9",)
        )
        path = write_document(workspace, "report.pdf", b"bytes")
        cached_extraction(
            workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract("text")
        )
        digest = hashlib.sha256(b"bytes").hexdigest()
        entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        left_behind = [
            entry.parent / f".{entry.name}.dead.tmp",
            entry.parent / f"{digest}-x.tmp",
        ]
        for temp_file in left_behind:
            temp_file.write_text("{}", encoding="utf-8")

        remove_cached_document(7, ("team-9",), digest)

        assert not entry.exists()
        assert entry.parent.is_dir()
        assert all(temp_file.is_file() for temp_file in left_behind)

    @pytest.mark.skipif(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="permission bits aren't meaningful on Windows, and root lists a directory whatever its mode",
    )
    def test_a_directory_that_cannot_be_listed_raises(self, tmp_path, cache_root):
        """The directory is listed here, so a listing that fails is reported.

        ``Path.glob`` answers a directory it cannot enumerate as an empty one,
        and the entry that is there would outlive the removal without a word.
        A directory that cannot be read back is not an empty one, so the
        failure reaches the caller that reports it.
        """
        workspace = make_workspace(
            tmp_path, owner_user_id=7, scope_segments=("team-9",)
        )
        path = write_document(workspace, "report.pdf", b"unlistable bytes")
        cached_extraction(
            workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract("text")
        )
        entry = expected_entry(workspace, b"unlistable bytes", READ_FILE_CACHE_VARIANT)
        cache_dir = entry.parent
        assert entry.is_file()

        cache_dir.chmod(0o300)
        try:
            with pytest.raises(PermissionError):
                remove_cached_document(
                    7, ("team-9",), hashlib.sha256(b"unlistable bytes").hexdigest()
                )
        finally:
            cache_dir.chmod(0o700)

        assert entry.is_file()


class TestPeriodicSweep:
    """The sweep that bounds how long text no read returns to stays on disk."""

    def test_expired_entries_and_temp_files_go_and_fresh_ones_stay(
        self, tmp_path, cache_root, clock
    ):
        expired = make_workspace(
            tmp_path, name="expired", owner_user_id=7, scope_segments=("team-9",)
        )
        expired_path = write_document(expired, "old.pdf", b"old bytes")
        cached_extraction(
            expired, expired_path, READ_FILE_CACHE_VARIANT, CountingExtract("old")
        )
        fresh = make_workspace(
            tmp_path, name="fresh", owner_user_id=7, scope_segments=("team-8",)
        )
        fresh_path = write_document(fresh, "new.pdf", b"new bytes")
        cached_extraction(
            fresh, fresh_path, READ_FILE_CACHE_VARIANT, CountingExtract("new")
        )
        expired_entry = expected_entry(expired, b"old bytes", READ_FILE_CACHE_VARIANT)
        fresh_entry = expected_entry(fresh, b"new bytes", READ_FILE_CACHE_VARIANT)
        stale_temp = expired_entry.parent / f".{expired_entry.name}.dead.tmp"
        stale_temp.write_text("{}", encoding="utf-8")
        live_temp = fresh_entry.parent / f".{fresh_entry.name}.live.tmp"
        live_temp.write_text("{}", encoding="utf-8")
        age_on_disk(expired_entry, now=clock.now, seconds=7 * DAY_SECONDS)
        age_on_disk(stale_temp, now=clock.now, seconds=2 * 60 * 60)
        age_on_disk(fresh_entry, now=clock.now, seconds=60)
        age_on_disk(live_temp, now=clock.now, seconds=60)

        prune_expired_documents()

        assert not expired_entry.exists()
        assert not stale_temp.exists()
        assert fresh_entry.is_file()
        assert live_temp.is_file()
        # Emptied scope directories go with their last entry; one that still
        # holds a fresh entry stays.
        assert not expired_entry.parent.exists()
        assert fresh_entry.parent.is_dir()

    def test_a_missing_cache_root_is_not_an_error(self, cache_root, clock):
        cache_dir = cache_root / "cache" / "read_file_documents"
        assert not cache_dir.exists()

        prune_expired_documents()

        assert not cache_dir.exists()

    def test_a_directory_removed_while_listed_is_skipped(
        self, tmp_path, cache_root, clock, monkeypatch, caplog
    ):
        """A deletion can remove a whole scope directory mid-sweep.

        That is the deletion working, not the sweep failing: the directory is
        skipped without a warning, and the sweep carries on with the rest.
        """
        going = make_workspace(
            tmp_path, name="going", owner_user_id=7, scope_segments=("team-9",)
        )
        going_path = write_document(going, "going.pdf", b"going bytes")
        cached_extraction(
            going, going_path, READ_FILE_CACHE_VARIANT, CountingExtract("going")
        )
        staying = make_workspace(
            tmp_path, name="staying", owner_user_id=7, scope_segments=("team-8",)
        )
        staying_path = write_document(staying, "staying.pdf", b"staying bytes")
        cached_extraction(
            staying, staying_path, READ_FILE_CACHE_VARIANT, CountingExtract("staying")
        )
        going_dir = cache_dir_for_workspace(going)
        staying_entry = expected_entry(
            staying, b"staying bytes", READ_FILE_CACHE_VARIANT
        )
        age_on_disk(staying_entry, now=clock.now, seconds=7 * DAY_SECONDS)

        real_prune = document_cache._prune_expired
        deleted: list[str] = []

        def remove_when_listed(cache_dir, **kwargs):
            if cache_dir.name == going_dir.name:
                deleted.append(cache_dir.name)
                shutil.rmtree(cache_dir)
            real_prune(cache_dir, **kwargs)

        monkeypatch.setattr(document_cache, "_prune_expired", remove_when_listed)

        prune_expired_documents()

        assert deleted == [going_dir.name]
        # A directory a deletion removed is not something the sweep reports:
        # no warning, so a deletion racing the sweep stays out of the logs.
        assert "Could not sweep document cache directory" not in caplog.text
        # The directory that vanished cost only itself: the other scope was
        # still swept.
        assert not staying_entry.exists()

    def test_turning_the_cache_off_leaves_old_entries_to_the_sweep(
        self, tmp_path, cache_root, clock, monkeypatch
    ):
        workspace = make_workspace(
            tmp_path, owner_user_id=7, scope_segments=("team-9",)
        )
        path = write_document(workspace, "report.pdf", b"bytes")
        cached_extraction(
            workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract("text")
        )
        entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_TTL_SECONDS", "0")
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_PARTIAL_TTL_SECONDS", "0")
        age_on_disk(entry, now=clock.now, seconds=1)

        assert (
            cached_extraction(
                workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract("again")
            )
            == "again"
        )
        assert entry.is_file()

        prune_expired_documents()

        assert not entry.exists()

    def test_a_directory_that_cannot_be_listed_does_not_end_the_sweep(
        self, tmp_path, cache_root, clock, monkeypatch, caplog
    ):
        """A scope directory this process cannot read costs only itself.

        Permissions can change between deployments -- a volume created by
        another uid, a release that runs as a different user -- and a
        directory that cannot be listed used to end the sweep at that point on
        every pass. The listing order is stable, so every directory behind it
        would never be swept and its text would outlive any bound.
        """
        scopes = [("team-9",), ("team-8",), ("team-7",)]
        entries = []
        for index, scope in enumerate(scopes):
            workspace = make_workspace(
                tmp_path,
                name=f"scope-{index}",
                owner_user_id=7,
                scope_segments=scope,
            )
            path = write_document(workspace, "report.pdf", b"bytes")
            cached_extraction(
                workspace, path, READ_FILE_CACHE_VARIANT, CountingExtract("text")
            )
            entry = expected_entry(workspace, b"bytes", READ_FILE_CACHE_VARIANT)
            age_on_disk(entry, now=clock.now, seconds=7 * DAY_SECONDS)
            entries.append(entry)
        cache_root_dir = cache_root / "cache" / "read_file_documents"
        blocked = list(cache_root_dir.iterdir())[0]
        blocked_entry = next(entry for entry in entries if entry.parent == blocked)
        real_prune = document_cache._prune_expired

        def cannot_list_one(cache_dir, **kwargs):
            if cache_dir.name == blocked.name:
                raise PermissionError("cache directory cannot be listed")
            real_prune(cache_dir, **kwargs)

        monkeypatch.setattr(document_cache, "_prune_expired", cannot_list_one)

        prune_expired_documents()

        # The directory that could not be listed was left alone, and the
        # directories behind it were swept as usual.
        assert blocked_entry.is_file()
        for entry in entries:
            if entry is not blocked_entry:
                assert not entry.exists()
        assert f"{blocked.name} (PermissionError)" in caplog.text
        assert caplog.text.count("Could not sweep document cache directory") == 1

    def test_a_directory_that_cannot_be_removed_is_logged_and_the_rest_are_swept(
        self, tmp_path, cache_root, clock, monkeypatch, caplog
    ):
        """A directory that refuses removal must not end the sweep either.

        A read-only mount or an ownership change makes ``rmdir`` of an emptied
        scope directory fail. The entries in it were already removed, so there
        is nothing to report to the caller and nothing to retry here: the
        sweep logs which directory it could not finish and carries on with the
        ones behind it.
        """
        kept = make_workspace(
            tmp_path, name="kept", owner_user_id=7, scope_segments=("team-9",)
        )
        kept_path = write_document(kept, "kept.pdf", b"kept bytes")
        cached_extraction(
            kept, kept_path, READ_FILE_CACHE_VARIANT, CountingExtract("kept")
        )
        swept = make_workspace(
            tmp_path, name="swept", owner_user_id=7, scope_segments=("team-8",)
        )
        swept_path = write_document(swept, "swept.pdf", b"swept bytes")
        cached_extraction(
            swept, swept_path, READ_FILE_CACHE_VARIANT, CountingExtract("swept")
        )
        kept_entry = expected_entry(kept, b"kept bytes", READ_FILE_CACHE_VARIANT)
        swept_entry = expected_entry(swept, b"swept bytes", READ_FILE_CACHE_VARIANT)
        age_on_disk(kept_entry, now=clock.now, seconds=7 * DAY_SECONDS)
        age_on_disk(swept_entry, now=clock.now, seconds=7 * DAY_SECONDS)
        blocked = kept_entry.parent
        real_rmdir = Path.rmdir

        def refuse_one(directory, *args, **kwargs):
            if directory.name == blocked.name:
                raise PermissionError("cache volume is read-only")
            return real_rmdir(directory, *args, **kwargs)

        monkeypatch.setattr(Path, "rmdir", refuse_one)

        prune_expired_documents()

        # The entry was swept before the directory removal failed, and the
        # other scope was swept in full.
        assert not kept_entry.exists()
        assert blocked.is_dir()
        assert not swept_entry.exists()
        assert not swept_entry.parent.exists()
        assert f"{blocked.name} (PermissionError)" in caplog.text
        assert caplog.text.count("Could not sweep document cache directory") == 1
