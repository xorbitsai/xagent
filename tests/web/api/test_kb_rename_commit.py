"""The last database step of a knowledge base rename: hook, then commit.

It runs in a worker thread on a session of its own, and the rename holds both
names until that step has ended. The database is a SQLite
file, so the request session and the worker's session are separate
connections and each sees only what the other committed.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

import xagent.web.api.kb as kb_module
from tests.web.api.test_kb_reject_during_ingest import _rename_patches, _user
from xagent.web.api.kb import (
    BatchDeleteCollectionsRequest,
    batch_delete_collections_api,
    delete_collection_api,
    rename_collection_api,
)
from xagent.web.models.background_job import BackgroundJob
from xagent.web.models.kb_web_recrawl_schedule import KBWebRecrawlSchedule
from xagent.web.services import kb_recrawl
from xagent.web.services import knowledge_base_team_scope as kb_scope

# Only reached when a test fails: nothing is timed against it.
GIVE_UP_SECONDS = 10

Hook = Callable[[Session, int, str, str], None]


@pytest.fixture
def factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[sessionmaker[Session]]:
    engine = create_engine(
        f"sqlite:///{tmp_path / 'rename.db'}",
        connect_args={"check_same_thread": False},
    )
    BackgroundJob.__table__.create(engine)  # type: ignore[attr-defined]
    KBWebRecrawlSchedule.__table__.create(engine)  # type: ignore[attr-defined]
    sessions = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    monkeypatch.setattr(kb_recrawl, "get_session_local", lambda: sessions)
    monkeypatch.setattr(kb_module, "get_session_local", lambda: sessions)
    yield sessions
    engine.dispose()


@pytest.fixture
def request_db(factory: sessionmaker[Session]) -> Iterator[Session]:
    with factory() as session:
        yield session


def _row(name: str) -> BackgroundJob:
    """A row that only marks who wrote it."""
    return BackgroundJob(
        user_id=1, job_type=name, queue="q", status="failed", payload={}
    )


def _written(factory: sessionmaker[Session]) -> list[str]:
    with factory() as check:
        return sorted(job_type for (job_type,) in check.query(BackgroundJob.job_type))


async def _rename(db: Session, hook: Hook) -> dict[str, Any]:
    """Run the route with its storage steps stubbed and ``hook`` installed."""
    with ExitStack() as stack, kb_scope.snapshot_knowledge_base_team_hooks():
        _rename_patches(stack)
        stack.enter_context(
            patch.object(
                kb_module,
                "notify_knowledge_base_renamed",
                kb_scope.notify_knowledge_base_renamed,
            )
        )
        # The knowledge base is stored under another account than the caller's.
        stack.enter_context(
            patch.object(
                kb_module,
                "_effective_knowledge_base_user",
                side_effect=lambda db, user, name, action: (
                    user,
                    kb_scope.KnowledgeBaseAccess(name=name, storage_user_id=7),
                ),
            )
        )
        kb_scope.set_knowledge_base_team_hooks(renamed=hook)
        return await rename_collection_api(
            collection_name="kb", new_name="kb2", _user=_user(admin=False), db=db
        )


class _BlockingHook:
    """Writes a row, then waits until the test lets it go on."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.thread: int | None = None
        self.session: Session | None = None
        self.arguments: tuple[int, str, str] | None = None

    def __call__(self, db: Session, user_id: int, old: str, new: str) -> None:
        self.thread = threading.get_ident()
        self.session = db
        self.arguments = (user_id, old, new)
        db.add(_row("hook"))
        self.entered.set()
        if not self.release.wait(GIVE_UP_SECONDS):
            raise AssertionError("nothing else ran while the hook was waiting")


@pytest.mark.asyncio
async def test_event_loop_runs_while_the_hook_waits(
    factory: sessionmaker[Session], request_db: Session
) -> None:
    hook = _BlockingHook()

    async def other_request() -> None:
        # Only a running event loop can get here and let the hook finish.
        while not hook.entered.is_set():
            await asyncio.sleep(0.01)
        hook.release.set()

    other = asyncio.create_task(other_request())
    result = await _rename(request_db, hook)
    await other

    assert result["status"] == "success"
    assert hook.thread != threading.get_ident()
    assert hook.session is not request_db
    assert hook.arguments == (7, "kb", "kb2")
    assert _written(factory) == ["hook"]


@pytest.mark.asyncio
async def test_pending_request_writes_are_committed_before_the_hook(
    factory: sessionmaker[Session], request_db: Session
) -> None:
    seen: list[list[str]] = []
    request_db.add(_row("request"))

    await _rename(
        request_db,
        lambda db, user_id, old, new: seen.append(
            [job_type for (job_type,) in db.query(BackgroundJob.job_type)]
        ),
    )

    assert seen == [["request"]]
    assert _written(factory) == ["request"]


def _hook_fails(db: Session, user_id: int, old: str, new: str) -> None:
    db.add(_row("hook"))
    db.flush()
    raise RuntimeError("hook failed")


def _hook_rejects(db: Session, user_id: int, old: str, new: str) -> None:
    db.add(_row("hook"))
    db.flush()
    raise ValueError("hook rejected")


def _commit_fails(db: Session, user_id: int, old: str, new: str) -> None:
    db.add(_row("hook"))
    db.flush()

    # Raised before COMMIT is sent, so the writes are certain to be discarded.
    def refuse(session: Session) -> None:
        raise RuntimeError("commit failed")

    event.listen(db, "before_commit", refuse)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hook", "status", "detail"),
    [
        (_hook_fails, 500, "hook failed"),
        (_hook_rejects, 400, "Data format error: hook rejected"),
        (_commit_fails, 500, "commit failed"),
    ],
)
async def test_failure_before_the_commit_applies_fails_the_request(
    factory: sessionmaker[Session],
    request_db: Session,
    hook: Hook,
    status: int,
    detail: str,
) -> None:
    with pytest.raises(HTTPException) as exc:
        await _rename(request_db, hook)

    assert exc.value.status_code == status
    assert detail in str(exc.value.detail)
    assert _written(factory) == []


@pytest.mark.asyncio
async def test_cancelled_request_waits_for_the_hook_and_its_commit(
    factory: sessionmaker[Session], request_db: Session
) -> None:
    hook = _BlockingHook()
    request = asyncio.create_task(_rename(request_db, hook))
    while not (hook.entered.is_set() or request.done()):
        await asyncio.sleep(0.01)

    request.cancel()
    done, _ = await asyncio.wait({request}, timeout=0.1)
    still_running = not done
    hook.release.set()
    with pytest.raises(asyncio.CancelledError):
        await request

    assert still_running
    assert _written(factory) == ["hook"]


@pytest.mark.asyncio
async def test_hook_failure_after_a_cancellation_is_logged(
    factory: sessionmaker[Session],
    request_db: Session,
    caplog: pytest.LogCaptureFixture,
) -> None:
    hook = _BlockingHook()

    def wait_then_fail(db: Session, user_id: int, old: str, new: str) -> None:
        hook(db, user_id, old, new)
        raise RuntimeError("hook failed")

    request = asyncio.create_task(_rename(request_db, wait_then_fail))
    while not (hook.entered.is_set() or request.done()):
        await asyncio.sleep(0.01)

    request.cancel()
    await asyncio.sleep(0)
    hook.release.set()
    with pytest.raises(asyncio.CancelledError):
        await request

    assert "Rename hook failed for 'kb' -> 'kb2'" in caplog.text
    assert "RuntimeError: hook failed" in caplog.text
    assert _written(factory) == []


IN_PROGRESS = "Another operation is in progress; please try again later."


class _KnowledgeBases:
    """Routes over stubbed storage, with a hook that can stop at ``kb -> kb2``.

    Access lookup is real. ``stored`` is the name storage holds now.
    """

    def __init__(self, factory: sessionmaker[Session], stack: ExitStack) -> None:
        self.factory = factory
        self.stored = {"kb", "other"}
        self.hooked: list[tuple[str, str]] = []
        self.first = _BlockingHook()
        self.fail_first = False
        self.deleted: list[str] = []
        access_lookup = kb_module._effective_knowledge_base_user
        facade = _rename_patches(stack)["facade"]
        facade.rename_collection_data = self._move
        for name, value in (
            ("_effective_knowledge_base_user", access_lookup),
            ("notify_knowledge_base_renamed", kb_scope.notify_knowledge_base_renamed),
            ("_delete_requires_global_writable", lambda db, name, user: True),
            ("_perform_kb_collection_delete", self._delete),
        ):
            stack.enter_context(patch.object(kb_module, name, value))
        stack.enter_context(kb_scope.snapshot_knowledge_base_team_hooks())
        kb_scope.set_knowledge_base_team_hooks(renamed=self._hook)

    def _hook(self, db: Session, user_id: int, old: str, new: str) -> None:
        self.hooked.append((old, new))
        if (old, new) == ("kb", "kb2") and not self.first.entered.is_set():
            self.first(db, user_id, old, new)
            if self.fail_first:
                raise RuntimeError("hook failed")

    async def _move(self, *, collection_name: str, new_name: str, **_: Any) -> list:
        self.stored.remove(collection_name)
        self.stored.add(new_name)
        return []

    def _delete(self, name: str, *_: Any, **__: Any) -> MagicMock:
        self.deleted.append(name)
        return MagicMock(status="success", message="ok")

    async def rename(self, old: str, new: str) -> dict[str, Any]:
        with self.factory() as db:
            return await rename_collection_api(
                collection_name=old, new_name=new, _user=_user(admin=False), db=db
            )

    async def start_first(self) -> asyncio.Task[dict[str, Any]]:
        """Start ``kb -> kb2`` and return once its hook is waiting."""
        request = asyncio.create_task(self.rename("kb", "kb2"))
        while not (self.first.entered.is_set() or request.done()):
            await asyncio.sleep(0.01)
        return request

    async def assert_refused(self, old: str, new: str) -> None:
        stored, hooked = set(self.stored), list(self.hooked)
        with pytest.raises(HTTPException) as exc:
            await self.rename(old, new)
        assert (exc.value.status_code, exc.value.detail) == (409, IN_PROGRESS)
        assert (self.stored, self.hooked) == (stored, hooked)


@pytest.fixture
def kbs(factory: sessionmaker[Session]) -> Iterator[_KnowledgeBases]:
    with ExitStack() as stack:
        bases = _KnowledgeBases(factory, stack)
        yield bases
        bases.first.release.set()
    assert kb_module._RENAMING_COLLECTIONS == set()


@pytest.mark.asyncio
async def test_dependent_rename_is_refused_until_the_first_one_ends(
    kbs: _KnowledgeBases,
) -> None:
    first = await kbs.start_first()
    await kbs.assert_refused("kb2", "kb3")

    kbs.first.release.set()
    assert (await first)["status"] == "success"
    assert (await kbs.rename("kb2", "kb3"))["status"] == "success"
    assert kbs.hooked == [("kb", "kb2"), ("kb2", "kb3")]
    assert kbs.stored == {"kb3", "other"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("old", "new"),
    [("kb", "kb3"), ("kb2", "kb3"), ("other", "kb"), ("other", " kb2 ")],
)
async def test_rename_sharing_either_name_is_refused(
    kbs: _KnowledgeBases, old: str, new: str
) -> None:
    first = await kbs.start_first()
    await kbs.assert_refused(old, new)
    # Being refused must not let go of the names the first one still holds.
    await kbs.assert_refused(old, new)
    kbs.first.release.set()
    await first


@pytest.mark.asyncio
async def test_rename_of_other_names_is_not_held_up(kbs: _KnowledgeBases) -> None:
    first = await kbs.start_first()
    assert (await kbs.rename("other", "other2"))["status"] == "success"
    # Ending it must not let go of the names the first one still holds.
    await kbs.assert_refused("kb2", "kb3")
    kbs.first.release.set()
    await first


@pytest.mark.asyncio
async def test_cancelled_rename_holds_its_names_until_the_hook_ends(
    kbs: _KnowledgeBases,
) -> None:
    first = await kbs.start_first()
    first.cancel()
    await asyncio.sleep(0)
    await kbs.assert_refused("kb2", "kb3")

    kbs.first.release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert (await kbs.rename("kb2", "kb3"))["status"] == "success"


@pytest.mark.asyncio
async def test_failed_rename_lets_go_of_its_names(kbs: _KnowledgeBases) -> None:
    kbs.fail_first = True
    first = await kbs.start_first()
    kbs.first.release.set()
    with pytest.raises(HTTPException) as exc:
        await first
    assert exc.value.status_code == 500
    assert (await kbs.rename("kb2", "kb3"))["status"] == "success"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["kb", "kb2"])
async def test_changes_to_either_name_are_refused_during_a_rename(
    kbs: _KnowledgeBases, name: str
) -> None:
    first = await kbs.start_first()
    with kbs.factory() as db:
        # Deletes, imports and settings all look up access this way.
        for action in ("edit", "delete"):
            with pytest.raises(HTTPException) as exc:
                kb_module._effective_knowledge_base_user(
                    db, _user(admin=False), name, action=action
                )
            assert (exc.value.status_code, exc.value.detail) == (409, IN_PROGRESS)
        kb_module._effective_knowledge_base_user(
            db, _user(admin=False), name, action="read"
        )
    kbs.first.release.set()
    await first


@pytest.mark.asyncio
async def test_missing_permission_is_answered_before_a_rename_in_progress(
    kbs: _KnowledgeBases, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = await kbs.start_first()
    monkeypatch.setattr(
        kb_module,
        "resolve_knowledge_base_access",
        lambda db, user_id, name, action: kb_scope.KnowledgeBaseAccess(
            name=name, storage_user_id=7, can_edit=False, can_delete=False
        ),
    )
    with kbs.factory() as db:
        for action in ("edit", "delete"):
            with pytest.raises(HTTPException) as exc:
                kb_module._effective_knowledge_base_user(
                    db, _user(admin=False), "kb", action=action
                )
            assert exc.value.status_code == 403
    kbs.first.release.set()
    await first


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_delete_already_running_stops_when_a_rename_takes_its_name(
    kbs: _KnowledgeBases, monkeypatch: pytest.MonkeyPatch, batch: bool
) -> None:
    """The rename starts after the delete looked up access."""
    started: list[asyncio.Task[dict[str, Any]]] = []

    async def rename_meanwhile(*_: Any) -> None:
        monkeypatch.setattr(kb_module, "_drop_recrawl_schedule_if_idle", AsyncMock())
        started.append(await kbs.start_first())

    monkeypatch.setattr(kb_module, "_drop_recrawl_schedule_if_idle", rename_meanwhile)
    user = _user(admin=False)
    with kbs.factory() as db:
        if batch:
            result = await batch_delete_collections_api(
                body=BatchDeleteCollectionsRequest(collection_names=["kb"]),
                _user=user,
                db=db,
            )
            assert [(f.name, f.error) for f in result.failed] == [("kb", IN_PROGRESS)]
        else:
            with pytest.raises(HTTPException) as exc:
                await delete_collection_api(collection_name="kb", _user=user, db=db)
            assert (exc.value.status_code, exc.value.detail) == (409, IN_PROGRESS)
    assert kbs.deleted == []
    kbs.first.release.set()
    await started[0]
