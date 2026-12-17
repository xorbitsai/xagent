"""The last database step of a knowledge base rename: hook, then commit.

It runs in a worker thread on a session of its own. The database is a SQLite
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
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

import xagent.web.api.kb as kb_module
from tests.web.api.test_kb_reject_during_ingest import _rename_patches, _user
from xagent.web.api.kb import rename_collection_api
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
async def test_hook_or_commit_failure_fails_the_request(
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
