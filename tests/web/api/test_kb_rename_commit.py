"""The last database step of a knowledge base rename: hook, then commit.

It runs in a worker thread on a session of its own, and the rename holds both
names until that step has ended. Requests that change either name wait for it.
The database is a SQLite file, so the request session and the worker's session
are separate connections and each sees only what the other committed.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

import xagent.web.api.kb as kb_module
from tests.web.api.test_kb_reject_during_ingest import _rename_patches, _user
from xagent.web.api.kb import (
    BatchDeleteCollectionsRequest,
    batch_delete_collections_api,
    delete_collection_api,
    kb_router,
    rename_collection_api,
    save_collection_config,
)
from xagent.web.auth_dependencies import get_current_user
from xagent.web.models.background_job import BackgroundJob
from xagent.web.models.database import get_db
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
    still_held = set(kb_module._COLLECTIONS_IN_USE)
    # One leaked name must fail its own test, not block the ones after it.
    kb_module._COLLECTIONS_IN_USE.clear()
    assert still_held == set()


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
        async with asyncio.timeout(GIVE_UP_SECONDS):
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
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            raise RuntimeError("commit failed off the event loop") from None
        raise RuntimeError("commit failed on the event loop")

    event.listen(db, "before_commit", refuse)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hook", "status", "detail"),
    [
        (_hook_fails, 500, "hook failed"),
        (_hook_rejects, 400, "Data format error: hook rejected"),
        (_commit_fails, 500, "commit failed off the event loop"),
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


def _user_with_id(user_id: int) -> Any:
    user = _user(admin=False)
    user.id = user_id
    return user


OWNER = _user_with_id(1)
STRANGER = _user_with_id(99)
DONE = ("success", None)


class _KnowledgeBases:
    """Routes over stubbed storage, with a hook that can stop at ``kb -> kb2``.

    Access checks are real. ``stored`` holds the names storage has now, all of
    them owned by ``OWNER``.
    """

    def __init__(self, factory: sessionmaker[Session], stack: ExitStack) -> None:
        self.factory = factory
        self.stack = stack
        self.stored = {"kb", "other"}
        self.hooked: list[tuple[str, str]] = []
        self.first = _BlockingHook()
        self.fail_first = False
        self.deleted: list[str] = []
        real = {
            name: getattr(kb_module, name)
            for name in ("_effective_knowledge_base_user", "_ensure_collection_access")
        }
        facade = _rename_patches(stack)["facade"]
        facade.rename_collection_data = self._move
        for name, value in {
            **real,
            "_list_collections_with_retry": self._list,
            "notify_knowledge_base_renamed": kb_scope.notify_knowledge_base_renamed,
            "_delete_requires_global_writable": self._is_stored_for,
            "_perform_kb_collection_delete": self._delete,
        }.items():
            self.patch(name, value)
        stack.enter_context(kb_scope.snapshot_knowledge_base_team_hooks())
        kb_scope.set_knowledge_base_team_hooks(renamed=self._hook)

    def patch(self, name: str, value: Any) -> None:
        """Replace a name in the module; undone before the stubs under it."""
        self.stack.enter_context(patch.object(kb_module, name, value))

    def _hook(self, db: Session, user_id: int, old: str, new: str) -> None:
        self.hooked.append((old, new))
        if (old, new) == ("kb", "kb2") and not self.first.entered.is_set():
            self.first(db, user_id, old, new)
            if self.fail_first:
                raise RuntimeError("hook failed")

    async def _list(
        self, *, user_id: int | None = None, is_admin: bool = False, stage: str = ""
    ) -> SimpleNamespace:
        await asyncio.sleep(0)
        names = self.stored if is_admin or user_id == OWNER.id else set()
        return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in names])

    def _is_stored_for(self, db: Session, name: str, user: Any) -> bool:
        return user.id == OWNER.id and name in self.stored

    async def _move(self, *, collection_name: str, new_name: str, **_: Any) -> list:
        self.stored.remove(collection_name)
        self.stored.add(new_name)
        return []

    def _delete(self, name: str, user_id: int, *_: Any, **__: Any) -> MagicMock:
        if user_id == OWNER.id and name in self.stored:
            self.stored.remove(name)
            self.deleted.append(name)
        return MagicMock(status="success", message="ok")

    def schedules(self) -> list[str]:
        with self.factory() as db:
            return [row.collection for row in db.query(KBWebRecrawlSchedule)]

    async def answer(self, route: Callable[..., Any], user: Any, **kwargs: Any) -> Any:
        """Call ``route`` and return what its caller sees."""
        with self.factory() as db:
            try:
                async with asyncio.timeout(GIVE_UP_SECONDS):
                    result = await route(_user=user, db=db, **kwargs)
            except HTTPException as exc:
                return exc.status_code, exc.detail
        status = result["status"] if isinstance(result, dict) else result.status
        return status, None

    def rename(self, old: str, new: str, user: Any = OWNER) -> asyncio.Task[Any]:
        return asyncio.create_task(
            self.answer(rename_collection_api, user, collection_name=old, new_name=new)
        )

    def delete(self, name: str, *, batch: bool, user: Any = OWNER) -> asyncio.Task[Any]:
        if not batch:
            return asyncio.create_task(
                self.answer(delete_collection_api, user, collection_name=name)
            )

        async def one_item_batch(**kwargs: Any) -> Any:
            result = await batch_delete_collections_api(
                body=BatchDeleteCollectionsRequest(collection_names=[name]), **kwargs
            )
            assert result.failed == []
            return MagicMock(status="success")

        return asyncio.create_task(self.answer(one_item_batch, user))

    async def start_first(self) -> asyncio.Task[Any]:
        """Start ``kb -> kb2`` and return once its hook is waiting."""
        request = self.rename("kb", "kb2")
        while not (self.first.entered.is_set() or request.done()):
            await asyncio.sleep(0.01)
        assert not request.done()
        return request


def _schedule(name: str) -> KBWebRecrawlSchedule:
    return KBWebRecrawlSchedule(
        collection=name, storage_user_id=OWNER.id, crawl_config={}, ingestion_config={}
    )


async def _settle() -> None:
    """Let every request that can go on reach its end or a wait."""
    await asyncio.sleep(0.05)


@pytest.fixture
def kbs(factory: sessionmaker[Session]) -> Iterator[_KnowledgeBases]:
    with ExitStack() as stack:
        bases = _KnowledgeBases(factory, stack)
        yield bases
        bases.first.release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("old", "new", "status", "stored"),
    [
        ("kb2", "kb3", "success", {"kb3", "other"}),
        ("kb", "kb3", 403, {"kb2", "other"}),
        ("other", "kb", "success", {"kb", "kb2"}),
        ("other", " kb2 ", 409, {"kb2", "other"}),
    ],
)
async def test_overlapping_rename_waits_and_answers_as_if_it_came_second(
    kbs: _KnowledgeBases, old: str, new: str, status: Any, stored: set[str]
) -> None:
    first = await kbs.start_first()
    second = kbs.rename(old, new)
    await _settle()
    assert not second.done()
    assert (kbs.stored, kbs.hooked) == ({"kb2", "other"}, [("kb", "kb2")])

    kbs.first.release.set()
    assert await first == DONE
    assert (await second)[0] == status
    assert kbs.stored == stored


@pytest.mark.asyncio
async def test_rename_of_other_names_is_not_held_up(kbs: _KnowledgeBases) -> None:
    first = await kbs.start_first()
    assert await kbs.rename("other", "other2") == DONE
    # Ending it must not let go of the names the first one still holds.
    second = kbs.rename("kb2", "kb3")
    await _settle()
    assert not second.done()
    kbs.first.release.set()
    assert await first == await second == DONE


@pytest.mark.asyncio
async def test_waiting_holders_go_one_at_a_time(
    factory: sessionmaker[Session],
) -> None:
    running: list[int] = []
    most: list[int] = []

    async def hold(number: int, *names: str) -> None:
        with factory() as db:
            async with kb_module._exclusive_collections(db, *names):
                running.append(number)
                await asyncio.sleep(0.01)
                most.append(len(running))
                running.remove(number)

    async with asyncio.timeout(GIVE_UP_SECONDS):
        await asyncio.gather(
            hold(1, "kb", "kb2"), hold(2, "kb2", "kb"), hold(3, "kb"), hold(4, "kb")
        )
    assert most == [1, 1, 1, 1]


@pytest.mark.asyncio
async def test_rename_looks_up_access_again_once_it_holds_the_names(
    kbs: _KnowledgeBases,
) -> None:
    """Another rename or delete may have ended since the first lookup."""
    held: list[set[str]] = []
    lookup = kb_module._effective_knowledge_base_user

    def record(*args: Any, **kwargs: Any) -> Any:
        held.append(set(kb_module._COLLECTIONS_IN_USE))
        return lookup(*args, **kwargs)

    kbs.patch("_effective_knowledge_base_user", record)
    assert await kbs.rename("other", "other2") == DONE
    assert held == [set(), {"other", "other2"}]


@pytest.mark.asyncio
async def test_giving_up_the_wait_leaves_the_names_held(kbs: _KnowledgeBases) -> None:
    first = await kbs.start_first()
    given_up = kbs.rename("other", "kb")
    await _settle()
    given_up.cancel()
    with pytest.raises(asyncio.CancelledError):
        await given_up
    second = kbs.rename("other", "kb")
    await _settle()
    assert not second.done()
    kbs.first.release.set()
    assert await first == await second == DONE


@pytest.mark.asyncio
async def test_cancelled_rename_holds_its_names_until_the_hook_ends(
    kbs: _KnowledgeBases,
) -> None:
    first = await kbs.start_first()
    first.cancel()
    second = kbs.rename("kb2", "kb3")
    await _settle()
    assert not second.done()

    kbs.first.release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert await second == DONE
    assert kbs.hooked == [("kb", "kb2"), ("kb2", "kb3")]


@pytest.mark.asyncio
async def test_failed_rename_lets_go_of_its_names(kbs: _KnowledgeBases) -> None:
    kbs.fail_first = True
    first = await kbs.start_first()
    second = kbs.rename("kb2", "kb3")
    kbs.first.release.set()
    assert (await first)[0] == 500
    assert await second == DONE


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(
    ("name", "deleted"), [("kb", []), ("kb2", ["kb2"])], ids=["old", "new"]
)
async def test_delete_waits_for_a_rename(
    kbs: _KnowledgeBases, name: str, deleted: list[str], batch: bool
) -> None:
    first = await kbs.start_first()
    delete = kbs.delete(name, batch=batch)
    await _settle()
    assert not delete.done()
    assert kbs.deleted == []
    kbs.first.release.set()
    assert await first == await delete == DONE
    assert kbs.deleted == deleted


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_rename_waits_for_a_delete_that_dropped_the_schedule(
    kbs: _KnowledgeBases, batch: bool
) -> None:
    """The schedule row is gone for good, so the delete must not be refused."""
    with kbs.factory() as db:
        db.add(_schedule("kb"))
        db.commit()
    dropped, go_on = asyncio.Event(), asyncio.Event()
    drop = kb_module._drop_recrawl_schedule_if_idle

    async def drop_then_stop(*args: Any) -> None:
        await drop(*args)
        dropped.set()
        await go_on.wait()

    kbs.patch("_drop_recrawl_schedule_if_idle", drop_then_stop)
    delete = kbs.delete("kb", batch=batch)
    await dropped.wait()
    assert kbs.schedules() == []
    as_target = kbs.rename("other", "kb")
    await _settle()
    assert not as_target.done()

    kbs.patch("_drop_recrawl_schedule_if_idle", drop)
    go_on.set()
    assert await delete == DONE
    assert kbs.deleted == ["kb"]
    assert await as_target == DONE
    assert kbs.stored == {"kb"}


@pytest.mark.asyncio
async def test_failed_delete_ends_its_transaction_before_the_next_one_starts(
    kbs: _KnowledgeBases,
) -> None:
    """Both run the delete hook on the event loop, so it must not find a lock."""
    sessions: list[Session] = []
    still_open: list[bool] = []

    def hook(db: Session, user_id: int, name: str) -> None:
        still_open.extend(other.in_transaction() for other in sessions)
        sessions.append(db)
        db.query(BackgroundJob).count()

    async def yield_once(*_: Any) -> None:
        await asyncio.sleep(0.01)

    def fail_once(*_: Any, **__: Any) -> MagicMock:
        if len(sessions) == 1:
            raise HTTPException(status_code=500, detail="storage failed")
        return MagicMock(status="success", message="ok")

    kbs.patch("notify_knowledge_base_deleted", hook)
    kbs.patch("_drop_recrawl_schedule_if_idle", yield_once)
    kbs.patch("_perform_kb_collection_delete", fail_once)

    async def delete_then_close_later() -> None:
        # FastAPI closes the request session in a thread, after the route.
        with kbs.factory() as db:
            with pytest.raises(HTTPException):
                await delete_collection_api(collection_name="kb", _user=OWNER, db=db)
            await _settle()

    first = asyncio.create_task(delete_then_close_later())
    await asyncio.sleep(0)
    second = kbs.delete("kb", batch=False)
    await first
    assert await second == DONE
    assert still_open == [False]


@pytest.mark.asyncio
async def test_waiting_request_gives_its_connection_back(
    kbs: _KnowledgeBases,
) -> None:
    first = await kbs.start_first()
    with kbs.factory() as db:
        db.query(BackgroundJob).count()
        assert db.in_transaction()
        waiting = asyncio.create_task(
            delete_collection_api(collection_name="kb2", _user=OWNER, db=db)
        )
        await _settle()
        assert not waiting.done()
        assert not db.in_transaction()
        kbs.first.release.set()
        async with asyncio.timeout(GIVE_UP_SECONDS):
            await waiting
    await first


@pytest.mark.asyncio
async def test_more_waiting_requests_than_connections_all_finish(
    kbs: _KnowledgeBases, tmp_path: Path
) -> None:
    engine = create_engine(
        f"sqlite:///{tmp_path / 'rename.db'}",
        connect_args={"check_same_thread": False},
        pool_size=2,
        max_overflow=0,
        pool_timeout=1,
    )
    kbs.factory.configure(bind=engine)
    lookup = kb_module._effective_knowledge_base_user

    def lookup_with_query(db: Session, *args: Any, **kwargs: Any) -> Any:
        db.query(BackgroundJob).count()  # Takes a connection on the event loop.
        return lookup(db, *args, **kwargs)

    kbs.patch("_effective_knowledge_base_user", lookup_with_query)
    try:
        first = await kbs.start_first()
        waiting = [
            asyncio.create_task(
                kbs.answer(
                    save_collection_config,
                    STRANGER,
                    collection="kb2",
                    config=kb_module.IngestionConfig(),
                )
            )
            for _ in range(6)
        ]
        await _settle()
        assert not any(request.done() for request in waiting)
        kbs.first.release.set()
        answers = await asyncio.gather(*waiting)
        assert [status for status, _ in answers] == [403] * 6
        assert await first == DONE
    finally:
        engine.dispose()


@pytest.mark.asyncio
async def test_another_account_gets_the_same_answer_as_for_a_missing_name(
    kbs: _KnowledgeBases,
) -> None:
    async def answers(name: str) -> list[Any]:
        config = kb_module.IngestionConfig()
        found = [
            await asyncio.create_task(
                kbs.answer(
                    save_collection_config, STRANGER, collection=name, config=config
                )
            ),
            await kbs.rename(name, "mine", STRANGER),
            await kbs.delete(name, batch=False, user=STRANGER),
            await kbs.delete(name, batch=True, user=STRANGER),
        ]
        return [(status, str(detail).replace(name, "")) for status, detail in found]

    missing = await answers("missing")
    first = await kbs.start_first()
    for_old = asyncio.create_task(answers("kb"))
    for_new = asyncio.create_task(answers("kb2"))
    await _settle()
    kbs.first.release.set()
    assert await for_old == await for_new == missing
    assert [status for status, _ in missing] == [403, 403, "success", "success"]
    assert await first == DONE
    assert kbs.stored == {"kb2", "other"}


@pytest.mark.asyncio
async def test_rename_without_access_does_not_hold_the_names(
    kbs: _KnowledgeBases,
) -> None:
    checking, go_on = asyncio.Event(), asyncio.Event()
    check = kb_module._ensure_collection_access

    async def slow_for_stranger(name: str, user: Any, **kwargs: Any) -> None:
        if user.id == STRANGER.id:
            checking.set()
            await go_on.wait()
        await check(name, user, **kwargs)

    kbs.patch("_ensure_collection_access", slow_for_stranger)
    denied = kbs.rename("kb", "other", STRANGER)
    await checking.wait()
    async with asyncio.timeout(GIVE_UP_SECONDS):
        assert await kbs.delete("kb", batch=False) == DONE
        assert await kbs.delete("other", batch=False) == DONE
    assert not denied.done()
    go_on.set()
    assert (await denied)[0] == 403


_FILE = {"file": ("a.txt", b"text", "text/plain")}
_WEB = {"collection": "kb", "start_url": "https://example.com"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path", "request_body"),
    [
        ("POST", "/collections/kb/config", {"json": {}}),
        ("PATCH", "/collections/kb/rerank-model", {"json": {"rerank_model_id": "m"}}),
        ("GET", "/collections/kb/recrawl-schedule", {}),
        ("PUT", "/collections/kb/recrawl-schedule", {"json": {"frequency": "off"}}),
        ("DELETE", "/collections/kb/documents/a.txt", {}),
        ("POST", "/ingest", {"data": {"collection": "kb"}, "files": _FILE}),
        ("POST", "/ingest/jobs", {"data": {"collection": "kb"}, "files": _FILE}),
        ("POST", "/ingest-web", {"data": _WEB}),
        ("POST", "/ingest-web/jobs", {"data": _WEB}),
        (
            "POST",
            "/ingest-cloud",
            {
                "json": {
                    "collection": "kb",
                    "files": [{"provider": "p", "fileId": "1", "fileName": "a.txt"}],
                }
            },
        ),
    ],
)
async def test_changes_look_up_access_only_after_a_rename(
    factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    request_body: dict[str, Any],
) -> None:
    looked_up: list[str] = []

    def lookup(db: Session, user: Any, name: str, *, action: str) -> Any:
        looked_up.append(name)
        raise HTTPException(status_code=418)

    monkeypatch.setattr(kb_module, "_effective_knowledge_base_user", lookup)
    monkeypatch.setattr(kb_module, "_enforce_storage_gate", lambda *_: None)
    app = FastAPI()
    app.include_router(kb_router)
    app.dependency_overrides[get_current_user] = lambda: OWNER
    app.dependency_overrides[get_db] = lambda: MagicMock()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with factory() as db:
            async with kb_module._exclusive_collections(db, "kb", "kb2"):
                request = asyncio.create_task(
                    client.request(method, f"/api/kb{path}", **request_body)
                )
                await _settle()
                assert not request.done(), (await request).text
                assert looked_up == []
        async with asyncio.timeout(GIVE_UP_SECONDS):
            assert (await request).status_code == 418
    assert looked_up == ["kb"]
