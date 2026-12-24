"""The last database step of a knowledge base rename: hook, then commit.

It runs on the rename hook's own thread, on a session of its own, and the
rename holds both names until that step has ended. Renames and deletes of either
name wait for it, and so does a request that reaches the name guard while the
names are held; one that passed the guard before the names were taken is not
ordered with the rename.
The database is a SQLite file, so the request session and the worker's session
are separate connections and each sees only what the other committed.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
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
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

import xagent.web.api.kb as kb_module
from tests.web.api.test_kb_reject_during_ingest import _rename_patches, _user
from xagent.core.tools.core.RAG_tools.management import write_leases
from xagent.web.api.kb import (
    BatchDeleteCollectionsRequest,
    RecrawlScheduleUpdate,
    batch_delete_collections_api,
    delete_collection_api,
    get_recrawl_schedule_api,
    kb_router,
    put_recrawl_schedule_api,
    rename_collection_api,
    save_collection_config,
)
from xagent.web.auth_dependencies import get_current_user
from xagent.web.models.background_job import BackgroundJob
from xagent.web.models.database import get_db
from xagent.web.models.kb_web_recrawl_schedule import KBWebRecrawlSchedule
from xagent.web.models.user import User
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
        self.fail_delete = False
        self.deleted: list[str] = []
        # The storage account each storage call acted for.
        self.moved_for: list[int] = []
        self.deleted_for: list[int] = []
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

    async def _move(
        self, *, collection_name: str, new_name: str, user_id: int, **_: Any
    ) -> list:
        self.moved_for.append(user_id)
        self.stored.remove(collection_name)
        self.stored.add(new_name)
        return []

    def _delete(self, name: str, user_id: int, *_: Any, **__: Any) -> MagicMock:
        self.deleted_for.append(user_id)
        if self.fail_delete:
            return MagicMock(status="error", message="storage failed")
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


async def _wind_down(
    tasks: list[asyncio.Task[Any]], *releases: threading.Event | asyncio.Event
) -> None:
    """Let go of what a test holds stopped and end the tasks it started.

    Runs when a test fails too, so nothing is left waiting on a hook. A task
    that has not ended within ``GIVE_UP_SECONDS`` is cancelled and logged,
    never raised: the failure that brought the test here stays the one shown.
    """
    for release in releases:
        release.set()
    pending = [task for task in tasks if not task.done()]
    if pending:
        _, stuck = await asyncio.wait(pending, timeout=GIVE_UP_SECONDS)
        for task in stuck:
            logging.getLogger(__name__).warning("cancelling a task left over: %r", task)
            task.cancel()
    for task in tasks:
        if task.done() and not task.cancelled():
            task.exception()


async def _settle() -> None:
    """Give a thread that closes a request session after its route time to run.

    Nothing that asserts a request is waiting uses this: that is ``_Arrivals``.
    """
    await asyncio.sleep(0.05)


class _Arrivals:
    """Counts requests that reached the name guard while a name was held.

    ``reached`` returns once that many have, and each is by then waiting on the
    name: nothing between the count and the wait gives up the event loop.
    ``passed`` lists those whose wait has since returned.
    """

    def __init__(self, patch: Callable[[str, Any], None]) -> None:
        self.names: list[tuple[str, ...]] = []
        self.passed: list[tuple[str, ...]] = []
        self._changed = asyncio.Event()
        wait = kb_module._wait_until_free

        async def arrive(db: Session, names: tuple[str, ...]) -> bool:
            if not any(name in kb_module._COLLECTIONS_IN_USE for name in names):
                return await wait(db, names)
            self.names.append(names)
            self._changed.set()
            waited = await wait(db, names)
            self.passed.append(names)
            return waited

        patch("_wait_until_free", arrive)

    def assert_held(self) -> None:
        """Assert that no request has yet passed the name guard."""
        assert self.passed == [], f"requests passed the name guard: {self.passed}"

    async def reached(self, count: int) -> None:
        async with asyncio.timeout(GIVE_UP_SECONDS):
            while len(self.names) < count:
                self._changed.clear()
                await self._changed.wait()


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
    arrivals = _Arrivals(kbs.patch)
    first = await kbs.start_first()
    second = kbs.rename(old, new)
    await arrivals.reached(1)
    arrivals.assert_held()
    assert not second.done()
    assert (kbs.stored, kbs.hooked) == ({"kb2", "other"}, [("kb", "kb2")])

    kbs.first.release.set()
    assert await first == DONE
    assert (await second)[0] == status
    assert arrivals.passed == arrivals.names
    assert kbs.stored == stored


@pytest.mark.asyncio
async def test_rename_of_other_names_is_not_held_up(kbs: _KnowledgeBases) -> None:
    """The first rename stops in its storage step, after it dropped its
    schedule and before its hook: a rename of other names would otherwise queue
    for the hook's one thread, or, on SQLite, for the whole database's write
    lock if the first one's transaction were still open."""
    kbs.first.release.set()
    stopped, go_on = asyncio.Event(), asyncio.Event()
    facade = kb_module._get_api_compatibility_facade()
    move = facade.rename_collection_data

    async def stop_the_first(*, collection_name: str, **kwargs: Any) -> list:
        if collection_name == "kb":
            stopped.set()
            await go_on.wait()
        return await move(collection_name=collection_name, **kwargs)

    facade.rename_collection_data = stop_the_first
    arrivals = _Arrivals(kbs.patch)
    started: list[asyncio.Task[Any]] = []
    try:
        first = kbs.rename("kb", "kb2")
        started.append(first)
        async with asyncio.timeout(GIVE_UP_SECONDS):
            await stopped.wait()
        assert await kbs.rename("other", "other2") == DONE
        assert arrivals.names == []
        # Ending it must not let go of the names the first one still holds.
        second = kbs.rename("kb2", "kb3")
        started.append(second)
        await arrivals.reached(1)
        arrivals.assert_held()
        assert not second.done()
        go_on.set()
        assert await first == await second == DONE
    finally:
        await _wind_down(started, go_on)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "partial_success", "error", "raises"])
async def test_batch_delete_item_ends_its_transaction_before_its_lease_release(
    kbs: _KnowledgeBases, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """A batch item stops while its admission scope stops the lease heartbeat,
    after it dropped the schedule: a rename of other names writes meanwhile,
    which on SQLite would wait for the whole database's write lock if the
    item's transaction were still open, whether the item succeeded, left files
    behind, reported an error or raised."""
    with kbs.factory() as db:
        db.add(_schedule("kb"))
        db.commit()
    kbs.fail_delete = outcome == "error"
    if outcome == "partial_success":
        kbs.patch(
            "_perform_kb_collection_delete",
            MagicMock(return_value=MagicMock(status=outcome, message="files kept")),
        )
    if outcome == "raises":
        kbs.patch(
            "_perform_kb_collection_delete",
            MagicMock(side_effect=HTTPException(500, "storage failed")),
        )
    stopped, go_on = threading.Event(), threading.Event()
    stop = write_leases.LeaseSet.stop

    def stop_the_first(lease_set: write_leases.LeaseSet) -> list[str]:
        if not stopped.is_set():
            stopped.set()
            go_on.wait(GIVE_UP_SECONDS)
        return stop(lease_set)

    async def delete_kb() -> Any:
        with kbs.factory() as db:
            return await batch_delete_collections_api(
                body=BatchDeleteCollectionsRequest(collection_names=["kb"]),
                _user=OWNER,
                db=db,
            )

    monkeypatch.setattr(write_leases.LeaseSet, "stop", stop_the_first)
    started: list[asyncio.Task[Any]] = []
    try:
        batch = asyncio.create_task(delete_kb())
        started.append(batch)
        async with asyncio.timeout(GIVE_UP_SECONDS):
            while not stopped.is_set():
                await asyncio.sleep(0.01)
        assert await kbs.rename("other", "other2") == DONE
        go_on.set()
        answer = await batch
    finally:
        await _wind_down(started, go_on)
    if outcome in ("success", "partial_success"):
        assert (answer.deleted, answer.failed) == (["kb"], [])
        assert kbs.schedules() == []
    else:
        assert answer.deleted == []
        assert [item.error for item in answer.failed] == ["storage failed"]
        assert kbs.schedules() == ["kb"]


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
async def test_giving_up_the_wait_leaves_the_names_held(kbs: _KnowledgeBases) -> None:
    arrivals = _Arrivals(kbs.patch)
    first = await kbs.start_first()
    given_up = kbs.rename("other", "kb")
    await arrivals.reached(1)
    given_up.cancel()
    with pytest.raises(asyncio.CancelledError):
        await given_up
    second = kbs.rename("other", "kb")
    await arrivals.reached(2)
    arrivals.assert_held()
    assert not second.done()
    kbs.first.release.set()
    assert await first == await second == DONE


@pytest.mark.asyncio
async def test_cancelled_rename_holds_its_names_until_the_hook_ends(
    kbs: _KnowledgeBases,
) -> None:
    arrivals = _Arrivals(kbs.patch)
    first = await kbs.start_first()
    first.cancel()
    second = kbs.rename("kb2", "kb3")
    await arrivals.reached(1)
    arrivals.assert_held()
    assert not second.done()

    kbs.first.release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert await second == DONE
    assert kbs.hooked == [("kb", "kb2"), ("kb2", "kb3")]


@pytest.mark.asyncio
async def test_rename_refused_by_its_directory_step_keeps_the_schedule(
    kbs: _KnowledgeBases,
) -> None:
    """The directory step fails before it commits, as when another process holds
    the directory: the schedule's removal is rolled back with the request."""
    with kbs.factory() as db:
        db.add(_schedule("other"))
        db.commit()
    busy = "Another operation is in progress; please try again later."
    storage = MagicMock(return_value=MagicMock(status="failed", error=busy))
    kbs.patch("rename_collection_storage", storage)
    kbs.patch(
        "_resolve_collection_mutation_scope",
        MagicMock(
            return_value=SimpleNamespace(
                owner_user_ids={OWNER.id}, file_ids_by_owner={}
            )
        ),
    )

    assert await kbs.rename("other", "other2") == (409, busy)

    storage.assert_called_once()
    assert kbs.schedules() == ["other"]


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
    arrivals = _Arrivals(kbs.patch)
    first = await kbs.start_first()
    delete = kbs.delete(name, batch=batch)
    await arrivals.reached(1)
    arrivals.assert_held()
    assert not delete.done()
    assert kbs.deleted == []
    kbs.first.release.set()
    assert await first == await delete == DONE
    assert kbs.deleted == deleted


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
    arrivals = _Arrivals(kbs.patch)
    first = await kbs.start_first()
    with kbs.factory() as db:
        db.query(BackgroundJob).count()
        assert db.in_transaction()
        waiting = asyncio.create_task(
            delete_collection_api(collection_name="kb2", _user=OWNER, db=db)
        )
        await arrivals.reached(1)
        arrivals.assert_held()
        assert not waiting.done()
        assert not db.in_transaction()
        kbs.first.release.set()
        async with asyncio.timeout(GIVE_UP_SECONDS):
            await waiting
    await first


@pytest.mark.asyncio
async def test_waiting_request_that_may_have_written_keeps_its_connection_and_says_so(
    kbs: _KnowledgeBases, caplog: pytest.LogCaptureFixture
) -> None:
    arrivals = _Arrivals(kbs.patch)
    first = await kbs.start_first()
    with kbs.factory() as db:
        db.execute(text("SELECT 1"))
        waiting = asyncio.create_task(
            delete_collection_api(collection_name="kb2", _user=OWNER, db=db)
        )
        await arrivals.reached(1)
        assert db.in_transaction()
        assert "Waiting for kb2 while holding a database connection" in caplog.text
        kbs.first.release.set()
        async with asyncio.timeout(GIVE_UP_SECONDS):
            await waiting
    await first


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
    arrivals = _Arrivals(kbs.patch)
    first = await kbs.start_first()
    for_old = asyncio.create_task(answers("kb"))
    for_new = asyncio.create_task(answers("kb2"))
    await arrivals.reached(2)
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
    async with asyncio.timeout(GIVE_UP_SECONDS):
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
    arrivals = _Arrivals(
        lambda name, value: monkeypatch.setattr(kb_module, name, value)
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with factory() as db:
            async with kb_module._exclusive_collections(db, "kb", "kb2"):
                request = asyncio.create_task(
                    client.request(method, f"/api/kb{path}", **request_body)
                )
                await arrivals.reached(1)
                arrivals.assert_held()
                assert not request.done(), (await request).text
                assert looked_up == []
        async with asyncio.timeout(GIVE_UP_SECONDS):
            assert (await request).status_code == 418
    assert looked_up == ["kb"]


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_rename_reaches_the_guard_of_a_delete_that_dropped_the_schedule(
    kbs: _KnowledgeBases, batch: bool
) -> None:
    """The delete has dropped the schedule row in its transaction, so a rename
    to its name waits for it and the delete must not be refused."""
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
    arrivals = _Arrivals(kbs.patch)
    delete = kbs.delete("kb", batch=batch)
    async with asyncio.timeout(GIVE_UP_SECONDS):
        await dropped.wait()
    as_target = kbs.rename("other", "kb")
    await arrivals.reached(1)
    assert arrivals.names == [("other", "kb")]
    arrivals.assert_held()

    kbs.patch("_drop_recrawl_schedule_if_idle", drop)
    go_on.set()
    assert await delete == DONE
    assert kbs.deleted == ["kb"]
    assert kbs.schedules() == []
    assert await as_target == DONE
    assert kbs.stored == {"kb"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("changed", "answer", "hooked", "moved_for"),
    [
        # The lookup made after the wait refuses.
        (
            kb_scope.KnowledgeBaseAccess(
                name="other", storage_user_id=OWNER.id, can_edit=False
            ),
            403,
            [],
            [],
        ),
        # The rename goes on in the storage scope found after the wait: both
        # the storage move and the hook act for that account.
        (
            kb_scope.KnowledgeBaseAccess(name="other", storage_user_id=42),
            DONE[0],
            [(42, "other", "kb3")],
            [42],
        ),
    ],
    ids=["revoked", "moved"],
)
async def test_rename_uses_the_access_looked_up_after_its_wait(
    kbs: _KnowledgeBases,
    changed: Any,
    answer: Any,
    hooked: list[Any],
    moved_for: list[int],
) -> None:
    """Access changed while the rename waits for its target name."""
    now: list[Any] = [None]
    renamed: list[tuple[int, str, str]] = []

    def access(db: Any, user_id: int, name: str, action: str) -> Any:
        return now[0] if name == "other" else None

    def hook(db: Session, user_id: int, old: str, new: str) -> None:
        renamed.append((user_id, old, new))

    async def every_name(**_: Any) -> SimpleNamespace:
        return SimpleNamespace(
            collections=[SimpleNamespace(name=n) for n in kbs.stored]
        )

    kbs.patch("_list_collections_with_retry", every_name)
    kb_scope.set_knowledge_base_team_hooks(renamed=hook, access=access)
    arrivals = _Arrivals(kbs.patch)
    release = asyncio.Event()

    async def hold_target() -> None:
        with kbs.factory() as db:
            async with kb_module._exclusive_collections(db, "kb3"):
                await release.wait()

    holder = asyncio.create_task(hold_target())
    await asyncio.sleep(0)
    rename = kbs.rename("other", "kb3")
    await arrivals.reached(1)
    assert arrivals.names == [("other", "kb3")]
    now[0] = changed
    release.set()
    await holder
    assert (await rename)[0] == answer
    assert renamed == hooked
    assert kbs.moved_for == moved_for


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("changed", ["revoked", "moved"])
async def test_delete_uses_the_access_looked_up_after_its_wait(
    kbs: _KnowledgeBases, batch: bool, changed: str
) -> None:
    """Access changed while the delete waits for the name it asked about."""
    now: list[Any] = [None]
    notified: list[tuple[int, str]] = []

    def access(db: Any, user_id: int, name: str, action: str) -> Any:
        return now[0]

    def notify(db: Any, storage_user_id: int, name: str) -> None:
        notified.append((storage_user_id, name))

    kbs.patch("notify_knowledge_base_deleted", notify)
    kb_scope.set_knowledge_base_team_hooks(renamed=kbs._hook, access=access)
    arrivals = _Arrivals(kbs.patch)
    release = asyncio.Event()

    async def hold_name() -> None:
        with kbs.factory() as db:
            async with kb_module._exclusive_collections(db, "kb"):
                await release.wait()

    async def delete() -> tuple[Any, str]:
        """The status and detail the caller sees."""
        with kbs.factory() as db:
            if not batch:
                try:
                    result = await delete_collection_api(
                        collection_name="kb", _user=OWNER, db=db
                    )
                except HTTPException as exc:
                    return exc.status_code, str(exc.detail)
                return result.status, ""
            answer = await batch_delete_collections_api(
                body=BatchDeleteCollectionsRequest(collection_names=["kb"]),
                _user=OWNER,
                db=db,
            )
            if answer.failed:
                return "failed", answer.failed[0].error
            return "success", ""

    holder = asyncio.create_task(hold_name())
    await asyncio.sleep(0)
    request = asyncio.create_task(delete())
    await arrivals.reached(1)
    assert arrivals.names == [("kb",)]
    if changed == "revoked":
        now[0] = kb_scope.KnowledgeBaseAccess(
            name="kb", storage_user_id=OWNER.id, can_delete=False
        )
    else:
        now[0] = kb_scope.KnowledgeBaseAccess(name="kb", storage_user_id=42)
    release.set()
    async with asyncio.timeout(GIVE_UP_SECONDS):
        await holder
        status, detail = await request
    if changed == "revoked":
        assert status == ("failed" if batch else 403)
        assert "permission to delete" in detail
        assert notified == []
        assert kbs.deleted_for == []
    else:
        assert status == "success"
        assert notified == [(42, "kb")]
        assert kbs.deleted_for == [42]


@pytest.mark.asyncio
async def test_woken_holders_check_out_a_connection_once_each(
    factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of the holders woken together, only the one that takes the names
    checks a connection out; the others wait again without one."""
    regained: list[int] = []
    regain = kb_module.regain_db_connection

    async def count(db: Session) -> None:
        regained.append(id(db))
        await regain(db)

    monkeypatch.setattr(kb_module, "regain_db_connection", count)
    arrivals = _Arrivals(
        lambda name, value: monkeypatch.setattr(kb_module, name, value)
    )
    release = asyncio.Event()

    async def first() -> None:
        with factory() as db:
            async with kb_module._exclusive_collections(db, "kb"):
                await release.wait()

    async def later() -> None:
        with factory() as db:
            db.query(BackgroundJob).count()
            async with kb_module._exclusive_collections(db, "kb"):
                db.query(BackgroundJob).count()
                await asyncio.sleep(0.01)

    holder = asyncio.create_task(first())
    await asyncio.sleep(0)
    waiting = [asyncio.create_task(later()) for _ in range(4)]
    await arrivals.reached(4)
    release.set()
    async with asyncio.timeout(GIVE_UP_SECONDS):
        await asyncio.gather(holder, *waiting)
    assert len(regained) == 4


@pytest.mark.asyncio
async def test_woken_requests_leave_threads_for_the_ones_holding_connections(
    kbs: _KnowledgeBases, tmp_path: Path
) -> None:
    """Visibility runs on the default executor, as it does in storage.

    Two connections and two executor threads: woken requests that waited for
    a connection on those threads would leave none for the requests that have
    the connections and must finish their visibility check to give them back.
    """
    from concurrent.futures import ThreadPoolExecutor

    engine = create_engine(
        f"sqlite:///{tmp_path / 'rename.db'}",
        connect_args={"check_same_thread": False},
        pool_size=2,
        max_overflow=0,
        pool_timeout=2,
    )
    kbs.factory.configure(bind=engine)
    loop = asyncio.get_running_loop()
    threads = ThreadPoolExecutor(2)
    loop.set_default_executor(threads)
    listing = kbs._list

    async def list_in_a_thread(**kwargs: Any) -> Any:
        found = await listing(**kwargs)
        return await asyncio.to_thread(lambda: found)

    kbs.patch("_list_collections_with_retry", list_in_a_thread)
    lookup = kb_module._effective_knowledge_base_user

    def lookup_with_query(db: Session, *args: Any, **kwargs: Any) -> Any:
        db.query(BackgroundJob).count()
        return lookup(db, *args, **kwargs)

    kbs.patch("_effective_knowledge_base_user", lookup_with_query)
    arrivals = _Arrivals(kbs.patch)
    started: list[asyncio.Task[Any]] = []
    try:
        first = await kbs.start_first()
        started.append(first)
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
        started.extend(waiting)
        await arrivals.reached(6)
        kbs.first.release.set()
        answers = await asyncio.gather(*waiting)
        assert [status for status, _ in answers] == [403] * 6
        assert await first == DONE
    finally:
        await _wind_down(started, kbs.first.release)
        engine.dispose()
        threads.shutdown(wait=False)


@pytest.mark.asyncio
async def test_stuck_hooks_use_only_their_own_threads_and_one_connection_each(
    kbs: _KnowledgeBases,
) -> None:
    """Every hook waits, and there is one rename more than the hooks' threads.

    The default executor has as many threads as the hooks' pool, so a hook
    running there would leave it no thread. The rename beyond the hooks'
    threads queues holding no connection. Cancelled there, it still runs its
    hook while it holds its names, and only then raises the cancellation.
    """
    from concurrent.futures import ThreadPoolExecutor

    workers = kb_module._RENAME_HOOK_WORKERS
    olds = [f"kb{i}" for i in range(workers + 1)]
    kbs.stored = set(olds)
    engine = kbs.factory.kw["bind"]
    loop = asyncio.get_running_loop()
    threads = ThreadPoolExecutor(workers)
    loop.set_default_executor(threads)
    release = threading.Event()
    entered: list[str] = []
    events: list[str] = []

    def stuck(db: Session, user_id: int, old: str, new: str) -> None:
        held = (
            old in kb_module._COLLECTIONS_IN_USE
            and new in kb_module._COLLECTIONS_IN_USE
        )
        db.query(BackgroundJob).count()
        entered.append(old)
        if not release.wait(GIVE_UP_SECONDS):
            raise AssertionError("the hooks were never let go on")
        events.append(f"{old} hook ended holding its names: {held}")

    submitted: list[str] = []
    run = kb_module.run_db_io_cancellation_safe

    async def record(operation: functools.partial[Any], **kwargs: Any) -> Any:
        # Called once the request session has committed.
        submitted.append(operation.args[1])
        return await run(operation, **kwargs)

    kbs.patch("run_db_io_cancellation_safe", record)
    kb_scope.set_knowledge_base_team_hooks(renamed=stuck)
    renames = {old: kbs.rename(old, f"{old}n") for old in olds}
    try:
        async with asyncio.timeout(GIVE_UP_SECONDS):
            while len(entered) < workers:
                await asyncio.sleep(0.01)
            assert await asyncio.to_thread(lambda: "free") == "free"
            while len(submitted) < workers + 1:
                await asyncio.sleep(0.01)
        assert len(entered) == workers
        assert engine.pool.checkedout() == workers

        queued = submitted[-1]
        renames[queued].add_done_callback(
            lambda _: events.append(f"{queued} request ended")
        )
        renames[queued].cancel()
        # Lets the cancellation reach whatever the request awaits before a
        # hook thread is free to take its hook.
        await asyncio.sleep(0)
        release.set()
        async with asyncio.timeout(GIVE_UP_SECONDS):
            answers = await asyncio.gather(*renames.values(), return_exceptions=True)
    finally:
        await _wind_down(list(renames.values()), release)
        threads.shutdown(wait=False)

    assert {
        old: "cancelled" if isinstance(answer, asyncio.CancelledError) else answer
        for old, answer in zip(olds, answers, strict=True)
    } == {old: "cancelled" if old == queued else DONE for old in olds}
    assert [e for e in events if e.startswith(f"{queued} ")] == [
        f"{queued} hook ended holding its names: True",
        f"{queued} request ended",
    ]


# Requests on another collection: what each returns, and how many times it
# checks a connection out again off the event loop. The delete drops the
# schedule in its request session; the GET and PUT use a session of their own
# and give the request session's connection back first.
_SECOND_SESSION_REQUESTS: dict[
    str, tuple[Callable[..., Any], dict[str, Any], Any, int]
] = {
    "delete": (delete_collection_api, {}, "success", 0),
    "delete-fails": (delete_collection_api, {}, "error", 0),
    "schedule-get": (get_recrawl_schedule_api, {}, "daily", 0),
    "schedule-put": (
        put_recrawl_schedule_api,
        {"body": RecrawlScheduleUpdate(frequency="off")},
        "off",
        0,
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", list(_SECOND_SESSION_REQUESTS))
async def test_stuck_hooks_leave_a_two_connection_pool_to_other_requests(
    kbs: _KnowledgeBases, tmp_path: Path, route: str
) -> None:
    """With two connections, as many stuck renames as connections, and a
    request whose session has loaded the caller, as authentication does.

    The renames start one after the other; the first stops in its hook and the
    second queues for the hook's thread, holding no connection: hooks that ran
    at once could each hold a connection and leave the request none. The
    request then needs a second session while its first holds the other
    connection, unless it gives that one back first, without reading the
    loaded caller afterwards, since that would check one out again. A delete
    drops the schedule in its request session and needs no second one, also
    when its storage step fails: the row then stays.
    """
    engine = create_engine(
        f"sqlite:///{tmp_path / 'two.db'}",
        connect_args={"check_same_thread": False},
        pool_size=2,
        max_overflow=0,
        pool_timeout=2,
    )
    for table in (BackgroundJob, KBWebRecrawlSchedule, User):
        table.__table__.create(engine)
    kbs.factory.configure(bind=engine)
    with kbs.factory() as db:
        db.add(User(id=OWNER.id, username="owner", password_hash="x"))
        db.add(
            KBWebRecrawlSchedule(
                collection="other",
                storage_user_id=OWNER.id,
                frequency="daily",
                crawl_config={},
                ingestion_config={},
            )
        )
        db.commit()
    kbs.stored = {"kb0", "kb1", "other"}
    kbs.patch("recrawl_unavailable_reason", lambda: None)
    release = threading.Event()
    entered: list[str] = []

    def stuck(db: Session, user_id: int, old: str, new: str) -> None:
        db.query(BackgroundJob).count()
        entered.append(old)
        if not release.wait(GIVE_UP_SECONDS):
            raise AssertionError("the hooks were never let go on")

    submitted: list[str] = []
    run = kb_module.run_db_io_cancellation_safe

    async def record(operation: functools.partial[Any], **kwargs: Any) -> Any:
        # Called once the request session has committed.
        submitted.append(operation.args[1])
        return await run(operation, **kwargs)

    kbs.patch("run_db_io_cancellation_safe", record)
    kb_scope.set_knowledge_base_team_hooks(renamed=stuck)
    handler, kwargs, expected, regains = _SECOND_SESSION_REQUESTS[route]
    kbs.fail_delete = route == "delete-fails"
    renames: list[asyncio.Task[Any]] = []
    try:
        for old in ("kb0", "kb1"):
            renames.append(kbs.rename(old, f"{old}n"))
            async with asyncio.timeout(GIVE_UP_SECONDS):
                while old not in submitted:
                    assert not renames[-1].done(), await renames[-1]
                    await asyncio.sleep(0.01)
        async with asyncio.timeout(GIVE_UP_SECONDS):
            # Every hook that can run has taken its connection.
            while len(entered) < min(len(renames), kb_module._RENAME_HOOK_WORKERS):
                await asyncio.sleep(0.01)

        regained: list[Session] = []
        regain = kb_module.regain_db_connection

        async def count(db: Session) -> None:
            regained.append(db)
            await regain(db)

        kbs.patch("regain_db_connection", count)
        with kbs.factory() as db:
            caller = db.get(User, OWNER.id)
            async with asyncio.timeout(GIVE_UP_SECONDS):
                result = await handler(
                    collection_name="other", _user=caller, db=db, **kwargs
                )
        answer = result["frequency"] if isinstance(result, dict) else result.status
        assert answer == expected
        assert len(regained) == regains
    finally:
        await _wind_down(renames, release)
        engine.dispose()
    renamed = await asyncio.gather(*renames, return_exceptions=True)
    assert renamed == [DONE, DONE]
    if route == "delete":
        assert kbs.deleted == ["other"]
        assert kbs.schedules() == []
    if route == "delete-fails":
        assert kbs.deleted == []
        assert kbs.schedules() == ["other"]


# The routes that drop a schedule. The two deletes share one call of
# ``_drop_recrawl_schedule_if_idle``; the rename has its own.
_SCHEDULE_DROPPING_ROUTES = ["delete", "batch", "rename"]


def test_every_schedule_dropping_route_is_listed() -> None:
    """Two calls: the delete the single and the batch route share, and the
    rename."""
    source = inspect.getsource(kb_module)
    calls = [
        line
        for line in source.splitlines()
        if "_drop_recrawl_schedule_if_idle(" in line
        and not line.lstrip().startswith("async def ")
    ]
    assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("route", _SCHEDULE_DROPPING_ROUTES)
async def test_steps_after_the_schedule_drop_use_the_role_read_at_the_start(
    kbs: _KnowledgeBases, route: str
) -> None:
    """The caller becomes an administrator once the schedule is dropped; the
    storage step still acts as the non-administrator the request started as."""
    actor = _user_with_id(OWNER.id)
    drop = kb_module._drop_recrawl_schedule_if_idle

    async def promoted_after_drop(
        db: Session, collection: str, user: Any, access: Any
    ) -> None:
        await drop(db, collection, user, access)
        user.is_admin = True

    kbs.patch("_drop_recrawl_schedule_if_idle", promoted_after_drop)
    seen: list[bool] = []

    def delete_spy(
        name: str, user_id: int, is_admin: bool, *args: Any, **kwargs: Any
    ) -> MagicMock:
        seen.append(is_admin)
        return kbs._delete(name, user_id)

    kbs.patch("_perform_kb_collection_delete", delete_spy)
    facade = kb_module._get_api_compatibility_facade()
    move = facade.rename_collection_data

    async def move_spy(**kwargs: Any) -> list:
        seen.append(kwargs["is_admin"])
        return await move(**kwargs)

    facade.rename_collection_data = move_spy
    metadata, status = (
        facade.rename_collection_metadata,
        facade.rename_collection_status,
    )

    async def metadata_spy(**kwargs: Any) -> Any:
        seen.append(kwargs["is_admin"])
        return await metadata(**kwargs)

    def status_spy(**kwargs: Any) -> Any:
        seen.append(kwargs["is_admin"])
        return status(**kwargs)

    facade.rename_collection_metadata = metadata_spy
    facade.rename_collection_status = status_spy
    if route == "rename":
        request = kbs.rename("other", "other2", user=actor)
    else:
        request = kbs.delete("other", batch=route == "batch", user=actor)
    assert await request == DONE
    # A rename passes the role to three storage steps, a delete to one.
    assert seen == [False] * (3 if route == "rename" else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_delete_without_access_is_refused_before_the_names_are_taken(
    kbs: _KnowledgeBases, batch: bool
) -> None:
    """A caller who may not delete gets the refusal at once, held name or not."""

    def access(
        db: Any, user_id: int, name: str, action: str
    ) -> kb_scope.KnowledgeBaseAccess | None:
        if user_id == STRANGER.id and action == "delete":
            return kb_scope.KnowledgeBaseAccess(
                name=name, storage_user_id=OWNER.id, can_delete=False
            )
        return None

    kb_scope.set_knowledge_base_team_hooks(renamed=kbs._hook, access=access)
    arrivals = _Arrivals(kbs.patch)
    first = await kbs.start_first()

    async def refusal() -> str:
        with kbs.factory() as db:
            if not batch:
                with pytest.raises(HTTPException) as exc:
                    await delete_collection_api(
                        collection_name="kb2", _user=STRANGER, db=db
                    )
                return str(exc.value.detail)
            result = await batch_delete_collections_api(
                body=BatchDeleteCollectionsRequest(collection_names=["kb2"]),
                _user=STRANGER,
                db=db,
            )
            assert result.deleted == []
            return result.failed[0].error

    async with asyncio.timeout(GIVE_UP_SECONDS):
        assert "permission to delete" in await refusal()
    assert arrivals.names == []
    assert kbs.deleted == []
    kbs.first.release.set()
    assert await first == DONE
