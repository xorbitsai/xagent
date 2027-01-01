"""With shared execution, a task has one accepted turn waiting to start at most."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from tests.web.services.task_database_shared import engine, task_id  # noqa: F401
from xagent.web.models.chat_message import TaskChatMessage
from xagent.web.models.task import Task, TaskStatus
from xagent.web.models.task_command import TaskExecutionCommand
from xagent.web.services import task_event_bridge
from xagent.web.services.task_orchestrator import (
    TaskTurnError,
    TaskTurnOrchestrator,
    TaskTurnPayload,
)


@pytest.fixture(name="factory")
def _factory(
    engine: sa.Engine,  # noqa: F811
    task_id: int,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> sessionmaker:
    """Sessions on a database whose one task has completed a turn."""
    monkeypatch.setenv("XAGENT_SHARED_TASK_EXECUTION_ENABLED", "true")
    monkeypatch.setattr(task_event_bridge, "get_task_event_bridge", MagicMock())
    factory = sessionmaker(engine, autoflush=False)
    with factory() as db:
        db.query(Task).update({"status": TaskStatus.COMPLETED, "run_id": "run-0"})
        db.commit()
    return factory


def _append(db: Session, turn_id: str) -> None:
    task = db.query(Task).one()
    TaskTurnOrchestrator.claim_append_turn_no_commit(
        db,
        task_id=int(task.id),
        task_owner_user_id=int(task.user_id),
        payload=TaskTurnPayload(transcript_message=turn_id, turn_id=turn_id),
    )


def _append_alone(factory: sessionmaker, turn_id: str) -> str:
    """Append in a transaction of its own; the refusal, or ``accepted``."""
    with factory() as db:
        try:
            _append(db, turn_id)
        except TaskTurnError as refused:
            return refused.reason
        db.commit()
        return "accepted"


def _accepted(factory: sessionmaker) -> tuple[list[str], list[str]]:
    """The turn ids of the messages and of the START commands."""
    with factory() as db:
        messages = db.scalars(sa.select(TaskChatMessage.turn_id).order_by("id"))
        starts = db.scalars(sa.select(TaskExecutionCommand.command_id).order_by("id"))
        return list(messages), list(starts)


def _while_the_first_is_uncommitted(
    factory: sessionmaker, second: str, end_first: Callable[[Session], None]
) -> str:
    """Append ``first``, and ``second`` in another connection before it ends."""
    waiting = sa.text(
        "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
        " AND wait_event_type = 'Lock'"
    )
    with ThreadPoolExecutor(1) as pool, factory() as db:
        _append(db, "first")
        db.flush()
        outcome: Future[str] = pool.submit(_append_alone, factory, second)
        deadline = time.monotonic() + 30
        with factory() as watch:
            while not watch.scalar(waiting):
                assert not outcome.done(), outcome.result()
                assert time.monotonic() < deadline
                threading.Event().wait(0.05)
                watch.rollback()
        end_first(db)
        return outcome.result(timeout=30)


@pytest.mark.parametrize("engine", ["postgresql"], indirect=True)
@pytest.mark.parametrize("source", ["internal", "sdk"])
@pytest.mark.postgresql
def test_the_second_of_two_appends_at_once_is_busy(
    factory: sessionmaker, source: str
) -> None:
    """Accepted as well, it would be rejected after the first turn had run."""
    with factory() as db:
        db.query(Task).update({"source": source})
        db.commit()
    assert _while_the_first_is_uncommitted(factory, "second", Session.commit) == "busy"
    assert _accepted(factory) == (["first"], ["first"])


@pytest.mark.parametrize("engine", ["postgresql"], indirect=True)
@pytest.mark.postgresql
def test_the_same_turn_sent_twice_at_once_is_accepted_once(
    factory: sessionmaker,
) -> None:
    assert _while_the_first_is_uncommitted(factory, "first", Session.commit) == "busy"
    assert _accepted(factory) == (["first"], ["first"])


@pytest.mark.parametrize("engine", ["postgresql"], indirect=True)
@pytest.mark.postgresql
def test_an_append_goes_on_when_the_one_it_waited_for_is_undone(
    factory: sessionmaker,
) -> None:
    outcome = _while_the_first_is_uncommitted(factory, "second", Session.rollback)
    assert outcome == "accepted"
    assert _accepted(factory) == (["second"], ["second"])


@pytest.mark.parametrize("engine", ["postgresql"], indirect=True)
@pytest.mark.postgresql
@pytest.mark.parametrize("earlier_turn", ["running", "waiting to start"])
def test_a_task_with_an_earlier_turn_is_busy_without_waiting_for_its_row(
    factory: sessionmaker, earlier_turn: str
) -> None:
    with ThreadPoolExecutor(1) as pool, factory() as db:
        if earlier_turn == "running":
            db.query(Task).update({"status": TaskStatus.RUNNING})
        else:
            _append(db, "first")
        db.commit()
        db.execute(sa.select(Task.id).with_for_update())
        try:
            outcome = pool.submit(_append_alone, factory, "second")
            assert outcome.result(timeout=10) == "busy"
        finally:
            db.rollback()


@pytest.mark.parametrize("engine", ["postgresql"], indirect=True)
@pytest.mark.postgresql
def test_a_task_found_at_work_is_busy_even_if_it_ends_meanwhile(
    factory: sessionmaker,
) -> None:
    """Its row was not locked. The run ends, another append is accepted, and the
    UPDATE alone would wait for that one and then miss its START."""
    with factory() as db:
        db.query(Task).update({"status": TaskStatus.RUNNING})
        db.commit()
    holding, done = threading.Event(), threading.Event()
    outcome: list[str] = []

    def other_append() -> None:
        with factory() as db:
            _append(db, "other")
            db.flush()
            holding.set()
            _until_a_connection_waits_for_a_lock(factory)
            db.commit()
            outcome.append("accepted")

    def end_the_run_and_append(
        _conn: sa.Connection, _cursor: object, statement: str, *_: object
    ) -> None:
        if "FOR NO KEY UPDATE" in statement and not done.is_set():
            done.set()
            with factory() as other:
                other.query(Task).update({"status": TaskStatus.COMPLETED})
                other.commit()
            threading.Thread(target=other_append).start()
            assert holding.wait(30)

    bind = factory.kw["bind"]
    sa.event.listen(bind, "after_cursor_execute", end_the_run_and_append)
    try:
        mine = _append_alone(factory, "mine")
    finally:
        sa.event.remove(bind, "after_cursor_execute", end_the_run_and_append)
    deadline = time.monotonic() + 30
    while not outcome:
        assert time.monotonic() < deadline
        threading.Event().wait(0.05)
    assert mine == "busy"
    assert _accepted(factory) == (["other"], ["other"])


def _until_a_connection_waits_for_a_lock(factory: sessionmaker) -> None:
    """Return at once if nobody comes to wait: then nothing waits for this lock."""
    waiting = sa.text(
        "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
        " AND wait_event_type = 'Lock'"
    )
    deadline = time.monotonic() + 3
    with factory() as watch:
        while not watch.scalar(waiting) and time.monotonic() < deadline:
            threading.Event().wait(0.05)
            watch.rollback()


@pytest.mark.parametrize(
    ("kind", "status", "outcome"),
    [
        ("start", "pending", "busy"),
        ("start", "processing", "busy"),
        # Withdrawn before it ran, or run.
        ("start", "failed", "accepted"),
        ("start", "completed", "accepted"),
        # Only a turn that waits to start holds the next one back.
        ("resume", "pending", "accepted"),
    ],
)
def test_only_a_start_that_has_not_settled_makes_a_task_busy(
    factory: sessionmaker, kind: str, status: str, outcome: str
) -> None:
    with factory() as db:
        task = db.query(Task).one()
        db.add(
            TaskExecutionCommand(
                task_id=task.id,
                command_id="earlier",
                kind=kind,
                status=status,
                payload={},
            )
        )
        db.commit()
    assert _append_alone(factory, "next") == outcome
