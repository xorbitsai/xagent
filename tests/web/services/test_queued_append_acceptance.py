"""With shared execution, a task has one accepted turn waiting to start at most."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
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


def _until_it_waits(factory: sessionmaker, outcome: Future[str]) -> None:
    """Until the append of ``outcome`` waits for a lock."""
    waiting = sa.text(
        "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
        " AND wait_event_type = 'Lock'"
    )
    deadline = time.monotonic() + 30
    with factory() as watch:
        while not watch.scalar(waiting):
            assert not outcome.done(), outcome.result()
            assert time.monotonic() < deadline
            watch.rollback()
            time.sleep(0.05)


def _while_the_first_is_uncommitted(
    factory: sessionmaker, second: str, end_first: Callable[[Session], None]
) -> str:
    """Append ``first``, and ``second`` in another connection before it ends."""
    with ThreadPoolExecutor(1) as pool, factory() as db:
        _append(db, "first")
        db.flush()
        outcome = pool.submit(_append_alone, factory, second)
        _until_it_waits(factory, outcome)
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
def test_the_second_append_waits_as_soon_as_the_first_has_locked_the_task(
    factory: sessionmaker,
) -> None:
    """With a lock that both can hold, each would then wait for the other."""
    second: list[Future[str]] = []

    def append_second(
        _conn: sa.Connection, _cursor: object, statement: str, *_: object
    ) -> None:
        if " FOR " in statement and not second:
            second.append(pool.submit(_append_alone, factory, "second"))
            _until_it_waits(factory, second[0])

    with ThreadPoolExecutor(1) as pool, factory() as db:
        sa.event.listen(db.connection(), "after_cursor_execute", append_second)
        _append(db, "first")
        db.commit()
        assert second[0].result(timeout=30) == "busy"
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
    other_appended = False

    def end_the_run_and_append(
        _conn: sa.Connection, _cursor: object, statement: str, *_: object
    ) -> None:
        nonlocal other_appended
        if " FOR " in statement and not other_appended:
            other_appended = True
            other.query(Task).update({"status": TaskStatus.COMPLETED})
            other.commit()
            _append(other, "other")
            other.flush()

    sa.event.listen(factory.kw["bind"], "after_cursor_execute", end_the_run_and_append)
    with ThreadPoolExecutor(1) as pool, factory() as other:
        mine = pool.submit(_append_alone, factory, "mine")
        # Refused at once. An append that waits for the other one ends after it.
        wait([mine], timeout=10)
        other.commit()
        assert mine.result(timeout=30) == "busy"
    assert _accepted(factory) == (["other"], ["other"])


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
