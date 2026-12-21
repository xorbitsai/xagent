"""Tool duration rows: how they are written, summarized and expired.

Runs on SQLite, and on PostgreSQL where ``XAGENT_TEST_POSTGRES_URL`` is set.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from tests.web.services.test_task_execution_event_writer import (
    canonical as canonical_fixture,
)
from tests.web.services.test_task_execution_event_writer import engine as engine_fixture
from tests.web.services.test_task_execution_event_writer import (
    task_id as task_id_fixture,
)
from tests.web.services.test_trace_fact_commit_retry import (
    fail_commits,
)
from tests.web.services.test_trace_fact_commit_retry import (
    trace_runtime as trace_runtime_fixture,
)
from xagent.core.agent.trace import (
    TraceAction,
    TraceCategory,
    TraceEvent,
    TraceEventType,
    TraceScope,
)
from xagent.core.tools.adapters.vibe.agent_tool import (
    _DelegatedAgentDatabaseTraceHandler,
)
from xagent.db.sqlite import apply_sqlite_concurrency_pragmas
from xagent.web.api.admin_users import _purge_user_task_rows
from xagent.web.models.task import Task
from xagent.web.models.task import TraceEvent as StoredTraceEvent
from xagent.web.models.tool_call_duration import ToolCallDuration
from xagent.web.models.user import User
from xagent.web.services import generation, tool_durations
from xagent.web.services.task_deletion import purge_task_rows, redact_task_rows
from xagent.web.services.task_file_lifecycle import lock_attachment_task
from xagent.web.services.task_retention_purge import _purge_trace_rows
from xagent.web.services.tool_durations import (
    ToolDurationStats,
    delete_expired_tool_durations,
    load_tool_duration_stats,
    run_tool_duration_prune_loop,
)
from xagent.web.services.trace_handlers import DatabaseTraceHandler
from xagent.web.tracing import ExecutionEventTraceAdapter

canonical = canonical_fixture
engine = engine_fixture
task_id = task_id_fixture
trace_runtime = trace_runtime_fixture

NOW = datetime(2026, 1, 31, 12, tzinfo=timezone.utc)
MICROSECOND = timedelta(microseconds=1)


@pytest.fixture(autouse=True)
def immediate_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAGENT_DB_WRITE_RETRY_ATTEMPTS", "3")
    monkeypatch.setenv("XAGENT_DB_WRITE_RETRY_BASE_DELAY_MS", "0")
    monkeypatch.setenv("XAGENT_DB_WRITE_RETRY_MAX_DELAY_MS", "0")


@pytest.fixture
def factory(engine: sa.Engine) -> sessionmaker[Session]:
    ToolCallDuration.__table__.create(engine)
    return sessionmaker(engine)


def _finish_event(
    task_id: int, *, action: TraceAction = TraceAction.END, **data: Any
) -> TraceEvent:
    return TraceEvent(
        TraceEventType(TraceScope.ACTION, action, TraceCategory.TOOL),
        task_id=str(task_id),
        step_id="step",
        data={"tool_name": "search", "tool_call_id": "call-1", "success": True, **data},
    )


def _rows(factory: sessionmaker[Session]) -> list[tuple[str, int, bool]]:
    with factory() as db:
        return [
            (row.tool_name, row.duration_ms, row.success)
            for row in db.scalars(
                sa.select(ToolCallDuration).order_by(ToolCallDuration.id)
            )
        ]


def _task_ids(factory: sessionmaker[Session]) -> list[int | None]:
    with factory() as db:
        return list(
            db.scalars(
                sa.select(ToolCallDuration.task_id).order_by(ToolCallDuration.id)
            )
        )


def _stored_events(factory: sessionmaker[Session]) -> int:
    with factory() as db:
        return db.query(StoredTraceEvent).count()


def _add(
    factory: sessionmaker[Session],
    durations: list[int],
    *,
    tool_name: str = "search",
    success: bool = True,
    finished_at: datetime = NOW,
    task_id: int | None = 1,
) -> None:
    with factory() as db:
        db.add_all(
            ToolCallDuration(
                task_id=task_id,
                tool_name=tool_name,
                duration_ms=duration,
                success=success,
                finished_at=finished_at,
            )
            for duration in durations
        )
        db.commit()


# --- writing ---------------------------------------------------------------


@pytest.fixture(params=["best-effort", "authoritative"])
def save(request: pytest.FixtureRequest, canonical: Any) -> Any:
    _, task_id = canonical
    if request.param == "best-effort":
        return DatabaseTraceHandler(task_id).handle_event
    return ExecutionEventTraceAdapter(task_id).commit_event


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "success", "stored"),
    [
        (TraceAction.END, True, True),
        (TraceAction.END, False, False),
        (TraceAction.ERROR, None, False),
    ],
)
async def test_a_finished_call_leaves_one_row(
    canonical: Any,
    save: Any,
    trace_runtime: Any,
    action: TraceAction,
    success: Any,
    stored: bool,
) -> None:
    factory, task_id = canonical
    event = _finish_event(
        task_id,
        action=action,
        duration_ms=850,
        success=success,
        error_type="agent_tool_error",
        error_message="no",
    )

    try:
        await save(event)
    finally:
        await trace_runtime.close()

    assert _rows(factory) == [("search", 850, stored)]
    assert _task_ids(factory) == [task_id]
    with factory() as db:
        finished_at = db.scalars(sa.select(ToolCallDuration.finished_at)).one()
        event_time = db.scalars(sa.select(StoredTraceEvent.timestamp)).one()
    assert finished_at == event_time


@pytest.mark.asyncio
async def test_an_event_without_a_duration_leaves_no_row(
    canonical: Any, save: Any
) -> None:
    factory, task_id = canonical

    await save(_finish_event(task_id))

    assert _stored_events(factory) == 1
    assert _rows(factory) == []


@pytest.mark.asyncio
async def test_other_events_never_leave_a_row(canonical: Any, save: Any) -> None:
    factory, task_id = canonical

    await save(_finish_event(task_id, action=TraceAction.START, duration_ms=5))

    assert _stored_events(factory) == 1
    assert _rows(factory) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        {"duration_ms": True},
        {"duration_ms": -1},
        {"duration_ms": 2**31},
        {"duration_ms": "12"},
        {"duration_ms": 1.5},
        {"tool_name": ""},
        {"tool_name": "x" * 256},
        {"tool_name": 7},
    ],
    ids=lambda bad: "-".join(f"{k}={str(v)[:6]}" for k, v in bad.items()),
)
async def test_a_value_the_table_cannot_hold_does_not_cost_the_event(
    canonical: Any, bad: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    factory, task_id = canonical

    with caplog.at_level(logging.WARNING, logger=tool_durations.__name__):
        await ExecutionEventTraceAdapter(task_id).commit_event(
            _finish_event(task_id, **{"duration_ms": 5, **bad})
        )

    assert _stored_events(factory) == 1
    assert _rows(factory) == []
    assert "Skipped a tool duration" in caplog.text
    assert "xxxx" not in caplog.text


@pytest.mark.asyncio
async def test_the_largest_values_the_table_holds_are_stored(
    canonical: Any, save: Any
) -> None:
    factory, task_id = canonical

    await save(_finish_event(task_id, tool_name="x" * 255, duration_ms=2**31 - 1))

    assert _rows(factory) == [("x" * 255, 2**31 - 1, True)]


def _holds_duration(db: Session) -> bool:
    return any(
        isinstance(row, ToolCallDuration)
        for row in [*db.new, *db.identity_map.values()]
    )


@pytest.mark.asyncio
async def test_a_best_effort_event_that_fails_to_commit_leaves_no_row(
    canonical: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory, task_id = canonical
    raised = fail_commits(monkeypatch, _holds_duration, committed=False)

    await DatabaseTraceHandler(task_id).handle_event(
        _finish_event(task_id, duration_ms=5)
    )

    assert len(raised) == 1
    assert _stored_events(factory) == 0
    assert _rows(factory) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [False, True], ids=["rolled-back", "lost-ack"])
async def test_a_retried_event_leaves_one_row(
    canonical: Any, monkeypatch: pytest.MonkeyPatch, committed: bool
) -> None:
    factory, task_id = canonical
    raised = fail_commits(monkeypatch, _holds_duration, committed=committed)

    await ExecutionEventTraceAdapter(task_id).commit_event(
        _finish_event(
            task_id,
            duration_ms=5,
            tool_attempt_id="attempt-1",
            assistant_message_id="message-1",
        )
    )

    assert len(raised) == 1
    assert _stored_events(factory) == 1
    assert _rows(factory) == [("search", 5, True)]


@pytest.mark.asyncio
async def test_a_tool_call_of_a_delegated_agent_leaves_one_row(canonical: Any) -> None:
    factory, task_id = canonical
    handler = _DelegatedAgentDatabaseTraceHandler(
        task_id=task_id, build_id="child-run", metadata={"source": "child"}
    )

    await handler.commit_event(_finish_event(task_id, duration_ms=5))

    assert _rows(factory) == [("search", 5, True)]
    # The delegated agent's call belongs to the parent task.
    assert _task_ids(factory) == [task_id]


# --- statistics ------------------------------------------------------------


@pytest.mark.parametrize("count", [1, 2, 100, 101])
def test_percentiles_are_nearest_rank(
    factory: sessionmaker[Session], count: int
) -> None:
    rng = random.Random(count)
    # Values repeat, so ties at a percentile's rank are covered too.
    durations = [rng.randint(0, count) for _ in range(count)]
    _add(factory, durations)
    ordered = sorted(durations)

    with factory() as db:
        [stats] = load_tool_duration_stats(db, now=NOW)

    assert stats == ToolDurationStats(
        tool_name="search",
        sample_count=count,
        p50_ms=ordered[math.ceil(count * 50 / 100) - 1],
        p90_ms=ordered[math.ceil(count * 90 / 100) - 1],
        p95_ms=ordered[math.ceil(count * 95 / 100) - 1],
        p99_ms=ordered[math.ceil(count * 99 / 100) - 1],
        success_rate=1.0,
    )
    assert all(
        type(value) is int for value in (stats.sample_count, stats.p50_ms, stats.p99_ms)
    )


def test_failed_calls_count_and_tools_are_ordered(
    factory: sessionmaker[Session],
) -> None:
    _add(factory, [10, 10, 10], tool_name="b")
    _add(factory, [2], tool_name="b", success=False)
    _add(factory, [1], tool_name="c")
    _add(factory, [1], tool_name="a", success=False)

    with factory() as db:
        stats = load_tool_duration_stats(db, now=NOW)

    assert [(s.tool_name, s.sample_count, s.success_rate) for s in stats] == [
        ("b", 4, 0.75),
        ("a", 1, 0.0),
        ("c", 1, 1.0),
    ]
    assert stats[0].p50_ms == 10


def test_filters(factory: sessionmaker[Session]) -> None:
    _add(factory, [1, 2, 3], tool_name="a")
    _add(factory, [1, 2], tool_name="b")

    def names(**kwargs: Any) -> list[str]:
        with factory() as db:
            return [
                s.tool_name for s in load_tool_duration_stats(db, now=NOW, **kwargs)
            ]

    assert names() == ["a", "b"]
    assert names(min_samples=3) == ["a"]
    assert names(min_samples=4) == []
    assert names(min_samples=2**63 - 1) == []
    assert names(tool_name="b") == ["b"]
    assert names(tool_name="missing") == []


@pytest.mark.parametrize("offset_hours", [0, 8])
def test_the_window_includes_both_ends(
    factory: sessionmaker[Session], offset_hours: int
) -> None:
    start = NOW - timedelta(days=7)
    _add(factory, [1], finished_at=start - MICROSECOND)
    _add(factory, [2], finished_at=start)
    _add(factory, [3], finished_at=NOW)
    _add(factory, [4], finished_at=NOW + MICROSECOND)
    now = NOW.astimezone(timezone(timedelta(hours=offset_hours)))

    with factory() as db:
        [stats] = load_tool_duration_stats(db, now=now)

    assert (stats.sample_count, stats.p50_ms, stats.p99_ms) == (2, 2, 3)


@pytest.mark.parametrize(
    "arguments",
    [
        {"window_days": 0},
        {"window_days": 31},
        {"min_samples": 0},
        {"min_samples": 2**63},
        {"now": datetime(2026, 1, 1)},
    ],
)
def test_invalid_arguments_are_refused(
    factory: sessionmaker[Session], arguments: dict[str, Any]
) -> None:
    with factory() as db, pytest.raises(ValueError):
        load_tool_duration_stats(db, **arguments)


def test_a_tool_name_with_a_nul_character_is_refused_before_the_query() -> None:
    session = Mock(spec=Session)

    with pytest.raises(ValueError, match="tool_name"):
        load_tool_duration_stats(session, tool_name="a\x00b")

    session.execute.assert_not_called()


# --- expiry ----------------------------------------------------------------


def test_only_expired_and_task_less_rows_are_deleted(
    factory: sessionmaker[Session],
) -> None:
    cutoff = NOW - timedelta(days=30)
    _add(factory, [1, 2, 3, 4, 5], finished_at=cutoff - MICROSECOND)
    _add(factory, [6], finished_at=cutoff)
    # A fresh row without a task: written before the column existed, or by a
    # release that does not write it.
    _add(factory, [7, 8], task_id=None)
    now = NOW.astimezone(timezone(timedelta(hours=8)))

    assert delete_expired_tool_durations(factory, now=now, batch_size=2) == 7

    assert _rows(factory) == [("search", 6, True)]
    assert _task_ids(factory) == [1]


def test_a_stop_takes_effect_before_the_next_batch(
    factory: sessionmaker[Session],
) -> None:
    _add(factory, list(range(5)), finished_at=NOW - timedelta(days=31))
    answers = iter([True, False])

    deleted = delete_expired_tool_durations(
        factory, now=NOW, batch_size=2, should_continue=lambda: next(answers)
    )

    assert deleted == 2
    assert len(_rows(factory)) == 3


def test_expiry_refuses_arguments_it_cannot_honour(
    factory: sessionmaker[Session],
) -> None:
    with pytest.raises(ValueError):
        delete_expired_tool_durations(factory, now=NOW, batch_size=0)
    with pytest.raises(ValueError):
        delete_expired_tool_durations(factory, now=datetime(2026, 1, 1))


def test_a_row_another_session_locked_is_skipped(
    engine: sa.Engine, factory: sessionmaker[Session]
) -> None:
    if engine.dialect.name != "postgresql":
        pytest.skip("SQLite has no row locks")
    _add(factory, [1, 2], finished_at=NOW - timedelta(days=31))
    with factory() as other:
        other.scalars(
            sa.select(ToolCallDuration)
            .where(ToolCallDuration.duration_ms == 1)
            .with_for_update()
        ).one()

        def bounded() -> Session:
            session = factory()
            # Waiting for the lock fails within a second instead of blocking.
            session.execute(sa.text("SET LOCAL lock_timeout = '1s'"))
            return session

        assert delete_expired_tool_durations(bounded, now=NOW) == 1

    assert _rows(factory) == [("search", 1, True)]


def test_sqlite_pruners_never_delete_a_row_written_between_select_and_delete(
    tmp_path: Path,
) -> None:
    # SQLite only, so not on the shared engine fixture: with every row
    # expired, a new row reuses the highest id, and SQLite has no row locks.
    engine = sa.create_engine(
        f"sqlite:///{tmp_path / 'prune.db'}",
        connect_args={"check_same_thread": False},
    )
    # A writer blocked on the write lock waits up to 10 seconds, not 5.
    apply_sqlite_concurrency_pragmas(engine, busy_timeout_ms=10_000)
    ToolCallDuration.__table__.create(engine)
    factory = sessionmaker(engine)
    _add(factory, [5], tool_name="old", finished_at=NOW - timedelta(days=31))
    selected, release = threading.Event(), threading.Event()

    class PausedAfterSelect(Session):
        def scalars(self, *args: Any, **kwargs: Any) -> Any:
            ids = list(super().scalars(*args, **kwargs))
            selected.set()
            assert release.wait(10)
            return iter(ids)

    def prune_then_record_a_call() -> int:
        deleted = delete_expired_tool_durations(factory, now=NOW)
        _add(factory, [7], tool_name="fresh")
        return deleted

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(
                delete_expired_tool_durations,
                sessionmaker(engine, class_=PausedAfterSelect),
                now=NOW,
            )
            assert selected.wait(10)
            second = pool.submit(prune_then_record_a_call)
            # While the first pruner sits between its select and its delete,
            # the second pruner and the new call cannot write.
            done, _ = wait([second], timeout=1)
            release.set()
            assert done == set()
            assert first.result(timeout=10) == 1
            assert second.result(timeout=10) == 0
        assert _rows(factory) == [("fresh", 7, True)]
    finally:
        release.set()
        engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True], ids=["succeeds", "raises"])
@pytest.mark.parametrize("mine", [None, "blue"], ids=["no-generation", "serving"])
async def test_a_pass_is_followed_by_a_full_interval(
    monkeypatch: pytest.MonkeyPatch, mine: str | None, fails: bool
) -> None:
    if mine is None:
        monkeypatch.delenv(generation.GENERATION_ENV, raising=False)
    else:
        monkeypatch.setenv(generation.GENERATION_ENV, mine)
        monkeypatch.setattr(generation, "serving_generation", lambda: mine)
    passes: list[Any] = []
    event_loop = asyncio.get_running_loop()
    started = asyncio.Event()

    def prune(*_: Any, should_continue: Any, **__: Any) -> int:
        passes.append(should_continue)
        event_loop.call_soon_threadsafe(started.set)
        if fails:
            raise RuntimeError("database unavailable")
        return 0

    monkeypatch.setattr(tool_durations, "delete_expired_tool_durations", prune)
    stop = asyncio.Event()
    loop = asyncio.create_task(run_tool_duration_prune_loop(None, stop_event=stop))  # type: ignore[arg-type]
    await asyncio.wait_for(started.wait(), timeout=10)
    await asyncio.sleep(0.2)

    assert len(passes) == 1
    # What ends a pass that is still deleting when the process stops.
    assert passes[0]() is True
    stop.set()
    assert passes[0]() is False
    await asyncio.wait_for(loop, timeout=5)


@pytest.mark.asyncio
async def test_the_loop_continues_after_a_failed_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(generation.GENERATION_ENV, raising=False)
    monkeypatch.setattr(tool_durations, "TOOL_DURATION_PRUNE_INTERVAL_SECONDS", 0.01)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    passes: list[int] = []

    def prune(*_: Any, **__: Any) -> int:
        passes.append(1)
        if len(passes) == 3:
            loop.call_soon_threadsafe(stop.set)
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(tool_durations, "delete_expired_tool_durations", prune)

    await asyncio.wait_for(
        run_tool_duration_prune_loop(None, stop_event=stop),  # type: ignore[arg-type]
        timeout=5,
    )

    assert len(passes) == 3


@pytest.mark.asyncio
async def test_another_generation_serving_deletes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(generation.GENERATION_ENV, "blue")
    monkeypatch.setattr(generation, "serving_generation", lambda: "green")
    passes: list[int] = []
    monkeypatch.setattr(
        tool_durations,
        "delete_expired_tool_durations",
        lambda *_, **__: passes.append(1),
    )
    stop = asyncio.Event()
    loop = asyncio.create_task(run_tool_duration_prune_loop(None, stop_event=stop))  # type: ignore[arg-type]
    await asyncio.sleep(0.2)
    stop.set()
    await asyncio.wait_for(loop, timeout=5)

    assert passes == []


@pytest.mark.asyncio
async def test_a_loop_cancelled_mid_batch_starts_no_further_batch(
    factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    # What a failed startup does: shutdown never runs, so nothing else sets the
    # event; asyncio.run cancels the loop and then waits for its worker thread.
    monkeypatch.delenv(generation.GENERATION_ENV, raising=False)
    expired = datetime.now(timezone.utc) - timedelta(days=40)
    _add(factory, [1, 2, 3], finished_at=expired)
    real_delete = tool_durations.delete_expired_tool_durations
    event_loop = asyncio.get_running_loop()
    in_flight = asyncio.Event()
    release, pass_ended = threading.Event(), threading.Event()
    batches: list[int] = []

    def held_session() -> Session:
        batches.append(1)
        if len(batches) == 1:
            event_loop.call_soon_threadsafe(in_flight.set)
            assert release.wait(10)
        return factory()

    def one_row_batches(_factory: Any, **kwargs: Any) -> int:
        try:
            return real_delete(held_session, batch_size=1, **kwargs)
        finally:
            pass_ended.set()

    monkeypatch.setattr(
        tool_durations, "delete_expired_tool_durations", one_row_batches
    )
    stop = asyncio.Event()
    loop = asyncio.create_task(run_tool_duration_prune_loop(factory, stop_event=stop))
    await asyncio.wait_for(in_flight.wait(), timeout=10)

    loop.cancel()
    await asyncio.wait({loop}, timeout=5)
    release.set()
    assert await asyncio.to_thread(pass_ended.wait, 10)

    assert loop.cancelled()
    assert batches == [1]
    assert len(_rows(factory)) == 2


@pytest.mark.asyncio
async def test_a_loop_that_raises_sets_its_stop_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def broken(_name: str) -> bool:
        raise RuntimeError("generation lookup failed")

    monkeypatch.setattr(tool_durations, "tick_allowed", broken)
    stop = asyncio.Event()

    with pytest.raises(RuntimeError):
        await run_tool_duration_prune_loop(None, stop_event=stop)  # type: ignore[arg-type]

    assert stop.is_set()


def test_wait_history_rolls_forward_without_hot_path_queries(factory, monkeypatch):
    from xagent.core.model.chat import cache_lifecycle as hints
    from xagent.web.services.tool_waits import ToolWaitHistory

    def add(name, when, durations, success=True):
        with factory() as db:
            db.add_all(
                [
                    ToolCallDuration(
                        tool_name=name,
                        finished_at=when,
                        duration_ms=ms,
                        success=success,
                    )
                    for ms in durations
                ]
            )
            db.commit()

    add("read", NOW - timedelta(minutes=1), range(100, 2100, 100))
    add("read", NOW - timedelta(minutes=1), [0] * 200, False)
    add("few", NOW - timedelta(minutes=1), [1] * 19)
    add("overflow", NOW - timedelta(minutes=1), [300_000] * 20)
    add("late", NOW, [700] * 20)
    add("old", NOW - timedelta(days=7), [800] * 20)
    add("expired", NOW - timedelta(days=7, seconds=1), [800] * 20)
    history = ToolWaitHistory(factory)
    t = int(NOW.timestamp()) + 30
    statements = []
    engine = factory.kw["bind"]

    def capture(conn, cursor, sql, params, context, many):
        if sql.lstrip().upper().startswith("SELECT") and "tool_call_durations" in sql:
            statements.append(sql)

    monkeypatch.setattr(hints, "_snapshot", (0, {}))
    sa.event.listen(engine, "before_cursor_execute", capture)
    try:
        first = history.refresh(t)
        assert first == {hints.tool_key("read"): (200, 1025, 1950)}
        assert history.refresh(t + 5) == first
        assert len(statements) == 2  # Latest five minutes, then bounded history.
        second = history.refresh(t + 300)
        assert second[hints.tool_key("late")] == (700, 725, 750)
        assert sum(history.total.values()) == 79
        for i in range(2, 30):
            history.refresh(t + 300 * i)
        assert history.windows == second
        # One late commit in the already consumed slice and one right at
        # the next lower bound distinguish an incremental read from a rebuild.
        cursor = datetime.fromtimestamp(history.end, timezone.utc)
        add("already_read", cursor - timedelta(seconds=1), [500] * 20)
        add("new", cursor, [100] * 20)
        statements.clear()
        snapshot = history.refresh(t + 9000)
        assert hints.tool_key("already_read") not in snapshot
        assert snapshot[hints.tool_key("new")] == (100, 125, 150)
        assert history.end == int(cursor.timestamp()) + 300
        assert len(statements) == 1
        hints.install_tool_waits(snapshot, 60)
        for _ in range(10_000):
            assert hints.tool_wait_hint("unknown") == {}
            assert hints.tool_wait_hint("read")["expected_wait_ms"] == 1025
        assert len(statements) == 1
        with hints.xinference_tool_waits({"late": 9}):
            assert hints.tool_wait_hint("late") == {"expected_wait_ms": 9}
            assert not hints.tool_wait_hint("read")
        hints.install_tool_waits(snapshot, -1)
        assert not hints.tool_wait_hint("read")
        for i in range(3, 172):
            history.refresh(t + i * 3600)
        assert not history.windows
    finally:
        sa.event.remove(engine, "before_cursor_execute", capture)


@pytest.mark.asyncio
async def test_refresh_is_off_path_and_survives_failures(monkeypatch):
    import asyncio

    from xagent.core.model.chat import cache_lifecycle as hints
    from xagent.web.services import tool_waits as waits

    snapshot = {hints.tool_key("read"): (50, 75, 100)}
    monkeypatch.setattr(hints, "_snapshot", (0, {}))
    ticks = 0

    async def coordinate(refresh):
        nonlocal ticks
        ticks += 1
        if ticks == 1:
            return snapshot, 60
        if ticks == 2:
            raise OSError("Redis unavailable")
        raise asyncio.CancelledError

    monkeypatch.setattr(waits, "REFRESH_SECONDS", 0)
    with pytest.raises(asyncio.CancelledError):
        await waits.run_tool_wait_refresh_loop(
            lambda: pytest.fail("follower used SQL"), coordinator=coordinate
        )
    assert ticks == 3
    assert hints.tool_wait_hint("read") == {
        "expected_wait_ms": 75,
        "wait_window_ms": (50, 100),
    }


def test_oversize_backfill_does_not_stall_new_intervals(factory, monkeypatch):
    from xagent.core.model.chat.cache_lifecycle import tool_key
    from xagent.web.services import tool_waits as waits

    monkeypatch.setattr(waits, "_MAX_BINS_PER_READ", 1)
    with factory() as db:
        for name, seconds, duration, count in [
            ("current", -60, 100, 20),
            ("old", -3600, 200, 1),
            ("old", -3600, 500, 1),
            ("next", 60, 700, 20),
        ]:
            db.add_all(
                [
                    ToolCallDuration(
                        tool_name=name,
                        finished_at=NOW + timedelta(seconds=seconds),
                        duration_ms=duration,
                        success=True,
                    )
                    for _ in range(count)
                ]
            )
        db.commit()
    history = waits.ToolWaitHistory(factory)
    t = NOW.timestamp() + 30
    assert history.refresh(t) == {tool_key("current"): (100, 125, 150)}
    start = history.start
    assert history.refresh(t + 300)[tool_key("next")] == (700, 725, 750)
    assert history.start < start
    assert history.end == int(NOW.timestamp()) + 300
    assert sum(history.total.values()) == 40


@pytest.mark.parametrize("catch_up", [False, True])
def test_oversize_live_slice_skips_only_its_five_minutes(
    factory, monkeypatch, catch_up
):
    from xagent.core.model.chat.cache_lifecycle import tool_key
    from xagent.web.services import tool_waits as waits

    monkeypatch.setattr(waits, "_MAX_BINS_PER_READ", 1)
    _add(factory, [100, 200], finished_at=NOW - timedelta(minutes=1))
    _add(factory, [500] * 20, finished_at=NOW)
    history = waits.ToolWaitHistory(factory)
    t = NOW.timestamp() + 30
    if catch_up:
        history.refresh(t - 300)
    else:
        assert history.refresh(t) == {}
        assert history.end == int(NOW.timestamp())

    assert history.refresh(t + 300) == {tool_key("search"): (500, 525, 550)}
    assert sum(history.total.values()) == 20
    assert history.end == int(NOW.timestamp()) + 300


def test_live_timeout_splits_backlog_and_retries_only_unread_slices(
    factory, monkeypatch
):
    from xagent.web.services import tool_waits as waits

    history = waits.ToolWaitHistory(factory)
    t = NOW.timestamp() + 30
    history.refresh(t)
    start = history.end
    for i in range(3):
        _add(factory, [100] * 10, finished_at=NOW + timedelta(seconds=300 * i))

    read = waits._read
    calls = []

    def limited(db, left, right):
        if left >= start:
            calls.append((left - start, right - start))
            if right - left > 300 or (left == start + 300 and len(calls) == 3):
                raise sa.exc.OperationalError("timeout", {}, OSError())
        return read(db, left, right)

    monkeypatch.setattr(waits, "_read", limited)
    with pytest.raises(sa.exc.OperationalError):
        history.refresh(t + 600)
    assert history.end == start + 300
    assert calls == [(0, 600), (0, 300), (300, 600)]
    assert history.refresh(t + 900) == {waits.tool_key("search"): (100, 125, 150)}
    assert calls[3:] == [(300, 900), (300, 600), (600, 900)]
    assert history.end == start + 900
    assert sum(history.total.values()) == 30


def test_failed_live_read_retries_without_advancing_cursor(factory, monkeypatch):
    from xagent.web.services import tool_waits as waits

    history = waits.ToolWaitHistory(factory)
    t = NOW.timestamp() + 30
    history.refresh(t)
    _add(factory, [100] * 20, finished_at=NOW)

    def unavailable(*args):
        raise sa.exc.OperationalError("read", {}, OSError())

    with monkeypatch.context() as patch:
        patch.setattr(waits, "_read", unavailable)
        with pytest.raises(sa.exc.OperationalError):
            history.refresh(t + 300)
    assert history.end == int(NOW.timestamp())
    assert history.refresh(t + 300) == {waits.tool_key("search"): (100, 125, 150)}


@pytest.mark.asyncio
async def test_local_refresh_checks_approved_hosts_each_tick(monkeypatch):
    from xagent.core.model.chat import xinference_compat as compat
    from xagent.web.services import tool_waits as waits

    monkeypatch.setattr(compat, "_hosts", frozenset())
    ticks = 0
    reads = []

    async def sleep(seconds):
        nonlocal ticks
        ticks += 1
        if ticks == 3:
            raise asyncio.CancelledError
        hosts = {"https://example.test/v1"} if ticks == 1 else set()
        monkeypatch.setattr(compat, "_hosts", frozenset(hosts))

    monkeypatch.setattr(asyncio, "sleep", sleep)
    monkeypatch.setattr(waits, "install_tool_waits", lambda *_: None)
    monkeypatch.setattr(
        waits.ToolWaitHistory, "refresh", lambda *_: reads.append(ticks)
    )
    with pytest.raises(asyncio.CancelledError):
        await waits.run_tool_wait_refresh_loop(lambda: pytest.fail("unexpected SQL"))
    assert reads == [1]


@pytest.mark.asyncio
async def test_cancelled_refresh_never_starts_a_second_read(factory, monkeypatch):
    from xagent.core.model.chat import xinference_compat as compat
    from xagent.web.services import tool_waits as waits

    monkeypatch.setattr(compat, "_hosts", frozenset({"https://example.test/v1"}))
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()
    calls = []
    original = waits.ToolWaitHistory.refresh

    def read(session, start, end):
        calls.append((start, end))
        entered.set()
        release.wait(5)
        return {}

    def refresh(history, now):
        try:
            return original(history, now)
        finally:
            exited.set()

    monkeypatch.setattr(waits, "_read", read)
    monkeypatch.setattr(waits.ToolWaitHistory, "refresh", refresh)
    task = asyncio.create_task(waits.run_tool_wait_refresh_loop(factory))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        assert await asyncio.to_thread(exited.wait, 3)
    assert len(calls) == 1


def test_postgres_refresh_limits_are_transaction_local(factory, monkeypatch):
    from xagent.web.services import tool_waits as waits

    if factory.kw["bind"].dialect.name != "postgresql":
        return

    def timeouts(db):
        return db.execute(
            sa.text(
                "SELECT current_setting('lock_timeout'), current_setting('statement_timeout')"
            )
        ).one()

    with factory() as db:
        before = timeouts(db)

    def read(db, start, end):
        assert timeouts(db) == ("1s", "5s")
        return {}

    monkeypatch.setattr(waits, "_read", read)
    waits.ToolWaitHistory(factory).refresh(NOW.timestamp())
    with factory() as db:
        assert timeouts(db) == before


# --- deletion together with the task ---------------------------------------


def _trace_row(task_id: int, event_id: str) -> StoredTraceEvent:
    return StoredTraceEvent(
        task_id=task_id,
        event_id=event_id,
        event_type="tool_execution_end",
        timestamp=NOW,
        data={},
    )


def _duration_row(task_id: int) -> ToolCallDuration:
    return ToolCallDuration(
        task_id=task_id,
        tool_name="search",
        duration_ms=5,
        success=True,
        finished_at=NOW,
    )


@pytest.fixture
def two_tasks(engine: sa.Engine, task_id: int) -> tuple[int, int, int, int]:
    """The fixture's task and one of another user, each with a trace and a row.

    Returns ``(user_id, task_id, other_user_id, other_task_id)``.
    """
    with Session(engine) as db:
        user_id = db.scalars(sa.select(Task.user_id).where(Task.id == task_id)).one()
        other_user = User(username="other-owner", password_hash="unused")
        db.add(other_user)
        db.flush()
        other_task = Task(user_id=other_user.id, title="Other task")
        db.add(other_task)
        db.flush()
        for owner in (task_id, other_task.id):
            db.add(_trace_row(owner, f"event-{owner}"))
            db.add(_duration_row(owner))
        db.commit()
        return int(user_id), task_id, int(other_user.id), int(other_task.id)


def _purge_task(db: Session, user_id: int, task_id: int) -> None:
    purge_task_rows(db, task_id=task_id, detached_reason="task_deleted")


def _redact_task(db: Session, user_id: int, task_id: int) -> None:
    task = lock_attachment_task(db, task_id, deleting=True)
    assert task is not None
    redact_task_rows(db, task, now=NOW)


def _purge_user(db: Session, user_id: int, task_id: int) -> None:
    _purge_user_task_rows(db, user_id=user_id)


def _expire_trace(db: Session, user_id: int, task_id: int) -> None:
    # One task row update and one trace row; the duration row is not counted.
    assert _purge_trace_rows(db, task_id, now=NOW) == 2


@pytest.mark.parametrize(
    "delete_rows",
    [_purge_task, _redact_task, _purge_user, _expire_trace],
    ids=["purge_task_rows", "redact_task_rows", "purge_user", "purge_trace_rows"],
)
def test_every_path_that_deletes_a_trace_deletes_its_duration_rows(
    engine: sa.Engine, two_tasks: tuple[int, int, int, int], delete_rows: Any
) -> None:
    user_id, task_id, _, other_task_id = two_tasks

    with Session(engine) as db:
        delete_rows(db, user_id, task_id)
        db.commit()

    with Session(engine) as db:
        assert list(db.scalars(sa.select(ToolCallDuration.task_id))) == [other_task_id]
        assert list(db.scalars(sa.select(StoredTraceEvent.task_id))) == [other_task_id]


def test_clearing_content_with_only_a_duration_row_expires_no_trace(
    engine: sa.Engine, task_id: int
) -> None:
    with Session(engine) as db:
        db.add(_duration_row(task_id))
        db.commit()

    with Session(engine) as db:
        _redact_task(db, 0, task_id)
        db.commit()

    with Session(engine) as db:
        assert db.scalars(sa.select(ToolCallDuration.id)).first() is None
        assert db.get(Task, task_id).traces_expired_at is None


def test_a_row_committed_while_a_user_is_deleted_is_never_orphaned(
    engine: sa.Engine, two_tasks: tuple[int, int, int, int]
) -> None:
    if engine.dialect.name != "postgresql":
        pytest.skip("SQLite has one writer at a time")
    user_id, task_id, _, _ = two_tasks
    late = threading.Event()

    def commit_a_late_call(conn: Any, cursor: Any, statement: str, *_: Any) -> None:
        if late.is_set() or not statement.startswith("DELETE FROM tool_call_durations"):
            return
        late.set()
        # A writer whose trace event and duration row commit after the purge's
        # duration delete. It writes directly: the authoritative path locks the
        # task row first, which would wait on this thread's own transaction.
        with engine.begin() as other:
            other.execute(sa.text("SET LOCAL lock_timeout = '2s'"))
            other.execute(
                sa.insert(StoredTraceEvent.__table__).values(
                    task_id=task_id,
                    event_id="late",
                    event_type="tool_execution_end",
                    timestamp=NOW,
                    data={},
                )
            )
            other.execute(
                sa.insert(ToolCallDuration.__table__).values(
                    task_id=task_id,
                    tool_name="late",
                    duration_ms=1,
                    success=True,
                    finished_at=NOW,
                )
            )

    sa.event.listen(engine, "after_cursor_execute", commit_a_late_call)
    try:
        with Session(engine) as db:
            with pytest.raises(sa.exc.IntegrityError):
                _purge_user_task_rows(db, user_id=user_id)
                db.commit()
            db.rollback()
    finally:
        sa.event.remove(engine, "after_cursor_execute", commit_a_late_call)

    assert late.is_set()
    with Session(engine) as db:
        assert db.get(Task, task_id) is not None
        assert "late" in set(db.scalars(sa.select(ToolCallDuration.tool_name)))
