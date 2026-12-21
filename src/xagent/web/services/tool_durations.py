"""Execution time statistics per tool.

A tool call that ran and finished leaves one ``tool_call_durations`` row,
staged in the transaction that stores its finishing trace event, so the event
and the row exist together or not at all. Calls that never ran, were
interrupted or are waiting for a user carry no duration and leave no row.

Each row carries the id of the task it ran for and is deleted in the same
transaction as that task's trace events, so it does not outlive them, except
that a delete run by a release that does not know the column during a rolling
upgrade misses it and leaves it to the retention. Percentiles are computed from
the rows when they are asked for. Rows are also kept for no longer than
``TOOL_DURATION_RETENTION``, and rows without a task are deleted by the prune
loop.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import case, delete, func, or_, select
from sqlalchemy.orm import Session

from ...db.sqlite import begin_sqlite_write_transaction
from ..models.tool_call_duration import ToolCallDuration
from .generation import tick_allowed, wait_tick
from .writer_workers import run_tracked

logger = logging.getLogger(__name__)

TOOL_DURATION_RETENTION = timedelta(days=30)
TOOL_DURATION_MAX_WINDOW_DAYS = TOOL_DURATION_RETENTION.days
TOOL_DURATION_PRUNE_INTERVAL_SECONDS = 60 * 60
TOOL_NAME_MAX_LENGTH = 255
# PostgreSQL text cannot hold NUL, so psycopg refuses to send a filter that
# contains one.
TOOL_NAME_FILTER_PATTERN = r"^[^\x00]*$"
# No tool has more samples than the table has rows, and row ids are signed
# 64-bit, so a larger minimum could never match. SQLite cannot even bind one.
TOOL_DURATION_MAX_MIN_SAMPLES = 2**63 - 1

_MAX_DURATION_MS = 2**31 - 1
_FINISHED_EVENT_TYPES = frozenset({"tool_execution_end", "tool_execution_failed"})


@dataclass(frozen=True)
class ToolDurationStats:
    """One tool's calls in the window; percentiles are nearest-rank."""

    tool_name: str
    sample_count: int
    p50_ms: int
    p90_ms: int
    p95_ms: int
    p99_ms: int
    # Successful calls divided by all calls, from 0 to 1.
    success_rate: float


def stage_tool_duration_no_commit(
    db: Session, *, task_id: int, event_type: str, data: Any, finished_at: datetime
) -> None:
    """Add the duration row of a finished tool call to the caller's transaction.

    An event without ``duration_ms`` is not a call that ran, and adds nothing.
    A value the table cannot hold is skipped with a warning: failing the insert
    would fail the trace event stored in the same transaction. ``task_id`` is
    the task that trace event belongs to.
    """
    if (
        event_type not in _FINISHED_EVENT_TYPES
        or not isinstance(data, dict)
        or "duration_ms" not in data
    ):
        return
    duration_ms = data["duration_ms"]
    tool_name = data.get("tool_name")
    # bool is an int subclass, so isinstance would accept True.
    if type(duration_ms) is not int or not 0 <= duration_ms <= _MAX_DURATION_MS:
        logger.warning("Skipped a tool duration: duration_ms is out of range")
        return
    if (
        not isinstance(tool_name, str)
        or not tool_name
        or len(tool_name) > TOOL_NAME_MAX_LENGTH
    ):
        logger.warning("Skipped a tool duration: tool_name is not storable")
        return
    db.add(
        ToolCallDuration(
            task_id=task_id,
            tool_name=tool_name,
            duration_ms=duration_ms,
            success=event_type == "tool_execution_end" and data.get("success") is True,
            finished_at=finished_at,
        )
    )


def _as_utc(now: datetime) -> datetime:
    # SQLite stores the wall-clock time and drops the offset.
    if now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    return now.astimezone(timezone.utc)


def load_tool_duration_stats(
    session: Session,
    *,
    window_days: int = 7,
    min_samples: int = 1,
    tool_name: str | None = None,
    now: datetime | None = None,
) -> list[ToolDurationStats]:
    """Duration percentiles and success rate per tool, most-called tool first.

    Covers calls that finished in the ``window_days`` days up to ``now`` and
    tools with at least ``min_samples`` of them. A database error is raised,
    never reported as an empty list.

    All rows of a task are deleted together: when the task or its content is
    deleted, and when its execution records expire, which depends on the task's
    last activity and not on when each call finished. ``window_days`` filters
    the remaining rows by finish time, so an old call of a recently active task
    still counts.

    Two kinds of rows count for longer. A row without a task, written before the
    task column existed or by a release that does not write it, counts until the
    next successful prune. When such a release deletes a task, clears its content
    or expires its execution records during a rolling upgrade, the rows a newer
    release wrote for that task count until they are 30 days old.

    Every call queries the database. A caller on the path of a tool call must
    keep the result and reuse it.

    A duration is the wall-clock time from handing the call to the tool until
    it returned, which is how long the model waited: it includes any time a
    synchronous tool waited for a free worker thread. A ``load_skill`` call
    made by Auto mode's routing step does not go through the tool executor and
    has no sample.

    Failed calls count too, including ones the tool rejected at once because
    of bad arguments. Read the percentiles together with ``success_rate``
    before using them as an expected duration.
    """
    if not 1 <= window_days <= TOOL_DURATION_MAX_WINDOW_DAYS:
        raise ValueError(
            f"window_days must be from 1 to {TOOL_DURATION_MAX_WINDOW_DAYS}"
        )
    if not 1 <= min_samples <= TOOL_DURATION_MAX_MIN_SAMPLES:
        raise ValueError(
            f"min_samples must be from 1 to {TOOL_DURATION_MAX_MIN_SAMPLES}"
        )
    if (
        tool_name is not None
        and re.fullmatch(TOOL_NAME_FILTER_PATTERN, tool_name) is None
    ):
        raise ValueError("tool_name must not contain NUL characters")
    until = _as_utc(now if now is not None else datetime.now(timezone.utc))

    grouped_query = (
        select(
            ToolCallDuration.tool_name,
            ToolCallDuration.duration_ms,
            func.count().label("calls"),
            func.sum(case((ToolCallDuration.success, 1), else_=0)).label("successes"),
        )
        .where(
            ToolCallDuration.finished_at >= until - timedelta(days=window_days),
            ToolCallDuration.finished_at <= until,
        )
        .group_by(ToolCallDuration.tool_name, ToolCallDuration.duration_ms)
    )
    if tool_name is not None:
        grouped_query = grouped_query.where(ToolCallDuration.tool_name == tool_name)
    grouped = grouped_query.subquery()
    ranked = select(
        grouped,
        func.sum(grouped.c.calls)
        .over(partition_by=grouped.c.tool_name)
        .label("samples"),
        func.sum(grouped.c.calls)
        .over(partition_by=grouped.c.tool_name, order_by=grouped.c.duration_ms)
        .label("rank"),
    ).subquery()

    def percentile(percent: int) -> Any:
        # The smallest duration whose rank reaches ceil(samples * percent / 100).
        # Written without a division: on PostgreSQL the sums are numeric, so
        # dividing them does not round down.
        return func.min(
            case(
                (
                    ranked.c.rank * 100 >= ranked.c.samples * percent,
                    ranked.c.duration_ms,
                )
            )
        )

    samples = func.max(ranked.c.samples)
    rows = session.execute(
        select(
            ranked.c.tool_name,
            samples.label("samples"),
            func.sum(ranked.c.successes).label("successes"),
            percentile(50).label("p50"),
            percentile(90).label("p90"),
            percentile(95).label("p95"),
            percentile(99).label("p99"),
        )
        .group_by(ranked.c.tool_name)
        .having(samples >= min_samples)
        .order_by(samples.desc(), ranked.c.tool_name)
    )
    return [
        ToolDurationStats(
            tool_name=row.tool_name,
            sample_count=int(row.samples),
            p50_ms=row.p50,
            p90_ms=row.p90,
            p95_ms=row.p95,
            p99_ms=row.p99,
            success_rate=int(row.successes) / int(row.samples),
        )
        for row in rows
    ]


def delete_expired_tool_durations(
    session_factory: Callable[[], Session],
    *,
    now: datetime,
    batch_size: int = 5000,
    should_continue: Callable[[], bool] | None = None,
) -> int:
    """Delete expired and task-less rows and return how many were deleted.

    A row is deleted when it is older than the retention or has no task. The
    second case covers rows written before the task column existed and by a
    release that does not write it.

    Each batch is its own transaction. ``should_continue`` is asked before each
    one, so a stop takes effect after the batch in flight.

    A batch deletes exactly the rows it selected: between the select and the
    delete, no other caller can delete one of them or reuse its id. On
    PostgreSQL, concurrent callers skip the rows another one has locked. SQLite
    has no row locks, so each batch first takes the database's write lock:
    another caller, or any other writer, waits until the batch ends, for up to
    the connection's busy timeout.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    cutoff = _as_utc(now) - TOOL_DURATION_RETENTION
    deleted = 0
    while should_continue is None or should_continue():
        with session_factory() as session:
            # First, before the select: SQLite ignores the row lock below, and
            # once every row has expired a new row reuses the highest id.
            begin_sqlite_write_transaction(session)
            ids = list(
                session.scalars(
                    select(ToolCallDuration.id)
                    .where(
                        or_(
                            ToolCallDuration.finished_at < cutoff,
                            ToolCallDuration.task_id.is_(None),
                        )
                    )
                    .order_by(ToolCallDuration.id)
                    .limit(batch_size)
                    .with_for_update(skip_locked=True)
                )
            )
            if ids:
                session.execute(
                    delete(ToolCallDuration)
                    .where(ToolCallDuration.id.in_(ids))
                    .execution_options(synchronize_session=False)
                )
                session.commit()
                deleted += len(ids)
        if len(ids) < batch_size:
            break
    return deleted


async def run_tool_duration_prune_loop(
    session_factory: Callable[[], Session], *, stop_event: asyncio.Event
) -> None:
    """Delete expired rows once per interval until ``stop_event`` is set.

    ``wait_tick`` returns at once in the serving generation, so it only paces
    the ticks this process must skip. A pass that fails is logged and the next
    one follows the same interval.

    However the loop ends, it sets ``stop_event`` on the way out, so a pass
    still running in its worker thread starts no further batch. A startup that
    fails after this loop started never runs shutdown or the stop function,
    the other places the event is set: ``asyncio.run`` cancels the loop and
    then waits for the thread.
    """
    try:
        while not stop_event.is_set():
            if not await tick_allowed("tool-duration-prune"):
                await wait_tick(
                    "tool-duration-prune",
                    TOOL_DURATION_PRUNE_INTERVAL_SECONDS,
                    stop_event=stop_event,
                )
                continue
            try:
                await run_tracked(
                    delete_expired_tool_durations,
                    session_factory,
                    now=datetime.now(timezone.utc),
                    should_continue=lambda: not stop_event.is_set(),
                )
            except Exception:  # noqa: BLE001
                logger.warning("Tool duration prune failed", exc_info=True)
            try:
                await asyncio.wait_for(
                    stop_event.wait(), timeout=TOOL_DURATION_PRUNE_INTERVAL_SECONDS
                )
            except TimeoutError:
                continue
    finally:
        # A cancel does not stop the worker thread; it checks this event
        # before each batch.
        stop_event.set()
