"""Transactional event-store primitives for the conversation migration."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session
from sqlalchemy.sql import Select

from ..models.task import Task
from ..models.task_execution_event import TaskExecutionEvent
from ..utils.json_payload_sanitizer import sanitize_json_payload

MAX_EXECUTION_EVENT_PAGE_SIZE = 100


class ExecutionEventConflict(ValueError):
    """An idempotency key was reused for a different fact."""


def lock_task_execution_events_no_commit(db: Session, task_id: int) -> int:
    """Serialize pre-append decisions using the same lock as event allocation."""
    sequence = db.execute(
        update(Task)
        .where(Task.id == task_id)
        .values(
            conversation_event_sequence=Task.conversation_event_sequence,
            # Allocating an internal cursor must not reorder the task list.
            updated_at=Task.updated_at,
        )
        .returning(Task.conversation_event_sequence)
        .execution_options(synchronize_session=False)
    ).scalar_one_or_none()
    if sequence is None:
        raise ValueError(f"Task {task_id} does not exist")

    return int(sequence)


def append_task_execution_event_no_commit(
    db: Session,
    *,
    task_id: int,
    scope_id: str,
    idempotency_key: str,
    kind: str,
    payload: dict[str, Any],
    occurred_at: datetime,
    run_id: str | None = None,
    turn_id: str | None = None,
    assistant_message_id: str | None = None,
    tool_attempt_id: str | None = None,
    payload_version: int = 1,
) -> TaskExecutionEvent:
    """Stage one fact, serializing appends until the caller commits/rolls back."""
    event, _inserted = _append_task_execution_event_no_commit(
        db,
        task_id=task_id,
        scope_id=scope_id,
        idempotency_key=idempotency_key,
        kind=kind,
        payload=payload,
        occurred_at=occurred_at,
        run_id=run_id,
        turn_id=turn_id,
        assistant_message_id=assistant_message_id,
        tool_attempt_id=tool_attempt_id,
        payload_version=payload_version,
    )
    return event


def _append_task_execution_event_no_commit(
    db: Session,
    *,
    task_id: int,
    scope_id: str,
    idempotency_key: str,
    kind: str,
    payload: dict[str, Any],
    occurred_at: datetime,
    run_id: str | None = None,
    turn_id: str | None = None,
    assistant_message_id: str | None = None,
    tool_attempt_id: str | None = None,
    payload_version: int = 1,
) -> tuple[TaskExecutionEvent, bool]:
    """Stage one fact and report whether this transaction inserted it.

    An UPDATE acquires a task-row lock on PostgreSQL and a writer lock on
    SQLite, including when SQLite SELECT FOR UPDATE would do nothing. The
    counter belongs to the same transaction as the event: no later append can
    commit past an uncommitted sequence. A replay keeps the first occurrence
    timestamp and event id, without allocating another sequence.
    """
    # Freeze a JSON value at the persistence boundary. Python equality would
    # otherwise equate {"value": True} with {"value": 1} on an idempotent replay.
    serialized_payload = json.dumps(
        sanitize_json_payload(payload), sort_keys=True, allow_nan=False
    )
    values = {
        "kind": kind,
        "payload_version": payload_version,
        "payload": json.loads(serialized_payload),
        "run_id": run_id,
        "turn_id": turn_id,
        "assistant_message_id": assistant_message_id,
        "tool_attempt_id": tool_attempt_id,
    }
    sequence = lock_task_execution_events_no_commit(db, task_id)

    existing = db.scalars(
        select(TaskExecutionEvent).where(
            TaskExecutionEvent.task_id == task_id,
            TaskExecutionEvent.scope_id == scope_id,
            TaskExecutionEvent.idempotency_key == idempotency_key,
        )
    ).first()
    if existing is not None:
        if (
            existing.kind == "recovery_state"
            and "original_hash" in existing.payload
            and existing.payload.get("checkpoint_pruned") is True
        ):
            # A late commit retry must not resurrect a retired snapshot.
            from .trace_message_storage import canonical_json_hash

            same_payload = str(
                existing.payload["original_hash"]
            ) == canonical_json_hash(values["payload"])
        else:
            same_payload = (
                json.dumps(existing.payload, sort_keys=True, allow_nan=False)
                == serialized_payload
            )
        if not same_payload or any(
            getattr(existing, key) != value
            for key, value in values.items()
            if key != "payload"
        ):
            raise ExecutionEventConflict("Idempotency key identifies a different event")
        return existing, False

    db.execute(
        update(Task)
        .where(Task.id == task_id)
        .values(conversation_event_sequence=sequence + 1, updated_at=Task.updated_at)
        .execution_options(synchronize_session=False)
    )
    event = TaskExecutionEvent(
        event_id=str(uuid4()),
        task_id=task_id,
        scope_id=scope_id,
        idempotency_key=idempotency_key,
        sequence=sequence + 1,
        occurred_at=occurred_at,
        **values,
    )
    db.add(event)
    db.flush()
    return event, True


def load_task_execution_events(
    db: Session,
    *,
    task_id: int,
    scope_id: str,
    after_sequence: int = 0,
    through_sequence: int | None = None,
    limit: int = MAX_EXECUTION_EVENT_PAGE_SIZE,
) -> list[TaskExecutionEvent]:
    """Read one scope in commit order, optionally through a fixed inclusive bound.

    Callers building a history capture the committed task sequence once and
    reuse it across pages. Omitting the bound preserves the live-tail query.
    Scope-local gaps are normal because sequence allocation is task-wide.
    """
    if not 1 <= limit <= MAX_EXECUTION_EVENT_PAGE_SIZE:
        raise ValueError(f"limit must be between 1 and {MAX_EXECUTION_EVENT_PAGE_SIZE}")
    query = select(TaskExecutionEvent).where(
        TaskExecutionEvent.task_id == task_id,
        TaskExecutionEvent.scope_id == scope_id,
        TaskExecutionEvent.sequence > after_sequence,
    )
    if through_sequence is not None:
        query = query.where(TaskExecutionEvent.sequence <= through_sequence)
    return list(db.scalars(query.order_by(TaskExecutionEvent.sequence).limit(limit)))


def trace_expiry_query(task_id: int) -> Select[tuple[int]]:
    """Read the task-wide boundary in the same statement as each display page."""
    return (
        select(func.coalesce(func.max(TaskExecutionEvent.sequence), 0))
        .where(
            TaskExecutionEvent.task_id == task_id,
            TaskExecutionEvent.kind == "trace_expired",
        )
        .correlate(None)
    )


def expired_trace_sequence(db: Session, task_id: int) -> int:
    return db.execute(trace_expiry_query(task_id)).scalar_one()
