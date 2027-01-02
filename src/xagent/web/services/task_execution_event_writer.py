"""Version-two facts and their transitional legacy projections.

All helpers participate in the caller's transaction. Version one remains the
creation default; there is deliberately no API for switching existing tasks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, cast
from uuid import uuid4

from sqlalchemy import select, text
from sqlalchemy.orm import Session, defer
from sqlalchemy.orm.attributes import set_committed_value

from ...core.agent.context.execution import (
    COMPACT_SUMMARY_METADATA_KEY,
    COMPACT_TOOL_ATTEMPTS_KEY,
    COMPACT_WATERMARK_METADATA_KEY,
    MODEL_CONTEXT_WATERMARK_METADATA_KEY,
)
from ..models.chat_message import TaskChatMessage
from ..models.task import Task, TaskStatus
from ..models.task_execution_event import TaskExecutionEvent
from .result_turn import is_result_turn
from .task_execution_event_store import (
    MAX_EXECUTION_EVENT_PAGE_SIZE,
    _append_task_execution_event_no_commit,
    append_task_execution_event_no_commit,
    lock_task_execution_events_no_commit,
)


@dataclass(frozen=True)
class FactWitness:
    """Identity of one fact row inserted by the transaction that staged it.

    ``event_id`` is allocated by that insert, so finding the row after a
    commit error proves that exact transaction committed; another writer's
    fact under the same idempotency key carries a different ``event_id``.
    """

    task_id: int
    scope_id: str
    idempotency_key: str
    event_id: str


def fact_witness_committed_no_commit(db: Session, witness: FactWitness) -> bool:
    """Whether ``witness``'s row is visible to ``db``'s transaction."""
    return (
        db.scalar(
            select(TaskExecutionEvent.id).where(
                TaskExecutionEvent.task_id == witness.task_id,
                TaskExecutionEvent.scope_id == witness.scope_id,
                TaskExecutionEvent.idempotency_key == witness.idempotency_key,
                TaskExecutionEvent.event_id == witness.event_id,
            )
        )
        is not None
    )


# Bound the read-back's wait for an in-flight COMMIT on PostgreSQL. SQLite's
# busy timeout bounds the same wait there.
_WITNESS_READ_BACK_LOCK_TIMEOUT = "5s"


def fact_witness_committed(witness: FactWitness) -> bool:
    """Whether ``witness``'s transaction committed, read in a fresh Session.

    The writing transaction held the task row until its COMMIT resolved;
    taking the same lock first waits for that outcome, so an applied COMMIT
    is never read as absent. It is this session's only lock, so it cannot
    invert an order. Raises when the read itself fails: the outcome is then
    undecided.
    """
    from ..models.database import get_session_local

    with get_session_local()() as read_db:
        try:
            if read_db.get_bind().dialect.name == "postgresql":
                read_db.execute(
                    text("SELECT set_config('lock_timeout', :lock, true)"),
                    {"lock": _WITNESS_READ_BACK_LOCK_TIMEOUT},
                )
            lock_task_execution_events_no_commit(read_db, witness.task_id)
            return fact_witness_committed_no_commit(read_db, witness)
        finally:
            read_db.rollback()


def uses_execution_events(db: Session, task_id: int) -> bool:
    return (
        db.scalar(select(Task.conversation_storage_version).where(Task.id == task_id))
        == 2
    )


def _fact_json_default(value: Any) -> Any:
    """Serialize the existing execution-result protocols without a lossy fallback."""
    if callable(getattr(value, "model_dump", None)):
        return value.model_dump(mode="json")
    if callable(getattr(value, "to_dict", None)):
        return value.to_dict()
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Unsupported execution fact value: {type(value).__name__}")


def _fact_values(
    *,
    task_id: int,
    kind: str,
    key: str,
    payload: dict[str, Any],
    scope_id: str,
    run_id: str | None,
    turn_id: str | None,
    assistant_message_id: str | None,
    tool_attempt_id: str | None,
    occurred_at: datetime | None,
) -> dict[str, Any]:
    return dict(
        task_id=task_id,
        scope_id=scope_id,
        kind=kind,
        idempotency_key=key,
        payload=json.loads(
            json.dumps(payload, default=_fact_json_default, allow_nan=False)
        ),
        run_id=run_id,
        turn_id=turn_id,
        assistant_message_id=assistant_message_id,
        tool_attempt_id=tool_attempt_id,
        occurred_at=occurred_at or datetime.now(timezone.utc),
    )


def append_fact_no_commit(
    db: Session,
    *,
    task_id: int,
    kind: str,
    key: str,
    payload: dict[str, Any],
    scope_id: str = "root",
    run_id: str | None = None,
    turn_id: str | None = None,
    assistant_message_id: str | None = None,
    tool_attempt_id: str | None = None,
    occurred_at: datetime | None = None,
) -> TaskExecutionEvent:
    return append_task_execution_event_no_commit(
        db,
        **_fact_values(
            task_id=task_id,
            kind=kind,
            key=key,
            payload=payload,
            scope_id=scope_id,
            run_id=run_id,
            turn_id=turn_id,
            assistant_message_id=assistant_message_id,
            tool_attempt_id=tool_attempt_id,
            occurred_at=occurred_at,
        ),
    )


def _append_fact_reporting_insert_no_commit(
    db: Session,
    *,
    task_id: int,
    kind: str,
    key: str,
    payload: dict[str, Any],
    scope_id: str = "root",
    run_id: str | None = None,
    turn_id: str | None = None,
) -> tuple[TaskExecutionEvent, bool]:
    """``append_fact_no_commit`` that also says whether it inserted the row."""
    return _append_task_execution_event_no_commit(
        db,
        **_fact_values(
            task_id=task_id,
            kind=kind,
            key=key,
            payload=payload,
            scope_id=scope_id,
            run_id=run_id,
            turn_id=turn_id,
            assistant_message_id=None,
            tool_attempt_id=None,
            occurred_at=None,
        ),
    )


def load_event_chat_message(
    db: Session, event: TaskExecutionEvent
) -> TaskChatMessage | None:
    """Keep projection identity/control fields; take content only from its fact."""
    if (
        event.payload_version != 1
        or not isinstance(event.payload, dict)
        or not isinstance(event.payload.get("content"), str)
    ):
        raise ValueError(f"Unsupported chat fact {event.event_id}")
    message = db.scalar(
        select(TaskChatMessage)
        .options(
            defer(cast(Any, TaskChatMessage.content)),
            defer(cast(Any, TaskChatMessage.attachments)),
            defer(cast(Any, TaskChatMessage.interactions)),
        )
        .where(
            TaskChatMessage.task_id == event.task_id,
            TaskChatMessage.execution_event_id == event.event_id,
        )
    )
    if message is not None:
        for field in (
            "content",
            "attachments",
            "interactions",
            "message_metadata",
        ):
            # Supply the existing return shape without fetching or rewriting
            # the legacy content columns, even in an already populated session.
            set_committed_value(message, field, event.payload.get(field))
    return message


def stage_chat_message_no_commit(
    db: Session, message: TaskChatMessage
) -> TaskChatMessage:
    """Commit the message fact first, then materialize its old-protocol row.

    Every user row is staged here, so this is where a turn id reserved for result
    turns is refused, whichever way the message arrived. Raises
    :class:`ReservedTurnIdError` before anything is written.
    """
    if message.role == "user":
        is_result_turn(
            cast(str | None, message.turn_id),
            cast(dict[str, Any] | None, message.message_metadata),
        )
    if not uses_execution_events(db, int(message.task_id)):
        db.add(message)
        return message
    lock_task_execution_events_no_commit(db, int(message.task_id))
    task = cast(Any, db.get(Task, message.task_id))
    turn_id = cast(str | None, message.turn_id)
    if message.role == "user" and not turn_id:
        turn_id = str(uuid4())
    identity = (
        turn_id if message.role == "user" else (message.source_event_id or str(uuid4()))
    )
    if message.role == "assistant" and task.status in {
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.PAUSED,
        TaskStatus.WAITING_FOR_USER,
    }:
        identity = f"assistant:{task.run_id}:{task.state_version}:{message.message_type}:{turn_id}"
    payload = {
        "user_id": message.user_id,
        "role": message.role,
        "content": message.content,
        "message_type": message.message_type,
        "interactions": message.interactions,
        "attachments": message.attachments,
        "turn_id": turn_id,
        "delivery_status": message.delivery_status,
        "source_event_id": message.source_event_id,
    }
    if message.message_metadata:
        # Only present when set, so facts without metadata keep their shape.
        payload["message_metadata"] = message.message_metadata
    # A fresh input can be withdrawn before injection and handed to a new run.
    # Acceptance is still the same occurrence; retain its original provenance.
    run_id = cast(str | None, task.run_id)
    if message.role == "user":
        original = db.scalar(
            select(TaskExecutionEvent).where(
                TaskExecutionEvent.task_id == message.task_id,
                TaskExecutionEvent.scope_id == "root",
                TaskExecutionEvent.idempotency_key == f"message:{identity}",
            )
        )
        if original is not None:
            run_id = cast(str | None, original.run_id)
    event = append_fact_no_commit(
        db,
        task_id=int(message.task_id),
        kind="input_accepted" if message.role == "user" else "assistant_message",
        key=f"message:{identity}",
        payload=payload,
        run_id=run_id,
        turn_id=turn_id,
    )
    # Reuse the committed envelope, including an empty attachments list and the
    # actual accepted turn identity. The old row is only a compatibility reader.
    existing = load_event_chat_message(db, event)
    if existing is not None:
        return existing
    message.execution_event_id = event.event_id
    for field, value in event.payload.items():
        setattr(message, field, value)
    db.add(message)
    return message


def stage_delivery_fact_no_commit(
    db: Session, *, task_id: int, turn_id: str, status: str
) -> None:
    if uses_execution_events(db, task_id):
        append_fact_no_commit(
            db,
            task_id=task_id,
            kind="input_delivery_changed",
            key=f"delivery:{turn_id}:{status}",
            turn_id=turn_id,
            payload={"status": status},
        )


def stage_result_fact_no_commit(
    db: Session,
    task: Task,
    result: dict[str, Any],
    *,
    turn_id: str | None = None,
) -> FactWitness | None:
    """Stage the run's ``execution_settled`` fact.

    Returns the witness of the row this call inserted, or ``None`` for a
    legacy task or an idempotent replay of an already committed fact.
    """
    if task.conversation_storage_version != 2:
        return None
    key = f"result:{task.run_id}:{task.state_version}:{task.status.value}"
    event, inserted = _append_fact_reporting_insert_no_commit(
        db,
        task_id=int(task.id),
        kind="execution_settled",
        key=key,
        run_id=cast(str | None, task.run_id),
        turn_id=turn_id,
        payload={"status": task.status.value, "result": result},
    )
    if not inserted:
        return None
    return FactWitness(
        task_id=int(task.id),
        scope_id=cast(str, event.scope_id),
        idempotency_key=key,
        event_id=cast(str, event.event_id),
    )


def stage_applied_inputs_no_commit(db: Session, state: TaskExecutionEvent) -> None:
    """Record first application alongside the durable state that proves it."""
    snapshot = state.payload["data"]["snapshot"]
    context = snapshot.get("context") or {}
    for message in context.get("messages", []):
        if message.get("role") != "user":
            continue
        turn_id = (message.get("metadata") or {}).get("turn_id")
        if not turn_id:
            continue
        key = f"input-applied:{turn_id}"
        existing = db.scalar(
            select(TaskExecutionEvent.id).where(
                TaskExecutionEvent.task_id == state.task_id,
                TaskExecutionEvent.scope_id == state.scope_id,
                TaskExecutionEvent.idempotency_key == key,
            )
        )
        if existing is None:
            append_fact_no_commit(
                db,
                task_id=int(state.task_id),
                scope_id=str(state.scope_id),
                run_id=cast(str | None, state.run_id),
                turn_id=turn_id,
                kind="input_applied",
                key=key,
                payload={"recovery_event_id": state.event_id},
            )


def compact_transcript_event_watermark(
    db: Session, task_id: int, key: str, data: dict[str, Any]
) -> dict[str, Any] | None:
    """Resolve a root summary's transcript boundary while its row still exists.

    Advance native coverage in the outgoing data to the last tool result
    included in a successful summary. The return value positions only the
    legacy transcript prefix.

    Every root V2 transcript row must reference its execution event. Bypassing
    the fact-backed writers breaks this invariant: an unresolved watermark
    propagates as ExecutionEventPersistenceError and fails the current run at
    compaction, not just this write. Stage 3.3-C must carry event-native coverage
    through model setup and compaction to remove this transitional lookup.
    """
    native = data.get(MODEL_CONTEXT_WATERMARK_METADATA_KEY)
    if native is not None:
        if (
            not isinstance(native, dict)
            or native.get("scope_id") != "root"
            or type(native.get("sequence")) is not int
            or native["sequence"] <= 0
            or not isinstance(native.get("event_id"), str)
            or not native["event_id"]
        ):
            raise ValueError("Invalid native model context watermark")
        anchor = db.scalar(
            select(TaskExecutionEvent.event_id).where(
                TaskExecutionEvent.task_id == task_id,
                TaskExecutionEvent.scope_id == "root",
                TaskExecutionEvent.sequence == native["sequence"],
                TaskExecutionEvent.event_id == native.get("event_id"),
            )
        )
        if anchor is None:
            raise ValueError("Native model context watermark has no root event")
    summary = data.get(COMPACT_SUMMARY_METADATA_KEY)
    attempts = data.get(COMPACT_TOOL_ATTEMPTS_KEY)
    if attempts and isinstance(summary, str) and summary.strip():
        # The setup snapshot predates this turn and can be empty on turn one.
        # A missing terminal fact cannot justify advancing its coverage.
        outcome = None
        for offset in range(0, len(attempts), MAX_EXECUTION_EVENT_PAGE_SIZE):
            page = attempts[offset : offset + MAX_EXECUTION_EVENT_PAGE_SIZE]
            candidate = db.execute(
                select(TaskExecutionEvent.sequence, TaskExecutionEvent.event_id)
                .where(
                    TaskExecutionEvent.task_id == task_id,
                    TaskExecutionEvent.scope_id == "root",
                    TaskExecutionEvent.tool_attempt_id.in_(page),
                    TaskExecutionEvent.kind.in_(
                        ("tool_execution_end", "tool_execution_failed")
                    ),
                )
                # Completion order can differ from backfill order. A resumed
                # settlement also supersedes the initial waiting outcome.
                .order_by(TaskExecutionEvent.sequence.desc())
                .limit(1)
            ).first()
            if candidate is not None and (
                outcome is None or candidate.sequence > outcome.sequence
            ):
                outcome = candidate
        if outcome is not None and (
            native is None or outcome.sequence > native["sequence"]
        ):
            data[MODEL_CONTEXT_WATERMARK_METADATA_KEY] = {
                "scope_id": "root",
                "sequence": outcome.sequence,
                "event_id": outcome.event_id,
            }
    watermark = data.get(COMPACT_WATERMARK_METADATA_KEY)
    if (
        not isinstance(summary, str)
        or not summary.strip()
        or not isinstance(watermark, int)
        or isinstance(watermark, bool)
        or watermark <= 0
    ):
        return None
    original = db.scalar(
        select(TaskExecutionEvent).where(
            TaskExecutionEvent.task_id == task_id,
            TaskExecutionEvent.scope_id == "root",
            TaskExecutionEvent.idempotency_key == key,
        )
    )
    if original is not None:
        # Replay preserves the first envelope even after projection cleanup,
        # including older facts that predate this optional coordinate.
        return cast(dict[str, Any] | None, original.payload.get("transcript_watermark"))
    event = db.scalar(
        select(TaskExecutionEvent)
        .join(
            TaskChatMessage,
            TaskChatMessage.execution_event_id == TaskExecutionEvent.event_id,
        )
        .where(
            TaskChatMessage.id == watermark,
            TaskChatMessage.task_id == task_id,
            TaskExecutionEvent.task_id == task_id,
            TaskExecutionEvent.scope_id == "root",
        )
    )
    if event is None:
        raise ValueError("Compaction transcript watermark has no root execution event")
    return {"scope_id": "root", "event_id": event.event_id, "sequence": event.sequence}
