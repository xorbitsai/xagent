"""Frozen pre-bounded-read ``load_task_event_context``, the equivalence-test oracle.

Verbatim copy of the full-history reader at main ``f912c171f``, renamed only.
Do not edit: it defines the projection the bounded reader must reproduce. It
imports, rather than copies, the helpers both readers share. Delete in 3.7.
"""

from __future__ import annotations

import json
from typing import Any, cast

from sqlalchemy import select
from sqlalchemy.orm import Session

from xagent.core.agent.attachments import build_image_context_references
from xagent.core.agent.context.execution import (
    COMPACT_CONTEXT_REFS_METADATA_KEY,
    MODEL_CONTEXT_WATERMARK_METADATA_KEY,
)
from xagent.core.agent.result import CONTROL_TOOL_NAMES
from xagent.core.agent.transcript import build_assistant_transcript_content
from xagent.core.context_ref import (
    CONTEXT_REFS_KEY,
    normalize_context_references,
    split_tool_result_context_references,
)
from xagent.web.models.chat_message import TaskChatMessage
from xagent.web.models.task import Task
from xagent.web.models.task_execution_event import TaskExecutionEvent
from xagent.web.services.assistant_history_safety import (
    TASK_FAILURE_MESSAGE_TYPE,
    assistant_history_has_safe_ancillary_payload,
    client_safe_assistant_history_content,
)
from xagent.web.services.chat_history_service import _MAX_HISTORICAL_IMAGE_CONTEXT_REFS
from xagent.web.services.task_conversation_context_service import _resolve_tool_result
from xagent.web.services.task_event_context_service import (
    TaskEventContext,
    _coordinate,
    _data,
    _load_context_anchors,
    _selected_skill_name,
)
from xagent.web.services.task_execution_context_service import (
    summarize_execution_failure_event,
)
from xagent.web.services.task_execution_event_store import MAX_EXECUTION_EVENT_PAGE_SIZE


def reference_load_task_event_context(
    db: Session,
    task_id: int,
    *,
    before_message_id: int | None = None,
    before_turn_id: str | None = None,
) -> TaskEventContext:
    horizon = db.scalar(
        select(Task.conversation_event_sequence).where(Task.id == task_id)
    )
    if horizon is None:
        raise ValueError(f"Task {task_id} does not exist")
    if before_turn_id is not None:
        boundary = db.scalar(
            select(TaskExecutionEvent.sequence).where(
                TaskExecutionEvent.task_id == task_id,
                TaskExecutionEvent.scope_id == "root",
                TaskExecutionEvent.kind == "input_accepted",
                TaskExecutionEvent.turn_id == before_turn_id,
            )
        )
        if boundary is None:
            raise ValueError(
                f"Current turn has no accepted event (task_id={task_id}, turn_id={before_turn_id})"
            )
        horizon = min(horizon, boundary - 1)
    elif before_message_id is not None:
        # Queued commands retain the old integer meaning. This is an identity
        # join only; no legacy transcript content enters the model.
        boundary = db.scalar(
            select(TaskExecutionEvent.sequence)
            .join(
                TaskChatMessage,
                TaskChatMessage.execution_event_id == TaskExecutionEvent.event_id,
            )
            .where(
                TaskChatMessage.task_id == task_id,
                TaskChatMessage.id == before_message_id,
                TaskExecutionEvent.task_id == task_id,
                TaskExecutionEvent.scope_id == "root",
            )
        )
        if boundary is None:
            raise ValueError(
                f"Historical cutoff has no root execution event (task_id={task_id}, message_id={before_message_id})"
            )
        horizon = min(horizon, boundary - 1)

    events: list[TaskExecutionEvent] = []
    cursor = 0
    # Do not load checkpoints or raw LLM prompts to build a model transcript.
    query = select(TaskExecutionEvent).where(
        TaskExecutionEvent.task_id == task_id,
        TaskExecutionEvent.scope_id == "root",
        TaskExecutionEvent.sequence <= horizon,
        TaskExecutionEvent.kind.in_(
            {
                "input_accepted",
                "input_applied",
                "assistant_message",
                "agent_message",
                "tool_execution_start",
                "tool_execution_end",
                "tool_execution_failed",
                "execution_settled",
                "skill_select_end",
                "action_end_compact",
            }
        ),
    )
    while page := list(
        db.scalars(
            query.where(TaskExecutionEvent.sequence > cursor)
            .order_by(TaskExecutionEvent.sequence)
            .limit(MAX_EXECUTION_EVENT_PAGE_SIZE)
        )
    ):
        events.extend(page)
        cursor = int(page[-1].sequence)
    anchors = _load_context_anchors(db, task_id, horizon, events)
    accepted: dict[str, TaskExecutionEvent] = {}
    applied: dict[str, int] = {}
    skill_name = None
    summary: dict[str, Any] | None = None
    transcript_floor = model_floor = 0
    for event in events:
        if event.kind == "input_accepted":
            data = _data(event)
            if (
                not event.turn_id
                or data.get("role") != "user"
                or not isinstance(data.get("content"), str)
            ):
                raise ValueError(
                    f"Invalid accepted input (task_id={event.task_id}, event_id={event.event_id})"
                )
            accepted[str(event.turn_id)] = event
        elif event.kind == "input_applied":
            data = _data(event)
            state = anchors.get(cast(str, data.get("recovery_event_id")))
            if (
                state is None
                or state[1] != "recovery_state"
                or state[2] != 1
                or state[0] >= event.sequence
            ):
                raise ValueError(
                    f"Applied input has no prior root recovery state (task_id={event.task_id}, event_id={event.event_id})"
                )
            # Existing/non-transcript starts legitimately have no acceptance.
            # Application alone must not invent a transcript message for them.
            if event.turn_id in accepted:
                applied[str(event.turn_id)] = int(event.sequence)
        elif event.kind == "skill_select_end":
            skill_name = _selected_skill_name(event)
        elif event.kind == "action_end_compact":
            data = _data(event)
            content = data.get("summary")
            if not isinstance(content, str) or not content.strip():
                continue
            native = data.get(MODEL_CONTEXT_WATERMARK_METADATA_KEY)
            legacy = event.payload.get("transcript_watermark")
            if native is None and legacy is None:
                continue  # Older summaries make no usable coverage claim.
            floor, anchor_id = _coordinate(
                native if native is not None else legacy, event
            )
            anchor = anchors.get(anchor_id)
            if anchor is None or anchor[0] != floor:
                raise ValueError(
                    f"Invalid model context coverage identity (task_id={event.task_id}, event_id={event.event_id})"
                )
            if floor >= event.sequence:
                raise ValueError(
                    f"Summary covers a future event (task_id={event.task_id}, event_id={event.event_id})"
                )
            # Native coverage includes model history; A's coordinate only
            # covers transcript facts, so earlier tool facts remain eligible.
            summary = {
                "role": "system",
                "content": content,
                CONTEXT_REFS_KEY: data.get(COMPACT_CONTEXT_REFS_METADATA_KEY, []),
            }
            transcript_floor = floor
            model_floor = floor if native is not None else 0

    entries: list[tuple[int, list[dict[str, Any]]]] = []
    if summary is not None:
        entries.append((0, [summary]))
    for turn_id, position in applied.items():
        event = accepted[turn_id]
        covered = (
            position <= model_floor
            if model_floor
            else event.sequence <= transcript_floor
        )
        if covered:
            continue
        data = _data(event)
        entries.append(
            (
                position,
                [
                    {
                        "role": "user",
                        "content": data["content"],
                        CONTEXT_REFS_KEY: [
                            ref.durable_dict()
                            for ref in build_image_context_references(
                                data.get("attachments")
                            )
                        ],
                    }
                ],
            )
        )

    starts: dict[str, TaskExecutionEvent] = {}
    outcomes: dict[str, TaskExecutionEvent] = {}
    batches: dict[str, list[TaskExecutionEvent]] = {}
    for event in events:
        if event.kind == "assistant_message":
            data = _data(event)
            if (
                event.sequence <= transcript_floor
                or data.get("message_type") == TASK_FAILURE_MESSAGE_TYPE
            ):
                continue
            if not isinstance(data.get("content"), str):
                raise ValueError(
                    f"Invalid assistant message (task_id={event.task_id}, event_id={event.event_id})"
                )
            message_type = str(data.get("message_type") or "")
            refs = (
                build_image_context_references(data.get("attachments"))
                if assistant_history_has_safe_ancillary_payload(message_type)
                else ()
            )
            entries.append(
                (
                    int(event.sequence),
                    [
                        {
                            "role": "assistant",
                            "content": client_safe_assistant_history_content(
                                content=data["content"], message_type=message_type
                            ),
                            CONTEXT_REFS_KEY: [ref.durable_dict() for ref in refs],
                        }
                    ],
                )
            )
        elif event.kind == "agent_message" and event.sequence > transcript_floor:
            data = _data(event)
            if data.get("expect_response"):
                metadata = data.get("metadata")
                if metadata is not None and not isinstance(metadata, dict):
                    raise ValueError(
                        f"Invalid question metadata (task_id={event.task_id}, event_id={event.event_id})"
                    )
                content = build_assistant_transcript_content(
                    content=data.get("message"),
                    interactions=(metadata or {}).get("interactions"),
                )
                if content:
                    entries.append(
                        (
                            int(event.sequence),
                            [{"role": "assistant", "content": content}],
                        )
                    )
        elif event.kind in {
            "tool_execution_start",
            "tool_execution_end",
            "tool_execution_failed",
        }:
            data = _data(event)
            if data.get("tool_name") in CONTROL_TOOL_NAMES:
                continue
            if not event.tool_attempt_id or not event.assistant_message_id:
                raise ValueError(
                    f"Tool event has no attempt/batch identity (task_id={event.task_id}, event_id={event.event_id})"
                )
            if event.kind == "tool_execution_start":
                starts[str(event.tool_attempt_id)] = event
                batches.setdefault(str(event.assistant_message_id), []).append(event)
            else:
                attempt = str(event.tool_attempt_id)
                if attempt not in starts and data.get("pre_dispatch") is True:
                    # A pre-dispatch failure writes no start fact, so it stands
                    # in for both the declaration and its own observation.
                    starts[attempt] = event
                    batches.setdefault(str(event.assistant_message_id), []).append(
                        event
                    )
                outcomes[attempt] = event
        elif event.kind == "execution_settled" and event.sequence > model_floor:
            data = _data(event)
            result = data.get("result")
            if not isinstance(result, dict):
                raise ValueError(
                    f"Invalid execution settlement (task_id={event.task_id}, event_id={event.event_id})"
                )
            status = result.get("status", data.get("status"))
            if status in {"waiting_for_user", "interrupted", "paused"}:
                continue
            if status == "cancelled":
                failure = cast(str | None, "- Previous execution was cancelled.")
            else:
                failure = summarize_execution_failure_event(data)
            if failure:
                entries.append(
                    (int(event.sequence), [{"role": "system", "content": failure}])
                )

    # Tool batches are rendered as one declaration followed by contiguous
    # observations. No turn-text equality or provider call-id heuristic.
    retained_batches = []
    retained_calls = 0
    for batch in reversed(list(batches.values())):
        latest = max(
            int(outcomes.get(str(start.tool_attempt_id), start).sequence)
            for start in batch
        )
        if latest > model_floor and retained_calls < 8:
            retained_batches.append(batch)
            retained_calls += len(batch)
    for batch in reversed(retained_batches):
        calls, results, prose = [], [], []
        last_position = max(int(event.sequence) for event in batch)
        for start in batch:
            data = _data(start)
            end = outcomes.get(str(start.tool_attempt_id))
            if end is not None:
                if end is not start and (
                    end.sequence <= start.sequence
                    or end.assistant_message_id != start.assistant_message_id
                    or end.run_id != start.run_id
                ):
                    raise ValueError(
                        f"Tool outcome does not match its start (task_id={task_id}, event_id={end.event_id}, start_event_id={start.event_id})"
                    )
                last_position = max(last_position, int(end.sequence))
                result = _resolve_tool_result(str(end.kind), _data(end))
            else:
                result = {
                    "success": False,
                    "status": "unknown",
                    "error": "Tool execution has no committed result; external effect is unknown.",
                }
            name, call_id, params = (
                data.get("tool_name"),
                data.get("tool_call_id"),
                data.get("tool_params"),
            )
            if (
                not isinstance(name, str)
                or not name
                or not isinstance(call_id, str)
                or not call_id
                or not isinstance(params, dict)
            ):
                raise ValueError(
                    f"Invalid persisted tool call (task_id={task_id}, event_id={start.event_id})"
                )
            calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(params, ensure_ascii=False),
                    },
                }
            )
            result, result_refs = split_tool_result_context_references(result)
            results.append(
                {
                    CONTEXT_REFS_KEY: [ref.durable_dict() for ref in result_refs],
                    "role": "tool",
                    "tool_call_id": call_id,
                    "tool_name": name,
                    "content": "",
                    "raw_result": result,
                }
            )
            if data.get("assistant_content"):
                prose.append(data["assistant_content"])
        if last_position > model_floor:
            entries.append(
                (
                    int(batch[0].sequence),
                    [
                        {
                            "role": "assistant",
                            "content": "\n".join(prose),
                            "tool_calls": calls,
                        },
                        *results,
                    ],
                )
            )
    for attempt_id, end in outcomes.items():
        if attempt_id not in starts:
            raise ValueError(
                f"Tool result has no matching start (task_id={task_id}, event_id={end.event_id})"
            )

    messages = [
        message
        for _, group in sorted(entries, key=lambda entry: entry[0])
        for message in group
    ]
    remaining = _MAX_HISTORICAL_IMAGE_CONTEXT_REFS
    for message in reversed(messages):
        refs = normalize_context_references(message.pop(CONTEXT_REFS_KEY, ()))
        retained = refs[:remaining]
        remaining -= len(retained)
        if retained:
            message[CONTEXT_REFS_KEY] = [ref.durable_dict() for ref in retained]
    messages = [
        message
        for message in messages
        if message.get("content")
        or message.get(CONTEXT_REFS_KEY)
        or message.get("tool_calls")
        or message["role"] == "tool"
    ]
    watermark = (
        None
        if not events
        else {
            "scope_id": "root",
            "event_id": events[-1].event_id,
            "sequence": int(events[-1].sequence),
        }
    )
    return TaskEventContext(messages, watermark, skill_name)
