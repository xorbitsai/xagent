from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from concurrent.futures import Future
from contextvars import copy_context
from dataclasses import dataclass
from functools import partial
from threading import BoundedSemaphore, Event, Thread
from typing import Any, Literal, cast

from ...agent.trace import (
    trace_memory_retrieve_end,
    trace_memory_retrieve_start,
)
from ...memory.base import memory_lookup_embedding_cache
from ...model.chat.token_context import TokenUsage, get_token_usage, set_token_usage
from ...model.public_requests import model_request_budget
from ...user_context import current_user_id
from ..attachments import SERVER_METADATA_KEY
from .memory_retrieval import (
    MEMORY_CONTEXT_METADATA_KEY,
    RETRIEVED_MEMORIES_METADATA_KEY,
)

logger = logging.getLogger(__name__)

SELECTED_SKILL_METADATA_KEY = "selected_skill"
SKILL_CONTEXT_METADATA_KEY = "selected_skill_context"
# True only when generate_image is registered and edit_image is not; a deployment
# with no image tools at all leaves it False.
IMAGE_EDIT_UNAVAILABLE_METADATA_KEY = "image_edit_unavailable"

DisplayMessageState = Literal["missing", "empty", "text"]
TOP_LEVEL_USER_REQUEST_METADATA_KEY = "_xagent_top_level_user_request"


@dataclass(frozen=True)
class TopLevelUserRequest:
    """Canonical execution and user-authored text for an independent request."""

    execution_text: str
    language_text: str
    display_state: DisplayMessageState


@dataclass(frozen=True)
class PendingUserResponse:
    """Allowlisted context for one answer to a pending agent message."""

    answer: str
    question: str
    message_type: str
    step_id: str | None = None


def pending_user_response(message: Any) -> PendingUserResponse | None:
    """Extract only language-relevant fields from a marked user message."""
    if getattr(message, "role", None) != "user":
        return None
    metadata = getattr(message, "metadata", None)
    marker = (
        metadata.get("response_to_waiting_for_user")
        if isinstance(metadata, dict)
        else None
    )
    if not isinstance(marker, dict):
        return None
    question = marker.get("question")
    if not isinstance(question, str) or not question.strip():
        return None
    raw_message_type = marker.get("message_type", "question")
    message_type = (
        raw_message_type.strip()
        if isinstance(raw_message_type, str) and raw_message_type.strip()
        else "question"
    )
    answer = display_message_override(metadata)
    if answer is None:
        answer = getattr(message, "content", "")
    if not isinstance(answer, str):
        return None
    raw_step_id = marker.get("step_id")
    step_id = raw_step_id if isinstance(raw_step_id, str) and raw_step_id else None
    return PendingUserResponse(answer, question, message_type, step_id)


def pending_user_response_lifecycle(message: Any) -> dict[str, Any] | None:
    """Return the durable marker for a real waiting-response lifecycle.

    Unlike :func:`pending_user_response`, lifecycle identity does not require a
    usable question. The strict parser remains the gate for language evidence.
    """
    if getattr(message, "role", None) != "user":
        return None
    metadata = getattr(message, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    marker = metadata.get("response_to_waiting_for_user")
    if not isinstance(marker, dict) or not isinstance(marker.get("question"), str):
        return None
    return marker


def pending_user_responses(context: Any) -> list[PendingUserResponse]:
    """Every answered waiting question in the context, in message order."""
    responses = []
    for message in getattr(context, "messages", []) or []:
        response = pending_user_response(message)
        if response is not None:
            responses.append(response)
    return responses


def latest_pending_user_response(context: Any) -> PendingUserResponse | None:
    responses = pending_user_responses(context)
    return responses[-1] if responses else None


def settled_interaction_id(message: Any) -> str | None:
    """The ``interaction_id`` a host-settle message names, else ``None``.

    A host settles a waiting interaction with a user message carrying
    server-set metadata ``{"interaction_id": ...}``
    (``task_interaction_settle``); an ordinary message carries none.
    """
    metadata = getattr(message, "metadata", None)
    server = metadata.get(SERVER_METADATA_KEY) if isinstance(metadata, dict) else None
    value = server.get("interaction_id") if isinstance(server, dict) else None
    return value if isinstance(value, str) else None


def waiting_request_interaction_ids(waiting_request: Any) -> frozenset[str]:
    """The tool ``interaction_id`` of every request in a waiting batch."""
    requests = (
        waiting_request.get("requests") if isinstance(waiting_request, dict) else None
    )
    if not isinstance(requests, list):
        return frozenset()
    return frozenset(
        str(request.get("interaction_id") or "")
        for request in requests
        if isinstance(request, dict)
    )


def is_stale_settle_message(message: Any, waiting_request: Any) -> bool:
    """Whether ``message`` settles an interaction ``waiting_request`` lacks.

    A settle only answers a pending request of the waiting batch that carries
    its id. Any other settle is a leftover of an earlier question: it must
    neither resume the run nor be taken as the answer to this one. A plain
    question (no tool requests) has no id to match, so every settle is stale
    for it. A message that is not a settle is never stale.
    """
    settled_id = settled_interaction_id(message)
    if settled_id is None:
        return False
    return settled_id not in waiting_request_interaction_ids(waiting_request)


def pending_user_response_marker(waiting_request: Any) -> dict[str, Any] | None:
    if not isinstance(waiting_request, dict):
        return None
    question = waiting_request.get("message")
    question = question if isinstance(question, str) else ""
    marker: dict[str, Any] = {
        "question": question,
        "message_type": waiting_request.get("message_type", "question"),
    }
    # Only carried over when the waiting request is itself flagged as a form
    # (ReActPattern's ask_user_question branch is the only writer of that
    # flag, see react.py); every other waiting request produces only
    # ``question`` and ``message_type``.
    if waiting_request.get("form") is True:
        marker["form"] = True
    return marker


def _stored_top_level_user_request(context: Any) -> TopLevelUserRequest | None:
    metadata = getattr(context, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    payload = metadata.get(TOP_LEVEL_USER_REQUEST_METADATA_KEY)
    if not isinstance(payload, dict):
        return None
    execution_text = payload.get("execution_text")
    language_text = payload.get("language_text")
    display_state = payload.get("display_state")
    if (
        not isinstance(execution_text, str)
        or not isinstance(language_text, str)
        or display_state not in {"missing", "empty", "text"}
    ):
        return None
    return TopLevelUserRequest(
        execution_text=execution_text,
        language_text=language_text,
        display_state=display_state,
    )


def _persist_top_level_user_request(context: Any, request: TopLevelUserRequest) -> None:
    metadata = getattr(context, "metadata", None)
    if not isinstance(metadata, dict):
        return
    metadata[TOP_LEVEL_USER_REQUEST_METADATA_KEY] = {
        "execution_text": request.execution_text,
        "language_text": request.language_text,
        "display_state": request.display_state,
    }


def hydrate_top_level_user_request(context: Any, root_context: Any) -> None:
    """Backfill a legacy child snapshot from its canonical root request."""
    if _stored_top_level_user_request(context) is not None:
        return
    root_request = _stored_top_level_user_request(root_context)
    if root_request is None:
        root_request = top_level_user_request(root_context)
    _persist_top_level_user_request(context, root_request)


# Match the host's best-effort shared-memory budget for a live channel turn.
# A synchronous store may outlive a cancelled await. Keep these workers off
# the default executor, admit at most _CHANNEL_RECALL_WORKERS at a time, and
# never queue excess work.
_CHANNEL_RECALL_SECONDS = 1.5
_CHANNEL_RECALL_WORKERS = 4
_recall_slots = BoundedSemaphore(_CHANNEL_RECALL_WORKERS)


def _start_recall_worker(target: Callable[[], None]) -> None:
    """Run one admitted lookup on its own thread.

    ``ThreadPoolExecutor.submit`` can enqueue the callable and then fail to
    start a worker (``can't start new thread``); the queued work would still
    run, outside the admission bound, after the turn already reported the
    recall unavailable, and repeated failures would keep accumulating it. A
    one-off thread has no queue: either it starts and owns the lookup or the
    launch fails before anything is runnable.
    """
    # Daemon: a lookup may outlive the turn that started it, and must never
    # hold interpreter shutdown hostage.
    Thread(target=target, name="channel-recall", daemon=True).start()


def _launch_recall(
    slots: BoundedSemaphore,
    run: Callable[[], list[dict[str, Any]]],
) -> Future[list[dict[str, Any]]] | None:
    """Launch ``run`` for one acquired ``slots`` permit; ``None`` if not."""
    work: Future[list[dict[str, Any]]] = Future()

    def target() -> None:
        try:
            # Cancelled means the turn already gave up; never start the work.
            if work.set_running_or_notify_cancel():
                try:
                    work.set_result(run())
                except BaseException as error:
                    work.set_exception(error)
        finally:
            # The permit follows the work, not the caller: a timed-out or
            # cancelled turn gives it back when the lookup really exits.
            slots.release()

    try:
        _start_recall_worker(target)
    except RuntimeError:
        # No worker exists, so there is nothing left to run: hand the permit
        # back instead of leaving it behind the failed launch.
        slots.release()
        return None
    return work


def _is_channel_turn(metadata: dict[str, Any]) -> bool:
    # execution imports enrichment. The host's changing turn context
    # distinguishes channel turns from other external application calls.
    from .execution import TURN_CONTEXT_METADATA_KEY

    return (
        metadata.get("task_source") == "external"
        and bool(metadata.get("run_id"))
        and bool(metadata.get(TURN_CONTEXT_METADATA_KEY))
    )


async def _channel_recall(
    lookup: Callable[..., list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], str]:
    deadline = time.monotonic() + _CHANNEL_RECALL_SECONDS
    stopped = Event()
    usage = TokenUsage()

    def remaining() -> float:
        return 0.0 if stopped.is_set() else max(0.0, deadline - time.monotonic())

    def run() -> list[dict[str, Any]]:
        if not remaining():
            return []
        # Bound provider calls as well as the wait for the store. Only this
        # copy of the caller's context carries the deadline.
        model_request_budget.set(remaining)
        set_token_usage(usage)
        return lookup(remaining=remaining)

    slots = _recall_slots
    if not slots.acquire(blocking=False):
        return [], "busy"
    # Like to_thread, carry the caller's identity and execution scope.
    work = _launch_recall(slots, partial(copy_context().run, run))
    if work is None:
        return [], "unavailable"
    try:
        async with asyncio.timeout(remaining()):
            result = await asyncio.wrap_future(work)
        return (result, "ok") if remaining() else ([], "timeout")
    except TimeoutError:
        return [], "timeout"
    except Exception:
        return [], "error"
    finally:
        stopped.set()
        # Embeddings only append media rows. Keep the ones already recorded
        # even if a subsequent search blocked. Never share the mutable task
        # tracker with a worker that may outlive the task's final accounting.
        get_token_usage().details.extend(usage.details.copy())


async def enrich_context_with_memory(
    *,
    context: Any,
    query: str,
    category: str,
    memory_store: Any | None,
    runtime: Any | None = None,
    similarity_threshold: float | None = None,
    include_general: bool = True,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve relevant v1-style memories and attach them to context metadata."""

    if memory_store is None or not query.strip():
        return []

    retrieved_by_category = context.metadata.setdefault(
        RETRIEVED_MEMORIES_METADATA_KEY, {}
    )
    if category in retrieved_by_category:
        cached = retrieved_by_category.get(category)
        return cached if isinstance(cached, list) else []

    task_id = str(
        _runtime_attr(runtime, "execution_id")
        or getattr(context, "execution_id", None)
        or ""
    )
    step_id = _runtime_attr(runtime, "active_react_step_id")
    tracer = _runtime_attr(runtime, "tracer")
    user_id = _current_user_id()

    if tracer is not None and task_id:
        await trace_memory_retrieve_start(
            tracer,
            task_id=task_id,
            step_id=step_id,
            data={"query": query[:200], "category": category},
        )

    lookup = partial(
        _lookup_relevant_memories_with_context,
        memory_store,
        query,
        category,
        include_general,
        limit,
        similarity_threshold,
        user_id,
    )
    metrics: dict[str, Any] = {}
    if _is_channel_turn(context.metadata):
        started = time.monotonic()
        memories, outcome = await _channel_recall(lookup)
        duration_ms = round((time.monotonic() - started) * 1000)
        metrics = {"outcome": outcome, "duration_ms": duration_ms}
        if outcome != "ok":
            logger.warning(
                "Automatic channel recall skipped: execution=%s category=%s "
                "outcome=%s duration_ms=%d",
                task_id,
                category,
                outcome,
                duration_ms,
            )
    else:
        memories = await asyncio.to_thread(lookup)
    retrieved_by_category[category] = memories
    context.metadata[MEMORY_CONTEXT_METADATA_KEY] = _build_memory_context(
        context.metadata.get(MEMORY_CONTEXT_METADATA_KEY), query, memories
    )

    if tracer is not None and task_id:
        await trace_memory_retrieve_end(
            tracer,
            task_id=task_id,
            step_id=step_id,
            data={
                "query": query[:200],
                "category": category,
                "memories_count": len(memories),
                "found": bool(memories),
                **metrics,
            },
        )

    logger.info(
        "Retrieved %s v2 memories for category=%s execution=%s",
        len(memories),
        category,
        getattr(context, "execution_id", None),
    )
    return memories


def build_skill_context(skill: dict[str, Any]) -> str:
    name = str(skill.get("name") or "Unnamed Skill")
    content = str(skill.get("content") or "").strip()
    if not content:
        parts = [
            str(skill.get("description") or "").strip(),
            str(skill.get("when_to_use") or "").strip(),
        ]
        content = "\n\n".join(part for part in parts if part)
    return f"## Available Skill: {name}\n\n{content}".strip()


def display_message_override(metadata: Any) -> str | None:
    """Return a supported display-message override, including an empty one.

    Missing keys and non-string values in directly constructed or restored
    contexts keep the execution-content fallback. The runner normalizes a
    present non-string value to an authoritative empty string at ingress.
    """
    if not isinstance(metadata, dict) or "display_message" not in metadata:
        return None
    display = metadata["display_message"]
    if not isinstance(display, str):
        return None
    return display.strip()


def is_answer_or_dag_step_message(message: Any) -> bool:
    """Whether a user message answers a pending agent question or carries a
    DAG step, so it is never an independent top-level request."""
    metadata = getattr(message, "metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    return bool(
        metadata.get("response_to_waiting_for_user") or metadata.get("dag_step_id")
    )


def top_level_user_request(
    context: Any,
    *,
    user_message_limit: int | None = None,
) -> TopLevelUserRequest:
    """Return and persist the latest independent top-level user request.

    ``user_message_limit`` freezes selection to a checkpointed prefix when a
    later waiting response has already been appended to the root context.
    """
    messages = list(getattr(context, "messages", []) or [])
    if user_message_limit is not None:
        user_messages = [
            message for message in messages if getattr(message, "role", None) == "user"
        ]
        messages = user_messages[: max(0, user_message_limit)]
    for message in reversed(messages):
        if getattr(message, "role", None) != "user" or getattr(
            message, "hidden", False
        ):
            continue
        if is_answer_or_dag_step_message(message):
            continue
        if settled_interaction_id(message) is not None:
            # A host settle is plumbing, never an independent request, even
            # when it is stale and was not marked as an answer.
            continue
        metadata = getattr(message, "metadata", None)
        metadata = metadata if isinstance(metadata, dict) else {}

        execution_text = str(getattr(message, "content", "") or "").strip()
        display_text = display_message_override(metadata)
        if display_text is None:
            if not execution_text:
                continue
            request = TopLevelUserRequest(
                execution_text=execution_text,
                language_text=execution_text,
                display_state="missing",
            )
        else:
            request = TopLevelUserRequest(
                execution_text=execution_text,
                language_text=display_text,
                display_state="text" if display_text else "empty",
            )
        _persist_top_level_user_request(context, request)
        return request

    stored = _stored_top_level_user_request(context)
    if stored is not None:
        return TopLevelUserRequest(
            execution_text=stored.execution_text,
            language_text=stored.language_text,
            display_state=stored.display_state,
        )

    metadata = getattr(context, "metadata", None)
    task = metadata.get("task") if isinstance(metadata, dict) else None
    task_text = str(task or "").strip()
    request = TopLevelUserRequest(
        execution_text=task_text,
        language_text=task_text,
        display_state="missing",
    )
    _persist_top_level_user_request(context, request)
    return request


def latest_user_text(context: Any, *, prefer_display: bool = False) -> str:
    """Return the latest user turn's text.

    ``prefer_display`` returns what the user actually typed instead of the
    runtime-augmented execution prompt; language anchors must use it, work
    anchors must not.
    """
    for message in reversed(getattr(context, "messages", []) or []):
        if getattr(message, "role", None) == "user":
            if prefer_display:
                metadata = getattr(message, "metadata", None)
                display = (
                    metadata.get("display_message")
                    if isinstance(metadata, dict)
                    else None
                )
                if isinstance(display, str) and display.strip():
                    return display
            return str(getattr(message, "content", "") or "")
    task = context.metadata.get("task") if hasattr(context, "metadata") else None
    return str(task or "")


def _runtime_attr(runtime: Any | None, name: str) -> Any | None:
    if runtime is None:
        return None
    return getattr(runtime, name, None)


def _build_memory_context(
    existing_context: Any,
    query: str,
    memories: list[dict[str, Any]],
) -> str:
    if not memories:
        return str(existing_context or "")
    enhanced = enhance_goal_with_memory(query, memories)
    context_text = enhanced
    if query and enhanced.startswith(query):
        context_text = enhanced[len(query) :].lstrip()
    context_text = context_text.strip()
    if not context_text:
        context_text = enhanced
    if existing_context:
        existing = str(existing_context)
        if context_text in existing:
            return existing
        return f"{existing}\n\n{context_text}"
    return context_text


def _lookup_relevant_memories_with_context(
    memory_store: Any,
    query: str,
    category: str,
    include_general: bool,
    limit: int,
    similarity_threshold: float | None,
    user_id: Any | None,
    *,
    remaining: Callable[[], float] | None = None,
) -> list[dict[str, Any]]:
    token = current_user_id.set(user_id) if user_id is not None else None
    try:
        return lookup_relevant_memories(
            memory_store,
            query,
            category,
            include_general=include_general,
            limit=limit,
            similarity_threshold=similarity_threshold,
            remaining=remaining,
        )
    except Exception:
        if remaining is not None:
            # The channel path records a distinct failure outcome without
            # logging provider errors that can contain the user's query.
            raise
        logger.exception(
            "Failed to retrieve memories%s",
            " with user context" if user_id is not None else "",
        )
        return []
    finally:
        if token is not None:
            current_user_id.reset(token)


def _current_user_id() -> Any | None:
    return current_user_id.get()


def lookup_relevant_memories(
    memory_store: Any | None,
    query: str,
    category: str,
    *,
    include_general: bool = True,
    limit: int = 5,
    similarity_threshold: float | None = None,
    remaining: Callable[[], float] | None = None,
) -> list[dict[str, Any]]:
    if memory_store is None:
        return []

    filters: dict[str, Any] = {}
    if category:
        filters["category"] = category
    search = getattr(memory_store, "search", None)
    if not callable(search):
        return []

    with memory_lookup_embedding_cache():
        memories = search(
            query=query,
            k=limit,
            filters=filters or None,
            similarity_threshold=similarity_threshold,
        )
        # A full category page already fills ``memories[:limit]``, so the general
        # lookup below could only contribute rows that get truncated away. Skip it:
        # it can still expire or fail, and that failure would discard these
        # complete notes and cache an empty recall for the turn.
        if (
            include_general
            and category != "general"
            and len(memories) < limit
            and (remaining is None or remaining())
        ):
            # Keep ``k=limit`` while the page is partial: LanceDB post-filters ANN
            # results, so asking only for the missing rows can return nothing.
            memories.extend(
                search(
                    query=query,
                    k=limit,
                    filters={"category": "general"},
                    similarity_threshold=similarity_threshold,
                )
            )
    return [_memory_note_to_dict(memory) for memory in memories[:limit]]


def enhance_goal_with_memory(query: str, memories: list[dict[str, Any]]) -> str:
    if not memories:
        return query
    memory_lines = [
        f"- {str(memory.get('content') or '').strip()}"
        for memory in memories
        if str(memory.get("content") or "").strip()
    ]
    if not memory_lines:
        return query
    return f"{query}\n\nRelevant memory:\n" + "\n".join(memory_lines)


def _memory_note_to_dict(memory: Any) -> dict[str, Any]:
    if hasattr(memory, "model_dump"):
        return cast(dict[str, Any], memory.model_dump())
    if isinstance(memory, dict):
        return memory
    return {
        "id": getattr(memory, "id", None),
        "content": getattr(memory, "content", ""),
        "category": getattr(memory, "category", "general"),
        "metadata": getattr(memory, "metadata", {}),
    }
