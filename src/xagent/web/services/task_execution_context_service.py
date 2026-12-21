"""Helpers for deriving reusable cross-round execution context from persisted traces."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, cast

from sqlalchemy.orm import Session

from ...core.agent.context.skill_tool import (
    LOAD_SKILL_TOOL_NAME,
    normalize_loaded_skill_names,
)
from ...core.file_ref import build_file_id_ref
from ...core.utils.security import is_credential_key
from ...skills.library import SkillScopeContext
from ...skills.utils import create_skill_manager
from ..models.agent import Agent
from ..models.database import release_db_connection_if_clean
from ..models.task import Task, TraceEvent
from ..schemas.agent import PROMPT_CONTEXT_PRIMITIVES
from .client_error_messages import mask_provider_secrets
from .trace_event_types import (
    GENERAL_ERROR_EVENT_TYPES,
    STEP_GENERAL_ERROR_EVENT_TYPE,
    TASK_GENERAL_ERROR_EVENT_TYPE,
)

logger = logging.getLogger(__name__)

MAX_RECOVERED_SKILL_GUIDANCE_CHARS = 24_000
# Recovered guidance may only use a quarter of a known window; the rest is
# reserved for the system prompt, the user message and the response.
_RECOVERED_SKILL_WINDOW_DIVISOR = 4
_TOOL_TRACE_EVENT_TYPES = (
    "tool_execution_start",
    "tool_execution_end",
    "tool_execution_failed",
)


@dataclass(frozen=True)
class TaskExecutionRecoverySnapshot:
    """Detached DB portion of cross-round execution recovery.

    Skill content is intentionally absent: loading it is async filesystem/plugin
    work. The worker-side DB boundary only returns selected/loaded skill names
    and the owner scope; the event loop materializes them after the snapshot
    Session is closed.
    """

    messages: tuple[Dict[str, str], ...] = ()
    selected_skill_name: Optional[str] = None
    loaded_skill_names: tuple[str, ...] = ()
    user_id: Optional[int] = None
    allowed_skills: Optional[tuple[str, ...]] = None


_ALLOWED_SKILLS_UNSET = object()


def load_task_execution_recovery_snapshot_sync(
    db: Session,
    task_id: int,
    *,
    max_tool_events: int = 8,
    allowed_skills: Optional[Sequence[str]] | object = _ALLOWED_SKILLS_UNSET,
) -> TaskExecutionRecoverySnapshot:
    """Read the database-backed recovery inputs into detached primitives."""
    from .task_execution_event_writer import uses_execution_events

    user_id, task_allowed_skills = _task_skill_scope_fields(db, task_id)
    if allowed_skills is _ALLOWED_SKILLS_UNSET:
        resolved_allowed_skills = task_allowed_skills
    else:
        skills_override = cast(Optional[Sequence[str]], allowed_skills)
        resolved_allowed_skills = (
            tuple(skills_override) if skills_override is not None else None
        )
    if uses_execution_events(db, task_id):
        from .task_event_context_service import (
            load_task_event_loaded_skill_names,
            load_task_event_skill_name,
        )

        return TaskExecutionRecoverySnapshot(
            selected_skill_name=load_task_event_skill_name(db, task_id),
            loaded_skill_names=tuple(load_task_event_loaded_skill_names(db, task_id)),
            user_id=user_id,
            allowed_skills=resolved_allowed_skills,
        )
    return TaskExecutionRecoverySnapshot(
        messages=tuple(
            load_task_execution_context_messages(
                db,
                task_id,
                max_tool_events=max_tool_events,
            )
        ),
        selected_skill_name=load_task_recovered_skill_name(db, task_id),
        loaded_skill_names=tuple(
            loaded_skill_names_from_tool_events(_v1_tool_event_facts(db, task_id))
        ),
        user_id=user_id,
        allowed_skills=resolved_allowed_skills,
    )


def model_context_tokens(llm: Any) -> int | None:
    """The context window a built LLM already carries, without routing it."""
    for attribute in ("context_window", "recovery_context_window"):
        window = getattr(llm, attribute, None)
        if isinstance(window, int) and not isinstance(window, bool) and window > 0:
            return window
    return None


def _message_payload_bytes(messages: Iterable[Any]) -> int:
    """UTF-8 size of recovered messages, a conservative token upper bound."""
    total = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            total += len(content.encode("utf-8"))
        elif content is not None:
            total += len(json.dumps(content, ensure_ascii=False).encode("utf-8"))
    return total


async def materialize_task_execution_recovery_state(
    snapshot: TaskExecutionRecoverySnapshot,
    *,
    skill_scope_context: Any | None = None,
    allowed_skills: Sequence[str] | None = None,
    max_context_tokens: int | None = None,
    conversation_history: Sequence[Mapping[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Finish async skill loading after the DB snapshot has been detached."""
    # Duck-typed snapshots (test doubles) may implement only some fields.
    selected_name = (
        str(getattr(snapshot, "selected_skill_name", None) or "").strip() or None
    )
    scope = skill_scope_context
    user_id = getattr(snapshot, "user_id", None)
    if scope is None and user_id is not None:
        scope = SkillScopeContext(user_id=int(user_id))
    snapshot_allowed = getattr(snapshot, "allowed_skills", None)
    recovered_names = [
        name
        for name in getattr(snapshot, "loaded_skill_names", ()) or ()
        if name != selected_name
    ]
    # A legacy selection has no owner scope here, so keep it lazy: seeding it
    # would hide a same-named personal skill the owner could still load.
    legacy_skill_context = (
        await _load_skill_context_by_name(selected_name)
        if selected_name and scope is None
        else None
    )
    scoped_selection = selected_name if scope is not None else None
    # V2 keeps the projected transcript in conversation_history, so reserve it
    # here too or the early cap misses most of the outgoing prompt.
    reserved_chars = _message_payload_bytes(
        getattr(snapshot, "messages", ()) or ()
    ) + _message_payload_bytes(conversation_history or ())
    entries, loaded_names = await _render_recovered_skill_entries(
        [*recovered_names, *([scoped_selection] if scoped_selection else [])],
        skill_scope_context=scope,
        allowed_skills=(snapshot_allowed if allowed_skills is None else allowed_skills),
        max_context_tokens=max_context_tokens,
        reserved_chars=reserved_chars,
        lead_names=(scoped_selection,) if scoped_selection else (),
    )
    recovered_entries: List[tuple[str, str]] = []
    if legacy_skill_context:
        recovered_entries.append((selected_name or "", legacy_skill_context))
    recovered_entries.extend(entries)
    skill_context = "\n\n".join(text for _, text in recovered_entries) or None
    return {
        "messages": [
            dict(message) for message in getattr(snapshot, "messages", ()) or ()
        ],
        "skill_context": skill_context,
        "recovered_skill_entries": [
            {"name": name, "text": text} for name, text in recovered_entries
        ],
        "loaded_skill_names": list(loaded_names),
    }


def apply_task_execution_recovery_state(
    agent_service: Any,
    recovery_state: Dict[str, Any],
) -> None:
    """Publish a materialized recovery state onto a task-bound service."""
    agent_service.set_execution_context_messages(recovery_state.get("messages", []))
    agent_service.set_recovered_skill_context(recovery_state.get("skill_context"))
    set_entries = getattr(agent_service, "set_recovered_skill_entries", None)
    if callable(set_entries):
        set_entries(recovery_state.get("recovered_skill_entries"))
    set_loaded_names = getattr(agent_service, "set_recovered_loaded_skill_names", None)
    if callable(set_loaded_names):
        set_loaded_names(recovery_state.get("loaded_skill_names"))


async def load_task_execution_recovery_state(
    db: Session,
    task_id: int,
    *,
    max_tool_events: int = 8,
    max_context_tokens: int | None = None,
) -> Dict[str, Any]:
    """Load reusable execution recovery state for a task.

    Compatibility wrapper for callers that still own a Session. Task-runtime
    code should read :class:`TaskExecutionRecoverySnapshot` in its worker-owned
    setup snapshot, then call :func:`materialize_task_execution_recovery_state`.
    """
    snapshot = load_task_execution_recovery_snapshot_sync(
        db,
        task_id,
        max_tool_events=max_tool_events,
    )
    # Skill resolution opens its own Session; a clean read-only caller must
    # hand its pool slot back first or a 1-slot pool deadlocks.
    release_db_connection_if_clean(db)
    return await materialize_task_execution_recovery_state(
        snapshot,
        max_context_tokens=max_context_tokens,
    )


def load_task_loaded_skill_names(db: Session, task_id: int) -> List[str]:
    """Successful ``load_skill`` names to keep materialized across turns."""
    from .task_execution_event_writer import uses_execution_events

    if uses_execution_events(db, task_id):
        from .task_event_context_service import load_task_event_loaded_skill_names

        return load_task_event_loaded_skill_names(db, task_id)
    return loaded_skill_names_from_tool_events(_v1_tool_event_facts(db, task_id))


async def load_loaded_skill_guidance_by_names(
    skill_names: Sequence[str],
    *,
    skill_scope_context: Any | None = None,
    allowed_skills: Sequence[str] | None = None,
    skill_manager: Any | None = None,
    max_chars: int = MAX_RECOVERED_SKILL_GUIDANCE_CHARS,
    max_context_tokens: int | None = None,
    reserved_chars: int = 0,
    lead_names: Sequence[str] = (),
) -> tuple[Optional[str], tuple[str, ...]]:
    """Render recovered skill guidance within a fixed byte budget.

    Fails closed without a scope or explicit manager. Returns only the names
    actually materialized, so over-budget or missing skills stay lazy.
    ``lead_names`` render first and are served first under a tight budget.
    """
    entries, materialized = await _render_recovered_skill_entries(
        skill_names,
        skill_scope_context=skill_scope_context,
        allowed_skills=allowed_skills,
        skill_manager=skill_manager,
        max_chars=max_chars,
        max_context_tokens=max_context_tokens,
        reserved_chars=reserved_chars,
        lead_names=lead_names,
    )
    if not entries:
        return None, ()
    return "\n\n".join(text for _, text in entries), materialized


async def _render_recovered_skill_entries(
    skill_names: Sequence[str],
    *,
    skill_scope_context: Any | None = None,
    allowed_skills: Sequence[str] | None = None,
    skill_manager: Any | None = None,
    max_chars: int = MAX_RECOVERED_SKILL_GUIDANCE_CHARS,
    max_context_tokens: int | None = None,
    reserved_chars: int = 0,
    lead_names: Sequence[str] = (),
) -> tuple[List[tuple[str, str]], tuple[str, ...]]:
    if skill_scope_context is None and skill_manager is None:
        return [], ()
    names = normalize_loaded_skill_names(skill_names)
    if allowed_skills is not None:
        allowed = set(allowed_skills)
        names = [name for name in names if name in allowed]
    budget = max_chars
    if isinstance(max_context_tokens, int) and max_context_tokens > 0:
        # One UTF-8 byte is at least one token in the worst case, so byte
        # length is a safe upper bound that needs no tokenizer.
        available = max_context_tokens // _RECOVERED_SKILL_WINDOW_DIVISOR
        budget = min(budget, max(0, available - max(0, int(reserved_chars))))
    if not names or budget <= 0:
        return [], ()
    lead = [name for name in normalize_loaded_skill_names(lead_names) if name in names]
    lead_set = set(lead)
    # Newest first, so under a tight budget the latest skills survive.
    ordered = [*lead, *(name for name in reversed(names) if name not in lead_set)]
    if skill_manager is None:
        resolved = await asyncio.to_thread(
            _create_and_resolve_skills_sync, skill_scope_context, ordered
        )
    else:
        resolved = [
            (name, await _get_skill_or_none(skill_manager, name)) for name in ordered
        ]

    rendered: List[tuple[str, str]] = []
    remaining = budget
    for name, skill in resolved:
        if not isinstance(skill, dict):
            continue
        text = _build_skill_context(skill)
        cost = len(text.encode("utf-8")) + (2 if rendered else 0)
        if cost > remaining:
            continue
        rendered.append((name, text))
        remaining -= cost
    if not rendered:
        return [], ()
    lead_count = 0
    while lead_count < len(rendered) and rendered[lead_count][0] in lead_set:
        lead_count += 1
    head = rendered[:lead_count]
    tail = list(reversed(rendered[lead_count:]))
    entries = [*head, *tail]
    return entries, tuple(name for name, _ in entries)


async def _get_skill_or_none(skill_manager: Any, name: str) -> Any:
    try:
        return await skill_manager.get_skill(name)
    except Exception:
        logger.warning("Failed to load recovered skill %s", name, exc_info=True)
        return None


def _create_and_resolve_skills_sync(
    skill_scope_context: Any, names: Sequence[str]
) -> list[tuple[str, Any]]:
    """Resolve skills on a worker thread: the manager scans skill roots on disk."""

    async def _resolve() -> list[tuple[str, Any]]:
        manager = create_skill_manager(context=skill_scope_context)
        return [(name, await _get_skill_or_none(manager, name)) for name in names]

    return asyncio.run(_resolve())


def loaded_skill_names_from_tool_events(
    events: Iterable[tuple[str, str, Dict[str, Any]]],
) -> List[str]:
    """Successful ``load_skill`` calls in last-seen order.

    Items are ``(kind, identity, data)``. Failed calls and unmatched or
    unclosed attempts are ignored.
    """
    starts: Dict[str, Dict[str, Any]] = {}
    names: List[str] = []
    for kind, identity, data in events:
        if kind == "tool_execution_start":
            starts[identity] = data
            continue
        start = starts.pop(identity, None)
        if start is None or kind == "tool_execution_failed":
            continue
        if not bool(data.get("success", True)):
            continue
        name = _tool_loaded_skill_name(data) or _tool_loaded_skill_name(start)
        if name:
            names.append(name)
    return normalize_loaded_skill_names(names)


def _tool_loaded_skill_name(data: Dict[str, Any]) -> Optional[str]:
    if str(data.get("tool_name") or "").strip() != LOAD_SKILL_TOOL_NAME:
        return None
    params = data.get("tool_params")
    name = params.get("skill_name") if isinstance(params, dict) else None
    if not name:
        result = data.get("result")
        name = result.get("skill_name") if isinstance(result, dict) else None
    return str(name or "").strip() or None


def _v1_tool_event_facts(
    db: Session, task_id: int
) -> List[tuple[str, str, Dict[str, Any]]]:
    # Every V1 tool event carries ``tool_name`` at the payload's top level;
    # filter in SQL so the scan stays bounded (portable JSON extraction).
    rows = (
        db.query(TraceEvent)
        .filter(
            TraceEvent.task_id == task_id,
            TraceEvent.build_id.is_(None),
            TraceEvent.event_type.in_(_TOOL_TRACE_EVENT_TYPES),
            TraceEvent.data["tool_name"].as_string() == LOAD_SKILL_TOOL_NAME,
        )
        .order_by(TraceEvent.timestamp, TraceEvent.id)
        .all()
    )
    facts: List[tuple[str, str, Dict[str, Any]]] = []
    for row in rows:
        data: Dict[str, Any] = row.data if isinstance(row.data, dict) else {}
        facts.append((str(row.event_type), _tool_trace_identity(row, data), data))
    return facts


def _tool_trace_identity(row: TraceEvent, data: Dict[str, Any]) -> str:
    attempt = str(data.get("tool_attempt_id") or "").strip()
    if attempt:
        return attempt
    invocation = str(data.get("invocation_id") or "").strip()
    if invocation:
        return f"invocation:{invocation}"
    return f"{row.step_id or ''}:{data.get('tool_call_id') or row.id}"


def _task_skill_scope_fields(
    db: Session, task_id: int
) -> tuple[Optional[int], Optional[tuple[str, ...]]]:
    row = (
        db.query(Task.user_id, Task.agent_id, Task.agent_config)
        .filter(Task.id == task_id)
        .first()
    )
    if row is None:
        return None, None
    user_id = int(row[0]) if row[0] is not None else None
    # The live runtime's allowlist is Agent.skills for agent-backed tasks;
    # Task.agent_config is only the client create payload.
    agent = (
        db.query(Agent.skills).filter(Agent.id == row[1]).first()
        if row[1] is not None
        else None
    )
    if agent is not None:
        skills = agent[0] if isinstance(agent[0], list) else []
        return user_id, tuple(str(name) for name in skills if isinstance(name, str))
    return user_id, allowed_skills_from_agent_config(row[2])


def allowed_skills_from_agent_config(agent_config: Any) -> Optional[tuple[str, ...]]:
    """The run's skill allowlist; ``None`` means unrestricted."""
    if not isinstance(agent_config, dict):
        return None
    skills = agent_config.get("skills")
    if not isinstance(skills, list):
        return None
    return tuple(str(name) for name in skills if isinstance(name, str))


def load_task_execution_context_messages(
    db: Session,
    task_id: int,
    *,
    max_tool_events: int = 8,
) -> List[Dict[str, str]]:
    """Load reusable prior execution context for a task as planner-visible messages."""
    trace_events = (
        db.query(TraceEvent)
        .filter(
            TraceEvent.task_id == task_id,
            TraceEvent.build_id.is_(None),
            TraceEvent.event_type == "tool_execution_end",
        )
        .order_by(TraceEvent.timestamp.desc(), TraceEvent.id.desc())
        .limit(max_tool_events)
        .all()
    )

    tool_summaries: List[str] = []
    seen_summaries: set[str] = set()

    for trace_event in trace_events:
        data: Dict[str, Any] = (
            trace_event.data if isinstance(trace_event.data, dict) else {}
        )
        summary = summarize_tool_event(data)
        if not summary or summary in seen_summaries:
            continue
        seen_summaries.add(summary)
        tool_summaries.append(summary)

    failure_summary = load_latest_execution_failure_summary(db, task_id)
    if not tool_summaries and not failure_summary:
        return []

    tool_summaries.reverse()
    context_lines = []
    if failure_summary:
        context_lines.append(failure_summary)
    context_lines.extend(tool_summaries)
    content = (
        "=== Previous Execution Context ===\n"
        "Prior execution context for this task. Reuse when relevant; rerun only if needed.\n"
        + "\n".join(context_lines)
    )
    return [{"role": "system", "content": content}]


async def load_task_recovered_skill_context(db: Session, task_id: int) -> Optional[str]:
    """Load the latest selected skill context for a task, if any."""
    skill_name = load_task_recovered_skill_name(db, task_id)
    if not skill_name:
        return None

    return await _load_skill_context_by_name(skill_name)


def load_task_recovered_skill_name(db: Session, task_id: int) -> Optional[str]:
    """Return the latest selected skill name without performing async I/O."""
    trace_event = (
        db.query(TraceEvent)
        .filter(
            TraceEvent.task_id == task_id,
            TraceEvent.build_id.is_(None),
            TraceEvent.event_type == "skill_select_end",
        )
        .order_by(TraceEvent.timestamp.desc(), TraceEvent.id.desc())
        .first()
    )
    if trace_event is None or not isinstance(trace_event.data, dict):
        return None

    selected = bool(trace_event.data.get("selected", False))
    skill_name = str(trace_event.data.get("skill_name") or "").strip()
    if not selected or not skill_name:
        return None
    return skill_name


_BINARY_MAGIC_PREFIXES = (
    "\x89PNG",
    "\xff\xd8\xff",
    "GIF87a",
    "GIF89a",
    "%PDF",
    "PK\x03\x04",
)
_DATA_URL_RE = re.compile(r"^data:[^;]+;base64,", re.IGNORECASE)


def summarize_tool_event(data: Dict[str, Any]) -> Optional[str]:
    """Summarize a persisted tool execution event into reusable context text."""
    tool_name = str(data.get("tool_name") or "").strip()
    if not tool_name:
        return None

    if not bool(data.get("success", True)):
        return None

    result = data.get("result")
    summary = _summarize_generic_result(result)
    # Identifiers such as spreadsheet_id live only in the call arguments, so
    # the next round cannot resume without them.
    params_summary = _summarize_tool_params(data.get("tool_params"))
    if not summary:
        if not params_summary:
            return None
        return (
            f"- Tool {tool_name} previously returned no output "
            f"(tool_params: {params_summary})"
        )
    if params_summary:
        summary = f"{summary} (tool_params: {params_summary})"
    return f"- Tool {tool_name} previously returned: {summary}"


def _summarize_tool_params(
    params: Any,
    *,
    max_length: int = 120,
) -> Optional[str]:
    """Render only identifier-like arguments as a JSON object.

    The resumed round needs these to find the resource again; the credential
    screens on key names and values are a backstop, not a guarantee.
    """
    if not isinstance(params, dict):
        return None
    candidates = [
        (str(key), value)
        for key, value in params.items()
        if _is_identifier_param_name(str(key))
        and not is_credential_key(str(key))
        and _is_param_scalar(value)
        and not _looks_like_secret_value(value)
    ]
    ordered = sorted(candidates, key=lambda item: len(str(item[1])))
    summary: Dict[str, Any] = {}
    for key, value in ordered:
        candidate = {**summary, key: value}
        # A field too long for the budget may still be followed by a shorter
        # key that fits, so skip it instead of stopping.
        if len(json.dumps(candidate, ensure_ascii=False)) > max_length:
            continue
        summary = candidate
    return json.dumps(summary, ensure_ascii=False) if summary else None


def _is_param_scalar(value: Any) -> bool:
    if not isinstance(value, PROMPT_CONTEXT_PRIMITIVES):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    return str(value).strip() != ""


def _looks_like_secret_value(value: Any) -> bool:
    text = str(value)
    return mask_provider_secrets(text) != text


_IDENTIFIER_PARAM_SUFFIXES = ("id", "key", "name", "range", "path", "url", "query")


def _is_identifier_param_name(name: str) -> bool:
    return name.strip().lower().endswith(_IDENTIFIER_PARAM_SUFFIXES)


def load_latest_execution_failure_summary(
    db: Session,
    task_id: int,
) -> Optional[str]:
    """Load a concise anchor for the latest failed execution, if any."""
    trace_event = (
        db.query(TraceEvent)
        .filter(
            TraceEvent.task_id == task_id,
            TraceEvent.build_id.is_(None),
            TraceEvent.event_type.in_(("dag_execute_end", *GENERAL_ERROR_EVENT_TYPES)),
        )
        .order_by(TraceEvent.timestamp.desc(), TraceEvent.id.desc())
        .first()
    )
    if trace_event is None or not isinstance(trace_event.data, dict):
        return None
    return summarize_execution_failure_event(
        trace_event.data,
        event_type=str(trace_event.event_type or ""),
    )


def summarize_execution_failure_event(
    data: Dict[str, Any],
    *,
    event_type: str | None = None,
) -> Optional[str]:
    result = data.get("result") if isinstance(data.get("result"), dict) else data
    if not isinstance(result, dict):
        return None

    success = result.get("success")
    status = str(result.get("status") or data.get("status") or "").strip()
    failure_is_proven = event_type in {
        TASK_GENERAL_ERROR_EVENT_TYPE,
        STEP_GENERAL_ERROR_EVENT_TYPE,
    }
    if (
        not failure_is_proven
        and success is not False
        and status not in {"failed", "error"}
    ):
        return None

    failure_reason = str(result.get("failure_reason") or "").strip()
    failed_step_id = str(result.get("failed_step_id") or "").strip()

    details: list[str] = []
    if failed_step_id:
        details.append(f"step={failed_step_id}")
    if failure_reason:
        details.append(f"reason={failure_reason}")
    if not details:
        return "- Previous execution failed."
    return "- Previous execution failed: " + "; ".join(details)


def _summarize_generic_result(result: Any, max_length: int = 240) -> Optional[str]:
    if result is None:
        return None
    file_links = _collect_file_reference_links(result)
    compact_result = _compact_preview_value(result)
    if isinstance(compact_result, str):
        preview = compact_result.strip()
    else:
        try:
            preview = json.dumps(compact_result, ensure_ascii=False)
        except Exception:
            preview = str(compact_result).strip()

    file_summary = f"files: {', '.join(file_links)}" if file_links else ""
    if not preview:
        return file_summary or None
    if not file_summary:
        if len(preview) > max_length:
            return preview[: max_length - 3] + "..."
        return preview

    # FileRefs are durable execution state. Keep their canonical markdown links
    # intact and spend only the remaining preview budget on verbose provider
    # payloads (video URLs commonly appear before file_ref in tool results).
    separator = "; result: "
    remaining = max_length - len(file_summary) - len(separator)
    if remaining <= 3:
        return file_summary
    if len(preview) > remaining:
        preview = preview[: remaining - 3] + "..."
    return file_summary + separator + preview


_MARKDOWN_FILE_LINK_RE = re.compile(r"!?\[[^\]]*\]\((file:[^)\s]+)\)")


def _collect_file_reference_links(value: Any, *, limit: int = 5) -> List[str]:
    """Collect exact model-facing FileRef links from a nested tool result."""
    links: List[str] = []
    seen: set[str] = set()

    def add(link: str) -> None:
        normalized = link.strip()
        if not normalized or normalized in seen or len(links) >= limit:
            return
        seen.add(normalized)
        links.append(normalized)

    def visit(item: Any, depth: int = 0) -> None:
        if depth > 8 or len(links) >= limit:
            return
        if isinstance(item, dict):
            file_id = str(item.get("file_id") or "").strip()
            filename = str(item.get("filename") or item.get("name") or "").strip()
            markdown_link = item.get("markdown_link")
            if isinstance(markdown_link, str):
                matches = _MARKDOWN_FILE_LINK_RE.findall(markdown_link)
                if matches:
                    add(markdown_link)
            elif file_id and filename:
                try:
                    add(f"[{filename}]({build_file_id_ref(file_id)})")
                except ValueError:
                    pass

            for key, nested in item.items():
                if key in {"raw", "raw_response", "content", "video_url"}:
                    continue
                if isinstance(nested, (dict, list, tuple)):
                    visit(nested, depth + 1)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                visit(nested, depth + 1)

    visit(value)
    return links


def _compact_preview_value(value: Any, *, max_string_length: int = 160) -> Any:
    if isinstance(value, str):
        return _compact_preview_string(value, max_string_length=max_string_length)
    if isinstance(value, list):
        return [
            _compact_preview_value(item, max_string_length=max_string_length)
            for item in value[:20]
        ]
    if isinstance(value, dict):
        compact: Dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            compact[key_text] = _compact_preview_value(
                item,
                max_string_length=max_string_length,
            )
        return compact
    return value


def _compact_preview_string(value: str, *, max_string_length: int) -> str:
    text = value.strip()
    if not text:
        return text
    if _looks_like_binary_or_encoded_payload(text):
        return f"[non-text payload omitted; {len(value)} characters]"
    if len(text) > max_string_length:
        return text[: max_string_length - 3] + "..."
    return text


def _looks_like_binary_or_encoded_payload(value: str) -> bool:
    if value.startswith(_BINARY_MAGIC_PREFIXES):
        return True
    if _DATA_URL_RE.match(value):
        return True

    sample = value[:4096]
    if not sample:
        return False

    control_chars = 0
    for char in sample:
        codepoint = ord(char)
        if char in "\n\r\t":
            continue
        if codepoint < 32 or 0x80 <= codepoint <= 0x9F:
            control_chars += 1

    return control_chars / max(len(sample), 1) > 0.02


async def _load_skill_context_by_name(skill_name: str) -> Optional[str]:
    skill_manager = create_skill_manager()
    skill = await skill_manager.get_skill(skill_name)
    if not skill:
        return None
    return _build_skill_context(skill)


def _build_skill_context(skill: Dict[str, Any]) -> str:
    content = str(skill.get("content", "")).strip()
    return f"## Available Skill: {skill['name']}\n\n{content}"
