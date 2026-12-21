"""Helpers for deriving reusable cross-round execution context from persisted traces."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, cast

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ...core.agent.context.enrichment import build_skill_context
from ...core.agent.context.execution import count_request_tokens
from ...core.agent.context.skill_tool import (
    LOAD_SKILL_TOOL_NAME,
    normalize_loaded_skill_names,
)
from ...core.file_ref import build_file_id_ref
from ...core.utils.security import is_credential_key
from ...skills.library import SkillScopeContext
from ...skills.utils import create_skill_manager
from ..models.task import Task, TraceEvent
from ..schemas.agent import PROMPT_CONTEXT_PRIMITIVES
from .client_error_messages import mask_provider_secrets
from .trace_event_types import (
    GENERAL_ERROR_EVENT_TYPES,
    STEP_GENERAL_ERROR_EVENT_TYPE,
    TASK_GENERAL_ERROR_EVENT_TYPE,
)

logger = logging.getLogger(__name__)

# Aggregate prompt budget for inherited skill guidance: whole bodies are
# admitted in order while they fit, and omitted names stay lazy-loadable.
MAX_RECOVERED_SKILL_GUIDANCE_CHARS = 32_000
# Guidance is static system text compaction cannot remove; a quarter of the
# resolved window leaves room for the system prompt, history and output.
RECOVERED_SKILL_GUIDANCE_WINDOW_SHARE = 0.25


def _recovered_guidance_tokens(text: str) -> int:
    try:
        return max(1, count_request_tokens(text))
    except Exception:  # noqa: BLE001 - a missing encoding must not drop guidance
        # Over-count CJK rather than fall back to a 4-chars-per-token guess.
        ascii_chars = sum(1 for char in text if char.isascii())
        return max(1, ascii_chars // 3 + (len(text) - ascii_chars) * 2)


def recovered_skill_guidance_token_budget(context_window: Any) -> int | None:
    if isinstance(context_window, int) and context_window > 0:
        return max(1, int(context_window * RECOVERED_SKILL_GUIDANCE_WINDOW_SHARE))
    return None


def _minimum_router_candidate_window(llm: Any) -> int | None:
    getter = getattr(llm, "candidate_context_windows", None)
    if not callable(getter):
        return None
    try:
        windows = getter()
    except Exception:  # noqa: BLE001 - an unusable getter yields no budget
        return None
    if not isinstance(windows, (tuple, list)) or not windows:
        return None
    if any(
        not isinstance(window, int) or isinstance(window, bool) or window <= 0
        for window in windows
    ):
        return None
    return cast(int, min(windows))


def recovered_guidance_token_budget(agent_service: Any) -> int | None:
    """Token ceiling from the agent's resolved model window.

    A virtual Auto router has no window of its own; its smallest candidate
    window bounds every call it can make.
    """
    llm = getattr(agent_service, "llm", None)
    window = getattr(llm, "context_window", None)
    if not (isinstance(window, int) and window > 0):
        window = _minimum_router_candidate_window(llm)
    return recovered_skill_guidance_token_budget(window)


@dataclass(frozen=True)
class TaskExecutionRecoverySnapshot:
    """Detached DB portion of cross-round execution recovery.

    Skill content is intentionally absent: loading it is async filesystem/plugin
    work. The worker-side DB boundary returns names at the transcript boundary;
    the event loop materializes them under the receiving task's scope.
    """

    messages: tuple[Dict[str, str], ...] = ()
    selected_skill_name: Optional[str] = None
    loaded_skill_names: tuple[str, ...] = ()
    skill_scope_user_id: Optional[int] = None
    allowed_skills: Optional[tuple[str, ...]] = None


def _load_skill_result_already_loaded(data: Dict[str, Any]) -> bool:
    if data.get("already_loaded") is True:
        return True
    result = data.get("result")
    return isinstance(result, dict) and result.get("already_loaded") is True


_DURABLE_PAIRING_FIELDS = ("invocation_id", "tool_attempt_id")


def _durable_pairing_key(data: Dict[str, Any]) -> Optional[tuple[str, str]]:
    for field in _DURABLE_PAIRING_FIELDS:
        value = str(data.get(field) or "").strip()
        if value:
            return field, value
    return None


def _terminal_skill_name(data: Dict[str, Any]) -> str:
    """The skill a ``load_skill`` terminal names, from its own payload only.

    A rolling ``tool_call_id`` can pair a terminal with an orphaned start left
    by an earlier run, so an identity-less terminal is never attributed from a
    start. Every successful terminal carries the name in ``result``;
    ``tool_params`` is the same call's own arguments.
    """
    for source in (data.get("result"), data):
        if isinstance(source, dict):
            name = str(source.get("skill_name") or "").strip()
            if name:
                return name
        elif isinstance(source, str) and source.lstrip().startswith("{"):
            try:
                parsed = json.loads(source)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                name = str(parsed.get("skill_name") or "").strip()
                if name:
                    return name
    params = data.get("tool_params")
    if isinstance(params, dict):
        return str(params.get("skill_name") or "").strip()
    return ""


def loaded_skill_names_from_tool_events(
    events: Iterable[tuple[str, Dict[str, Any]]],
) -> List[str]:
    """Skill names newly loaded by successful ``load_skill`` calls.

    Starts and outcomes are paired in event order per durable identity, so a
    failed attempt never cancels a later success that reuses the same rolling
    ``tool_call_id``.
    """
    open_starts: dict[tuple[str, str], deque[str]] = {}
    names: List[str] = []
    seen: set[str] = set()

    def record(skill_name: str) -> None:
        if skill_name and skill_name not in seen:
            seen.add(skill_name)
            names.append(skill_name)

    for kind, data in events:
        if str(data.get("tool_name") or "") != LOAD_SKILL_TOOL_NAME:
            continue
        if kind == "tool_execution_start":
            params = data.get("tool_params")
            skill_name = (
                str(params.get("skill_name") or "").strip()
                if isinstance(params, dict)
                else ""
            )
            key = _durable_pairing_key(data)
            if key is not None:
                open_starts.setdefault(key, deque()).append(skill_name)
            continue
        if kind not in ("tool_execution_end", "tool_execution_failed"):
            continue
        key = _durable_pairing_key(data)
        start_name = ""
        if key is not None and open_starts.get(key):
            start_name = open_starts[key].popleft()
        if kind == "tool_execution_failed":
            continue
        if (
            _load_skill_result_already_loaded(data)
            or data.get("success") is False
            or data.get("is_error") is True
        ):
            continue
        record(_terminal_skill_name(data) or start_name)
    return names


def allowed_skills_from_agent_config(agent_config: Any) -> Optional[tuple[str, ...]]:
    if not isinstance(agent_config, dict):
        return None
    raw_skills = agent_config.get("skills")
    if not isinstance(raw_skills, list):
        return None
    return tuple(str(name) for name in raw_skills)


def _load_task_recovery_scope(
    db: Session, task_id: int
) -> tuple[bool, Optional[int], Optional[tuple[str, ...]]]:
    row = db.execute(
        select(
            Task.conversation_storage_version,
            Task.user_id,
            Task.agent_config,
        ).where(Task.id == task_id)
    ).first()
    if row is None:
        return False, None, None
    version, user_id, agent_config = row
    return (
        version == 2,
        int(user_id) if user_id is not None else None,
        allowed_skills_from_agent_config(agent_config),
    )


def load_task_execution_recovery_snapshot_sync(
    db: Session,
    task_id: int,
    *,
    max_tool_events: int = 8,
    before_message_id: Optional[int] = None,
    before_turn_id: Optional[str] = None,
) -> TaskExecutionRecoverySnapshot:
    """Read the database-backed recovery inputs into detached primitives."""
    uses_v2, skill_scope_user_id, allowed_skills = _load_task_recovery_scope(
        db, task_id
    )
    if uses_v2:
        from .task_event_context_service import (
            load_task_event_loaded_skill_names,
            load_task_event_skill_name,
        )

        return TaskExecutionRecoverySnapshot(
            selected_skill_name=load_task_event_skill_name(
                db,
                task_id,
                before_message_id=before_message_id,
                before_turn_id=before_turn_id,
            ),
            loaded_skill_names=tuple(
                load_task_event_loaded_skill_names(
                    db,
                    task_id,
                    before_message_id=before_message_id,
                    before_turn_id=before_turn_id,
                )
            ),
            skill_scope_user_id=skill_scope_user_id,
            allowed_skills=allowed_skills,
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
            _load_v1_loaded_skill_names(
                db,
                task_id,
                before_trace_id=(
                    _v1_admission_trace_horizon(db, task_id)
                    if before_message_id is not None
                    else None
                ),
            )
        ),
        skill_scope_user_id=skill_scope_user_id,
        allowed_skills=allowed_skills,
    )


async def materialize_task_execution_recovery_state(
    snapshot: TaskExecutionRecoverySnapshot,
    *,
    skill_scope_context: SkillScopeContext | None = None,
    allowed_skills: Sequence[str] | None = None,
    max_tokens: int | None = None,
) -> Dict[str, Any]:
    """Finish async skill loading after the DB snapshot has been detached."""
    scope = skill_scope_context
    if scope is None and snapshot.skill_scope_user_id is not None:
        from .skill_runtime import build_detached_skill_scope

        scope = build_detached_skill_scope(user_id=int(snapshot.skill_scope_user_id))
    effective_allowed = allowed_skills
    if effective_allowed is None and snapshot.allowed_skills is not None:
        effective_allowed = list(snapshot.allowed_skills)
    allowed_set = set(effective_allowed) if effective_allowed is not None else None

    # Durable history survives a budget omission; only the names admitted into
    # the prompt are used to hide entries from the lazy index.
    durable_names = normalize_loaded_skill_names(snapshot.loaded_skill_names)
    names: List[str] = []
    selected_name = snapshot.selected_skill_name
    if selected_name and (allowed_set is None or selected_name in allowed_set):
        names.append(selected_name)
    # Detached snapshots must not load user skills without a scope.
    if scope is not None:
        names.extend(name for name in durable_names if name not in names)

    skill_context = None
    loaded_names: List[str] = []
    skill_manager = None
    try:
        if names:
            skill_manager = create_skill_manager(context=scope)
            skill_context, loaded_names = await load_loaded_skill_guidance_by_names(
                names,
                skill_scope_context=scope,
                allowed_skills=effective_allowed,
                max_tokens=max_tokens,
                skill_manager=skill_manager,
            )
    except Exception:
        logger.warning(
            "Failed to materialize recovered skill context; continuing without guidance",
            exc_info=True,
        )
        skill_context = None
        loaded_names = []
        skill_manager = None
    return {
        "messages": [dict(message) for message in snapshot.messages],
        "skill_context": skill_context,
        "loaded_skill_names": loaded_names,
        "durable_loaded_skill_names": durable_names,
        # Handed to this turn's runner so the inventory is not read twice.
        "skill_manager": skill_manager,
    }


_MATERIALIZED_RECOVERY_ATTR = "_materialized_execution_recovery"


async def materialize_task_execution_recovery_once(
    agent_service: Any,
    snapshot: TaskExecutionRecoverySnapshot,
) -> Dict[str, Any]:
    """Materialize one turn's snapshot at most once across cold and warm paths.

    Cold builds materialize here already; the turn path reuses that result only
    for the same snapshot object, so warm turns still refresh a new snapshot.
    """
    max_tokens = recovered_guidance_token_budget(agent_service)
    cached = getattr(agent_service, _MATERIALIZED_RECOVERY_ATTR, None)
    if cached is not None and cached[0] is snapshot and cached[1] == max_tokens:
        return cast(Dict[str, Any], cached[2])
    state = await materialize_task_execution_recovery_state(
        snapshot,
        max_tokens=max_tokens,
    )
    setattr(agent_service, _MATERIALIZED_RECOVERY_ATTR, (snapshot, max_tokens, state))
    return state


def apply_task_execution_recovery_state(
    agent_service: Any,
    recovery_state: Dict[str, Any],
) -> None:
    agent_service.set_execution_context_messages(recovery_state.get("messages", []))
    agent_service.set_recovered_skill_context(recovery_state.get("skill_context"))
    set_loaded_names = getattr(agent_service, "set_recovered_loaded_skill_names", None)
    if callable(set_loaded_names):
        set_loaded_names(recovery_state.get("loaded_skill_names") or [])
    set_durable_names = getattr(
        agent_service, "set_recovered_durable_loaded_skill_names", None
    )
    if callable(set_durable_names):
        set_durable_names(recovery_state.get("durable_loaded_skill_names") or [])
    # One owner-scoped manager per turn; the runner clears it after use.
    set_skill_manager = getattr(agent_service, "set_recovered_skill_manager", None)
    if callable(set_skill_manager):
        set_skill_manager(recovery_state.get("skill_manager"))


async def load_task_execution_recovery_state(
    db: Session,
    task_id: int,
    *,
    max_tool_events: int = 8,
    max_tokens: int | None = None,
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
    return await materialize_task_execution_recovery_state(
        snapshot, max_tokens=max_tokens
    )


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


def _v1_trace_horizon(
    db: Session, task_id: int, before_message_id: int
) -> tuple[bool, Optional[int], Any]:
    """Trace-id horizon of the turn that admitted ``before_message_id``.

    Trace timestamps keep fractional seconds while SQLite message timestamps
    truncate to one second, so the admission ``user_message`` event id — which
    shares the transcript row's ``turn_id`` — is the durable same-second order.
    """
    from ..models.chat_message import TaskChatMessage

    row = (
        db.query(TaskChatMessage.turn_id, TaskChatMessage.created_at)
        .filter(
            TaskChatMessage.id == before_message_id,
            TaskChatMessage.task_id == task_id,
        )
        .first()
    )
    if row is None:
        return False, None, None
    turn_id, created_at = row
    if turn_id:
        boundary = (
            db.query(TraceEvent.id)
            .filter(
                TraceEvent.task_id == task_id,
                TraceEvent.build_id.is_(None),
                TraceEvent.event_type == "user_message",
                TraceEvent.data["turn_id"].as_string() == str(turn_id),
            )
            .order_by(TraceEvent.id.asc())
            .first()
        )
        if boundary is not None:
            return True, int(boundary[0]) - 1, created_at
    return True, None, created_at


def _v1_admission_trace_horizon(db: Session, task_id: int) -> Optional[int]:
    """Last committed trace id before this turn's execution starts."""
    horizon = (
        db.query(func.max(TraceEvent.id))
        .filter(
            TraceEvent.task_id == task_id,
            TraceEvent.build_id.is_(None),
        )
        .scalar()
    )
    return int(horizon) if horizon is not None else None


def _load_v1_loaded_skill_names(
    db: Session,
    task_id: int,
    *,
    before_message_id: Optional[int] = None,
    before_trace_id: Optional[int] = None,
) -> List[str]:
    query = db.query(TraceEvent).filter(
        TraceEvent.task_id == task_id,
        TraceEvent.build_id.is_(None),
        TraceEvent.data["tool_name"].as_string() == LOAD_SKILL_TOOL_NAME,
        TraceEvent.event_type.in_(
            (
                "tool_execution_start",
                "tool_execution_end",
                "tool_execution_failed",
            )
        ),
    )
    if before_trace_id is not None:
        query = query.filter(TraceEvent.id <= before_trace_id)
    elif before_message_id is not None:
        found, trace_id, created_at = _v1_trace_horizon(db, task_id, before_message_id)
        if not found:
            return []
        if trace_id is not None:
            query = query.filter(TraceEvent.id <= trace_id)
        elif created_at is not None:
            query = query.filter(TraceEvent.timestamp < created_at)
    trace_events = query.order_by(TraceEvent.timestamp.asc(), TraceEvent.id.asc()).all()
    return loaded_skill_names_from_tool_events(
        (
            str(trace_event.event_type),
            trace_event.data if isinstance(trace_event.data, dict) else {},
        )
        for trace_event in trace_events
    )


def load_task_loaded_skill_names(
    db: Session,
    task_id: int,
    *,
    before_message_id: Optional[int] = None,
    before_trace_id: Optional[int] = None,
) -> List[str]:
    """Names of skills the task loaded successfully through ``load_skill``."""
    from .task_execution_event_writer import uses_execution_events

    if uses_execution_events(db, task_id):
        from .task_event_context_service import load_task_event_loaded_skill_names

        return load_task_event_loaded_skill_names(
            db, task_id, before_message_id=before_message_id
        )
    return _load_v1_loaded_skill_names(
        db,
        task_id,
        before_message_id=before_message_id,
        before_trace_id=before_trace_id,
    )


async def load_loaded_skill_guidance_by_names(
    skill_names: Sequence[str],
    *,
    skill_scope_context: SkillScopeContext | None = None,
    allowed_skills: Sequence[str] | None = None,
    max_chars: int = MAX_RECOVERED_SKILL_GUIDANCE_CHARS,
    max_tokens: int | None = None,
    skill_manager: Any | None = None,
) -> tuple[Optional[str], List[str]]:
    """Guidance for already-loaded names, bounded as one aggregate prompt part.

    Whole skill bodies are admitted in order only while both the character and
    token ceilings allow them; an over-budget body is omitted, not truncated,
    so its name stays lazy. Reuse ``skill_manager`` when one is scoped for the
    same turn.
    """
    if not skill_names:
        return None, []
    allowed = set(allowed_skills) if allowed_skills is not None else None
    manager = skill_manager or create_skill_manager(context=skill_scope_context)
    parts: List[str] = []
    loaded_names: List[str] = []
    for skill_name in skill_names:
        if allowed is not None and skill_name not in allowed:
            continue
        skill = await manager.get_skill(skill_name)
        if not isinstance(skill, dict):
            continue
        part = build_skill_context(skill)
        if not part:
            continue
        candidate = "\n\n".join([*parts, part])
        if len(candidate) > max_chars:
            continue
        if max_tokens is not None:
            # Tokenizer init may do cold network I/O; keep it off the loop.
            tokens = await asyncio.to_thread(_recovered_guidance_tokens, candidate)
            if tokens > max_tokens:
                continue
        parts.append(part)
        loaded_names.append(skill_name)
    return "\n\n".join(parts) or None, loaded_names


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
    if not isinstance(skill, dict):
        return None
    return build_skill_context(skill)
