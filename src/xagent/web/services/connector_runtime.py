"""Connector runtime context validation and task binding.

The web layer owns invocation trust, connector visibility, selected-ref
snapshots, and task-bound non-secret context persistence. Tool adapters only
consume the resolved runtime view later in the execution path.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Collection
from copy import deepcopy
from dataclasses import dataclass
from threading import RLock
from time import monotonic
from typing import Any, Iterable, cast

from sqlalchemy import Text
from sqlalchemy import cast as sa_cast
from sqlalchemy import select
from sqlalchemy import update as sa_update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ...config import (
    get_shared_task_execution_enabled,
    get_task_runtime_secrets_ttl_seconds,
)
from ...core.tools.adapters.vibe.connector_runtime import (
    CONNECTOR_TYPE_CUSTOM_API,
    CONNECTOR_TYPE_MCP,
    ERROR_CONNECTOR_NOT_FOUND,
    ERROR_CONNECTOR_RUNTIME_UNAVAILABLE,
    ERROR_INVALID_RUNTIME_CONTEXT,
    ERROR_MISSING_RUNTIME_CONTEXT,
    ERROR_RUNTIME_CONTEXT_IMMUTABLE,
    ERROR_RUNTIME_SECRET_NOT_ALLOWED,
    ERROR_RUNTIME_SECRET_UNAVAILABLE,
    ERROR_SCHEDULED_SECRET_UNAVAILABLE,
    RUNTIME_INPUT_AUTH_SELECTOR,
    RUNTIME_INPUT_CONTEXT,
    RUNTIME_INPUT_SECRETS,
    RUNTIME_SECRET_REASON_NOT_PROVIDED,
    RUNTIME_SECRET_REASON_STORE_LOST,
    ConnectorRef,
    ConnectorRuntimeError,
    ConnectorType,
    validate_runtime_source_key,
)
from ...core.tools.adapters.vibe.selection_spec import (
    ToolSelectionSpec,
    normalize_mcp_server_name,
)
from ..models.agent import Agent
from ..models.custom_api import CustomApi, UserCustomApi
from ..models.mcp import MCPServer, UserMCPServer
from ..models.task import Task, TaskConnectorRuntimeContext, TaskStatus
from ..schemas.connector_runtime import (
    ConnectorRuntimeConnectorModel,
    ConnectorRuntimeInputModel,
    ConnectorRuntimeRefModel,
    ConnectorRuntimeRequirementsModel,
    ConnectorRuntimeValueItem,
)

logger = logging.getLogger(__name__)

# Two independent size caps on the values endpoint's request: no single
# key's value may serialize past the first, and the whole batch may not
# pass the second even if every individual key is within the first.
_RUNTIME_CONTEXT_VALUE_MAX_BYTES = 64 * 1024
_RUNTIME_CONTEXT_REQUEST_MAX_BYTES = 256 * 1024


@dataclass(frozen=True)
class ConnectorRuntimePayload:
    ref: ConnectorRef
    context: dict[str, Any]
    secrets: dict[str, Any]
    auth_selector: dict[str, Any]


@dataclass(frozen=True)
class ConnectorRuntimeCreatePlan:
    task_source: str | None
    connector_user_id: int
    selected_refs: tuple[ConnectorRef, ...]
    context_by_ref: dict[ConnectorRef, dict[str, Any]]
    ephemeral_by_ref: dict[ConnectorRef, dict[str, dict[str, Any]]]


@dataclass(frozen=True)
class ConnectorRuntimeAppendPlan:
    ephemeral_by_ref: dict[ConnectorRef, dict[str, dict[str, Any]]]


@dataclass(frozen=True)
class _ContextRowSnapshot:
    """One ``task_connector_runtime_contexts`` row as read for a write attempt.

    ``context_text`` is ``CAST(context AS TEXT)`` rendered by the database
    itself in the same query that read ``context`` -- never a Python-side
    re-serialization. It is the only value a subsequent conditional UPDATE
    may compare against; see ``_update_context_row``.
    """

    id: int
    context: dict[str, Any]
    context_text: str


@dataclass(frozen=True)
class ConnectorRuntimeValues:
    context: dict[str, Any]
    secrets: dict[str, Any]
    auth_selector: dict[str, Any]

    def to_runtime_config(self) -> dict[str, Any]:
        return {
            RUNTIME_INPUT_CONTEXT: dict(self.context),
            RUNTIME_INPUT_SECRETS: dict(self.secrets),
            RUNTIME_INPUT_AUTH_SELECTOR: dict(self.auth_selector),
        }


@dataclass(frozen=True)
class ConnectorRuntimeRequest:
    task_id: int
    turn_id: str | None
    user_id: int | None
    connector_ref: ConnectorRef
    values: ConnectorRuntimeValues
    task_source: str | None = None


ConnectorRuntimeResolver = Callable[
    [ConnectorRuntimeRequest], ConnectorRuntimeValues | None
]


@dataclass(frozen=True)
class _ConnectorRuntimeResolverRegistration:
    resolver: ConnectorRuntimeResolver
    task_sources: frozenset[str] | None


# The default OSS store is process-local: it is only reliable
# when the create/append request and the worker that consumes the turn run in
# the same process. Multi-worker deployments should provide ephemeral secrets
# through the resolver hook or a deployment-owned distributed secret store.
# Accepted raw inputs are retained per task/run across replies, until terminal
# or replaced. TTL expiry is checked lazily on bind, read, and cleanup; resolved
# connector views and resolver results are not retained in this store.
_EPHEMERAL_RUNTIME_VALUES: dict[str, dict[str, Any]] = {}
_EPHEMERAL_RUNTIME_MANIFESTS: dict[str, dict[str, dict[str, set[str]]]] = {}
_EPHEMERAL_RUNTIME_VALUES_LOCK = RLock()
_RUNTIME_RESOLVER_REGISTRATION: _ConnectorRuntimeResolverRegistration | None = None


@dataclass(repr=False)
class _EphemeralRunValues:
    user_id: int
    expires_at: float
    values: dict[str, Any]
    manifest: dict[str, dict[str, set[str]]]


_EPHEMERAL_RUN_VALUES: dict[tuple[int, str], _EphemeralRunValues] = {}


def bind_ephemeral_runtime_values_to_run(
    *, task_id: int, run_id: str, user_id: int, turn_id: str
) -> None:
    """Retain accepted local inputs for replies within this exact run only."""
    with _EPHEMERAL_RUNTIME_VALUES_LOCK:
        now = monotonic()
        for key, entry in list(_EPHEMERAL_RUN_VALUES.items()):
            if entry.expires_at <= now or (key[0] == task_id and key[1] != run_id):
                del _EPHEMERAL_RUN_VALUES[key]
        key = (task_id, run_id)
        values = _EPHEMERAL_RUNTIME_VALUES.get(turn_id)
        if values is not None and key not in _EPHEMERAL_RUN_VALUES:
            _EPHEMERAL_RUN_VALUES[key] = _EphemeralRunValues(
                user_id=user_id,
                expires_at=now + get_task_runtime_secrets_ttl_seconds(),
                values=deepcopy(values),
                manifest=deepcopy(_EPHEMERAL_RUNTIME_MANIFESTS.get(turn_id, {})),
            )


def drop_ephemeral_runtime_values_for_task(task_id: int) -> None:
    """Drop retained local inputs for a task that no longer exists."""

    with _EPHEMERAL_RUNTIME_VALUES_LOCK:
        for key in [key for key in _EPHEMERAL_RUN_VALUES if key[0] == task_id]:
            del _EPHEMERAL_RUN_VALUES[key]


def clean_ephemeral_runtime_values_for_run(*, task_id: int, run_id: str) -> None:
    """Drop terminal/replaced runs and sweep expired local inputs."""
    from ..models.database import get_session_local

    key = (task_id, run_id)
    with _EPHEMERAL_RUNTIME_VALUES_LOCK:
        now = monotonic()
        for expired_key, candidate in list(_EPHEMERAL_RUN_VALUES.items()):
            if candidate.expires_at <= now:
                del _EPHEMERAL_RUN_VALUES[expired_key]
        if key not in _EPHEMERAL_RUN_VALUES:
            return
    with get_session_local()() as db:
        task = db.get(Task, task_id)
        retain = (
            task is not None
            and task.run_id == run_id
            # Settlement releases the lease before this cleanup. A reply may
            # already have reclaimed the same run, so RUNNING must retain its
            # inputs too; a run id cannot distinguish those acquisitions.
            and task.status
            in (TaskStatus.RUNNING, TaskStatus.WAITING_FOR_USER, TaskStatus.PAUSED)
        )
    with _EPHEMERAL_RUNTIME_VALUES_LOCK:
        entry = _EPHEMERAL_RUN_VALUES.get(key)
        if entry is not None and (not retain or entry.expires_at <= monotonic()):
            del _EPHEMERAL_RUN_VALUES[key]


def _get_ephemeral_run_values(task: Task) -> _EphemeralRunValues | None:
    if task.run_id is None:
        return None
    with _EPHEMERAL_RUNTIME_VALUES_LOCK:
        key = (int(task.id), str(task.run_id))
        entry = _EPHEMERAL_RUN_VALUES.get(key)
        if entry is not None:
            if entry.expires_at <= monotonic():
                del _EPHEMERAL_RUN_VALUES[key]
            elif entry.user_id == task.user_id:
                return deepcopy(entry)
    return None


def set_connector_runtime_resolver(
    resolver: ConnectorRuntimeResolver | None,
    *,
    task_sources: Collection[str] | None = None,
) -> None:
    """Install the server-side hook that can supply runtime values.

    ``task_sources=None`` preserves the legacy global behavior. A supplied
    non-empty collection limits the hook to exact ``Task.source`` matches.
    """

    global _RUNTIME_RESOLVER_REGISTRATION
    if resolver is None:
        if task_sources is not None:
            raise ValueError("task_sources requires a resolver")
        _RUNTIME_RESOLVER_REGISTRATION = None
        return
    _RUNTIME_RESOLVER_REGISTRATION = _ConnectorRuntimeResolverRegistration(
        resolver=resolver,
        task_sources=_normalize_resolver_task_sources(task_sources),
    )


def set_connector_runtime_resolver_for_testing(
    resolver: ConnectorRuntimeResolver | None,
    *,
    task_sources: Collection[str] | None = None,
) -> None:
    set_connector_runtime_resolver(resolver, task_sources=task_sources)


def _normalize_resolver_task_sources(
    task_sources: Collection[str] | None,
) -> frozenset[str] | None:
    if task_sources is None:
        return None
    if isinstance(task_sources, (str, bytes)):
        raise TypeError("task_sources must be a collection of strings")
    normalized = frozenset(task_sources)
    if not normalized:
        raise ValueError("task_sources must contain at least one source")
    if any(not isinstance(source, str) or not source for source in normalized):
        raise ValueError("task_sources must contain non-empty strings")
    if any(source != source.strip() for source in normalized):
        raise ValueError("task_sources must not contain surrounding whitespace")
    return normalized


def _runtime_resolver_for_task_source(
    task_source: str | None,
) -> ConnectorRuntimeResolver | None:
    registration = _RUNTIME_RESOLVER_REGISTRATION
    if registration is None:
        return None
    if (
        registration.task_sources is not None
        and task_source not in registration.task_sources
    ):
        return None
    return registration.resolver


def store_ephemeral_runtime_values(
    turn_id: str, values_by_ref: dict[ConnectorRef, dict[str, dict[str, Any]]]
) -> None:
    """Store per-turn secrets/auth selectors by turn id."""

    if not values_by_ref:
        return
    encoded = {
        ref.storage_key: {
            section: dict(values) for section, values in sections.items() if values
        }
        for ref, sections in values_by_ref.items()
    }
    manifest = {
        ref.storage_key: {
            section: set(values)
            for section, values in sections.items()
            if isinstance(values, dict) and values
        }
        for ref, sections in values_by_ref.items()
    }
    with _EPHEMERAL_RUNTIME_VALUES_LOCK:
        _EPHEMERAL_RUNTIME_VALUES[turn_id] = encoded
        _EPHEMERAL_RUNTIME_MANIFESTS[turn_id] = manifest


def pop_ephemeral_runtime_values(turn_id: str) -> dict[str, Any] | None:
    with _EPHEMERAL_RUNTIME_VALUES_LOCK:
        _EPHEMERAL_RUNTIME_MANIFESTS.pop(turn_id, None)
        return _EPHEMERAL_RUNTIME_VALUES.pop(turn_id, None)


def drop_ephemeral_runtime_values_for_testing(turn_id: str) -> None:
    """Simulate losing the secret values while keeping safe provenance."""

    with _EPHEMERAL_RUNTIME_VALUES_LOCK:
        _EPHEMERAL_RUNTIME_VALUES.pop(turn_id, None)


def get_ephemeral_runtime_values(turn_id: str) -> dict[str, Any] | None:
    with _EPHEMERAL_RUNTIME_VALUES_LOCK:
        values = _EPHEMERAL_RUNTIME_VALUES.get(turn_id)
        return dict(values) if isinstance(values, dict) else None


def get_ephemeral_runtime_manifest(
    turn_id: str,
) -> dict[str, dict[str, set[str]]] | None:
    with _EPHEMERAL_RUNTIME_VALUES_LOCK:
        manifest = _EPHEMERAL_RUNTIME_MANIFESTS.get(turn_id)
        if not isinstance(manifest, dict):
            return None
        return {
            ref_key: {
                section: set(keys)
                for section, keys in sections.items()
                if isinstance(keys, set)
            }
            for ref_key, sections in manifest.items()
            if isinstance(sections, dict)
        }


def load_connector_runtime_view(
    *,
    db: Session,
    task_id: int,
    turn_id: str | None,
    user_id: int | None,
    agent_team_id: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve task-bound and per-turn runtime values for tool creation."""

    task = db.query(Task).filter(Task.id == task_id).first()
    if task is None:
        return {}
    task_owner_user_id = _require_task_runtime_owner(task, expected_user_id=user_id)
    task_source = _task_source(task)

    selected_refs = _load_task_selected_refs(task)
    if not selected_refs:
        return {}

    persisted_context = _load_task_context_rows(db, task_id=task_id)
    ephemeral_by_ref = (
        get_ephemeral_runtime_values(turn_id) if isinstance(turn_id, str) else None
    )
    ephemeral_manifest = (
        get_ephemeral_runtime_manifest(turn_id) if isinstance(turn_id, str) else None
    )
    if get_shared_task_execution_enabled():
        from .task_runtime_secrets import load_runtime_values

        ephemeral_by_ref = load_runtime_values(db, task=task)
        ephemeral_manifest = (
            {
                ref: {section: set(values) for section, values in sections.items()}
                for ref, sections in ephemeral_by_ref.items()
            }
            if ephemeral_by_ref is not None
            else None
        )
    elif ephemeral_by_ref is None:
        # Reply IDs identify transcript turns, not new credential submissions.
        # Only raw accepted inputs survive; visibility and resolver output are
        # still recomputed below for the current reply.
        run_values = _get_ephemeral_run_values(task)
        if run_values is not None:
            ephemeral_by_ref = run_values.values
            ephemeral_manifest = run_values.manifest
    visible = _load_visible_runtime_connectors(
        db, user_id=task_owner_user_id, agent_team_id=agent_team_id
    )

    runtime_view: dict[str, dict[str, Any]] = {}
    for ref in selected_refs:
        connector = visible.get(ref)
        if connector is None:
            # Tool loading applies the same visibility filter when the
            # team-scope hook is installed, for both connector kinds, so a
            # ref absent here has no runtime tool either way. With only the
            # legacy hook installed, this view is user-keyed and unions a
            # legacy-granted team-shared custom API, while both tool
            # loaders resolve personal-only -- they consult the team-keyed
            # hook exclusively, never the legacy one -- so such a ref is
            # selectable and persistable into a task's connector selection
            # but builds no runtime tool.
            continue
        raw_ephemeral = (
            ephemeral_by_ref.get(ref.storage_key, {})
            if isinstance(ephemeral_by_ref, dict)
            else {}
        )
        values = ConnectorRuntimeValues(
            context=dict(persisted_context.get(ref, {})),
            secrets=dict(
                raw_ephemeral.get(RUNTIME_INPUT_SECRETS, {})
                if isinstance(raw_ephemeral, dict)
                else {}
            ),
            auth_selector=dict(
                raw_ephemeral.get(RUNTIME_INPUT_AUTH_SELECTOR, {})
                if isinstance(raw_ephemeral, dict)
                else {}
            ),
        )
        values = _resolve_runtime_values(
            task_id=task_id,
            turn_id=turn_id,
            task_source=task_source,
            user_id=task_owner_user_id,
            ref=ref,
            values=values,
        )
        _require_context_values(ref, connector, values.context)
        _require_ephemeral_values_at_binding(
            ref,
            connector,
            values,
            ephemeral_manifest=ephemeral_manifest,
            error_code=_binding_missing_ephemeral_error_code(task),
        )
        runtime_view[ref.storage_key] = values.to_runtime_config()

    return runtime_view


def prepare_create_connector_runtime(
    *,
    db: Session,
    agent: Agent,
    task_source: str | None,
    connector_user_id: int,
    payload_items: Iterable[Any] | None,
    allow_ephemeral: bool = True,
    missing_ephemeral_error_code: str = ERROR_RUNTIME_SECRET_UNAVAILABLE,
) -> ConnectorRuntimeCreatePlan:
    """Prepare runtime values for a task identity chosen by the caller.

    ``agent`` supplies tool-selection policy. ``connector_user_id`` supplies
    connector visibility and must be the same owner later persisted on Task.
    """

    visible = _load_visible_runtime_connectors(
        db,
        user_id=int(connector_user_id),
        agent_team_id=int(agent.team_id) if agent.team_id is not None else None,
    )
    selected_refs = _plan_selected_refs(agent, visible)
    payload_by_ref = _parse_payload_items(payload_items)
    if not allow_ephemeral:
        _reject_ephemeral_payload_values(payload_by_ref)
    _validate_payload_refs(payload_by_ref, visible=visible, selected_refs=selected_refs)

    context_by_ref: dict[ConnectorRef, dict[str, Any]] = {}
    ephemeral_by_ref: dict[ConnectorRef, dict[str, dict[str, Any]]] = {}

    for ref in selected_refs:
        connector = visible[ref]
        payload = payload_by_ref.get(ref)
        context = dict(payload.context) if payload is not None else {}
        secrets = dict(payload.secrets) if payload is not None else {}
        auth_selector = dict(payload.auth_selector) if payload is not None else {}
        _validate_values_against_schema(ref, connector, context, secrets, auth_selector)
        _require_context_values(ref, connector, context)
        if _runtime_resolver_for_task_source(task_source) is None:
            _require_ephemeral_values(
                ref,
                connector,
                secrets,
                auth_selector,
                error_code=missing_ephemeral_error_code,
            )
        if context:
            context_by_ref[ref] = context
        if secrets or auth_selector:
            ephemeral_by_ref[ref] = {
                RUNTIME_INPUT_SECRETS: secrets,
                RUNTIME_INPUT_AUTH_SELECTOR: auth_selector,
            }

    return ConnectorRuntimeCreatePlan(
        task_source=task_source,
        connector_user_id=int(connector_user_id),
        selected_refs=selected_refs,
        context_by_ref=context_by_ref,
        ephemeral_by_ref=ephemeral_by_ref,
    )


def prepare_connector_runtime_selection_snapshot(
    *,
    db: Session,
    agent: Agent | None,
    connector_user_id: int | None,
) -> tuple[ConnectorRef, ...]:
    """Return the connector-runtime closed set for a newly created task.

    This helper is intentionally selection-only: non-/v1 task creation paths do
    not accept per-invocation runtime payloads in this phase. ``agent`` supplies
    the agent's tool-selection policy, while ``connector_user_id`` supplies the
    same connector visibility scope used by normal web tool loading:
    ``connector_user_id``'s personal MCP/Custom API links, unioned with
    ``agent``'s owning team's connectors for both connector kinds when a
    team-keyed hook is installed. For published-agent chats, personal
    visibility still follows the task owner rather than the published
    agent's owner; team visibility follows the agent regardless of who is
    running it.
    """

    if agent is None or connector_user_id is None:
        return ()
    selected = resolve_agent_selected_connectors(
        db=db,
        agent=agent,
        connector_user_id=int(connector_user_id),
    )
    return _runtime_declared_refs(selected)


def resolve_agent_runtime_requirements(
    *, db: Session, agent: Agent | None, connector_user_id: int | None
) -> tuple[tuple[ConnectorRef, ...], ConnectorRuntimeRequirementsModel]:
    """Resolve an agent's declared runtime inputs before any task exists.

    Calls ``resolve_agent_selected_connectors`` exactly once. The returned
    refs are ``_runtime_declared_refs`` applied to that same call's result
    -- same filter, same canonical order -- because a caller creating a
    task persists them into ``Task.connector_runtime_selected_refs``, and
    every later reader of that column (the per-turn gate,
    ``load_connector_runtime_view``, and the values endpoint's selection
    check in ``_validate_payload_refs``) depends on it holding exactly
    that set. Both the write and the read of that column sort by
    ``(connector_type, connector_id)``, so the invariant the column
    carries is the set under that canonical order, not the order a caller
    happened to hand over. Do not derive the refs any other way, even one
    that looks equivalent.

    The report has no task to consult, so every input's ``satisfied`` is
    ``False`` and the top-level ``satisfied`` answers "would a task created
    from this agent right now need nothing else" -- i.e. no required input
    is declared, and no declared key carries a name the per-turn gate would
    reject. Never queries any task's stored values: doing so would
    make the answer depend on which task happened to be looked up, and this
    endpoint has none in scope.

    Never asserts that a required value is present -- reporting what is
    missing is the whole point, and raising on it belongs to the per-turn
    gate that runs later, not to this report.
    """

    if agent is None or connector_user_id is None:
        return (), ConnectorRuntimeRequirementsModel(
            satisfied=True, secrets_expires_at=None, connectors=[]
        )
    selected = resolve_agent_selected_connectors(
        db=db, agent=agent, connector_user_id=int(connector_user_id)
    )
    refs = _runtime_declared_refs(selected)
    connectors = [
        _build_connector_report(ref, selected[ref], stored_context=None) for ref in refs
    ]
    return refs, ConnectorRuntimeRequirementsModel(
        satisfied=_all_required_inputs_satisfied(connectors),
        secrets_expires_at=None,
        connectors=connectors,
    )


def build_task_runtime_requirements(
    *, db: Session, task: Task, agent: Agent | None
) -> ConnectorRuntimeRequirementsModel:
    """Report a task's stored connector-runtime state.

    Pure read: issues no write of any kind. Never asserts that a required
    value is present -- that assertion belongs to the per-turn gate, not to
    this report; a caller who needs "can this task run right now" reads the
    ``satisfied`` fields this returns rather than calling a helper that
    raises.
    """

    connector_user_id = int(task.user_id)
    agent_team_id = (
        int(agent.team_id) if agent is not None and agent.team_id is not None else None
    )
    visible = _load_visible_runtime_connectors(
        db, user_id=connector_user_id, agent_team_id=agent_team_id
    )
    selected_refs = _load_task_selected_refs(task)
    stored_context = _load_task_context_rows(db, task_id=int(task.id))
    return _build_task_requirements_model(selected_refs, visible, stored_context)


def apply_task_connector_runtime_context_values(
    *,
    db: Session,
    task: Task,
    agent: Agent | None,
    payload_items: Iterable[ConnectorRuntimeValueItem],
) -> ConnectorRuntimeRequirementsModel:
    """Merge caller-supplied ``context`` values into a task's connector rows.

    Task ownership is the caller's job -- this function trusts the ``task``
    it is handed and never queries for it. Everything else runs here, in
    this order:

    1. Request shape: a non-empty item list where every item carries at
       least one ``context`` key (an empty mapping and an absent one are
       the same thing).
    2. (caller's job -- task ownership.)
    3. A size cap on each key's serialized value and on the batch as a
       whole.
    4. No ref repeated within the batch.
    5. Every ref is currently visible and was selected for this task
       (``_validate_payload_refs``, shared with the create and append
       paths).
    6. Every key is declared and syntactically valid
       (``_validate_values_against_schema``, reused unchanged).
    7. Every value matches its declared, normalized type and carries
       content -- an empty or whitespace-only string, and an empty
       object, are rejected for optional keys as well as required ones.
    7b. (encryption-key-configuration gate -- a later phase's tier; this
        phase's request shape has no ``secrets`` field, so there is
        nothing for it to check yet. See the note below tier 8.)
    8. A key already stored with a different value fails the whole batch;
       one stored with the same value is a no-op; one not yet stored is
       added.
    There is no tier 9: this endpoint never asserts that a required key is
    present, only that what was sent is valid and conflict-free.

    A later phase that adds the ``secrets`` section must not let a stored
    secret's decode failure (``EncryptionDecodeError``) be caught and
    treated as "no value stored" -- that would resurrect a value that
    failed to decrypt as though it had never been set, defeating tier 8's
    conflict detection for that key. This phase never reads or decodes a
    secret value, so the case cannot occur yet, but the failure mode is
    reserved: do not add a broad ``except Exception`` around a future
    secret read here.

    Tier 6 must run before 7 and 8: both of those format a caller-supplied
    ``key`` into a ``reason`` string the caller gets back in the response,
    and that is only safe once tier 6 has confirmed the key matches
    ``validate_runtime_source_key`` and is declared by the connector --
    never an arbitrary string the caller wrote.

    Cross-ref ordering splits in two. Validation walks the batch in the
    order ``payload_items`` arrives in, so which of several bad refs is
    reported is the caller's own ordering; that is not a leak, because an
    invisible ref answers a uniform 404 regardless of position and a
    visible-but-unselected ref answers 400 for something the caller can
    already see. The write, in contrast, is issued in canonical ref order
    (``_sort_connector_refs``) no matter how the batch arrived, so two
    concurrent requests naming the same rows in opposite order still take
    those rows' locks in the same order and cannot deadlock each other.

    The write is a compare-and-swap on the text the database itself
    rendered for a row's previous content, retried once after a full
    reread-and-remerge if the swap misses (either an ``IntegrityError`` on
    a first-ever row for a ref, or an updated-row-count of zero) -- a
    second miss surfaces as 503, never a third attempt. A stored-value
    conflict (tier 8) is a different thing entirely and is never retried:
    it fails the request immediately, before anything is written.

    Never commits: it only ``add``s, ``flush``es and ``execute``s. The
    caller commits once this returns, so every key in the batch lands in
    the same transaction -- a mid-batch failure leaves nothing behind.
    """

    parsed = _parse_context_value_items(payload_items)
    if not parsed:
        raise ConnectorRuntimeError(
            ERROR_INVALID_RUNTIME_CONTEXT,
            _message_for_code(ERROR_INVALID_RUNTIME_CONTEXT),
            details={"reason": "empty_items"},
        )
    for ref, context in parsed:
        if not context:
            _raise_runtime_error(
                ERROR_INVALID_RUNTIME_CONTEXT, ref, reason="empty_item_payload"
            )
    _reject_oversized_context_payload(parsed)
    _reject_duplicate_context_refs(parsed)
    payload_by_ref: dict[ConnectorRef, dict[str, Any]] = dict(parsed)

    connector_user_id = int(task.user_id)
    agent_team_id = (
        int(agent.team_id) if agent is not None and agent.team_id is not None else None
    )
    visible = _load_visible_runtime_connectors(
        db, user_id=connector_user_id, agent_team_id=agent_team_id
    )
    selected_refs = _load_task_selected_refs(task)
    _validate_payload_refs(payload_by_ref, visible=visible, selected_refs=selected_refs)
    for ref, context in payload_by_ref.items():
        connector = visible[ref]
        _validate_values_against_schema(ref, connector, context, {}, {})
        _validate_context_value_types(ref, connector, context)
        # Tier 7b, the encryption-key-configuration gate, belongs to the
        # phase that adds the `secrets` section. This request shape has no
        # `secrets` field (`extra="forbid"` rejects one), so this tier has
        # no trigger condition here -- do not add a placeholder branch.

    task_id = int(task.id)
    # Every statement this batch issues against a row goes out in canonical
    # ref order, never the order the caller happened to list the refs in:
    # two requests that touch the same two rows in opposite order would
    # otherwise be able to take the same two row locks in opposite order
    # and deadlock on PostgreSQL. The same ordering the task's selection
    # snapshot is written in (`bind_connector_runtime_selection_snapshot`).
    write_order = _sort_connector_refs(payload_by_ref)
    rows: dict[ConnectorRef, _ContextRowSnapshot] = {}
    merged_by_ref: dict[ConnectorRef, dict[str, Any]] = {}
    written_keys_by_ref: dict[ConnectorRef, list[str]] = {}
    for attempt in range(2):
        rows = _load_task_context_row_snapshots(db, task_id=task_id)
        merged_by_ref = {}
        for ref, context in payload_by_ref.items():
            stored_row = rows.get(ref)
            stored_context = stored_row.context if stored_row is not None else {}
            merged_by_ref[ref] = _merge_context_values(ref, stored_context, context)

        conflict = False
        written_keys_by_ref = {}
        for ref in write_order:
            merged = merged_by_ref[ref]
            stored_row = rows.get(ref)
            if stored_row is None:
                db.add(
                    TaskConnectorRuntimeContext(
                        task_id=task_id,
                        connector_type=ref.connector_type,
                        connector_id=ref.connector_id,
                        context=merged,
                    )
                )
                written_keys_by_ref[ref] = sorted(merged)
                continue
            if _canonical_json_text(merged) == _canonical_json_text(stored_row.context):
                # Same content already on the row: no write statement at
                # all, not even a same-value UPDATE.
                continue
            if not _update_context_row(
                db,
                row_id=stored_row.id,
                context_text_as_read=stored_row.context_text,
                merged=merged,
            ):
                conflict = True
                break
            written_keys_by_ref[ref] = sorted(set(merged) - set(stored_row.context))

        if conflict:
            visible = _retry_or_503(
                db, attempt=attempt, user_id=connector_user_id, team_id=agent_team_id
            )
            continue

        try:
            db.flush()
        except IntegrityError:
            visible = _retry_or_503(
                db, attempt=attempt, user_id=connector_user_id, team_id=agent_team_id
            )
            continue
        break

    # The only record of a fill, per the design's disclosure: key names,
    # the connector ref, and a count -- never a value. One line per ref
    # that actually gained a key; a ref where every submitted key already
    # matched what was stored logs nothing, because nothing was written.
    for ref, keys in written_keys_by_ref.items():
        logger.info(
            "Connector runtime context values written "
            "(task_id=%d, connector_ref=%s, key_count=%d, keys=%s)",
            task_id,
            ref.storage_key,
            len(keys),
            keys,
        )

    stored_context_after = {ref: row.context for ref, row in rows.items()}
    stored_context_after.update(merged_by_ref)
    return _build_task_requirements_model(selected_refs, visible, stored_context_after)


def bind_connector_runtime_selection_snapshot(
    *, task: Task, selected_refs: Iterable[ConnectorRef]
) -> None:
    """Attach a connector-runtime selection snapshot to a new task."""

    cast(Any, task).connector_runtime_selected_refs = [
        ref.to_wire() for ref in _sort_connector_refs(selected_refs)
    ]


def bind_create_connector_runtime_plan(
    *, task: Task, plan: ConnectorRuntimeCreatePlan
) -> None:
    """Validate and bind a create plan before the Task is persisted."""

    # Keep this service-boundary assertion even when a caller derives the Task
    # and plan from the same owner/source values.
    if (
        int(task.user_id) != plan.connector_user_id
        or _task_source(task) != plan.task_source
    ):
        raise ConnectorRuntimeError(
            ERROR_CONNECTOR_RUNTIME_UNAVAILABLE,
            "Connector runtime context is unavailable.",
            details={"reason": "runtime_task_identity_mismatch"},
            status_code=503,
        )
    bind_connector_runtime_selection_snapshot(
        task=task, selected_refs=plan.selected_refs
    )


def reject_ephemeral_connector_runtime_payload(
    payload_items: Iterable[Any] | None,
) -> None:
    """Validate that persisted runtime payload contains no ephemeral values."""

    _reject_ephemeral_payload_values(_parse_payload_items(payload_items))


def persist_create_connector_runtime_context(
    *, db: Session, task_id: int, plan: ConnectorRuntimeCreatePlan
) -> None:
    for ref, context in plan.context_by_ref.items():
        db.add(
            TaskConnectorRuntimeContext(
                task_id=task_id,
                connector_type=ref.connector_type,
                connector_id=ref.connector_id,
                context=_canonical_json_value(context),
            )
        )


def prepare_append_connector_runtime(
    *,
    db: Session,
    agent: Agent,
    task: Task,
    connector_user_id: int,
    payload_items: Iterable[Any] | None,
) -> ConnectorRuntimeAppendPlan:
    task_owner_user_id = _require_task_runtime_owner(
        task, expected_user_id=connector_user_id
    )
    task_source = _task_source(task)
    selected_refs = _load_task_selected_refs(task)
    payload_by_ref = _parse_payload_items(payload_items)
    visible = _load_visible_runtime_connectors(
        db,
        user_id=task_owner_user_id,
        agent_team_id=int(agent.team_id) if agent.team_id is not None else None,
    )
    _validate_payload_refs(payload_by_ref, visible=visible, selected_refs=selected_refs)

    persisted_context = _load_task_context_rows(db, task_id=int(task.id))
    ephemeral_by_ref: dict[ConnectorRef, dict[str, dict[str, Any]]] = {}

    for ref in selected_refs:
        connector = visible.get(ref)
        if connector is None:
            # Payload refs were already checked against current visibility above.
            # A historical selected ref that was later disabled/deleted should not
            # permanently block appends that do not try to supply values for it.
            continue
        payload = payload_by_ref.get(ref)
        context = dict(payload.context) if payload is not None else {}
        secrets = dict(payload.secrets) if payload is not None else {}
        auth_selector = dict(payload.auth_selector) if payload is not None else {}
        _validate_values_against_schema(ref, connector, context, secrets, auth_selector)
        if _runtime_resolver_for_task_source(task_source) is None:
            _require_ephemeral_values(ref, connector, secrets, auth_selector)
        stored = persisted_context.get(ref, {})
        _require_context_values(ref, connector, stored)
        if context and _canonical_json_value(context) != _canonical_json_value(stored):
            _raise_runtime_error(ERROR_RUNTIME_CONTEXT_IMMUTABLE, ref)
        if secrets or auth_selector:
            ephemeral_by_ref[ref] = {
                RUNTIME_INPUT_SECRETS: secrets,
                RUNTIME_INPUT_AUTH_SELECTOR: auth_selector,
            }

    return ConnectorRuntimeAppendPlan(ephemeral_by_ref=ephemeral_by_ref)


def _parse_payload_items(
    payload_items: Iterable[Any] | None,
) -> dict[ConnectorRef, ConnectorRuntimePayload]:
    result: dict[ConnectorRef, ConnectorRuntimePayload] = {}
    for item in payload_items or ():
        raw_ref = _read_field(item, "connector_ref")
        if hasattr(raw_ref, "model_dump"):
            raw_ref = raw_ref.model_dump()
        try:
            ref = ConnectorRef.from_wire(raw_ref)
        except ValueError as exc:
            raise ConnectorRuntimeError(
                ERROR_INVALID_RUNTIME_CONTEXT,
                "Invalid connector runtime context.",
                details={"reason": str(exc)},
            ) from exc
        if ref in result:
            _raise_runtime_error(
                ERROR_INVALID_RUNTIME_CONTEXT, ref, reason="duplicate_ref"
            )
        context = _optional_mapping(_read_field(item, RUNTIME_INPUT_CONTEXT))
        secrets = _optional_mapping(_read_field(item, RUNTIME_INPUT_SECRETS))
        auth_selector = _optional_mapping(
            _read_field(item, RUNTIME_INPUT_AUTH_SELECTOR)
        )
        if ref.connector_type == CONNECTOR_TYPE_CUSTOM_API and auth_selector:
            _raise_runtime_error(
                ERROR_INVALID_RUNTIME_CONTEXT, ref, reason="auth_selector_not_supported"
            )
        result[ref] = ConnectorRuntimePayload(
            ref=ref,
            context=context,
            secrets=secrets,
            auth_selector=auth_selector,
        )
    return result


def _reject_ephemeral_payload_values(
    payload_by_ref: dict[ConnectorRef, ConnectorRuntimePayload],
) -> None:
    for ref, payload in payload_by_ref.items():
        if payload.secrets or payload.auth_selector:
            _raise_runtime_error(ERROR_RUNTIME_SECRET_NOT_ALLOWED, ref)


def _read_field(item: Any, field: str) -> Any:
    if isinstance(item, dict):
        return item.get(field)
    return getattr(item, field, None)


def _optional_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConnectorRuntimeError(
            ERROR_INVALID_RUNTIME_CONTEXT,
            "Invalid connector runtime context.",
            details={"reason": "runtime section must be an object"},
        )
    return dict(value)


def _load_visible_runtime_connectors(
    db: Session, *, user_id: int, agent_team_id: int | None = None
) -> dict[ConnectorRef, Any]:
    from .connector_team_scope import (
        resolve_team_connector_ids_or_raise,
        team_connector_hook_installed,
        visible_team_connector_ids,
    )

    visible: dict[ConnectorRef, Any] = {}
    if team_connector_hook_installed():
        # Team ownership is resolved from the team that owns the governing
        # agent. A run with no governing agent resolves personal links only.
        team_ids = resolve_team_connector_ids_or_raise(
            db, team_id=agent_team_id, log_subject=user_id
        )
        # Both connector kinds are team-keyed together: the tool-build
        # loaders (WebToolConfig's MCP and custom-API paths) both consult
        # the same team scope now, so a team-owned custom API selected into
        # a task's runtime snapshot here always has a matching tool-loader
        # consumer to build it. Consuming the "custom_api" half without a
        # matching consumer would let a selected connector fail at
        # runtime-view resolution while never building a tool either --
        # that hazard is why the two sides move together, not separately.
    else:
        # No team-keyed hook: keep the legacy user-keyed overlay exactly as
        # it is, so an installation that adopts this revision without
        # installing the new hook behaves as it did before. Selection is on
        # hook presence, never on an empty result -- an installed hook
        # answers with empty sets for a team that owns nothing, and that
        # answer is authoritative.
        team_ids = visible_team_connector_ids(db, int(user_id))

    own_mcp = (
        db.query(MCPServer)
        .join(UserMCPServer, MCPServer.id == UserMCPServer.mcpserver_id)
        .filter(
            UserMCPServer.user_id == user_id,
            UserMCPServer.is_active,
            MCPServer.pending_connect_until.is_(None),
        )
        .all()
    )
    mcp_by_id = {int(s.id): s for s in own_mcp}
    missing = [sid for sid in team_ids["mcp"] if sid not in mcp_by_id]
    if missing:
        for server in (
            db.query(MCPServer)
            .filter(
                MCPServer.id.in_(missing),
                MCPServer.pending_connect_until.is_(None),
            )
            .all()
        ):
            mcp_by_id[int(server.id)] = server
    # Actor-private servers carry no runtime connector views, whoever owns
    # them (``actor_private_mcp``); a hook failure raises the typed error.
    from .actor_private_mcp import resolve_actor_private_mcp_servers_or_raise

    for sid in resolve_actor_private_mcp_servers_or_raise(db, user_id=user_id):
        mcp_by_id.pop(sid, None)
    for sid, server in mcp_by_id.items():
        visible[ConnectorRef(cast(ConnectorType, CONNECTOR_TYPE_MCP), sid)] = server

    own_api = (
        db.query(CustomApi)
        .join(UserCustomApi, CustomApi.id == UserCustomApi.custom_api_id)
        .filter(UserCustomApi.user_id == user_id, UserCustomApi.is_active)
        .all()
    )
    api_by_id = {int(a.id): a for a in own_api}
    missing = [aid for aid in team_ids["custom_api"] if aid not in api_by_id]
    if missing:
        for api in db.query(CustomApi).filter(CustomApi.id.in_(missing)).all():
            api_by_id[int(api.id)] = api
    for aid, api in api_by_id.items():
        visible[ConnectorRef(cast(ConnectorType, CONNECTOR_TYPE_CUSTOM_API), aid)] = api
    return visible


def resolve_agent_selected_connectors(
    *, db: Session, agent: Agent, connector_user_id: int
) -> dict[ConnectorRef, Any]:
    """Return visible connectors selected by ``agent`` for the supplied owner.

    Selection derives only from ``Agent.tool_categories``; task-level runtime
    overlays are not applied. Callers that need the effective per-task tool set
    must apply those policies at the task-selection boundary.

    Runtime-declaration filtering is intentionally left to consumers. Results
    iterate deterministically by ``(connector_type, connector_id)``.
    """

    visible = _load_visible_runtime_connectors(
        db,
        user_id=int(connector_user_id),
        agent_team_id=int(agent.team_id) if agent.team_id is not None else None,
    )
    return _select_agent_visible_connectors(agent, visible)


def _plan_selected_refs(
    agent: Agent, visible: dict[ConnectorRef, Any]
) -> tuple[ConnectorRef, ...]:
    selected = _select_agent_visible_connectors(agent, visible)
    return _runtime_declared_refs(selected)


def _runtime_declared_refs(
    selected: dict[ConnectorRef, Any],
) -> tuple[ConnectorRef, ...]:
    """Project declared refs while preserving canonical selection order.

    Callers provide the mapping ordered by the connector selection owner.
    """

    return tuple(
        ref
        for ref, connector in selected.items()
        if _has_runtime_declaration(connector)
    )


def _select_agent_visible_connectors(
    agent: Agent, visible: dict[ConnectorRef, Any]
) -> dict[ConnectorRef, Any]:
    """Select visible connectors and establish canonical ref iteration order."""

    tool_categories = (
        list(agent.tool_categories) if isinstance(agent.tool_categories, list) else None
    )
    spec = ToolSelectionSpec.from_raw(tool_categories=tool_categories)
    selected: dict[ConnectorRef, Any] = {}
    for ref, connector in visible.items():
        if _is_agent_selected_connector(spec, ref, connector):
            selected[ref] = connector
    return {ref: selected[ref] for ref in _sort_connector_refs(selected)}


def _is_agent_selected_connector(
    spec: ToolSelectionSpec, ref: ConnectorRef, connector: Any
) -> bool:
    if ref.connector_type == CONNECTOR_TYPE_MCP:
        if not spec.includes_mcp():
            return False
    elif ref.connector_type == CONNECTOR_TYPE_CUSTOM_API:
        if not spec.includes_custom_api():
            return False
    else:
        return False

    scoped_mcp_servers = spec.scoped_mcp_servers()
    if scoped_mcp_servers is None:
        return True
    name_key = normalize_mcp_server_name(connector.name)
    return name_key in scoped_mcp_servers


def _sort_connector_refs(refs: Iterable[ConnectorRef]) -> tuple[ConnectorRef, ...]:
    return tuple(sorted(refs, key=lambda ref: (ref.connector_type, ref.connector_id)))


def _has_runtime_declaration(connector: Any) -> bool:
    return bool(getattr(connector, "runtime_input_schema", None)) or bool(
        getattr(connector, "runtime_bindings", None)
    )


def _validate_payload_refs(
    refs: Iterable[ConnectorRef],
    *,
    visible: dict[ConnectorRef, Any],
    selected_refs: tuple[ConnectorRef, ...],
) -> None:
    """Every ref must be visible to the caller now and have been selected
    by the task. Takes the refs alone: nothing here reads a submitted
    value, so a caller holding only refs does not have to build payload
    objects to call it. A mapping keyed by ref satisfies this as it is.
    """
    selected = set(selected_refs)
    for ref in refs:
        if ref not in visible:
            _raise_runtime_error(ERROR_CONNECTOR_NOT_FOUND, ref)
        if ref not in selected:
            _raise_runtime_error(
                ERROR_INVALID_RUNTIME_CONTEXT, ref, reason="connector_not_selected"
            )


def _load_task_selected_refs(task: Task) -> tuple[ConnectorRef, ...]:
    raw_refs = task.connector_runtime_selected_refs
    if raw_refs is None:
        return ()
    if not isinstance(raw_refs, list):
        raise ConnectorRuntimeError(
            ERROR_INVALID_RUNTIME_CONTEXT,
            "Invalid connector runtime context.",
            details={"reason": "stored selected refs must be a list"},
        )
    try:
        return tuple(sorted(ConnectorRef.from_wire(raw_ref) for raw_ref in raw_refs))
    except ValueError as exc:
        raise ConnectorRuntimeError(
            ERROR_INVALID_RUNTIME_CONTEXT,
            "Invalid connector runtime context.",
            details={"reason": str(exc)},
        ) from exc


def _load_task_context_rows(
    db: Session, *, task_id: int
) -> dict[ConnectorRef, dict[str, Any]]:
    rows = (
        db.query(TaskConnectorRuntimeContext)
        .filter(TaskConnectorRuntimeContext.task_id == task_id)
        .all()
    )
    result: dict[ConnectorRef, dict[str, Any]] = {}
    for row in rows:
        connector_type = cast(ConnectorType, str(row.connector_type))
        ref = ConnectorRef(connector_type, int(row.connector_id))
        context: dict[str, Any] = row.context if isinstance(row.context, dict) else {}
        result[ref] = dict(context)
    return result


def _normalize_runtime_input_type(declaration: Any) -> str:
    """Normalize a declared input's ``type`` the same way the connector-
    owner form does (``frontend/src/components/mcp/runtime-inputs-form.tsx``):
    ``"object"`` stays ``"object"``, everything else -- including a missing
    or unrecognized value -- becomes ``"string"``. Never pass the raw
    declared value through unnormalized.
    """
    raw = declaration.get("type") if isinstance(declaration, dict) else None
    return "object" if raw == "object" else "string"


def _build_connector_report(
    ref: ConnectorRef, connector: Any, *, stored_context: dict[str, Any] | None
) -> ConnectorRuntimeConnectorModel:
    """Project one connector's runtime declaration into a requirements
    report entry. Reads only the fields ``ConnectorRuntimeInputModel``
    exposes -- never the connector's URL, headers, environment,
    authentication configuration, or ``runtime_bindings``, and never a
    stored value itself.

    ``stored_context`` is ``None`` for the agent-keyed report, which has no
    task and therefore no value table to consult: every ``context`` key is
    then unsatisfied, matching ``secrets``/``auth_selector``, which are
    always unsatisfied at this phase regardless of ``stored_context``
    because no secret store exists yet.
    """
    schema = _runtime_input_schema(connector)
    context_stored = stored_context or {}
    inputs: list[ConnectorRuntimeInputModel] = []
    for section_name in (
        RUNTIME_INPUT_CONTEXT,
        RUNTIME_INPUT_SECRETS,
        RUNTIME_INPUT_AUTH_SELECTOR,
    ):
        if (
            section_name == RUNTIME_INPUT_AUTH_SELECTOR
            and ref.connector_type != CONNECTOR_TYPE_MCP
        ):
            continue
        declarations = _schema_section(schema, section_name)
        for key, declaration in declarations.items():
            try:
                validate_runtime_source_key(key)
            except ValueError:
                # No value can ever be stored under this key's syntax --
                # the per-turn gate rejects it with a 400, required or
                # not. It is still listed, unconditionally unsatisfied
                # even with a stored value under that name; dropping the
                # key would hide from a caller the one thing that will
                # fail the turn. The top-level flag is held at false by
                # ``_all_required_inputs_satisfied``, which re-checks the
                # syntax of every listed key rather than reading these
                # per-key flags alone, because a key of this kind fails
                # the turn whether or not it is required. This report
                # still never raises: the real fix is validating key
                # syntax at connector create/update time, not here.
                satisfied = False
            else:
                satisfied = (
                    key in context_stored
                    if section_name == RUNTIME_INPUT_CONTEXT
                    else False
                )
            inputs.append(
                ConnectorRuntimeInputModel(
                    section=section_name,
                    key=key,
                    type=_normalize_runtime_input_type(declaration),
                    required=_is_required(declaration),
                    satisfied=satisfied,
                    expired=False,
                )
            )
    return ConnectorRuntimeConnectorModel(
        connector_ref=ConnectorRuntimeRefModel(
            connector_type=ref.connector_type, connector_id=ref.connector_id
        ),
        name=str(getattr(connector, "name", "")),
        inputs=inputs,
    )


def _all_required_inputs_satisfied(
    connectors: list[ConnectorRuntimeConnectorModel],
) -> bool:
    """Top-level ``satisfied``: every required input, across every
    reported connector and every section including ``secrets``, is
    satisfied, and no reported connector declares a key whose name the
    per-turn gate rejects. An empty report is therefore satisfied: no
    connectors, or none with a required input and none with a malformed
    key, reports satisfied.

    The malformed-key rule ignores ``required`` on purpose. The per-turn
    gate (``_require_context_values``, ``_require_ephemeral_values``)
    validates the syntax of every declared key and raises before it looks
    at ``required`` at all, so a connector declaring ``{"bad.key":
    {"required": false}}`` fails every turn while nothing about it is
    required. Reading only the per-key ``satisfied`` flags of required
    inputs would report such a task as ready to run.
    """
    return all(
        _key_syntax_is_accepted(input_item.key)
        and (input_item.satisfied or not input_item.required)
        for connector in connectors
        for input_item in connector.inputs
    )


def _key_syntax_is_accepted(key: str) -> bool:
    """Whether the per-turn gate would accept this declared key's name,
    asked without raising. Same predicate the gate applies, via the same
    validator, so the two cannot drift apart.
    """
    try:
        validate_runtime_source_key(key)
    except ValueError:
        return False
    return True


def _build_task_requirements_model(
    selected_refs: tuple[ConnectorRef, ...],
    visible: dict[ConnectorRef, Any],
    stored_context: dict[ConnectorRef, dict[str, Any]],
) -> ConnectorRuntimeRequirementsModel:
    connectors: list[ConnectorRuntimeConnectorModel] = []
    for ref in selected_refs:
        connector = visible.get(ref)
        if connector is None:
            # Same rule as load_connector_runtime_view: a selected ref the
            # caller can no longer see has no runtime tool either, so it is
            # skipped rather than reported as missing something.
            continue
        connectors.append(
            _build_connector_report(
                ref, connector, stored_context=stored_context.get(ref)
            )
        )
    return ConnectorRuntimeRequirementsModel(
        satisfied=_all_required_inputs_satisfied(connectors),
        secrets_expires_at=None,
        connectors=connectors,
    )


def _parse_context_value_items(
    payload_items: Iterable[ConnectorRuntimeValueItem],
) -> list[tuple[ConnectorRef, dict[str, Any]]]:
    """Parse the values endpoint's items into ``(ref, context)`` pairs,
    without deduplicating or size-checking -- those are separate, later
    tiers (4 and 3 respectively; see ``apply_task_connector_runtime_context_values``).
    """
    parsed: list[tuple[ConnectorRef, dict[str, Any]]] = []
    for item in payload_items or ():
        raw_ref = item.connector_ref.model_dump()
        try:
            ref = ConnectorRef.from_wire(raw_ref)
        except ValueError as exc:
            # An unknown connector_type, or a connector_id that fails
            # ``ConnectorRef.from_wire``'s ``isinstance(connector_id, int)``
            # check, cannot identify any real connector, so this is the same
            # "not found" the visibility check below reports for a
            # well-formed ref outside the caller's visible set -- not a
            # request-shape error. (A non-positive connector_id passes this
            # check -- from_wire does not validate sign -- and is rejected
            # by that same visibility check instead, one step later.)
            raise ConnectorRuntimeError(
                ERROR_CONNECTOR_NOT_FOUND,
                _message_for_code(ERROR_CONNECTOR_NOT_FOUND),
                status_code=_status_for_code(ERROR_CONNECTOR_NOT_FOUND),
            ) from exc
        context = item.context or {}
        parsed.append((ref, context))
    return parsed


def _reject_oversized_context_payload(
    items: list[tuple[ConnectorRef, dict[str, Any]]],
) -> None:
    """Tier 3: a per-key cap and a whole-batch cap, checked before this
    function touches the database -- the caller (the values-endpoint route)
    has already looked up the task and agent by the time this runs, so this
    is not the request's first database access. Which key was oversized
    goes to the log only -- never into the response ``reason`` -- and the
    log line never carries the value itself, only the key name, the
    connector ref, and a byte count.

    Both caps measure the value in its stored form. ``json.dumps`` defaults
    to ``ensure_ascii=True``, so a character outside ASCII counts as the
    six-character escape sequence JSON writes it as -- which is exactly
    what SQLAlchemy's JSON column puts in the row, and exactly the text the
    conditional update in ``_update_context_row`` compares against.
    Measuring the raw UTF-8 length instead would admit a value two to three
    times the size of the column the caps exist to bound. A caller whose
    text is CJK or emoji therefore reaches a cap at roughly half, or a
    third, of the character count an ASCII caller does; that is the cap's
    intended meaning, not an oversight.
    """
    total_bytes = 0
    for ref, context in items:
        for key, value in context.items():
            encoded_len = len(json.dumps(value).encode("utf-8"))
            total_bytes += encoded_len
            if encoded_len > _RUNTIME_CONTEXT_VALUE_MAX_BYTES:
                logger.warning(
                    "Connector runtime context value exceeds the per-key "
                    "size cap (connector_ref=%s, key=%r, bytes=%d)",
                    ref.storage_key,
                    key,
                    encoded_len,
                )
                _raise_runtime_error(
                    ERROR_INVALID_RUNTIME_CONTEXT, ref, reason="payload_too_large"
                )
    if total_bytes > _RUNTIME_CONTEXT_REQUEST_MAX_BYTES:
        logger.warning(
            "Connector runtime values request exceeds the aggregate size "
            "cap (bytes=%d)",
            total_bytes,
        )
        raise ConnectorRuntimeError(
            ERROR_INVALID_RUNTIME_CONTEXT,
            _message_for_code(ERROR_INVALID_RUNTIME_CONTEXT),
            details={"reason": "payload_too_large"},
        )


def _reject_duplicate_context_refs(
    items: list[tuple[ConnectorRef, dict[str, Any]]],
) -> None:
    """Tier 4: no ref may appear twice in the same batch."""
    seen: set[ConnectorRef] = set()
    for ref, _context in items:
        if ref in seen:
            _raise_runtime_error(
                ERROR_INVALID_RUNTIME_CONTEXT, ref, reason="duplicate_ref"
            )
        seen.add(ref)


def _validate_context_value_types(
    ref: ConnectorRef, connector: Any, context: dict[str, Any]
) -> None:
    """Tier 7: every value matches its declaration's normalized type and
    carries content.

    Two rules, in this order. The type first: a key declared ``object``
    takes a mapping, every other key takes a string. Then content: a
    string that is empty or strips to nothing, and an empty mapping, are
    both rejected. That holds whether or not the key is required -- a
    stored value is never replaced, so a blank one that got in would mark
    its key filled forever while carrying nothing a connector can use, and
    the only way out would be a new task.

    Must run after tier 6 (``_validate_values_against_schema``): the ``key``
    formatted into ``reason`` here is only safe to reflect back to the
    caller because tier 6 has already confirmed it is syntactically valid
    and declared, never an arbitrary caller-written string.
    """
    declarations = _schema_section(
        _runtime_input_schema(connector), RUNTIME_INPUT_CONTEXT
    )
    for key, value in context.items():
        declared_type = _normalize_runtime_input_type(declarations.get(key))
        matches = (
            isinstance(value, dict)
            if declared_type == "object"
            else isinstance(value, str)
        )
        if not matches:
            _raise_runtime_error(
                ERROR_INVALID_RUNTIME_CONTEXT,
                ref,
                reason=f"type_mismatch.{RUNTIME_INPUT_CONTEXT}.{key}",
            )
        blank = not value if declared_type == "object" else not value.strip()
        if blank:
            _raise_runtime_error(
                ERROR_INVALID_RUNTIME_CONTEXT,
                ref,
                reason=f"empty_value.{RUNTIME_INPUT_CONTEXT}.{key}",
            )


def _merge_context_values(
    ref: ConnectorRef, stored: dict[str, Any], incoming: dict[str, Any]
) -> dict[str, Any]:
    """Tier 8: per-key merge. A key not yet stored is added; one stored
    with the same value is a no-op; one stored with a different value
    fails the whole batch immediately, before anything is written.

    "The same value" means the same canonical JSON text, not two objects
    Python's ``==`` calls equal: a resubmission that differs only in JSON
    form -- ``1`` against ``1.0``, or ``1`` against ``true`` -- would store
    something different and so is a conflict, not a no-op.
    """
    merged = dict(stored)
    for key, value in incoming.items():
        if key in stored:
            if _canonical_json_text(stored[key]) != _canonical_json_text(value):
                _raise_runtime_error(
                    ERROR_RUNTIME_CONTEXT_IMMUTABLE,
                    ref,
                    reason=f"conflict.{RUNTIME_INPUT_CONTEXT}.{key}",
                )
            continue
        merged[key] = value
    return merged


def _load_task_context_row_snapshots(
    db: Session, *, task_id: int
) -> dict[ConnectorRef, _ContextRowSnapshot]:
    """Read every context row for a task along with the database's own
    ``CAST(context AS TEXT)`` rendering, in the same query -- the rendering
    is the only value a later conditional UPDATE may compare against; see
    ``_update_context_row``.

    Takes no row lock of any kind (plain ``SELECT``, no
    ``with_for_update()``). Concurrent writers are serialized at that later
    conditional UPDATE's ``WHERE`` clause, not here -- a row read by this
    function may already be stale by the time ``_update_context_row`` runs,
    which is exactly the case the conditional predicate exists to catch.
    """
    stmt = select(
        TaskConnectorRuntimeContext.id,
        TaskConnectorRuntimeContext.connector_type,
        TaskConnectorRuntimeContext.connector_id,
        TaskConnectorRuntimeContext.context,
        sa_cast(TaskConnectorRuntimeContext.context, Text).label("context_text"),
    ).where(TaskConnectorRuntimeContext.task_id == task_id)
    result: dict[ConnectorRef, _ContextRowSnapshot] = {}
    for row in db.execute(stmt):
        connector_type = cast(ConnectorType, str(row.connector_type))
        ref = ConnectorRef(connector_type, int(row.connector_id))
        result[ref] = _ContextRowSnapshot(
            id=int(row.id),
            context=row.context if isinstance(row.context, dict) else {},
            context_text=row.context_text,
        )
    return result


def _update_context_row(
    db: Session, *, row_id: int, context_text_as_read: str, merged: dict[str, Any]
) -> bool:
    """Conditional update: only takes effect if the row's rendered text is
    still exactly what was read. PostgreSQL's ``json`` column type has no
    equality operator, so the comparison casts both sides to text rather
    than comparing ``context`` directly; SQLite has no
    ``IS NOT DISTINCT FROM``, so the comparison is a plain ``=`` and a row
    with no matching id/text is simply not found, not an error. Returns
    whether exactly one row was updated.
    """
    stmt = (
        sa_update(TaskConnectorRuntimeContext)
        .where(
            TaskConnectorRuntimeContext.id == row_id,
            sa_cast(TaskConnectorRuntimeContext.context, Text) == context_text_as_read,
        )
        .values(context=merged)
    )
    result = cast(CursorResult, db.execute(stmt))
    return int(result.rowcount) == 1


def _retry_or_503(
    db: Session, *, attempt: int, user_id: int, team_id: int | None
) -> dict[ConnectorRef, Any]:
    """Recover a lost write inside the values endpoint's bounded retry
    loop, or give up on it.

    A write is lost two ways -- a conditional update that matched no row,
    and an ``IntegrityError`` on a first-ever row for a ref -- and both are
    answered identically, so both branches come here. On the second
    attempt there is no third: the request ends as a 503 the caller may
    retry, with no named reason, which is what tells that caller this was a
    collision rather than something underneath failing. Otherwise the
    transaction is rolled back and a freshly loaded visible-connector set
    is handed back, because ``db.rollback()`` expires every ORM object
    loaded before it, including the connector rows in ``visible`` --
    refetching once here is cheaper than letting the retry (and the
    response assembly after it) trigger a per-object lazy-refresh query
    apiece.
    """
    db.rollback()
    if attempt == 1:
        raise ConnectorRuntimeError(
            ERROR_CONNECTOR_RUNTIME_UNAVAILABLE,
            "Connector runtime context is unavailable.",
            status_code=503,
        )
    return _load_visible_runtime_connectors(db, user_id=user_id, agent_team_id=team_id)


def _validate_values_against_schema(
    ref: ConnectorRef,
    connector: Any,
    context: dict[str, Any],
    secrets: dict[str, Any],
    auth_selector: dict[str, Any],
) -> None:
    schema = _runtime_input_schema(connector)
    for section_name, values in (
        (RUNTIME_INPUT_CONTEXT, context),
        (RUNTIME_INPUT_SECRETS, secrets),
        (RUNTIME_INPUT_AUTH_SELECTOR, auth_selector),
    ):
        declarations = _schema_section(schema, section_name)
        if (
            section_name == RUNTIME_INPUT_AUTH_SELECTOR
            and ref.connector_type != CONNECTOR_TYPE_MCP
        ):
            if values:
                _raise_runtime_error(
                    ERROR_INVALID_RUNTIME_CONTEXT,
                    ref,
                    reason="auth_selector_not_supported",
                )
            continue
        for key in values:
            try:
                validate_runtime_source_key(key)
            except ValueError as exc:
                _raise_runtime_error(
                    ERROR_INVALID_RUNTIME_CONTEXT, ref, reason=str(exc)
                )
            if key not in declarations:
                _raise_runtime_error(
                    ERROR_INVALID_RUNTIME_CONTEXT,
                    ref,
                    reason=f"undeclared_{section_name}_key",
                )


def _runtime_input_schema(connector: Any) -> dict[str, Any]:
    schema = getattr(connector, "runtime_input_schema", None)
    return schema if isinstance(schema, dict) else {}


def _schema_section(schema: dict[str, Any], section_name: str) -> dict[str, Any]:
    section = schema.get(section_name)
    return section if isinstance(section, dict) else {}


def _require_context_values(
    ref: ConnectorRef, connector: Any, context: dict[str, Any]
) -> None:
    declarations = _schema_section(
        _runtime_input_schema(connector), RUNTIME_INPUT_CONTEXT
    )
    for key, declaration in declarations.items():
        try:
            validate_runtime_source_key(key)
        except ValueError as exc:
            _raise_runtime_error(ERROR_INVALID_RUNTIME_CONTEXT, ref, reason=str(exc))
        if _is_required(declaration) and key not in context:
            _raise_runtime_error(
                ERROR_MISSING_RUNTIME_CONTEXT, ref, reason=f"missing_context.{key}"
            )


def _require_ephemeral_values(
    ref: ConnectorRef,
    connector: Any,
    secrets: dict[str, Any],
    auth_selector: dict[str, Any],
    *,
    error_code: str = ERROR_RUNTIME_SECRET_UNAVAILABLE,
) -> None:
    schema = _runtime_input_schema(connector)
    for section_name, values in (
        (RUNTIME_INPUT_SECRETS, secrets),
        (RUNTIME_INPUT_AUTH_SELECTOR, auth_selector),
    ):
        declarations = _schema_section(schema, section_name)
        for key, declaration in declarations.items():
            try:
                validate_runtime_source_key(key)
            except ValueError as exc:
                _raise_runtime_error(
                    ERROR_INVALID_RUNTIME_CONTEXT, ref, reason=str(exc)
                )
            if _is_required(declaration) and key not in values:
                _raise_runtime_error(
                    error_code,
                    ref,
                    reason=RUNTIME_SECRET_REASON_NOT_PROVIDED,
                )


def _require_ephemeral_values_at_binding(
    ref: ConnectorRef,
    connector: Any,
    values: ConnectorRuntimeValues,
    *,
    ephemeral_manifest: dict[str, dict[str, set[str]]] | None,
    error_code: str = ERROR_RUNTIME_SECRET_UNAVAILABLE,
) -> None:
    schema = _runtime_input_schema(connector)
    for section_name, section_values in (
        (RUNTIME_INPUT_SECRETS, values.secrets),
        (RUNTIME_INPUT_AUTH_SELECTOR, values.auth_selector),
    ):
        declarations = _schema_section(schema, section_name)
        for key, declaration in declarations.items():
            if _is_required(declaration) and key not in section_values:
                reason = (
                    RUNTIME_SECRET_REASON_STORE_LOST
                    if _manifest_has_ephemeral_key(
                        ephemeral_manifest, ref, section_name, key
                    )
                    else RUNTIME_SECRET_REASON_NOT_PROVIDED
                )
                _raise_runtime_error(
                    error_code,
                    ref,
                    reason=reason,
                )


def _binding_missing_ephemeral_error_code(task: Task) -> str:
    if str(getattr(task, "source", "")) != "trigger":
        return ERROR_RUNTIME_SECRET_UNAVAILABLE
    config = getattr(task, "agent_config", None)
    if not isinstance(config, dict):
        return ERROR_RUNTIME_SECRET_UNAVAILABLE
    if str(config.get("trigger_type")) == "scheduled":
        return ERROR_SCHEDULED_SECRET_UNAVAILABLE
    return ERROR_RUNTIME_SECRET_UNAVAILABLE


def _require_task_runtime_owner(task: Task, *, expected_user_id: int | None) -> int:
    task_owner_user_id = int(task.user_id)
    # ``Task.user_id`` remains the owner SSOT; the optional expected value is a
    # defensive assertion for service callers that carry an independent owner.
    if expected_user_id is not None and int(expected_user_id) != task_owner_user_id:
        raise ConnectorRuntimeError(
            ERROR_CONNECTOR_RUNTIME_UNAVAILABLE,
            "Connector runtime context is unavailable.",
            details={"reason": "runtime_owner_mismatch"},
            status_code=503,
        )
    return task_owner_user_id


def _task_source(task: Task) -> str | None:
    source = task.source
    return source if isinstance(source, str) else None


def _resolve_runtime_values(
    *,
    task_id: int,
    turn_id: str | None,
    task_source: str | None,
    user_id: int,
    ref: ConnectorRef,
    values: ConnectorRuntimeValues,
) -> ConnectorRuntimeValues:
    resolver = _runtime_resolver_for_task_source(task_source)
    if resolver is None:
        return values
    resolved = resolver(
        ConnectorRuntimeRequest(
            task_id=task_id,
            turn_id=turn_id,
            user_id=user_id,
            connector_ref=ref,
            values=values,
            task_source=task_source,
        )
    )
    return resolved if resolved is not None else values


def _manifest_has_ephemeral_key(
    manifest: dict[str, dict[str, set[str]]] | None,
    ref: ConnectorRef,
    section_name: str,
    key: str,
) -> bool:
    if not isinstance(manifest, dict):
        return False
    ref_manifest = manifest.get(ref.storage_key)
    if not isinstance(ref_manifest, dict):
        return False
    keys = ref_manifest.get(section_name)
    return isinstance(keys, set) and key in keys


def _is_required(declaration: Any) -> bool:
    return isinstance(declaration, dict) and bool(declaration.get("required"))


def _canonical_json_text(value: Any) -> str:
    """The value's canonical JSON text: keys sorted, no incidental
    whitespace. Two values render the same text only when they would store
    the same JSON, which comparing the decoded objects does not answer --
    Python reads ``1``, ``1.0`` and ``True`` as equal to each other, while
    the JSON they store (``1``, ``1.0``, ``true``) differs. Compare values
    through this whenever the question is "would storing this change what
    is already there".
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _canonical_json(value: Any) -> Any:
    return json.loads(_canonical_json_text(value))


def _canonical_json_value(value: dict[str, Any]) -> dict[str, Any]:
    return cast(dict[str, Any], _canonical_json(value))


def _raise_runtime_error(
    code: str, ref: ConnectorRef, *, reason: str | None = None
) -> None:
    details = {}
    if reason is not None:
        details["reason"] = reason
    raise ConnectorRuntimeError(
        code,
        _message_for_code(code),
        connector_ref=ref,
        details=details,
        status_code=_status_for_code(code),
    )


def _message_for_code(code: str) -> str:
    return {
        ERROR_CONNECTOR_NOT_FOUND: "Connector not found or not accessible.",
        ERROR_INVALID_RUNTIME_CONTEXT: "Invalid connector runtime context.",
        ERROR_MISSING_RUNTIME_CONTEXT: "Required connector runtime context is missing.",
        ERROR_RUNTIME_CONTEXT_IMMUTABLE: "Connector runtime context cannot change after task creation.",
        ERROR_RUNTIME_SECRET_UNAVAILABLE: "Required runtime secret is unavailable.",
        ERROR_SCHEDULED_SECRET_UNAVAILABLE: "Required scheduled runtime secret is unavailable.",
        ERROR_RUNTIME_SECRET_NOT_ALLOWED: "Runtime secret is not allowed for this entrypoint.",
    }.get(code, "Invalid connector runtime context.")


def _status_for_code(code: str) -> int:
    if code == ERROR_CONNECTOR_NOT_FOUND:
        return 404
    if code == ERROR_RUNTIME_CONTEXT_IMMUTABLE:
        return 409
    return 400
