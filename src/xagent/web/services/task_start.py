"""Runner-owned acceptance and scheduling for HTTP and legacy task starts.

Each entry preserves its transport's existing transaction and cancellation
semantics. Protocol adapters pass detached identities and inputs; claims,
connector runtime values and background task handles stay inside the runner.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Optional, cast

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ...config import get_shared_task_execution_enabled
from ..models.agent import Agent
from ..models.database import get_session_local
from ..models.task import Task, TaskStatus
from ..models.task_command import TaskExecutionCommand
from ..models.task_input_receipt import TaskInputReceipt
from ..models.workforce import WorkforceRun
from .a2a_protocol import A2ATaskSnapshot, new_context_id, task_context_id
from .a2a_task_read import load_a2a_task_snapshot
from .agent_store import AgentStore
from .api_idempotency import IdempotencyClaim, bind_task_no_commit
from .connector_runtime import (
    bind_create_connector_runtime_plan,
    persist_create_connector_runtime_context,
    pop_ephemeral_runtime_values,
    prepare_append_connector_runtime,
    prepare_create_connector_runtime,
    store_ephemeral_runtime_values,
)
from .conversation_storage_rollout import new_task_conversation_storage_version
from .db_runtime import drain_async_task_cancellation_safe, run_db_io_cancellation_safe
from .expired_tasks import find_expired_task
from .file_turn import (
    append_uploaded_files_context,
    build_uploaded_files_context,
    normalize_attachments_for_persistence,
    resolve_turn_file_infos,
)
from .managed_file_ref import (
    DurableObjectIntegrityError,
    DurableStorageOperationError,
    log_durable_storage_fault,
)
from .prompt_context import filter_prompt_context
from .response_format import (
    ResponseFormatChange,
    echo_for_change,
    echo_for_config,
    store_response_format,
)
from .task_command_transport import (
    _resolve_actor_subject,
    command_identity_matches_task,
    notify_task_command_dispatcher,
)
from .task_dispatch_cap import DispatchClass
from .task_execution_controller import task_execution_controller
from .task_orchestrator import (
    TaskTurnError,
    TaskTurnFileBindingError,
    TaskTurnNotFoundError,
    TaskTurnOrchestrator,
    TaskTurnPayload,
    TurnKind,
    TurnStarted,
    _EnqueuedTurn,
    _PreparedTurn,
    _retire_turn_session_best_effort,
    commit_claimed_turn_or_reconcile,
    timezone_schedule_context,
)
from .task_resume import resume_a2a_task
from .task_runtime import PROMPT_CONTEXT_AGENT_CONFIG_KEY

logger = logging.getLogger(__name__)
_TERMINAL_STATUSES = {TaskStatus.COMPLETED, TaskStatus.FAILED}


class SdkCreateTurnRejected(TaskTurnError):
    """A CREATE scheduling rejection, distinct from preparation failures."""


class TaskStartRejected(Exception):
    """A domain rejection for the API to translate to its protocol.

    ``expired_at`` is set only on a ``task_expired`` rejection (see
    :func:`resolve_sdk_task`), together with ``task_id``. ``fields`` is set
    only on a ``prompt_context_fields_rejected`` rejection: the rejected
    ``prompt_context`` field names, in input order.
    """

    def __init__(
        self,
        reason: str,
        *,
        task_id: int | None = None,
        context_id: str | None = None,
        expired_at: datetime | None = None,
        fields: tuple[str, ...] = (),
    ):
        super().__init__(reason)
        self.reason = reason
        self.task_id = task_id
        self.context_id = context_id
        self.expired_at = expired_at
        self.fields = fields


@dataclass(frozen=True)
class SdkTaskScope:
    """Authenticated SDK owner; exactly one owner ID is set.

    ``agent_id`` or ``workforce_id`` is the owner a runtime key is bound to;
    ``user_id`` is the holder of a personal key. A scope with none of them
    set matches no task.
    """

    agent_id: int | None
    workforce_id: int | None
    user_id: int | None = None


SdkCredentialKind = Literal["runtime", "personal"]
_PERSONAL_CREDENTIAL = "personal"
# ``tasks.sdk_credential_kind`` for each SDK credential kind. A runtime key
# stores NULL, which is also what every other task writer leaves, so a task
# created before the column existed reads as a runtime-key task.
_SDK_CREDENTIAL_KIND_COLUMN: dict[str, str | None] = {
    "runtime": None,
    "personal": _PERSONAL_CREDENTIAL,
}


@dataclass(frozen=True)
class TaskStartResult:
    """Public start state without the orchestration task handle.

    accepted_at is the creation timestamp for CREATE. For APPEND it is the
    committed turn update timestamp, or the START command's creation timestamp
    when the turn is queued and the task row is left unchanged.
    """

    task_id: int
    agent_id: int
    status: TaskStatus
    accepted_at: datetime | None
    run_id: str
    state_version: int
    control_state: str
    # The format in force on the task once the request was handled. Neither
    # field has a default, so a construction site that forgets them fails.
    response_format_type: str
    response_format_name: str
    # Set only by task creation: the class its start command was given. None for
    # an append, and for a creation that runs in this process.
    dispatch_class: DispatchClass | None = None


def _resolve_turn_files(
    *,
    file_ids: list[str],
    owner_user_id: int,
    db: Session,
    task_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Resolve every ``file_id`` up front (all-or-nothing) WITHOUT binding.

    Called before the task is committed (create) or the turn is claimed
    (append), so a bad/unowned/already-bound id fails with 400 before any
    task row is created or mutated -- no orphan task, no binding stuck to a
    turn that later 409s. Actual binding happens via :func:`bind_turn_files`
    only after the turn is committed to running.
    """
    if not file_ids:
        return []
    try:
        file_infos, missing = resolve_turn_file_infos(
            file_ids=file_ids,
            owner_user_id=owner_user_id,
            db=db,
            task_id=task_id,
        )
    except DurableObjectIntegrityError:
        # Precedes the parent arm: permanent corruption, already logged at
        # ERROR with both checksums where it is raised. The envelope is left
        # as-is deliberately -- reclassifying it for the SDK is a compatibility
        # change, not a logging one -- but it must not also emit a
        # transient-outage warning.
        raise
    except DurableStorageOperationError as exc:
        # Transient storage fault, not a client error -- 503 so SDK can retry.
        # The SDK adapter returns a 503 envelope without a traceback, so
        # this log line is the only record of the provider fault (#1467).
        # ``task_id`` is None on the create path -- one of this function's two
        # callers, not an edge case -- so the owner and the requested ids carry
        # the identification there.
        log_durable_storage_fault(
            logger,
            "turn attachment resolution",
            exc,
            task_id=task_id,
            owner_user_id=owner_user_id,
            file_ids=",".join(file_ids),
        )
        raise
    if missing:
        raise TaskTurnFileBindingError(missing)
    return file_infos


def _turn_payload(content: str, file_infos: list[dict[str, Any]]) -> TaskTurnPayload:
    """Build a :class:`TaskTurnPayload`, file-enriching the execution channel.

    Consolidates the payload construction shared by create and append so the
    transcript-vs-execution split can't drift between the two entry points.
    """
    if not file_infos:
        return TaskTurnPayload(transcript_message=content)
    context = build_uploaded_files_context(file_infos)
    return TaskTurnPayload(
        transcript_message=content,
        execution_message=append_uploaded_files_context(content, context),
        attachments=normalize_attachments_for_persistence(file_infos) or None,
        file_ids=tuple(str(info["file_id"]) for info in file_infos),
    )


def _prompt_context_value_for_agent(
    prompt_context: dict[str, Any] | None, agent: Agent, *, signed: bool
) -> dict[str, Any] | None:
    """Return the value to store for ``prompt_context``, or None for none.

    Signed values (runtime keys) skip the field whitelist and the length
    limits; declarations still supply field descriptions.
    Unsigned values (personal keys) are all or nothing: a field the agent
    does not declare, or longer than its declared length, rejects the whole
    request with ``prompt_context_fields_rejected``. Callers run this before
    any write, so a rejection leaves nothing behind.
    """
    if prompt_context is None:
        return None
    value, rejected = filter_prompt_context(
        prompt_context, agent.prompt_context_fields, signed=signed
    )
    if rejected and not signed:
        raise TaskStartRejected("prompt_context_fields_rejected", fields=rejected)
    return value


def _store_connector_runtime_values_or_fail(
    *,
    task_id: int,
    turn_id: str,
    values_by_ref: dict,
    db: Session,
) -> None:
    try:
        if get_shared_task_execution_enabled():
            from .task_runtime_secrets import stage_runtime_values

            stage_runtime_values(
                db, task_id=task_id, turn_id=turn_id, values_by_ref=values_by_ref
            )
        else:
            store_ephemeral_runtime_values(turn_id, values_by_ref)
    except Exception as exc:
        pop_ephemeral_runtime_values(turn_id)
        logger.warning(
            "Connector runtime setup failed for task %s turn %s",
            task_id,
            turn_id,
        )
        raise TaskStartRejected("connector_runtime_setup_failed") from exc


@dataclass(frozen=True)
class _PreparedCreateTaskStart:
    """Detached result of the atomic create-and-claim transaction."""

    task_id: int
    agent_id: int
    task_owner_user_id: int
    created_at: datetime
    payload: TaskTurnPayload
    claimed_turn: _PreparedTurn
    dispatch_class: DispatchClass | None = None


@dataclass(frozen=True)
class _PreparedAppendTurn:
    """Detached result of the atomic append claim transaction."""

    task_id: int
    agent_id: int
    task_owner_user_id: int
    payload: TaskTurnPayload
    claimed_turn: _PreparedTurn
    # The format on the task as the claiming transaction left it.
    response_format_type: str
    response_format_name: str


def _prepare_created_task_isolated(
    *,
    agent_id: int,
    task_owner_user_id: int,
    actor_user_id: int,
    message: str,
    file_ids: tuple[str, ...],
    connector_runtime_context: tuple[dict[str, Any], ...],
    prompt_context: dict[str, Any] | None = None,
    timezone: str | None = None,
    requested_dispatch_class: str | None = None,
    requested_priority: int | None = None,
    response_format: ResponseFormatChange = None,
    credential_kind: SdkCredentialKind,
    idempotency_claim: IdempotencyClaim | None = None,
) -> _PreparedCreateTaskStart:
    """Create, claim, and commit the first turn in one DB transaction."""

    stored_credential_kind = _SDK_CREDENTIAL_KIND_COLUMN[credential_kind]
    SessionLocal = get_session_local()
    db = SessionLocal()
    payload: TaskTurnPayload | None = None
    owned_task_id = 0
    try:
        if stored_credential_kind == _PERSONAL_CREDENTIAL:
            # A personal key runs only an agent its holder can see. Nothing
            # the agent declares, and no file or connector input, is read
            # before this check.
            agent = AgentStore(db).get_owned_agent(task_owner_user_id, agent_id)
        else:
            agent = db.get(Agent, agent_id)
        if agent is None:
            raise TaskStartRejected("agent_not_found")
        prompt_context_value = _prompt_context_value_for_agent(
            prompt_context,
            agent,
            signed=stored_credential_kind != _PERSONAL_CREDENTIAL,
        )

        file_infos = _resolve_turn_files(
            file_ids=list(file_ids),
            owner_user_id=task_owner_user_id,
            db=db,
            task_id=None,
        )
        task = Task(
            user_id=task_owner_user_id,
            title=message[:50] or "SDK task",
            description=message,
            status=TaskStatus.PENDING,
            agent_id=agent_id,
            input=message,
            source="sdk",
            sdk_credential_kind=stored_credential_kind,
            is_visible=False,
            requested_dispatch_class=requested_dispatch_class,
            dispatch_priority=requested_priority,
            conversation_storage_version=new_task_conversation_storage_version(
                db, entry="sdk", owner_user_id=task_owner_user_id
            ),
        )
        new_task_agent_config = store_response_format(
            (
                {PROMPT_CONTEXT_AGENT_CONFIG_KEY: prompt_context_value}
                if prompt_context_value is not None
                else {}
            ),
            response_format,
        )
        # A task that carries neither a prompt context nor a format keeps the
        # column unset.
        if new_task_agent_config:
            setattr(task, "agent_config", new_task_agent_config)
        runtime_plan = prepare_create_connector_runtime(
            db=db,
            agent=agent,
            task_source="sdk",
            connector_user_id=task_owner_user_id,
            payload_items=connector_runtime_context,
        )
        bind_create_connector_runtime_plan(task=task, plan=runtime_plan)

        db.add(task)
        db.flush()
        task_id = int(task.id)
        owned_task_id = task_id
        persist_create_connector_runtime_context(
            db=db,
            task_id=task_id,
            plan=runtime_plan,
        )
        payload = _turn_payload(message, file_infos)
        if get_shared_task_execution_enabled():
            _store_connector_runtime_values_or_fail(
                task_id=task_id,
                turn_id=payload.turn_id,
                db=db,
                values_by_ref=runtime_plan.ephemeral_by_ref,
            )

        claimed_turn = TaskTurnOrchestrator.claim_created_turn_no_commit(
            db,
            task_id=task_id,
            task_owner_user_id=task_owner_user_id,
            payload=payload,
            actor_user_id=actor_user_id,
            context=timezone_schedule_context(timezone),
        )
        if not get_shared_task_execution_enabled():
            _store_connector_runtime_values_or_fail(
                task_id=task_id,
                turn_id=payload.turn_id,
                db=db,
                values_by_ref=runtime_plan.ephemeral_by_ref,
            )

        created_at = db.query(Task.created_at).filter(Task.id == task_id).scalar()
        if created_at is None:
            raise RuntimeError("created task has no creation timestamp")
        # Read in the transaction that stages the command, so the reported
        # class is the one that commits.
        start_dispatch_class: DispatchClass | None = None
        if isinstance(claimed_turn, _EnqueuedTurn):
            start_dispatch_class = cast(
                DispatchClass,
                db.execute(
                    select(TaskExecutionCommand.dispatch_class).where(
                        TaskExecutionCommand.id == claimed_turn.command_db_id
                    )
                ).scalar_one(),
            )
        if idempotency_claim is not None:
            # Same transaction as the task: the key is bound to it or to nothing.
            bind_task_no_commit(db, idempotency_claim, task_id)
        commit_claimed_turn_or_reconcile(
            db,
            task_id=task_id,
            task_owner_user_id=task_owner_user_id,
            payload=payload,
            claimed=claimed_turn,
        )
        return _PreparedCreateTaskStart(
            task_id=task_id,
            agent_id=agent_id,
            task_owner_user_id=task_owner_user_id,
            created_at=created_at,
            payload=payload,
            claimed_turn=claimed_turn,
            dispatch_class=start_dispatch_class,
        )
    except Exception:
        db.rollback()
        if payload is not None and not get_shared_task_execution_enabled():
            pop_ephemeral_runtime_values(payload.turn_id)
        raise
    finally:
        _retire_turn_session_best_effort(db, task_id=owned_task_id)


def validate_sdk_owner_scope(
    scope: SdkTaskScope,
    *,
    request_agent_id: int | None,
    request_workforce_id: int | None,
    task_agent_id: int,
) -> None:
    """Validate a request body's owner-scoping fields against the key.

    Shared by every ``/v1/chat/tasks/{task_id}/*`` write that reuses the
    ``AppendMessageRequest``-shaped owner fields (append, reply): an
    agent-bound key must pass a matching ``agent_id`` and no
    ``workforce_id``; a workforce-bound key must not pass ``agent_id``
    and, if it passes ``workforce_id``, it must match the bound
    workforce; a personal key may pass ``agent_id`` only as the task's
    own ``task_agent_id`` and never passes ``workforce_id``. A scope with
    no owner is ``task_not_found``. Task ownership itself must already be
    resolved (e.g. via :func:`resolve_sdk_task`) before calling this, so
    an unrelated task stays an opaque ``task_not_found`` even when the
    body also names the wrong owner.
    """
    if scope.agent_id is not None:
        if request_agent_id is None:
            raise TaskStartRejected("agent_id_required")
        if request_agent_id != scope.agent_id:
            raise TaskStartRejected("agent_not_found")
        if request_workforce_id is not None:
            raise TaskStartRejected("workforce_not_found")
    elif scope.workforce_id is not None:
        if request_agent_id is not None:
            raise TaskStartRejected("agent_not_found")
        if (
            request_workforce_id is not None
            and request_workforce_id != scope.workforce_id
        ):
            raise TaskStartRejected("workforce_not_found")
    elif scope.user_id is not None:
        if request_agent_id is not None and request_agent_id != task_agent_id:
            raise TaskStartRejected("agent_not_found")
        if request_workforce_id is not None:
            raise TaskStartRejected("workforce_not_found")
    else:
        raise TaskStartRejected("task_not_found")


def ensure_sdk_task_agent_reachable(
    db: Session, scope: SdkTaskScope, task: Task
) -> None:
    """Raise ``agent_not_found`` unless a personal key's holder can still run
    the task's agent.

    Called by the writes that start work on an existing task (append,
    reply), in the session that authorized the task and before anything
    the agent declares is read. A runtime key is bound to its agent or
    workforce, so nothing is re-checked for one.
    """
    if scope.user_id is None:
        return
    agent = AgentStore(db).get_owned_agent(int(task.user_id), int(task.agent_id))
    if agent is None:
        raise TaskStartRejected("agent_not_found")


def _prepare_append_turn_isolated(
    *,
    task_id: int,
    scope: SdkTaskScope,
    request_agent_id: int | None,
    request_workforce_id: int | None,
    actor_user_id: int,
    message: str,
    file_ids: tuple[str, ...],
    connector_runtime_context: tuple[dict[str, Any], ...],
    prompt_context: dict[str, Any] | None = None,
    response_format: ResponseFormatChange = None,
    idempotency_claim: IdempotencyClaim | None = None,
) -> _PreparedAppendTurn:
    """Resolve append authorization and runtime inputs into detached values."""

    SessionLocal = get_session_local()
    db = SessionLocal()
    payload: TaskTurnPayload | None = None
    try:
        task = resolve_sdk_task(task_id, scope, db)
        task_owner_user_id = int(task.user_id)

        # Task ownership is resolved first so an unrelated task remains an
        # opaque task_not_found even when the body also names the wrong owner.
        validate_sdk_owner_scope(
            scope,
            request_agent_id=request_agent_id,
            request_workforce_id=request_workforce_id,
            task_agent_id=int(task.agent_id),
        )
        ensure_sdk_task_agent_reachable(db, scope, task)

        runtime_agent = db.get(Agent, int(task.agent_id))
        if runtime_agent is None:
            raise TaskStartRejected("runtime_agent_missing")
        # ``None`` means absent (or explicit null): replay what the task has.
        # A provided object replaces the stored value; ``{}`` clears the key.
        if prompt_context is not None:
            prompt_context_value = _prompt_context_value_for_agent(
                prompt_context,
                runtime_agent,
                signed=cast("str | None", task.sdk_credential_kind)
                != _PERSONAL_CREDENTIAL,
            )
            task_agent_config = (
                dict(task.agent_config) if isinstance(task.agent_config, dict) else {}
            )
            if prompt_context_value is not None:
                task_agent_config[PROMPT_CONTEXT_AGENT_CONFIG_KEY] = (
                    prompt_context_value
                )
            else:
                task_agent_config.pop(PROMPT_CONTEXT_AGENT_CONFIG_KEY, None)
            setattr(task, "agent_config", task_agent_config)
        # ``None`` keeps the stored format; the write shares this transaction
        # with the claim below, so a rejected append leaves the format alone.
        if response_format is not None:
            setattr(
                task,
                "agent_config",
                store_response_format(
                    task.agent_config if isinstance(task.agent_config, dict) else {},
                    response_format,
                ),
            )
        runtime_plan = prepare_append_connector_runtime(
            db=db,
            agent=runtime_agent,
            task=task,
            connector_user_id=task_owner_user_id,
            payload_items=connector_runtime_context,
        )

        file_infos = _resolve_turn_files(
            file_ids=list(file_ids),
            owner_user_id=task_owner_user_id,
            db=db,
            task_id=int(task.id),
        )
        payload = _turn_payload(message, file_infos)
        if get_shared_task_execution_enabled():
            _store_connector_runtime_values_or_fail(
                task_id=int(task.id),
                turn_id=payload.turn_id,
                db=db,
                values_by_ref=runtime_plan.ephemeral_by_ref,
            )

        if prompt_context is not None or response_format is not None:
            # The shared-mode claim re-reads the task row with
            # ``populate_existing`` and this session does not autoflush, so an
            # unflushed config write would be discarded there. The flush stays
            # inside the claim's transaction, so a refused append rolls it back,
            # and it comes after the file and connector preparation so the row
            # is not locked while files are fetched.
            db.flush()
        claimed_turn = TaskTurnOrchestrator.claim_append_turn_no_commit(
            db,
            task_id=int(task.id),
            task_owner_user_id=task_owner_user_id,
            payload=payload,
            actor_user_id=actor_user_id,
        )
        # The claim reads the config back from the row it accepted, so the echo
        # matches what this turn runs with even if another append changed the
        # format after this request loaded the task.
        response_format_type, response_format_name = echo_for_config(
            claimed_turn.agent_config
        )
        if not get_shared_task_execution_enabled():
            _store_connector_runtime_values_or_fail(
                task_id=int(task.id),
                turn_id=payload.turn_id,
                db=db,
                values_by_ref=runtime_plan.ephemeral_by_ref,
            )

        prepared = _PreparedAppendTurn(
            task_id=int(task.id),
            agent_id=int(task.agent_id),
            task_owner_user_id=task_owner_user_id,
            payload=payload,
            claimed_turn=claimed_turn,
            response_format_type=response_format_type,
            response_format_name=response_format_name,
        )
        if idempotency_claim is not None:
            bind_task_no_commit(db, idempotency_claim, int(task.id))
        commit_claimed_turn_or_reconcile(
            db,
            task_id=int(task.id),
            task_owner_user_id=task_owner_user_id,
            payload=payload,
            claimed=claimed_turn,
        )
        return prepared
    except Exception:
        db.rollback()
        if payload is not None and not get_shared_task_execution_enabled():
            pop_ephemeral_runtime_values(payload.turn_id)
        raise
    finally:
        _retire_turn_session_best_effort(db, task_id=task_id)


def resolve_sdk_task(task_id: int, scope: SdkTaskScope, db: Session) -> Task:
    """Resolve a task_id against the calling key's ownership AND
    SDK-source scope.

    Returns the :class:`Task` row when the task:

      1. Exists.
      2. Belongs to the key's owner -- directly (``Task.agent_id`` for
         an agent-bound key) or through a workforce run
         (``WorkforceRun.task_id`` for a workforce-bound key; the
         binding is 1:1 unique) -- and was created by that kind of key:
         a runtime key reaches only tasks whose ``sdk_credential_kind``
         is NULL. A personal key reaches only tasks its holder owns
         (``Task.user_id``), that a personal key created
         (``sdk_credential_kind == "personal"``) and whose agent still
         exists.
      3. Was created by the SDK (``source == "sdk"``).

    A scope with no owner matches nothing. Any other case — missing row,
    row belongs to a different owner or credential kind, or row was
    created by the Web UI / internal paths — raises
    :class:`TaskStartRejected` with ``task_not_found``. Missing and
    inaccessible tasks share one rejection so adapters can preserve
    non-disclosing error responses.

    The ``source == "sdk"`` filter exists because an SDK API key
    binds to an owner, not to a particular product surface. Without
    it, an SDK client could read or append to any task the Web UI
    created under the same owner (the user's own historical Web UI
    chats or workforce runs, for example). Whether that's intentional
    is a product decision, but the safe default for a public SDK is to
    scope lookups to tasks the SDK itself created — ``POST
    /v1/chat/tasks`` and ``POST /v1/workforces/{id}/runs`` both write
    ``source="sdk"`` so this is well-defined.

    A task the retention purge expired raises ``task_expired`` instead,
    but only when its tombstone passes this same predicate (see
    :func:`_raise_if_expired_for_scope`). Every v1 route addressed by a
    task id resolves through here, so each one tells "expired" apart
    from "not found" identically, including the SSE readers that run
    after the stream's headers are sent.

    Args:
        task_id: Path parameter from the route.
        scope: Detached owner IDs resolved by API-key authentication.
        db: SQLAlchemy session.

    Raises:
        TaskStartRejected: ``task_not_found`` when the task is missing,
            not owned by the calling key, or not created by the SDK;
            ``task_expired`` (with ``task_id`` and ``expired_at``) when
            retention expired a task the calling key could have seen.
    """
    # This predicate (source == "sdk", plus the key's agent, workforce or
    # holder and the credential kind) must stay column-for-column identical
    # to the tombstone predicate in _raise_if_expired_for_scope below --
    # otherwise a key could see a task live that its tombstone would hide,
    # or vice versa, after retention deletes the row.
    # tests/web/api/v1/test_expired_tasks.py's
    # test_resolve_sdk_task_live_and_tombstone_predicates_agree checks the
    # two predicates against each other across agent, workforce and
    # personal keys, credential kinds and task sources; update it alongside
    # either predicate.
    query = db.query(Task).filter(
        Task.id == task_id,
        Task.source == "sdk",
    )
    if scope.agent_id is not None:
        query = query.filter(
            Task.agent_id == scope.agent_id,
            Task.sdk_credential_kind.is_(None),
        )
    elif scope.workforce_id is not None:
        query = query.join(WorkforceRun, WorkforceRun.task_id == Task.id).filter(
            WorkforceRun.workforce_id == scope.workforce_id,
            Task.sdk_credential_kind.is_(None),
        )
    elif scope.user_id is not None:
        query = query.filter(
            Task.user_id == scope.user_id,
            Task.sdk_credential_kind == _PERSONAL_CREDENTIAL,
            Task.agent_id.is_not(None),
        )
    else:
        raise TaskStartRejected("task_not_found")
    task = query.first()
    if task is None:
        _raise_if_expired_for_scope(task_id, scope, db)
        raise TaskStartRejected("task_not_found")
    return task


def _raise_if_expired_for_scope(task_id: int, scope: SdkTaskScope, db: Session) -> None:
    """Raise ``task_expired`` if retention expired a task ``scope`` could see.

    The tombstone is held to :func:`resolve_sdk_task`'s own predicate,
    column for column: ``source == "sdk"``, the key's agent, workforce or
    holder, and the credential kind (NULL for a runtime key; ``personal``
    with an agent still set for a personal key). A scope with no owner
    matches no tombstone. The workforce is read from the tombstone rather than
    through ``WorkforceRun``: the purge SETs ``WorkforceRun.task_id``
    NULL, so the join the live lookup uses can no longer prove the
    binding, and the tombstone recorded it before the delete for exactly
    this read. A tombstone that fails the predicate returns silently, so
    the caller answers the same ``task_not_found`` a missing task gets
    and an id's existence is not disclosed to a key that could not have
    seen it live.

    Only the retention purge writes tombstones, so a task its owner
    deleted still falls through to ``task_not_found``. A live task always
    wins: :func:`find_expired_task` returns nothing while one holds the
    id, including a live task the key simply does not own.
    """
    tombstone = find_expired_task(db, task_id)
    if tombstone is None or tombstone.source != "sdk":
        return
    if scope.agent_id is not None:
        if (
            tombstone.agent_id != scope.agent_id
            or tombstone.sdk_credential_kind is not None
        ):
            return
    elif scope.workforce_id is not None:
        if (
            tombstone.workforce_id != scope.workforce_id
            or tombstone.sdk_credential_kind is not None
        ):
            return
    elif scope.user_id is not None:
        if (
            tombstone.user_id != scope.user_id
            or tombstone.sdk_credential_kind != _PERSONAL_CREDENTIAL
            or tombstone.agent_id is None
        ):
            return
    else:
        return
    raise TaskStartRejected(
        "task_expired",
        task_id=int(tombstone.task_id),
        expired_at=tombstone.expired_at,
    )


async def create_sdk_task(
    *,
    agent_id: int,
    task_owner_user_id: int,
    actor_user_id: int,
    message: str,
    file_ids: tuple[str, ...],
    connector_runtime_context: tuple[dict[str, Any], ...],
    timezone: str | None,
    requested_dispatch_class: str | None = None,
    requested_priority: int | None = None,
    prompt_context: dict[str, Any] | None = None,
    response_format: ResponseFormatChange = None,
    credential_kind: SdkCredentialKind,
    idempotency_claim: IdempotencyClaim | None = None,
) -> TaskStartResult:
    """Create an SDK task and schedule its first turn.

    ``credential_kind`` is the kind of key that authorized the call and is
    recorded on the task. For ``"personal"``, the agent must be one
    ``task_owner_user_id`` can see; otherwise the caller has already bound
    ``agent_id`` to the key.
    """

    async def _prepare_and_schedule() -> tuple[_PreparedCreateTaskStart, TurnStarted]:
        prepared = await run_db_io_cancellation_safe(
            lambda: _prepare_created_task_isolated(
                actor_user_id=actor_user_id,
                agent_id=agent_id,
                task_owner_user_id=task_owner_user_id,
                message=message,
                file_ids=file_ids,
                connector_runtime_context=connector_runtime_context,
                prompt_context=prompt_context,
                timezone=timezone,
                requested_dispatch_class=requested_dispatch_class,
                requested_priority=requested_priority,
                response_format=response_format,
                credential_kind=credential_kind,
                idempotency_claim=idempotency_claim,
            )
        )
        try:
            started = await TaskTurnOrchestrator.schedule_claimed_create_turn(
                task_id=prepared.task_id,
                task_owner_user_id=prepared.task_owner_user_id,
                actor_user_id=actor_user_id,
                payload=prepared.payload,
                claimed=prepared.claimed_turn,
                context=timezone_schedule_context(timezone),
            )
        except TaskTurnError as exc:
            pop_ephemeral_runtime_values(prepared.payload.turn_id)
            raise SdkCreateTurnRejected(exc.reason) from exc
        except BaseException:
            pop_ephemeral_runtime_values(prepared.payload.turn_id)
            raise
        return prepared, started

    # The owned child starts before the first await. If the caller is cancelled
    # after RUNNING commits, scheduling (or its exact-lease compensation) still
    # settles before cancellation propagates.
    start_task = asyncio.create_task(_prepare_and_schedule())
    prepared, started = await drain_async_task_cancellation_safe(start_task)

    # A new task has no earlier format, so the request's own change is the
    # whole story.
    response_format_type, response_format_name = echo_for_change(response_format)
    return TaskStartResult(
        task_id=prepared.task_id,
        agent_id=prepared.agent_id,
        status=started.status,
        accepted_at=prepared.created_at,
        run_id=started.run_id,
        state_version=started.state_version,
        control_state=started.control_state,
        response_format_type=response_format_type,
        response_format_name=response_format_name,
        dispatch_class=prepared.dispatch_class,
    )


async def append_sdk_turn(
    *,
    task_id: int,
    scope: SdkTaskScope,
    actor_user_id: int,
    request_agent_id: int | None,
    request_workforce_id: int | None,
    message: str,
    file_ids: tuple[str, ...],
    connector_runtime_context: tuple[dict[str, Any], ...],
    prompt_context: dict[str, Any] | None = None,
    response_format: ResponseFormatChange = None,
    idempotency_claim: IdempotencyClaim | None = None,
) -> TaskStartResult:
    async def _prepare_and_begin() -> tuple[_PreparedAppendTurn, TurnStarted]:
        # A runner may still be finishing local cleanup after its terminal
        # status is visible in the database. Reject that tail window before
        # the domain-owned transaction stages any append mutation. The atomic
        # status predicate inside the transaction remains authoritative across
        # workers and concurrent requests.
        if not get_shared_task_execution_enabled():
            TaskTurnOrchestrator.ensure_no_background_turn(task_id)
        prepared = await run_db_io_cancellation_safe(
            lambda: _prepare_append_turn_isolated(
                actor_user_id=actor_user_id,
                task_id=task_id,
                scope=scope,
                request_agent_id=request_agent_id,
                request_workforce_id=request_workforce_id,
                message=message,
                file_ids=file_ids,
                connector_runtime_context=connector_runtime_context,
                prompt_context=prompt_context,
                response_format=response_format,
                idempotency_claim=idempotency_claim,
            )
        )
        try:
            started = await TaskTurnOrchestrator.schedule_claimed_turn(
                task_id=prepared.task_id,
                task_owner_user_id=prepared.task_owner_user_id,
                actor_user_id=actor_user_id,
                payload=prepared.payload,
                claimed=prepared.claimed_turn,
                kind=TurnKind.APPEND,
            )
        except BaseException:
            pop_ephemeral_runtime_values(prepared.payload.turn_id)
            raise
        return prepared, started

    start_task = asyncio.create_task(_prepare_and_begin())
    prepared, started = await drain_async_task_cancellation_safe(start_task)
    return TaskStartResult(
        task_id=prepared.task_id,
        agent_id=prepared.agent_id,
        status=started.status,
        accepted_at=started.accepted_at,
        run_id=started.run_id,
        state_version=started.state_version,
        control_state=started.control_state,
        response_format_type=prepared.response_format_type,
        response_format_name=prepared.response_format_name,
    )


@dataclass(frozen=True)
class _A2ATurnPreparation:
    """Detached result of the worker-owned A2A preparation transaction."""

    task: A2ATaskSnapshot
    created_task: bool
    kind: TurnKind
    payload: TaskTurnPayload
    claimed_turn: _PreparedTurn | None


def _input_hash(values: list[Any]) -> str:
    return hashlib.sha256(
        json.dumps(values, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _replay_a2a_input(
    db: Session,
    receipt: TaskInputReceipt,
    *,
    payload_hash: str,
    text: str,
    context_id: str | None,
    agent_id: int,
    owner_id: int,
) -> A2ATaskSnapshot:
    task = db.get(Task, receipt.task_id) if receipt.task_id is not None else None
    command = (
        db.get(TaskExecutionCommand, receipt.command_db_id)
        if receipt.command_db_id is not None
        else None
    )
    if (
        task is None
        or command is None
        or task.user_id != owner_id
        or task.agent_id != agent_id
        or task.source != "a2a"
        or command.task_id != task.id
        or not command_identity_matches_task(db, task, command)
    ):
        raise TaskStartRejected("a2a_input_unavailable")
    if receipt.payload_hash != payload_hash and not (
        context_id is not None
        and context_id == task_context_id(task)
        and receipt.payload_hash == _input_hash([text, None])
    ):
        raise TaskStartRejected("a2a_input_conflict")
    return A2ATaskSnapshot.from_task(task)


def _prepare_a2a_turn_sync(
    *,
    agent_id: int,
    task_owner_user_id: int,
    agent_execution_mode: str,
    text: str,
    message_id: str,
    key_prefix: str,
    context_id: str | None,
    task_id: int | None,
) -> _A2ATurnPreparation | A2ATaskSnapshot:
    """Create/claim or validate an A2A turn in one worker-owned transaction."""

    SessionLocal = get_session_local()
    with SessionLocal() as db:
        payload = TaskTurnPayload(transcript_message=text)
        receipt = None
        if task_id is None and get_shared_task_execution_enabled():
            subject = _resolve_actor_subject(db, task_owner_user_id)
            if subject is None:
                raise TaskStartRejected("a2a_input_unavailable")
            identity_hash = _input_hash(
                ["a2a/start/v1", subject, agent_id, key_prefix, message_id]
            )
            payload_hash = _input_hash([text, context_id])
            existing = db.get(TaskInputReceipt, identity_hash)
            if existing is not None:
                return _replay_a2a_input(
                    db,
                    existing,
                    payload_hash=payload_hash,
                    text=text,
                    context_id=context_id,
                    agent_id=agent_id,
                    owner_id=task_owner_user_id,
                )
            receipt = TaskInputReceipt(
                identity_hash=identity_hash, payload_hash=payload_hash
            )
            db.add(receipt)
            try:
                # Serialize first acceptance before creating a Task. The row
                # remains invisible until the complete acceptance graph commits.
                db.flush()
            except IntegrityError:
                db.rollback()
                existing = db.get(TaskInputReceipt, identity_hash)
                if existing is None:
                    raise
                return _replay_a2a_input(
                    db,
                    existing,
                    payload_hash=payload_hash,
                    text=text,
                    context_id=context_id,
                    agent_id=agent_id,
                    owner_id=task_owner_user_id,
                )
        created_task = task_id is None
        if task_id is None:
            context_id = context_id or new_context_id()
            task = Task(
                user_id=task_owner_user_id,
                title=(text[:50] or "A2A task"),
                description=text,
                status=TaskStatus.PENDING,
                agent_id=agent_id,
                input=text,
                source="a2a",
                is_visible=False,
                execution_mode=agent_execution_mode,
                agent_config={"a2a_context_id": context_id},
                conversation_storage_version=new_task_conversation_storage_version(
                    db, entry="a2a", owner_user_id=task_owner_user_id
                ),
            )
            db.add(task)
            db.flush()
            claimed_turn = TaskTurnOrchestrator.claim_created_turn_no_commit(
                db,
                task_id=int(task.id),
                task_owner_user_id=task_owner_user_id,
                payload=payload,
                actor_user_id=task_owner_user_id,
            )
            db.flush()
            db.refresh(task)
            task_snapshot = A2ATaskSnapshot.from_task(task)
            if receipt is not None:
                assert isinstance(claimed_turn, _EnqueuedTurn)
                receipt.task_id = int(task.id)
                receipt.command_db_id = claimed_turn.command_db_id
            try:
                db.commit()
            except Exception:
                if receipt is None:
                    raise
                # A lost COMMIT acknowledgement must not create another input.
                db.close()
                with SessionLocal() as check:
                    saved = check.get(TaskInputReceipt, identity_hash)
                    if saved is None:
                        raise
                    return _replay_a2a_input(
                        check,
                        saved,
                        payload_hash=payload_hash,
                        text=text,
                        context_id=context_id,
                        agent_id=agent_id,
                        owner_id=task_owner_user_id,
                    )
            kind = TurnKind.CREATE
        else:
            existing_task = (
                db.query(Task)
                .filter(
                    Task.id == task_id,
                    Task.agent_id == agent_id,
                    Task.user_id == task_owner_user_id,
                    Task.source == "a2a",
                )
                .first()
            )
            if existing_task is None:
                raise TaskTurnNotFoundError(task_id)
            task = existing_task
            if task.status in _TERMINAL_STATUSES:
                raise TaskStartRejected("a2a_terminal", task_id=int(task.id))
            stored_context_id = task_context_id(task)
            if context_id is not None and context_id != stored_context_id:
                raise TaskStartRejected(
                    "a2a_context_mismatch", task_id=int(task.id), context_id=context_id
                )
            agent_config: dict[str, Any] = (
                dict(task.agent_config) if isinstance(task.agent_config, dict) else {}
            )
            if not agent_config.get("a2a_context_id"):
                agent_config["a2a_context_id"] = stored_context_id
                setattr(task, "agent_config", agent_config)
                db.commit()
                db.refresh(task)
            task_snapshot = A2ATaskSnapshot.from_task(task)
            claimed_turn = None
            kind = TurnKind.APPEND
        return _A2ATurnPreparation(
            task=task_snapshot,
            created_task=created_task,
            kind=kind,
            payload=payload,
            claimed_turn=claimed_turn,
        )


async def start_a2a_turn(
    *,
    agent_id: int,
    task_owner_user_id: int,
    agent_execution_mode: str,
    text: str,
    message_id: str,
    key_prefix: str,
    context_id: str | None,
    task_id: int | None,
) -> A2ATaskSnapshot:
    async def start_unserialized() -> A2ATaskSnapshot:
        preparation = await run_db_io_cancellation_safe(
            lambda: _prepare_a2a_turn_sync(
                agent_id=agent_id,
                task_owner_user_id=task_owner_user_id,
                agent_execution_mode=agent_execution_mode,
                text=text,
                message_id=message_id,
                key_prefix=key_prefix,
                context_id=context_id,
                task_id=task_id,
            )
        )

        if isinstance(preparation, A2ATaskSnapshot):
            notify_task_command_dispatcher()
            return preparation
        prepared_task = preparation.task
        if prepared_task.status in {
            TaskStatus.PAUSED,
            TaskStatus.WAITING_FOR_USER,
        }:
            await resume_a2a_task(
                agent_id=agent_id,
                task_owner_user_id=task_owner_user_id,
                task_id=prepared_task.id,
                previous_run_id=prepared_task.run_id,
                resumable_status=prepared_task.status,
                text=text,
                message_id=message_id,
            )
            fresh = await load_a2a_task_snapshot(
                agent_id,
                prepared_task.id,
            )
            if fresh is None:
                raise TaskTurnNotFoundError(prepared_task.id)
            return fresh

        try:
            if preparation.created_task:
                if preparation.claimed_turn is None:
                    raise RuntimeError(
                        "created A2A task did not stage its initial turn"
                    )
                await TaskTurnOrchestrator.schedule_claimed_create_turn(
                    task_id=prepared_task.id,
                    task_owner_user_id=task_owner_user_id,
                    actor_user_id=task_owner_user_id,
                    payload=preparation.payload,
                    claimed=preparation.claimed_turn,
                )
            else:
                await TaskTurnOrchestrator.begin_turn(
                    task_id=prepared_task.id,
                    task_owner_user_id=task_owner_user_id,
                    actor_user_id=task_owner_user_id,
                    payload=preparation.payload,
                    kind=preparation.kind,
                    force_fresh=False,
                )
        except TaskTurnNotFoundError as exc:
            raise TaskTurnNotFoundError(prepared_task.id) from exc
        except TaskTurnError as exc:
            raise TaskStartRejected("a2a_busy", task_id=prepared_task.id) from exc

        fresh = await load_a2a_task_snapshot(
            agent_id,
            prepared_task.id,
        )
        if fresh is None:
            raise TaskTurnNotFoundError(prepared_task.id)
        return fresh

    if task_id is not None:
        async with task_execution_controller.command(task_id):
            return await start_unserialized()
    start_task = asyncio.create_task(start_unserialized())
    return await drain_async_task_cancellation_safe(start_task)


async def execute_existing_task(
    *,
    task_id: int,
    task_owner_user_id: int,
    task_description: str,
    context: dict[str, Any],
    actor_user_id: int,
) -> None:
    """Durably accept the legacy ``execute_task``, then dispatch it promptly.

    Both execution modes stage the same START (kind ``existing``). The command
    dispatcher executes it, so a closed release hold leaves it pending for the
    successor, and the WebSocket returns once the command is accepted instead
    of waiting for the execution.
    """
    from .task_command_execution import execute_durable_task_command
    from .task_command_transport import dispatch_task_command_promptly
    from .task_existing_command import stage_existing_execution

    command_db_id = await run_db_io_cancellation_safe(
        lambda: stage_existing_execution(
            task_id=task_id,
            task_owner_user_id=task_owner_user_id,
            task_description=task_description,
            context=context,
            actor_user_id=actor_user_id,
        )
    )
    await dispatch_task_command_promptly(
        execute_durable_task_command, command_db_id=command_db_id
    )
